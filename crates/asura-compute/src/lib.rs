pub mod engine;
pub mod fast_path;
pub mod flight_server;
pub mod graph;
pub mod htap_provider;
pub mod pgwire_server;
pub mod router;
pub mod search;
pub mod table_functions;

pub use engine::{AsuraEngine, TransactionSession};
pub use fast_path::{FastArg, FastPlanKind, QueryResult, TwoPathDispatcher};
pub use flight_server::AsuraFlightSqlService;
pub use graph::{
    EdgeDirection, GRAPH_IN_INDEX_ID, GRAPH_OUT_INDEX_ID, GraphEdge, GraphHopNode, GraphNode,
    GraphPath, GraphRagResult, edges_table_name, nodes_table_name,
};
pub use htap_provider::{HtapFusionExec, HtapTableProvider};
pub use pgwire_server::{AsuraPgWireFactory, AsuraPgWireProcessor, serve_pgwire};
pub use router::{ConsistentHashBoundedLoads, MaglevRouter};
pub use search::{HotDeltaSnapshot, HybridSearchOptions, ScoredRow, collect_hot_deltas};
pub use table_functions::{
    Bm25SearchUdtf, GraphBfsUdtf, GraphShortestPathUdtf, HybridSearchUdtf, VectorSearchUdtf,
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_flight::sql::client::FlightSqlServiceClient;
    use futures::TryStreamExt;
    use object_store::memory::InMemory;
    use pgwire::api::client::auth::DefaultStartupHandler;
    use pgwire::api::client::query::DefaultSimpleQueryHandler;
    use pgwire::tokio::client::PgWireClient;
    use tokio::net::TcpListener;

    use asura_commit::{
        AdjudicatorCluster, AdjudicatorConfig, ConsolidatedWalAggregator, ObjectStoreWalBackend,
        WalAggregatorConfig,
    };
    use asura_compact::{CompactionConfig, CompactionCoordinator, MemtableFlusher};
    use asura_core::{ColumnDef, ColumnType, SimulatedTrueTimeClock, TableSchema};
    use asura_storage::{
        CachePoolKind, FoyerBlockCache, FoyerCacheConfig, InstrumentedObjectStore,
        ManifestManager,
    };

    use super::*;

    fn orders_schema() -> TableSchema {
        TableSchema {
            table_id: 1,
            name: "orders".into(),
            columns: vec![
                ColumnDef {
                    name: "id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "region".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                ColumnDef {
                    name: "amount".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
            ],
            primary_key: vec!["id".into()],
            order_by: vec!["region".into(), "id".into()],
            text_index_columns: vec![],
            vector_index_columns: vec![],
            secondary_indexes: vec![],
            append_only: false,
        }
    }

    #[tokio::test]
    async fn end_to_end_pgwire_flight_and_zero_lag_merge_on_read() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let oltp_cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                name: "oltp".into(),
                pool_kind: CachePoolKind::OltpSieve,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let olap_cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                name: "olap".into(),
                pool_kind: CachePoolKind::OlapS3Fifo,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let manifests = Arc::new(ManifestManager::new(Arc::clone(&store), "htap"));
        let wal_backend = Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store), "htap"));
        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(200),
                max_batch_txs: 64,
                epoch: 1,
            },
            wal_backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(20));
        let adjudicators =
            Arc::new(AdjudicatorCluster::new(AdjudicatorConfig::default(), clock, wal));
        let engine = AsuraEngine::new(
            Arc::clone(&store),
            Arc::clone(&oltp_cache),
            Arc::clone(&olap_cache),
            Arc::clone(&manifests),
            adjudicators,
        );
        let schema = orders_schema();
        engine.register_table(schema.clone()).await.unwrap();

        // Start pgwire server on ephemeral port
        let pg_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pg_addr = pg_listener.local_addr().unwrap();
        let _pg_handle = serve_pgwire(Arc::clone(&engine), pg_listener).await;

        // Start Arrow Flight SQL server on ephemeral port
        let fl_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fl_addr = fl_listener.local_addr().unwrap();
        let _fl_handle = AsuraFlightSqlService::new(Arc::clone(&engine))
            .spawn_on_listener(fl_listener);

        // Connect real PgWireClient and run FastPlan INSERTs & SELECTs
        let pg_cfg = Arc::new(
            format!("host=127.0.0.1 port={} user=asura dbname=asura", pg_addr.port())
                .parse()
                .unwrap(),
        );
        let mut pg_client =
            PgWireClient::connect(pg_cfg, DefaultStartupHandler::new(), None)
                .await
                .unwrap();

        for i in 1..=10i64 {
            let region = if i % 2 == 0 { "us" } else { "eu" };
            pg_client
                .simple_query(
                    DefaultSimpleQueryHandler::new(),
                    &format!("INSERT INTO orders (id, region, amount) VALUES ({i}, '{region}', 100)"),
                )
                .await
                .unwrap();
        }

        // Compact first 10 rows to cold L2+ Vortex!
        let flusher = MemtableFlusher::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            Arc::clone(&engine.wal),
            1,
        );
        flusher.flush_once().await.unwrap();
        let compactor = CompactionCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&olap_cache),
            Arc::clone(&manifests),
            engine.vortex_session.clone(),
            CompactionConfig::default(),
            1,
        );
        compactor.pivot_to_vortex(&schema).await.unwrap();

        // Update id=2 in hot WAL (amount 100 -> 500) + delete id=1 + insert id=11 (not yet flushed!)
        pg_client
            .simple_query(DefaultSimpleQueryHandler::new(), "UPDATE orders SET amount = 500 WHERE id = 2")
            .await
            .unwrap();
        pg_client
            .simple_query(DefaultSimpleQueryHandler::new(), "DELETE FROM orders WHERE id = 1")
            .await
            .unwrap();
        pg_client
            .simple_query(
                DefaultSimpleQueryHandler::new(),
                "INSERT INTO orders (id, region, amount) VALUES (11, 'us', 200)",
            )
            .await
            .unwrap();

        // Point lookup via pgwire FastPlan sees updated id=2 immediately
        let mut point_res = pg_client
            .simple_query(DefaultSimpleQueryHandler::new(), "SELECT id, amount FROM orders WHERE id = 2")
            .await
            .unwrap();
        let mut dr = point_res.remove(0).into_data_rows_reader();
        let mut row = dr.next_row().unwrap();
        assert_eq!(row.next_value::<i64>().unwrap(), Some(2));
        assert_eq!(row.next_value::<i64>().unwrap(), Some(500));

        // Arrow Flight SQL query runs Merge-on-Read Fusion across Cold Vortex + Hot WAL tail!
        let channel = tonic::transport::Channel::from_shared(format!("http://{fl_addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut flight_client = FlightSqlServiceClient::new(channel);
        let info = flight_client
            .execute(
                "SELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY region"
                    .to_string(),
                None,
            )
            .await
            .unwrap();
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let stream = flight_client.do_get(ticket).await.unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        let mut totals = std::collections::BTreeMap::new();
        for b in batches {
            let regs = b.column(0).as_string::<i32>();
            let sums = b.column(1).as_primitive::<Int64Type>();
            for idx in 0..b.num_rows() {
                totals.insert(regs.value(idx).to_string(), sums.value(idx));
            }
        }
        // eu had 1,3,5,7,9 (500); id=1 deleted => 400
        // us had 2,4,6,8,10 (500); id=2 updated 100->500 (+400); id=11 inserted (+200) => 1100!
        assert_eq!(totals.get("eu").copied(), Some(400));
        assert_eq!(totals.get("us").copied(), Some(1100));
    }

    #[tokio::test]
    async fn multimodal_vector_bm25_hybrid_and_graph_sql_over_pgwire_and_flight() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                pool_kind: CachePoolKind::OlapS3Fifo,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let manifests = Arc::new(ManifestManager::new(Arc::clone(&store), "mm"));
        let wal_backend = Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store), "mm"));
        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(200),
                max_batch_txs: 64,
                epoch: 1,
            },
            wal_backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(1_000));
        let cluster = Arc::new(AdjudicatorCluster::new(
            AdjudicatorConfig::default(),
            clock,
            wal,
        ));
        let engine = AsuraEngine::new(
            Arc::clone(&store),
            Arc::clone(&cache),
            Arc::clone(&cache),
            Arc::clone(&manifests),
            cluster,
        );

        let (nodes_schema, edges_schema) = engine.register_graph("kg", Some(4)).await.unwrap();

        // Seed nodes [1..=12] into cold Vortex (with SPFresh + Tantivy sidecars)
        let mut nodes = Vec::new();
        for id in 1..=12i64 {
            let (label, props, emb) = match id {
                1 => (
                    "Agent",
                    "spfresh serverless htap planner",
                    vec![0.95, 0.20, 0.05, 0.0],
                ),
                2 => (
                    "Storage",
                    "vortex columnar object store with roaring deletion vectors",
                    vec![0.25, 0.92, 0.15, 0.0],
                ),
                3 => (
                    "Index",
                    "tantivy bm25 full text search sidecar",
                    vec![0.10, 0.20, 0.96, 0.0],
                ),
                4 => (
                    "Cache",
                    "foyer psync nvme hybrid disk cache",
                    vec![0.10, 0.85, 0.35, 0.10],
                ),
                _ => (
                    "Log",
                    "routine background checkpoint telemetry",
                    vec![0.05, 0.05, 0.05, 0.98],
                ),
            };
            nodes.push(GraphNode {
                node_id: id,
                label: label.into(),
                props: props.into(),
                embedding: Some(emb),
            });
        }
        engine.graph_upsert_nodes_batch("kg", &nodes).await.unwrap();

        // Initial edges into cold Vortex CSR
        engine
            .graph_insert_edges_batch(
                "kg",
                &[
                    GraphEdge {
                        edge_id: 100,
                        src_id: 1,
                        rel_type: "READS".into(),
                        dst_id: 2,
                        weight: 1.0,
                        props: "scan".into(),
                    },
                    GraphEdge {
                        edge_id: 101,
                        src_id: 2,
                        rel_type: "INDEXED_BY".into(),
                        dst_id: 3,
                        weight: 1.0,
                        props: "sidecar".into(),
                    },
                    GraphEdge {
                        edge_id: 102,
                        src_id: 2,
                        rel_type: "CACHED_IN".into(),
                        dst_id: 4,
                        weight: 0.5,
                        props: "nvme".into(),
                    },
                ],
            )
            .await
            .unwrap();

        // Compact both graph tables to L2 Vortex + Puffin (SPFresh + Tantivy + CSR order)
        let flusher = MemtableFlusher::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            Arc::clone(&engine.wal),
            1,
        );
        flusher.flush_once().await.unwrap().unwrap();
        let compactor = CompactionCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&cache),
            Arc::clone(&manifests),
            engine.vortex_session.clone(),
            CompactionConfig {
                l0_merge_threshold: 1,
                ..Default::default()
            },
            1,
        );
        compactor.compact_l0_to_l1().await.unwrap().unwrap();
        let nodes_vx = compactor.pivot_to_vortex(&nodes_schema).await.unwrap().unwrap();
        assert!(nodes_vx.spfresh_offset_len.is_some());
        assert!(nodes_vx.tantivy_offset_len.is_some());
        let _edges_vx = compactor.pivot_to_vortex(&edges_schema).await.unwrap().unwrap();

        // Mutate in Hot WAL (zero lag): insert hot node 20 + edge 3->20 + delete cold node 12
        engine
            .graph_upsert_node(
                "kg",
                GraphNode {
                    node_id: 20,
                    label: "GraphRag".into(),
                    props: "hot spfresh bm25 traversal unified snapshot".into(),
                    embedding: Some(vec![0.90, 0.43, 0.0, 0.0]),
                },
            )
            .await
            .unwrap();
        engine
            .graph_insert_edge(
                "kg",
                GraphEdge {
                    edge_id: 103,
                    src_id: 3,
                    rel_type: "POWERS".into(),
                    dst_id: 20,
                    weight: 1.0,
                    props: "live".into(),
                },
            )
            .await
            .unwrap();
        engine.graph_delete_node("kg", 12).await.unwrap();

        // 1. Direct vector, BM25, and hybrid searches merge cold SPFresh/Tantivy + hot WAL
        let vhits = engine
            .vector_search("kg_nodes", None, &[0.91, 0.41, 0.0, 0.0], 3, None, None)
            .await
            .unwrap();
        assert_eq!(vhits[0].row.values[0], asura_core::Value::Int64(20));

        let thits = engine
            .bm25_search("kg_nodes", "tantivy bm25 sidecar", 3, None)
            .await
            .unwrap();
        assert_eq!(thits[0].row.values[0], asura_core::Value::Int64(3));

        // 2. Graph 3-hop BFS spans cold CSR edges (1->2->3) + hot WAL edge (3->20) atomically!
        let bfs = engine
            .graph_bfs("kg", 1, 3, EdgeDirection::Out, None, true, None)
            .await
            .unwrap();
        let visited_ids: Vec<i64> = bfs.iter().map(|h| h.node_id).collect();
        assert!(visited_ids.contains(&1));
        assert!(visited_ids.contains(&2));
        assert!(visited_ids.contains(&3));
        assert!(visited_ids.contains(&4));
        assert!(visited_ids.contains(&20));

        let path = engine
            .graph_shortest_path("kg", 1, 20, 5, EdgeDirection::Out, None, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(path.node_ids, vec![1, 2, 3, 20]);

        let two_hop = engine
            .graph_match_2hop("kg", 1, Some("READS"), Some("INDEXED_BY"), None)
            .await
            .unwrap();
        assert_eq!(two_hop.len(), 1);
        assert_eq!(two_hop[0].1.dst_id, 3);

        // 3. Single-snapshot Hybrid GraphRAG
        let rag = engine
            .hybrid_graph_rag(
                "kg",
                Some("spfresh planner"),
                Some(&[0.96, 0.20, 0.05, 0.0]),
                2,
                2,
                EdgeDirection::Out,
                None,
            )
            .await
            .unwrap();
        assert!(rag.visited_count >= 3);

        // 4. SQL UDTFs via pgwire TCP client!
        let pg_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pg_addr = pg_listener.local_addr().unwrap();
        let _pg = serve_pgwire(Arc::clone(&engine), pg_listener).await;
        let pg_cfg = Arc::new(
            format!("host=127.0.0.1 port={} user=asura dbname=asura", pg_addr.port())
                .parse()
                .unwrap(),
        );
        let mut pg_client = PgWireClient::connect(pg_cfg, DefaultStartupHandler::new(), None)
            .await
            .unwrap();

        let mut vec_sql = pg_client
            .simple_query(
                DefaultSimpleQueryHandler::new(),
                "SELECT node_id, label FROM vector_search('kg_nodes', ARRAY[0.91, 0.41, 0.0, 0.0], 2)",
            )
            .await
            .unwrap();
        let mut dr = vec_sql.remove(0).into_data_rows_reader();
        let mut r0 = dr.next_row().unwrap();
        assert_eq!(r0.next_value::<i64>().unwrap(), Some(20));

        let mut bfs_sql = pg_client
            .simple_query(
                DefaultSimpleQueryHandler::new(),
                "SELECT node_id, hop FROM graph_bfs('kg', 1, 3, 'out') ORDER BY hop, node_id",
            )
            .await
            .unwrap();
        let mut dr2 = bfs_sql.remove(0).into_data_rows_reader();
        let mut count = 0;
        while dr2.next_row().is_some() {
            count += 1;
        }
        assert_eq!(count, 5);
    }
}
