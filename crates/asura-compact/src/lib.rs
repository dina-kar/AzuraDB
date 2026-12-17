pub mod compactor;
pub mod gc;
pub mod ivm;
pub mod memtable_flusher;

pub use compactor::{
    CompactionConfig, CompactionCoordinator, CompactionJob, CompactionJobKind,
    CompactionJobStatus, record_batch_to_rows,
};
pub use gc::{BoundaryGarbageCollector, GcReport};
pub use ivm::{AggregateState, DbspMaterializedView, ZSetDelta};
pub use memtable_flusher::MemtableFlusher;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use object_store::memory::InMemory;

    use asura_commit::{
        AdjudicatorCluster, AdjudicatorConfig, ConsolidatedWalAggregator, ObjectStoreWalBackend,
        WalAggregatorConfig,
    };
    use asura_core::{
        ColumnDef, ColumnType, CommitRequest, IsolationLevel, MutationOp, Row,
        SimulatedTrueTimeClock, TableSchema, Value,
    };
    use asura_storage::{
        CachePoolKind, FoyerBlockCache, FoyerCacheConfig, InstrumentedObjectStore,
        ManifestManager, default_vortex_session, scan_vortex_to_batches,
    };

    use super::*;

    fn test_schema() -> TableSchema {
        TableSchema {
            table_id: 1,
            name: "events".into(),
            columns: vec![
                ColumnDef {
                    name: "id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "tenant".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                ColumnDef {
                    name: "amount".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "body".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
            ],
            primary_key: vec!["id".into()],
            order_by: vec!["tenant".into(), "id".into()],
            text_index_columns: vec!["body".into()],
            vector_index_columns: vec![],
            secondary_indexes: vec![],
            append_only: false,
        }
    }

    #[tokio::test]
    async fn full_compaction_dv_partial_rewrite_dbsp_ivm_and_gc() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                pool_kind: CachePoolKind::OlapS3Fifo,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let manifests = Arc::new(ManifestManager::new(Arc::clone(&store), "db"));
        let schema = test_schema();
        manifests.register_table(schema.clone()).await.unwrap();

        let wal_backend = Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store), "db"));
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
        let cluster = AdjudicatorCluster::new(AdjudicatorConfig::default(), clock, Arc::clone(&wal));

        let ivm = Arc::new(DbspMaterializedView::new("tenant_totals", 1, 1, 2));
        let rx = wal.subscribe_ivm();
        let _ivm_handle = Arc::clone(&ivm).spawn_wal_tail_worker(rx);

        // Insert 20 rows across 2 tenants
        for i in 0..20i64 {
            let (tx_id, tau_start) = cluster.begin_tx();
            let tenant = if i % 2 == 0 { "acme" } else { "globex" };
            let row = Row::new(vec![
                Value::Int64(i),
                Value::Utf8(tenant.into()),
                Value::Int64(100),
                Value::Utf8(format!("vortex event {i}")),
            ]);
            let pk = schema.encode_pk_from_row(&row).unwrap();
            cluster
                .commit(CommitRequest {
                    tx_id,
                    tau_start,
                    isolation: IsolationLevel::SnapshotIsolation,
                    mutations: vec![MutationOp::Upsert {
                        table_id: 1,
                        key: pk,
                        row_bytes: row.encode_compact(),
                        secondary_indexes: vec![],
                    }],
                    read_set: vec![],
                    fk_assertions: vec![],
                })
                .await
                .unwrap();
        }

        // Wait briefly for DBSP IVM async channel
        tokio::time::sleep(Duration::from_millis(20)).await;
        let snap1 = ivm.snapshot();
        assert_eq!(snap1["acme"].count, 10);
        assert_eq!(snap1["acme"].sum_i64, 1000);

        let flusher = MemtableFlusher::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            Arc::clone(&wal),
            1,
        );
        let (l0_meta, _) = flusher.flush_once().await.unwrap().unwrap();
        assert_eq!(l0_meta.num_entries, 20);

        let vx_sess = default_vortex_session();
        let compactor = CompactionCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&cache),
            Arc::clone(&manifests),
            vx_sess.clone(),
            CompactionConfig {
                l0_merge_threshold: 1,
                dv_partial_compaction_threshold: 0.12,
                ..Default::default()
            },
            1,
        );

        let l1_meta = compactor.compact_l0_to_l1().await.unwrap().unwrap();
        assert_eq!(l1_meta.level, 1);

        let vx_meta = compactor.pivot_to_vortex(&schema).await.unwrap().unwrap();
        assert_eq!(vx_meta.row_count, 20);

        // Now delete 3 rows (15% > 12% threshold) + update 1 row -> triggers DV creation + partial rewrite!
        for del_id in [0i64, 2, 4] {
            let (tx_id, tau_start) = cluster.begin_tx();
            let row = Row::new(vec![
                Value::Int64(del_id),
                Value::Utf8("acme".into()),
                Value::Int64(0),
                Value::Utf8(String::new()),
            ]);
            let pk = schema.encode_pk_from_row(&row).unwrap();
            cluster
                .commit(CommitRequest {
                    tx_id,
                    tau_start,
                    isolation: IsolationLevel::SnapshotIsolation,
                    mutations: vec![MutationOp::Delete {
                        table_id: 1,
                        key: pk,
                        secondary_indexes: vec![],
                    }],
                    read_set: vec![],
                    fk_assertions: vec![],
                })
                .await
                .unwrap();
        }
        // Update row 6 amount from 100 -> 250
        {
            let (tx_id, tau_start) = cluster.begin_tx();
            let row = Row::new(vec![
                Value::Int64(6),
                Value::Utf8("acme".into()),
                Value::Int64(250),
                Value::Utf8("updated event 6".into()),
            ]);
            let pk = schema.encode_pk_from_row(&row).unwrap();
            cluster
                .commit(CommitRequest {
                    tx_id,
                    tau_start,
                    isolation: IsolationLevel::SnapshotIsolation,
                    mutations: vec![MutationOp::Upsert {
                        table_id: 1,
                        key: pk,
                        row_bytes: row.encode_compact(),
                        secondary_indexes: vec![],
                    }],
                    read_set: vec![],
                    fk_assertions: vec![],
                })
                .await
                .unwrap();
        }

        tokio::time::sleep(Duration::from_millis(20)).await;
        let snap2 = ivm.snapshot();
        // acme had 10 rows (sum 1000), deleted 3 (-300), updated 1 (+150) => 7 rows, sum 850!
        assert_eq!(snap2["acme"].count, 7);
        assert_eq!(snap2["acme"].sum_i64, 850);

        flusher.flush_once().await.unwrap();
        compactor.pivot_to_vortex(&schema).await.unwrap();

        let m_after_dv = manifests.load_latest_tablet(1).await.unwrap();
        // First Vortex file now has DV covering 4 modified/deleted rows (20% tombstone ratio)
        assert!(m_after_dv.l2_vortex_files[0].deleted_count == 4);

        // Proactive partial compaction rewrites the fragmented Vortex file cleanly
        let rewritten = compactor
            .run_proactive_partial_compaction(&schema)
            .await
            .unwrap();
        assert_eq!(rewritten.len(), 1);
        assert_eq!(rewritten[0].row_count, 16);
        assert_eq!(rewritten[0].deleted_count, 0);

        // Total live rows across L2 Vortex files = 16 + 1 = 17!
        let m_final = manifests.load_latest_tablet(1).await.unwrap();
        let mut total_live = 0usize;
        for f in &m_final.l2_vortex_files {
            let batches = scan_vortex_to_batches(
                Arc::clone(&store),
                Arc::clone(&cache),
                &object_store::path::Path::from(f.path.clone()),
                f.size_bytes,
                schema.to_arrow_schema(),
                None,
                &vx_sess,
            )
            .await
            .unwrap();
            total_live += batches.iter().map(|b| b.num_rows()).sum::<usize>();
        }
        assert_eq!(total_live, 17);

        // RFC-0026 Boundary GC cleans old manifests after advancing .boundary
        let gc = BoundaryGarbageCollector::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            1,
            0,
        );
        let gc_rep = gc
            .collect_once(&[l0_meta.path, l1_meta.path, vx_meta.path])
            .await
            .unwrap();
        assert!(gc_rep.new_boundary_seq >= 1);
        assert!(gc_rep.manifests_deleted >= 1);
    }

    #[tokio::test]
    async fn vortex_spfresh_and_tantivy_bm25_sidecars_and_partial_compaction() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                pool_kind: CachePoolKind::OlapS3Fifo,
                ..Default::default()
            })
            .await
            .unwrap(),
        );
        let manifests = Arc::new(ManifestManager::new(Arc::clone(&store), "testvec"));
        let schema = TableSchema {
            table_id: 2,
            name: "memories".into(),
            columns: vec![
                ColumnDef {
                    name: "id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "body".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                ColumnDef {
                    name: "emb".into(),
                    col_type: ColumnType::Vector(4),
                    nullable: false,
                },
            ],
            primary_key: vec!["id".into()],
            order_by: vec!["id".into()],
            text_index_columns: vec!["body".into()],
            vector_index_columns: vec![("emb".into(), asura_core::VectorMetric::Cosine)],
            secondary_indexes: vec![],
            append_only: false,
        };
        manifests.register_table(schema.clone()).await.unwrap();

        let wal_backend = Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store), "testvec"));
        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(200),
                max_batch_txs: 64,
                epoch: 1,
            },
            wal_backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(100));
        let cluster = AdjudicatorCluster::new(AdjudicatorConfig::default(), clock, Arc::clone(&wal));

        let flusher = MemtableFlusher::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            Arc::clone(&wal),
            1,
        );
        let vx_sess = default_vortex_session();
        let compactor = CompactionCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&cache),
            Arc::clone(&manifests),
            vx_sess,
            CompactionConfig {
                l0_merge_threshold: 1,
                dv_partial_compaction_threshold: 0.10,
                ..Default::default()
            },
            1,
        );

        let mut muts = Vec::new();
        for i in 1..=20i64 {
            let v = vec![if i == 7 { 1.0 } else { 0.1 }, (i as f32) * 0.05, 0.2, 0.3];
            let body = if i == 7 {
                "spfresh disk vector architecture"
            } else {
                "generic log entry"
            };
            let r = Row::new(vec![
                Value::Int64(i),
                Value::Utf8(body.into()),
                Value::Vector(v),
            ]);
            muts.push(MutationOp::Upsert {
                table_id: 2,
                key: schema.encode_pk_from_row(&r).unwrap(),
                row_bytes: r.encode_compact(),
                secondary_indexes: vec![],
            });
        }
        let (tx_id, tau_start) = cluster.begin_tx();
        cluster
            .commit(CommitRequest {
                tx_id,
                tau_start,
                isolation: IsolationLevel::SnapshotIsolation,
                mutations: muts,
                read_set: vec![],
                fk_assertions: vec![],
            })
            .await
            .unwrap();

        flusher.flush_once().await.unwrap().unwrap();
        compactor.compact_l0_to_l1().await.unwrap().unwrap();
        let meta = compactor.pivot_to_vortex(&schema).await.unwrap().unwrap();
        assert!(meta.puffin_path.is_some());
        assert!(meta.tantivy_offset_len.is_some());
        assert!(meta.spfresh_offset_len.is_some());

        let (p_off, p_len) = meta.spfresh_offset_len.unwrap();
        let sp_bytes = cache
            .get_or_fetch_range(
                Arc::clone(&store),
                &object_store::path::Path::from(meta.puffin_path.clone().unwrap()),
                p_off,
                p_len,
            )
            .await
            .unwrap();
        let sp_hits = asura_storage::SpFreshIndex::search_blob_range_read(
            &sp_bytes,
            &[1.0, 0.35, 0.2, 0.3],
            3,
            None,
            None,
        )
        .unwrap();
        assert!(!sp_hits.hits.is_empty());
        assert_eq!(sp_hits.hits[0].row_id, 6); // zero-based index 6 is id=7

        let (t_off, t_len) = meta.tantivy_offset_len.unwrap();
        let tv_bytes = cache
            .get_or_fetch_range(
                Arc::clone(&store),
                &object_store::path::Path::from(meta.puffin_path.unwrap()),
                t_off,
                t_len,
            )
            .await
            .unwrap();
        let bm25 = asura_storage::TantivySidecarIndex::search_bm25(
            &tv_bytes,
            "spfresh vector",
            5,
            None,
        )
        .unwrap();
        assert_eq!(bm25[0].row_id, 6);
    }
}
