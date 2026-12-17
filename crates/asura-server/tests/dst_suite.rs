use std::sync::Arc;
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use asura_compact::DbspMaterializedView;
use asura_compute::{EdgeDirection, GraphEdge, GraphNode};
use asura_core::{
    AsuraError, ColumnDef, ColumnType, CommitRequest, IsolationLevel, MutationOp, Row,
    TableSchema, Value,
};
use asura_server::{AsuraClusterConfig, AsuraClusterNode, ObjectStoreKind, WalMode};
use asura_storage::{ReaderCheckpoint, now_unix_ms, run_cas_acceptance_gate};

fn accounts_schema() -> TableSchema {
    TableSchema {
        table_id: 10,
        name: "accounts".into(),
        columns: vec![
            ColumnDef {
                name: "id".into(),
                col_type: ColumnType::Int64,
                nullable: false,
            },
            ColumnDef {
                name: "grp".into(),
                col_type: ColumnType::Utf8,
                nullable: false,
            },
            ColumnDef {
                name: "balance".into(),
                col_type: ColumnType::Int64,
                nullable: false,
            },
        ],
        primary_key: vec!["id".into()],
        order_by: vec!["grp".into(), "id".into()],
        text_index_columns: vec![],
        vector_index_columns: vec![],
        secondary_indexes: vec![],
        append_only: false,
    }
}

#[tokio::test]
async fn dst_cas_acceptance_gate_local_fs_and_in_memory() {
    // 1. Full 4-step CAS gate (If-None-Match: * + If-Match) on InMemory object store
    let mem_node = AsuraClusterNode::start(
        AsuraClusterConfig {
            store_kind: ObjectStoreKind::InMemory,
            wal_mode: WalMode::ObjectStore,
            run_cas_gate: false,
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();

    let mem_report = run_cas_acceptance_gate(Arc::clone(&mem_node.store), "dst_gate_mem", 64)
        .await
        .unwrap();
    assert!(mem_report.passed);
    assert!(mem_report.if_match_supported);
    assert_eq!(mem_report.create_race_winners, 1);
    assert_eq!(mem_report.create_race_preconditions, 63);
    assert_eq!(mem_report.update_race_winners, 1);
    assert_eq!(mem_report.update_race_preconditions, 63);

    // 2. LocalFileSystem gate verifies 64-way If-None-Match: * atomicity AND accurately detects
    // missing PutMode::Update (If-Match) semantics (Section 7.4 gating!).
    let tmp = tempfile::tempdir().unwrap();
    let fs_node = AsuraClusterNode::start(
        AsuraClusterConfig {
            store_kind: ObjectStoreKind::LocalFs(tmp.path().join("obj")),
            wal_mode: WalMode::ObjectStore,
            run_cas_gate: false,
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();

    let fs_report = run_cas_acceptance_gate(Arc::clone(&fs_node.store), "dst_gate_fs", 64)
        .await
        .unwrap();
    assert_eq!(fs_report.create_race_winners, 1);
    assert_eq!(fs_report.create_race_preconditions, 63);
    assert!(!fs_report.if_match_supported);
    assert!(!fs_report.passed);
}

#[tokio::test]
async fn dst_aba_stale_writer_boundary_fence() {
    let node = AsuraClusterNode::start(
        AsuraClusterConfig {
            run_cas_gate: true,
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();

    // Advance manifest to seq=5
    for _ in 0..4 {
        node.manifests
            .update_tablet_manifest(1, |m| {
                m.latest_l0_ts += 10;
                Ok(())
            })
            .await
            .unwrap();
    }

    // Snapshot an old manifest seq=2 as if a stalled writer woke up later
    let mut stale_manifest = node.manifests.load_tablet_at_seq(1, 2).await.unwrap();
    stale_manifest.manifest_seq = 3; // seq=3 will be GC'd!

    // GC advances .boundary to 4 and deletes seq <= 4
    let gc_rep = node.gc.collect_once(&[]).await.unwrap();
    assert_eq!(gc_rep.new_boundary_seq, 4);

    // Stale writer attempts If-None-Match: * on seq=3 -> MUST be fenced (ABA prevention!)
    let err = node
        .manifests
        .commit_next_tablet_manifest(1, stale_manifest)
        .await
        .unwrap_err();
    assert!(
        matches!(err, AsuraError::Fenced(_)),
        "expected Fenced error, got {err:?}"
    );
}

#[tokio::test]
async fn dst_multi_shard_forwarded_2pc_conservation_and_cold_replay() {
    let node = Arc::new(
        AsuraClusterNode::start(
            AsuraClusterConfig {
                adjudicator_shards: 8,
                wal_window_us: 200,
                ..Default::default()
            },
            false,
        )
        .await
        .unwrap(),
    );
    let schema = accounts_schema();
    node.engine.register_table(schema.clone()).await.unwrap();

    // Seed 20 accounts with 1000 each -> total invariant = 20,000
    let (_, stale_ts_before_updates) = node.adjudicators.begin_tx();
    for id in 0..20i64 {
        let mut tx = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
        let row = Row::new(vec![
            Value::Int64(id),
            Value::Utf8(format!("g{}", id % 4)),
            Value::Int64(1000),
        ]);
        node.engine.buffer_upsert(&mut tx, &schema, row).unwrap();
        node.engine.commit_tx(tx).await.unwrap();
    }

    // Run 120 seeded concurrent transfer pairs across shards (with intentional contention)
    let mut handles = Vec::new();
    for worker in 0..8u64 {
        let n = Arc::clone(&node);
        let s = schema.clone();
        handles.push(tokio::spawn(async move {
            let mut rng = StdRng::seed_from_u64(42 + worker);
            let mut committed = 0usize;
            let mut conflicts = 0usize;
            for _ in 0..25 {
                let a = rng.random_range(0..20i64);
                let mut b = rng.random_range(0..20i64);
                if a == b {
                    b = (a + 1) % 20;
                }
                let mut tx = n.engine.begin_tx(IsolationLevel::SnapshotIsolation);
                let pk_a = s
                    .encode_pk_from_row(&Row::new(vec![
                        Value::Int64(a),
                        Value::Utf8(String::new()),
                        Value::Int64(0),
                    ]))
                    .unwrap();
                let pk_b = s
                    .encode_pk_from_row(&Row::new(vec![
                        Value::Int64(b),
                        Value::Utf8(String::new()),
                        Value::Int64(0),
                    ]))
                    .unwrap();
                let row_a = n
                    .engine
                    .point_lookup_pk(&s, &pk_a, Some(&mut tx))
                    .await
                    .unwrap()
                    .unwrap();
                let row_b = n
                    .engine
                    .point_lookup_pk(&s, &pk_b, Some(&mut tx))
                    .await
                    .unwrap()
                    .unwrap();

                let bal_a = match row_a.values[2] {
                    Value::Int64(v) => v,
                    _ => unreachable!(),
                };
                let bal_b = match row_b.values[2] {
                    Value::Int64(v) => v,
                    _ => unreachable!(),
                };

                let new_a = Row::new(vec![
                    Value::Int64(a),
                    row_a.values[1].clone(),
                    Value::Int64(bal_a - 10),
                ]);
                let new_b = Row::new(vec![
                    Value::Int64(b),
                    row_b.values[1].clone(),
                    Value::Int64(bal_b + 10),
                ]);
                n.engine.buffer_upsert(&mut tx, &s, new_a).unwrap();
                n.engine.buffer_upsert(&mut tx, &s, new_b).unwrap();

                match n.engine.commit_tx(tx).await {
                    Ok(_) => committed += 1,
                    Err(AsuraError::SerializationConflict(_)) => conflicts += 1,
                    Err(e) => panic!("unexpected commit error: {e}"),
                }
            }
            (committed, conflicts)
        }));
    }

    let mut total_committed = 0;
    for h in handles {
        let (c, _) = h.await.unwrap();
        total_committed += c;
    }
    assert!(total_committed > 0);

    // Check strict conservation invariant via DataFusion Merge-on-Read Fusion!
    let batches = node
        .engine
        .execute_olap_sql("SELECT SUM(balance) FROM accounts", 2)
        .await
        .unwrap();
    let total_sum = batches[0].column(0).as_primitive::<Int64Type>().value(0);
    assert_eq!(total_sum, 20_000, "conservation violated: {total_sum}");

    // Simulate Adjudicator cluster crash -> wipe all conflict RAM -> cold replay from WAL!
    let (tx_replayed, _) = node.adjudicators.cold_replay_from_wal().await.unwrap();
    assert_eq!(tx_replayed, 20 + total_committed);

    // Stale read inside T_max (before initial seed writes) must still detect write-write conflict!
    let old_err = node
        .adjudicators
        .commit(CommitRequest {
            tx_id: 999_999,
            tau_start: stale_ts_before_updates,
            isolation: IsolationLevel::SnapshotIsolation,
            mutations: vec![MutationOp::Upsert {
                table_id: 10,
                key: schema
                    .encode_pk_from_row(&Row::new(vec![
                        Value::Int64(0),
                        Value::Utf8(String::new()),
                        Value::Int64(0),
                    ]))
                    .unwrap(),
                row_bytes: vec![1, 2, 3],
                secondary_indexes: vec![],
            }],
            read_set: vec![],
            fk_assertions: vec![],
        })
        .await
        .unwrap_err();
    assert_eq!(old_err.sqlstate(), "40001");
}

#[tokio::test]
async fn dst_reader_lease_protects_pinned_snapshot_and_dbsp_ivm_parity() {
    let node = AsuraClusterNode::start(
        AsuraClusterConfig {
            wal_window_us: 200,
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();
    let schema = accounts_schema();
    node.engine.register_table(schema.clone()).await.unwrap();

    let ivm = Arc::new(DbspMaterializedView::new("grp_bal", 10, 1, 2));
    let rx = node.wal.subscribe_ivm();
    let _ivm_task = Arc::clone(&ivm).spawn_wal_tail_worker(rx);

    let mut rng = StdRng::seed_from_u64(2026);
    let mut seq_num = 1i64;
    let mut live_ids = Vec::new();
    for _ in 0..80 {
        let mut tx = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
        let op_roll: u8 = rng.random_range(0..10);
        if live_ids.is_empty() || op_roll < 6 {
            let id = seq_num;
            seq_num += 1;
            let grp = format!("g{}", rng.random_range(0..4));
            let bal = rng.random_range(10..500);
            node.engine
                .buffer_upsert(
                    &mut tx,
                    &schema,
                    Row::new(vec![
                        Value::Int64(id),
                        Value::Utf8(grp),
                        Value::Int64(bal),
                    ]),
                )
                .unwrap();
            node.engine.commit_tx(tx).await.unwrap();
            live_ids.push(id);
        } else if op_roll < 8 {
            let idx = rng.random_range(0..live_ids.len());
            let id = live_ids[idx];
            let grp = format!("g{}", rng.random_range(0..4));
            let bal = rng.random_range(10..500);
            node.engine
                .buffer_upsert(
                    &mut tx,
                    &schema,
                    Row::new(vec![
                        Value::Int64(id),
                        Value::Utf8(grp),
                        Value::Int64(bal),
                    ]),
                )
                .unwrap();
            node.engine.commit_tx(tx).await.unwrap();
        } else {
            let idx = rng.random_range(0..live_ids.len());
            let id = live_ids.swap_remove(idx);
            let pk = schema
                .encode_pk_from_row(&Row::new(vec![
                    Value::Int64(id),
                    Value::Utf8(String::new()),
                    Value::Int64(0),
                ]))
                .unwrap();
            node.engine.buffer_delete(&mut tx, &schema, pk);
            node.engine.commit_tx(tx).await.unwrap();
        }
    }

    tokio::time::sleep(Duration::from_millis(30)).await;
    // Flush L0 -> Pin active reader checkpoint at L0 manifest -> Compact L0 -> Vortex -> Run GC
    let (l0_meta, m_l0) = node.flusher.flush_once().await.unwrap().unwrap();
    node.manifests
        .update_tablet_manifest(1, |m| {
            m.active_checkpoints.push(ReaderCheckpoint {
                checkpoint_id: "long-olap-scan".into(),
                pinned_manifest_seq: m_l0.manifest_seq,
                expires_at_unix_ms: now_unix_ms() + 60_000,
            });
            Ok(())
        })
        .await
        .unwrap();

    node.compactor.pivot_to_vortex(&schema).await.unwrap();
    let gc_rep = node
        .gc
        .collect_once(&[l0_meta.path.clone()])
        .await
        .unwrap();
    // Pinned L0 SST must NOT be deleted while active reader lease holds m_l0.manifest_seq!
    assert_eq!(gc_rep.objects_deleted, 0);

    // Verify DBSP Z-Set IVM exact parity with DataFusion Merge-on-Read Fusion SQL!
    let batches = node
        .engine
        .execute_olap_sql(
            "SELECT grp, COUNT(*), SUM(balance) FROM accounts GROUP BY grp ORDER BY grp",
            2,
        )
        .await
        .unwrap();
    let ivm_snap = ivm.snapshot();
    for b in batches {
        let grps = b.column(0).as_string::<i32>();
        let cnts = b.column(1).as_primitive::<Int64Type>();
        let sums = b.column(2).as_primitive::<Int64Type>();
        for i in 0..b.num_rows() {
            let g = grps.value(i);
            let st = &ivm_snap[g];
            assert_eq!(st.count, cnts.value(i), "count mismatch for {g}");
            assert_eq!(st.sum_i64, sums.value(i), "sum mismatch for {g}");
        }
    }
}

#[tokio::test]
async fn dst_multimodal_zero_lag_vector_bm25_and_graph_write_exists() {
    let node = AsuraClusterNode::start(
        AsuraClusterConfig {
            wal_window_us: 200,
            ..Default::default()
        },
        false,
    )
    .await
    .unwrap();

    let (nodes_schema, edges_schema) = node.engine.register_graph("dst_kg", Some(4)).await.unwrap();

    // Seed initial cold graph (nodes 1..=10, chain edges 1->2->3->4->5)
    let mut seed_nodes = Vec::new();
    for id in 1..=10i64 {
        let (label, props, emb) = match id {
            1 => ("Service", "gateway router entry point", vec![1.0, 0.0, 0.0, 0.0]),
            2 => ("Service", "auth validator token", vec![0.0, 1.0, 0.0, 0.0]),
            3 => ("Shard", "deprecated legacy cold node", vec![0.0, 0.0, 1.0, 0.0]),
            4 => ("Worker", "initial cold worker embedding", vec![0.2, 0.2, 0.2, 0.9]),
            _ => ("Leaf", "generic node entry", vec![0.1, 0.1, 0.8, 0.2]),
        };
        seed_nodes.push(GraphNode {
            node_id: id,
            label: label.into(),
            props: props.into(),
            embedding: Some(emb),
        });
    }
    node.engine
        .graph_upsert_nodes_batch("dst_kg", &seed_nodes)
        .await
        .unwrap();
    node.engine
        .graph_insert_edges_batch(
            "dst_kg",
            &[
                GraphEdge {
                    edge_id: 1,
                    src_id: 1,
                    rel_type: "CALLS".into(),
                    dst_id: 2,
                    weight: 1.0,
                    props: "rpc".into(),
                },
                GraphEdge {
                    edge_id: 2,
                    src_id: 2,
                    rel_type: "ROUTES".into(),
                    dst_id: 4,
                    weight: 1.0,
                    props: "grpc".into(),
                },
            ],
        )
        .await
        .unwrap();

    node.flusher.flush_once().await.unwrap().unwrap();
    node.compactor.compact_l0_to_l1().await.unwrap().unwrap();
    node.compactor.pivot_to_vortex(&nodes_schema).await.unwrap().unwrap();
    node.compactor.pivot_to_vortex(&edges_schema).await.unwrap().unwrap();

    // Advance clock before mutating so we have a clean historical MVCC snapshot `tau_before`
    let tau_before = node.engine.adjudicators.clock().read_timestamp();
    tokio::time::sleep(Duration::from_millis(2)).await;

    // 1. Concurrent Graph `Write-Exists` (`ParentExistsAssertion`) conflict abort:
    // Tx A prepares to insert edge 1->3 while Tx B concurrently deletes node 3 and commits!
    let mut tx_a = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
    node.engine
        .graph_insert_edge_in_tx(
            "dst_kg",
            &mut tx_a,
            GraphEdge {
                edge_id: 99,
                src_id: 1,
                rel_type: "CALLS".into(),
                dst_id: 3,
                weight: 1.0,
                props: "racy".into(),
            },
        )
        .await
        .unwrap();

    // Concurrent Tx B deletes target endpoint node 3
    node.engine.graph_delete_node("dst_kg", 3).await.unwrap();

    // Tx A MUST abort with SQLSTATE 40001 instead of inserting a dangling edge!
    let err = node.engine.commit_tx(tx_a).await.unwrap_err();
    assert!(matches!(err, AsuraError::SerializationConflict(_)));
    assert_eq!(err.sqlstate(), "40001");

    // 2. Zero-lag update on cold node 4 (move its vector & text in WAL) + insert hot node 999
    node.engine
        .graph_upsert_node(
            "dst_kg",
            GraphNode {
                node_id: 4,
                label: "Worker".into(),
                props: "phoenix quantum accelerator hot update".into(),
                embedding: Some(vec![0.0, 0.99, 0.10, 0.0]),
            },
        )
        .await
        .unwrap();
    node.engine
        .graph_upsert_node(
            "dst_kg",
            GraphNode {
                node_id: 999,
                label: "HotNode".into(),
                props: "nebula spfresh graphrag target".into(),
                embedding: Some(vec![0.70, 0.70, 0.0, 0.0]),
            },
        )
        .await
        .unwrap();
    node.engine
        .graph_insert_edge(
            "dst_kg",
            GraphEdge {
                edge_id: 10,
                src_id: 4,
                rel_type: "EMITS".into(),
                dst_id: 999,
                weight: 2.0,
                props: "stream".into(),
            },
        )
        .await
        .unwrap();

    // Verify deleted node 3 never surfaces in latest BM25 / Vector, AND updated node 4 carries NEW vector/text
    let del_bm25 = node
        .engine
        .bm25_search("dst_kg_nodes", "deprecated legacy", 5, None)
        .await
        .unwrap();
    assert!(
        del_bm25
            .iter()
            .all(|h| h.row.values[0] != Value::Int64(3)),
        "deleted cold node 3 must not appear in latest BM25 results"
    );

    let stale_old_vec = node
        .engine
        .bm25_search("dst_kg_nodes", "initial embedding", 5, None)
        .await
        .unwrap();
    assert!(
        stale_old_vec
            .iter()
            .all(|h| h.row.values[0] != Value::Int64(4)),
        "stale pre-update text on node 4 must be masked by DeletionIndex"
    );
    let updated_hot_bm25 = node
        .engine
        .bm25_search("dst_kg_nodes", "phoenix quantum accelerator", 5, None)
        .await
        .unwrap();
    assert!(
        updated_hot_bm25
            .iter()
            .any(|h| h.row.values[0] == Value::Int64(4)),
        "updated hot text on node 4 must be immediately searchable"
    );

    let hot_vec = node
        .engine
        .vector_search("dst_kg_nodes", None, &[0.70, 0.70, 0.0, 0.0], 2, None, None)
        .await
        .unwrap();
    assert_eq!(hot_vec[0].row.values[0], Value::Int64(999));

    // Verify historical snapshot pinned to `tau_before` STILL sees node 3 and pre-update node 4!
    let past_bm25 = node
        .engine
        .bm25_search(
            "dst_kg_nodes",
            "deprecated legacy cold node",
            5,
            Some(tau_before),
        )
        .await
        .unwrap();
    assert!(
        past_bm25
            .iter()
            .any(|h| h.row.values[0] == Value::Int64(3)),
        "time-travel snapshot tau_before must still see node 3 before deletion"
    );

    // Verify full Graph 3-hop traversal reaches hot node 999 across cold (1->2->4) + hot (4->999)
    let path = node
        .engine
        .graph_shortest_path("dst_kg", 1, 999, 4, EdgeDirection::Out, None, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(path.node_ids, vec![1, 2, 4, 999]);
}
