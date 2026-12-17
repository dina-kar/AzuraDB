use std::sync::Arc;
use std::time::Instant;

use pgwire::api::client::auth::DefaultStartupHandler;
use pgwire::api::client::query::DefaultSimpleQueryHandler;
use pgwire::tokio::client::PgWireClient;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use asura_compute::TwoPathDispatcher;
use asura_core::{
    ColumnDef, ColumnType, IsolationLevel, Row, TableSchema, Value,
};
use asura_server::{AsuraClusterConfig, AsuraClusterNode};
use asura_storage::{BlockedBloomFilter, CompactRibbonFilter};

use crate::metrics::LatencyStats;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointLookupPathRow {
    pub path_name: String,
    pub queries: u64,
    pub throughput_qps: f64,
    pub latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterBenchRow {
    pub filter_type: String,
    pub num_keys: usize,
    pub memory_bytes: usize,
    pub bits_per_key: f64,
    pub empirical_fpr_pct: f64,
    pub build_ms: f64,
    pub probe_mops: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OltpFastPathBenchReport {
    pub point_lookups: Vec<PointLookupPathRow>,
    pub filters: Vec<FilterBenchRow>,
}

pub async fn run_oltp_fastpath_benchmarks(quick: bool) -> anyhow::Result<OltpFastPathBenchReport> {
    let num_rows = if quick { 5_000i64 } else { 20_000i64 };
    let num_queries = if quick { 400u64 } else { 1_500u64 };

    let node = AsuraClusterNode::start(
        AsuraClusterConfig {
            wal_window_us: 200,
            oltp_mem_mb: 128,
            olap_mem_mb: 128,
            run_cas_gate: false,
            ..Default::default()
        },
        true,
    )
    .await?;

    let schema = TableSchema {
        table_id: 1,
        name: "users".into(),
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
                name: "score".into(),
                col_type: ColumnType::Int64,
                nullable: false,
            },
        ],
        primary_key: vec!["id".into()],
        order_by: vec!["tenant".into(), "id".into()],
        text_index_columns: vec![],
        vector_index_columns: vec![],
        secondary_indexes: vec![],
        append_only: false,
    };
    node.engine.register_table(schema.clone()).await?;

    // Bulk load rows in chunks and flush into L0 + L1 SSTables (with Blocked Bloom & Ribbon filters)
    for chunk_start in (0..num_rows).step_by(2_000) {
        let mut tx = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
        for id in chunk_start..(chunk_start + 2_000).min(num_rows) {
            node.engine.buffer_upsert(
                &mut tx,
                &schema,
                Row::new(vec![
                    Value::Int64(id),
                    Value::Utf8(format!("tenant_{}", id % 64)),
                    Value::Int64(id * 10),
                ]),
            )?;
        }
        node.engine.commit_tx(tx).await?;
        node.flusher.flush_once().await?;
    }
    node.compactor.compact_l0_to_l1().await?;

    let mut point_lookups = Vec::new();
    let mut rng = StdRng::seed_from_u64(1337);
    let sample_ids: Vec<i64> = (0..num_queries)
        .map(|_| rng.random_range(0..num_rows))
        .collect();

    // Path 1: DataFusion 56 Full SQL Planner (target_partitions = 4)
    {
        let df_samples = num_queries.min(200);
        let mut hist = LatencyStats::new_hist();
        let start = Instant::now();
        for &id in &sample_ids[..df_samples as usize] {
            let t0 = Instant::now();
            let batches = node
                .engine
                .execute_olap_sql(&format!("SELECT id, score FROM users WHERE id = {id}"), 4)
                .await?;
            assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let elapsed = start.elapsed().as_secs_f64();
        point_lookups.push(PointLookupPathRow {
            path_name: "DataFusion Full Planner (4 partitions)".into(),
            queries: df_samples,
            throughput_qps: df_samples as f64 / elapsed,
            latency: LatencyStats::from_hist(&hist),
        });
    }

    // Path 2: DataFusion 56 Tuned Single-Partition SQL (target_partitions = 1, reused SessionContext)
    {
        let df_samples = num_queries.min(300);
        let ctx = node.engine.create_datafusion_context(1, None)?;
        let mut hist = LatencyStats::new_hist();
        let start = Instant::now();
        for &id in &sample_ids[..df_samples as usize] {
            let t0 = Instant::now();
            let batches = ctx
                .sql(&format!("SELECT id, score FROM users WHERE id = {id}"))
                .await?
                .collect()
                .await?;
            assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let elapsed = start.elapsed().as_secs_f64();
        point_lookups.push(PointLookupPathRow {
            path_name: "DataFusion Single-Partition Reused Ctx".into(),
            queries: df_samples,
            throughput_qps: df_samples as f64 / elapsed,
            latency: LatencyStats::from_hist(&hist),
        });
    }

    // Path 3: AsuraDB Two-Path FastPlan Bypass (Compiled SQL template + foyer + Ribbon/Bloom + Sparse Index)
    {
        let dispatcher = TwoPathDispatcher::new(Arc::clone(&node.engine));
        // Warm foyer cache + template cache once
        let mut dummy_tx = None;
        for &id in &sample_ids[..sample_ids.len().min(50)] {
            let _ = dispatcher
                .execute("SELECT id, score FROM users WHERE id = $1", &[Value::Int64(id)], &mut dummy_tx)
                .await?;
        }

        let mut hist = LatencyStats::new_hist();
        let start = Instant::now();
        for &id in &sample_ids {
            let t0 = Instant::now();
            let res = dispatcher
                .execute(
                    "SELECT id, score FROM users WHERE id = $1",
                    &[Value::Int64(id)],
                    &mut dummy_tx,
                )
                .await?;
            match res {
                asura_compute::QueryResult::Rows { batches, fast_path_used } => {
                    assert!(fast_path_used);
                    assert_eq!(batches.len(), 1);
                }
                _ => unreachable!(),
            }
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let elapsed = start.elapsed().as_secs_f64();
        point_lookups.push(PointLookupPathRow {
            path_name: "AsuraDB FastPlan Bypass (In-Process + foyer)".into(),
            queries: num_queries,
            throughput_qps: num_queries as f64 / elapsed,
            latency: LatencyStats::from_hist(&hist),
        });
    }

    // Path 4: End-to-End TCP pgwire 0.43 Client Point Lookups (FastPlan over PostgreSQL wire)
    {
        let pg_port = node.pg_addr.unwrap().port();
        let pg_cfg = Arc::new(
            format!("host=127.0.0.1 port={pg_port} user=asura dbname=asura")
                .parse()
                .unwrap(),
        );
        let mut client =
            PgWireClient::connect(pg_cfg, DefaultStartupHandler::new(), None).await?;
        let wire_samples = num_queries.min(600);
        let mut hist = LatencyStats::new_hist();
        let start = Instant::now();
        for &id in &sample_ids[..wire_samples as usize] {
            let t0 = Instant::now();
            let mut res = client
                .simple_query(
                    DefaultSimpleQueryHandler::new(),
                    &format!("SELECT id, score FROM users WHERE id = {id}"),
                )
                .await?;
            let mut dr = res.remove(0).into_data_rows_reader();
            assert!(dr.next_row().is_some());
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let elapsed = start.elapsed().as_secs_f64();
        point_lookups.push(PointLookupPathRow {
            path_name: "End-to-End TCP pgwire FastPlan".into(),
            queries: wire_samples,
            throughput_qps: wire_samples as f64 / elapsed,
            latency: LatencyStats::from_hist(&hist),
        });
    }

    // Filter Microbenchmark: L0 Blocked Bloom (10 bpk) vs L1 Compact Ribbon (7-bit result ~7.25 bpk)
    let filter_n = if quick { 50_000usize } else { 200_000usize };
    let keys: Vec<Vec<u8>> = (0..filter_n)
        .map(|i| format!("pk:{i:010}").into_bytes())
        .collect();
    let key_refs: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
    let probe_misses: Vec<Vec<u8>> = (filter_n..(filter_n + 100_000))
        .map(|i| format!("pk:{i:010}").into_bytes())
        .collect();

    let mut filters = Vec::new();
    {
        let t0 = Instant::now();
        let bloom = BlockedBloomFilter::build(&key_refs, 10);
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut fp = 0usize;
        for p in &probe_misses {
            if bloom.may_contain(p) {
                fp += 1;
            }
        }
        let probe_s = t1.elapsed().as_secs_f64();
        filters.push(FilterBenchRow {
            filter_type: "L0 Blocked Bloom (10 bits/key)".into(),
            num_keys: filter_n,
            memory_bytes: bloom.size_bytes(),
            bits_per_key: bloom.bits_per_key(),
            empirical_fpr_pct: (fp as f64 / probe_misses.len() as f64) * 100.0,
            build_ms,
            probe_mops: (probe_misses.len() as f64 / 1_000_000.0) / probe_s,
        });
    }

    {
        let t0 = Instant::now();
        let ribbon = CompactRibbonFilter::build(&key_refs, 7);
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut fp = 0usize;
        for p in &probe_misses {
            if ribbon.may_contain(p) {
                fp += 1;
            }
        }
        let probe_s = t1.elapsed().as_secs_f64();
        filters.push(FilterBenchRow {
            filter_type: "L1 Compact Ribbon (GF(2) 7-bit)".into(),
            num_keys: filter_n,
            memory_bytes: ribbon.size_bytes(),
            bits_per_key: ribbon.bits_per_key(),
            empirical_fpr_pct: (fp as f64 / probe_misses.len() as f64) * 100.0,
            build_ms,
            probe_mops: (probe_misses.len() as f64 / 1_000_000.0) / probe_s,
        });
    }

    Ok(OltpFastPathBenchReport {
        point_lookups,
        filters,
    })
}
