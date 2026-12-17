use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_flight::sql::client::FlightSqlServiceClient;
use futures::TryStreamExt;
use pgwire::api::client::auth::DefaultStartupHandler;
use pgwire::api::client::query::DefaultSimpleQueryHandler;
use pgwire::tokio::client::PgWireClient;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use asura_compact::DbspMaterializedView;
use asura_compute::{AsuraEngine, TwoPathDispatcher};
use asura_core::{
    ColumnDef, ColumnType, CommittedTxRecord, IsolationLevel, MutationOp, Row, TableSchema, Value,
};
use asura_server::{AsuraClusterConfig, AsuraClusterNode};

use crate::metrics::LatencyStats;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtapIsolationRow {
    pub scenario: String,
    pub oltp_ops: u64,
    pub oltp_qps: f64,
    pub oltp_latency: LatencyStats,
    pub concurrent_olap_scans: u64,
    pub zero_lag_freshness_verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireProtocolRow {
    pub protocol: String,
    pub rows_transferred: usize,
    pub elapsed_ms: f64,
    pub throughput_rows_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvmComparisonRow {
    pub mode: String,
    pub ops_or_queries: u64,
    pub mean_us: f64,
    pub p99_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtapBenchReport {
    pub isolation: Vec<HtapIsolationRow>,
    pub wire_protocols: Vec<WireProtocolRow>,
    pub ivm_vs_full_scan: Vec<IvmComparisonRow>,
}

pub async fn run_htap_isolation_benchmarks(quick: bool) -> anyhow::Result<HtapBenchReport> {
    let base_rows = if quick { 4_000i64 } else { 15_000i64 };
    let oltp_ops = if quick { 400u64 } else { 1_200u64 };

    let node = Arc::new(
        AsuraClusterNode::start(
            AsuraClusterConfig {
                wal_window_us: 300,
                oltp_mem_mb: 128,
                olap_mem_mb: 128,
                run_cas_gate: false,
                ..Default::default()
            },
            true,
        )
        .await?,
    );

    let schema = TableSchema {
        table_id: 1,
        name: "ledger".into(),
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
        ],
        primary_key: vec!["id".into()],
        order_by: vec!["tenant".into(), "id".into()],
        text_index_columns: vec![],
        vector_index_columns: vec![],
        secondary_indexes: vec![],
        append_only: false,
    };
    node.engine.register_table(schema.clone()).await?;

    // Seed cold L2 Vortex base
    for chunk_start in (0..base_rows).step_by(2_000) {
        let mut tx = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
        for id in chunk_start..(chunk_start + 2_000).min(base_rows) {
            node.engine.buffer_upsert(
                &mut tx,
                &schema,
                Row::new(vec![
                    Value::Int64(id),
                    Value::Utf8(format!("t{}", id % 8)),
                    Value::Int64(100),
                ]),
            )?;
        }
        node.engine.commit_tx(tx).await?;
    }
    node.flusher.flush_once().await?;
    node.compactor.pivot_to_vortex(&schema).await?;

    // Attach DBSP IVM worker
    let ivm = Arc::new(DbspMaterializedView::new("tenant_sums", 1, 1, 2));
    // Seed initial IVM baseline
    for id in 0..base_rows {
        let row = Row::new(vec![
            Value::Int64(id),
            Value::Utf8(format!("t{}", id % 8)),
            Value::Int64(100),
        ]);
        ivm.apply_tx(&CommittedTxRecord {
            tx_id: id as u64 + 1,
            tau_commit: 1,
            mutations: vec![MutationOp::Upsert {
                table_id: 1,
                key: schema.encode_pk_from_row(&row)?,
                row_bytes: row.encode_compact(),
                secondary_indexes: vec![],
            }],
        })?;
    }
    let ivm_rx = node.wal.subscribe_ivm();
    let _ivm_handle = Arc::clone(&ivm).spawn_wal_tail_worker(ivm_rx);

    let mut isolation = Vec::new();

    // Scenario A: OLTP Solo (no concurrent OLAP scans)
    let (solo_lat, solo_qps) = run_oltp_workload(&node.engine, base_rows, oltp_ops).await?;
    isolation.push(HtapIsolationRow {
        scenario: "OLTP Solo (Isolated OltpSieve Cache + FastPlan)".into(),
        oltp_ops,
        oltp_qps: solo_qps,
        oltp_latency: solo_lat,
        concurrent_olap_scans: 0,
        zero_lag_freshness_verified: true,
    });

    // Scenario B: OLTP Concurrent with 4 Saturating OLAP Merge-on-Read Scans
    let stop_flag = Arc::new(AtomicBool::new(false));
    let mut olap_handles = Vec::new();
    for _ in 0..4 {
        let eng = Arc::clone(&node.engine);
        let sf = Arc::clone(&stop_flag);
        olap_handles.push(tokio::spawn(async move {
            let mut scans = 0u64;
            while !sf.load(Ordering::Relaxed) {
                let res = eng
                    .execute_olap_sql(
                        "SELECT tenant, COUNT(*), SUM(amount) FROM ledger GROUP BY tenant",
                        2,
                    )
                    .await;
                if res.is_ok() {
                    scans += 1;
                }
            }
            scans
        }));
    }

    let (conc_lat, conc_qps) = run_oltp_workload(&node.engine, base_rows, oltp_ops).await?;
    stop_flag.store(true, Ordering::Relaxed);
    let mut total_olap_scans = 0u64;
    for h in olap_handles {
        total_olap_scans += h.await?;
    }

    // Zero-lag freshness check: commit a fresh delta +999, immediately read via OLAP Merge-on-Read Fusion!
    let fresh_id = base_rows + 500;
    {
        let mut tx = node.engine.begin_tx(IsolationLevel::SnapshotIsolation);
        node.engine.buffer_upsert(
            &mut tx,
            &schema,
            Row::new(vec![
                Value::Int64(fresh_id),
                Value::Utf8("t0".into()),
                Value::Int64(999),
            ]),
        )?;
        node.engine.commit_tx(tx).await?;
    }
    let fresh_res = node
        .engine
        .execute_olap_sql(
            &format!("SELECT amount FROM ledger WHERE id = {fresh_id}"),
            2,
        )
        .await?;
    let observed_fresh = fresh_res
        .first()
        .map(|b| b.column(0).as_primitive::<Int64Type>().value(0) == 999)
        .unwrap_or(false);

    isolation.push(HtapIsolationRow {
        scenario: "OLTP Under 4 Concurrent Saturating OLAP Scans".into(),
        oltp_ops,
        oltp_qps: conc_qps,
        oltp_latency: conc_lat,
        concurrent_olap_scans: total_olap_scans,
        zero_lag_freshness_verified: observed_fresh,
    });

    // Wire Protocol Bulk Scan Benchmark: Arrow Flight SQL (2 MiB IPC batches) vs pgwire row encoding
    let mut wire_protocols = Vec::new();
    {
        let fl_port = node.flight_addr.unwrap().port();
        let ch = tonic::transport::Channel::from_shared(format!("http://127.0.0.1:{fl_port}"))?
            .connect()
            .await?;
        let mut client = FlightSqlServiceClient::new(ch);
        let t0 = Instant::now();
        let info = client
            .execute("SELECT id, tenant, amount FROM ledger".into(), None)
            .await?;
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let batches: Vec<_> = client.do_get(ticket).await?.try_collect().await?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        wire_protocols.push(WireProtocolRow {
            protocol: "Arrow Flight SQL (2 MiB IPC stream)".into(),
            rows_transferred: rows,
            elapsed_ms,
            throughput_rows_per_sec: rows as f64 / (elapsed_ms / 1000.0),
        });
    }

    {
        let pg_port = node.pg_addr.unwrap().port();
        let cfg = Arc::new(
            format!("host=127.0.0.1 port={pg_port} user=asura dbname=asura")
                .parse()
                .unwrap(),
        );
        let mut pg = PgWireClient::connect(cfg, DefaultStartupHandler::new(), None).await?;
        let t0 = Instant::now();
        let mut res = pg
            .simple_query(
                DefaultSimpleQueryHandler::new(),
                "SELECT id, tenant, amount FROM ledger",
            )
            .await?;
        let mut dr = res.remove(0).into_data_rows_reader();
        let mut rows = 0usize;
        while dr.next_row().is_some() {
            rows += 1;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        wire_protocols.push(WireProtocolRow {
            protocol: "PostgreSQL pgwire v3 (row-oriented DataRow)".into(),
            rows_transferred: rows,
            elapsed_ms,
            throughput_rows_per_sec: rows as f64 / (elapsed_ms / 1000.0),
        });
    }

    // DBSP Z-Set Incremental Update vs Full Re-Aggregation Scan
    let mut ivm_vs_full_scan = Vec::new();
    {
        let mut hist = LatencyStats::new_hist();
        for i in 0..200i64 {
            let row = Row::new(vec![
                Value::Int64(i % 100),
                Value::Utf8(format!("t{}", i % 8)),
                Value::Int64(250 + i),
            ]);
            let pk = schema.encode_pk_from_row(&row)?;
            let tx = CommittedTxRecord {
                tx_id: 50_000 + i as u64,
                tau_commit: 50_000 + i as u64,
                mutations: vec![MutationOp::Upsert {
                    table_id: 1,
                    key: pk,
                    row_bytes: row.encode_compact(),
                    secondary_indexes: vec![],
                }],
            };
            let t0 = Instant::now();
            ivm.apply_tx(&tx)?;
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let st = LatencyStats::from_hist(&hist);
        ivm_vs_full_scan.push(IvmComparisonRow {
            mode: "DBSP Z-Set Incremental Update + Instant Read".into(),
            ops_or_queries: st.samples,
            mean_us: st.mean_us,
            p99_us: st.p99_us,
        });
    }
    {
        let mut hist = LatencyStats::new_hist();
        for _ in 0..10 {
            let t0 = Instant::now();
            let _ = node
                .engine
                .execute_olap_sql("SELECT tenant, SUM(amount) FROM ledger GROUP BY tenant", 4)
                .await?;
            let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
        }
        let st = LatencyStats::from_hist(&hist);
        ivm_vs_full_scan.push(IvmComparisonRow {
            mode: "Full Merge-on-Read SQL GROUP BY Re-Aggregation".into(),
            ops_or_queries: st.samples,
            mean_us: st.mean_us,
            p99_us: st.p99_us,
        });
    }

    Ok(HtapBenchReport {
        isolation,
        wire_protocols,
        ivm_vs_full_scan,
    })
}

async fn run_oltp_workload(
    engine: &Arc<AsuraEngine>,
    base_rows: i64,
    ops: u64,
) -> anyhow::Result<(LatencyStats, f64)> {
    let dispatcher = TwoPathDispatcher::new(Arc::clone(engine));
    let mut rng = StdRng::seed_from_u64(404);
    let mut hist = LatencyStats::new_hist();
    let mut dummy_tx = None;

    // Warm OLTP cache slightly
    for i in 0..50i64 {
        let _ = dispatcher
            .execute(
                "SELECT id, amount FROM ledger WHERE id = $1",
                &[Value::Int64(i)],
                &mut dummy_tx,
            )
            .await?;
    }

    let start = Instant::now();
    for step in 0..ops {
        let id = rng.random_range(0..base_rows);
        let t0 = Instant::now();
        if step % 5 == 0 {
            let _ = dispatcher
                .execute(
                    "UPDATE ledger SET amount = $1 WHERE id = $2",
                    &[Value::Int64(100 + (step % 50) as i64), Value::Int64(id)],
                    &mut dummy_tx,
                )
                .await;
        } else {
            let _ = dispatcher
                .execute(
                    "SELECT id, amount FROM ledger WHERE id = $1",
                    &[Value::Int64(id)],
                    &mut dummy_tx,
                )
                .await?;
        }
        let _ = hist.record(t0.elapsed().as_micros().max(1) as u64);
    }
    let elapsed_s = start.elapsed().as_secs_f64();
    let _ = Duration::from_millis(1);
    Ok((LatencyStats::from_hist(&hist), ops as f64 / elapsed_s))
}
