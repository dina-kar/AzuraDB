use std::sync::Arc;
use std::time::{Duration, Instant};

use object_store::memory::InMemory;
use serde::{Deserialize, Serialize};

use asura_commit::{
    AdjudicatorCluster, AdjudicatorConfig, ConsolidatedWalAggregator, DualAzExpressWalBackend,
    LocalNvmeWalBackend, ObjectStoreWalBackend, WalAggregatorConfig, WalBackend, WalFrame,
};
use asura_core::{
    ClockProvider, CommitRequest, CommittedTxRecord, IsolationLevel, MutationOp,
    SimulatedTrueTimeClock,
};
use asura_storage::{InstrumentedObjectStore, StorageTierProfile};

use crate::metrics::LatencyStats;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalTierBenchRow {
    pub mode: String,
    pub tier: String,
    pub window_ms: f64,
    pub total_txs: u64,
    pub elapsed_ms: f64,
    pub throughput_tps: f64,
    pub puts_issued: u64,
    pub puts_per_1k_tx: f64,
    pub compression_ratio: f64,
    pub latency: LatencyStats,
    pub modeled_monthly_api_cost_at_50k_tps_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalBenchReport {
    pub rows: Vec<WalTierBenchRow>,
    pub cold_replay_txs: usize,
    pub cold_replay_ms: f64,
    pub cold_replay_tx_per_sec: f64,
}

fn make_sample_mutations(i: u64) -> Vec<MutationOp> {
    let mut key = Vec::with_capacity(17);
    key.push(((i % 64) * 4) as u8);
    key.extend_from_slice(&i.to_be_bytes());
    key.extend_from_slice(&(i.wrapping_mul(31)).to_be_bytes());
    vec![MutationOp::Upsert {
        table_id: 1,
        key,
        row_bytes: vec![0xAB; 240], // ~256B compressed target payload per tx
        secondary_indexes: vec![],
    }]
}

pub async fn run_wal_benchmarks(quick: bool) -> anyhow::Result<WalBenchReport> {
    let mut rows = Vec::new();
    let tx_count = if quick { 2_000u64 } else { 8_000u64 };
    let concurrency = 32usize;

    // 1. Baseline: Naive Per-Shard Independent WAL Flushing (8 shards flushing independently every window)
    {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let mut shard_wals = Vec::new();
        for s in 0..8 {
            let backend = Arc::new(ObjectStoreWalBackend::new(
                Arc::clone(&store),
                format!("per_shard_{s}"),
            ));
            shard_wals.push(ConsolidatedWalAggregator::start(
                WalAggregatorConfig {
                    num_streams: 1,
                    flush_window: Duration::from_millis(5),
                    max_batch_txs: 256,
                    epoch: 1,
                },
                backend,
            ));
        }
        let clock = Arc::new(SimulatedTrueTimeClock::new(40));
        let start = Instant::now();
        let mut hist = LatencyStats::new_hist();

        let per_worker = tx_count / concurrency as u64;
        let mut handles = Vec::with_capacity(concurrency);
        for w in 0..concurrency {
            let wals = shard_wals.clone();
            let clk = Arc::clone(&clock);
            handles.push(tokio::spawn(async move {
                let mut local_h = LatencyStats::new_hist();
                for j in 0..per_worker {
                    let id = w as u64 * per_worker + j + 1;
                    let shard_idx = (id as usize) % 8;
                    let t0 = Instant::now();
                    let ts = clk.assign_commit_timestamp(id);
                    wals[shard_idx]
                        .append_commit(CommittedTxRecord {
                            tx_id: id,
                            tau_commit: ts,
                            mutations: make_sample_mutations(id),
                        })
                        .await
                        .unwrap();
                    let _ = local_h.record(t0.elapsed().as_micros().max(1) as u64);
                }
                local_h
            }));
        }
        for h in handles {
            hist.add(&h.await?)?;
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let snap = store.metrics().snapshot();
        let total_done = per_worker * concurrency as u64;
        let puts_per_tx = snap.puts as f64 / total_done as f64;
        // Extrapolate modeled monthly WAL PUTs at 50k TPS (129.6B txs/month)
        let monthly_txs_50k = 50_000.0 * 86_400.0 * 30.0;
        let modeled_monthly_cost =
            (monthly_txs_50k * puts_per_tx / 1000.0) * StorageTierProfile::S3Standard.put_cost_per_1k_usd();

        rows.push(WalTierBenchRow {
            mode: "Per-Shard (8 Independent Streams)".into(),
            tier: "S3 Standard Model (zero-RTT local)".into(),
            window_ms: 5.0,
            total_txs: total_done,
            elapsed_ms,
            throughput_tps: total_done as f64 / (elapsed_ms / 1000.0),
            puts_issued: snap.puts,
            puts_per_1k_tx: puts_per_tx * 1000.0,
            compression_ratio: 1.0,
            latency: LatencyStats::from_hist(&hist),
            modeled_monthly_api_cost_at_50k_tps_usd: modeled_monthly_cost,
        });
    }

    // 2. Consolidated WAL Aggregator (1 Stream, 5ms & 2ms) on InMemory & Simulated Cloud RTTs
    for (label, tier, sim_rtt, window_us, dual_az) in [
        ("Consolidated (1 Stream, 5ms)", StorageTierProfile::S3Standard, false, 5_000u64, false),
        ("Consolidated (1 Stream, 2ms)", StorageTierProfile::S3Standard, false, 2_000u64, false),
        ("Consolidated Dual-AZ Express (5ms)", StorageTierProfile::S3ExpressOneZone { dual_az: true }, false, 5_000u64, true),
        ("Consolidated S3 Standard (Sim RTT 22ms)", StorageTierProfile::S3Standard, true, 5_000u64, false),
        ("Consolidated S3 Express 2-AZ (Sim RTT 4.5ms)", StorageTierProfile::S3ExpressOneZone { dual_az: true }, true, 5_000u64, true),
    ] {
        let local_tx_count = if sim_rtt { 1_024u64 } else { tx_count };
        let store1 = if sim_rtt {
            Arc::new(InstrumentedObjectStore::with_simulated_latency(
                Arc::new(InMemory::new()),
                tier.modeled_put_rtt(),
                tier.modeled_get_rtt(),
            ))
        } else {
            Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())))
        };
        let store2 = if sim_rtt {
            Arc::new(InstrumentedObjectStore::with_simulated_latency(
                Arc::new(InMemory::new()),
                tier.modeled_put_rtt(),
                tier.modeled_get_rtt(),
            ))
        } else {
            Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())))
        };

        let backend: Arc<dyn WalBackend> = if dual_az {
            Arc::new(DualAzExpressWalBackend::new(
                Arc::clone(&store1),
                Arc::clone(&store2),
                "wal_bench",
            ))
        } else {
            Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store1), "wal_bench"))
        };

        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(window_us),
                max_batch_txs: 256,
                epoch: 1,
            },
            backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(40));
        let cluster = Arc::new(AdjudicatorCluster::new(
            AdjudicatorConfig {
                num_shards: 8,
                ..Default::default()
            },
            clock,
            Arc::clone(&wal),
        ));

        let start = Instant::now();
        let mut hist = LatencyStats::new_hist();
        let per_worker = local_tx_count / concurrency as u64;
        let mut handles = Vec::with_capacity(concurrency);
        for w in 0..concurrency {
            let cl = Arc::clone(&cluster);
            handles.push(tokio::spawn(async move {
                let mut local_h = LatencyStats::new_hist();
                for j in 0..per_worker {
                    let id = w as u64 * per_worker + j + 1;
                    let t0 = Instant::now();
                    let (tx_id, tau_start) = cl.begin_tx();
                    cl.commit(CommitRequest {
                        tx_id,
                        tau_start,
                        isolation: IsolationLevel::SnapshotIsolation,
                        mutations: make_sample_mutations(id),
                        read_set: vec![],
                        fk_assertions: vec![],
                    })
                    .await
                    .unwrap();
                    let _ = local_h.record(t0.elapsed().as_micros().max(1) as u64);
                }
                local_h
            }));
        }
        for h in handles {
            hist.add(&h.await?)?;
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let snap1 = store1.metrics().snapshot();
        let total_done = per_worker * concurrency as u64;
        let wm = wal.metrics();
        let uncomp = wm.uncompressed_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64;
        let comp = wm.compressed_bytes.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;

        // Modeled API cost at 50k TPS for this window (1 stream = 1,000 / window_ms PUTs/s!)
        let flushes_per_sec = 1000.0 / (window_us as f64 / 1000.0);
        let monthly_puts_50k = flushes_per_sec * 86_400.0 * 30.0;
        let modeled_monthly_cost =
            (monthly_puts_50k / 1000.0) * tier.put_cost_per_1k_usd();

        rows.push(WalTierBenchRow {
            mode: label.into(),
            tier: format!("{tier:?}"),
            window_ms: window_us as f64 / 1000.0,
            total_txs: total_done,
            elapsed_ms,
            throughput_tps: total_done as f64 / (elapsed_ms / 1000.0),
            puts_issued: snap1.puts,
            puts_per_1k_tx: (snap1.puts as f64 / total_done as f64) * 1000.0,
            compression_ratio: uncomp / comp,
            latency: LatencyStats::from_hist(&hist),
            modeled_monthly_api_cost_at_50k_tps_usd: modeled_monthly_cost,
        });
    }

    // 3. Local NVMe fdatasync WAL (0.5 ms window) + Soft-State Cold Replay Benchmark
    let tmp = tempfile::tempdir()?;
    let nvme_backend = Arc::new(LocalNvmeWalBackend::open(tmp.path(), true)?);
    let nvme_wal = ConsolidatedWalAggregator::start(
        WalAggregatorConfig {
            num_streams: 1,
            flush_window: Duration::from_micros(500),
            max_batch_txs: 256,
            epoch: 1,
        },
        nvme_backend,
    );
    let clock = Arc::new(SimulatedTrueTimeClock::new(40));
    let cluster = Arc::new(AdjudicatorCluster::new(
        AdjudicatorConfig {
            num_shards: 8,
            ..Default::default()
        },
        clock,
        Arc::clone(&nvme_wal),
    ));

    let nvme_txs = if quick { 1_024u64 } else { 4_096u64 };
    let per_worker = nvme_txs / concurrency as u64;
    let start = Instant::now();
    let mut hist = LatencyStats::new_hist();
    let mut handles = Vec::with_capacity(concurrency);
    for w in 0..concurrency {
        let cl = Arc::clone(&cluster);
        handles.push(tokio::spawn(async move {
            let mut local_h = LatencyStats::new_hist();
            for j in 0..per_worker {
                let id = w as u64 * per_worker + j + 1;
                let t0 = Instant::now();
                let (tx_id, tau_start) = cl.begin_tx();
                cl.commit(CommitRequest {
                    tx_id,
                    tau_start,
                    isolation: IsolationLevel::SnapshotIsolation,
                    mutations: make_sample_mutations(id),
                    read_set: vec![],
                    fk_assertions: vec![],
                })
                .await
                .unwrap();
                let _ = local_h.record(t0.elapsed().as_micros().max(1) as u64);
            }
            local_h
        }));
    }
    for h in handles {
        hist.add(&h.await?)?;
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let total_done = per_worker * concurrency as u64;
    let wm = nvme_wal.metrics();
    let uncomp = wm.uncompressed_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64;
    let comp = wm.compressed_bytes.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;

    rows.push(WalTierBenchRow {
        mode: "Consolidated Local NVMe fdatasync (0.5ms)".into(),
        tier: "Local NVMe Raft-style Journal".into(),
        window_ms: 0.5,
        total_txs: total_done,
        elapsed_ms,
        throughput_tps: total_done as f64 / (elapsed_ms / 1000.0),
        puts_issued: wm.total_batches.load(std::sync::atomic::Ordering::Relaxed),
        puts_per_1k_tx: (wm.total_batches.load(std::sync::atomic::Ordering::Relaxed) as f64
            / total_done as f64)
            * 1000.0,
        compression_ratio: uncomp / comp,
        latency: LatencyStats::from_hist(&hist),
        modeled_monthly_api_cost_at_50k_tps_usd: 0.0,
    });

    // Benchmark Adjudicator Soft-State Cold Replay from NVMe WAL
    let replay_start = Instant::now();
    let (replayed_txs, _) = cluster.cold_replay_from_wal().await?;
    let replay_ms = replay_start.elapsed().as_secs_f64() * 1000.0;
    let _ = std::any::type_name::<WalFrame>();

    Ok(WalBenchReport {
        rows,
        cold_replay_txs: replayed_txs,
        cold_replay_ms: replay_ms,
        cold_replay_tx_per_sec: replayed_txs as f64 / (replay_ms / 1000.0),
    })
}
