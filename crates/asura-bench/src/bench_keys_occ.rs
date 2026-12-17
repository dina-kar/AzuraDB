use std::sync::Arc;
use std::time::{Duration, Instant};

use object_store::memory::InMemory;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use asura_commit::{
    AdjudicatorCluster, AdjudicatorConfig, ConsolidatedWalAggregator, ObjectStoreWalBackend,
    WalAggregatorConfig,
};
use asura_core::{
    AsuraError, CommitRequest, IsolationLevel, MutationOp, MvccKey, PRIMARY_INDEX_ID,
    PrimaryKeyStrategy, ShardPartitioner, SimulatedTrueTimeClock,
};
use asura_storage::{
    CachePoolKind, FoyerBlockCache, FoyerCacheConfig, InstrumentedObjectStore, SstEntry, SstLevel,
    SstReader, SstWriter,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyStrategyBenchRow {
    pub strategy: String,
    pub total_keys: usize,
    pub num_shards: usize,
    pub max_shard_keys: usize,
    pub min_shard_keys: usize,
    pub shard_skew_ratio: f64,
    pub sst_blocks_touched_for_recent_500_reads: usize,
    pub cache_hit_rate_on_working_set: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccContentionRow {
    pub workload: String,
    pub shards_per_tx: usize,
    pub total_attempts: u64,
    pub committed: u64,
    pub conflicts_40001: u64,
    pub conflict_rate_pct: f64,
    pub throughput_tps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeysOccBenchReport {
    pub key_strategies: Vec<KeyStrategyBenchRow>,
    pub occ_contention: Vec<OccContentionRow>,
}

pub async fn run_keys_and_occ_benchmarks(quick: bool) -> anyhow::Result<KeysOccBenchReport> {
    let total_keys = if quick { 8_000 } else { 20_000 };
    let num_shards = 8usize;
    let partitioner = ShardPartitioner::new(num_shards);
    let mut key_strategies = Vec::new();

    for (name, strat) in [
        ("Sequential (BIGSERIAL)", PrimaryKeyStrategy::Sequential),
        ("Random UUIDv4", PrimaryKeyStrategy::UuidV4),
        (
            "Bucketed UUIDv7 (64 buckets)",
            PrimaryKeyStrategy::BucketedUuidV7 { buckets: 64 },
        ),
    ] {
        let mut shard_counts = vec![0usize; num_shards];
        let mut generated_keys = Vec::with_capacity(total_keys);
        for i in 0..total_keys as u64 {
            let k = strat.generate_key(i, i % 1024);
            shard_counts[partitioner.shard_for_key(&k)] += 1;
            generated_keys.push(k);
        }

        let max_shard = *shard_counts.iter().max().unwrap();
        let min_shard = *shard_counts.iter().min().unwrap();
        let ideal = total_keys as f64 / num_shards as f64;
        let skew = max_shard as f64 / ideal;

        // Build 4 SSTs across chronological chunks and measure foyer block cache locality
        // when probing the most recent 500 keys (constrained tiny memory cache = 512 KiB!).
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                name: format!("keybench-{name}"),
                pool_kind: CachePoolKind::OltpSieve,
                memory_capacity_bytes: 512 * 1024,
                disk_capacity_bytes: 16 * 1024 * 1024,
                ..Default::default()
            })
            .await?,
        );

        let chunk_size = total_keys / 4;
        let mut readers = Vec::new();
        for (c_idx, chunk) in generated_keys.chunks(chunk_size).enumerate() {
            let entries: Vec<SstEntry> = chunk
                .iter()
                .enumerate()
                .map(|(j, k)| SstEntry {
                    mvcc_key: MvccKey::encode(1, PRIMARY_INDEX_ID, k, (c_idx * 1000 + j + 1) as u64),
                    value: Some(vec![0x55; 128]),
                })
                .collect();
            let path = object_store::path::Path::from(format!("kb/sst_{c_idx}.sst"));
            let (_footer, sz) =
                SstWriter::write_to_store(&store, &path, &entries, SstLevel::L0).await?;
            readers.push(
                SstReader::open(Arc::clone(&store), Arc::clone(&cache), path, sz as u64).await?,
            );
        }

        store.metrics().reset();
        let recent_start = total_keys - 500;
        for k in &generated_keys[recent_start..] {
            let pref = MvccKey::encode_prefix(1, PRIMARY_INDEX_ID, k);
            for r in readers.iter().rev() {
                if let Some(Some(_)) = r
                    .get_mvcc(Arc::clone(&store), Arc::clone(&cache), &pref, u64::MAX)
                    .await?
                {
                    break;
                }
            }
        }
        let gets_miss = store.metrics().snapshot().gets;

        // Re-read the same 500 recent keys + 500 warm queries to measure cache hit rate
        for k in &generated_keys[recent_start..] {
            let pref = MvccKey::encode_prefix(1, PRIMARY_INDEX_ID, k);
            for r in readers.iter().rev() {
                if let Some(Some(_)) = r
                    .get_mvcc(Arc::clone(&store), Arc::clone(&cache), &pref, u64::MAX)
                    .await?
                {
                    break;
                }
            }
        }

        key_strategies.push(KeyStrategyBenchRow {
            strategy: name.into(),
            total_keys,
            num_shards,
            max_shard_keys: max_shard,
            min_shard_keys: min_shard,
            shard_skew_ratio: skew,
            sst_blocks_touched_for_recent_500_reads: gets_miss as usize,
            cache_hit_rate_on_working_set: cache.stats().hit_rate(),
        });
    }

    // Benchmark Single-Shard vs Multi-Shard Forwarded 2PC OCC under Uniform & Skewed Contention
    let mut occ_contention = Vec::new();
    for (workload, shards_per_tx, keyspace_size) in [
        ("Single-Shard Uniform (1M keys)", 1usize, 1_000_000u64),
        ("Multi-Shard 2PC Uniform (1M keys)", 3usize, 1_000_000u64),
        ("Multi-Shard 2PC Hot Contention (32 keys)", 2usize, 32u64),
    ] {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let backend = Arc::new(ObjectStoreWalBackend::new(store, "occ"));
        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(200),
                max_batch_txs: 256,
                epoch: 1,
            },
            backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(20));
        let cluster = Arc::new(AdjudicatorCluster::new(
            AdjudicatorConfig {
                num_shards: 8,
                ..Default::default()
            },
            clock,
            wal,
        ));

        let workers = 16usize;
        let ops_per_worker = if quick { 100u64 } else { 300u64 };
        let start = Instant::now();
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let cl = Arc::clone(&cluster);
            handles.push(tokio::spawn(async move {
                let mut rng = StdRng::seed_from_u64(900 + w as u64);
                let mut ok = 0u64;
                let mut conflicts = 0u64;
                for _ in 0..ops_per_worker {
                    let (tx_id, tau_start) = cl.begin_tx();
                    let mut muts = Vec::with_capacity(shards_per_tx);
                    for s in 0..shards_per_tx {
                        let raw_id = rng.random_range(0..keyspace_size);
                        // Spread across shards deterministically when shards_per_tx > 1
                        let shard_prefix = ((s * 32) & 0xFF) as u8;
                        let mut k = vec![shard_prefix];
                        k.extend_from_slice(&raw_id.to_be_bytes());
                        muts.push(MutationOp::Upsert {
                            table_id: 1,
                            key: k,
                            row_bytes: vec![1u8; 64],
                            secondary_indexes: vec![],
                        });
                    }
                    match cl
                        .commit(CommitRequest {
                            tx_id,
                            tau_start,
                            isolation: IsolationLevel::SnapshotIsolation,
                            mutations: muts,
                            read_set: vec![],
                            fk_assertions: vec![],
                        })
                        .await
                    {
                        Ok(_) => ok += 1,
                        Err(AsuraError::SerializationConflict(_)) => conflicts += 1,
                        Err(e) => panic!("unexpected err: {e}"),
                    }
                }
                (ok, conflicts)
            }));
        }

        let mut total_ok = 0u64;
        let mut total_conf = 0u64;
        for h in handles {
            let (ok, c) = h.await?;
            total_ok += ok;
            total_conf += c;
        }
        let elapsed_s = start.elapsed().as_secs_f64();
        let attempts = total_ok + total_conf;

        occ_contention.push(OccContentionRow {
            workload: workload.into(),
            shards_per_tx,
            total_attempts: attempts,
            committed: total_ok,
            conflicts_40001: total_conf,
            conflict_rate_pct: (total_conf as f64 / attempts.max(1) as f64) * 100.0,
            throughput_tps: total_ok as f64 / elapsed_s,
        });
    }

    Ok(KeysOccBenchReport {
        key_strategies,
        occ_contention,
    })
}
