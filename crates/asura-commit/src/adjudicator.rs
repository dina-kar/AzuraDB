use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use asura_core::{
    AsuraError, ClockProvider, CommitOutcome, CommitRequest, CommittedTxRecord, IsolationLevel,
    MutationOp, ParentExistsAssertion, Result, ShardPartitioner, TableId, Timestamp,
    TransactionId,
};

use crate::wal::{ConsolidatedWalAggregator, WalFrame};

#[derive(Debug, Clone)]
pub struct AdjudicatorConfig {
    pub num_shards: usize,
    /// Maximum transaction lifetime T_max (default 60s matching Section 2.2).
    pub max_tx_window_us: u64,
    /// Hard OLTP per-transaction row cap (3,000 rows matching Aurora DSQL contract).
    pub max_rows_per_tx: usize,
    /// Hard OLTP per-transaction payload cap (10 MiB).
    pub max_bytes_per_tx: usize,
    /// Lease timeout for multi-shard Forwarded 2PC pending reservations.
    pub prepare_lease_ms: u64,
}

impl Default for AdjudicatorConfig {
    fn default() -> Self {
        Self {
            num_shards: 8,
            max_tx_window_us: 60_000_000,
            max_rows_per_tx: 3_000,
            max_bytes_per_tx: 10 * 1024 * 1024,
            prepare_lease_ms: 200,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardValidateSlice {
    pub tx_id: TransactionId,
    pub tau_start: Timestamp,
    pub isolation: IsolationLevel,
    pub write_keys: Vec<(TableId, Vec<u8>)>,
    pub delete_keys: Vec<(TableId, Vec<u8>)>,
    pub read_keys: Vec<(TableId, Vec<u8>)>,
    pub fk_assertions: Vec<ParentExistsAssertion>,
}

#[derive(Debug, Default)]
pub struct ShardMetrics {
    pub validations: AtomicU64,
    pub commits: AtomicU64,
    pub conflicts: AtomicU64,
    pub timeouts: AtomicU64,
}

#[derive(Debug)]
struct ShardState {
    last_write_ts: HashMap<(TableId, Vec<u8>), Timestamp>,
    last_delete_ts: HashMap<(TableId, Vec<u8>), Timestamp>,
    /// Short-lived optimistic reservation for concurrent multi-shard Forwarded 2PC;
    /// zero orphaned locks because leases auto-expire cleanly after `prepare_lease_ms`.
    pending_reservations: HashMap<(TableId, Vec<u8>), (TransactionId, Instant)>,
    conflict_window_floor: Timestamp,
    max_seen_ts: Timestamp,
}

impl ShardState {
    fn new() -> Self {
        Self {
            last_write_ts: HashMap::new(),
            last_delete_ts: HashMap::new(),
            pending_reservations: HashMap::new(),
            conflict_window_floor: 0,
            max_seen_ts: 0,
        }
    }

    fn prune_expired(&mut self, now_ts: Timestamp, max_tx_window_us: u64) {
        if now_ts > max_tx_window_us {
            let new_floor = now_ts - max_tx_window_us;
            if new_floor > self.conflict_window_floor + 1_000_000 {
                self.conflict_window_floor = new_floor;
                self.last_write_ts.retain(|_, ts| *ts >= new_floor);
                self.last_delete_ts.retain(|_, ts| *ts >= new_floor);
            }
        }
        let now_inst = Instant::now();
        self.pending_reservations
            .retain(|_, (_, exp)| *exp > now_inst);
    }
}

/// Key-range-partitioned OCC Adjudicator Shard (Section 2.2).
#[derive(Debug)]
pub struct AdjudicatorShard {
    pub shard_id: usize,
    config: AdjudicatorConfig,
    state: Mutex<ShardState>,
    metrics: Arc<ShardMetrics>,
}

impl AdjudicatorShard {
    pub fn new(shard_id: usize, config: AdjudicatorConfig) -> Self {
        Self {
            shard_id,
            config,
            state: Mutex::new(ShardState::new()),
            metrics: Arc::new(ShardMetrics::default()),
        }
    }

    pub fn metrics(&self) -> &Arc<ShardMetrics> {
        &self.metrics
    }

    pub fn conflict_entry_count(&self) -> usize {
        self.state.lock().last_write_ts.len()
    }

    pub fn prepare_validate(&self, slice: &ShardValidateSlice, now_ts: Timestamp) -> Result<()> {
        self.metrics.validations.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock();
        st.prune_expired(now_ts, self.config.max_tx_window_us);

        if slice.tau_start < st.conflict_window_floor {
            self.metrics.timeouts.fetch_add(1, Ordering::Relaxed);
            return Err(AsuraError::TransactionTimeout(format!(
                "tau_start {} < conflict_window_floor {} on shard {}",
                slice.tau_start, st.conflict_window_floor, self.shard_id
            )));
        }

        let now_inst = Instant::now();

        // 1. Write-Write OCC check: last_write_ts(k) <= tau_start
        for k in &slice.write_keys {
            if let Some(&last_ts) = st.last_write_ts.get(k)
                && last_ts > slice.tau_start
            {
                self.metrics.conflicts.fetch_add(1, Ordering::Relaxed);
                return Err(AsuraError::SerializationConflict(format!(
                    "write-write conflict on shard {} (last_ts={} > tau_start={})",
                    self.shard_id, last_ts, slice.tau_start
                )));
            }
            if let Some(&(holder_tx, exp)) = st.pending_reservations.get(k)
                && holder_tx != slice.tx_id
                && exp > now_inst
            {
                self.metrics.conflicts.fetch_add(1, Ordering::Relaxed);
                return Err(AsuraError::SerializationConflict(format!(
                    "in-flight write reservation conflict with tx {holder_tx} on shard {}",
                    self.shard_id
                )));
            }
        }

        // 2. Optimistic Foreign-Key Write-Exists check against concurrent DELETEs
        for fk in &slice.fk_assertions {
            let key = (fk.table_id, fk.parent_key.clone());
            if let Some(&del_ts) = st.last_delete_ts.get(&key)
                && del_ts > slice.tau_start
            {
                self.metrics.conflicts.fetch_add(1, Ordering::Relaxed);
                return Err(AsuraError::SerializationConflict(format!(
                    "FK Write-Exists conflict against concurrent DELETE on shard {}",
                    self.shard_id
                )));
            }
        }

        // 3. Opt-in SERIALIZABLE Read-Write validation
        if slice.isolation == IsolationLevel::Serializable {
            for r in &slice.read_keys {
                if let Some(&last_ts) = st.last_write_ts.get(r)
                    && last_ts > slice.tau_start
                {
                    self.metrics.conflicts.fetch_add(1, Ordering::Relaxed);
                    return Err(AsuraError::SerializationConflict(format!(
                        "SERIALIZABLE read-write conflict on shard {}",
                        self.shard_id
                    )));
                }
                if let Some(&(holder_tx, exp)) = st.pending_reservations.get(r)
                    && holder_tx != slice.tx_id
                    && exp > now_inst
                {
                    self.metrics.conflicts.fetch_add(1, Ordering::Relaxed);
                    return Err(AsuraError::SerializationConflict(format!(
                        "SERIALIZABLE read-in-flight conflict on shard {}",
                        self.shard_id
                    )));
                }
            }
        }

        // Reserve write keys under short lease until commit/abort
        let exp = now_inst + Duration::from_millis(self.config.prepare_lease_ms);
        for k in &slice.write_keys {
            st.pending_reservations.insert(k.clone(), (slice.tx_id, exp));
        }

        Ok(())
    }

    pub fn finalize_commit(&self, slice: &ShardValidateSlice, tau_commit: Timestamp) {
        self.metrics.commits.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock();
        st.max_seen_ts = st.max_seen_ts.max(tau_commit);
        for k in &slice.write_keys {
            st.pending_reservations.remove(k);
            let entry = st.last_write_ts.entry(k.clone()).or_insert(0);
            *entry = (*entry).max(tau_commit);
        }
        for d in &slice.delete_keys {
            let entry = st.last_delete_ts.entry(d.clone()).or_insert(0);
            *entry = (*entry).max(tau_commit);
        }
    }

    pub fn abort_prepare(&self, slice: &ShardValidateSlice) {
        let mut st = self.state.lock();
        for k in &slice.write_keys {
            if let Some(&(holder, _)) = st.pending_reservations.get(k)
                && holder == slice.tx_id
            {
                st.pending_reservations.remove(k);
            }
        }
    }

    pub fn apply_replay(&self, write_keys: Vec<(TableId, Vec<u8>)>, delete_keys: Vec<(TableId, Vec<u8>)>, tau_commit: Timestamp) {
        let mut st = self.state.lock();
        st.max_seen_ts = st.max_seen_ts.max(tau_commit);
        for k in write_keys {
            let entry = st.last_write_ts.entry(k).or_insert(0);
            *entry = (*entry).max(tau_commit);
        }
        for d in delete_keys {
            let entry = st.last_delete_ts.entry(d).or_insert(0);
            *entry = (*entry).max(tau_commit);
        }
    }

    pub fn clear(&self) {
        *self.state.lock() = ShardState::new();
    }
}

/// Coordinates key-range-partitioned Adjudicator shards + Consolidated WAL Aggregator
/// executing lock-free Forwarded Hybrid Two-Phase Commit (Section 2.2).
pub struct AdjudicatorCluster {
    config: AdjudicatorConfig,
    partitioner: ShardPartitioner,
    shards: Vec<Arc<AdjudicatorShard>>,
    clock: Arc<dyn ClockProvider>,
    wal: Arc<ConsolidatedWalAggregator>,
    next_tx_id: AtomicU64,
}

impl std::fmt::Debug for AdjudicatorCluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdjudicatorCluster")
            .field("num_shards", &self.shards.len())
            .field("clock", &self.clock.mode_name())
            .finish()
    }
}

impl AdjudicatorCluster {
    pub fn new(
        config: AdjudicatorConfig,
        clock: Arc<dyn ClockProvider>,
        wal: Arc<ConsolidatedWalAggregator>,
    ) -> Self {
        let num_shards = config.num_shards.max(1);
        let shards = (0..num_shards)
            .map(|id| Arc::new(AdjudicatorShard::new(id, config.clone())))
            .collect();
        Self {
            config,
            partitioner: ShardPartitioner::new(num_shards),
            shards,
            clock,
            wal,
            next_tx_id: AtomicU64::new(1),
        }
    }

    pub fn clock(&self) -> &Arc<dyn ClockProvider> {
        &self.clock
    }

    pub fn wal(&self) -> &Arc<ConsolidatedWalAggregator> {
        &self.wal
    }

    pub fn shards(&self) -> &[Arc<AdjudicatorShard>] {
        &self.shards
    }

    pub fn partitioner(&self) -> &ShardPartitioner {
        &self.partitioner
    }

    pub fn begin_tx(&self) -> (TransactionId, Timestamp) {
        let tx_id = self.next_tx_id.fetch_add(1, Ordering::Relaxed);
        let tau_start = self.clock.read_timestamp();
        (tx_id, tau_start)
    }

    /// Executes lock-free Forwarded Hybrid 2PC across participating key-range shards.
    pub async fn commit(&self, req: CommitRequest) -> Result<CommitOutcome> {
        if req.mutations.len() > self.config.max_rows_per_tx {
            return Err(AsuraError::InvalidArgument(format!(
                "transaction exceeds {} row cap (got {}); use COPY / Flight bulk ingest",
                self.config.max_rows_per_tx,
                req.mutations.len()
            )));
        }
        let est_bytes: usize = req
            .mutations
            .iter()
            .map(|m| match m {
                MutationOp::Upsert { key, row_bytes, .. } => key.len() + row_bytes.len(),
                MutationOp::Delete { key, .. } => key.len(),
            })
            .sum();
        if est_bytes > self.config.max_bytes_per_tx {
            return Err(AsuraError::InvalidArgument(format!(
                "transaction payload {est_bytes} exceeds {} byte cap",
                self.config.max_bytes_per_tx
            )));
        }

        if req.mutations.is_empty() {
            // Read-only transaction commits locally with zero coordination
            return Ok(CommitOutcome {
                tx_id: req.tx_id,
                tau_commit: req.tau_start,
                wal_epoch: 0,
                wal_seq: 0,
            });
        }

        // Partition write-set, delete-set, read-set, and FK assertions by owning Adjudicator shard
        let mut slices: BTreeMap<usize, ShardValidateSlice> = BTreeMap::new();
        let make_slice = |tx_id, tau_start, isolation| ShardValidateSlice {
            tx_id,
            tau_start,
            isolation,
            write_keys: Vec::new(),
            delete_keys: Vec::new(),
            read_keys: Vec::new(),
            fk_assertions: Vec::new(),
        };

        for op in &req.mutations {
            let sid = self.partitioner.shard_for_key(op.key());
            let s = slices
                .entry(sid)
                .or_insert_with(|| make_slice(req.tx_id, req.tau_start, req.isolation));
            s.write_keys.push((op.table_id(), op.key().to_vec()));
            if op.is_delete() {
                s.delete_keys.push((op.table_id(), op.key().to_vec()));
            }
        }
        for (tid, rk) in &req.read_set {
            let sid = self.partitioner.shard_for_key(rk);
            let s = slices
                .entry(sid)
                .or_insert_with(|| make_slice(req.tx_id, req.tau_start, req.isolation));
            s.read_keys.push((*tid, rk.clone()));
        }
        for fk in &req.fk_assertions {
            let sid = self.partitioner.shard_for_key(&fk.parent_key);
            let s = slices
                .entry(sid)
                .or_insert_with(|| make_slice(req.tx_id, req.tau_start, req.isolation));
            s.fk_assertions.push(fk.clone());
        }

        let now_ts = self.clock.now().latest;
        // Phase 1: Parallel validation across participating shards; single committer = first shard
        let mut validated_shards = Vec::with_capacity(slices.len());
        for (&sid, slice) in &slices {
            match self.shards[sid].prepare_validate(slice, now_ts) {
                Ok(()) => validated_shards.push(sid),
                Err(e) => {
                    for prev_sid in validated_shards {
                        self.shards[prev_sid].abort_prepare(&slices[&prev_sid]);
                    }
                    return Err(e);
                }
            }
        }

        // Single-committer assigns monotonic future-stamped tau_commit and forwards to Consolidated WAL Aggregator
        let tau_commit = self.clock.assign_commit_timestamp(req.tau_start);
        let record = CommittedTxRecord {
            tx_id: req.tx_id,
            tau_commit,
            mutations: req.mutations,
        };

        let wal_res = self.wal.append_commit(record).await;
        match wal_res {
            Ok((wal_epoch, wal_seq)) => {
                // Linearize conflict indexes on all participating shards
                for (&sid, slice) in &slices {
                    self.shards[sid].finalize_commit(slice, tau_commit);
                }
                // Wait out bounded clock uncertainty window for strict linearizability
                self.clock.commit_wait(tau_commit).await;
                Ok(CommitOutcome {
                    tx_id: req.tx_id,
                    tau_commit,
                    wal_epoch,
                    wal_seq,
                })
            }
            Err(e) => {
                for (&sid, slice) in &slices {
                    self.shards[sid].abort_prepare(slice);
                }
                Err(e)
            }
        }
    }

    /// Cold soft-state recovery: clears all shard conflict RAM and replays durable WAL frames.
    pub async fn cold_replay_from_wal(&self) -> Result<(usize, usize)> {
        for shard in &self.shards {
            shard.clear();
        }
        let frames: Vec<WalFrame> = self.wal.backend().load_all_frames().await?;
        let mut tx_count = 0usize;
        let mut key_count = 0usize;

        for frame in &frames {
            let records = frame.decode_records()?;
            for tx in records {
                tx_count += 1;
                let mut per_shard_writes: BTreeMap<usize, Vec<(TableId, Vec<u8>)>> =
                    BTreeMap::new();
                let mut per_shard_deletes: BTreeMap<usize, Vec<(TableId, Vec<u8>)>> =
                    BTreeMap::new();
                for op in &tx.mutations {
                    let sid = self.partitioner.shard_for_key(op.key());
                    per_shard_writes
                        .entry(sid)
                        .or_default()
                        .push((op.table_id(), op.key().to_vec()));
                    if op.is_delete() {
                        per_shard_deletes
                            .entry(sid)
                            .or_default()
                            .push((op.table_id(), op.key().to_vec()));
                    }
                    key_count += 1;
                }
                for (sid, writes) in per_shard_writes {
                    let deletes = per_shard_deletes.remove(&sid).unwrap_or_default();
                    self.shards[sid].apply_replay(writes, deletes, tx.tau_commit);
                }
            }
        }

        Ok((tx_count, key_count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::{ObjectStoreWalBackend, WalAggregatorConfig};
    use asura_core::SimulatedTrueTimeClock;
    use asura_storage::InstrumentedObjectStore;
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn occ_conflict_fk_write_exists_and_cold_replay() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let backend = Arc::new(ObjectStoreWalBackend::new(store, "test"));
        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: 1,
                flush_window: Duration::from_micros(500),
                max_batch_txs: 64,
                epoch: 1,
            },
            backend,
        );
        let clock = Arc::new(SimulatedTrueTimeClock::new(40));
        let cluster = AdjudicatorCluster::new(AdjudicatorConfig::default(), clock, wal);

        let (tx1, ts1) = cluster.begin_tx();
        let (tx2, ts2) = cluster.begin_tx();

        // Both read before committing and try to modify the same key -> first wins, second gets SQLSTATE 40001!
        let req1 = CommitRequest {
            tx_id: tx1,
            tau_start: ts1,
            isolation: IsolationLevel::SnapshotIsolation,
            mutations: vec![MutationOp::Upsert {
                table_id: 1,
                key: b"acct:001".to_vec(),
                row_bytes: b"bal=90".to_vec(),
                secondary_indexes: vec![],
            }],
            read_set: vec![],
            fk_assertions: vec![],
        };
        let req2 = CommitRequest {
            tx_id: tx2,
            tau_start: ts2,
            isolation: IsolationLevel::SnapshotIsolation,
            mutations: vec![MutationOp::Upsert {
                table_id: 1,
                key: b"acct:001".to_vec(),
                row_bytes: b"bal=80".to_vec(),
                secondary_indexes: vec![],
            }],
            read_set: vec![],
            fk_assertions: vec![],
        };

        let out1 = cluster.commit(req1).await.unwrap();
        let err2 = cluster.commit(req2).await.unwrap_err();
        assert_eq!(err2.sqlstate(), "40001");
        assert!(out1.tau_commit > ts1);

        // Optimistic FK Write-Exists test: delete parent, then child starting before delete must fail
        let (tx_child, ts_child) = cluster.begin_tx();
        let (tx_del, ts_del) = cluster.begin_tx();
        cluster
            .commit(CommitRequest {
                tx_id: tx_del,
                tau_start: ts_del,
                isolation: IsolationLevel::SnapshotIsolation,
                mutations: vec![MutationOp::Delete {
                    table_id: 2,
                    key: b"parent:1".to_vec(),
                    secondary_indexes: vec![],
                }],
                read_set: vec![],
                fk_assertions: vec![],
            })
            .await
            .unwrap();

        let fk_err = cluster
            .commit(CommitRequest {
                tx_id: tx_child,
                tau_start: ts_child,
                isolation: IsolationLevel::SnapshotIsolation,
                mutations: vec![MutationOp::Upsert {
                    table_id: 3,
                    key: b"child:1".to_vec(),
                    row_bytes: b"parent=1".to_vec(),
                    secondary_indexes: vec![],
                }],
                read_set: vec![],
                fk_assertions: vec![ParentExistsAssertion {
                    table_id: 2,
                    parent_key: b"parent:1".to_vec(),
                }],
            })
            .await
            .unwrap_err();
        assert_eq!(fk_err.sqlstate(), "40001");

        // Cold replay recovers conflict state from WAL
        let (replayed_txs, replayed_keys) = cluster.cold_replay_from_wal().await.unwrap();
        assert_eq!(replayed_txs, 2);
        assert_eq!(replayed_keys, 2);
    }
}
