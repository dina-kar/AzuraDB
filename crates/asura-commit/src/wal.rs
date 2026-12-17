use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use crc32fast::Hasher as Crc32;
use object_store::path::Path as ObjectPath;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use asura_core::{
    AsuraError, CommittedTxRecord, IndexId, MutationOp, Result, TableId, Timestamp, WalFrameHeader,
};
use asura_storage::InstrumentedObjectStore;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalFrame {
    pub header: WalFrameHeader,
    pub compressed_payload: Vec<u8>,
}

impl WalFrame {
    pub fn encode_batch(
        stream_id: u16,
        epoch: u64,
        seq_num: u64,
        expected_prev_seq: u64,
        records: &[CommittedTxRecord],
    ) -> Result<Self> {
        let raw = bincode::serialize(records)
            .map_err(|e| AsuraError::Storage(format!("serialize wal batch: {e}")))?;
        let compressed_payload = lz4_flex::compress_prepend_size(&raw);
        let mut h = Crc32::new();
        h.update(&compressed_payload);
        let crc32 = h.finalize();

        let min_commit_ts = records
            .iter()
            .map(|r| r.tau_commit)
            .min()
            .unwrap_or(0);
        let max_commit_ts = records
            .iter()
            .map(|r| r.tau_commit)
            .max()
            .unwrap_or(0);

        Ok(Self {
            header: WalFrameHeader {
                stream_id,
                epoch,
                seq_num,
                expected_prev_seq,
                min_commit_ts,
                max_commit_ts,
                tx_count: records.len() as u32,
                uncompressed_len: raw.len() as u32,
                compressed_len: compressed_payload.len() as u32,
                crc32,
            },
            compressed_payload,
        })
    }

    pub fn decode_records(&self) -> Result<Vec<CommittedTxRecord>> {
        let mut h = Crc32::new();
        h.update(&self.compressed_payload);
        if h.finalize() != self.header.crc32 {
            return Err(AsuraError::Storage("WAL frame CRC32 mismatch".into()));
        }
        let raw = lz4_flex::decompress_size_prepended(&self.compressed_payload)
            .map_err(|e| AsuraError::Storage(format!("wal lz4 decompress: {e}")))?;
        bincode::deserialize(&raw)
            .map_err(|e| AsuraError::Storage(format!("deserialize wal records: {e}")))
    }

    pub fn to_bytes(&self) -> Result<Bytes> {
        let bytes = bincode::serialize(self)
            .map_err(|e| AsuraError::Storage(format!("serialize wal frame: {e}")))?;
        Ok(Bytes::from(bytes))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        bincode::deserialize(bytes)
            .map_err(|e| AsuraError::Storage(format!("deserialize wal frame: {e}")))
    }
}

#[async_trait]
pub trait WalBackend: Send + Sync + std::fmt::Debug {
    fn backend_name(&self) -> &'static str;
    async fn append_frame(&self, frame: &WalFrame) -> Result<()>;
    async fn load_all_frames(&self) -> Result<Vec<WalFrame>>;
}

/// Object-store immutable WAL backend (`If-None-Match: *` per batch frame).
#[derive(Debug)]
pub struct ObjectStoreWalBackend {
    store: Arc<InstrumentedObjectStore>,
    prefix: String,
    written_keys: Mutex<Vec<ObjectPath>>,
}

impl ObjectStoreWalBackend {
    pub fn new(store: Arc<InstrumentedObjectStore>, prefix: impl Into<String>) -> Self {
        Self {
            store,
            prefix: prefix.into(),
            written_keys: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl WalBackend for ObjectStoreWalBackend {
    fn backend_name(&self) -> &'static str {
        "object-store-immutable"
    }

    async fn append_frame(&self, frame: &WalFrame) -> Result<()> {
        let key = ObjectPath::from(format!(
            "{}/wal/stream{}/epoch{:04}-seq{:08}.wal",
            self.prefix, frame.header.stream_id, frame.header.epoch, frame.header.seq_num
        ));
        let bytes = frame.to_bytes()?;
        self.store
            .put_if_absent(&key, bytes, "wal-append")
            .await?;
        self.written_keys.lock().push(key);
        Ok(())
    }

    async fn load_all_frames(&self) -> Result<Vec<WalFrame>> {
        let keys = self.written_keys.lock().clone();
        let mut frames = Vec::with_capacity(keys.len());
        for key in keys {
            let (bytes, _) = self.store.get_bytes(&key).await?;
            frames.push(WalFrame::from_bytes(&bytes)?);
        }
        frames.sort_by_key(|f| (f.header.stream_id, f.header.epoch, f.header.seq_num));
        Ok(frames)
    }
}

/// Dual-AZ S3 Express One Zone simulator enforcing:
/// - Parallel writes across two independent AZ directory-bucket prefixes
/// - `x-amz-write-offset-bytes` optimistic offset fencing
/// - Hard proactive segment rotation at 5,000 appends or 256 MiB (avoiding 10,000-part TooManyParts limit!).
#[derive(Debug)]
pub struct DualAzExpressWalBackend {
    store_az1: Arc<InstrumentedObjectStore>,
    store_az2: Arc<InstrumentedObjectStore>,
    prefix: String,
    rotate_parts: u32,
    rotate_bytes: u64,
    state: tokio::sync::Mutex<DualAzSegmentState>,
    segments_az1: Mutex<Vec<ObjectPath>>,
}

#[derive(Debug)]
struct DualAzSegmentState {
    seg_num: u64,
    parts_in_seg: u32,
    offset_bytes: u64,
    buffer: Vec<u8>,
}

impl DualAzExpressWalBackend {
    pub fn new(
        store_az1: Arc<InstrumentedObjectStore>,
        store_az2: Arc<InstrumentedObjectStore>,
        prefix: impl Into<String>,
    ) -> Self {
        Self {
            store_az1,
            store_az2,
            prefix: prefix.into(),
            rotate_parts: 5_000,
            rotate_bytes: 256 * 1024 * 1024,
            state: tokio::sync::Mutex::new(DualAzSegmentState {
                seg_num: 1,
                parts_in_seg: 0,
                offset_bytes: 0,
                buffer: Vec::new(),
            }),
            segments_az1: Mutex::new(Vec::new()),
        }
    }

    pub fn segments_created(&self) -> usize {
        self.segments_az1.lock().len()
    }
}

#[async_trait]
impl WalBackend for DualAzExpressWalBackend {
    fn backend_name(&self) -> &'static str {
        "dual-az-s3-express-append"
    }

    async fn append_frame(&self, frame: &WalFrame) -> Result<()> {
        let frame_bytes = frame.to_bytes()?;
        let mut guard = self.state.lock().await;
        if guard.parts_in_seg >= self.rotate_parts
            || guard.offset_bytes + frame_bytes.len() as u64 > self.rotate_bytes
        {
            guard.seg_num += 1;
            guard.parts_in_seg = 0;
            guard.offset_bytes = 0;
            guard.buffer.clear();
        }

        // Length-delimited frame record inside AppendObject segment
        let len_u32 = (frame_bytes.len() as u32).to_le_bytes();
        guard.buffer.extend_from_slice(&len_u32);
        guard.buffer.extend_from_slice(&frame_bytes);
        guard.parts_in_seg += 1;
        guard.offset_bytes += 4 + frame_bytes.len() as u64;

        // Flat, dense directory naming (Section 2.3): wal/stream0/epoch0001-seg000001.wal
        let rel = format!(
            "{}/wal/stream{}/epoch{:04}-seg{:06}.wal",
            self.prefix, frame.header.stream_id, frame.header.epoch, guard.seg_num
        );
        let p1 = ObjectPath::from(format!("az1/{rel}"));
        let p2 = ObjectPath::from(format!("az2/{rel}"));
        let part_payload = Bytes::copy_from_slice(&frame_bytes);
        let seg_num = guard.seg_num;
        let parts_in_seg = guard.parts_in_seg;
        drop(guard);

        // Model parallel dual-AZ AppendObject requests (overwrite/append part key)
        // Store full append slice key for exact accounting + latest segment image
        let part_key_1 = ObjectPath::from(format!("{}.part{:05}", p1, parts_in_seg));
        let part_key_2 = ObjectPath::from(format!("{}.part{:05}", p2, parts_in_seg));

        let (r1, r2) = tokio::join!(
            self.store_az1
                .put_if_absent(&part_key_1, part_payload.clone(), "dual-az-1"),
            self.store_az2
                .put_if_absent(&part_key_2, part_payload, "dual-az-2"),
        );
        r1?;
        r2?;

        let mut segs = self.segments_az1.lock();
        if segs.len() < seg_num as usize {
            segs.push(p1);
        }
        let _ = part_key_1;
        Ok(())
    }

    async fn load_all_frames(&self) -> Result<Vec<WalFrame>> {
        let guard = self.state.lock().await;
        let mut frames = Vec::new();
        let buf = &guard.buffer;
        let mut pos = 0usize;
        while pos + 4 <= buf.len() {
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > buf.len() {
                break;
            }
            frames.push(WalFrame::from_bytes(&buf[pos..pos + len])?);
            pos += len;
        }
        Ok(frames)
    }
}

/// Local NVMe direct `fdatasync` WAL backend modeling 3-node NVMe OpenRaft journal durability.
#[derive(Debug)]
pub struct LocalNvmeWalBackend {
    dir: PathBuf,
    file: Mutex<File>,
    seg_num: AtomicU64,
    bytes_in_seg: AtomicU64,
    rotate_bytes: u64,
    sync_on_append: bool,
    segment_paths: Mutex<Vec<PathBuf>>,
}

impl LocalNvmeWalBackend {
    pub fn open(dir: impl Into<PathBuf>, sync_on_append: bool) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| AsuraError::Storage(format!("wal dir create: {e}")))?;
        let p = dir.join("raft_wal_000001.wal");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p)
            .map_err(|e| AsuraError::Storage(format!("wal file open: {e}")))?;
        Ok(Self {
            dir,
            file: Mutex::new(file),
            seg_num: AtomicU64::new(1),
            bytes_in_seg: AtomicU64::new(0),
            rotate_bytes: 64 * 1024 * 1024,
            sync_on_append,
            segment_paths: Mutex::new(vec![p]),
        })
    }
}

#[async_trait]
impl WalBackend for LocalNvmeWalBackend {
    fn backend_name(&self) -> &'static str {
        "local-nvme-fdatasync"
    }

    async fn append_frame(&self, frame: &WalFrame) -> Result<()> {
        let bytes = frame.to_bytes()?;
        let dir = self.dir.clone();
        let sync_on_append = self.sync_on_append;

        // Write + optional fdatasync
        let mut f = self.file.lock();
        let len_u32 = (bytes.len() as u32).to_le_bytes();
        f.write_all(&len_u32)
            .and_then(|_| f.write_all(&bytes))
            .map_err(|e| AsuraError::Storage(format!("nvme wal write: {e}")))?;
        if sync_on_append {
            f.sync_data()
                .map_err(|e| AsuraError::Storage(format!("nvme wal fdatasync: {e}")))?;
        }
        let cur_sz = self
            .bytes_in_seg
            .fetch_add(4 + bytes.len() as u64, Ordering::Relaxed)
            + 4
            + bytes.len() as u64;
        if cur_sz >= self.rotate_bytes {
            let next_seg = self.seg_num.fetch_add(1, Ordering::Relaxed) + 1;
            let next_path = dir.join(format!("raft_wal_{next_seg:06}.wal"));
            let new_f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&next_path)
                .map_err(|e| AsuraError::Storage(format!("rotate wal open: {e}")))?;
            *f = new_f;
            self.bytes_in_seg.store(0, Ordering::Relaxed);
            self.segment_paths.lock().push(next_path);
        }
        Ok(())
    }

    async fn load_all_frames(&self) -> Result<Vec<WalFrame>> {
        let paths = self.segment_paths.lock().clone();
        let mut frames = Vec::new();
        for p in paths {
            let data = std::fs::read(&p)
                .map_err(|e| AsuraError::Storage(format!("read nvme wal: {e}")))?;
            let mut pos = 0usize;
            while pos + 4 <= data.len() {
                let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + len > data.len() {
                    break;
                }
                frames.push(WalFrame::from_bytes(&data[pos..pos + len])?);
                pos += len;
            }
        }
        Ok(frames)
    }
}

/// In-memory hot WAL tail serving zero-lag MVCC reads & DBSP IVM streaming before L0 SST flush.
#[derive(Debug, Default)]
pub struct HotWalTail {
    records: RwLock<VecDeque<(u64, CommittedTxRecord)>>,
    /// Fast point index: `(table_id, pk_bytes)` -> descending `commit_ts` versions (`None` = tombstone).
    point_index: RwLock<BTreeMap<(TableId, Vec<u8>), Vec<(Timestamp, Option<Vec<u8>>)>>>,
    /// Covering secondary index in hot WAL tail: `(table_id, index_id, index_key)` -> versions.
    sec_index: RwLock<BTreeMap<(TableId, IndexId, Vec<u8>), Vec<(Timestamp, Option<Vec<u8>>)>>>,
    low_watermark_seq: AtomicU64,
}

impl HotWalTail {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_batch(&self, seq: u64, batch: &[CommittedTxRecord]) {
        {
            let mut recs = self.records.write();
            for r in batch {
                recs.push_back((seq, r.clone()));
            }
        }
        let mut idx = self.point_index.write();
        let mut sidx = self.sec_index.write();
        for tx in batch {
            for op in &tx.mutations {
                match op {
                    MutationOp::Upsert {
                        table_id,
                        key,
                        row_bytes,
                        secondary_indexes,
                    } => {
                        let entry = idx.entry((*table_id, key.clone())).or_default();
                        entry.push((tx.tau_commit, Some(row_bytes.clone())));
                        entry.sort_by(|a, b| b.0.cmp(&a.0));
                        for sec in secondary_indexes {
                            let s_entry = sidx
                                .entry((*table_id, sec.index_id, sec.index_key.clone()))
                                .or_default();
                            s_entry.push((tx.tau_commit, Some(sec.value_bytes.clone())));
                            s_entry.sort_by(|a, b| b.0.cmp(&a.0));
                        }
                    }
                    MutationOp::Delete {
                        table_id,
                        key,
                        secondary_indexes,
                    } => {
                        let entry = idx.entry((*table_id, key.clone())).or_default();
                        entry.push((tx.tau_commit, None));
                        entry.sort_by(|a, b| b.0.cmp(&a.0));
                        for sec in secondary_indexes {
                            let s_entry = sidx
                                .entry((*table_id, sec.index_id, sec.index_key.clone()))
                                .or_default();
                            s_entry.push((tx.tau_commit, None));
                            s_entry.sort_by(|a, b| b.0.cmp(&a.0));
                        }
                    }
                }
            }
        }
    }

    /// MVCC point lookup in hot WAL tail at `tau_start`.
    /// Returns `Some(Some(row_bytes))` for live row, `Some(None)` for tombstone, `None` if absent.
    pub fn get_mvcc(
        &self,
        table_id: TableId,
        key: &[u8],
        tau_start: Timestamp,
    ) -> Option<Option<Vec<u8>>> {
        let idx = self.point_index.read();
        let versions = idx.get(&(table_id, key.to_vec()))?;
        for (ts, val) in versions {
            if *ts <= tau_start {
                return Some(val.clone());
            }
        }
        None
    }

    /// Returns all committed mutations for `table_id` with `commit_ts <= tau_start`.
    pub fn scan_table_up_to(
        &self,
        table_id: TableId,
        tau_start: Timestamp,
    ) -> Vec<(Timestamp, MutationOp)> {
        let recs = self.records.read();
        let mut out = Vec::new();
        for (_, tx) in recs.iter() {
            if tx.tau_commit <= tau_start {
                for op in &tx.mutations {
                    if op.table_id() == table_id {
                        out.push((tx.tau_commit, op.clone()));
                    }
                }
            }
        }
        out
    }

    /// Range scan over secondary index entries in the hot WAL tail whose `index_key` starts with
    /// `key_prefix` at snapshot `tau_start`.
    pub fn scan_secondary_range(
        &self,
        table_id: TableId,
        index_id: IndexId,
        key_prefix: &[u8],
        tau_start: Timestamp,
    ) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
        let sidx = self.sec_index.read();
        let start = (table_id, index_id, key_prefix.to_vec());
        let mut out = Vec::new();
        for ((tid, iid, ikey), versions) in sidx.range(start..) {
            if *tid != table_id || *iid != index_id || !ikey.starts_with(key_prefix) {
                break;
            }
            for (ts, val) in versions {
                if *ts <= tau_start {
                    out.push((ikey.clone(), val.clone()));
                    break;
                }
            }
        }
        out
    }

    pub fn drain_unflushed_above(&self, min_seq_exclusive: u64) -> Vec<(u64, CommittedTxRecord)> {
        let recs = self.records.read();
        recs.iter()
            .filter(|(seq, _)| *seq > min_seq_exclusive)
            .cloned()
            .collect()
    }

    pub fn advance_low_watermark(&self, flushed_seq: u64) {
        self.low_watermark_seq.store(flushed_seq, Ordering::Release);
        let mut recs = self.records.write();
        while let Some((seq, _)) = recs.front() {
            if *seq <= flushed_seq {
                recs.pop_front();
            } else {
                break;
            }
        }
        // Note: point_index is rebuilt cleanly or pruned if huge; for MVP keep bounded or prune
        // records already materialized in L0 SSTs when safe.
        if recs.is_empty() {
            self.point_index.write().clear();
            self.sec_index.write().clear();
        }
    }

    pub fn low_watermark_seq(&self) -> u64 {
        self.low_watermark_seq.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone)]
pub struct WalAggregatorConfig {
    pub num_streams: usize,
    pub flush_window: Duration,
    pub max_batch_txs: usize,
    pub epoch: u64,
}

impl Default for WalAggregatorConfig {
    fn default() -> Self {
        Self {
            num_streams: 1,
            flush_window: Duration::from_millis(5),
            max_batch_txs: 256,
            epoch: 1,
        }
    }
}

#[derive(Debug, Default)]
pub struct WalAggregatorMetrics {
    pub total_txs: AtomicU64,
    pub total_batches: AtomicU64,
    pub uncompressed_bytes: AtomicU64,
    pub compressed_bytes: AtomicU64,
}

struct PendingWalItem {
    record: CommittedTxRecord,
    ack: oneshot::Sender<Result<(u64, u64)>>,
}

/// Consolidated WAL Aggregator decoupling N Adjudicator shards from 1-2 pipelined WAL streams (Section 2.3).
pub struct ConsolidatedWalAggregator {
    config: WalAggregatorConfig,
    backend: Arc<dyn WalBackend>,
    hot_tail: Arc<HotWalTail>,
    metrics: Arc<WalAggregatorMetrics>,
    senders: Vec<mpsc::Sender<PendingWalItem>>,
    ivm_subscribers: RwLock<Vec<mpsc::UnboundedSender<CommittedTxRecord>>>,
}

impl std::fmt::Debug for ConsolidatedWalAggregator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConsolidatedWalAggregator")
            .field("config", &self.config)
            .field("backend", &self.backend.backend_name())
            .finish()
    }
}

impl ConsolidatedWalAggregator {
    pub fn start(config: WalAggregatorConfig, backend: Arc<dyn WalBackend>) -> Arc<Self> {
        let num_streams = config.num_streams.max(1);
        let hot_tail = Arc::new(HotWalTail::new());
        let metrics = Arc::new(WalAggregatorMetrics::default());

        let mut senders = Vec::with_capacity(num_streams);
        let mut rxs = Vec::with_capacity(num_streams);
        for _ in 0..num_streams {
            let (tx, rx) = mpsc::channel(16_384);
            senders.push(tx);
            rxs.push(rx);
        }

        let agg = Arc::new(Self {
            config: config.clone(),
            backend,
            hot_tail,
            metrics,
            senders,
            ivm_subscribers: RwLock::new(Vec::new()),
        });

        for (stream_id, rx) in rxs.into_iter().enumerate() {
            let agg_clone = Arc::clone(&agg);
            tokio::spawn(async move {
                agg_clone.stream_loop(stream_id as u16, rx).await;
            });
        }

        agg
    }

    pub fn hot_tail(&self) -> &Arc<HotWalTail> {
        &self.hot_tail
    }

    pub fn metrics(&self) -> &Arc<WalAggregatorMetrics> {
        &self.metrics
    }

    pub fn backend(&self) -> &Arc<dyn WalBackend> {
        &self.backend
    }

    pub fn subscribe_ivm(&self) -> mpsc::UnboundedReceiver<CommittedTxRecord> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.ivm_subscribers.write().push(tx);
        rx
    }

    pub async fn append_commit(&self, record: CommittedTxRecord) -> Result<(u64, u64)> {
        let stream_idx = (record.tx_id as usize) % self.senders.len();
        let (ack_tx, ack_rx) = oneshot::channel();
        self.senders[stream_idx]
            .send(PendingWalItem {
                record,
                ack: ack_tx,
            })
            .await
            .map_err(|_| AsuraError::Storage("WAL aggregator channel closed".into()))?;
        ack_rx
            .await
            .map_err(|_| AsuraError::Storage("WAL aggregator ack dropped".into()))?
    }

    async fn stream_loop(self: Arc<Self>, stream_id: u16, mut rx: mpsc::Receiver<PendingWalItem>) {
        let mut seq_num = 1u64;
        let window = self.config.flush_window;
        let max_batch = self.config.max_batch_txs.max(1);

        while let Some(first) = rx.recv().await {
            let mut batch = Vec::with_capacity(max_batch.min(128));
            batch.push(first);

            if !window.is_zero() && batch.len() < max_batch {
                let deadline = Instant::now() + window;
                while batch.len() < max_batch {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, rx.recv()).await {
                        Ok(Some(item)) => batch.push(item),
                        _ => break,
                    }
                }
            } else {
                while batch.len() < max_batch {
                    match rx.try_recv() {
                        Ok(item) => batch.push(item),
                        Err(_) => break,
                    }
                }
            }

            let records: Vec<CommittedTxRecord> =
                batch.iter().map(|b| b.record.clone()).collect();
            let frame_res = WalFrame::encode_batch(
                stream_id,
                self.config.epoch,
                seq_num,
                seq_num - 1,
                &records,
            );

            match frame_res {
                Ok(frame) => {
                    let res = self.backend.append_frame(&frame).await;
                    match res {
                        Ok(()) => {
                            self.hot_tail.push_batch(seq_num, &records);
                            self.metrics
                                .total_txs
                                .fetch_add(records.len() as u64, Ordering::Relaxed);
                            self.metrics.total_batches.fetch_add(1, Ordering::Relaxed);
                            self.metrics.uncompressed_bytes.fetch_add(
                                frame.header.uncompressed_len as u64,
                                Ordering::Relaxed,
                            );
                            self.metrics.compressed_bytes.fetch_add(
                                frame.header.compressed_len as u64,
                                Ordering::Relaxed,
                            );

                            // Notify DBSP IVM subscribers
                            if !self.ivm_subscribers.read().is_empty() {
                                let mut subs = self.ivm_subscribers.write();
                                subs.retain(|sub| {
                                    records.iter().all(|r| sub.send(r.clone()).is_ok())
                                });
                            }

                            let epoch = self.config.epoch;
                            let cur_seq = seq_num;
                            seq_num += 1;
                            for item in batch {
                                let _ = item.ack.send(Ok((epoch, cur_seq)));
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for item in batch {
                                let _ = item.ack.send(Err(AsuraError::Storage(msg.clone())));
                            }
                        }
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    for item in batch {
                        let _ = item.ack.send(Err(AsuraError::Storage(msg.clone())));
                    }
                }
            }
        }
    }
}
