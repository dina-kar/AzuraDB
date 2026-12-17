use std::fmt;
use std::ops::Range;
use std::path::Path as StdPath;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use datafusion_common::Result as DFResult;
use datafusion_datasource::PartitionedFile;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use foyer::{
    BlockEngineConfig, DeviceBuilder, EvictionConfig, FifoPicker, FsDeviceBuilder, HybridCache,
    HybridCacheBuilder, HybridCachePolicy, LruConfig, PsyncIoEngineConfig, RecoverMode, S3FifoConfig,
    SieveConfig, StorageFilter,
};
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use serde::{Deserialize, Serialize};
use vortex::buffer::{Alignment, BufferMut};
use vortex::error::VortexResult;
use vortex::io::{CoalesceConfig, ReadAtRequest, ReadAtStream, VortexReadAt};
use vortex::session::VortexSession;
use vortex::array::buffer::BufferHandle;
use vortex_datafusion::reader::VortexReaderFactory;

use asura_core::{AsuraError, Result};

use crate::object_store_ext::InstrumentedObjectStore;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CachePoolKind {
    /// OLTP pods: SIEVE or high-priority LRU (0.25) retaining filters, indexes, DVs in RAM
    /// and spilling warm 16-64 KiB row blocks to NVMe under WriteOnEviction.
    OltpSieve,
    OltpHighPriLru,
    /// OLAP pods: scan-resistant S3-FIFO in RAM + disk StorageFilter rejecting one-shot scans.
    OlapS3Fifo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoyerCacheConfig {
    pub name: String,
    pub pool_kind: CachePoolKind,
    pub memory_capacity_bytes: usize,
    pub disk_capacity_bytes: usize,
    pub disk_dir: Option<std::path::PathBuf>,
    pub shards: usize,
    pub coalesce_max_gap_bytes: u64,
    pub coalesce_max_span_bytes: u64,
    pub coalesce_max_waste_ratio: f64,
}

impl Default for FoyerCacheConfig {
    fn default() -> Self {
        Self {
            name: "asura-foyer".into(),
            pool_kind: CachePoolKind::OltpSieve,
            memory_capacity_bytes: 64 * 1024 * 1024,
            disk_capacity_bytes: 256 * 1024 * 1024,
            disk_dir: None,
            shards: 4,
            coalesce_max_gap_bytes: 64 * 1024,
            coalesce_max_span_bytes: 1024 * 1024,
            coalesce_max_waste_ratio: 0.35,
        }
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBlockKey {
    pub path: String,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Default)]
pub struct CacheStats {
    pub requests: AtomicU64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub coalesced_fetches: AtomicU64,
    pub coalesced_raw_ranges: AtomicU64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let req = self.requests.load(Ordering::Relaxed);
        if req == 0 {
            return 0.0;
        }
        self.hits.load(Ordering::Relaxed) as f64 / req as f64
    }
}

/// Hybrid RAM + NVMe block cache backed by `foyer 0.22.6` with `PsyncIoEngineConfig`
/// (enforcing Section 5.1's guardrail against `UringIoEngine` issue #1286).
pub struct FoyerBlockCache {
    hybrid: HybridCache<CacheBlockKey, Vec<u8>>,
    config: FoyerCacheConfig,
    stats: Arc<CacheStats>,
    _temp_dir: Option<tempfile::TempDir>,
}

impl fmt::Debug for FoyerBlockCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FoyerBlockCache")
            .field("config", &self.config)
            .field("stats", &self.stats)
            .finish()
    }
}

impl FoyerBlockCache {
    pub async fn open(config: FoyerCacheConfig) -> Result<Self> {
        let (disk_path, temp_dir) = match &config.disk_dir {
            Some(p) => {
                std::fs::create_dir_all(p)
                    .map_err(|e| AsuraError::Storage(format!("create cache dir: {e}")))?;
                (p.clone(), None)
            }
            None => {
                let td = tempfile::tempdir()
                    .map_err(|e| AsuraError::Storage(format!("temp cache dir: {e}")))?;
                (td.path().to_path_buf(), Some(td))
            }
        };

        let eviction_cfg: EvictionConfig = match config.pool_kind {
            CachePoolKind::OltpSieve => SieveConfig::default().into(),
            CachePoolKind::OltpHighPriLru => LruConfig {
                high_priority_pool_ratio: 0.25,
            }
            .into(),
            CachePoolKind::OlapS3Fifo => S3FifoConfig::default().into(),
        };

        let disk_cap = config.disk_capacity_bytes.max(16 * 1024 * 1024);
        let block_size = (disk_cap / 4).clamp(1024 * 1024, 16 * 1024 * 1024);
        let device = FsDeviceBuilder::new(&disk_path)
            .with_capacity(disk_cap)
            .build()
            .map_err(|e| AsuraError::Storage(format!("foyer fs device: {e}")))?;

        let mem_builder = HybridCacheBuilder::new()
            .with_name(config.name.clone())
            .with_policy(HybridCachePolicy::WriteOnEviction)
            .memory(config.memory_capacity_bytes.max(1024 * 1024))
            .with_shards(config.shards.max(1))
            .with_eviction_config(eviction_cfg)
            .with_weighter(|k: &CacheBlockKey, v: &Vec<u8>| k.path.len() + v.len() + 32);

        // Mandatory Section 5.1 safety guardrail: PsyncIoEngineConfig (O_DIRECT), never UringIoEngine!
        let mut engine_cfg = BlockEngineConfig::new(device)
            .with_block_size(block_size)
            .with_indexer_shards(16)
            .with_flushers(2)
            .with_reclaimers(2)
            .with_buffer_pool_size((block_size * 2).min(32 * 1024 * 1024))
            .with_clean_block_threshold(2)
            .with_eviction_pickers(vec![Box::<FifoPicker>::default()])
            .with_tombstone_log(false);

        if matches!(config.pool_kind, CachePoolKind::OlapS3Fifo) {
            // OLAP disk admission policy: keep smaller hot segments/footers, skip massive streaming blobs
            engine_cfg = engine_cfg.with_admission_filter(StorageFilter::new());
        }

        let hybrid = mem_builder
            .storage()
            .with_io_engine_config(PsyncIoEngineConfig::new())
            .with_engine_config(engine_cfg)
            .with_recover_mode(RecoverMode::Quiet)
            .with_compression(foyer::Compression::Lz4)
            .build()
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer hybrid build: {e}")))?;

        Ok(Self {
            hybrid,
            config,
            stats: Arc::new(CacheStats::default()),
            _temp_dir: temp_dir,
        })
    }

    pub fn config(&self) -> &FoyerCacheConfig {
        &self.config
    }

    pub fn stats(&self) -> &Arc<CacheStats> {
        &self.stats
    }

    pub fn insert_block(&self, path: &str, offset: u64, len: u64, bytes: Vec<u8>) {
        let key = CacheBlockKey {
            path: path.to_string(),
            offset,
            len,
        };
        self.hybrid.insert(key, bytes);
    }

    pub async fn get_cached(&self, path: &str, offset: u64, len: u64) -> Result<Option<Bytes>> {
        let key = CacheBlockKey {
            path: path.to_string(),
            offset,
            len,
        };
        let entry = self
            .hybrid
            .get(&key)
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer get: {e}")))?;
        Ok(entry.map(|e| Bytes::from(e.value().clone())))
    }

    /// Single-flight deduplicated `get_or_fetch` over memory + NVMe + ObjectStore.
    pub async fn get_or_fetch_range(
        &self,
        store: Arc<InstrumentedObjectStore>,
        path: &ObjectPath,
        offset: u64,
        len: u64,
    ) -> Result<Bytes> {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let key = CacheBlockKey {
            path: path.to_string(),
            offset,
            len,
        };

        if let Some(hit) = self
            .hybrid
            .get(&key)
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer get: {e}")))?
        {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Bytes::from(hit.value().clone()));
        }

        let stats = Arc::clone(&self.stats);
        let obj_path = path.clone();
        let entry = self
            .hybrid
            .get_or_fetch(&key, move || {
                let s = Arc::clone(&store);
                let p = obj_path.clone();
                let stats_inner = Arc::clone(&stats);
                async move {
                    stats_inner.misses.fetch_add(1, Ordering::Relaxed);
                    let opts = GetOptions {
                        range: Some(GetRange::Bounded(offset..(offset + len))),
                        ..Default::default()
                    };
                    let res = s
                        .get_opts(&p, opts)
                        .await
                        .map_err(|e| anyhow::anyhow!("object_store get_opts: {e}"))?;
                    let bytes = res
                        .bytes()
                        .await
                        .map_err(|e| anyhow::anyhow!("object_store bytes: {e}"))?;
                    Ok::<Vec<u8>, anyhow::Error>(bytes.to_vec())
                }
            })
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer get_or_fetch: {e}")))?;

        Ok(Bytes::from(entry.value().clone()))
    }

    pub async fn get_or_fetch_object(
        &self,
        store: Arc<InstrumentedObjectStore>,
        path: &ObjectPath,
    ) -> Result<Bytes> {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let key = CacheBlockKey {
            path: path.to_string(),
            offset: 0,
            len: u64::MAX,
        };
        if let Some(hit) = self
            .hybrid
            .get(&key)
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer get: {e}")))?
        {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Bytes::from(hit.value().clone()));
        }

        let stats = Arc::clone(&self.stats);
        let obj_path = path.clone();
        let entry = self
            .hybrid
            .get_or_fetch(&key, move || {
                let s = Arc::clone(&store);
                let p = obj_path.clone();
                let stats_inner = Arc::clone(&stats);
                async move {
                    stats_inner.misses.fetch_add(1, Ordering::Relaxed);
                    let (bytes, _) = s
                        .get_bytes(&p)
                        .await
                        .map_err(|e| anyhow::anyhow!("get_bytes: {e}"))?;
                    Ok::<Vec<u8>, anyhow::Error>(bytes.to_vec())
                }
            })
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer get_or_fetch_object: {e}")))?;
        Ok(Bytes::from(entry.value().clone()))
    }

    pub async fn close(self) -> Result<()> {
        self.hybrid
            .close()
            .await
            .map_err(|e| AsuraError::Storage(format!("foyer close: {e}")))
    }
}

/// Bidirectional range coalescer with waste guard (Section 5.1).
/// Merges nearby byte ranges into 256 KiB - 4 MiB HTTP Range GETs while rejecting merges
/// whose gap exceeds `max_gap_bytes` or whose wasted bytes exceed `max_waste_ratio`.
#[derive(Debug, Clone, Copy)]
pub struct RangeCoalescer {
    pub max_gap_bytes: u64,
    pub max_span_bytes: u64,
    pub max_waste_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct CoalescedBatch {
    pub fetch_range: Range<u64>,
    pub slices: Vec<(usize, Range<u64>)>,
}

impl RangeCoalescer {
    pub fn new(max_gap_bytes: u64, max_span_bytes: u64, max_waste_ratio: f64) -> Self {
        Self {
            max_gap_bytes,
            max_span_bytes,
            max_waste_ratio,
        }
    }

    pub fn plan(&self, requests: &[Range<u64>]) -> Vec<CoalescedBatch> {
        if requests.is_empty() {
            return Vec::new();
        }
        let mut indexed: Vec<(usize, Range<u64>)> =
            requests.iter().cloned().enumerate().collect();
        indexed.sort_by_key(|(_, r)| (r.start, r.end));

        let mut batches = Vec::new();
        let mut cur_start = indexed[0].1.start;
        let mut cur_end = indexed[0].1.end;
        let mut cur_useful = indexed[0].1.end.saturating_sub(indexed[0].1.start);
        let mut cur_slices = vec![indexed[0].clone()];

        for (orig_idx, r) in indexed.into_iter().skip(1) {
            let gap = r.start.saturating_sub(cur_end);
            let new_end = cur_end.max(r.end);
            let new_span = new_end.saturating_sub(cur_start);
            let r_len = r.end.saturating_sub(r.start);
            // Approximate useful bytes carefully (ranges may overlap)
            let overlap = cur_end.saturating_sub(r.start).min(r_len);
            let new_useful = cur_useful + r_len.saturating_sub(overlap);
            let waste_ratio = if new_span == 0 {
                0.0
            } else {
                new_span.saturating_sub(new_useful) as f64 / new_span as f64
            };

            if gap <= self.max_gap_bytes
                && new_span <= self.max_span_bytes
                && waste_ratio <= self.max_waste_ratio
            {
                cur_end = new_end;
                cur_useful = new_useful;
                cur_slices.push((orig_idx, r));
            } else {
                batches.push(CoalescedBatch {
                    fetch_range: cur_start..cur_end,
                    slices: cur_slices,
                });
                cur_start = r.start;
                cur_end = r.end;
                cur_useful = r_len;
                cur_slices = vec![(orig_idx, r)];
            }
        }

        batches.push(CoalescedBatch {
            fetch_range: cur_start..cur_end,
            slices: cur_slices,
        });
        batches
    }
}

/// Custom `VortexReaderFactory` routing all Vortex columnar file reads through
/// AsuraDB's `FoyerBlockCache` + `RangeCoalescer` + `InstrumentedObjectStore`.
#[derive(Debug)]
pub struct FoyerVortexReaderFactory {
    store: Arc<InstrumentedObjectStore>,
    cache: Arc<FoyerBlockCache>,
}

impl FoyerVortexReaderFactory {
    pub fn new(store: Arc<InstrumentedObjectStore>, cache: Arc<FoyerBlockCache>) -> Self {
        Self { store, cache }
    }
}

impl VortexReaderFactory for FoyerVortexReaderFactory {
    fn create_reader(
        &self,
        file: &PartitionedFile,
        _session: &VortexSession,
    ) -> DFResult<Arc<dyn VortexReadAt>> {
        let size = file.object_meta.size;
        Ok(Arc::new(CachedVortexReadAt::new(
            Arc::clone(&self.store),
            Arc::clone(&self.cache),
            file.path().clone(),
            Some(size),
        )))
    }
}

#[derive(Debug)]
pub struct CachedVortexReadAt {
    store: Arc<InstrumentedObjectStore>,
    cache: Arc<FoyerBlockCache>,
    path: ObjectPath,
    uri: Arc<str>,
    known_size: Option<u64>,
}

impl CachedVortexReadAt {
    pub fn new(
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        path: ObjectPath,
        known_size: Option<u64>,
    ) -> Self {
        let uri: Arc<str> = Arc::from(format!("asura://{}", path));
        Self {
            store,
            cache,
            path,
            uri,
            known_size,
        }
    }

    fn to_aligned_handle(bytes: &[u8], alignment: Alignment) -> BufferHandle {
        let mut buf = BufferMut::<u8>::with_capacity_aligned(bytes.len(), alignment);
        buf.extend_from_slice(bytes);
        BufferHandle::new_host(buf.freeze())
    }
}

impl VortexReadAt for CachedVortexReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        let cfg = self.cache.config();
        Some(CoalesceConfig {
            distance: cfg.coalesce_max_gap_bytes,
            max_size: cfg.coalesce_max_span_bytes,
        })
    }

    fn concurrency(&self) -> usize {
        16
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        if let Some(sz) = self.known_size {
            return Box::pin(async move { Ok(sz) });
        }
        let store = Arc::clone(&self.store);
        let path = self.path.clone();
        Box::pin(async move {
            let meta = store
                .head(&path)
                .await
                .map_err(|e| vortex::error::vortex_err!("head error: {e}"))?;
            Ok(meta.size)
        })
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let store = Arc::clone(&self.store);
        let cache = Arc::clone(&self.cache);
        let path = self.path.clone();
        Box::pin(async move {
            let bytes = cache
                .get_or_fetch_range(store, &path, offset, length as u64)
                .await
                .map_err(|e| vortex::error::vortex_err!("foyer vortex read_at: {e}"))?;
            Ok(Self::to_aligned_handle(&bytes, alignment))
        })
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let store = Arc::clone(&self.store);
        let cache = Arc::clone(&self.cache);
        let path = self.path.clone();

        let fut = async move {
            let mut results: Vec<Option<(ReadAtRequest, VortexResult<BufferHandle>)>> =
                vec![None; requests.len()];
            let mut misses: Vec<(usize, ReadAtRequest)> = Vec::new();

            // 1. Serve cache hits straight from foyer RAM/NVMe
            for (idx, req) in requests.iter().copied().enumerate() {
                cache.stats().requests.fetch_add(1, Ordering::Relaxed);
                match cache
                    .get_cached(&path.to_string(), req.offset, req.length as u64)
                    .await
                {
                    Ok(Some(bytes)) => {
                        cache.stats().hits.fetch_add(1, Ordering::Relaxed);
                        results[idx] = Some((req, Ok(Self::to_aligned_handle(&bytes, req.alignment))));
                    }
                    _ => {
                        misses.push((idx, req));
                    }
                }
            }

            // 2. Coalesce cold misses into 256 KiB - 4 MiB object store range GETs
            if !misses.is_empty() {
                let cfg = cache.config();
                let coalescer = RangeCoalescer::new(
                    cfg.coalesce_max_gap_bytes,
                    cfg.coalesce_max_span_bytes,
                    cfg.coalesce_max_waste_ratio,
                );
                let miss_ranges: Vec<Range<u64>> = misses
                    .iter()
                    .map(|(_, r)| r.offset..(r.offset + r.length as u64))
                    .collect();
                let batches = coalescer.plan(&miss_ranges);
                cache
                    .stats()
                    .coalesced_raw_ranges
                    .fetch_add(miss_ranges.len() as u64, Ordering::Relaxed);
                cache
                    .stats()
                    .coalesced_fetches
                    .fetch_add(batches.len() as u64, Ordering::Relaxed);

                for batch in batches {
                    let fetch_start = batch.fetch_range.start;
                    let opts = GetOptions {
                        range: Some(GetRange::Bounded(batch.fetch_range.clone())),
                        ..Default::default()
                    };
                    match store.get_opts(&path, opts).await {
                        Ok(res) => match res.bytes().await {
                            Ok(buf) => {
                                for (miss_pos, r) in batch.slices {
                                    let (orig_idx, req) = misses[miss_pos];
                                    let rel_start = (r.start - fetch_start) as usize;
                                    let rel_end = (r.end - fetch_start) as usize;
                                    if rel_end <= buf.len() {
                                        let slice = &buf[rel_start..rel_end];
                                        cache.insert_block(
                                            &path.to_string(),
                                            req.offset,
                                            req.length as u64,
                                            slice.to_vec(),
                                        );
                                        cache.stats().misses.fetch_add(1, Ordering::Relaxed);
                                        results[orig_idx] = Some((
                                            req,
                                            Ok(Self::to_aligned_handle(slice, req.alignment)),
                                        ));
                                    } else {
                                        results[orig_idx] = Some((
                                            req,
                                            Err(vortex::error::vortex_err!("short coalesced read")),
                                        ));
                                    }
                                }
                            }
                            Err(e) => {
                                for (miss_pos, _) in batch.slices {
                                    let (orig_idx, req) = misses[miss_pos];
                                    results[orig_idx] = Some((
                                        req,
                                        Err(vortex::error::vortex_err!("coalesced read err: {e}")),
                                    ));
                                }
                            }
                        },
                        Err(e) => {
                            for (miss_pos, _) in batch.slices {
                                let (orig_idx, req) = misses[miss_pos];
                                results[orig_idx] = Some((
                                    req,
                                    Err(vortex::error::vortex_err!("coalesced get_opts err: {e}")),
                                ));
                            }
                        }
                    }
                }
            }

            results.into_iter().flatten().collect::<Vec<_>>()
        };

        stream::once(fut)
            .flat_map(stream::iter)
            .boxed()
    }
}

#[allow(dead_code)]
fn _unused_path(_: &StdPath) {}
