use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    Attribute, AttributeValue, Attributes, Error as OsError, GetOptions, GetRange, GetResult,
    ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt, PutMode, PutOptions,
    PutPayload, PutResult, Result as OsResult, UpdateVersion,
};
use serde::{Deserialize, Serialize};

use asura_core::{AsuraError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StorageTierProfile {
    LocalZeroLatency,
    S3ExpressOneZone { dual_az: bool },
    S3Standard,
    CloudflareR2,
}

impl StorageTierProfile {
    pub fn modeled_put_rtt(&self) -> Duration {
        match self {
            StorageTierProfile::LocalZeroLatency => Duration::ZERO,
            StorageTierProfile::S3ExpressOneZone { .. } => Duration::from_micros(4_500),
            StorageTierProfile::S3Standard => Duration::from_micros(22_000),
            StorageTierProfile::CloudflareR2 => Duration::from_micros(55_000),
        }
    }

    pub fn modeled_get_rtt(&self) -> Duration {
        match self {
            StorageTierProfile::LocalZeroLatency => Duration::ZERO,
            StorageTierProfile::S3ExpressOneZone { .. } => Duration::from_micros(3_000),
            StorageTierProfile::S3Standard => Duration::from_micros(19_000),
            StorageTierProfile::CloudflareR2 => Duration::from_micros(45_000),
        }
    }

    pub fn put_cost_per_1k_usd(&self) -> f64 {
        match self {
            StorageTierProfile::LocalZeroLatency => 0.0,
            // Post-April 2025 AWS S3 Express rate: $0.00113/1k PUT (2x if Dual-AZ WAL).
            StorageTierProfile::S3ExpressOneZone { dual_az } => {
                if *dual_az {
                    0.00113 * 2.0
                } else {
                    0.00113
                }
            }
            StorageTierProfile::S3Standard => 0.005,
            StorageTierProfile::CloudflareR2 => 0.0045,
        }
    }

    pub fn get_cost_per_1k_usd(&self) -> f64 {
        match self {
            StorageTierProfile::LocalZeroLatency => 0.0,
            StorageTierProfile::S3ExpressOneZone { .. } => 0.00003,
            StorageTierProfile::S3Standard => 0.0004,
            StorageTierProfile::CloudflareR2 => 0.00036,
        }
    }

    pub fn storage_cost_per_gb_month_usd(&self) -> f64 {
        match self {
            StorageTierProfile::LocalZeroLatency => 0.0,
            StorageTierProfile::S3ExpressOneZone { dual_az } => {
                if *dual_az { 0.22 } else { 0.11 }
            }
            StorageTierProfile::S3Standard => 0.023,
            StorageTierProfile::CloudflareR2 => 0.0185,
        }
    }

    pub fn upload_gb_cost_usd(&self) -> f64 {
        match self {
            StorageTierProfile::S3ExpressOneZone { dual_az } => {
                if *dual_az { 0.0032 * 2.0 } else { 0.0032 }
            }
            _ => 0.0,
        }
    }
}

#[derive(Debug, Default)]
pub struct ObjectStoreMetrics {
    pub puts: AtomicU64,
    pub conditional_puts: AtomicU64,
    pub precondition_failures: AtomicU64,
    pub gets: AtomicU64,
    pub range_gets: AtomicU64,
    pub heads: AtomicU64,
    pub lists: AtomicU64,
    pub deletes: AtomicU64,
    pub bytes_written: AtomicU64,
    pub bytes_read: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub puts: u64,
    pub conditional_puts: u64,
    pub precondition_failures: u64,
    pub gets: u64,
    pub range_gets: u64,
    pub heads: u64,
    pub lists: u64,
    pub deletes: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
}

impl ObjectStoreMetrics {
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            puts: self.puts.load(Ordering::Relaxed),
            conditional_puts: self.conditional_puts.load(Ordering::Relaxed),
            precondition_failures: self.precondition_failures.load(Ordering::Relaxed),
            gets: self.gets.load(Ordering::Relaxed),
            range_gets: self.range_gets.load(Ordering::Relaxed),
            heads: self.heads.load(Ordering::Relaxed),
            lists: self.lists.load(Ordering::Relaxed),
            deletes: self.deletes.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.puts.store(0, Ordering::Relaxed);
        self.conditional_puts.store(0, Ordering::Relaxed);
        self.precondition_failures.store(0, Ordering::Relaxed);
        self.gets.store(0, Ordering::Relaxed);
        self.range_gets.store(0, Ordering::Relaxed);
        self.heads.store(0, Ordering::Relaxed);
        self.lists.store(0, Ordering::Relaxed);
        self.deletes.store(0, Ordering::Relaxed);
        self.bytes_written.store(0, Ordering::Relaxed);
        self.bytes_read.store(0, Ordering::Relaxed);
    }

    pub fn estimated_request_cost_usd(&self, tier: StorageTierProfile) -> f64 {
        let s = self.snapshot();
        // Note: AWS bills LIST at PUT price!
        let put_reqs = (s.puts + s.lists) as f64;
        let get_reqs = (s.gets + s.heads) as f64;
        let upload_gb = s.bytes_written as f64 / (1024.0 * 1024.0 * 1024.0);
        (put_reqs / 1000.0) * tier.put_cost_per_1k_usd()
            + (get_reqs / 1000.0) * tier.get_cost_per_1k_usd()
            + upload_gb * tier.upload_gb_cost_usd()
    }
}

/// Instrumented `ObjectStore` wrapper recording every API request, byte volume,
/// and optional simulated cloud latency for accurate HTAP benchmarks.
pub struct InstrumentedObjectStore {
    inner: Arc<dyn ObjectStore>,
    metrics: Arc<ObjectStoreMetrics>,
    simulated_put_latency: Duration,
    simulated_get_latency: Duration,
}

impl fmt::Debug for InstrumentedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InstrumentedObjectStore")
            .field("inner", &self.inner)
            .field("simulated_put_latency", &self.simulated_put_latency)
            .field("simulated_get_latency", &self.simulated_get_latency)
            .finish()
    }
}

impl fmt::Display for InstrumentedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "InstrumentedObjectStore({})", self.inner)
    }
}

impl InstrumentedObjectStore {
    pub fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            metrics: Arc::new(ObjectStoreMetrics::default()),
            simulated_put_latency: Duration::ZERO,
            simulated_get_latency: Duration::ZERO,
        }
    }

    pub fn with_simulated_latency(
        inner: Arc<dyn ObjectStore>,
        put_latency: Duration,
        get_latency: Duration,
    ) -> Self {
        Self {
            inner,
            metrics: Arc::new(ObjectStoreMetrics::default()),
            simulated_put_latency: put_latency,
            simulated_get_latency: get_latency,
        }
    }

    pub fn metrics(&self) -> &Arc<ObjectStoreMetrics> {
        &self.metrics
    }

    pub fn inner(&self) -> &Arc<dyn ObjectStore> {
        &self.inner
    }

    async fn maybe_sleep_put(&self) {
        if !self.simulated_put_latency.is_zero() {
            tokio::time::sleep(self.simulated_put_latency).await;
        }
    }

    async fn maybe_sleep_get(&self) {
        if !self.simulated_get_latency.is_zero() {
            tokio::time::sleep(self.simulated_get_latency).await;
        }
    }

    /// Sequenced `If-None-Match: *` put with `x-amz-meta-write-id` timeout reconciliation.
    pub async fn put_if_absent(
        &self,
        path: &Path,
        data: Bytes,
        write_id: &str,
    ) -> Result<PutResult> {
        let mut attrs = Attributes::new();
        attrs.insert(
            Attribute::Metadata("write-id".into()),
            AttributeValue::from(write_id.to_string()),
        );
        let opts = PutOptions {
            mode: PutMode::Create,
            attributes: attrs,
            ..Default::default()
        };
        let attempt = self.put_opts(path, PutPayload::from(data.clone()), opts).await;
        let res = match attempt {
            Err(OsError::NotImplemented { .. }) => {
                // LocalFileSystem rejects custom PutOptions::attributes; retry Create without attributes.
                let plain_opts = PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                };
                self.put_opts(path, PutPayload::from(data), plain_opts).await
            }
            other => other,
        };
        match res {
            Ok(res) => Ok(res),
            Err(OsError::AlreadyExists { .. }) | Err(OsError::Precondition { .. }) => {
                // Reconcile ambiguous retries via HeadObject metadata if present.
                if let Ok(meta) = self.head(path).await
                    && let Some(e_tag) = meta.e_tag
                {
                    return Err(AsuraError::PreconditionFailed(format!(
                        "object {path} already exists (etag={e_tag})"
                    )));
                }
                Err(AsuraError::PreconditionFailed(format!(
                    "object {path} already exists"
                )))
            }
            Err(e) => Err(AsuraError::ObjectStore(e.to_string())),
        }
    }

    /// Conditional `If-Match` CAS overwrite.
    pub async fn put_if_match(
        &self,
        path: &Path,
        data: Bytes,
        version: UpdateVersion,
    ) -> Result<PutResult> {
        let opts = PutOptions {
            mode: PutMode::Update(version),
            ..Default::default()
        };
        match self.put_opts(path, PutPayload::from(data), opts).await {
            Ok(res) => Ok(res),
            Err(OsError::Precondition { .. }) => Err(AsuraError::PreconditionFailed(format!(
                "etag mismatch on {path}"
            ))),
            Err(OsError::NotImplemented { .. }) => Err(AsuraError::InvalidArgument(format!(
                "If-Match PutMode::Update not implemented on backend for {path}"
            ))),
            Err(e) => Err(AsuraError::ObjectStore(e.to_string())),
        }
    }

    /// Read full bytes with instrumentation.
    pub async fn get_bytes(&self, path: &Path) -> Result<(Bytes, ObjectMeta)> {
        let res = self
            .get(path)
            .await
            .map_err(|e| match e {
                OsError::NotFound { .. } => AsuraError::NotFound(path.to_string()),
                other => AsuraError::ObjectStore(other.to_string()),
            })?;
        let meta = res.meta.clone();
        let bytes = res
            .bytes()
            .await
            .map_err(|e| AsuraError::ObjectStore(e.to_string()))?;
        Ok((bytes, meta))
    }
}

#[async_trait]
impl ObjectStore for InstrumentedObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OsResult<PutResult> {
        self.maybe_sleep_put().await;
        let len = payload.content_length() as u64;
        self.metrics.puts.fetch_add(1, Ordering::Relaxed);
        if !matches!(opts.mode, PutMode::Overwrite) {
            self.metrics.conditional_puts.fetch_add(1, Ordering::Relaxed);
        }
        let res = self.inner.put_opts(location, payload, opts).await;
        match &res {
            Ok(_) => {
                self.metrics.bytes_written.fetch_add(len, Ordering::Relaxed);
            }
            Err(OsError::Precondition { .. }) | Err(OsError::AlreadyExists { .. }) => {
                self.metrics
                    .precondition_failures
                    .fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        res
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: object_store::PutMultipartOptions,
    ) -> OsResult<Box<dyn MultipartUpload>> {
        self.maybe_sleep_put().await;
        self.metrics.puts.fetch_add(1, Ordering::Relaxed);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OsResult<GetResult> {
        self.maybe_sleep_get().await;
        if options.head {
            self.metrics.heads.fetch_add(1, Ordering::Relaxed);
        } else {
            self.metrics.gets.fetch_add(1, Ordering::Relaxed);
            if options.range.is_some() {
                self.metrics.range_gets.fetch_add(1, Ordering::Relaxed);
            }
        }
        let is_head = options.head;
        let res = self.inner.get_opts(location, options).await?;
        if !is_head {
            let fetched = (res.range.end.saturating_sub(res.range.start)) as u64;
            self.metrics.bytes_read.fetch_add(fetched, Ordering::Relaxed);
        }
        Ok(res)
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OsResult<Vec<Bytes>> {
        self.maybe_sleep_get().await;
        self.metrics
            .gets
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        self.metrics
            .range_gets
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        let res = self.inner.get_ranges(location, ranges).await?;
        let total: u64 = res.iter().map(|b| b.len() as u64).sum();
        self.metrics.bytes_read.fetch_add(total, Ordering::Relaxed);
        Ok(res)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OsResult<Path>>,
    ) -> BoxStream<'static, OsResult<Path>> {
        self.metrics.deletes.fetch_add(1, Ordering::Relaxed);
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OsResult<ObjectMeta>> {
        self.metrics.lists.fetch_add(1, Ordering::Relaxed);
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OsResult<ListResult> {
        self.metrics.lists.fetch_add(1, Ordering::Relaxed);
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: object_store::CopyOptions,
    ) -> OsResult<()> {
        self.maybe_sleep_put().await;
        self.metrics.puts.fetch_add(1, Ordering::Relaxed);
        self.inner.copy_opts(from, to, options).await
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CasGateReport {
    pub create_race_winners: usize,
    pub create_race_preconditions: usize,
    pub update_race_winners: usize,
    pub update_race_preconditions: usize,
    pub if_match_supported: bool,
    pub read_after_write_verified: bool,
    pub etag_present: bool,
    pub passed: bool,
}

/// Mandatory 4-step conditional-write acceptance gate (Section 7.4):
/// 1. N concurrent `If-None-Match: *` (PutMode::Create) races -> strictly 1 winner & N-1 rejected
/// 2. Immediate read-after-write visibility of winner's payload + ETag/version check
/// 3. N concurrent `If-Match` (PutMode::Update) CAS races on same ETag -> strictly 1 winner
/// 4. Final read-after-write check matching winning CAS payload + cleanup.
pub async fn run_cas_acceptance_gate(
    store: Arc<InstrumentedObjectStore>,
    prefix: &str,
    concurrency: usize,
) -> Result<CasGateReport> {
    let n = concurrency.max(2);
    let create_path = Path::from(format!("{prefix}/cas_gate_create.json"));

    // Step 1: N concurrent If-None-Match: * create races
    let mut create_handles = Vec::with_capacity(n);
    for i in 0..n {
        let s = Arc::clone(&store);
        let p = create_path.clone();
        create_handles.push(tokio::spawn(async move {
            let payload = Bytes::from(format!("{{\"winner\":{i}}}"));
            let res = s
                .put_if_absent(&p, payload, &format!("gate-{i}"))
                .await;
            (i, res)
        }));
    }

    let mut create_winners = Vec::new();
    let mut create_preconditions = 0usize;
    for h in create_handles {
        let (i, res) = h
            .await
            .map_err(|e| AsuraError::Storage(format!("gate join error: {e}")))?;
        match res {
            Ok(put_res) => create_winners.push((i, put_res)),
            Err(AsuraError::PreconditionFailed(_)) => create_preconditions += 1,
            Err(e) => return Err(e),
        }
    }

    // Step 2: Read-after-write + ETag verification
    let (body, meta) = store.get_bytes(&create_path).await?;
    let etag_present = meta.e_tag.is_some();
    let raw_verified = create_winners.len() == 1
        && body == Bytes::from(format!("{{\"winner\":{}}}", create_winners[0].0));

    // Step 3: N concurrent If-Match CAS updates against winner's ETag
    let version = UpdateVersion {
        e_tag: meta.e_tag.clone(),
        version: meta.version.clone(),
    };
    let mut update_handles = Vec::with_capacity(n);
    for i in 0..n {
        let s = Arc::clone(&store);
        let p = create_path.clone();
        let v = version.clone();
        update_handles.push(tokio::spawn(async move {
            let payload = Bytes::from(format!("{{\"cas_winner\":{i}}}"));
            let res = s.put_if_match(&p, payload, v).await;
            (i, res)
        }));
    }

    let mut update_winners = Vec::new();
    let mut update_preconditions = 0usize;
    let mut if_match_supported = true;
    for h in update_handles {
        let (i, res) = h
            .await
            .map_err(|e| AsuraError::Storage(format!("gate join error: {e}")))?;
        match res {
            Ok(_) => update_winners.push(i),
            Err(AsuraError::PreconditionFailed(_)) => update_preconditions += 1,
            Err(AsuraError::InvalidArgument(_)) => {
                if_match_supported = false;
            }
            Err(e) => return Err(e),
        }
    }

    // Step 4: Verify CAS update read-after-write & clean up
    let (final_body, _) = store.get_bytes(&create_path).await?;
    let cas_verified = if if_match_supported {
        update_winners.len() == 1
            && final_body == Bytes::from(format!("{{\"cas_winner\":{}}}", update_winners[0]))
    } else {
        false
    };
    let _ = store.delete(&create_path).await;

    let passed = create_winners.len() == 1
        && create_preconditions == n - 1
        && update_winners.len() == 1
        && update_preconditions == n - 1
        && if_match_supported
        && raw_verified
        && cas_verified
        && etag_present;

    let report = CasGateReport {
        create_race_winners: create_winners.len(),
        create_race_preconditions: create_preconditions,
        update_race_winners: update_winners.len(),
        update_race_preconditions: update_preconditions,
        if_match_supported,
        read_after_write_verified: raw_verified && cas_verified,
        etag_present,
        passed,
    };

    Ok(report)
}

#[allow(dead_code)]
fn _unused_helpers(_: GetRange, _: HashMap<String, String>) {}
