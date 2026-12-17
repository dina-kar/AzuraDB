use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStoreExt, UpdateVersion};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use asura_core::{AsuraError, Result, TableId, TableSchema, TabletId, Timestamp};

use crate::object_store_ext::InstrumentedObjectStore;
use crate::sst::FilterKind;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SstFileMeta {
    pub path: String,
    pub level: u8,
    pub min_key: Vec<u8>,
    pub max_key: Vec<u8>,
    pub min_ts: Timestamp,
    pub max_ts: Timestamp,
    pub num_entries: u64,
    pub size_bytes: u64,
    pub filter_kind: FilterKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VortexFileMeta {
    #[serde(default)]
    pub table_id: TableId,
    pub path: String,
    pub puffin_path: Option<String>,
    pub dv_offset_len: Option<(u64, u64)>,
    pub tantivy_offset_len: Option<(u64, u64)>,
    #[serde(default)]
    pub spfresh_offset_len: Option<(u64, u64)>,
    pub file_seq: u64,
    pub delete_seq: u64,
    pub row_count: u64,
    pub deleted_count: u64,
    pub size_bytes: u64,
    pub min_pk: Vec<u8>,
    pub max_pk: Vec<u8>,
}

impl VortexFileMeta {
    pub fn matches_table(&self, table_id: TableId) -> bool {
        self.table_id == 0 || self.table_id == table_id
    }

    pub fn tombstone_ratio(&self) -> f64 {
        if self.row_count == 0 {
            0.0
        } else {
            self.deleted_count as f64 / self.row_count as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReaderCheckpoint {
    pub checkpoint_id: String,
    pub pinned_manifest_seq: u64,
    pub expires_at_unix_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalCatalogManifest {
    pub seq: u64,
    pub schema_version: u64,
    pub tables: BTreeMap<TableId, TableSchema>,
    pub num_tablets: u32,
    pub created_at_unix_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabletManifest {
    pub tablet_id: TabletId,
    pub manifest_seq: u64,
    pub compactor_epoch: u64,
    pub wal_low_watermark_seq: u64,
    pub latest_l0_ts: Timestamp,
    pub l0_ssts: Vec<SstFileMeta>,
    pub l1_ssts: Vec<SstFileMeta>,
    pub l2_vortex_files: Vec<VortexFileMeta>,
    pub active_checkpoints: Vec<ReaderCheckpoint>,
}

impl TabletManifest {
    pub fn empty(tablet_id: TabletId) -> Self {
        Self {
            tablet_id,
            manifest_seq: 0,
            compactor_epoch: 1,
            wal_low_watermark_seq: 0,
            latest_l0_ts: 0,
            l0_ssts: Vec::new(),
            l1_ssts: Vec::new(),
            l2_vortex_files: Vec::new(),
            active_checkpoints: Vec::new(),
        }
    }
}

/// Durable RFC-0026 GC boundary fence preventing stale-writer ABA resurrection
/// after GC deletes old sequenced manifests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestBoundaryFence {
    pub min_allowed_seq: u64,
    pub updated_at_unix_ms: u64,
}

#[derive(Debug)]
pub struct ManifestManager {
    store: Arc<InstrumentedObjectStore>,
    prefix: String,
    cached_catalog: RwLock<Option<GlobalCatalogManifest>>,
    cached_tablets: RwLock<BTreeMap<TabletId, TabletManifest>>,
}

impl ManifestManager {
    pub fn new(store: Arc<InstrumentedObjectStore>, prefix: impl Into<String>) -> Self {
        Self {
            store,
            prefix: prefix.into(),
            cached_catalog: RwLock::new(None),
            cached_tablets: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    fn catalog_path(&self, seq: u64) -> ObjectPath {
        ObjectPath::from(format!("{}/catalog/{seq:06}.manifest", self.prefix))
    }

    pub fn tablet_manifest_path(&self, tablet_id: TabletId, seq: u64) -> ObjectPath {
        ObjectPath::from(format!(
            "{}/tablets/{tablet_id}/manifests/{seq:06}.manifest",
            self.prefix
        ))
    }

    pub fn tablet_boundary_path(&self, tablet_id: TabletId) -> ObjectPath {
        ObjectPath::from(format!(
            "{}/tablets/{tablet_id}/manifests/.boundary",
            self.prefix
        ))
    }

    /// Initialize global catalog manifest seq=1 if absent.
    pub async fn init_or_load_catalog(&self) -> Result<GlobalCatalogManifest> {
        let p1 = self.catalog_path(1);
        let init = GlobalCatalogManifest {
            seq: 1,
            schema_version: 1,
            tables: BTreeMap::new(),
            num_tablets: 1,
            created_at_unix_ms: now_unix_ms(),
        };
        let bytes = Bytes::from(
            serde_json::to_vec(&init).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        match self
            .store
            .put_if_absent(&p1, bytes, &Uuid::new_v4().to_string())
            .await
        {
            Ok(_) => {
                *self.cached_catalog.write() = Some(init.clone());
                Ok(init)
            }
            Err(AsuraError::PreconditionFailed(_)) => self.load_latest_catalog().await,
            Err(e) => Err(e),
        }
    }

    /// Exponential suffix probing without LIST (Section 3.5).
    pub async fn load_latest_catalog(&self) -> Result<GlobalCatalogManifest> {
        let mut known_seq = self
            .cached_catalog
            .read()
            .as_ref()
            .map(|c| c.seq)
            .unwrap_or(1);

        // Probe exponentially to bracket upper bound without expensive LIST calls.
        let mut probe_seq = known_seq;
        let mut step = 1u64;
        loop {
            let p = self.catalog_path(probe_seq);
            if self.store.head(&p).await.is_ok() {
                known_seq = probe_seq;
                probe_seq += step;
                step = (step * 2).min(64);
            } else {
                break;
            }
        }

        // Binary search between known_seq and probe_seq
        let mut lo = known_seq;
        let mut hi = probe_seq;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self.store.head(&self.catalog_path(mid)).await.is_ok() {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let (bytes, _) = self.store.get_bytes(&self.catalog_path(lo)).await?;
        let cat: GlobalCatalogManifest =
            serde_json::from_slice(&bytes).map_err(|e| AsuraError::Storage(e.to_string()))?;
        *self.cached_catalog.write() = Some(cat.clone());
        Ok(cat)
    }

    pub async fn register_table(&self, schema: TableSchema) -> Result<GlobalCatalogManifest> {
        loop {
            let mut cur = self.init_or_load_catalog().await?;
            cur.seq += 1;
            cur.schema_version += 1;
            cur.tables.insert(schema.table_id, schema.clone());
            cur.created_at_unix_ms = now_unix_ms();
            let path = self.catalog_path(cur.seq);
            let bytes = Bytes::from(
                serde_json::to_vec(&cur).map_err(|e| AsuraError::Storage(e.to_string()))?,
            );
            match self
                .store
                .put_if_absent(&path, bytes, &Uuid::new_v4().to_string())
                .await
            {
                Ok(_) => {
                    *self.cached_catalog.write() = Some(cur.clone());
                    return Ok(cur);
                }
                Err(AsuraError::PreconditionFailed(_)) => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub async fn init_or_load_tablet(&self, tablet_id: TabletId) -> Result<TabletManifest> {
        let p0 = self.tablet_manifest_path(tablet_id, 1);
        let boundary_path = self.tablet_boundary_path(tablet_id);
        let init_boundary = ManifestBoundaryFence {
            min_allowed_seq: 0,
            updated_at_unix_ms: now_unix_ms(),
        };
        let _ = self
            .store
            .put_if_absent(
                &boundary_path,
                Bytes::from(serde_json::to_vec(&init_boundary).unwrap()),
                "init-boundary",
            )
            .await;

        let mut init = TabletManifest::empty(tablet_id);
        init.manifest_seq = 1;
        let bytes = Bytes::from(
            serde_json::to_vec(&init).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        match self
            .store
            .put_if_absent(&p0, bytes, &Uuid::new_v4().to_string())
            .await
        {
            Ok(_) => {
                self.cached_tablets.write().insert(tablet_id, init.clone());
                Ok(init)
            }
            Err(AsuraError::PreconditionFailed(_)) => self.load_latest_tablet(tablet_id).await,
            Err(e) => Err(e),
        }
    }

    /// Reads the latest sequenced tablet manifest via exponential probing from cached seq or GC boundary.
    pub async fn load_latest_tablet(&self, tablet_id: TabletId) -> Result<TabletManifest> {
        let cached_seq = self
            .cached_tablets
            .read()
            .get(&tablet_id)
            .map(|m| m.manifest_seq);

        let boundary = self.read_boundary(tablet_id).await.unwrap_or(0);
        let start_seq = cached_seq.unwrap_or(1).max(boundary + 1);

        let mut known_seq = start_seq;
        // Ensure start_seq exists; if not, probe forward from boundary + 1
        if self
            .store
            .head(&self.tablet_manifest_path(tablet_id, known_seq))
            .await
            .is_err()
        {
            known_seq = boundary + 1;
        }

        let mut probe_seq = known_seq;
        let mut step = 1u64;
        loop {
            let p = self.tablet_manifest_path(tablet_id, probe_seq);
            if self.store.head(&p).await.is_ok() {
                known_seq = probe_seq;
                probe_seq += step;
                step = (step * 2).min(64);
            } else {
                break;
            }
        }

        let mut lo = known_seq;
        let mut hi = probe_seq;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if self
                .store
                .head(&self.tablet_manifest_path(tablet_id, mid))
                .await
                .is_ok()
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let (bytes, _) = self
            .store
            .get_bytes(&self.tablet_manifest_path(tablet_id, lo))
            .await?;
        let manifest: TabletManifest =
            serde_json::from_slice(&bytes).map_err(|e| AsuraError::Storage(e.to_string()))?;
        self.cached_tablets
            .write()
            .insert(tablet_id, manifest.clone());
        Ok(manifest)
    }

    pub async fn load_tablet_at_seq(
        &self,
        tablet_id: TabletId,
        seq: u64,
    ) -> Result<TabletManifest> {
        let (bytes, _) = self
            .store
            .get_bytes(&self.tablet_manifest_path(tablet_id, seq))
            .await?;
        serde_json::from_slice(&bytes).map_err(|e| AsuraError::Storage(e.to_string()))
    }

    /// Sequenced `If-None-Match: *` manifest commit with RFC-0026 post-PUT boundary check!
    pub async fn commit_next_tablet_manifest(
        &self,
        tablet_id: TabletId,
        mut next: TabletManifest,
    ) -> Result<TabletManifest> {
        let expected_seq = next.manifest_seq;
        let boundary = self.read_boundary(tablet_id).await.unwrap_or(0);
        if expected_seq <= boundary {
            return Err(AsuraError::Fenced(format!(
                "manifest seq {expected_seq} <= GC boundary {boundary}"
            )));
        }

        next.tablet_id = tablet_id;
        let path = self.tablet_manifest_path(tablet_id, expected_seq);
        let bytes = Bytes::from(
            serde_json::to_vec(&next).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        self.store
            .put_if_absent(&path, bytes, &Uuid::new_v4().to_string())
            .await?;

        // Mandatory RFC-0026 post-PUT boundary verification to defeat ABA resurrection!
        let post_boundary = self.read_boundary(tablet_id).await.unwrap_or(0);
        if expected_seq <= post_boundary {
            let _ = self.store.delete(&path).await;
            return Err(AsuraError::Fenced(format!(
                "ABA race detected: committed seq {expected_seq} <= boundary {post_boundary}"
            )));
        }

        self.cached_tablets.write().insert(tablet_id, next.clone());
        Ok(next)
    }

    /// Optimistic CAS update helper over sequenced tablet manifests.
    pub async fn update_tablet_manifest<F>(
        &self,
        tablet_id: TabletId,
        mut f: F,
    ) -> Result<TabletManifest>
    where
        F: FnMut(&mut TabletManifest) -> Result<()>,
    {
        for _attempt in 0..32 {
            let mut cur = self.init_or_load_tablet(tablet_id).await?;
            cur.manifest_seq += 1;
            f(&mut cur)?;
            match self.commit_next_tablet_manifest(tablet_id, cur).await {
                Ok(committed) => return Ok(committed),
                Err(AsuraError::PreconditionFailed(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(AsuraError::PreconditionFailed(
            "exceeded manifest CAS retry budget".into(),
        ))
    }

    pub async fn read_boundary(&self, tablet_id: TabletId) -> Result<u64> {
        let p = self.tablet_boundary_path(tablet_id);
        let (bytes, _) = self.store.get_bytes(&p).await?;
        let fence: ManifestBoundaryFence =
            serde_json::from_slice(&bytes).map_err(|e| AsuraError::Storage(e.to_string()))?;
        Ok(fence.min_allowed_seq)
    }

    /// CAS-advance the durable GC boundary fence before deleting sequenced manifests <= `new_min_seq`.
    pub async fn advance_boundary_cas(
        &self,
        tablet_id: TabletId,
        new_min_seq: u64,
    ) -> Result<u64> {
        let p = self.tablet_boundary_path(tablet_id);
        let (bytes, meta) = self.store.get_bytes(&p).await?;
        let current: ManifestBoundaryFence =
            serde_json::from_slice(&bytes).map_err(|e| AsuraError::Storage(e.to_string()))?;
        if new_min_seq <= current.min_allowed_seq {
            return Ok(current.min_allowed_seq);
        }
        let next = ManifestBoundaryFence {
            min_allowed_seq: new_min_seq,
            updated_at_unix_ms: now_unix_ms(),
        };
        let payload = Bytes::from(
            serde_json::to_vec(&next).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        self.store
            .put_if_match(
                &p,
                payload,
                UpdateVersion {
                    e_tag: meta.e_tag,
                    version: meta.version,
                },
            )
            .await?;
        Ok(new_min_seq)
    }
}

pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
