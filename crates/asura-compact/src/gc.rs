use std::collections::HashSet;
use std::sync::Arc;

use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;

use asura_core::{Result, TabletId};
use asura_storage::{InstrumentedObjectStore, ManifestManager, now_unix_ms};

#[derive(Debug, Clone)]
pub struct GcReport {
    pub new_boundary_seq: u64,
    pub manifests_deleted: usize,
    pub objects_deleted: usize,
}

/// Boundary-Fenced Garbage Collector implementing SlateDB RFC-0004, Issue #1044,
/// and RFC-0026 invariants (Section 5.3).
pub struct BoundaryGarbageCollector {
    store: Arc<InstrumentedObjectStore>,
    manifests: Arc<ManifestManager>,
    tablet_id: TabletId,
    min_age_ms: u64,
}

impl BoundaryGarbageCollector {
    pub fn new(
        store: Arc<InstrumentedObjectStore>,
        manifests: Arc<ManifestManager>,
        tablet_id: TabletId,
        min_age_ms: u64,
    ) -> Self {
        Self {
            store,
            manifests,
            tablet_id,
            min_age_ms,
        }
    }

    /// Runs a safe GC pass:
    /// 1. Honors active reader checkpoint leases (`min_pinned_seq`).
    /// 2. Honors low-watermark age fence (`now - min_age_ms`).
    /// 3. CAS-advances `.boundary` BEFORE deleting any sequenced manifest file (RFC-0026).
    /// 4. Sweeps unreferenced SST/Vortex objects superseded by latest manifest.
    pub async fn collect_once(&self, known_old_objects: &[String]) -> Result<GcReport> {
        let latest = self.manifests.init_or_load_tablet(self.tablet_id).await?;
        let now_ms = now_unix_ms();

        // Active reader leases prevent deleting pinned snapshots
        let min_pinned_seq = latest
            .active_checkpoints
            .iter()
            .filter(|cp| cp.expires_at_unix_ms > now_ms)
            .map(|cp| cp.pinned_manifest_seq)
            .min()
            .unwrap_or(latest.manifest_seq);

        // Keep at least the latest manifest and any snapshot pinned by active readers
        let safe_delete_up_to = min_pinned_seq.min(latest.manifest_seq).saturating_sub(1);
        let cur_boundary = self.manifests.read_boundary(self.tablet_id).await.unwrap_or(0);

        let mut manifests_deleted = 0usize;
        let new_boundary_seq = if safe_delete_up_to > cur_boundary {
            // Mandatory RFC-0026 ordering: CAS-advance `.boundary` FIRST!
            let adv = self
                .manifests
                .advance_boundary_cas(self.tablet_id, safe_delete_up_to)
                .await?;
            for seq in (cur_boundary + 1)..=adv {
                let p = self.manifests.tablet_manifest_path(self.tablet_id, seq);
                if self.store.delete(&p).await.is_ok() {
                    manifests_deleted += 1;
                }
            }
            adv
        } else {
            cur_boundary
        };

        // Sweep unreferenced data files outside live manifest & active checkpoints, respecting min_age_ms
        let mut live_paths: HashSet<String> = HashSet::new();
        for s in latest.l0_ssts.iter().chain(latest.l1_ssts.iter()) {
            live_paths.insert(s.path.clone());
        }
        for v in &latest.l2_vortex_files {
            live_paths.insert(v.path.clone());
            if let Some(p) = &v.puffin_path {
                live_paths.insert(p.clone());
            }
        }
        for cp in &latest.active_checkpoints {
            if cp.expires_at_unix_ms > now_ms
                && let Ok(pinned) = self
                    .manifests
                    .load_tablet_at_seq(self.tablet_id, cp.pinned_manifest_seq)
                    .await
            {
                for s in pinned.l0_ssts.iter().chain(pinned.l1_ssts.iter()) {
                    live_paths.insert(s.path.clone());
                }
                for v in &pinned.l2_vortex_files {
                    live_paths.insert(v.path.clone());
                    if let Some(p) = &v.puffin_path {
                        live_paths.insert(p.clone());
                    }
                }
            }
        }

        let mut objects_deleted = 0usize;
        for candidate in known_old_objects {
            if live_paths.contains(candidate) {
                continue;
            }
            let obj_path = ObjectPath::from(candidate.clone());
            if let Ok(meta) = self.store.head(&obj_path).await {
                let age_ms = (now_ms as i64 - meta.last_modified.timestamp_millis()).max(0) as u64;
                if age_ms >= self.min_age_ms && self.store.delete(&obj_path).await.is_ok() {
                    objects_deleted += 1;
                }
            }
        }

        Ok(GcReport {
            new_boundary_seq,
            manifests_deleted,
            objects_deleted,
        })
    }
}
