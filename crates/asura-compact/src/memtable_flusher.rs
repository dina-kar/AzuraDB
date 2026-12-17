use std::sync::Arc;

use object_store::path::Path as ObjectPath;
use uuid::Uuid;

use asura_commit::ConsolidatedWalAggregator;
use asura_core::{
    MutationOp, MvccKey, PRIMARY_INDEX_ID, Result, TabletId, Timestamp,
};
use asura_storage::{
    FilterKind, InstrumentedObjectStore, ManifestManager, SstEntry, SstFileMeta, SstLevel, SstWriter,
    TabletManifest,
};

/// Flushes committed hot WAL tail entries into immutable L0 Row SSTables (Blocked Bloom filters)
/// and commits sequenced `TabletManifest` updates (`If-None-Match: *`).
pub struct MemtableFlusher {
    store: Arc<InstrumentedObjectStore>,
    manifests: Arc<ManifestManager>,
    wal: Arc<ConsolidatedWalAggregator>,
    tablet_id: TabletId,
}

impl MemtableFlusher {
    pub fn new(
        store: Arc<InstrumentedObjectStore>,
        manifests: Arc<ManifestManager>,
        wal: Arc<ConsolidatedWalAggregator>,
        tablet_id: TabletId,
    ) -> Self {
        Self {
            store,
            manifests,
            wal,
            tablet_id,
        }
    }

    /// Drains all WAL commits above the manifest's `wal_low_watermark_seq`,
    /// writes an immutable L0 SSTable, updates the sequenced manifest, and trims the hot WAL tail.
    pub async fn flush_once(&self) -> Result<Option<(SstFileMeta, TabletManifest)>> {
        let cur_manifest = self.manifests.init_or_load_tablet(self.tablet_id).await?;
        let low_wm = cur_manifest.wal_low_watermark_seq;
        let pending = self.wal.hot_tail().drain_unflushed_above(low_wm);
        if pending.is_empty() {
            return Ok(None);
        }

        let mut max_seq = low_wm;
        let mut max_ts: Timestamp = cur_manifest.latest_l0_ts;
        let mut entries = Vec::new();

        for (seq, tx) in &pending {
            max_seq = max_seq.max(*seq);
            max_ts = max_ts.max(tx.tau_commit);
            for op in &tx.mutations {
                match op {
                    MutationOp::Upsert {
                        table_id,
                        key,
                        row_bytes,
                        secondary_indexes,
                    } => {
                        entries.push(SstEntry {
                            mvcc_key: MvccKey::encode(*table_id, PRIMARY_INDEX_ID, key, tx.tau_commit),
                            value: Some(row_bytes.clone()),
                        });
                        for idx in secondary_indexes {
                            entries.push(SstEntry {
                                mvcc_key: MvccKey::encode(
                                    *table_id,
                                    idx.index_id,
                                    &idx.index_key,
                                    tx.tau_commit,
                                ),
                                value: Some(idx.value_bytes.clone()),
                            });
                        }
                    }
                    MutationOp::Delete {
                        table_id,
                        key,
                        secondary_indexes,
                    } => {
                        entries.push(SstEntry {
                            mvcc_key: MvccKey::encode(*table_id, PRIMARY_INDEX_ID, key, tx.tau_commit),
                            value: None,
                        });
                        for idx in secondary_indexes {
                            entries.push(SstEntry {
                                mvcc_key: MvccKey::encode(
                                    *table_id,
                                    idx.index_id,
                                    &idx.index_key,
                                    tx.tau_commit,
                                ),
                                value: None,
                            });
                        }
                    }
                }
            }
        }

        if entries.is_empty() {
            return Ok(None);
        }

        let sst_name = format!(
            "{}/tablets/{}/sst/l0-{:08}-{}.sst",
            self.manifests.prefix(),
            self.tablet_id,
            max_seq,
            Uuid::new_v4().simple()
        );
        let sst_path = ObjectPath::from(sst_name.clone());
        let (footer, size_bytes) =
            SstWriter::write_to_store(&self.store, &sst_path, &entries, SstLevel::L0).await?;

        let sst_meta = SstFileMeta {
            path: sst_name,
            level: 0,
            min_key: footer.min_key,
            max_key: footer.max_key,
            min_ts: footer.min_ts,
            max_ts: footer.max_ts,
            num_entries: footer.num_entries,
            size_bytes: size_bytes as u64,
            filter_kind: FilterKind::BlockedBloom,
        };

        let meta_clone = sst_meta.clone();
        let updated = self
            .manifests
            .update_tablet_manifest(self.tablet_id, move |m| {
                m.wal_low_watermark_seq = m.wal_low_watermark_seq.max(max_seq);
                m.latest_l0_ts = m.latest_l0_ts.max(max_ts);
                m.l0_ssts.push(meta_clone.clone());
                Ok(())
            })
            .await?;

        self.wal.hot_tail().advance_low_watermark(max_seq);
        Ok(Some((sst_meta, updated)))
    }
}
