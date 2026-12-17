use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow_array::RecordBatch;
use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use vortex::session::VortexSession;

use asura_core::{
    AsuraError, MvccKey, PRIMARY_INDEX_ID, Result, Row, TableId, TableSchema, TabletId, Value,
    rows_to_record_batch,
};
use asura_storage::{
    DeletionVectorBlob, FilterKind, FoyerBlockCache, InstrumentedObjectStore, ManifestManager,
    PuffinBlobInput, PuffinFile, SpFreshConfig, SpFreshIndex, SstFileMeta, SstLevel, SstReader,
    SstWriter, TantivySidecarIndex, VortexFileMeta, now_unix_ms, scan_vortex_to_batches,
    write_vortex_batches,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionJobStatus {
    Submitted,
    Scheduled,
    Running,
    Compacted,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionJobKind {
    L0ToL1Merge,
    L1ToL2VortexPivot { table_id: TableId },
    PartialVortexRewrite { table_id: TableId, vortex_path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionJob {
    pub job_id: String,
    pub tablet_id: TabletId,
    pub compactor_epoch: u64,
    pub kind: CompactionJobKind,
    pub status: CompactionJobStatus,
    pub worker_id: Option<String>,
    pub created_at_ms: u64,
    pub last_heartbeat_ms: u64,
    pub input_paths: Vec<String>,
    pub output_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompactionConfig {
    pub l0_merge_threshold: usize,
    /// Section 3.4 sweet spot: trigger proactive partial compaction at 10%–15% tombstone ratio.
    pub dv_partial_compaction_threshold: f64,
    pub worker_heartbeat_timeout_ms: u64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            l0_merge_threshold: 4,
            dv_partial_compaction_threshold: 0.12,
            worker_heartbeat_timeout_ms: 30_000,
        }
    }
}

/// Disaggregated Stateless Compaction Coordinator + Worker (RFC-0025 Plan -> Execute -> Commit):
/// - Merges L0 SSTs into L1 Sorted Runs (converting Blocked Bloom -> Compact Ribbon filters)
/// - Pivots L1 hot row deltas into ORDER BY-clustered L2+ Vortex 0.97 columnar files + Tantivy Puffin sidecars
/// - Resolves updates/deletes targeting existing L2 Vortex files into Iceberg v3 RoaringTreemap Deletion Vectors
/// - Executes proactive partial compaction when a Vortex file exceeds 10%–15% tombstone ratio
pub struct CompactionCoordinator {
    store: Arc<InstrumentedObjectStore>,
    cache: Arc<FoyerBlockCache>,
    manifests: Arc<ManifestManager>,
    vortex_session: VortexSession,
    config: CompactionConfig,
    tablet_id: TabletId,
}

impl CompactionCoordinator {
    pub fn new(
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        manifests: Arc<ManifestManager>,
        vortex_session: VortexSession,
        config: CompactionConfig,
        tablet_id: TabletId,
    ) -> Self {
        Self {
            store,
            cache,
            manifests,
            vortex_session,
            config,
            tablet_id,
        }
    }

    fn job_path(&self, job_id: &str) -> ObjectPath {
        ObjectPath::from(format!(
            "{}/tablets/{}/compactions/{job_id}.json",
            self.manifests.prefix(),
            self.tablet_id
        ))
    }

    async fn publish_job(&self, job: &CompactionJob) -> Result<()> {
        let path = self.job_path(&job.job_id);
        let bytes = Bytes::from(
            serde_json::to_vec(job).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        self.store
            .put_if_absent(&path, bytes, &Uuid::new_v4().to_string())
            .await?;
        Ok(())
    }

    async fn transition_job(&self, job: &mut CompactionJob, next: CompactionJobStatus) -> Result<()> {
        let path = self.job_path(&job.job_id);
        let (_, meta) = self.store.get_bytes(&path).await?;
        job.status = next;
        job.last_heartbeat_ms = now_unix_ms();
        let bytes = Bytes::from(
            serde_json::to_vec(job).map_err(|e| AsuraError::Storage(e.to_string()))?,
        );
        self.store
            .put_if_match(
                &path,
                bytes,
                object_store::UpdateVersion {
                    e_tag: meta.e_tag,
                    version: meta.version,
                },
            )
            .await?;
        Ok(())
    }

    /// Merges all L0 SSTs into a single L1 Sorted Run using Compact Ribbon filters (~28% filter RAM savings).
    pub async fn compact_l0_to_l1(&self) -> Result<Option<SstFileMeta>> {
        let manifest = self.manifests.init_or_load_tablet(self.tablet_id).await?;
        if manifest.l0_ssts.is_empty() {
            return Ok(None);
        }

        let mut job = CompactionJob {
            job_id: format!("l0-l1-{}", Uuid::new_v4().simple()),
            tablet_id: self.tablet_id,
            compactor_epoch: manifest.compactor_epoch,
            kind: CompactionJobKind::L0ToL1Merge,
            status: CompactionJobStatus::Submitted,
            worker_id: Some("worker-01".into()),
            created_at_ms: now_unix_ms(),
            last_heartbeat_ms: now_unix_ms(),
            input_paths: manifest.l0_ssts.iter().map(|s| s.path.clone()).collect(),
            output_paths: Vec::new(),
        };
        self.publish_job(&job).await?;
        self.transition_job(&mut job, CompactionJobStatus::Running)
            .await?;

        let mut merged_entries = Vec::new();
        for sst in &manifest.l0_ssts {
            let reader = SstReader::open(
                Arc::clone(&self.store),
                Arc::clone(&self.cache),
                ObjectPath::from(sst.path.clone()),
                sst.size_bytes,
            )
            .await?;
            merged_entries.extend(
                reader
                    .scan_all(Arc::clone(&self.store), Arc::clone(&self.cache), None)
                    .await?,
            );
        }

        // Deduplicate identical MVCC keys keeping latest entry
        merged_entries.sort_by(|a, b| a.mvcc_key.cmp(&b.mvcc_key));
        merged_entries.dedup_by(|a, b| a.mvcc_key == b.mvcc_key);

        let l1_name = format!(
            "{}/tablets/{}/sst/l1-{}-{}.sst",
            self.manifests.prefix(),
            self.tablet_id,
            manifest.manifest_seq,
            Uuid::new_v4().simple()
        );
        let l1_path = ObjectPath::from(l1_name.clone());
        let (footer, size_bytes) =
            SstWriter::write_to_store(&self.store, &l1_path, &merged_entries, SstLevel::L1)
                .await?;

        let l1_meta = SstFileMeta {
            path: l1_name.clone(),
            level: 1,
            min_key: footer.min_key,
            max_key: footer.max_key,
            min_ts: footer.min_ts,
            max_ts: footer.max_ts,
            num_entries: footer.num_entries,
            size_bytes: size_bytes as u64,
            filter_kind: FilterKind::Ribbon,
        };

        job.output_paths.push(l1_name);
        self.transition_job(&mut job, CompactionJobStatus::Compacted)
            .await?;

        // Coordinator validates input set and commits sequenced manifest
        let input_set: HashSet<String> = job.input_paths.iter().cloned().collect();
        let meta_out = l1_meta.clone();
        self.manifests
            .update_tablet_manifest(self.tablet_id, move |m| {
                m.l0_ssts.retain(|s| !input_set.contains(&s.path));
                m.l1_ssts.push(meta_out.clone());
                Ok(())
            })
            .await?;

        self.transition_job(&mut job, CompactionJobStatus::Completed)
            .await?;
        Ok(Some(l1_meta))
    }

    /// Pivots L0 + L1 row deltas for `schema` into sorted L2+ Vortex 0.97 columnar files,
    /// updates Iceberg v3 RoaringTreemap deletion vectors on existing L2 Vortex files when
    /// keys are updated/deleted, and generates Puffin Tantivy inverted text indexes.
    pub async fn pivot_to_vortex(
        &self,
        schema: &TableSchema,
    ) -> Result<Option<VortexFileMeta>> {
        // First ensure L0s are captured cleanly
        let manifest = self.manifests.init_or_load_tablet(self.tablet_id).await?;
        if manifest.l0_ssts.is_empty() && manifest.l1_ssts.is_empty() {
            return Ok(None);
        }

        let mut job = CompactionJob {
            job_id: format!("l1-vortex-{}", Uuid::new_v4().simple()),
            tablet_id: self.tablet_id,
            compactor_epoch: manifest.compactor_epoch,
            kind: CompactionJobKind::L1ToL2VortexPivot {
                table_id: schema.table_id,
            },
            status: CompactionJobStatus::Submitted,
            worker_id: Some("worker-01".into()),
            created_at_ms: now_unix_ms(),
            last_heartbeat_ms: now_unix_ms(),
            input_paths: manifest
                .l0_ssts
                .iter()
                .chain(manifest.l1_ssts.iter())
                .map(|s| s.path.clone())
                .collect(),
            output_paths: Vec::new(),
        };
        self.publish_job(&job).await?;
        self.transition_job(&mut job, CompactionJobStatus::Running)
            .await?;

        // Collect all MVCC entries: target table entries go to L2 Vortex, other tables stay in residual L1 SST.
        let mut all_entries = Vec::new();
        let mut residual_entries = Vec::new();
        for sst in manifest.l0_ssts.iter().chain(manifest.l1_ssts.iter()) {
            let reader = SstReader::open(
                Arc::clone(&self.store),
                Arc::clone(&self.cache),
                ObjectPath::from(sst.path.clone()),
                sst.size_bytes,
            )
            .await?;
            for e in reader
                .scan_all(Arc::clone(&self.store), Arc::clone(&self.cache), None)
                .await?
            {
                if MvccKey::table_id(&e.mvcc_key) == Some(schema.table_id) {
                    all_entries.push(e);
                } else {
                    residual_entries.push(e);
                }
            }
        }

        // Group by user primary key keeping latest commit_ts
        let mut latest_by_pk: BTreeMap<Vec<u8>, (u64, Option<Vec<u8>>)> = BTreeMap::new();
        for entry in all_entries {
            if let Ok(dec) = MvccKey::decode(&entry.mvcc_key)
                && dec.table_id == schema.table_id
                && dec.index_id == PRIMARY_INDEX_ID
            {
                latest_by_pk
                    .entry(dec.user_key)
                    .and_modify(|cur| {
                        if dec.commit_ts > cur.0 {
                            *cur = (dec.commit_ts, entry.value.clone());
                        }
                    })
                    .or_insert((dec.commit_ts, entry.value));
            }
        }

        if latest_by_pk.is_empty() {
            self.transition_job(&mut job, CompactionJobStatus::Completed)
                .await?;
            return Ok(None);
        }

        let next_file_seq = manifest
            .l2_vortex_files
            .iter()
            .map(|f| f.file_seq.max(f.delete_seq))
            .max()
            .unwrap_or(0)
            + 1;

        // 1. Resolve updates/deletes against existing L2 Vortex files into Puffin Deletion Vectors!
        let modified_pks: HashSet<Vec<u8>> = latest_by_pk.keys().cloned().collect();
        let mut updated_l2_files = manifest.l2_vortex_files.clone();
        for existing in &mut updated_l2_files {
            if !existing.matches_table(schema.table_id) || modified_pks.is_empty() {
                continue;
            }
            // Coarse min/max PK range pruning
            let any_overlap = modified_pks
                .iter()
                .any(|pk| *pk >= existing.min_pk && *pk <= existing.max_pk);
            if !any_overlap {
                continue;
            }
            let existing_dv = self.load_dv_for_file(existing).await?;
            let batches = scan_vortex_to_batches(
                Arc::clone(&self.store),
                Arc::clone(&self.cache),
                &ObjectPath::from(existing.path.clone()),
                existing.size_bytes,
                schema.to_arrow_schema(),
                None,
                &self.vortex_session,
            )
            .await?;

            let mut new_dv = existing_dv;
            let mut global_row_idx = 0u64;
            let mut newly_masked = 0u64;
            for batch in &batches {
                let rows = record_batch_to_rows(schema, batch)?;
                for row in rows {
                    let pk = schema.encode_pk_from_row(&row)?;
                    if modified_pks.contains(&pk) && !new_dv.contains(global_row_idx) {
                        new_dv.insert(global_row_idx);
                        newly_masked += 1;
                    }
                    global_row_idx += 1;
                }
            }

            if newly_masked > 0 {
                // Preserve existing Tantivy & SPFresh blobs if present, replacing only DV blob (<= 1 DV per file!)
                let mut blobs = vec![
                    DeletionVectorBlob {
                        delete_seq: next_file_seq,
                        deleted_rows: new_dv.clone(),
                    }
                    .to_puffin_input()?,
                ];
                let mut new_tv_idx = None;
                let mut new_sp_idx = None;
                if let (Some(old_puf), Some((t_off, t_len))) =
                    (&existing.puffin_path, existing.tantivy_offset_len)
                {
                    let tv_bytes = self
                        .cache
                        .get_or_fetch_range(
                            Arc::clone(&self.store),
                            &ObjectPath::from(old_puf.clone()),
                            t_off,
                            t_len,
                        )
                        .await?;
                    new_tv_idx = Some(blobs.len());
                    blobs.push(PuffinBlobInput {
                        blob_type: "tantivy-inverted-v1".into(),
                        data: tv_bytes.to_vec(),
                        properties: BTreeMap::new(),
                    });
                }
                if let (Some(old_puf), Some((s_off, s_len))) =
                    (&existing.puffin_path, existing.spfresh_offset_len)
                {
                    let sp_bytes = self
                        .cache
                        .get_or_fetch_range(
                            Arc::clone(&self.store),
                            &ObjectPath::from(old_puf.clone()),
                            s_off,
                            s_len,
                        )
                        .await?;
                    new_sp_idx = Some(blobs.len());
                    blobs.push(PuffinBlobInput {
                        blob_type: "spfresh-vector-v1".into(),
                        data: sp_bytes.to_vec(),
                        properties: BTreeMap::new(),
                    });
                }

                let new_puffin_name = format!(
                    "{}/tablets/{}/puffin/{}.puffin",
                    self.manifests.prefix(),
                    self.tablet_id,
                    Uuid::new_v4().simple()
                );
                let (p_footer, _) = PuffinFile::write_to_store(
                    &self.store,
                    &ObjectPath::from(new_puffin_name.clone()),
                    &blobs,
                )
                .await?;
                existing.puffin_path = Some(new_puffin_name);
                existing.dv_offset_len = Some((p_footer.blobs[0].offset, p_footer.blobs[0].length));
                existing.tantivy_offset_len =
                    new_tv_idx.map(|i| (p_footer.blobs[i].offset, p_footer.blobs[i].length));
                existing.spfresh_offset_len =
                    new_sp_idx.map(|i| (p_footer.blobs[i].offset, p_footer.blobs[i].length));
                existing.delete_seq = next_file_seq;
                existing.deleted_count = new_dv.len();
            }
        }

        // 2. Decode live non-deleted rows, sort by analytical ORDER BY key, write Vortex + Tantivy Puffin
        let mut live_rows = Vec::new();
        let mut min_pk: Option<Vec<u8>> = None;
        let mut max_pk: Option<Vec<u8>> = None;
        for (pk, (_ts, opt_val)) in latest_by_pk {
            if let Some(raw_row) = opt_val {
                let row = Row::decode_compact(&raw_row)?;
                min_pk = Some(match min_pk {
                    Some(m) => m.min(pk.clone()),
                    None => pk.clone(),
                });
                max_pk = Some(match max_pk {
                    Some(m) => m.max(pk),
                    None => pk,
                });
                live_rows.push(row);
            }
        }

        let new_vortex_meta = if !live_rows.is_empty() {
            sort_rows_by_order_by(schema, &mut live_rows);
            let batch = rows_to_record_batch(schema, &live_rows)?;
            let vx_name = format!(
                "{}/tablets/{}/vortex/t{}-seq{:06}-{}.vortex",
                self.manifests.prefix(),
                self.tablet_id,
                schema.table_id,
                next_file_seq,
                Uuid::new_v4().simple()
            );
            let vx_size = write_vortex_batches(
                &self.store,
                &ObjectPath::from(vx_name.clone()),
                schema.to_arrow_schema(),
                &[batch],
                &self.vortex_session,
            )
            .await?;

            // Build optional Tantivy BM25 and SPFresh Vector sidecars inside one Puffin file.
            let (puffin_path, tantivy_offset_len, spfresh_offset_len) =
                self.build_and_write_sidecars(schema, &live_rows).await?;

            let meta = VortexFileMeta {
                table_id: schema.table_id,
                path: vx_name.clone(),
                puffin_path,
                dv_offset_len: None,
                tantivy_offset_len,
                spfresh_offset_len,
                file_seq: next_file_seq,
                delete_seq: 0,
                row_count: live_rows.len() as u64,
                deleted_count: 0,
                size_bytes: vx_size,
                min_pk: min_pk.unwrap_or_default(),
                max_pk: max_pk.unwrap_or_default(),
            };
            updated_l2_files.push(meta.clone());
            job.output_paths.push(vx_name);
            Some(meta)
        } else {
            None
        };

        let residual_l1 = if !residual_entries.is_empty() {
            residual_entries.sort_by(|a, b| a.mvcc_key.cmp(&b.mvcc_key));
            residual_entries.dedup_by(|a, b| a.mvcc_key == b.mvcc_key);
            let res_name = format!(
                "{}/tablets/{}/sst/l1-residual-{}-{}.sst",
                self.manifests.prefix(),
                self.tablet_id,
                manifest.manifest_seq,
                Uuid::new_v4().simple()
            );
            let (footer, size_bytes) = SstWriter::write_to_store(
                &self.store,
                &ObjectPath::from(res_name.clone()),
                &residual_entries,
                SstLevel::L1,
            )
            .await?;
            job.output_paths.push(res_name.clone());
            Some(SstFileMeta {
                path: res_name,
                level: 1,
                min_key: footer.min_key,
                max_key: footer.max_key,
                min_ts: footer.min_ts,
                max_ts: footer.max_ts,
                num_entries: footer.num_entries,
                size_bytes: size_bytes as u64,
                filter_kind: FilterKind::Ribbon,
            })
        } else {
            None
        };

        self.transition_job(&mut job, CompactionJobStatus::Compacted)
            .await?;

        let consumed_ssts: HashSet<String> = job.input_paths.iter().cloned().collect();
        let final_l2 = updated_l2_files;
        let residual_clone = residual_l1.clone();
        self.manifests
            .update_tablet_manifest(self.tablet_id, move |m| {
                m.l0_ssts.retain(|s| !consumed_ssts.contains(&s.path));
                m.l1_ssts.retain(|s| !consumed_ssts.contains(&s.path));
                if let Some(res) = &residual_clone {
                    m.l1_ssts.push(res.clone());
                }
                m.l2_vortex_files = final_l2.clone();
                Ok(())
            })
            .await?;

        self.transition_job(&mut job, CompactionJobStatus::Completed)
            .await?;

        Ok(new_vortex_meta)
    }

    /// Proactive partial compaction (Section 3.4): rewrites any Vortex file whose tombstone ratio
    /// meets or exceeds `dv_partial_compaction_threshold` (default 12% inside 10%-15% sweet spot),
    /// stripping deleted rows and resetting deletion vector overhead to zero.
    pub async fn run_proactive_partial_compaction(
        &self,
        schema: &TableSchema,
    ) -> Result<Vec<VortexFileMeta>> {
        let manifest = self.manifests.init_or_load_tablet(self.tablet_id).await?;
        let mut rewritten = Vec::new();

        for file in &manifest.l2_vortex_files {
            if !file.matches_table(schema.table_id)
                || file.tombstone_ratio() < self.config.dv_partial_compaction_threshold
            {
                continue;
            }
            let dv = self.load_dv_for_file(file).await?;
            let batches = scan_vortex_to_batches(
                Arc::clone(&self.store),
                Arc::clone(&self.cache),
                &ObjectPath::from(file.path.clone()),
                file.size_bytes,
                schema.to_arrow_schema(),
                Some(&dv),
                &self.vortex_session,
            )
            .await?;

            let mut live_rows = Vec::new();
            for b in &batches {
                live_rows.extend(record_batch_to_rows(schema, b)?);
            }
            if live_rows.is_empty() {
                let old_path = file.path.clone();
                self.manifests
                    .update_tablet_manifest(self.tablet_id, move |m| {
                        m.l2_vortex_files.retain(|f| f.path != old_path);
                        Ok(())
                    })
                    .await?;
                continue;
            }

            sort_rows_by_order_by(schema, &mut live_rows);
            let mut min_pk: Option<Vec<u8>> = None;
            let mut max_pk: Option<Vec<u8>> = None;
            for r in &live_rows {
                let pk = schema.encode_pk_from_row(r)?;
                min_pk = Some(match min_pk {
                    Some(m) => m.min(pk.clone()),
                    None => pk.clone(),
                });
                max_pk = Some(match max_pk {
                    Some(m) => m.max(pk),
                    None => pk,
                });
            }

            let batch = rows_to_record_batch(schema, &live_rows)?;
            let next_seq = manifest
                .l2_vortex_files
                .iter()
                .map(|f| f.file_seq.max(f.delete_seq))
                .max()
                .unwrap_or(0)
                + 1;
            let new_vx_name = format!(
                "{}/tablets/{}/vortex/t{}-partial-seq{:06}-{}.vortex",
                self.manifests.prefix(),
                self.tablet_id,
                schema.table_id,
                next_seq,
                Uuid::new_v4().simple()
            );
            let vx_size = write_vortex_batches(
                &self.store,
                &ObjectPath::from(new_vx_name.clone()),
                schema.to_arrow_schema(),
                &[batch],
                &self.vortex_session,
            )
            .await?;

            let (puffin_path, tantivy_offset_len, spfresh_offset_len) =
                self.build_and_write_sidecars(schema, &live_rows).await?;

            let new_meta = VortexFileMeta {
                table_id: schema.table_id,
                path: new_vx_name,
                puffin_path,
                dv_offset_len: None,
                tantivy_offset_len,
                spfresh_offset_len,
                file_seq: next_seq,
                delete_seq: 0,
                row_count: live_rows.len() as u64,
                deleted_count: 0,
                size_bytes: vx_size,
                min_pk: min_pk.unwrap_or_default(),
                max_pk: max_pk.unwrap_or_default(),
            };

            let old_path = file.path.clone();
            let meta_clone = new_meta.clone();
            self.manifests
                .update_tablet_manifest(self.tablet_id, move |m| {
                    m.l2_vortex_files.retain(|f| f.path != old_path);
                    m.l2_vortex_files.push(meta_clone.clone());
                    Ok(())
                })
                .await?;

            rewritten.push(new_meta);
        }
        Ok(rewritten)
    }

    async fn build_and_write_sidecars(
        &self,
        schema: &TableSchema,
        live_rows: &[Row],
    ) -> Result<(Option<String>, Option<(u64, u64)>, Option<(u64, u64)>)> {
        let mut blobs: Vec<PuffinBlobInput> = Vec::new();
        let mut tv_blob_idx: Option<usize> = None;
        let mut vec_blob_idx: Option<usize> = None;

        if !schema.text_index_columns.is_empty() {
            let text_col_indices: Vec<usize> = schema
                .text_index_columns
                .iter()
                .filter_map(|c| schema.column_index(c))
                .collect();
            if !text_col_indices.is_empty() {
                let docs: Vec<(u64, String)> = live_rows
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| {
                        let joined = text_col_indices
                            .iter()
                            .filter_map(|&ci| match r.values.get(ci) {
                                Some(Value::Utf8(s)) => Some(s.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        (idx as u64, joined)
                    })
                    .collect();
                tv_blob_idx = Some(blobs.len());
                blobs.push(TantivySidecarIndex::build_blob(
                    docs.iter().map(|(i, s)| (*i, s.as_str())),
                )?);
            }
        }

        if let Some((vec_col, metric)) = schema.vector_index_columns.first()
            && let Some(col_idx) = schema.column_index(vec_col)
            && let asura_core::ColumnType::Vector(dim) = schema.columns[col_idx].col_type
        {
            let items: Vec<(u64, &[f32])> = live_rows
                .iter()
                .enumerate()
                .filter_map(|(idx, r)| match r.values.get(col_idx) {
                    Some(Value::Vector(v)) if !v.is_empty() => Some((idx as u64, v.as_slice())),
                    _ => None,
                })
                .collect();
            if !items.is_empty() {
                let cfg = SpFreshConfig {
                    metric: *metric,
                    ..Default::default()
                };
                let idx = SpFreshIndex::build(dim, items.into_iter(), cfg);
                vec_blob_idx = Some(blobs.len());
                blobs.push(idx.to_puffin_input()?);
            }
        }

        if blobs.is_empty() {
            return Ok((None, None, None));
        }

        let p_name = format!(
            "{}/tablets/{}/puffin/{}.puffin",
            self.manifests.prefix(),
            self.tablet_id,
            Uuid::new_v4().simple()
        );
        let (p_footer, _) =
            PuffinFile::write_to_store(&self.store, &ObjectPath::from(p_name.clone()), &blobs)
                .await?;
        let tv_off = tv_blob_idx.map(|i| (p_footer.blobs[i].offset, p_footer.blobs[i].length));
        let vec_off = vec_blob_idx.map(|i| (p_footer.blobs[i].offset, p_footer.blobs[i].length));
        Ok((Some(p_name), tv_off, vec_off))
    }

    pub async fn load_dv_for_file(&self, file: &VortexFileMeta) -> Result<RoaringTreemap> {
        if let (Some(p_path), Some((off, len))) = (&file.puffin_path, file.dv_offset_len) {
            let blob = self
                .cache
                .get_or_fetch_range(
                    Arc::clone(&self.store),
                    &ObjectPath::from(p_path.clone()),
                    off,
                    len,
                )
                .await?;
            Ok(DeletionVectorBlob::decode(&blob)?.deleted_rows)
        } else {
            Ok(RoaringTreemap::new())
        }
    }
}

pub fn record_batch_to_rows(schema: &TableSchema, batch: &RecordBatch) -> Result<Vec<Row>> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Float64Type, Int64Type, TimestampMicrosecondType};
    use arrow_array::Array;

    let mut rows = Vec::with_capacity(batch.num_rows());
    for row_idx in 0..batch.num_rows() {
        let mut values = Vec::with_capacity(schema.columns.len());
        for (col_idx, col) in schema.columns.iter().enumerate() {
            let arr = batch.column(col_idx);
            if arr.is_null(row_idx) {
                values.push(Value::Null);
                continue;
            }
            let val = match col.col_type {
                asura_core::ColumnType::Int64 => {
                    Value::Int64(arr.as_primitive::<Int64Type>().value(row_idx))
                }
                asura_core::ColumnType::Float64 => {
                    Value::Float64(arr.as_primitive::<Float64Type>().value(row_idx))
                }
                asura_core::ColumnType::Utf8 => {
                    if let Some(s_arr) = arr.as_string_opt::<i32>() {
                        Value::Utf8(s_arr.value(row_idx).to_string())
                    } else if let Some(s_arr) = arr.as_string_view_opt() {
                        Value::Utf8(s_arr.value(row_idx).to_string())
                    } else {
                        return Err(AsuraError::Storage("unexpected string array type".into()));
                    }
                }
                asura_core::ColumnType::Bool => Value::Bool(arr.as_boolean().value(row_idx)),
                asura_core::ColumnType::Bytes => {
                    Value::Bytes(arr.as_binary::<i32>().value(row_idx).to_vec())
                }
                asura_core::ColumnType::TimestampMicros => {
                    Value::Timestamp(arr.as_primitive::<TimestampMicrosecondType>().value(row_idx))
                }
                asura_core::ColumnType::Vector(_) => {
                    let fsl = arr.as_fixed_size_list_opt().ok_or_else(|| {
                        AsuraError::Storage("expected FixedSizeList array for Vector column".into())
                    })?;
                    let slice = fsl.value(row_idx);
                    let floats = slice.as_primitive::<Float32Type>();
                    Value::Vector(floats.values().to_vec())
                }
            };
            values.push(val);
        }
        rows.push(Row::new(values));
    }
    Ok(rows)
}

fn sort_rows_by_order_by(schema: &TableSchema, rows: &mut [Row]) {
    let sort_cols: Vec<usize> = if schema.order_by.is_empty() {
        schema.pk_indices().unwrap_or_default()
    } else {
        schema
            .order_by
            .iter()
            .filter_map(|c| schema.column_index(c))
            .collect()
    };
    if sort_cols.is_empty() {
        return;
    }
    rows.sort_by(|a, b| {
        for &ci in &sort_cols {
            let ord = compare_values(&a.values[ci], &b.values[ci]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        std::cmp::Ordering::Equal
    });
}

fn compare_values(a: &Value, b: &Value) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Null, _) => Ordering::Less,
        (_, Value::Null) => Ordering::Greater,
        (Value::Int64(x), Value::Int64(y)) => x.cmp(y),
        (Value::Float64(x), Value::Float64(y)) => x.total_cmp(y),
        (Value::Utf8(x), Value::Utf8(y)) => x.cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Bytes(x), Value::Bytes(y)) => x.cmp(y),
        (Value::Timestamp(x), Value::Timestamp(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

/// Keeps unused HashMap import silent if needed or cleanly removed.
#[allow(dead_code)]
fn _unused(_: HashMap<u64, u64>) {}
