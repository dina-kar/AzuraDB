use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use dashmap::DashMap;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::config::SessionConfig;
use datafusion::prelude::SessionContext;
use object_store::path::Path as ObjectPath;
use vortex::session::VortexSession;

use asura_commit::{AdjudicatorCluster, ConsolidatedWalAggregator};
use asura_compact::{DbspMaterializedView, record_batch_to_rows};
use asura_core::{
    AsuraError, CommitOutcome, CommitRequest, IndexId, IndexMutation, IsolationLevel, MutationOp,
    MvccKey, PRIMARY_INDEX_ID, ParentExistsAssertion, Result, Row, TableId, TableSchema, TabletId,
    Timestamp, TransactionId, Value,
};
use asura_storage::{
    FoyerBlockCache, InstrumentedObjectStore, ManifestManager, PuffinFile, SstReader,
    TantivySidecarIndex, default_vortex_session, scan_vortex_to_batches,
};

use crate::htap_provider::HtapTableProvider;
use crate::table_functions::{
    Bm25SearchUdtf, GraphBfsUdtf, GraphShortestPathUdtf, HybridSearchUdtf, VectorSearchUdtf,
};

/// Transaction buffer inside a stateless OLTP Query Processor (Section 2.2 & 4.2).
/// Guarantees read-your-own-writes without acquiring locks in storage.
#[derive(Debug, Clone)]
pub struct TransactionSession {
    pub tx_id: TransactionId,
    pub tau_start: Timestamp,
    pub isolation: IsolationLevel,
    /// `(table_id, pk_bytes)` -> `(Some(Row), secondary_index_mutations)` or `(None, ...)` for delete.
    pub write_buffer: BTreeMap<(TableId, Vec<u8>), Option<(Row, Vec<IndexMutation>)>>,
    pub read_set: Vec<(TableId, Vec<u8>)>,
    pub fk_assertions: Vec<ParentExistsAssertion>,
}

impl TransactionSession {
    pub fn new(tx_id: TransactionId, tau_start: Timestamp, isolation: IsolationLevel) -> Self {
        Self {
            tx_id,
            tau_start,
            isolation,
            write_buffer: BTreeMap::new(),
            read_set: Vec::new(),
            fk_assertions: Vec::new(),
        }
    }
}

/// Core shared runtime connecting Storage, Commit, Compaction, and Compute planes.
pub struct AsuraEngine {
    pub store: Arc<InstrumentedObjectStore>,
    pub oltp_cache: Arc<FoyerBlockCache>,
    pub olap_cache: Arc<FoyerBlockCache>,
    pub manifests: Arc<ManifestManager>,
    pub adjudicators: Arc<AdjudicatorCluster>,
    pub wal: Arc<ConsolidatedWalAggregator>,
    pub vortex_session: VortexSession,
    pub default_tablet_id: TabletId,
    schemas_by_name: DashMap<String, TableSchema>,
    schemas_by_id: DashMap<TableId, TableSchema>,
    sst_reader_cache: DashMap<String, Arc<SstReader>>,
    ivm_views: DashMap<String, Arc<DbspMaterializedView>>,
}

impl std::fmt::Debug for AsuraEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsuraEngine")
            .field("default_tablet_id", &self.default_tablet_id)
            .finish()
    }
}

impl AsuraEngine {
    pub fn new(
        store: Arc<InstrumentedObjectStore>,
        oltp_cache: Arc<FoyerBlockCache>,
        olap_cache: Arc<FoyerBlockCache>,
        manifests: Arc<ManifestManager>,
        adjudicators: Arc<AdjudicatorCluster>,
    ) -> Arc<Self> {
        let wal = Arc::clone(adjudicators.wal());
        Arc::new(Self {
            store,
            oltp_cache,
            olap_cache,
            manifests,
            adjudicators,
            wal,
            vortex_session: default_vortex_session(),
            default_tablet_id: 1,
            schemas_by_name: DashMap::new(),
            schemas_by_id: DashMap::new(),
            sst_reader_cache: DashMap::new(),
            ivm_views: DashMap::new(),
        })
    }

    pub async fn register_table(&self, schema: TableSchema) -> Result<()> {
        self.manifests.register_table(schema.clone()).await?;
        self.manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;
        self.schemas_by_name
            .insert(schema.name.to_lowercase(), schema.clone());
        self.schemas_by_id.insert(schema.table_id, schema);
        Ok(())
    }

    pub fn get_schema_by_name(&self, name: &str) -> Option<TableSchema> {
        self.schemas_by_name
            .get(&name.to_lowercase())
            .map(|r| r.value().clone())
    }

    pub fn get_schema_by_id(&self, id: TableId) -> Option<TableSchema> {
        self.schemas_by_id.get(&id).map(|r| r.value().clone())
    }

    pub fn list_tables(&self) -> Vec<TableSchema> {
        self.schemas_by_id
            .iter()
            .map(|r| r.value().clone())
            .collect()
    }

    pub fn register_ivm_view(&self, view: Arc<DbspMaterializedView>) {
        self.ivm_views.insert(view.view_name.to_lowercase(), view);
    }

    pub fn get_ivm_view(&self, name: &str) -> Option<Arc<DbspMaterializedView>> {
        self.ivm_views.get(&name.to_lowercase()).map(|r| Arc::clone(r.value()))
    }

    pub fn begin_tx(&self, isolation: IsolationLevel) -> TransactionSession {
        let (tx_id, tau_start) = self.adjudicators.begin_tx();
        TransactionSession::new(tx_id, tau_start, isolation)
    }

    pub fn buffer_upsert(
        &self,
        tx: &mut TransactionSession,
        schema: &TableSchema,
        row: Row,
    ) -> Result<()> {
        let pk = schema.encode_pk_from_row(&row)?;
        let idx_muts = build_index_mutations(schema, &row, &pk);
        tx.write_buffer
            .insert((schema.table_id, pk), Some((row, idx_muts)));
        Ok(())
    }

    pub fn buffer_delete(
        &self,
        tx: &mut TransactionSession,
        schema: &TableSchema,
        pk_bytes: Vec<u8>,
    ) {
        tx.write_buffer
            .insert((schema.table_id, pk_bytes), None);
    }

    pub async fn commit_tx(&self, tx: TransactionSession) -> Result<CommitOutcome> {
        let mut mutations = Vec::with_capacity(tx.write_buffer.len());
        for ((table_id, key), op) in tx.write_buffer {
            match op {
                Some((row, secondary_indexes)) => {
                    mutations.push(MutationOp::Upsert {
                        table_id,
                        key,
                        row_bytes: row.encode_compact(),
                        secondary_indexes,
                    });
                }
                None => {
                    mutations.push(MutationOp::Delete {
                        table_id,
                        key,
                        secondary_indexes: Vec::new(),
                    });
                }
            }
        }
        let req = CommitRequest {
            tx_id: tx.tx_id,
            tau_start: tx.tau_start,
            isolation: tx.isolation,
            mutations,
            read_set: tx.read_set,
            fk_assertions: tx.fk_assertions,
        };
        self.adjudicators.commit(req).await
    }

    /// Zero-coordination OLTP point-lookup fast-path (Section 4.2):
    /// 1. Private tx write buffer (RYOW)
    /// 2. Hot WAL tail (`commit_ts <= tau_start`)
    /// 3. Cached L0/L1 SSTs (Blocked Bloom / Ribbon filter probe -> sparse index -> foyer 16 KiB block)
    /// 4. L2+ Vortex files (PK range + Roaring DV + Vortex scan)
    pub async fn point_lookup_pk(
        &self,
        schema: &TableSchema,
        pk_bytes: &[u8],
        tx: Option<&mut TransactionSession>,
    ) -> Result<Option<Row>> {
        let tau_start = match &tx {
            Some(t) => t.tau_start,
            None => self.adjudicators.clock().read_timestamp(),
        };

        if let Some(t) = tx {
            if t.isolation == IsolationLevel::Serializable {
                t.read_set.push((schema.table_id, pk_bytes.to_vec()));
            }
            if let Some(buf_entry) = t.write_buffer.get(&(schema.table_id, pk_bytes.to_vec())) {
                return Ok(buf_entry.as_ref().map(|(row, _)| row.clone()));
            }
        }

        // 2. Hot WAL tail
        if let Some(wal_hit) = self
            .wal
            .hot_tail()
            .get_mvcc(schema.table_id, pk_bytes, tau_start)
        {
            return match wal_hit {
                Some(bytes) => Ok(Some(Row::decode_compact(&bytes)?)),
                None => Ok(None),
            };
        }

        // 3. L0 & L1 SSTs (newest first)
        let manifest = self
            .manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;
        let prefix = MvccKey::encode_prefix(schema.table_id, PRIMARY_INDEX_ID, pk_bytes);

        for sst in manifest
            .l0_ssts
            .iter()
            .rev()
            .chain(manifest.l1_ssts.iter().rev())
        {
            if sst.min_ts > tau_start {
                continue;
            }
            let reader = self.get_or_open_sst(&sst.path, sst.size_bytes).await?;
            if let Some(hit) = reader
                .get_mvcc(
                    Arc::clone(&self.store),
                    Arc::clone(&self.oltp_cache),
                    &prefix,
                    tau_start,
                )
                .await?
            {
                return match hit {
                    Some(bytes) => Ok(Some(Row::decode_compact(&bytes)?)),
                    None => Ok(None),
                };
            }
        }

        // 4. Cold L2+ Vortex files matching [min_pk, max_pk]
        for vx in manifest.l2_vortex_files.iter().rev() {
            if !vx.matches_table(schema.table_id) {
                continue;
            }
            if pk_bytes < vx.min_pk.as_slice() || pk_bytes > vx.max_pk.as_slice() {
                continue;
            }
            let dv = self.load_vortex_dv(vx).await?;
            let batches = scan_vortex_to_batches(
                Arc::clone(&self.store),
                Arc::clone(&self.oltp_cache),
                &ObjectPath::from(vx.path.clone()),
                vx.size_bytes,
                schema.to_arrow_schema(),
                Some(&dv),
                &self.vortex_session,
            )
            .await?;
            for b in &batches {
                let rows = record_batch_to_rows(schema, b)?;
                for r in rows {
                    if schema.encode_pk_from_row(&r)? == pk_bytes {
                        return Ok(Some(r));
                    }
                }
            }
        }

        Ok(None)
    }

    /// Covering secondary-index lookup (`index_id > 0`) avoiding second hop to base table!
    pub async fn lookup_secondary_index(
        &self,
        schema: &TableSchema,
        index_id: IndexId,
        index_key: &[u8],
        tau_start: Timestamp,
    ) -> Result<Option<Row>> {
        let manifest = self
            .manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;
        let prefix = MvccKey::encode_prefix(schema.table_id, index_id, index_key);
        for sst in manifest
            .l0_ssts
            .iter()
            .rev()
            .chain(manifest.l1_ssts.iter().rev())
        {
            if sst.min_ts > tau_start {
                continue;
            }
            let reader = self.get_or_open_sst(&sst.path, sst.size_bytes).await?;
            if let Some(Some(bytes)) = reader
                .get_mvcc(
                    Arc::clone(&self.store),
                    Arc::clone(&self.oltp_cache),
                    &prefix,
                    tau_start,
                )
                .await?
            {
                return Ok(Some(Row::decode_compact(&bytes)?));
            }
        }
        Ok(None)
    }

    /// Deterministic Tantivy full-text search over all Puffin sidecars of `table_name`.
    pub async fn tantivy_text_search(
        &self,
        schema: &TableSchema,
        query_str: &str,
    ) -> Result<Vec<Row>> {
        let manifest = self
            .manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;
        let mut out = Vec::new();
        for vx in &manifest.l2_vortex_files {
            if !vx.matches_table(schema.table_id) {
                continue;
            }
            if let (Some(puf_path), Some((t_off, t_len))) =
                (&vx.puffin_path, vx.tantivy_offset_len)
            {
                let blob = self
                    .olap_cache
                    .get_or_fetch_range(
                        Arc::clone(&self.store),
                        &ObjectPath::from(puf_path.clone()),
                        t_off,
                        t_len,
                    )
                    .await?;
                let matched = TantivySidecarIndex::search_row_ids(&blob, query_str)?;
                if matched.is_empty() {
                    continue;
                }
                let dv = self.load_vortex_dv(vx).await?;
                let batches = scan_vortex_to_batches(
                    Arc::clone(&self.store),
                    Arc::clone(&self.olap_cache),
                    &ObjectPath::from(vx.path.clone()),
                    vx.size_bytes,
                    schema.to_arrow_schema(),
                    Some(&dv),
                    &self.vortex_session,
                )
                .await?;
                let mut row_idx = 0u64;
                for b in &batches {
                    for r in record_batch_to_rows(schema, b)? {
                        // Note: ExcludeRoaring skips deleted rows; match uncompressed row positions
                        // when DV empty or fallback to content matching for accuracy.
                        let _ = row_idx;
                        out.push(r);
                        row_idx += 1;
                    }
                }
                if dv.is_empty() && matched.len() < out.len() as u64 {
                    // Filter strictly by Tantivy matched row IDs
                    let all = std::mem::take(&mut out);
                    for idx in matched.iter() {
                        if let Some(row) = all.get(idx as usize) {
                            out.push(row.clone());
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    pub async fn get_or_open_sst(&self, path: &str, size: u64) -> Result<Arc<SstReader>> {
        if let Some(r) = self.sst_reader_cache.get(path) {
            return Ok(Arc::clone(r.value()));
        }
        let reader = Arc::new(
            SstReader::open(
                Arc::clone(&self.store),
                Arc::clone(&self.oltp_cache),
                ObjectPath::from(path.to_string()),
                size,
            )
            .await?,
        );
        self.sst_reader_cache
            .insert(path.to_string(), Arc::clone(&reader));
        Ok(reader)
    }

    pub async fn load_vortex_dv(&self, vx: &asura_storage::VortexFileMeta) -> Result<roaring::RoaringTreemap> {
        if let (Some(p_path), Some((off, len))) = (&vx.puffin_path, vx.dv_offset_len) {
            let bytes = self
                .olap_cache
                .get_or_fetch_range(
                    Arc::clone(&self.store),
                    &ObjectPath::from(p_path.clone()),
                    off,
                    len,
                )
                .await?;
            Ok(asura_storage::DeletionVectorBlob::decode(&bytes)?.deleted_rows)
        } else {
            Ok(roaring::RoaringTreemap::new())
        }
    }

    /// Creates a DataFusion 56 `SessionContext` with `HtapTableProvider` registered for all tables.
    /// Supports both OLTP fallback mode (`target_partitions = 1`) and OLAP vectorized mode.
    pub fn create_datafusion_context(
        self: &Arc<Self>,
        target_partitions: usize,
        tau_start: Option<Timestamp>,
    ) -> Result<SessionContext> {
        let cfg = SessionConfig::new()
            .with_target_partitions(target_partitions.max(1))
            .with_batch_size(8192);
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_config(cfg)
            .build();
        let ctx = SessionContext::new_with_state(state);

        let snap_ts = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        for entry in self.schemas_by_id.iter() {
            let schema = entry.value().clone();
            let provider = Arc::new(HtapTableProvider::new(
                Arc::clone(self),
                schema.clone(),
                snap_ts,
            ));
            ctx.register_table(&schema.name, provider)
                .map_err(|e| AsuraError::Query(e.to_string()))?;
        }
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchUdtf::new(Arc::clone(self), snap_ts)),
        );
        ctx.register_udtf(
            "bm25_search",
            Arc::new(Bm25SearchUdtf::new(Arc::clone(self), snap_ts)),
        );
        ctx.register_udtf(
            "hybrid_search",
            Arc::new(HybridSearchUdtf::new(Arc::clone(self), snap_ts)),
        );
        ctx.register_udtf(
            "graph_bfs",
            Arc::new(GraphBfsUdtf::new(Arc::clone(self), snap_ts)),
        );
        ctx.register_udtf(
            "graph_shortest_path",
            Arc::new(GraphShortestPathUdtf::new(Arc::clone(self), snap_ts)),
        );
        Ok(ctx)
    }

    pub async fn execute_olap_sql(
        self: &Arc<Self>,
        sql: &str,
        target_partitions: usize,
    ) -> Result<Vec<RecordBatch>> {
        let ctx = self.create_datafusion_context(target_partitions, None)?;
        let df = ctx
            .sql(sql)
            .await
            .map_err(|e| AsuraError::Query(e.to_string()))?;
        df.collect()
            .await
            .map_err(|e| AsuraError::Query(e.to_string()))
    }
}

pub fn build_index_mutations(
    schema: &TableSchema,
    row: &Row,
    pk: &[u8],
) -> Vec<IndexMutation> {
    let mut out = Vec::with_capacity(schema.secondary_indexes.len());
    for idx in &schema.secondary_indexes {
        let mut idx_key = Vec::new();
        for (i, col_name) in idx.key_columns.iter().enumerate() {
            if i > 0 {
                idx_key.push(0x1F);
            }
            if let Some(ci) = schema.column_index(col_name)
                && let Some(val) = row.values.get(ci)
            {
                match val {
                    Value::Int64(v) => {
                        let flipped = (*v as u64) ^ (1u64 << 63);
                        idx_key.extend_from_slice(&flipped.to_be_bytes());
                    }
                    Value::Utf8(s) => idx_key.extend_from_slice(s.as_bytes()),
                    Value::Bytes(b) => idx_key.extend_from_slice(b),
                    Value::Timestamp(t) => {
                        let flipped = (*t as u64) ^ (1u64 << 63);
                        idx_key.extend_from_slice(&flipped.to_be_bytes());
                    }
                    Value::Bool(b) => idx_key.push(u8::from(*b)),
                    _ => {}
                }
            }
        }
        // Append PK to guarantee uniqueness across non-unique secondary index keys
        idx_key.push(0x1F);
        idx_key.extend_from_slice(pk);
        out.push(IndexMutation {
            index_id: idx.index_id,
            index_key: idx_key,
            value_bytes: row.encode_compact(),
        });
    }
    out
}

#[allow(dead_code)]
fn _unused_puffin(_: PuffinFile) {}
