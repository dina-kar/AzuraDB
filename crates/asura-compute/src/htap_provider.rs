use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::arrow::compute::filter_record_batch;
use datafusion_catalog::{Session, TableProvider};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{DataFusionError, Result as DFResult, project_schema};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::{Expr, TableType};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties};
use futures::TryStreamExt;
use hashbrown::HashSet;
use object_store::path::Path as ObjectPath;

use asura_core::{
    MutationOp, MvccKey, PRIMARY_INDEX_ID, Row, TableSchema, Timestamp, rows_to_record_batch,
};
use asura_storage::{SstReader, scan_vortex_to_batches};

use crate::engine::AsuraEngine;

/// DataFusion 56 `TableProvider` implementing Section 4.3's **3-way Merge-on-Read Fusion**:
/// 1. Cold L2+ Vortex columnar branch with `Selection::ExcludeRoaring` deletion vector pushdown
/// 2. Hot Delta branch (L0/L1 SSTs + Hot WAL tail) pinned at snapshot `tau_start`
/// 3. SwissTable (`hashbrown::HashSet`) `DeletionIndex` anti-filtering superseded keys from cold
///    columnar batches and unioning winning hot row batches with zero lag.
#[derive(Debug)]
pub struct HtapTableProvider {
    engine: Arc<AsuraEngine>,
    schema: TableSchema,
    arrow_schema: SchemaRef,
    tau_start: Timestamp,
}

impl HtapTableProvider {
    pub fn new(engine: Arc<AsuraEngine>, schema: TableSchema, tau_start: Timestamp) -> Self {
        let arrow_schema = schema.to_arrow_schema();
        Self {
            engine,
            schema,
            arrow_schema,
            tau_start,
        }
    }
}

#[async_trait]
impl TableProvider for HtapTableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.arrow_schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let projected_schema = project_schema(&self.arrow_schema, projection)?;
        let projection_vec = projection.map(|p| p.to_vec());
        Ok(Arc::new(HtapFusionExec::new(
            Arc::clone(&self.engine),
            self.schema.clone(),
            projected_schema,
            projection_vec,
            self.tau_start,
        )))
    }
}

pub struct HtapFusionExec {
    engine: Arc<AsuraEngine>,
    table_schema: TableSchema,
    projected_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    tau_start: Timestamp,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for HtapFusionExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HtapFusionExec")
            .field("table", &self.table_schema.name)
            .field("tau_start", &self.tau_start)
            .finish()
    }
}

impl HtapFusionExec {
    pub fn new(
        engine: Arc<AsuraEngine>,
        table_schema: TableSchema,
        projected_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        tau_start: Timestamp,
    ) -> Self {
        let eq_properties = EquivalenceProperties::new(Arc::clone(&projected_schema));
        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            engine,
            table_schema,
            projected_schema,
            projection,
            tau_start,
            properties,
        }
    }
}

impl DisplayAs for HtapFusionExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "HtapFusionExec(table={}, tau_start={})",
            self.table_schema.name, self.tau_start
        )
    }
}

impl ExecutionPlan for HtapFusionExec {
    fn name(&self) -> &str {
        "HtapFusionExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let engine = Arc::clone(&self.engine);
        let table_schema = self.table_schema.clone();
        let projected_schema = Arc::clone(&self.projected_schema);
        let projection = self.projection.clone();
        let tau_start = self.tau_start;

        let fut = async move {
            let batches =
                execute_merge_on_read(&engine, &table_schema, projection.as_deref(), tau_start)
                    .await
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
            Ok::<_, DataFusionError>(futures::stream::iter(batches.into_iter().map(Ok::<_, DataFusionError>)))
        };

        let stream = futures::stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            projected_schema,
            stream,
        )))
    }
}

async fn execute_merge_on_read(
    engine: &AsuraEngine,
    schema: &TableSchema,
    projection: Option<&[usize]>,
    tau_start: Timestamp,
) -> asura_core::Result<Vec<RecordBatch>> {
    let manifest = engine
        .manifests
        .init_or_load_tablet(engine.default_tablet_id)
        .await?;

    // 1. Collect Hot Delta Branch: L0/L1 SSTs + Hot WAL tail pinned to tau_start
    // Maps PK bytes -> (commit_ts, Option<RowBytes>)
    let mut hot_latest: HashMap<Vec<u8>, (Timestamp, Option<Vec<u8>>)> = HashMap::new();

    for sst in manifest.l0_ssts.iter().chain(manifest.l1_ssts.iter()) {
        if sst.min_ts > tau_start {
            continue;
        }
        let reader: Arc<SstReader> = engine.get_or_open_sst(&sst.path, sst.size_bytes).await?;
        let entries = reader
            .scan_all(
                Arc::clone(&engine.store),
                Arc::clone(&engine.olap_cache),
                Some(schema.table_id),
            )
            .await?;
        for e in entries {
            if let Ok(dec) = MvccKey::decode(&e.mvcc_key)
                && dec.table_id == schema.table_id
                && dec.index_id == PRIMARY_INDEX_ID
                && dec.commit_ts <= tau_start
            {
                hot_latest
                    .entry(dec.user_key)
                    .and_modify(|cur| {
                        if dec.commit_ts > cur.0 {
                            *cur = (dec.commit_ts, e.value.clone());
                        }
                    })
                    .or_insert((dec.commit_ts, e.value));
            }
        }
    }

    for (ts, op) in engine
        .wal
        .hot_tail()
        .scan_table_up_to(schema.table_id, tau_start)
    {
        match op {
            MutationOp::Upsert { key, row_bytes, .. } => {
                hot_latest
                    .entry(key)
                    .and_modify(|cur| {
                        if ts >= cur.0 {
                            *cur = (ts, Some(row_bytes.clone()));
                        }
                    })
                    .or_insert((ts, Some(row_bytes)));
            }
            MutationOp::Delete { key, .. } => {
                hot_latest
                    .entry(key)
                    .and_modify(|cur| {
                        if ts >= cur.0 {
                            *cur = (ts, None);
                        }
                    })
                    .or_insert((ts, None));
            }
        }
    }

    // 2. Build SwissTable DeletionIndex for anti-filtering cold Vortex rows superseded by hot deltas
    let mut superseded_pks: HashSet<Vec<u8>> = HashSet::with_capacity(hot_latest.len());
    let mut hot_live_rows: Vec<Row> = Vec::with_capacity(hot_latest.len());
    for (pk, (_ts, opt_bytes)) in hot_latest {
        superseded_pks.insert(pk);
        if let Some(raw) = opt_bytes {
            hot_live_rows.push(Row::decode_compact(&raw)?);
        }
    }

    let full_arrow_schema = schema.to_arrow_schema();
    let pk_indices = schema.pk_indices()?;
    let mut out_batches = Vec::new();

    // 3. Scan Cold L2+ Vortex files pushing down Puffin RoaringTreemap DVs, then anti-filter with SwissTable!
    for vx in &manifest.l2_vortex_files {
        if !vx.matches_table(schema.table_id) {
            continue;
        }
        let dv = engine.load_vortex_dv(vx).await?;
        let vx_batches = scan_vortex_to_batches(
            Arc::clone(&engine.store),
            Arc::clone(&engine.olap_cache),
            &ObjectPath::from(vx.path.clone()),
            vx.size_bytes,
            Arc::clone(&full_arrow_schema),
            Some(&dv),
            &engine.vortex_session,
        )
        .await?;

        for batch in vx_batches {
            if batch.num_rows() == 0 {
                continue;
            }
            let filtered_batch = if superseded_pks.is_empty() {
                batch
            } else {
                let keep_mask = build_anti_filter_mask(schema, &pk_indices, &batch, &superseded_pks)?;
                filter_record_batch(&batch, &keep_mask)
                    .map_err(|e| asura_core::AsuraError::Query(e.to_string()))?
            };
            if filtered_batch.num_rows() > 0 {
                out_batches.push(apply_projection(&filtered_batch, projection)?);
            }
        }
    }

    // 4. Union live hot delta batch
    if !hot_live_rows.is_empty() {
        let hot_batch = rows_to_record_batch(schema, &hot_live_rows)?;
        out_batches.push(apply_projection(&hot_batch, projection)?);
    }

    Ok(out_batches)
}

fn build_anti_filter_mask(
    schema: &TableSchema,
    pk_indices: &[usize],
    batch: &RecordBatch,
    superseded_pks: &HashSet<Vec<u8>>,
) -> asura_core::Result<BooleanArray> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int64Type, TimestampMicrosecondType};

    let n = batch.num_rows();
    let mut keep = Vec::with_capacity(n);
    let mut pk_buf = Vec::with_capacity(32);

    for row_idx in 0..n {
        pk_buf.clear();
        for (i, &col_idx) in pk_indices.iter().enumerate() {
            if i > 0 {
                pk_buf.push(0x1F);
            }
            let arr = batch.column(col_idx);
            match schema.columns[col_idx].col_type {
                asura_core::ColumnType::Int64 => {
                    let v = arr.as_primitive::<Int64Type>().value(row_idx);
                    let flipped = (v as u64) ^ (1u64 << 63);
                    pk_buf.extend_from_slice(&flipped.to_be_bytes());
                }
                asura_core::ColumnType::Utf8 => {
                    if let Some(s) = arr.as_string_opt::<i32>() {
                        pk_buf.extend_from_slice(s.value(row_idx).as_bytes());
                    } else if let Some(s) = arr.as_string_view_opt() {
                        pk_buf.extend_from_slice(s.value(row_idx).as_bytes());
                    }
                }
                asura_core::ColumnType::Bytes => {
                    pk_buf.extend_from_slice(arr.as_binary::<i32>().value(row_idx));
                }
                asura_core::ColumnType::TimestampMicros => {
                    let t = arr.as_primitive::<TimestampMicrosecondType>().value(row_idx);
                    let flipped = (t as u64) ^ (1u64 << 63);
                    pk_buf.extend_from_slice(&flipped.to_be_bytes());
                }
                _ => {}
            }
        }
        keep.push(!superseded_pks.contains(&pk_buf));
    }
    Ok(BooleanArray::from(keep))
}

fn apply_projection(
    batch: &RecordBatch,
    projection: Option<&[usize]>,
) -> asura_core::Result<RecordBatch> {
    match projection {
        Some(cols) => batch
            .project(cols)
            .map_err(|e| asura_core::AsuraError::Query(e.to_string())),
        None => Ok(batch.clone()),
    }
}

#[allow(dead_code)]
fn _unused_arrays(
    _: ArrayRef,
    _: Option<&dyn Array>,
    _: Option<Float64Array>,
    _: Option<Int64Array>,
    _: Option<StringArray>,
    _: Option<TimestampMicrosecondArray>,
) {
}
