use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableFunctionArgs, TableFunctionImpl, TableProvider};
use datafusion::datasource::MemTable;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_expr::{Expr, TableType};
use datafusion_physical_plan::ExecutionPlan;

use asura_core::{Row, TableSchema, Timestamp, rows_to_record_batch};

use crate::engine::AsuraEngine;
use crate::graph::EdgeDirection;
use crate::search::{HybridSearchOptions, ScoredRow};

fn df_err(msg: impl Into<String>) -> DataFusionError {
    DataFusionError::Execution(msg.into())
}

fn eval_opt_string(expr: &Expr) -> DFResult<Option<String>> {
    match expr {
        Expr::Literal(ScalarValue::Null, _) => Ok(None),
        Expr::Literal(ScalarValue::Utf8(s), _)
        | Expr::Literal(ScalarValue::Utf8View(s), _)
        | Expr::Literal(ScalarValue::LargeUtf8(s), _) => Ok(s.clone()),
        _ => Err(DataFusionError::Plan(format!(
            "expected string literal argument, got {expr:?}"
        ))),
    }
}

fn eval_string(expr: &Expr) -> DFResult<String> {
    eval_opt_string(expr)?
        .ok_or_else(|| DataFusionError::Plan("expected non-null string literal".into()))
}

fn eval_i64(expr: &Expr) -> DFResult<i64> {
    match expr {
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Ok(*v),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Ok(*v as i64),
        Expr::Literal(ScalarValue::UInt64(Some(v)), _) => Ok(*v as i64),
        Expr::Literal(ScalarValue::UInt32(Some(v)), _) => Ok(*v as i64),
        Expr::Negative(inner) => Ok(-eval_i64(inner)?),
        _ => Err(DataFusionError::Plan(format!(
            "expected integer literal argument, got {expr:?}"
        ))),
    }
}

fn eval_f32(expr: &Expr) -> DFResult<f32> {
    match expr {
        Expr::Literal(ScalarValue::Float64(Some(v)), _) => Ok(*v as f32),
        Expr::Literal(ScalarValue::Float32(Some(v)), _) => Ok(*v),
        Expr::Literal(ScalarValue::Int64(Some(v)), _) => Ok(*v as f32),
        Expr::Literal(ScalarValue::Int32(Some(v)), _) => Ok(*v as f32),
        Expr::Negative(inner) => Ok(-eval_f32(inner)?),
        _ => Err(DataFusionError::Plan(format!(
            "expected numeric element in vector, got {expr:?}"
        ))),
    }
}

fn parse_vector_text(s: &str) -> DFResult<Vec<f32>> {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(trimmed);
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f32>()
                .map_err(|e| DataFusionError::Plan(format!("invalid vector float '{part}': {e}")))
        })
        .collect()
}

fn eval_opt_vector(expr: &Expr) -> DFResult<Option<Vec<f32>>> {
    match expr {
        Expr::Literal(ScalarValue::Null, _) => Ok(None),
        Expr::Literal(ScalarValue::Utf8(s), _)
        | Expr::Literal(ScalarValue::Utf8View(s), _)
        | Expr::Literal(ScalarValue::LargeUtf8(s), _) => match s {
            Some(txt) => Ok(Some(parse_vector_text(txt)?)),
            None => Ok(None),
        },
        Expr::ScalarFunction(func) => {
            // Supports SQL `ARRAY[0.1, 0.2, ...]` (`make_array` built-in scalar function)
            let mut out = Vec::with_capacity(func.args.len());
            for arg in &func.args {
                out.push(eval_f32(arg)?);
            }
            Ok(Some(out))
        }
        Expr::Literal(ScalarValue::List(arr), _) => {
            let mut out = Vec::new();
            let values = arr.values();
            if let Some(f32s) = values.as_any().downcast_ref::<Float32Array>() {
                for i in 0..f32s.len() {
                    out.push(f32s.value(i));
                }
            } else if let Some(f64s) = values.as_any().downcast_ref::<Float64Array>() {
                for i in 0..f64s.len() {
                    out.push(f64s.value(i) as f32);
                }
            } else {
                return Err(DataFusionError::Plan(
                    "unsupported List element type for query vector".into(),
                ));
            }
            Ok(Some(out))
        }
        _ => Err(DataFusionError::Plan(format!(
            "expected vector string '[...]' or ARRAY[...], got {expr:?}"
        ))),
    }
}

fn scored_rows_to_batch(
    table_schema: &TableSchema,
    out_schema: &SchemaRef,
    hits: &[ScoredRow],
    include_vector_dist: bool,
    include_bm25_score: bool,
) -> DFResult<RecordBatch> {
    let rows: Vec<Row> = hits.iter().map(|h| h.row.clone()).collect();
    let base_batch = rows_to_record_batch(table_schema, &rows).map_err(|e| df_err(e.to_string()))?;
    let mut columns: Vec<ArrayRef> = base_batch.columns().to_vec();

    let scores: Float32Array = hits.iter().map(|h| Some(h.score)).collect();
    columns.push(Arc::new(scores));
    if include_vector_dist {
        let dists: Float32Array = hits.iter().map(|h| h.vector_distance).collect();
        columns.push(Arc::new(dists));
    }
    if include_bm25_score {
        let bms: Float32Array = hits.iter().map(|h| h.bm25_score).collect();
        columns.push(Arc::new(bms));
    }

    RecordBatch::try_new(Arc::clone(out_schema), columns)
        .map_err(|e| df_err(format!("build search RecordBatch: {e}")))
}

#[derive(Debug)]
enum DeferredQueryKind {
    Vector {
        table_name: String,
        table_schema: TableSchema,
        col_name: Option<String>,
        query: Vec<f32>,
        top_k: usize,
    },
    Bm25 {
        table_name: String,
        table_schema: TableSchema,
        query: String,
        top_k: usize,
    },
    Hybrid {
        table_name: String,
        table_schema: TableSchema,
        text_query: Option<String>,
        query_vec: Option<Vec<f32>>,
        top_k: usize,
    },
    GraphBfs {
        graph_name: String,
        start_id: i64,
        max_hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<String>,
    },
    GraphShortestPath {
        graph_name: String,
        src_id: i64,
        dst_id: i64,
        max_hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<String>,
    },
}

#[derive(Debug)]
struct DeferredSearchTableProvider {
    engine: Arc<AsuraEngine>,
    out_schema: SchemaRef,
    tau_start: Timestamp,
    kind: DeferredQueryKind,
}

#[async_trait]
impl TableProvider for DeferredSearchTableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.out_schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let batch = match &self.kind {
            DeferredQueryKind::Vector {
                table_name,
                table_schema,
                col_name,
                query,
                top_k,
            } => {
                let hits = self
                    .engine
                    .vector_search(
                        table_name,
                        col_name.as_deref(),
                        query,
                        *top_k,
                        None,
                        Some(self.tau_start),
                    )
                    .await
                    .map_err(|e| df_err(e.to_string()))?;
                scored_rows_to_batch(table_schema, &self.out_schema, &hits, true, false)?
            }
            DeferredQueryKind::Bm25 {
                table_name,
                table_schema,
                query,
                top_k,
            } => {
                let hits = self
                    .engine
                    .bm25_search(table_name, query, *top_k, Some(self.tau_start))
                    .await
                    .map_err(|e| df_err(e.to_string()))?;
                scored_rows_to_batch(table_schema, &self.out_schema, &hits, false, false)?
            }
            DeferredQueryKind::Hybrid {
                table_name,
                table_schema,
                text_query,
                query_vec,
                top_k,
            } => {
                let hits = self
                    .engine
                    .hybrid_search(
                        table_name,
                        text_query.as_deref(),
                        None,
                        query_vec.as_deref(),
                        HybridSearchOptions {
                            top_k: *top_k,
                            tau_start: Some(self.tau_start),
                            ..Default::default()
                        },
                    )
                    .await
                    .map_err(|e| df_err(e.to_string()))?;
                scored_rows_to_batch(table_schema, &self.out_schema, &hits, true, true)?
            }
            DeferredQueryKind::GraphBfs {
                graph_name,
                start_id,
                max_hops,
                dir,
                rel_filter,
            } => {
                let hops = self
                    .engine
                    .graph_bfs(
                        graph_name,
                        *start_id,
                        *max_hops,
                        *dir,
                        rel_filter.as_deref(),
                        true,
                        Some(self.tau_start),
                    )
                    .await
                    .map_err(|e| df_err(e.to_string()))?;
                let node_ids: Int64Array = hops.iter().map(|h| Some(h.node_id)).collect();
                let hop_nums: UInt32Array = hops.iter().map(|h| Some(h.hop)).collect();
                let via_edge_ids: Int64Array =
                    hops.iter().map(|h| h.via_edge.as_ref().map(|e| e.edge_id)).collect();
                let via_rels: StringArray = hops
                    .iter()
                    .map(|h| h.via_edge.as_ref().map(|e| e.rel_type.as_str()))
                    .collect();
                let via_srcs: Int64Array =
                    hops.iter().map(|h| h.via_edge.as_ref().map(|e| e.src_id)).collect();
                let via_dsts: Int64Array =
                    hops.iter().map(|h| h.via_edge.as_ref().map(|e| e.dst_id)).collect();
                let via_weights: Float64Array =
                    hops.iter().map(|h| h.via_edge.as_ref().map(|e| e.weight)).collect();
                let labels: StringArray = hops
                    .iter()
                    .map(|h| h.node.as_ref().map(|n| n.label.as_str()))
                    .collect();
                let props: StringArray = hops
                    .iter()
                    .map(|h| h.node.as_ref().map(|n| n.props.as_str()))
                    .collect();
                RecordBatch::try_new(
                    Arc::clone(&self.out_schema),
                    vec![
                        Arc::new(node_ids),
                        Arc::new(hop_nums),
                        Arc::new(via_edge_ids),
                        Arc::new(via_rels),
                        Arc::new(via_srcs),
                        Arc::new(via_dsts),
                        Arc::new(via_weights),
                        Arc::new(labels),
                        Arc::new(props),
                    ],
                )
                .map_err(|e| df_err(format!("build graph_bfs RecordBatch: {e}")))?
            }
            DeferredQueryKind::GraphShortestPath {
                graph_name,
                src_id,
                dst_id,
                max_hops,
                dir,
                rel_filter,
            } => {
                let path = self
                    .engine
                    .graph_shortest_path(
                        graph_name,
                        *src_id,
                        *dst_id,
                        *max_hops,
                        *dir,
                        rel_filter.as_deref(),
                        Some(self.tau_start),
                    )
                    .await
                    .map_err(|e| df_err(e.to_string()))?;
                let (steps, edge_ids, srcs, rels, dsts, weights, totals) = match path {
                    Some(p) => {
                        let tot = p.total_weight;
                        let n = p.edges.len();
                        let steps: UInt32Array = (0..n as u32).map(Some).collect();
                        let edge_ids: Int64Array = p.edges.iter().map(|e| Some(e.edge_id)).collect();
                        let srcs: Int64Array = p.edges.iter().map(|e| Some(e.src_id)).collect();
                        let rels: StringArray =
                            p.edges.iter().map(|e| Some(e.rel_type.as_str())).collect();
                        let dsts: Int64Array = p.edges.iter().map(|e| Some(e.dst_id)).collect();
                        let weights: Float64Array = p.edges.iter().map(|e| Some(e.weight)).collect();
                        let totals: Float64Array = (0..n).map(|_| Some(tot)).collect();
                        (steps, edge_ids, srcs, rels, dsts, weights, totals)
                    }
                    None => (
                        UInt32Array::from(Vec::<u32>::new()),
                        Int64Array::from(Vec::<i64>::new()),
                        Int64Array::from(Vec::<i64>::new()),
                        StringArray::from(Vec::<&str>::new()),
                        Int64Array::from(Vec::<i64>::new()),
                        Float64Array::from(Vec::<f64>::new()),
                        Float64Array::from(Vec::<f64>::new()),
                    ),
                };
                RecordBatch::try_new(
                    Arc::clone(&self.out_schema),
                    vec![
                        Arc::new(steps),
                        Arc::new(edge_ids),
                        Arc::new(srcs),
                        Arc::new(rels),
                        Arc::new(dsts),
                        Arc::new(weights),
                        Arc::new(totals),
                    ],
                )
                .map_err(|e| df_err(format!("build graph_shortest_path RecordBatch: {e}")))?
            }
        };

        let partitions = if batch.num_rows() == 0 {
            vec![vec![]]
        } else {
            vec![vec![batch]]
        };
        let mem = MemTable::try_new(Arc::clone(&self.out_schema), partitions)?;
        mem.scan(state, projection, filters, limit).await
    }
}

/// SQL: `vector_search(table_name, query_vec, top_k)` or `vector_search(table_name, col_name, query_vec, top_k)`
#[derive(Debug)]
pub struct VectorSearchUdtf {
    engine: Arc<AsuraEngine>,
    tau_start: Timestamp,
}

impl VectorSearchUdtf {
    pub fn new(engine: Arc<AsuraEngine>, tau_start: Timestamp) -> Self {
        Self { engine, tau_start }
    }
}

impl TableFunctionImpl for VectorSearchUdtf {
    fn call_with_args(&self, args: TableFunctionArgs) -> DFResult<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        if exprs.len() < 3 || exprs.len() > 4 {
            return Err(DataFusionError::Plan(
                "vector_search requires 3 or 4 args: (table, [col,] query_vec, top_k)".into(),
            ));
        }
        let table_name = eval_string(&exprs[0])?;
        let (col_name, query_expr, topk_expr) = if exprs.len() == 3 {
            (None, &exprs[1], &exprs[2])
        } else {
            (eval_opt_string(&exprs[1])?, &exprs[2], &exprs[3])
        };
        let query = eval_opt_vector(query_expr)?
            .ok_or_else(|| DataFusionError::Plan("vector_search query vector cannot be NULL".into()))?;
        let top_k = eval_i64(topk_expr)?.max(0) as usize;
        let table_schema = self
            .engine
            .get_schema_by_name(&table_name)
            .ok_or_else(|| DataFusionError::Plan(format!("unknown table '{table_name}'")))?;

        let mut fields = table_schema.to_arrow_schema().fields().to_vec();
        fields.push(Arc::new(Field::new("_score", DataType::Float32, false)));
        fields.push(Arc::new(Field::new("_distance", DataType::Float32, true)));

        Ok(Arc::new(DeferredSearchTableProvider {
            engine: Arc::clone(&self.engine),
            out_schema: Arc::new(Schema::new(fields)),
            tau_start: self.tau_start,
            kind: DeferredQueryKind::Vector {
                table_name,
                table_schema,
                col_name,
                query,
                top_k,
            },
        }))
    }
}

/// SQL: `bm25_search(table_name, query_str, top_k)`
#[derive(Debug)]
pub struct Bm25SearchUdtf {
    engine: Arc<AsuraEngine>,
    tau_start: Timestamp,
}

impl Bm25SearchUdtf {
    pub fn new(engine: Arc<AsuraEngine>, tau_start: Timestamp) -> Self {
        Self { engine, tau_start }
    }
}

impl TableFunctionImpl for Bm25SearchUdtf {
    fn call_with_args(&self, args: TableFunctionArgs) -> DFResult<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        if exprs.len() != 3 {
            return Err(DataFusionError::Plan(
                "bm25_search requires 3 args: (table_name, query_str, top_k)".into(),
            ));
        }
        let table_name = eval_string(&exprs[0])?;
        let query = eval_string(&exprs[1])?;
        let top_k = eval_i64(&exprs[2])?.max(0) as usize;
        let table_schema = self
            .engine
            .get_schema_by_name(&table_name)
            .ok_or_else(|| DataFusionError::Plan(format!("unknown table '{table_name}'")))?;

        let mut fields = table_schema.to_arrow_schema().fields().to_vec();
        fields.push(Arc::new(Field::new("_score", DataType::Float32, false)));

        Ok(Arc::new(DeferredSearchTableProvider {
            engine: Arc::clone(&self.engine),
            out_schema: Arc::new(Schema::new(fields)),
            tau_start: self.tau_start,
            kind: DeferredQueryKind::Bm25 {
                table_name,
                table_schema,
                query,
                top_k,
            },
        }))
    }
}

/// SQL: `hybrid_search(table_name, text_query_or_null, vector_or_null, top_k)`
#[derive(Debug)]
pub struct HybridSearchUdtf {
    engine: Arc<AsuraEngine>,
    tau_start: Timestamp,
}

impl HybridSearchUdtf {
    pub fn new(engine: Arc<AsuraEngine>, tau_start: Timestamp) -> Self {
        Self { engine, tau_start }
    }
}

impl TableFunctionImpl for HybridSearchUdtf {
    fn call_with_args(&self, args: TableFunctionArgs) -> DFResult<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        if exprs.len() != 4 {
            return Err(DataFusionError::Plan(
                "hybrid_search requires 4 args: (table, text_query_or_null, vec_or_null, top_k)"
                    .into(),
            ));
        }
        let table_name = eval_string(&exprs[0])?;
        let text_query = eval_opt_string(&exprs[1])?;
        let query_vec = eval_opt_vector(&exprs[2])?;
        let top_k = eval_i64(&exprs[3])?.max(0) as usize;
        let table_schema = self
            .engine
            .get_schema_by_name(&table_name)
            .ok_or_else(|| DataFusionError::Plan(format!("unknown table '{table_name}'")))?;

        let mut fields = table_schema.to_arrow_schema().fields().to_vec();
        fields.push(Arc::new(Field::new("_score", DataType::Float32, false)));
        fields.push(Arc::new(Field::new(
            "_vector_distance",
            DataType::Float32,
            true,
        )));
        fields.push(Arc::new(Field::new("_bm25_score", DataType::Float32, true)));

        Ok(Arc::new(DeferredSearchTableProvider {
            engine: Arc::clone(&self.engine),
            out_schema: Arc::new(Schema::new(fields)),
            tau_start: self.tau_start,
            kind: DeferredQueryKind::Hybrid {
                table_name,
                table_schema,
                text_query,
                query_vec,
                top_k,
            },
        }))
    }
}

/// SQL: `graph_bfs(graph_name, start_id, max_hops [, direction [, rel_filter]])`
#[derive(Debug)]
pub struct GraphBfsUdtf {
    engine: Arc<AsuraEngine>,
    tau_start: Timestamp,
}

impl GraphBfsUdtf {
    pub fn new(engine: Arc<AsuraEngine>, tau_start: Timestamp) -> Self {
        Self { engine, tau_start }
    }
}

impl TableFunctionImpl for GraphBfsUdtf {
    fn call_with_args(&self, args: TableFunctionArgs) -> DFResult<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        if exprs.len() < 3 || exprs.len() > 5 {
            return Err(DataFusionError::Plan(
                "graph_bfs requires 3..5 args: (graph, start_id, max_hops [, dir [, rel_filter]])"
                    .into(),
            ));
        }
        let graph_name = eval_string(&exprs[0])?;
        let start_id = eval_i64(&exprs[1])?;
        let max_hops = eval_i64(&exprs[2])?.max(0) as u32;
        let dir = if let Some(d_expr) = exprs.get(3) {
            let d_str = eval_opt_string(d_expr)?.unwrap_or_else(|| "out".into());
            EdgeDirection::parse(&d_str).map_err(|e| DataFusionError::Plan(e.to_string()))?
        } else {
            EdgeDirection::Out
        };
        let rel_filter = exprs.get(4).map(eval_opt_string).transpose()?.flatten();

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("node_id", DataType::Int64, false),
            Field::new("hop", DataType::UInt32, false),
            Field::new("via_edge_id", DataType::Int64, true),
            Field::new("via_rel", DataType::Utf8, true),
            Field::new("via_src", DataType::Int64, true),
            Field::new("via_dst", DataType::Int64, true),
            Field::new("via_weight", DataType::Float64, true),
            Field::new("label", DataType::Utf8, true),
            Field::new("props", DataType::Utf8, true),
        ]));

        Ok(Arc::new(DeferredSearchTableProvider {
            engine: Arc::clone(&self.engine),
            out_schema,
            tau_start: self.tau_start,
            kind: DeferredQueryKind::GraphBfs {
                graph_name,
                start_id,
                max_hops,
                dir,
                rel_filter,
            },
        }))
    }
}

/// SQL: `graph_shortest_path(graph_name, src_id, dst_id [, max_hops [, direction [, rel_filter]]])`
#[derive(Debug)]
pub struct GraphShortestPathUdtf {
    engine: Arc<AsuraEngine>,
    tau_start: Timestamp,
}

impl GraphShortestPathUdtf {
    pub fn new(engine: Arc<AsuraEngine>, tau_start: Timestamp) -> Self {
        Self { engine, tau_start }
    }
}

impl TableFunctionImpl for GraphShortestPathUdtf {
    fn call_with_args(&self, args: TableFunctionArgs) -> DFResult<Arc<dyn TableProvider>> {
        let exprs = args.exprs();
        if exprs.len() < 3 || exprs.len() > 6 {
            return Err(DataFusionError::Plan(
                "graph_shortest_path requires 3..6 args: (graph, src_id, dst_id [, max_hops [, dir [, rel_filter]]])"
                    .into(),
            ));
        }
        let graph_name = eval_string(&exprs[0])?;
        let src_id = eval_i64(&exprs[1])?;
        let dst_id = eval_i64(&exprs[2])?;
        let max_hops = exprs
            .get(3)
            .map(eval_i64)
            .transpose()?
            .unwrap_or(6)
            .max(1) as u32;
        let dir = if let Some(d_expr) = exprs.get(4) {
            let d_str = eval_opt_string(d_expr)?.unwrap_or_else(|| "out".into());
            EdgeDirection::parse(&d_str).map_err(|e| DataFusionError::Plan(e.to_string()))?
        } else {
            EdgeDirection::Out
        };
        let rel_filter = exprs.get(5).map(eval_opt_string).transpose()?.flatten();

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("step", DataType::UInt32, false),
            Field::new("edge_id", DataType::Int64, false),
            Field::new("src_id", DataType::Int64, false),
            Field::new("rel_type", DataType::Utf8, false),
            Field::new("dst_id", DataType::Int64, false),
            Field::new("weight", DataType::Float64, false),
            Field::new("total_weight", DataType::Float64, false),
        ]));

        Ok(Arc::new(DeferredSearchTableProvider {
            engine: Arc::clone(&self.engine),
            out_schema,
            tau_start: self.tau_start,
            kind: DeferredQueryKind::GraphShortestPath {
                graph_name,
                src_id,
                dst_id,
                max_hops,
                dir,
                rel_filter,
            },
        }))
    }
}
