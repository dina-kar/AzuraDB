use std::sync::Arc;

use arrow_array::RecordBatch;
use dashmap::DashMap;
use sqlparser::ast::{
    AssignmentTarget, BinaryOperator, Expr as SqlExpr, SetExpr, Statement,
    Value as SqlValue, Values,
};
use sqlparser::dialect::PostgreSqlDialect;
use sqlparser::parser::Parser;

use asura_core::{
    AsuraError, ColumnType, IsolationLevel, Result, Row, TableSchema, Value,
    rows_to_record_batch,
};

use crate::engine::{AsuraEngine, TransactionSession};

#[derive(Debug, Clone)]
pub enum FastPlanKind {
    BeginTx(IsolationLevel),
    CommitTx,
    RollbackTx,
    PointSelectByPk {
        table_name: String,
        pk_literal: Option<Value>,
        param_index: Option<usize>,
        projected_cols: Option<Vec<String>>,
    },
    PointInsert {
        table_name: String,
        col_names: Vec<String>,
        row_values: Vec<FastArg>,
    },
    PointUpdateByPk {
        table_name: String,
        assignments: Vec<(String, FastArg)>,
        pk_arg: FastArg,
    },
    PointDeleteByPk {
        table_name: String,
        pk_arg: FastArg,
    },
    ComplexDataFusionSql(String),
}

#[derive(Debug, Clone)]
pub enum FastArg {
    Literal(Value),
    Param(usize),
}

#[derive(Debug)]
pub enum QueryResult {
    Rows {
        batches: Vec<RecordBatch>,
        fast_path_used: bool,
    },
    CommandComplete {
        tag: String,
        rows_affected: usize,
        fast_path_used: bool,
    },
    TransactionStarted,
    TransactionCommitted {
        tau_commit: u64,
    },
    TransactionRolledBack,
}

/// Two-Path SQL Dispatcher (Section 4.2):
/// - Compiles & caches normalized FastPlan templates keyed on SQL text (never bound parameter values),
///   bypassing DataFusion's 3.7-10ms multi-pass optimizer completely for OLTP point queries and DML!
/// - Falls back seamlessly to DataFusion 56 + `HtapTableProvider` for aggregations, joins, windowing, etc.
pub struct TwoPathDispatcher {
    engine: Arc<AsuraEngine>,
    plan_cache: DashMap<String, FastPlanKind>,
}

impl TwoPathDispatcher {
    pub fn new(engine: Arc<AsuraEngine>) -> Self {
        Self {
            engine,
            plan_cache: DashMap::new(),
        }
    }

    pub fn compile_or_get(&self, sql: &str) -> FastPlanKind {
        let trimmed = sql.trim().trim_end_matches(';').trim();
        if let Some(cached) = self.plan_cache.get(trimmed) {
            return cached.value().clone();
        }
        let plan = self.analyze_sql(trimmed);
        self.plan_cache.insert(trimmed.to_string(), plan.clone());
        plan
    }

    fn analyze_sql(&self, sql: &str) -> FastPlanKind {
        let upper = sql.to_uppercase();
        if upper == "BEGIN" || upper == "BEGIN TRANSACTION" || upper == "START TRANSACTION" {
            return FastPlanKind::BeginTx(IsolationLevel::SnapshotIsolation);
        }
        if upper == "BEGIN ISOLATION LEVEL SERIALIZABLE" {
            return FastPlanKind::BeginTx(IsolationLevel::Serializable);
        }
        if upper == "COMMIT" || upper == "COMMIT TRANSACTION" {
            return FastPlanKind::CommitTx;
        }
        if upper == "ROLLBACK" || upper == "ROLLBACK TRANSACTION" {
            return FastPlanKind::RollbackTx;
        }

        let dialect = PostgreSqlDialect {};
        let Ok(mut stmts) = Parser::parse_sql(&dialect, sql) else {
            return FastPlanKind::ComplexDataFusionSql(sql.to_string());
        };
        if stmts.len() != 1 {
            return FastPlanKind::ComplexDataFusionSql(sql.to_string());
        }

        match stmts.pop().unwrap() {
            Statement::Query(q) => {
                if q.order_by.is_some() || q.limit_clause.is_some() {
                    return FastPlanKind::ComplexDataFusionSql(sql.to_string());
                }
                if let SetExpr::Select(sel) = *q.body
                    && sel.group_by == sqlparser::ast::GroupByExpr::Expressions(vec![], vec![])
                    && sel.from.len() == 1
                    && sel.from[0].joins.is_empty()
                    && let sqlparser::ast::TableFactor::Table { name, .. } = &sel.from[0].relation
                    && let Some(selection) = sel.selection
                    && let Some((col_name, arg)) = parse_eq_predicate(&selection)
                {
                    let tbl = name.to_string();
                    if let Some(schema) = self.engine.get_schema_by_name(&tbl)
                        && schema.primary_key.len() == 1
                        && schema.primary_key[0].eq_ignore_ascii_case(&col_name)
                    {
                        let projected = extract_projection(&sel.projection);
                        if projected.is_some() {
                            return FastPlanKind::PointSelectByPk {
                                table_name: tbl,
                                pk_literal: match &arg {
                                    FastArg::Literal(v) => Some(v.clone()),
                                    _ => None,
                                },
                                param_index: match &arg {
                                    FastArg::Param(i) => Some(*i),
                                    _ => None,
                                },
                                projected_cols: projected.flatten(),
                            };
                        }
                    }
                }
                FastPlanKind::ComplexDataFusionSql(sql.to_string())
            }
            Statement::Insert(ins) => {
                let tbl = ins.table.to_string();
                if let Some(schema) = self.engine.get_schema_by_name(&tbl)
                    && let Some(src) = ins.source
                    && let SetExpr::Values(Values { rows, .. }) = *src.body
                    && rows.len() == 1
                {
                    let col_names: Vec<String> = if ins.columns.is_empty() {
                        schema.columns.iter().map(|c| c.name.clone()).collect()
                    } else {
                        ins.columns.iter().map(|c| c.to_string()).collect()
                    };
                    let mut args = Vec::with_capacity(rows[0].content.len());
                    for expr in &rows[0].content {
                        if let Some(arg) = parse_fast_arg(expr) {
                            args.push(arg);
                        } else {
                            return FastPlanKind::ComplexDataFusionSql(sql.to_string());
                        }
                    }
                    return FastPlanKind::PointInsert {
                        table_name: tbl,
                        col_names,
                        row_values: args,
                    };
                }
                FastPlanKind::ComplexDataFusionSql(sql.to_string())
            }
            Statement::Update(upd) => {
                let tbl = upd.table.relation.to_string();
                if let Some(schema) = self.engine.get_schema_by_name(&tbl)
                    && let Some(sel) = &upd.selection
                    && let Some((pk_col, pk_arg)) = parse_eq_predicate(sel)
                    && schema.primary_key.len() == 1
                    && schema.primary_key[0].eq_ignore_ascii_case(&pk_col)
                {
                    let mut assignments = Vec::with_capacity(upd.assignments.len());
                    for a in &upd.assignments {
                        let col_name = match &a.target {
                            AssignmentTarget::ColumnName(obj) => obj.to_string(),
                            _ => return FastPlanKind::ComplexDataFusionSql(sql.to_string()),
                        };
                        if let Some(val_arg) = parse_fast_arg(&a.value) {
                            assignments.push((col_name, val_arg));
                        } else {
                            return FastPlanKind::ComplexDataFusionSql(sql.to_string());
                        }
                    }
                    return FastPlanKind::PointUpdateByPk {
                        table_name: tbl,
                        assignments,
                        pk_arg,
                    };
                }
                FastPlanKind::ComplexDataFusionSql(sql.to_string())
            }
            Statement::Delete(del) => {
                let tbl = match &del.from {
                    sqlparser::ast::FromTable::WithFromKeyword(v)
                    | sqlparser::ast::FromTable::WithoutKeyword(v) => v
                        .first()
                        .map(|t| t.relation.to_string())
                        .unwrap_or_default(),
                };
                if let Some(schema) = self.engine.get_schema_by_name(&tbl)
                    && let Some(sel) = &del.selection
                    && let Some((pk_col, pk_arg)) = parse_eq_predicate(sel)
                    && schema.primary_key.len() == 1
                    && schema.primary_key[0].eq_ignore_ascii_case(&pk_col)
                {
                    return FastPlanKind::PointDeleteByPk {
                        table_name: tbl,
                        pk_arg,
                    };
                }
                FastPlanKind::ComplexDataFusionSql(sql.to_string())
            }
            _ => FastPlanKind::ComplexDataFusionSql(sql.to_string()),
        }
    }

    pub async fn execute(
        &self,
        sql: &str,
        params: &[Value],
        active_tx: &mut Option<TransactionSession>,
    ) -> Result<QueryResult> {
        let plan = self.compile_or_get(sql);
        match plan {
            FastPlanKind::BeginTx(iso) => {
                *active_tx = Some(self.engine.begin_tx(iso));
                Ok(QueryResult::TransactionStarted)
            }
            FastPlanKind::CommitTx => {
                let tx = active_tx.take().ok_or_else(|| {
                    AsuraError::InvalidArgument("no active transaction to commit".into())
                })?;
                let outcome = self.engine.commit_tx(tx).await?;
                Ok(QueryResult::TransactionCommitted {
                    tau_commit: outcome.tau_commit,
                })
            }
            FastPlanKind::RollbackTx => {
                *active_tx = None;
                Ok(QueryResult::TransactionRolledBack)
            }
            FastPlanKind::PointSelectByPk {
                table_name,
                pk_literal,
                param_index,
                projected_cols,
            } => {
                let schema = self
                    .engine
                    .get_schema_by_name(&table_name)
                    .ok_or_else(|| AsuraError::NotFound(format!("table {table_name}")))?;
                let pk_val = if let Some(lit) = pk_literal {
                    lit
                } else if let Some(pi) = param_index {
                    params
                        .get(pi)
                        .cloned()
                        .ok_or_else(|| AsuraError::InvalidArgument(format!("missing param ${}", pi + 1)))?
                } else {
                    return Err(AsuraError::Query("missing pk value".into()));
                };
                let pk_bytes = encode_single_pk_value(&schema, &pk_val)?;
                let row_opt = self
                    .engine
                    .point_lookup_pk(&schema, &pk_bytes, active_tx.as_mut())
                    .await?;
                let batches = match row_opt {
                    Some(row) => {
                        let full = rows_to_record_batch(&schema, &[row])?;
                        if let Some(cols) = projected_cols {
                            let idxs: Vec<usize> = cols
                                .iter()
                                .map(|c| {
                                    schema.column_index(c).ok_or_else(|| {
                                        AsuraError::InvalidArgument(format!("unknown column {c}"))
                                    })
                                })
                                .collect::<Result<_>>()?;
                            vec![full.project(&idxs).map_err(|e| AsuraError::Query(e.to_string()))?]
                        } else {
                            vec![full]
                        }
                    }
                    None => vec![],
                };
                Ok(QueryResult::Rows {
                    batches,
                    fast_path_used: true,
                })
            }
            FastPlanKind::PointInsert {
                table_name,
                col_names,
                row_values,
            } => {
                let schema = self
                    .engine
                    .get_schema_by_name(&table_name)
                    .ok_or_else(|| AsuraError::NotFound(format!("table {table_name}")))?;
                let mut values = vec![Value::Null; schema.columns.len()];
                for (cname, arg) in col_names.iter().zip(row_values.iter()) {
                    let ci = schema.column_index(cname).ok_or_else(|| {
                        AsuraError::InvalidArgument(format!("unknown column {cname}"))
                    })?;
                    let v = resolve_arg(arg, params)?;
                    values[ci] = coerce_value(v, schema.columns[ci].col_type);
                }
                let row = Row::new(values);
                if let Some(tx) = active_tx.as_mut() {
                    self.engine.buffer_upsert(tx, &schema, row)?;
                } else {
                    let mut tx = self.engine.begin_tx(IsolationLevel::SnapshotIsolation);
                    self.engine.buffer_upsert(&mut tx, &schema, row)?;
                    self.engine.commit_tx(tx).await?;
                }
                Ok(QueryResult::CommandComplete {
                    tag: "INSERT 0 1".into(),
                    rows_affected: 1,
                    fast_path_used: true,
                })
            }
            FastPlanKind::PointUpdateByPk {
                table_name,
                assignments,
                pk_arg,
            } => {
                let schema = self
                    .engine
                    .get_schema_by_name(&table_name)
                    .ok_or_else(|| AsuraError::NotFound(format!("table {table_name}")))?;
                let pk_val = resolve_arg(&pk_arg, params)?;
                let pk_bytes = encode_single_pk_value(&schema, &pk_val)?;
                let existing = self
                    .engine
                    .point_lookup_pk(&schema, &pk_bytes, active_tx.as_mut())
                    .await?;
                let Some(mut row) = existing else {
                    return Ok(QueryResult::CommandComplete {
                        tag: "UPDATE 0".into(),
                        rows_affected: 0,
                        fast_path_used: true,
                    });
                };
                for (cname, arg) in &assignments {
                    let ci = schema.column_index(cname).ok_or_else(|| {
                        AsuraError::InvalidArgument(format!("unknown column {cname}"))
                    })?;
                    let v = resolve_arg(arg, params)?;
                    row.values[ci] = coerce_value(v, schema.columns[ci].col_type);
                }
                if let Some(tx) = active_tx.as_mut() {
                    self.engine.buffer_upsert(tx, &schema, row)?;
                } else {
                    let mut tx = self.engine.begin_tx(IsolationLevel::SnapshotIsolation);
                    self.engine.buffer_upsert(&mut tx, &schema, row)?;
                    self.engine.commit_tx(tx).await?;
                }
                Ok(QueryResult::CommandComplete {
                    tag: "UPDATE 1".into(),
                    rows_affected: 1,
                    fast_path_used: true,
                })
            }
            FastPlanKind::PointDeleteByPk { table_name, pk_arg } => {
                let schema = self
                    .engine
                    .get_schema_by_name(&table_name)
                    .ok_or_else(|| AsuraError::NotFound(format!("table {table_name}")))?;
                let pk_val = resolve_arg(&pk_arg, params)?;
                let pk_bytes = encode_single_pk_value(&schema, &pk_val)?;
                if let Some(tx) = active_tx.as_mut() {
                    self.engine.buffer_delete(tx, &schema, pk_bytes);
                } else {
                    let mut tx = self.engine.begin_tx(IsolationLevel::SnapshotIsolation);
                    self.engine.buffer_delete(&mut tx, &schema, pk_bytes);
                    self.engine.commit_tx(tx).await?;
                }
                Ok(QueryResult::CommandComplete {
                    tag: "DELETE 1".into(),
                    rows_affected: 1,
                    fast_path_used: true,
                })
            }
            FastPlanKind::ComplexDataFusionSql(df_sql) => {
                let tau_opt = active_tx.as_ref().map(|t| t.tau_start);
                let ctx = self.engine.create_datafusion_context(4, tau_opt)?;
                let df = ctx
                    .sql(&df_sql)
                    .await
                    .map_err(|e| AsuraError::Query(e.to_string()))?;
                let batches = df
                    .collect()
                    .await
                    .map_err(|e| AsuraError::Query(e.to_string()))?;
                Ok(QueryResult::Rows {
                    batches,
                    fast_path_used: false,
                })
            }
        }
    }
}

fn parse_eq_predicate(expr: &SqlExpr) -> Option<(String, FastArg)> {
    if let SqlExpr::BinaryOp {
        left,
        op: BinaryOperator::Eq,
        right,
    } = expr
    {
        if let SqlExpr::Identifier(ident) = left.as_ref()
            && let Some(arg) = parse_fast_arg(right)
        {
            return Some((ident.value.clone(), arg));
        }
        if let SqlExpr::Identifier(ident) = right.as_ref()
            && let Some(arg) = parse_fast_arg(left)
        {
            return Some((ident.value.clone(), arg));
        }
    }
    None
}

fn parse_fast_arg(expr: &SqlExpr) -> Option<FastArg> {
    match expr {
        SqlExpr::Value(v) => match &v.value {
            SqlValue::Number(s, _) => {
                if let Ok(i) = s.parse::<i64>() {
                    Some(FastArg::Literal(Value::Int64(i)))
                } else if let Ok(f) = s.parse::<f64>() {
                    Some(FastArg::Literal(Value::Float64(f)))
                } else {
                    None
                }
            }
            SqlValue::SingleQuotedString(s) => Some(FastArg::Literal(Value::Utf8(s.clone()))),
            SqlValue::Boolean(b) => Some(FastArg::Literal(Value::Bool(*b))),
            SqlValue::Placeholder(p) => {
                let idx = p.trim_start_matches('$').parse::<usize>().ok()?;
                if idx == 0 {
                    None
                } else {
                    Some(FastArg::Param(idx - 1))
                }
            }
            SqlValue::Null => Some(FastArg::Literal(Value::Null)),
            _ => None,
        },
        SqlExpr::UnaryOp {
            op: sqlparser::ast::UnaryOperator::Minus,
            expr,
        } => {
            if let Some(FastArg::Literal(Value::Int64(i))) = parse_fast_arg(expr) {
                Some(FastArg::Literal(Value::Int64(-i)))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_projection(items: &[sqlparser::ast::SelectItem]) -> Option<Option<Vec<String>>> {
    let mut cols = Vec::new();
    for item in items {
        match item {
            sqlparser::ast::SelectItem::Wildcard(_) => return Some(None),
            sqlparser::ast::SelectItem::UnnamedExpr(SqlExpr::Identifier(id)) => {
                cols.push(id.value.clone());
            }
            _ => return None,
        }
    }
    Some(Some(cols))
}

fn resolve_arg(arg: &FastArg, params: &[Value]) -> Result<Value> {
    match arg {
        FastArg::Literal(v) => Ok(v.clone()),
        FastArg::Param(i) => params
            .get(*i)
            .cloned()
            .ok_or_else(|| AsuraError::InvalidArgument(format!("missing param ${}", i + 1))),
    }
}

fn coerce_value(v: Value, target: ColumnType) -> Value {
    match (v, target) {
        (Value::Int64(i), ColumnType::Float64) => Value::Float64(i as f64),
        (Value::Int64(i), ColumnType::TimestampMicros) => Value::Timestamp(i),
        (other, _) => other,
    }
}

fn encode_single_pk_value(schema: &TableSchema, val: &Value) -> Result<Vec<u8>> {
    let pk_col = schema
        .primary_key
        .first()
        .and_then(|name| schema.column_index(name))
        .ok_or_else(|| AsuraError::InvalidArgument("missing primary key".into()))?;
    let mut vals = vec![Value::Null; schema.columns.len()];
    vals[pk_col] = coerce_value(val.clone(), schema.columns[pk_col].col_type);
    schema.encode_pk_from_row(&Row::new(vals))
}
