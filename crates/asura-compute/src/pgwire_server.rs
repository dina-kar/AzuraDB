use std::net::SocketAddr;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int64Type, TimestampMicrosecondType, UInt32Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use async_trait::async_trait;
use dashmap::DashMap;
use futures::{Sink, stream};
use pgwire::api::auth::StartupHandler;
use pgwire::api::auth::noop::NoopStartupHandler;
use pgwire::api::portal::{Format, Portal};
use pgwire::api::query::{ExtendedQueryHandler, SimpleQueryHandler};
use pgwire::api::results::{
    DataRowEncoder, DescribePortalResponse, DescribeStatementResponse, FieldFormat, FieldInfo,
    QueryResponse, Response, Tag,
};
use pgwire::api::stmt::{NoopQueryParser, StoredStatement};
use pgwire::api::{ClientInfo, PgWireServerHandlers, Type};
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult, SEVERITY_ERROR};
use pgwire::messages::PgWireBackendMessage;
use pgwire::messages::data::DataRow;
use pgwire::tokio::process_socket;
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use asura_core::Value;

use crate::engine::{AsuraEngine, TransactionSession};
use crate::fast_path::{QueryResult, TwoPathDispatcher};

/// PostgreSQL wire-protocol v3 server (Section 4.4) dispatching simple/extended queries
/// through AsuraDB's Two-Path Dispatcher (FastPlan bypass + DataFusion 56 Merge-on-Read Fusion).
pub struct AsuraPgWireProcessor {
    dispatcher: Arc<TwoPathDispatcher>,
    query_parser: Arc<NoopQueryParser>,
    sessions: DashMap<SocketAddr, Arc<Mutex<Option<TransactionSession>>>>,
}

impl AsuraPgWireProcessor {
    pub fn new(engine: Arc<AsuraEngine>) -> Self {
        Self {
            dispatcher: Arc::new(TwoPathDispatcher::new(engine)),
            query_parser: Arc::new(NoopQueryParser::new()),
            sessions: DashMap::new(),
        }
    }

    fn session_for(&self, addr: SocketAddr) -> Arc<Mutex<Option<TransactionSession>>> {
        self.sessions
            .entry(addr)
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone()
    }

    async fn run_sql_with_session(
        &self,
        addr: SocketAddr,
        sql: &str,
        params: &[Value],
        format: &Format,
    ) -> PgWireResult<Response> {
        let sess_mutex = self.session_for(addr);
        let mut active_tx = sess_mutex.lock().await;
        match self.dispatcher.execute(sql, params, &mut active_tx).await {
            Ok(QueryResult::TransactionStarted) => {
                Ok(Response::TransactionStart(Tag::new("BEGIN")))
            }
            Ok(QueryResult::TransactionCommitted { .. }) => {
                Ok(Response::TransactionEnd(Tag::new("COMMIT")))
            }
            Ok(QueryResult::TransactionRolledBack) => {
                Ok(Response::TransactionEnd(Tag::new("ROLLBACK")))
            }
            Ok(QueryResult::CommandComplete {
                tag, rows_affected, ..
            }) => Ok(Response::Execution(
                Tag::new(&tag).with_rows(rows_affected),
            )),
            Ok(QueryResult::Rows { batches, .. }) => {
                let (schema, rows) = encode_batches(&batches, format)?;
                Ok(Response::Query(QueryResponse::new(schema, rows)))
            }
            Err(e) => Ok(Response::Error(Box::new(ErrorInfo::new(
                SEVERITY_ERROR.to_string(),
                e.sqlstate().to_string(),
                e.to_string(),
            )))),
        }
    }
}

#[async_trait]
impl NoopStartupHandler for AsuraPgWireProcessor {}

#[async_trait]
impl SimpleQueryHandler for AsuraPgWireProcessor {
    async fn do_query<C>(&self, client: &mut C, query: &str) -> PgWireResult<Vec<Response>>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
    {
        let addr = client.socket_addr();
        let mut responses = Vec::new();
        for stmt in query.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let resp = self
                .run_sql_with_session(addr, stmt, &[], &Format::UnifiedText)
                .await?;
            let is_err = matches!(resp, Response::Error(_));
            responses.push(resp);
            if is_err {
                break;
            }
        }
        if responses.is_empty() {
            responses.push(Response::EmptyQuery);
        }
        Ok(responses)
    }
}

#[async_trait]
impl ExtendedQueryHandler for AsuraPgWireProcessor {
    type Statement = String;
    type QueryParser = NoopQueryParser;

    fn query_parser(&self) -> Arc<Self::QueryParser> {
        Arc::clone(&self.query_parser)
    }

    async fn do_query<C>(
        &self,
        client: &mut C,
        portal: &Portal<Self::Statement>,
        _max_rows: usize,
    ) -> PgWireResult<Response>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        let params = extract_portal_params(portal)?;
        let addr = client.socket_addr();
        self.run_sql_with_session(
            addr,
            &portal.statement.statement,
            &params,
            &portal.result_column_format,
        )
        .await
    }

    async fn do_describe_statement<C>(
        &self,
        _client: &mut C,
        stmt: &StoredStatement<Self::Statement>,
    ) -> PgWireResult<DescribeStatementResponse>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        let param_types: Vec<Type> = stmt
            .parameter_types
            .iter()
            .map(|t| t.clone().unwrap_or(Type::UNKNOWN))
            .collect();
        Ok(DescribeStatementResponse::new(param_types, Vec::new()))
    }

    async fn do_describe_portal<C>(
        &self,
        _client: &mut C,
        _portal: &Portal<Self::Statement>,
    ) -> PgWireResult<DescribePortalResponse>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        Ok(DescribePortalResponse::new(Vec::new()))
    }
}

pub struct AsuraPgWireFactory {
    pub processor: Arc<AsuraPgWireProcessor>,
}

impl PgWireServerHandlers for AsuraPgWireFactory {
    fn simple_query_handler(&self) -> Arc<impl SimpleQueryHandler> {
        Arc::clone(&self.processor)
    }

    fn extended_query_handler(&self) -> Arc<impl ExtendedQueryHandler> {
        Arc::clone(&self.processor)
    }

    fn startup_handler(&self) -> Arc<impl StartupHandler> {
        Arc::clone(&self.processor)
    }
}

pub async fn serve_pgwire(
    engine: Arc<AsuraEngine>,
    listener: TcpListener,
) -> tokio::task::JoinHandle<()> {
    let factory = Arc::new(AsuraPgWireFactory {
        processor: Arc::new(AsuraPgWireProcessor::new(engine)),
    });
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let f = Arc::clone(&factory);
            tokio::spawn(async move {
                let _ = process_socket(socket, None, f).await;
            });
        }
    })
}

fn extract_portal_params(portal: &Portal<String>) -> PgWireResult<Vec<Value>> {
    let mut params = Vec::with_capacity(portal.parameter_len());
    for i in 0..portal.parameter_len() {
        let ty = portal
            .statement
            .parameter_types
            .get(i)
            .and_then(|t| t.as_ref())
            .unwrap_or(&Type::TEXT);
        let val = match ty {
            &Type::INT8 => portal
                .parameter::<i64>(i, ty)?
                .map(Value::Int64)
                .unwrap_or(Value::Null),
            &Type::INT4 => portal
                .parameter::<i32>(i, ty)?
                .map(|x| Value::Int64(x as i64))
                .unwrap_or(Value::Null),
            &Type::FLOAT8 => portal
                .parameter::<f64>(i, ty)?
                .map(Value::Float64)
                .unwrap_or(Value::Null),
            &Type::BOOL => portal
                .parameter::<bool>(i, ty)?
                .map(Value::Bool)
                .unwrap_or(Value::Null),
            _ => portal
                .parameter::<String>(i, ty)?
                .map(Value::Utf8)
                .unwrap_or(Value::Null),
        };
        params.push(val);
    }
    Ok(params)
}

fn arrow_type_to_pg(dt: &DataType) -> Type {
    match dt {
        DataType::Int8 | DataType::Int16 | DataType::Int32 => Type::INT4,
        DataType::Int64 | DataType::UInt64 | DataType::UInt32 => Type::INT8,
        DataType::Float32 => Type::FLOAT4,
        DataType::Float64 => Type::FLOAT8,
        DataType::Boolean => Type::BOOL,
        DataType::Binary | DataType::LargeBinary => Type::BYTEA,
        _ => Type::TEXT,
    }
}

fn encode_batches(
    batches: &[RecordBatch],
    format: &Format,
) -> PgWireResult<(Arc<Vec<FieldInfo>>, impl futures::Stream<Item = PgWireResult<DataRow>> + use<>)> {
    let fields: Vec<FieldInfo> = if let Some(first) = batches.first() {
        first
            .schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                FieldInfo::new(
                    f.name().clone(),
                    None,
                    None,
                    arrow_type_to_pg(f.data_type()),
                    format.format_for(idx),
                )
            })
            .collect()
    } else {
        vec![FieldInfo::new(
            "result".into(),
            None,
            None,
            Type::TEXT,
            FieldFormat::Text,
        )]
    };

    let schema = Arc::new(fields);
    let mut rows_out = Vec::new();
    let mut encoder = DataRowEncoder::new(Arc::clone(&schema));

    for batch in batches {
        for r in 0..batch.num_rows() {
            for c in 0..batch.num_columns() {
                let col = batch.column(c);
                if col.is_null(r) {
                    encoder.encode_field(&None::<i64>)?;
                    continue;
                }
                match col.data_type() {
                    DataType::Int64 => {
                        encoder.encode_field(&col.as_primitive::<Int64Type>().value(r))?;
                    }
                    DataType::UInt32 => {
                        encoder.encode_field(&(col.as_primitive::<UInt32Type>().value(r) as i32))?;
                    }
                    DataType::Float32 => {
                        encoder.encode_field(&col.as_primitive::<Float32Type>().value(r))?;
                    }
                    DataType::Float64 => {
                        encoder.encode_field(&col.as_primitive::<Float64Type>().value(r))?;
                    }
                    DataType::Boolean => {
                        encoder.encode_field(&col.as_boolean().value(r))?;
                    }
                    DataType::Utf8 => {
                        encoder.encode_field(&col.as_string::<i32>().value(r))?;
                    }
                    DataType::Utf8View => {
                        encoder.encode_field(&col.as_string_view().value(r))?;
                    }
                    DataType::Binary => {
                        encoder.encode_field(&col.as_binary::<i32>().value(r))?;
                    }
                    DataType::Timestamp(_, _) => {
                        let ts = col.as_primitive::<TimestampMicrosecondType>().value(r);
                        encoder.encode_field(&ts)?;
                    }
                    DataType::FixedSizeList(_, _) => {
                        let fsl = col.as_fixed_size_list();
                        let elems = fsl.value(r);
                        let floats = elems.as_primitive::<Float32Type>();
                        let s = floats
                            .values()
                            .iter()
                            .map(|v| format!("{v:.4}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        let formatted = format!("[{s}]");
                        encoder.encode_field(&formatted.as_str())?;
                    }
                    other => {
                        let s = format!("{other:?}");
                        encoder.encode_field(&s.as_str())?;
                    }
                }
            }
            rows_out.push(Ok(encoder.take_row()));
        }
    }

    Ok((schema, stream::iter(rows_out)))
}

#[allow(dead_code)]
fn _unused_err(_: PgWireError) {}
