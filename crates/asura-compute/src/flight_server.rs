use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::sql::server::{FlightSqlService, PeekableFlightDataStream};
use arrow_flight::sql::{
    CommandStatementIngest, CommandStatementQuery, ProstMessageExt, TicketStatementQuery,
};
use arrow_flight::{FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest, HandshakeResponse, Ticket};
use arrow_schema::Schema;
use async_trait::async_trait;
use futures::{Stream, TryStreamExt};
use prost::Message;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};

use asura_compact::record_batch_to_rows;
use asura_core::IsolationLevel;

use crate::engine::AsuraEngine;

/// Tuned Arrow Flight SQL server (Section 4.4):
/// Streams RecordBatches directly over HTTP/2 gRPC with `max_flight_data_size = 2 MiB`
/// (avoiding the arrow-rs#6670 Flight encoder reallocation bottleneck).
#[derive(Clone)]
pub struct AsuraFlightSqlService {
    engine: Arc<AsuraEngine>,
}

impl AsuraFlightSqlService {
    pub fn new(engine: Arc<AsuraEngine>) -> Self {
        Self { engine }
    }

    pub async fn serve(self, addr: SocketAddr) -> Result<(), tonic::transport::Error> {
        Server::builder()
            .add_service(FlightServiceServer::new(self))
            .serve(addr)
            .await
    }

    pub fn spawn_on_listener(
        self,
        listener: tokio::net::TcpListener,
    ) -> tokio::task::JoinHandle<()> {
        let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
        tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(FlightServiceServer::new(self))
                .serve_with_incoming(incoming)
                .await;
        })
    }
}

#[async_trait]
impl FlightSqlService for AsuraFlightSqlService {
    type FlightService = Self;

    async fn do_handshake(
        &self,
        _request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<
        Response<Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>>,
        Status,
    > {
        let resp = HandshakeResponse {
            protocol_version: 0,
            payload: bytes::Bytes::new(),
        };
        let s = futures::stream::once(async move { Ok(resp) });
        Ok(Response::new(Box::pin(s)))
    }

    async fn get_flight_info_statement(
        &self,
        query: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let sql = query.query;
        let ctx = self
            .engine
            .create_datafusion_context(4, None)
            .map_err(|e| Status::internal(e.to_string()))?;
        let df = ctx
            .sql(&sql)
            .await
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let arrow_schema: Schema = df.schema().as_arrow().clone();

        let ticket_cmd = TicketStatementQuery {
            statement_handle: sql.into_bytes().into(),
        };
        let ticket = Ticket::new(ticket_cmd.as_any().encode_to_vec());
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let info = FlightInfo::new()
            .try_with_schema(&arrow_schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint);
        Ok(Response::new(info))
    }

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let sql = String::from_utf8(ticket.statement_handle.to_vec())
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let batches = self
            .engine
            .execute_olap_sql(&sql, 4)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        let schema = batches
            .first()
            .map(|b| b.schema())
            .unwrap_or_else(|| Arc::new(Schema::empty()));

        let batch_stream = futures::stream::iter(batches.into_iter().map(Ok));
        // Tuned 2 MiB max FlightData chunk size (Section 4.4 / arrow-rs#6670 guardrail)
        let flight_stream = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .with_max_flight_data_size(2 * 1024 * 1024)
            .build(batch_stream)
            .map_err(|e| Status::internal(e.to_string()));

        Ok(Response::new(Box::pin(flight_stream)))
    }

    async fn do_put_statement_ingest(
        &self,
        ticket: CommandStatementIngest,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let table_schema = self
            .engine
            .get_schema_by_name(&ticket.table)
            .ok_or_else(|| Status::not_found(format!("table {} not found", ticket.table)))?;

        let stream = request.into_inner();
        let decoder = arrow_flight::decode::FlightRecordBatchStream::new_from_flight_data(
            stream.map_err(|e| arrow_flight::error::FlightError::Tonic(Box::new(e))),
        );
        let batches: Vec<RecordBatch> = decoder
            .try_collect()
            .await
            .map_err(|e| Status::internal(e.to_string()))?;

        let mut total_rows = 0i64;
        for batch in batches {
            let rows = record_batch_to_rows(&table_schema, &batch)
                .map_err(|e| Status::internal(e.to_string()))?;
            for chunk in rows.chunks(2500) {
                let mut tx = self.engine.begin_tx(IsolationLevel::SnapshotIsolation);
                for row in chunk {
                    self.engine
                        .buffer_upsert(&mut tx, &table_schema, row.clone())
                        .map_err(|e| Status::internal(e.to_string()))?;
                    total_rows += 1;
                }
                self.engine
                    .commit_tx(tx)
                    .await
                    .map_err(|e| Status::aborted(e.to_string()))?;
            }
        }
        Ok(total_rows)
    }

    async fn register_sql_info(&self, _id: i32, _result: &arrow_flight::sql::SqlInfo) {}
}
