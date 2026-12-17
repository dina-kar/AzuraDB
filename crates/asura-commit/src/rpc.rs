use std::marker::PhantomData;
use std::net::SocketAddr;
use std::sync::Arc;

use bytes::{Buf, BufMut};
use serde::{Deserialize, Serialize};
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::server::UnaryService;
use tonic::transport::{Channel, Server};
use tonic::{Request, Response, Status};

use asura_core::{CommitOutcome, CommitRequest};

use crate::adjudicator::AdjudicatorCluster;

/// Zero-codegen Tonic gRPC Codec using bincode framing over HTTP/2.
#[derive(Debug, Clone)]
pub struct BincodeCodec<T, U>(PhantomData<(T, U)>);

impl<T, U> Default for BincodeCodec<T, U> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

#[derive(Debug, Clone)]
pub struct BincodeEncoder<T>(PhantomData<T>);

impl<T: Serialize> Encoder for BincodeEncoder<T> {
    type Item = T;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        let bytes = bincode::serialize(&item)
            .map_err(|e| Status::internal(format!("bincode encode: {e}")))?;
        dst.put_slice(&bytes);
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BincodeDecoder<U>(PhantomData<U>);

impl<U: for<'de> Deserialize<'de>> Decoder for BincodeDecoder<U> {
    type Item = U;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        if !src.has_remaining() {
            return Ok(None);
        }
        let len = src.remaining();
        let bytes = src.copy_to_bytes(len);
        let item = bincode::deserialize(&bytes)
            .map_err(|e| Status::internal(format!("bincode decode: {e}")))?;
        Ok(Some(item))
    }
}

impl<T, U> Codec for BincodeCodec<T, U>
where
    T: Serialize + Send + 'static,
    U: for<'de> Deserialize<'de> + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = BincodeEncoder<T>;
    type Decoder = BincodeDecoder<U>;

    fn encoder(&mut self) -> Self::Encoder {
        BincodeEncoder(PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        BincodeDecoder(PhantomData)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcCommitResponse {
    pub ok: Option<CommitOutcome>,
    pub conflict_sqlstate: Option<String>,
    pub error_message: Option<String>,
}

#[derive(Clone)]
pub struct AdjudicatorGrpcServer {
    cluster: Arc<AdjudicatorCluster>,
}

impl AdjudicatorGrpcServer {
    pub fn new(cluster: Arc<AdjudicatorCluster>) -> Self {
        Self { cluster }
    }

    pub async fn serve(self, addr: SocketAddr) -> Result<(), tonic::transport::Error> {
        Server::builder()
            .add_service(AdjudicatorGrpcService {
                inner: Arc::new(self),
            })
            .serve(addr)
            .await
    }
}

#[derive(Clone)]
struct AdjudicatorGrpcService {
    inner: Arc<AdjudicatorGrpcServer>,
}

impl tonic::server::NamedService for AdjudicatorGrpcService {
    const NAME: &'static str = "asura.commit.Adjudicator";
}

impl tower::Service<http::Request<tonic::body::Body>> for AdjudicatorGrpcService {
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future =
        std::pin::Pin<Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(
        &mut self,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<tonic::body::Body>) -> Self::Future {
        let inner = Arc::clone(&self.inner);
        match req.uri().path() {
            "/asura.commit.Adjudicator/Commit" => {
                struct CommitSvc(Arc<AdjudicatorGrpcServer>);
                impl UnaryService<CommitRequest> for CommitSvc {
                    type Response = RpcCommitResponse;
                    type Future = std::pin::Pin<
                        Box<
                            dyn std::future::Future<
                                    Output = Result<Response<Self::Response>, Status>,
                                > + Send,
                        >,
                    >;
                    fn call(&mut self, request: Request<CommitRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let req = request.into_inner();
                            let resp = match srv.cluster.commit(req).await {
                                Ok(outcome) => RpcCommitResponse {
                                    ok: Some(outcome),
                                    conflict_sqlstate: None,
                                    error_message: None,
                                },
                                Err(e) => RpcCommitResponse {
                                    ok: None,
                                    conflict_sqlstate: Some(e.sqlstate().to_string()),
                                    error_message: Some(e.to_string()),
                                },
                            };
                            Ok(Response::new(resp))
                        })
                    }
                }
                Box::pin(async move {
                    let codec = BincodeCodec::<RpcCommitResponse, CommitRequest>::default();
                    let mut grpc = tonic::server::Grpc::new(codec);
                    Ok(grpc.unary(CommitSvc(inner), req).await)
                })
            }
            _ => Box::pin(async move {
                let mut res = http::Response::new(tonic::body::Body::empty());
                *res.status_mut() = http::StatusCode::NOT_FOUND;
                Ok(res)
            }),
        }
    }
}

#[derive(Clone)]
pub struct AdjudicatorGrpcClient {
    inner: tonic::client::Grpc<Channel>,
}

impl AdjudicatorGrpcClient {
    pub async fn connect(endpoint: String) -> Result<Self, tonic::transport::Error> {
        let channel = Channel::from_shared(endpoint).unwrap().connect().await?;
        Ok(Self {
            inner: tonic::client::Grpc::new(channel),
        })
    }

    pub async fn commit(&mut self, req: CommitRequest) -> Result<RpcCommitResponse, Status> {
        self.inner.ready().await.map_err(|e| Status::unknown(e.to_string()))?;
        let codec = BincodeCodec::<CommitRequest, RpcCommitResponse>::default();
        let path = http::uri::PathAndQuery::from_static("/asura.commit.Adjudicator/Commit");
        let resp = self.inner.unary(Request::new(req), path, codec).await?;
        Ok(resp.into_inner())
    }
}
