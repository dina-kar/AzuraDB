use thiserror::Error;

#[derive(Debug, Error)]
pub enum AsuraError {
    #[error("serialization failure (SQLSTATE 40001): {0}")]
    SerializationConflict(String),

    #[error("transaction timeout (exceeded T_max): {0}")]
    TransactionTimeout(String),

    #[error("conditional put failed (412 Precondition Failed): {0}")]
    PreconditionFailed(String),

    #[error("stale writer fenced (epoch/boundary mismatch): {0}")]
    Fenced(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("object store error: {0}")]
    ObjectStore(String),

    #[error("storage/codec error: {0}")]
    Storage(String),

    #[error("rpc/transport error: {0}")]
    Transport(String),

    #[error("query/execution error: {0}")]
    Query(String),
}

impl AsuraError {
    pub fn sqlstate(&self) -> &'static str {
        match self {
            AsuraError::SerializationConflict(_) => "40001",
            AsuraError::TransactionTimeout(_) => "57014",
            AsuraError::PreconditionFailed(_) | AsuraError::Fenced(_) => "40001",
            AsuraError::NotFound(_) => "42P01",
            AsuraError::InvalidArgument(_) => "22023",
            _ => "XX000",
        }
    }
}

pub type Result<T> = std::result::Result<T, AsuraError>;
