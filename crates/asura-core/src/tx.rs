use serde::{Deserialize, Serialize};

use crate::clock::Timestamp;
use crate::key::{IndexId, TableId};

pub type TransactionId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IsolationLevel {
    SnapshotIsolation,
    Serializable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMutation {
    pub index_id: IndexId,
    pub index_key: Vec<u8>,
    pub value_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MutationOp {
    Upsert {
        table_id: TableId,
        key: Vec<u8>,
        row_bytes: Vec<u8>,
        secondary_indexes: Vec<IndexMutation>,
    },
    Delete {
        table_id: TableId,
        key: Vec<u8>,
        secondary_indexes: Vec<IndexMutation>,
    },
}

impl MutationOp {
    pub fn table_id(&self) -> TableId {
        match self {
            MutationOp::Upsert { table_id, .. } | MutationOp::Delete { table_id, .. } => {
                *table_id
            }
        }
    }

    pub fn key(&self) -> &[u8] {
        match self {
            MutationOp::Upsert { key, .. } | MutationOp::Delete { key, .. } => key,
        }
    }

    pub fn is_delete(&self) -> bool {
        matches!(self, MutationOp::Delete { .. })
    }
}

/// Optimistic Foreign-Key assertion: parent row must exist and not be concurrently deleted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentExistsAssertion {
    pub table_id: TableId,
    pub parent_key: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitRequest {
    pub tx_id: TransactionId,
    pub tau_start: Timestamp,
    pub isolation: IsolationLevel,
    pub mutations: Vec<MutationOp>,
    pub read_set: Vec<(TableId, Vec<u8>)>,
    pub fk_assertions: Vec<ParentExistsAssertion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitOutcome {
    pub tx_id: TransactionId,
    pub tau_commit: Timestamp,
    pub wal_epoch: u64,
    pub wal_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedTxRecord {
    pub tx_id: TransactionId,
    pub tau_commit: Timestamp,
    pub mutations: Vec<MutationOp>,
}

/// Monotonic WAL batch frame header (Section 2.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalFrameHeader {
    pub stream_id: u16,
    pub epoch: u64,
    pub seq_num: u64,
    pub expected_prev_seq: u64,
    pub min_commit_ts: Timestamp,
    pub max_commit_ts: Timestamp,
    pub tx_count: u32,
    pub uncompressed_len: u32,
    pub compressed_len: u32,
    pub crc32: u32,
}
