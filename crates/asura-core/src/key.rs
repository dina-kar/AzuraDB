use serde::{Deserialize, Serialize};
use uuid::Uuid;
use xxhash_rust::xxh3::xxh3_64;

use crate::clock::Timestamp;
use crate::error::{AsuraError, Result};

pub type TableId = u32;
pub type IndexId = u16;
pub type TabletId = u32;

pub const PRIMARY_INDEX_ID: IndexId = 0;

/// Primary-key layout strategies compared in Section 7.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimaryKeyStrategy {
    Sequential,
    UuidV4,
    BucketedUuidV7 { buckets: u8 },
}

impl PrimaryKeyStrategy {
    pub fn generate_key(&self, seq: u64, entity_id: u64) -> Vec<u8> {
        match self {
            PrimaryKeyStrategy::Sequential => seq.to_be_bytes().to_vec(),
            PrimaryKeyStrategy::UuidV4 => Uuid::new_v4().as_bytes().to_vec(),
            PrimaryKeyStrategy::BucketedUuidV7 { buckets } => {
                let b = (*buckets as u64).max(1);
                let bucket_idx = xxh3_64(&entity_id.to_le_bytes()) % b;
                // Spread `buckets` evenly across [0, 256) so byte-range shard boundaries
                // partition all buckets uniformly while keeping exactly `buckets` hot prefixes.
                let bucket_byte = ((bucket_idx * 256) / b) as u8;
                let u = Uuid::now_v7();
                let mut out = Vec::with_capacity(17);
                out.push(bucket_byte);
                out.extend_from_slice(u.as_bytes());
                out
            }
        }
    }
}

/// Null-byte escaped encoding preserving bytewise lexicographic order while
/// ensuring no key prefix aliases a longer key + trailing `!commit_ts`.
/// `0x00` -> `0x00 0xFF`, terminated by `0x00 0x00`.
pub fn encode_order_preserving_bytes(input: &[u8], out: &mut Vec<u8>) {
    out.reserve(input.len() + 4);
    for &b in input {
        if b == 0x00 {
            out.push(0x00);
            out.push(0xFF);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}

pub fn decode_order_preserving_bytes(encoded: &[u8]) -> Result<(Vec<u8>, usize)> {
    let mut out = Vec::with_capacity(encoded.len());
    let mut i = 0;
    while i < encoded.len() {
        let b = encoded[i];
        if b == 0x00 {
            if i + 1 >= encoded.len() {
                return Err(AsuraError::Storage("truncated escaped key".into()));
            }
            match encoded[i + 1] {
                0x00 => return Ok((out, i + 2)),
                0xFF => {
                    out.push(0x00);
                    i += 2;
                }
                other => {
                    return Err(AsuraError::Storage(format!(
                        "invalid escape sequence 0x00 0x{other:02x}"
                    )));
                }
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    Err(AsuraError::Storage("unterminated escaped key".into()))
}

/// SlateDB/FDB-style bytewise MVCC key:
/// `table_id (u32 BE) | index_id (u16 BE) | escaped_key_bytes | !commit_ts (u64 BE)`
///
/// Bitwise-inverting `commit_ts` ensures newest versions sort first in raw byte order,
/// allowing MVCC seeks directly to `(prefix, !tau_start)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MvccKey;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedMvccKey {
    pub table_id: TableId,
    pub index_id: IndexId,
    pub user_key: Vec<u8>,
    pub commit_ts: Timestamp,
}

impl MvccKey {
    pub fn encode_prefix(table_id: TableId, index_id: IndexId, user_key: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(6 + user_key.len() + 2);
        out.extend_from_slice(&table_id.to_be_bytes());
        out.extend_from_slice(&index_id.to_be_bytes());
        encode_order_preserving_bytes(user_key, &mut out);
        out
    }

    /// Encodes a prefix for lexicographical range scanning of composite keys starting with
    /// `key_prefix` (escapes `0x00 -> 0x00 0xFF` without appending the closing `0x00 0x00`).
    pub fn encode_index_range_prefix(
        table_id: TableId,
        index_id: IndexId,
        key_prefix: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(6 + key_prefix.len() + 4);
        out.extend_from_slice(&table_id.to_be_bytes());
        out.extend_from_slice(&index_id.to_be_bytes());
        for &b in key_prefix {
            if b == 0x00 {
                out.push(0x00);
                out.push(0xFF);
            } else {
                out.push(b);
            }
        }
        out
    }

    pub fn encode(
        table_id: TableId,
        index_id: IndexId,
        user_key: &[u8],
        commit_ts: Timestamp,
    ) -> Vec<u8> {
        let mut out = Self::encode_prefix(table_id, index_id, user_key);
        out.extend_from_slice(&(!commit_ts).to_be_bytes());
        out
    }

    pub fn encode_from_prefix(prefix: &[u8], commit_ts: Timestamp) -> Vec<u8> {
        let mut out = Vec::with_capacity(prefix.len() + 8);
        out.extend_from_slice(prefix);
        out.extend_from_slice(&(!commit_ts).to_be_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Result<DecodedMvccKey> {
        if raw.len() < 16 {
            return Err(AsuraError::Storage("mvcc key too short".into()));
        }
        let table_id = u32::from_be_bytes(raw[0..4].try_into().unwrap());
        let index_id = u16::from_be_bytes(raw[4..6].try_into().unwrap());
        let (user_key, consumed) = decode_order_preserving_bytes(&raw[6..raw.len() - 8])?;
        if 6 + consumed + 8 != raw.len() {
            return Err(AsuraError::Storage("trailing bytes in mvcc key".into()));
        }
        let inv_ts = u64::from_be_bytes(raw[raw.len() - 8..].try_into().unwrap());
        Ok(DecodedMvccKey {
            table_id,
            index_id,
            user_key,
            commit_ts: !inv_ts,
        })
    }

    #[inline]
    pub fn split_prefix_and_ts(raw: &[u8]) -> Result<(&[u8], Timestamp)> {
        if raw.len() < 16 {
            return Err(AsuraError::Storage("mvcc key too short".into()));
        }
        let split = raw.len() - 8;
        let inv_ts = u64::from_be_bytes(raw[split..].try_into().unwrap());
        Ok((&raw[..split], !inv_ts))
    }

    #[inline]
    pub fn table_id(raw: &[u8]) -> Option<TableId> {
        if raw.len() < 4 {
            return None;
        }
        Some(u32::from_be_bytes(raw[0..4].try_into().unwrap()))
    }
}

/// Deterministic shard partitioner for key ranges (`[0, MAX)` divided equally or dynamically).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardPartitioner {
    pub num_shards: usize,
}

impl ShardPartitioner {
    pub fn new(num_shards: usize) -> Self {
        Self {
            num_shards: num_shards.max(1),
        }
    }

    /// Maps logical user key bytes to a range shard `[0, num_shards)`.
    /// Leading byte (bucket or big-endian MSB) determines the range partition,
    /// matching contiguous key-range Adjudicator sharding in Section 2.2 & 7.1!
    #[inline]
    pub fn shard_for_key(&self, user_key: &[u8]) -> usize {
        if self.num_shards <= 1 || user_key.is_empty() {
            return 0;
        }
        // Use up to first 4 bytes in big-endian as normalized range coordinate in [0, u32::MAX].
        let mut buf = [0u8; 4];
        let copy_len = user_key.len().min(4);
        buf[..copy_len].copy_from_slice(&user_key[..copy_len]);
        let coord = u32::from_be_bytes(buf) as u64;
        ((coord * self.num_shards as u64) >> 32) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mvcc_key_sorts_newest_first() {
        let k_old = MvccKey::encode(1, 0, b"user:100", 10);
        let k_new = MvccKey::encode(1, 0, b"user:100", 20);
        let seek_15 = MvccKey::encode(1, 0, b"user:100", 15);
        assert!(k_new < seek_15);
        assert!(seek_15 < k_old);

        let dec = MvccKey::decode(&k_new).unwrap();
        assert_eq!(dec.table_id, 1);
        assert_eq!(dec.index_id, 0);
        assert_eq!(dec.user_key, b"user:100");
        assert_eq!(dec.commit_ts, 20);
    }

    #[test]
    fn bucketed_uuidv7_spreads_across_shards() {
        let p = ShardPartitioner::new(8);
        let strat = PrimaryKeyStrategy::BucketedUuidV7 { buckets: 64 };
        let mut counts = vec![0usize; 8];
        for i in 0..1000u64 {
            let k = strat.generate_key(i, i);
            counts[p.shard_for_key(&k)] += 1;
        }
        assert!(counts.iter().all(|&c| c > 50));
    }
}
