use std::sync::Arc;

use bytes::Bytes;
use crc32fast::Hasher as Crc32;
use object_store::path::Path as ObjectPath;
use serde::{Deserialize, Serialize};

use asura_core::{AsuraError, MvccKey, Result, TableId, Timestamp};

use crate::cache::FoyerBlockCache;
use crate::filters::{BlockedBloomFilter, CompactRibbonFilter, SstFilter};
use crate::object_store_ext::InstrumentedObjectStore;

const SST_MAGIC: [u8; 4] = *b"ASST";
const DEFAULT_BLOCK_TARGET_BYTES: usize = 16 * 1024;
const RESTART_INTERVAL: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SstLevel {
    L0,
    L1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterKind {
    BlockedBloom,
    Ribbon,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SstBlockHandle {
    pub last_key: Vec<u8>,
    pub offset: u64,
    pub length: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SstFooter {
    pub level: SstLevel,
    pub min_key: Vec<u8>,
    pub max_key: Vec<u8>,
    pub min_ts: Timestamp,
    pub max_ts: Timestamp,
    pub num_entries: u64,
    pub blocks: Vec<SstBlockHandle>,
    pub filter_offset: u64,
    pub filter_length: u32,
    pub filter_kind: FilterKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SstEntry {
    pub mvcc_key: Vec<u8>,
    /// `None` represents an MVCC delete tombstone (0-byte logical deletion marker).
    pub value: Option<Vec<u8>>,
}

/// Builds a SlateDB SST v2-inspired immutable sorted row table:
/// - 16 KiB prefix-compressed data blocks with restart points every 16 entries
/// - CRC32 checksum appended to every data, filter, and footer block
/// - L0 uses fast Blocked Bloom filter (~10 bits/key); L1 switches to Compact Ribbon filter (~7.2 bits/key)
pub struct SstWriter;

impl SstWriter {
    pub fn build_bytes(entries: &[SstEntry], level: SstLevel) -> Result<(Bytes, SstFooter)> {
        if entries.is_empty() {
            return Err(AsuraError::InvalidArgument(
                "cannot write empty SSTable".into(),
            ));
        }

        let mut sorted = entries.to_vec();
        sorted.sort_by(|a, b| a.mvcc_key.cmp(&b.mvcc_key));

        let mut out = Vec::with_capacity(sorted.len() * 64 + 4096);
        let mut block_handles = Vec::new();
        let mut cur_block = Vec::with_capacity(DEFAULT_BLOCK_TARGET_BYTES + 1024);
        let mut restarts: Vec<u32> = Vec::new();
        let mut prev_key: Vec<u8> = Vec::new();
        let mut entries_in_block = 0usize;

        let mut min_ts = u64::MAX;
        let mut max_ts = 0u64;
        let mut logical_prefixes: Vec<Vec<u8>> = Vec::with_capacity(sorted.len());

        for entry in &sorted {
            if let Ok((prefix, ts)) = MvccKey::split_prefix_and_ts(&entry.mvcc_key) {
                min_ts = min_ts.min(ts);
                max_ts = max_ts.max(ts);
                if logical_prefixes.last().map(|p| p.as_slice()) != Some(prefix) {
                    logical_prefixes.push(prefix.to_vec());
                }
            }

            let is_restart = entries_in_block % RESTART_INTERVAL == 0;
            let shared_len = if is_restart {
                restarts.push(cur_block.len() as u32);
                0usize
            } else {
                prev_key
                    .iter()
                    .zip(entry.mvcc_key.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(u16::MAX as usize)
            };
            let unshared_len = entry.mvcc_key.len() - shared_len;

            cur_block.extend_from_slice(&(shared_len as u16).to_le_bytes());
            cur_block.extend_from_slice(&(unshared_len as u16).to_le_bytes());
            match &entry.value {
                Some(v) => {
                    cur_block.push(1u8);
                    cur_block.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    cur_block.extend_from_slice(&entry.mvcc_key[shared_len..]);
                    cur_block.extend_from_slice(v);
                }
                None => {
                    cur_block.push(0u8);
                    cur_block.extend_from_slice(&0u32.to_le_bytes());
                    cur_block.extend_from_slice(&entry.mvcc_key[shared_len..]);
                }
            }

            prev_key.clear();
            prev_key.extend_from_slice(&entry.mvcc_key);
            entries_in_block += 1;

            if cur_block.len() >= DEFAULT_BLOCK_TARGET_BYTES {
                Self::flush_data_block(
                    &mut out,
                    &mut cur_block,
                    &mut restarts,
                    &prev_key,
                    &mut block_handles,
                );
                prev_key.clear();
                entries_in_block = 0;
            }
        }

        if !cur_block.is_empty() {
            Self::flush_data_block(
                &mut out,
                &mut cur_block,
                &mut restarts,
                &prev_key,
                &mut block_handles,
            );
        }

        // Build L0 BlockedBloom or L1 Ribbon filter over deduplicated logical key prefixes
        let prefix_refs: Vec<&[u8]> = logical_prefixes.iter().map(|p| p.as_slice()).collect();
        let (filter, filter_kind) = match level {
            SstLevel::L0 => (
                SstFilter::BlockedBloom(BlockedBloomFilter::build(&prefix_refs, 10)),
                FilterKind::BlockedBloom,
            ),
            SstLevel::L1 => (
                SstFilter::Ribbon(CompactRibbonFilter::build(&prefix_refs, 7)),
                FilterKind::Ribbon,
            ),
        };

        let filter_bytes = bincode::serialize(&filter)
            .map_err(|e| AsuraError::Storage(format!("serialize filter: {e}")))?;
        let filter_offset = out.len() as u64;
        out.extend_from_slice(&filter_bytes);
        let filter_crc = crc32(&filter_bytes);
        out.extend_from_slice(&filter_crc.to_le_bytes());
        let filter_length = (filter_bytes.len() + 4) as u32;

        let footer = SstFooter {
            level,
            min_key: sorted.first().unwrap().mvcc_key.clone(),
            max_key: sorted.last().unwrap().mvcc_key.clone(),
            min_ts: if min_ts == u64::MAX { 0 } else { min_ts },
            max_ts,
            num_entries: sorted.len() as u64,
            blocks: block_handles,
            filter_offset,
            filter_length,
            filter_kind,
        };

        let footer_bytes = bincode::serialize(&footer)
            .map_err(|e| AsuraError::Storage(format!("serialize sst footer: {e}")))?;
        let footer_crc = crc32(&footer_bytes);
        out.extend_from_slice(&footer_bytes);
        out.extend_from_slice(&footer_crc.to_le_bytes());
        out.extend_from_slice(&(footer_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&SST_MAGIC);

        Ok((Bytes::from(out), footer))
    }

    fn flush_data_block(
        out: &mut Vec<u8>,
        cur_block: &mut Vec<u8>,
        restarts: &mut Vec<u32>,
        last_key: &[u8],
        handles: &mut Vec<SstBlockHandle>,
    ) {
        // Append restart offsets + count u32, then CRC32 u32
        for &r in restarts.iter() {
            cur_block.extend_from_slice(&r.to_le_bytes());
        }
        cur_block.extend_from_slice(&(restarts.len() as u32).to_le_bytes());
        let checksum = crc32(cur_block);
        cur_block.extend_from_slice(&checksum.to_le_bytes());

        let offset = out.len() as u64;
        let length = cur_block.len() as u32;
        out.extend_from_slice(cur_block);

        handles.push(SstBlockHandle {
            last_key: last_key.to_vec(),
            offset,
            length,
        });

        cur_block.clear();
        restarts.clear();
    }

    pub async fn write_to_store(
        store: &InstrumentedObjectStore,
        path: &ObjectPath,
        entries: &[SstEntry],
        level: SstLevel,
    ) -> Result<(SstFooter, usize)> {
        let (bytes, footer) = Self::build_bytes(entries, level)?;
        let size = bytes.len();
        store
            .put_if_absent(path, bytes, "sst-write")
            .await?;
        Ok((footer, size))
    }
}

/// Reader for SlateDB-style SST v2 files backed by `FoyerBlockCache`.
#[derive(Debug, Clone)]
pub struct SstReader {
    path: ObjectPath,
    footer: Arc<SstFooter>,
    filter: Arc<SstFilter>,
}

impl SstReader {
    pub async fn open(
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        path: ObjectPath,
        file_size: u64,
    ) -> Result<Self> {
        // Fetch tail metadata (or cache hit via foyer)
        let tail_len = file_size.min(64 * 1024);
        let tail_offset = file_size.saturating_sub(tail_len);
        let tail = cache
            .get_or_fetch_range(Arc::clone(&store), &path, tail_offset, tail_len)
            .await?;

        if tail.len() < 12 || &tail[tail.len() - 4..] != SST_MAGIC {
            return Err(AsuraError::Storage(format!("invalid SST magic on {path}")));
        }
        let footer_len =
            u32::from_le_bytes(tail[tail.len() - 8..tail.len() - 4].try_into().unwrap()) as usize;
        let footer_crc_expected =
            u32::from_le_bytes(tail[tail.len() - 12..tail.len() - 8].try_into().unwrap());
        let total_footer_size = footer_len + 12;

        let footer_bytes = if tail.len() >= total_footer_size {
            let start = tail.len() - total_footer_size;
            Bytes::copy_from_slice(&tail[start..start + footer_len])
        } else {
            let abs_start = file_size - total_footer_size as u64;
            cache
                .get_or_fetch_range(Arc::clone(&store), &path, abs_start, footer_len as u64)
                .await?
        };
        if crc32(&footer_bytes) != footer_crc_expected {
            return Err(AsuraError::Storage(format!(
                "SST footer CRC mismatch on {path}"
            )));
        }
        let footer: SstFooter = bincode::deserialize(&footer_bytes)
            .map_err(|e| AsuraError::Storage(format!("decode sst footer: {e}")))?;

        let filter_raw = cache
            .get_or_fetch_range(
                store,
                &path,
                footer.filter_offset,
                footer.filter_length as u64,
            )
            .await?;
        if filter_raw.len() < 4 {
            return Err(AsuraError::Storage("SST filter block truncated".into()));
        }
        let f_body = &filter_raw[..filter_raw.len() - 4];
        let f_crc = u32::from_le_bytes(filter_raw[filter_raw.len() - 4..].try_into().unwrap());
        if crc32(f_body) != f_crc {
            return Err(AsuraError::Storage(format!(
                "SST filter CRC mismatch on {path}"
            )));
        }
        let filter: SstFilter = bincode::deserialize(f_body)
            .map_err(|e| AsuraError::Storage(format!("decode sst filter: {e}")))?;

        Ok(Self {
            path,
            footer: Arc::new(footer),
            filter: Arc::new(filter),
        })
    }

    pub fn footer(&self) -> &SstFooter {
        &self.footer
    }

    pub fn filter(&self) -> &SstFilter {
        &self.filter
    }

    /// MVCC point lookup at snapshot `tau_start`.
    /// Returns:
    /// - `Ok(Some(Some(row_bytes)))`: visible live row
    /// - `Ok(Some(None))`: visible tombstone (row deleted <= tau_start)
    /// - `Ok(None)`: no entry <= tau_start in this SST
    pub async fn get_mvcc(
        &self,
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        prefix: &[u8],
        tau_start: Timestamp,
    ) -> Result<Option<Option<Vec<u8>>>> {
        if !self.filter.may_contain(prefix) {
            return Ok(None);
        }

        let seek_key = MvccKey::encode_from_prefix(prefix, tau_start);
        // Binary search sparse block index for first block where last_key >= seek_key
        let block_idx = self
            .footer
            .blocks
            .partition_point(|b| b.last_key.as_slice() < seek_key.as_slice());

        for idx in block_idx..self.footer.blocks.len() {
            let handle = &self.footer.blocks[idx];
            let block_bytes = cache
                .get_or_fetch_range(
                    Arc::clone(&store),
                    &self.path,
                    handle.offset,
                    handle.length as u64,
                )
                .await?;
            let entries = decode_data_block(&block_bytes)?;
            let pos = entries.partition_point(|e| e.mvcc_key.as_slice() < seek_key.as_slice());
            if pos < entries.len() {
                let candidate = &entries[pos];
                if let Ok((cand_prefix, ts)) = MvccKey::split_prefix_and_ts(&candidate.mvcc_key) {
                    if cand_prefix == prefix && ts <= tau_start {
                        return Ok(Some(candidate.value.clone()));
                    }
                    // Because keys are sorted lexicographically by (prefix, !ts),
                    // if cand_prefix > prefix, no matching entry exists anywhere later.
                    if cand_prefix > prefix {
                        return Ok(None);
                    }
                }
            }
        }

        Ok(None)
    }

    /// Range scan over keys whose encoded `MvccKey` starts with `key_range_prefix` (built via
    /// `MvccKey::encode_index_range_prefix`). Returns latest `(user_key, Option<value>)` visible
    /// at `tau_start`. Uses SST sparse block boundaries to skip unrelated 16 KiB blocks.
    pub async fn scan_mvcc_range(
        &self,
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        key_range_prefix: &[u8],
        tau_start: Timestamp,
    ) -> Result<Vec<(Vec<u8>, Option<Vec<u8>>)>> {
        let block_idx = self
            .footer
            .blocks
            .partition_point(|b| b.last_key.as_slice() < key_range_prefix);
        let mut latest_by_key: std::collections::BTreeMap<Vec<u8>, Option<Vec<u8>>> =
            std::collections::BTreeMap::new();

        for idx in block_idx..self.footer.blocks.len() {
            let handle = &self.footer.blocks[idx];
            let block_bytes = cache
                .get_or_fetch_range(
                    Arc::clone(&store),
                    &self.path,
                    handle.offset,
                    handle.length as u64,
                )
                .await?;
            let entries = decode_data_block(&block_bytes)?;
            let pos = entries.partition_point(|e| e.mvcc_key.as_slice() < key_range_prefix);
            for e in &entries[pos..] {
                if !e.mvcc_key.starts_with(key_range_prefix) {
                    return Ok(latest_by_key.into_iter().collect());
                }
                if let Ok(dec) = MvccKey::decode(&e.mvcc_key)
                    && dec.commit_ts <= tau_start
                {
                    latest_by_key
                        .entry(dec.user_key)
                        .or_insert_with(|| e.value.clone());
                }
            }
        }
        Ok(latest_by_key.into_iter().collect())
    }

    pub async fn scan_all(
        &self,
        store: Arc<InstrumentedObjectStore>,
        cache: Arc<FoyerBlockCache>,
        table_filter: Option<TableId>,
    ) -> Result<Vec<SstEntry>> {
        let mut out = Vec::with_capacity(self.footer.num_entries as usize);
        for handle in &self.footer.blocks {
            if let Some(tid) = table_filter {
                if let Some(last_tid) = MvccKey::table_id(&handle.last_key)
                    && last_tid < tid
                {
                    continue;
                }
            }
            let block_bytes = cache
                .get_or_fetch_range(
                    Arc::clone(&store),
                    &self.path,
                    handle.offset,
                    handle.length as u64,
                )
                .await?;
            let mut entries = decode_data_block(&block_bytes)?;
            if let Some(tid) = table_filter {
                entries.retain(|e| MvccKey::table_id(&e.mvcc_key) == Some(tid));
            }
            out.extend(entries);
        }
        Ok(out)
    }
}

pub fn decode_data_block(raw: &[u8]) -> Result<Vec<SstEntry>> {
    if raw.len() < 8 {
        return Err(AsuraError::Storage("SST block too short".into()));
    }
    let crc_expected = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
    let payload = &raw[..raw.len() - 4];
    if crc32(payload) != crc_expected {
        return Err(AsuraError::Storage("SST data block CRC mismatch".into()));
    }
    let num_restarts =
        u32::from_le_bytes(payload[payload.len() - 4..].try_into().unwrap()) as usize;
    let data_end = payload
        .len()
        .checked_sub(4 + num_restarts * 4)
        .ok_or_else(|| AsuraError::Storage("invalid SST restart metadata".into()))?;
    let data = &payload[..data_end];

    let mut pos = 0usize;
    let mut prev_key: Vec<u8> = Vec::new();
    let mut out = Vec::new();
    while pos < data.len() {
        if pos + 9 > data.len() {
            return Err(AsuraError::Storage("truncated SST entry header".into()));
        }
        let shared = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        let unshared = u16::from_le_bytes(data[pos + 2..pos + 4].try_into().unwrap()) as usize;
        let present = data[pos + 4] != 0;
        let val_len = u32::from_le_bytes(data[pos + 5..pos + 9].try_into().unwrap()) as usize;
        pos += 9;

        if pos + unshared + val_len > data.len() || shared > prev_key.len() {
            return Err(AsuraError::Storage("corrupt SST entry bounds".into()));
        }
        let mut full_key = Vec::with_capacity(shared + unshared);
        full_key.extend_from_slice(&prev_key[..shared]);
        full_key.extend_from_slice(&data[pos..pos + unshared]);
        pos += unshared;

        let value = if present {
            let v = data[pos..pos + val_len].to_vec();
            pos += val_len;
            Some(v)
        } else {
            None
        };

        prev_key = full_key.clone();
        out.push(SstEntry {
            mvcc_key: full_key,
            value,
        });
    }
    Ok(out)
}

#[inline]
fn crc32(data: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(data);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{CachePoolKind, FoyerCacheConfig};
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn sst_l0_bloom_and_l1_ribbon_mvcc_roundtrip() {
        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                pool_kind: CachePoolKind::OltpSieve,
                ..Default::default()
            })
            .await
            .unwrap(),
        );

        let mut entries = Vec::new();
        for i in 0..500u64 {
            let k = format!("k:{i:06}");
            entries.push(SstEntry {
                mvcc_key: MvccKey::encode(1, 0, k.as_bytes(), 100),
                value: Some(format!("v100:{i}").into_bytes()),
            });
            if i % 10 == 0 {
                entries.push(SstEntry {
                    mvcc_key: MvccKey::encode(1, 0, k.as_bytes(), 200),
                    value: None, // tombstone at ts=200
                });
            }
        }

        let path_l0 = ObjectPath::from("sst/l0_0001.sst");
        let (f0, sz0) = SstWriter::write_to_store(&store, &path_l0, &entries, SstLevel::L0)
            .await
            .unwrap();
        let path_l1 = ObjectPath::from("sst/l1_0001.sst");
        let (f1, sz1) = SstWriter::write_to_store(&store, &path_l1, &entries, SstLevel::L1)
            .await
            .unwrap();

        assert_eq!(f0.filter_kind, FilterKind::BlockedBloom);
        assert_eq!(f1.filter_kind, FilterKind::Ribbon);
        assert!(sz1 <= sz0);

        let r1 = SstReader::open(Arc::clone(&store), Arc::clone(&cache), path_l1, sz1 as u64)
            .await
            .unwrap();

        // Point read at ts=150 sees v100:0; at ts=250 sees tombstone None!
        let p0 = MvccKey::encode_prefix(1, 0, b"k:000000");
        assert_eq!(
            r1.get_mvcc(Arc::clone(&store), Arc::clone(&cache), &p0, 150)
                .await
                .unwrap(),
            Some(Some(b"v100:0".to_vec()))
        );
        assert_eq!(
            r1.get_mvcc(Arc::clone(&store), Arc::clone(&cache), &p0, 250)
                .await
                .unwrap(),
            Some(None)
        );
        // Non-existent key rejected quickly by Ribbon filter without block fetch
        let gets_before = store.metrics().snapshot().gets;
        let p_miss = MvccKey::encode_prefix(1, 0, b"k:999999");
        assert_eq!(
            r1.get_mvcc(Arc::clone(&store), Arc::clone(&cache), &p_miss, 250)
                .await
                .unwrap(),
            None
        );
        assert_eq!(store.metrics().snapshot().gets, gets_before);
    }
}
