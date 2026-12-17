use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path as StdPath, PathBuf};

use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use tantivy::collector::{DocSetCollector, TopDocs};
use tantivy::directory::RamDirectory;
use tantivy::query::QueryParser;
use tantivy::schema::{INDEXED, STORED, Schema, TEXT, Value as TantivyValue};
use tantivy::{Directory, DocAddress, Index, IndexWriter, doc};

use asura_core::{AsuraError, Result};

use crate::object_store_ext::InstrumentedObjectStore;

const PUFFIN_MAGIC: &[u8; 4] = b"PFA1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuffinBlobMeta {
    pub blob_type: String,
    pub offset: u64,
    pub length: u64,
    pub properties: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PuffinFooter {
    pub blobs: Vec<PuffinBlobMeta>,
}

#[derive(Debug, Clone)]
pub struct PuffinBlobInput {
    pub blob_type: String,
    pub data: Vec<u8>,
    pub properties: BTreeMap<String, String>,
}

/// Writes and reads Apache Iceberg Puffin (`PFA1`) sidecar containers storing:
/// 1. `deletion-vector-v1`: 64-bit portable `RoaringTreemap` + `delete_seq`
/// 2. `tantivy-inverted-v1`: serialized deterministic Tantivy inverted text index
/// 3. `set-skip-v1`: distinct-value skipping sets per 8,192-row granule
pub struct PuffinFile;

impl PuffinFile {
    pub fn build(blobs: &[PuffinBlobInput]) -> Result<(Bytes, PuffinFooter)> {
        let mut out = Vec::new();
        out.extend_from_slice(PUFFIN_MAGIC);
        let mut metas = Vec::with_capacity(blobs.len());

        for b in blobs {
            let offset = out.len() as u64;
            out.extend_from_slice(&b.data);
            metas.push(PuffinBlobMeta {
                blob_type: b.blob_type.clone(),
                offset,
                length: b.data.len() as u64,
                properties: b.properties.clone(),
            });
        }

        let footer = PuffinFooter { blobs: metas };
        let footer_json =
            serde_json::to_vec(&footer).map_err(|e| AsuraError::Storage(e.to_string()))?;
        let footer_len = footer_json.len() as u32;
        out.extend_from_slice(&footer_json);
        out.extend_from_slice(&footer_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(PUFFIN_MAGIC);

        Ok((Bytes::from(out), footer))
    }

    pub fn parse_footer(file_bytes: &[u8]) -> Result<PuffinFooter> {
        if file_bytes.len() < 16 || &file_bytes[..4] != PUFFIN_MAGIC {
            return Err(AsuraError::Storage("invalid puffin header magic".into()));
        }
        let end = file_bytes.len();
        if &file_bytes[end - 4..end] != PUFFIN_MAGIC {
            return Err(AsuraError::Storage("invalid puffin footer magic".into()));
        }
        let footer_len =
            u32::from_le_bytes(file_bytes[end - 12..end - 8].try_into().unwrap()) as usize;
        let footer_start = end
            .checked_sub(12 + footer_len)
            .ok_or_else(|| AsuraError::Storage("invalid puffin footer len".into()))?;
        serde_json::from_slice(&file_bytes[footer_start..end - 12])
            .map_err(|e| AsuraError::Storage(e.to_string()))
    }

    pub async fn write_to_store(
        store: &InstrumentedObjectStore,
        path: &ObjectPath,
        blobs: &[PuffinBlobInput],
    ) -> Result<(PuffinFooter, usize)> {
        let (bytes, footer) = Self::build(blobs)?;
        let len = bytes.len();
        store.put_if_absent(path, bytes, "puffin-write").await?;
        Ok((footer, len))
    }
}

/// Iceberg v3 `deletion-vector-v1` serialized with portable 64-bit RoaringTreemap.
#[derive(Debug, Clone)]
pub struct DeletionVectorBlob {
    pub delete_seq: u64,
    pub deleted_rows: RoaringTreemap,
}

impl DeletionVectorBlob {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.delete_seq.to_le_bytes());
        self.deleted_rows
            .serialize_into(&mut out)
            .map_err(|e| AsuraError::Storage(format!("roaring serialize: {e}")))?;
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(AsuraError::Storage("dv blob too short".into()));
        }
        let delete_seq = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let deleted_rows = RoaringTreemap::deserialize_from(Cursor::new(&bytes[8..]))
            .map_err(|e| AsuraError::Storage(format!("roaring deserialize: {e}")))?;
        Ok(Self {
            delete_seq,
            deleted_rows,
        })
    }

    pub fn to_puffin_input(&self) -> Result<PuffinBlobInput> {
        let mut properties = BTreeMap::new();
        properties.insert("delete-seq".into(), self.delete_seq.to_string());
        properties.insert("cardinality".into(), self.deleted_rows.len().to_string());
        Ok(PuffinBlobInput {
            blob_type: "deletion-vector-v1".into(),
            data: self.encode()?,
            properties,
        })
    }
}

/// Deterministic Tantivy inverted text index serialized inside Puffin (`tantivy-inverted-v1`).
/// Replaces deprecated ClickHouse `tokenbf_v1` / `ngrambf_v1` probabilistic Bloom filters.
#[derive(Debug, Serialize, Deserialize)]
struct SerializedTantivyDir {
    files: Vec<(String, Vec<u8>)>,
}

#[derive(Clone, Default)]
struct ArcCaptureDirectory {
    files: std::sync::Arc<parking_lot::Mutex<Vec<(String, Vec<u8>)>>>,
}

impl std::fmt::Debug for ArcCaptureDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArcCaptureDirectory")
    }
}

impl tantivy::Directory for ArcCaptureDirectory {
    fn get_file_handle(
        &self,
        path: &StdPath,
    ) -> std::result::Result<std::sync::Arc<dyn tantivy::directory::FileHandle>, tantivy::directory::error::OpenReadError> {
        Err(tantivy::directory::error::OpenReadError::FileDoesNotExist(
            path.to_path_buf(),
        ))
    }

    fn delete(
        &self,
        _path: &StdPath,
    ) -> std::result::Result<(), tantivy::directory::error::DeleteError> {
        Ok(())
    }

    fn exists(
        &self,
        _path: &StdPath,
    ) -> std::result::Result<bool, tantivy::directory::error::OpenReadError> {
        Ok(false)
    }

    fn open_write(
        &self,
        path: &StdPath,
    ) -> std::result::Result<tantivy::directory::WritePtr, tantivy::directory::error::OpenWriteError> {
        struct CapWriter {
            name: String,
            buf: Vec<u8>,
            target: std::sync::Arc<parking_lot::Mutex<Vec<(String, Vec<u8>)>>>,
        }
        impl std::io::Write for CapWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl tantivy::directory::TerminatingWrite for CapWriter {
            fn terminate_ref(&mut self, _: tantivy::directory::AntiCallToken) -> std::io::Result<()> {
                self.target
                    .lock()
                    .push((self.name.clone(), std::mem::take(&mut self.buf)));
                Ok(())
            }
        }
        let writer = CapWriter {
            name: path.to_string_lossy().into_owned(),
            buf: Vec::new(),
            target: std::sync::Arc::clone(&self.files),
        };
        Ok(std::io::BufWriter::new(Box::new(writer)))
    }

    fn atomic_read(
        &self,
        path: &StdPath,
    ) -> std::result::Result<Vec<u8>, tantivy::directory::error::OpenReadError> {
        Err(tantivy::directory::error::OpenReadError::FileDoesNotExist(
            path.to_path_buf(),
        ))
    }

    fn atomic_write(&self, path: &StdPath, data: &[u8]) -> std::io::Result<()> {
        self.files
            .lock()
            .push((path.to_string_lossy().into_owned(), data.to_vec()));
        Ok(())
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        Ok(())
    }

    fn watch(
        &self,
        _watch_callback: tantivy::directory::WatchCallback,
    ) -> tantivy::Result<tantivy::directory::WatchHandle> {
        Ok(tantivy::directory::WatchHandle::empty())
    }
}

/// Scored BM25 full-text hit produced by Tantivy `TopDocs` or hot WAL delta scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25Hit {
    pub row_id: u64,
    pub score: f32,
}

pub struct CachedTantivySearcher {
    index: Index,
    reader: tantivy::IndexReader,
    row_id_f: tantivy::schema::Field,
    body_f: tantivy::schema::Field,
}

impl CachedTantivySearcher {
    pub fn open_from_blob(blob_bytes: &[u8]) -> Result<Self> {
        let dir_data: SerializedTantivyDir = bincode::deserialize(blob_bytes)
            .map_err(|e| AsuraError::Storage(format!("deserialize tantivy: {e}")))?;
        let ram = RamDirectory::create();
        for (name, content) in dir_data.files {
            let p = PathBuf::from(name);
            ram.atomic_write(&p, &content)
                .map_err(|e| AsuraError::Storage(format!("restore tantivy file: {e}")))?;
        }
        let index =
            Index::open(ram).map_err(|e| AsuraError::Storage(format!("open tantivy: {e}")))?;
        let reader = index
            .reader()
            .map_err(|e| AsuraError::Storage(format!("tantivy reader: {e}")))?;
        let schema = index.schema();
        let row_id_f = schema
            .get_field("row_id")
            .map_err(|e| AsuraError::Storage(format!("tantivy field row_id: {e}")))?;
        let body_f = schema
            .get_field("body")
            .map_err(|e| AsuraError::Storage(format!("tantivy field body: {e}")))?;
        Ok(Self {
            index,
            reader,
            row_id_f,
            body_f,
        })
    }

    pub fn search_row_ids(&self, query_str: &str) -> Result<RoaringTreemap> {
        let searcher = self.reader.searcher();
        let parser = QueryParser::for_index(&self.index, vec![self.body_f]);
        let query = parser
            .parse_query(query_str)
            .map_err(|e| AsuraError::Query(format!("tantivy query parse: {e}")))?;
        let doc_addrs: HashSet<DocAddress> = searcher
            .search(&query, &DocSetCollector)
            .map_err(|e| AsuraError::Query(format!("tantivy search: {e}")))?;

        let mut matching = RoaringTreemap::new();
        for addr in doc_addrs {
            let retrieved: tantivy::TantivyDocument = searcher
                .doc(addr)
                .map_err(|e| AsuraError::Storage(format!("tantivy doc: {e}")))?;
            if let Some(val) = retrieved.get_first(self.row_id_f)
                && let Some(id) = val.as_u64()
            {
                matching.insert(id);
            }
        }
        Ok(matching)
    }

    /// Ranked BM25 search via Tantivy `TopDocs`, masking out deleted row IDs using the
    /// Puffin `RoaringTreemap` Deletion Vector without rewriting segments.
    pub fn search_bm25(
        &self,
        query_str: &str,
        top_k: usize,
        deleted: Option<&RoaringTreemap>,
    ) -> Result<Vec<Bm25Hit>> {
        if top_k == 0 || query_str.trim().is_empty() {
            return Ok(Vec::new());
        }
        let searcher = self.reader.searcher();
        let parser = QueryParser::for_index(&self.index, vec![self.body_f]);
        let (query, _errs) = parser.parse_query_lenient(query_str);

        let initial_limit = top_k.saturating_mul(4).max(top_k + 32);
        let top_docs = searcher
            .search(&query, &TopDocs::with_limit(initial_limit).order_by_score())
            .map_err(|e| AsuraError::Query(format!("tantivy bm25 search: {e}")))?;

        let collect_live = |raw: Vec<(f32, DocAddress)>| -> Result<Vec<Bm25Hit>> {
            let mut hits = Vec::with_capacity(top_k);
            for (score, addr) in raw {
                let retrieved: tantivy::TantivyDocument = searcher
                    .doc(addr)
                    .map_err(|e| AsuraError::Storage(format!("tantivy doc: {e}")))?;
                if let Some(val) = retrieved.get_first(self.row_id_f)
                    && let Some(id) = val.as_u64()
                {
                    if deleted.is_some_and(|dv| dv.contains(id)) {
                        continue;
                    }
                    hits.push(Bm25Hit { row_id: id, score });
                    if hits.len() >= top_k {
                        break;
                    }
                }
            }
            Ok(hits)
        };

        let raw_len = top_docs.len();
        let mut hits = collect_live(top_docs)?;
        if hits.len() < top_k && raw_len == initial_limit {
            let total_docs = (searcher.num_docs() as usize).max(initial_limit);
            if total_docs > initial_limit {
                let all_docs = searcher
                    .search(&query, &TopDocs::with_limit(total_docs).order_by_score())
                    .map_err(|e| AsuraError::Query(format!("tantivy bm25 fallback: {e}")))?;
                hits = collect_live(all_docs)?;
            }
        }
        Ok(hits)
    }
}

pub struct TantivySidecarIndex;

impl TantivySidecarIndex {
    /// Builds a deterministic Tantivy inverted index over `(row_id: u64, text: &str)` documents
    /// and serializes all segments into a single Puffin blob.
    pub fn build_blob<'a>(docs: impl Iterator<Item = (u64, &'a str)>) -> Result<PuffinBlobInput> {
        let mut schema_builder = Schema::builder();
        let row_id_f = schema_builder.add_u64_field("row_id", INDEXED | STORED);
        let body_f = schema_builder.add_text_field("body", TEXT);
        let schema = schema_builder.build();

        let ram = RamDirectory::create();
        let index = Index::open_or_create(ram.clone(), schema)
            .map_err(|e| AsuraError::Storage(format!("tantivy create: {e}")))?;
        let mut writer: IndexWriter = index
            .writer_with_num_threads(1, 15_000_000)
            .map_err(|e| AsuraError::Storage(format!("tantivy writer: {e}")))?;

        let mut doc_count = 0usize;
        for (row_id, text) in docs {
            writer
                .add_document(doc!(row_id_f => row_id, body_f => text))
                .map_err(|e| AsuraError::Storage(format!("tantivy add_doc: {e}")))?;
            doc_count += 1;
        }
        writer
            .commit()
            .map_err(|e| AsuraError::Storage(format!("tantivy commit: {e}")))?;
        drop(writer);

        let capture = ArcCaptureDirectory::default();
        ram.persist(&capture)
            .map_err(|e| AsuraError::Storage(format!("tantivy persist: {e}")))?;
        let files = std::mem::take(&mut *capture.files.lock());
        let packed = bincode::serialize(&SerializedTantivyDir { files })
            .map_err(|e| AsuraError::Storage(format!("serialize tantivy: {e}")))?;

        let mut properties = BTreeMap::new();
        properties.insert("docs".into(), doc_count.to_string());
        Ok(PuffinBlobInput {
            blob_type: "tantivy-inverted-v1".into(),
            data: packed,
            properties,
        })
    }

    /// Loads serialized Tantivy segments from a Puffin blob and returns matching row IDs
    /// for a deterministic full-text query (with zero false positives).
    pub fn search_row_ids(blob_bytes: &[u8], query_str: &str) -> Result<RoaringTreemap> {
        CachedTantivySearcher::open_from_blob(blob_bytes)?.search_row_ids(query_str)
    }

    pub fn search_bm25(
        blob_bytes: &[u8],
        query_str: &str,
        top_k: usize,
        deleted: Option<&RoaringTreemap>,
    ) -> Result<Vec<Bm25Hit>> {
        CachedTantivySearcher::open_from_blob(blob_bytes)?.search_bm25(query_str, top_k, deleted)
    }
}

/// Tokenizes text using ASCII alphanumeric boundaries into lowercase terms (compatible with
/// Tantivy's default tokenizer for zero-lag hot WAL/L0 delta BM25 scoring).
pub fn tokenize_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            terms.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        terms.push(cur);
    }
    terms
}

/// Okapi BM25 (`k1 = 1.2`, `b = 0.75`) scorer over unindexed hot WAL/L0/L1 rows so recently
/// committed writes participate cleanly in full-text ranking without background indexing lag.
pub fn score_hot_bm25<'a>(
    docs: impl Iterator<Item = (u64, &'a str)>,
    query_str: &str,
    top_k: usize,
    deleted: Option<&RoaringTreemap>,
) -> Vec<Bm25Hit> {
    if top_k == 0 {
        return Vec::new();
    }
    let query_terms = tokenize_terms(query_str);
    if query_terms.is_empty() {
        return Vec::new();
    }
    let unique_q: Vec<String> = {
        let mut seen = HashSet::new();
        query_terms
            .into_iter()
            .filter(|t| seen.insert(t.clone()))
            .collect()
    };

    let mut parsed_docs: Vec<(u64, usize, HashMap<String, usize>)> = Vec::new();
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut total_len = 0usize;

    for (row_id, text) in docs {
        if deleted.is_some_and(|dv| dv.contains(row_id)) {
            continue;
        }
        let tokens = tokenize_terms(text);
        let doc_len = tokens.len();
        total_len += doc_len;
        let mut tf: HashMap<String, usize> = HashMap::new();
        for tok in tokens {
            if unique_q.iter().any(|q| q == &tok) {
                *tf.entry(tok).or_insert(0) += 1;
            }
        }
        if !tf.is_empty() {
            for k in tf.keys() {
                *df.entry(k.clone()).or_insert(0) += 1;
            }
            parsed_docs.push((row_id, doc_len, tf));
        }
    }

    if parsed_docs.is_empty() {
        return Vec::new();
    }
    let n_docs = parsed_docs.len() as f64;
    let avg_dl = (total_len as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;

    let mut hits: Vec<Bm25Hit> = parsed_docs
        .into_iter()
        .map(|(row_id, doc_len, tf)| {
            let mut score = 0.0f64;
            for q in &unique_q {
                let Some(&term_tf) = tf.get(q) else {
                    continue;
                };
                let term_df = *df.get(q).unwrap_or(&1) as f64;
                // Tantivy BM25-style positive IDF smoothing: ln(1 + (N - df + 0.5)/(df + 0.5))
                let idf = (1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5)).ln();
                let tf_f = term_tf as f64;
                let norm = k1 * (1.0 - b + b * (doc_len as f64 / avg_dl));
                score += idf * (tf_f * (k1 + 1.0)) / (tf_f + norm);
            }
            Bm25Hit {
                row_id,
                score: score as f32,
            }
        })
        .filter(|h| h.score > 0.0)
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.row_id.cmp(&b.row_id))
    });
    hits.truncate(top_k);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn puffin_roaring_dv_and_tantivy_roundtrip() {
        let mut dv = RoaringTreemap::new();
        dv.insert(3);
        dv.insert(42);
        dv.insert(1024);
        let dv_blob = DeletionVectorBlob {
            delete_seq: 7,
            deleted_rows: dv.clone(),
        };

        let docs = [
            (0u64, "error timeout connecting to object storage S3"),
            (1u64, "healthy commit via consolidated wal aggregator"),
            (2u64, "compaction finished vortex pivot without error"),
        ];
        let tantivy_input = TantivySidecarIndex::build_blob(docs.into_iter()).unwrap();
        let dv_input = dv_blob.to_puffin_input().unwrap();

        let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
        let path = ObjectPath::from("puffin/test.puffin");
        let (footer, _) = PuffinFile::write_to_store(&store, &path, &[dv_input, tantivy_input])
            .await
            .unwrap();
        assert_eq!(footer.blobs.len(), 2);

        let (raw, _) = store.get_bytes(&path).await.unwrap();
        let parsed = PuffinFile::parse_footer(&raw).unwrap();
        let dv_meta = &parsed.blobs[0];
        let decoded_dv = DeletionVectorBlob::decode(
            &raw[dv_meta.offset as usize..(dv_meta.offset + dv_meta.length) as usize],
        )
        .unwrap();
        assert_eq!(decoded_dv.delete_seq, 7);
        assert_eq!(decoded_dv.deleted_rows, dv);

        let tv_meta = &parsed.blobs[1];
        let hits = TantivySidecarIndex::search_row_ids(
            &raw[tv_meta.offset as usize..(tv_meta.offset + tv_meta.length) as usize],
            "vortex AND compaction",
        )
        .unwrap();
        assert_eq!(hits.iter().collect::<Vec<_>>(), vec![2]);

        let mut del_bm25 = RoaringTreemap::new();
        del_bm25.insert(0);
        let bm25 = TantivySidecarIndex::search_bm25(
            &raw[tv_meta.offset as usize..(tv_meta.offset + tv_meta.length) as usize],
            "error vortex",
            10,
            Some(&del_bm25),
        )
        .unwrap();
        assert_eq!(bm25.len(), 1);
        assert_eq!(bm25[0].row_id, 2);
        assert!(bm25[0].score > 0.0);

        let hot = score_hot_bm25(
            [(10, "vortex fast compaction"), (11, "compaction")].into_iter(),
            "vortex compaction",
            5,
            None,
        );
        assert_eq!(hot[0].row_id, 10);
    }
}
