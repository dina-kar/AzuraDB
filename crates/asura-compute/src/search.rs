use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use object_store::path::Path as ObjectPath;
use roaring::RoaringTreemap;

use asura_compact::record_batch_to_rows;
use asura_core::{
    AsuraError, ColumnType, MutationOp, MvccKey, PRIMARY_INDEX_ID, Result, Row, TableSchema,
    Timestamp, Value, VectorMetric,
};
use asura_storage::{
    CachedTantivySearcher, SpFreshIndex, exact_top_k, scan_vortex_to_batches, score_hot_bm25,
    vector_distance, distance_to_score,
};

use crate::engine::AsuraEngine;

/// Ranked search result returned from vector, BM25, or hybrid RRF search.
#[derive(Debug, Clone)]
pub struct ScoredRow {
    pub row: Row,
    pub score: f32,
    pub vector_distance: Option<f32>,
    pub bm25_score: Option<f32>,
}

/// Configuration for Hybrid RRF (Reciprocal Rank Fusion) search over Vector + BM25.
#[derive(Debug, Clone)]
pub struct HybridSearchOptions {
    pub top_k: usize,
    pub nprobe: Option<usize>,
    pub rrf_k: f32,
    pub vector_weight: f32,
    pub text_weight: f32,
    pub tau_start: Option<Timestamp>,
}

impl Default for HybridSearchOptions {
    fn default() -> Self {
        Self {
            top_k: 10,
            nprobe: None,
            rrf_k: 60.0,
            vector_weight: 1.0,
            text_weight: 1.0,
            tau_start: None,
        }
    }
}

/// Materialized hot MVCC delta snapshot pinned to `tau_start` across L0/L1 SSTs and Hot WAL tail.
#[derive(Debug, Default)]
pub struct HotDeltaSnapshot {
    /// Primary keys modified (upserted or deleted) in WAL / L0 / L1 at `ts <= tau_start`.
    pub superseded_pks: HashSet<Vec<u8>>,
    /// Currently live hot `(pk_bytes, Row)` entries visible at `tau_start`.
    pub live_rows: Vec<(Vec<u8>, Row)>,
}

/// Collects the committed hot delta branch pinned to `tau_start` (L0/L1 SSTs + Hot WAL tail).
pub async fn collect_hot_deltas(
    engine: &AsuraEngine,
    schema: &TableSchema,
    tau_start: Timestamp,
) -> Result<HotDeltaSnapshot> {
    let manifest = engine
        .manifests
        .init_or_load_tablet(engine.default_tablet_id)
        .await?;

    let mut latest_by_pk: HashMap<Vec<u8>, (Timestamp, Option<Vec<u8>>)> = HashMap::new();

    for sst in manifest.l0_ssts.iter().chain(manifest.l1_ssts.iter()) {
        if sst.min_ts > tau_start {
            continue;
        }
        let reader = engine.get_or_open_sst(&sst.path, sst.size_bytes).await?;
        let entries = reader
            .scan_all(
                Arc::clone(&engine.store),
                Arc::clone(&engine.olap_cache),
                Some(schema.table_id),
            )
            .await?;
        for e in entries {
            if let Ok(dec) = MvccKey::decode(&e.mvcc_key)
                && dec.table_id == schema.table_id
                && dec.index_id == PRIMARY_INDEX_ID
                && dec.commit_ts <= tau_start
            {
                latest_by_pk
                    .entry(dec.user_key)
                    .and_modify(|cur| {
                        if dec.commit_ts > cur.0 {
                            *cur = (dec.commit_ts, e.value.clone());
                        }
                    })
                    .or_insert((dec.commit_ts, e.value));
            }
        }
    }

    for (ts, op) in engine
        .wal
        .hot_tail()
        .scan_table_up_to(schema.table_id, tau_start)
    {
        match op {
            MutationOp::Upsert { key, row_bytes, .. } => {
                latest_by_pk
                    .entry(key)
                    .and_modify(|cur| {
                        if ts >= cur.0 {
                            *cur = (ts, Some(row_bytes.clone()));
                        }
                    })
                    .or_insert((ts, Some(row_bytes)));
            }
            MutationOp::Delete { key, .. } => {
                latest_by_pk
                    .entry(key)
                    .and_modify(|cur| {
                        if ts >= cur.0 {
                            *cur = (ts, None);
                        }
                    })
                    .or_insert((ts, None));
            }
        }
    }

    let mut snap = HotDeltaSnapshot {
        superseded_pks: HashSet::with_capacity(latest_by_pk.len()),
        live_rows: Vec::with_capacity(latest_by_pk.len()),
    };
    for (pk, (_ts, opt_bytes)) in latest_by_pk {
        snap.superseded_pks.insert(pk.clone());
        if let Some(raw) = opt_bytes {
            snap.live_rows.push((pk, Row::decode_compact(&raw)?));
        }
    }
    Ok(snap)
}

/// Resolves selected 0-based `row_id`s from a cold Vortex file while strictly skipping
/// Puffin Deletion Vector bits (`Selection::ExcludeRoaring`) and hot `superseded_pks`.
async fn resolve_vortex_rows_by_id(
    engine: &AsuraEngine,
    schema: &TableSchema,
    vx: &asura_storage::VortexFileMeta,
    dv: &RoaringTreemap,
    wanted_ids: &HashSet<u64>,
    superseded_pks: &HashSet<Vec<u8>>,
) -> Result<HashMap<u64, Row>> {
    if wanted_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let batches = scan_vortex_to_batches(
        Arc::clone(&engine.store),
        Arc::clone(&engine.olap_cache),
        &ObjectPath::from(vx.path.clone()),
        vx.size_bytes,
        schema.to_arrow_schema(),
        Some(dv),
        &engine.vortex_session,
    )
    .await?;

    let mut out = HashMap::with_capacity(wanted_ids.len());
    let mut orig_id_iter = (0..vx.row_count).filter(|id| !dv.contains(*id));
    for batch in &batches {
        let rows = record_batch_to_rows(schema, batch)?;
        for row in rows {
            let Some(orig_id) = orig_id_iter.next() else {
                break;
            };
            if wanted_ids.contains(&orig_id) {
                let pk = schema.encode_pk_from_row(&row)?;
                if !superseded_pks.contains(&pk) {
                    out.insert(orig_id, row);
                }
            }
        }
    }
    Ok(out)
}

fn resolve_vector_column(schema: &TableSchema, col_name: Option<&str>) -> Result<(usize, usize, VectorMetric)> {
    if let Some(name) = col_name {
        let idx = schema
            .column_index(name)
            .ok_or_else(|| AsuraError::Query(format!("unknown vector column {name}")))?;
        let ColumnType::Vector(dim) = schema.columns[idx].col_type else {
            return Err(AsuraError::Query(format!("column {name} is not Vector(dim)")));
        };
        let metric = schema
            .vector_index_columns
            .iter()
            .find(|(c, _)| c == name)
            .map(|(_, m)| *m)
            .unwrap_or(VectorMetric::Cosine);
        return Ok((idx, dim, metric));
    }

    if let Some((name, metric)) = schema.vector_index_columns.first()
        && let Some(idx) = schema.column_index(name)
        && let ColumnType::Vector(dim) = schema.columns[idx].col_type
    {
        return Ok((idx, dim, *metric));
    }

    for (idx, c) in schema.columns.iter().enumerate() {
        if let ColumnType::Vector(dim) = c.col_type {
            return Ok((idx, dim, VectorMetric::Cosine));
        }
    }

    Err(AsuraError::Query(format!(
        "table {} has no Vector column",
        schema.name
    )))
}

fn extract_joined_text(schema: &TableSchema, row: &Row) -> String {
    let text_cols: Vec<usize> = if !schema.text_index_columns.is_empty() {
        schema
            .text_index_columns
            .iter()
            .filter_map(|c| schema.column_index(c))
            .collect()
    } else {
        schema
            .columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.col_type == ColumnType::Utf8)
            .map(|(i, _)| i)
            .collect()
    };
    let mut parts = Vec::with_capacity(text_cols.len());
    for ci in text_cols {
        if let Some(Value::Utf8(s)) = row.values.get(ci)
            && !s.is_empty()
        {
            parts.push(s.as_str());
        }
    }
    parts.join(" ")
}

impl AsuraEngine {
    /// Zero-lag MVCC vector search combining Cold SPFresh Puffin sidecars + Vortex fallback with
    /// exact SIMD scan over Hot WAL/L0/L1 deltas, masked by Puffin Roaring DVs and DeletionIndex.
    pub async fn vector_search(
        &self,
        table_name: &str,
        col_name: Option<&str>,
        query: &[f32],
        top_k: usize,
        nprobe: Option<usize>,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<ScoredRow>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let schema = self
            .get_schema_by_name(table_name)
            .ok_or_else(|| AsuraError::InvalidArgument(format!("unknown table {table_name}")))?;
        let (vec_col_idx, dim, metric) = resolve_vector_column(&schema, col_name)?;
        if query.len() != dim {
            return Err(AsuraError::InvalidArgument(format!(
                "query vector dim {} != column dim {}",
                query.len(),
                dim
            )));
        }

        let snap_ts = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let hot = collect_hot_deltas(self, &schema, snap_ts).await?;
        let manifest = self
            .manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;

        let mut all_hits: Vec<ScoredRow> = Vec::new();
        let overfetch = hot.superseded_pks.len().min(top_k * 8);
        let cold_budget = top_k.saturating_add(overfetch);

        // 1. Cold L2 Vortex segments via SPFresh Puffin sidecar (or columnar fallback)
        for vx in &manifest.l2_vortex_files {
            if !vx.matches_table(schema.table_id) {
                continue;
            }
            let dv = self.load_vortex_dv(vx).await?;
            if let (Some(puf_path), Some((sp_off, sp_len))) =
                (&vx.puffin_path, vx.spfresh_offset_len)
            {
                let blob = self
                    .olap_cache
                    .get_or_fetch_range(
                        Arc::clone(&self.store),
                        &ObjectPath::from(puf_path.clone()),
                        sp_off,
                        sp_len,
                    )
                    .await?;
                let sp_res = SpFreshIndex::search_blob_range_read(
                    &blob,
                    query,
                    cold_budget,
                    nprobe,
                    Some(&dv),
                )?;
                let wanted: HashSet<u64> = sp_res.hits.iter().map(|h| h.row_id).collect();
                let resolved = resolve_vortex_rows_by_id(
                    self,
                    &schema,
                    vx,
                    &dv,
                    &wanted,
                    &hot.superseded_pks,
                )
                .await?;
                for hit in sp_res.hits {
                    if let Some(row) = resolved.get(&hit.row_id) {
                        all_hits.push(ScoredRow {
                            row: row.clone(),
                            score: hit.score,
                            vector_distance: Some(hit.distance),
                            bm25_score: None,
                        });
                    }
                }
            } else {
                // Fallback exact scan over unindexed cold Vortex column
                let batches = scan_vortex_to_batches(
                    Arc::clone(&self.store),
                    Arc::clone(&self.olap_cache),
                    &ObjectPath::from(vx.path.clone()),
                    vx.size_bytes,
                    schema.to_arrow_schema(),
                    Some(&dv),
                    &self.vortex_session,
                )
                .await?;
                let mut candidates: Vec<(usize, Row, &[f32])> = Vec::new();
                let mut rows_holder = Vec::new();
                for b in &batches {
                    for row in record_batch_to_rows(&schema, b)? {
                        let pk = schema.encode_pk_from_row(&row)?;
                        if hot.superseded_pks.contains(&pk) {
                            continue;
                        }
                        if matches!(row.values.get(vec_col_idx), Some(Value::Vector(_))) {
                            rows_holder.push(row);
                        }
                    }
                }
                for (idx, r) in rows_holder.iter().enumerate() {
                    if let Some(Value::Vector(v)) = r.values.get(vec_col_idx) {
                        candidates.push((idx, r.clone(), v.as_slice()));
                    }
                }
                let exact = exact_top_k(
                    candidates.iter().map(|(i, _, v)| (*i as u64, *v)),
                    query,
                    metric,
                    top_k,
                    None,
                );
                for h in exact {
                    let row = rows_holder[h.row_id as usize].clone();
                    all_hits.push(ScoredRow {
                        row,
                        score: h.score,
                        vector_distance: Some(h.distance),
                        bm25_score: None,
                    });
                }
            }
        }

        // 2. Zero-lag Hot WAL + L0/L1 Delta exact SIMD scan
        let mut hot_vec_rows: Vec<(usize, &Row, &[f32])> = Vec::new();
        for (i, (_pk, row)) in hot.live_rows.iter().enumerate() {
            if let Some(Value::Vector(v)) = row.values.get(vec_col_idx) {
                hot_vec_rows.push((i, row, v.as_slice()));
            }
        }
        let hot_hits = exact_top_k(
            hot_vec_rows.iter().map(|(i, _, v)| (*i as u64, *v)),
            query,
            metric,
            top_k,
            None,
        );
        for h in hot_hits {
            let row = hot.live_rows[h.row_id as usize].1.clone();
            let dist = match row.values.get(vec_col_idx) {
                Some(Value::Vector(v)) => vector_distance(query, v, metric),
                _ => h.distance,
            };
            all_hits.push(ScoredRow {
                row,
                score: distance_to_score(dist, metric),
                vector_distance: Some(dist),
                bm25_score: None,
            });
        }

        // Merge & sort by distance ascending (score descending)
        all_hits.sort_by(|a, b| {
            let da = a.vector_distance.unwrap_or(f32::INFINITY);
            let db = b.vector_distance.unwrap_or(f32::INFINITY);
            da.total_cmp(&db)
        });
        all_hits.truncate(top_k);
        Ok(all_hits)
    }

    /// Zero-lag MVCC BM25 full-text search combining Cold Tantivy Puffin sidecars (`TopDocs` BM25)
    /// with live Hot WAL/L0/L1 delta BM25 scoring and `DeletionIndex` anti-filtering.
    pub async fn bm25_search(
        &self,
        table_name: &str,
        query_str: &str,
        top_k: usize,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<ScoredRow>> {
        if top_k == 0 || query_str.trim().is_empty() {
            return Ok(Vec::new());
        }
        let schema = self
            .get_schema_by_name(table_name)
            .ok_or_else(|| AsuraError::InvalidArgument(format!("unknown table {table_name}")))?;

        let snap_ts = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let hot = collect_hot_deltas(self, &schema, snap_ts).await?;
        let manifest = self
            .manifests
            .init_or_load_tablet(self.default_tablet_id)
            .await?;

        let mut all_hits: Vec<ScoredRow> = Vec::new();
        let overfetch = hot.superseded_pks.len().min(top_k * 8);
        let cold_budget = top_k.saturating_add(overfetch);

        // 1. Cold L2 Vortex segments via cached Tantivy `TopDocs` BM25 sidecar
        for vx in &manifest.l2_vortex_files {
            if !vx.matches_table(schema.table_id) {
                continue;
            }
            let dv = self.load_vortex_dv(vx).await?;
            if let (Some(puf_path), Some((t_off, t_len))) =
                (&vx.puffin_path, vx.tantivy_offset_len)
            {
                let blob = self
                    .olap_cache
                    .get_or_fetch_range(
                        Arc::clone(&self.store),
                        &ObjectPath::from(puf_path.clone()),
                        t_off,
                        t_len,
                    )
                    .await?;
                let searcher = CachedTantivySearcher::open_from_blob(&blob)?;
                let bm25_hits = searcher.search_bm25(query_str, cold_budget, Some(&dv))?;
                let wanted: HashSet<u64> = bm25_hits.iter().map(|h| h.row_id).collect();
                let resolved = resolve_vortex_rows_by_id(
                    self,
                    &schema,
                    vx,
                    &dv,
                    &wanted,
                    &hot.superseded_pks,
                )
                .await?;
                for hit in bm25_hits {
                    if let Some(row) = resolved.get(&hit.row_id) {
                        all_hits.push(ScoredRow {
                            row: row.clone(),
                            score: hit.score,
                            vector_distance: None,
                            bm25_score: Some(hit.score),
                        });
                    }
                }
            } else {
                // Fallback scan + BM25 scoring when Puffin Tantivy blob is absent
                let batches = scan_vortex_to_batches(
                    Arc::clone(&self.store),
                    Arc::clone(&self.olap_cache),
                    &ObjectPath::from(vx.path.clone()),
                    vx.size_bytes,
                    schema.to_arrow_schema(),
                    Some(&dv),
                    &self.vortex_session,
                )
                .await?;
                let mut rows_texts: Vec<(Row, String)> = Vec::new();
                for b in &batches {
                    for row in record_batch_to_rows(&schema, b)? {
                        let pk = schema.encode_pk_from_row(&row)?;
                        if hot.superseded_pks.contains(&pk) {
                            continue;
                        }
                        let txt = extract_joined_text(&schema, &row);
                        rows_texts.push((row, txt));
                    }
                }
                let scored = score_hot_bm25(
                    rows_texts.iter().enumerate().map(|(i, (_, s))| (i as u64, s.as_str())),
                    query_str,
                    top_k,
                    None,
                );
                for h in scored {
                    all_hits.push(ScoredRow {
                        row: rows_texts[h.row_id as usize].0.clone(),
                        score: h.score,
                        vector_distance: None,
                        bm25_score: Some(h.score),
                    });
                }
            }
        }

        // 2. Zero-lag Hot WAL + L0/L1 BM25 scoring
        let hot_texts: Vec<(usize, String)> = hot
            .live_rows
            .iter()
            .enumerate()
            .map(|(i, (_, r))| (i, extract_joined_text(&schema, r)))
            .collect();
        let hot_scored = score_hot_bm25(
            hot_texts.iter().map(|(i, s)| (*i as u64, s.as_str())),
            query_str,
            top_k,
            None,
        );
        for h in hot_scored {
            all_hits.push(ScoredRow {
                row: hot.live_rows[h.row_id as usize].1.clone(),
                score: h.score,
                vector_distance: None,
                bm25_score: Some(h.score),
            });
        }

        all_hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        all_hits.truncate(top_k);
        Ok(all_hits)
    }

    /// Hybrid Vector + BM25 Full-Text search fused via Reciprocal Rank Fusion (RRF) on a
    /// single consistent MVCC snapshot `tau_start`.
    pub async fn hybrid_search(
        &self,
        table_name: &str,
        text_query: Option<&str>,
        vector_col: Option<&str>,
        query_vec: Option<&[f32]>,
        opts: HybridSearchOptions,
    ) -> Result<Vec<ScoredRow>> {
        if opts.top_k == 0 {
            return Ok(Vec::new());
        }
        let schema = self
            .get_schema_by_name(table_name)
            .ok_or_else(|| AsuraError::InvalidArgument(format!("unknown table {table_name}")))?;
        let snap_ts = opts
            .tau_start
            .unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let cand_k = opts.top_k.saturating_mul(4).max(32);

        let vec_fut = async {
            match query_vec {
                Some(q) => {
                    self.vector_search(table_name, vector_col, q, cand_k, opts.nprobe, Some(snap_ts))
                        .await
                }
                None => Ok(Vec::new()),
            }
        };
        let text_fut = async {
            match text_query {
                Some(t) if !t.trim().is_empty() => {
                    self.bm25_search(table_name, t, cand_k, Some(snap_ts)).await
                }
                _ => Ok(Vec::new()),
            }
        };

        let (vec_hits, text_hits) = tokio::join!(vec_fut, text_fut);
        let vec_hits = vec_hits?;
        let text_hits = text_hits?;

        let mut fused: HashMap<Vec<u8>, ScoredRow> = HashMap::new();
        for (rank, h) in vec_hits.into_iter().enumerate() {
            let pk = schema.encode_pk_from_row(&h.row)?;
            let contrib = opts.vector_weight / (opts.rrf_k + (rank as f32) + 1.0);
            fused
                .entry(pk)
                .and_modify(|cur| {
                    cur.score += contrib;
                    cur.vector_distance = h.vector_distance;
                })
                .or_insert(ScoredRow {
                    row: h.row,
                    score: contrib,
                    vector_distance: h.vector_distance,
                    bm25_score: None,
                });
        }

        for (rank, h) in text_hits.into_iter().enumerate() {
            let pk = schema.encode_pk_from_row(&h.row)?;
            let contrib = opts.text_weight / (opts.rrf_k + (rank as f32) + 1.0);
            fused
                .entry(pk)
                .and_modify(|cur| {
                    cur.score += contrib;
                    cur.bm25_score = h.bm25_score;
                })
                .or_insert(ScoredRow {
                    row: h.row,
                    score: contrib,
                    vector_distance: None,
                    bm25_score: h.bm25_score,
                });
        }

        let mut entries: Vec<(Vec<u8>, ScoredRow)> = fused.into_iter().collect();
        entries.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));
        Ok(entries
            .into_iter()
            .take(opts.top_k)
            .map(|(_, s)| s)
            .collect())
    }
}
