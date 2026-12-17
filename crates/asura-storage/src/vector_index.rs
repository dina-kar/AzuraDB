use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};

use asura_core::{AsuraError, Result, VectorMetric};

use crate::puffin::PuffinBlobInput;

/// Magic header for serialized SPFresh vector index Puffin blobs (`spfresh-vector-v1`).
const SPFRESH_MAGIC: &[u8; 4] = b"SPF1";

/// Deterministic PRNG (SplitMix64) for reproducible k-means seeding and HNSW level generation.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

/// Ranked result item returned from any vector index or exact SIMD scan.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorHit {
    pub row_id: u64,
    /// Metric-specific distance where smaller is always closer/better.
    pub distance: f32,
    /// Monotonic higher-is-better score (used for SQL projections & RRF fusion).
    pub score: f32,
}

/// Telemetry from a vector search invocation, capturing candidate work and cold object-store RTT/bytes.
#[derive(Debug, Clone, Default)]
pub struct VectorSearchResult {
    pub hits: Vec<VectorHit>,
    pub distance_evals: usize,
    pub probed_lists: usize,
    pub remote_gets: usize,
    pub remote_bytes: usize,
}

/// Statistics produced by incremental SPFresh LIRE split/merge operations.
#[derive(Debug, Clone, Default)]
pub struct SpFreshMutationStats {
    pub inserted: usize,
    pub splits: usize,
    pub merges: usize,
    pub reassigned_vectors: usize,
}

/// Internal min/max-heap helper wrapper ordered by total_cmp.
#[derive(Debug, Clone, Copy)]
struct ScoredId {
    dist: f32,
    id: usize,
}

impl PartialEq for ScoredId {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for ScoredId {}

impl Ord for ScoredId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.total_cmp(&other.dist).then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for ScoredId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum
}

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot_product(v, v).sqrt()
}

/// Normalizes a vector in-place (for Cosine similarity / spherical k-means).
pub fn normalize_in_place(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn normalized_copy(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    normalize_in_place(&mut out);
    out
}

/// Metric distance where lower is strictly better/closer.
#[inline]
pub fn vector_distance(a: &[f32], b: &[f32], metric: VectorMetric) -> f32 {
    match metric {
        VectorMetric::L2 => l2_squared(a, b),
        VectorMetric::Dot => -dot_product(a, b),
        VectorMetric::Cosine => {
            let na = dot_product(a, a);
            let nb = dot_product(b, b);
            let denom = (na * nb).sqrt();
            if denom <= 1e-12 {
                1.0
            } else {
                (1.0 - dot_product(a, b) / denom).clamp(0.0, 2.0)
            }
        }
    }
}

/// Maps internal lower-is-better distance into monotonic higher-is-better relevance score.
#[inline]
pub fn distance_to_score(distance: f32, metric: VectorMetric) -> f32 {
    match metric {
        VectorMetric::Cosine => 1.0 - distance,
        VectorMetric::Dot => -distance,
        VectorMetric::L2 => 1.0 / (1.0 + distance.max(0.0)),
    }
}

/// Exact linear scan over `(row_id, vector)` candidates (used for hot WAL/L0 deltas and ground truth).
pub fn exact_top_k<'a>(
    items: impl Iterator<Item = (u64, &'a [f32])>,
    query: &[f32],
    metric: VectorMetric,
    top_k: usize,
    deleted: Option<&RoaringTreemap>,
) -> Vec<VectorHit> {
    if top_k == 0 {
        return Vec::new();
    }
    let mut heap: BinaryHeap<ExactCandidate> = BinaryHeap::with_capacity(top_k + 1);
    for (row_id, vec) in items {
        if deleted.is_some_and(|dv| dv.contains(row_id)) {
            continue;
        }
        let dist = vector_distance(query, vec, metric);
        heap.push(ExactCandidate { row_id, dist });
        if heap.len() > top_k {
            heap.pop();
        }
    }
    let mut out: Vec<VectorHit> = heap
        .into_iter()
        .map(|c| VectorHit {
            row_id: c.row_id,
            distance: c.dist,
            score: distance_to_score(c.dist, metric),
        })
        .collect();
    out.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.row_id.cmp(&b.row_id))
    });
    out
}

#[derive(Debug, Clone, Copy)]
struct ExactCandidate {
    row_id: u64,
    dist: f32,
}

impl PartialEq for ExactCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.row_id == other.row_id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for ExactCandidate {}
impl Ord for ExactCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.row_id.cmp(&other.row_id))
    }
}
impl PartialOrd for ExactCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Scalar Quantizer (SQ8) compressing each f32 component into 1 byte (~4x footprint reduction)
/// with fast Asymmetric Distance Computation (ADC) lookup tables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sq8Quantizer {
    pub dim: usize,
    pub mins: Vec<f32>,
    pub scales: Vec<f32>,
}

impl Sq8Quantizer {
    pub fn fit(dim: usize, vectors: &[&[f32]]) -> Self {
        if dim == 0 || vectors.is_empty() {
            return Self {
                dim,
                mins: vec![-1.0; dim],
                scales: vec![2.0 / 255.0; dim],
            };
        }
        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];
        for v in vectors {
            for d in 0..dim.min(v.len()) {
                let x = v[d];
                if x < mins[d] {
                    mins[d] = x;
                }
                if x > maxs[d] {
                    maxs[d] = x;
                }
            }
        }
        let mut scales = vec![1.0 / 255.0; dim];
        for d in 0..dim {
            if !mins[d].is_finite() || !maxs[d].is_finite() {
                mins[d] = -1.0;
                maxs[d] = 1.0;
            }
            let span = (maxs[d] - mins[d]).max(1e-6);
            scales[d] = span / 255.0;
        }
        Self { dim, mins, scales }
    }

    pub fn unit_default(dim: usize) -> Self {
        Self {
            dim,
            mins: vec![-1.0; dim],
            scales: vec![2.0 / 255.0; dim],
        }
    }

    pub fn encode(&self, vec: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.dim);
        for d in 0..self.dim {
            let v = vec.get(d).copied().unwrap_or(0.0);
            let q = ((v - self.mins[d]) / self.scales[d]).round().clamp(0.0, 255.0) as u8;
            out.push(q);
        }
        out
    }

    pub fn decode(&self, code: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.dim);
        for d in 0..self.dim {
            let c = code.get(d).copied().unwrap_or(0) as f32;
            out.push(self.mins[d] + c * self.scales[d]);
        }
        out
    }

    /// Precomputes a `[dim * 256]` lookup table for O(dim) table-lookup asymmetric distance.
    pub fn build_adc_table(&self, query: &[f32], metric: VectorMetric) -> Vec<f32> {
        let q = match metric {
            VectorMetric::Cosine => normalized_copy(query),
            _ => query.to_vec(),
        };
        let mut lut = Vec::with_capacity(self.dim * 256);
        for d in 0..self.dim {
            let qd = q.get(d).copied().unwrap_or(0.0);
            let base = self.mins[d];
            let step = self.scales[d];
            for b in 0..256 {
                let x = base + (b as f32) * step;
                let term = match metric {
                    VectorMetric::L2 => {
                        let diff = qd - x;
                        diff * diff
                    }
                    VectorMetric::Cosine | VectorMetric::Dot => -qd * x,
                };
                lut.push(term);
            }
        }
        lut
    }

    #[inline]
    pub fn adc_distance(&self, lut: &[f32], code: &[u8]) -> f32 {
        let mut acc = 0.0f32;
        for d in 0..self.dim.min(code.len()) {
            acc += lut[d * 256 + code[d] as usize];
        }
        acc
    }
}

/// Configuration for SPFresh LIRE-balanced disk/object-store vector index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpFreshConfig {
    pub metric: VectorMetric,
    pub target_posting_size: usize,
    pub max_posting_size: usize,
    pub min_posting_size: usize,
    pub nprobe: usize,
    pub rerank_factor: usize,
    /// If true, keep raw fp32 alongside SQ8 inside posting lists; if false, store SQ8 only and rely
    /// on Vortex column fetch (or SQ8 estimate) to keep index blobs ~4x smaller.
    pub store_raw_in_blob: bool,
}

impl Default for SpFreshConfig {
    fn default() -> Self {
        Self {
            metric: VectorMetric::Cosine,
            target_posting_size: 48,
            max_posting_size: 96,
            min_posting_size: 12,
            nprobe: 6,
            rerank_factor: 4,
            store_raw_in_blob: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpFreshEntry {
    pub row_id: u64,
    pub sq8: Vec<u8>,
    pub raw_fp32: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpFreshPostingList {
    pub centroid_id: u32,
    pub centroid: Vec<f32>,
    pub entries: Vec<SpFreshEntry>,
}

/// Serialized header of `spfresh-vector-v1` allowing 1-GET centroid load + targeted byte-range
/// GETs for ONLY the probed posting lists on cold object storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpFreshBlobHeader {
    pub dim: usize,
    pub config: SpFreshConfig,
    pub quantizer: Sq8Quantizer,
    /// `(centroid_id, centroid_vec, posting_offset_from_blob_start, posting_byte_len)`
    pub centroids: Vec<(u32, Vec<f32>, u64, u64)>,
}

/// Object-storage-native SPFresh index using centroid routing + SQ8 compressed posting lists +
/// LIRE local split/merge rebalancing + optional fp32 exact rerank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpFreshIndex {
    pub dim: usize,
    pub config: SpFreshConfig,
    pub quantizer: Sq8Quantizer,
    pub postings: Vec<SpFreshPostingList>,
    next_centroid_id: u32,
}

impl SpFreshIndex {
    pub fn new(dim: usize, config: SpFreshConfig, quantizer: Sq8Quantizer) -> Self {
        Self {
            dim,
            config,
            quantizer,
            postings: Vec::new(),
            next_centroid_id: 1,
        }
    }

    pub fn build<'a>(
        dim: usize,
        items: impl Iterator<Item = (u64, &'a [f32])>,
        config: SpFreshConfig,
    ) -> Self {
        let collected: Vec<(u64, Vec<f32>)> = items
            .map(|(id, v)| {
                let mut vec = v[..dim.min(v.len())].to_vec();
                if vec.len() < dim {
                    vec.resize(dim, 0.0);
                }
                if config.metric == VectorMetric::Cosine {
                    normalize_in_place(&mut vec);
                }
                (id, vec)
            })
            .collect();

        let refs: Vec<&[f32]> = collected.iter().map(|(_, v)| v.as_slice()).collect();
        let quantizer = if refs.is_empty() {
            Sq8Quantizer::unit_default(dim)
        } else {
            Sq8Quantizer::fit(dim, &refs)
        };

        if collected.is_empty() {
            return Self::new(dim, config, quantizer);
        }

        let target = config.target_posting_size.max(4);
        let k = (collected.len().div_ceil(target)).max(1);
        let centroids = kmeans_cluster(dim, &refs, k, config.metric, 12, 42);

        let mut postings: Vec<SpFreshPostingList> = centroids
            .into_iter()
            .enumerate()
            .map(|(idx, centroid)| SpFreshPostingList {
                centroid_id: (idx as u32) + 1,
                centroid,
                entries: Vec::new(),
            })
            .collect();
        let next_id = (postings.len() as u32) + 1;

        for (row_id, vec) in &collected {
            let cid = nearest_centroid_idx(&postings, vec, config.metric);
            let sq8 = quantizer.encode(vec);
            postings[cid].entries.push(SpFreshEntry {
                row_id: *row_id,
                sq8,
                raw_fp32: config.store_raw_in_blob.then(|| vec.clone()),
            });
        }
        postings.retain(|p| !p.entries.is_empty());

        let mut idx = Self {
            dim,
            config,
            quantizer,
            postings,
            next_centroid_id: next_id,
        };
        // Enforce LIRE split invariant on any oversized initial partition
        let mut p_idx = 0;
        while p_idx < idx.postings.len() {
            if idx.postings[p_idx].entries.len() > idx.config.max_posting_size {
                let _ = idx.split_posting(p_idx);
            } else {
                p_idx += 1;
            }
        }
        idx
    }

    pub fn num_vectors(&self) -> usize {
        self.postings.iter().map(|p| p.entries.len()).sum()
    }

    pub fn posting_sizes(&self) -> (usize, usize, f64) {
        if self.postings.is_empty() {
            return (0, 0, 0.0);
        }
        let mut min_l = usize::MAX;
        let mut max_l = 0usize;
        let mut total = 0usize;
        for p in &self.postings {
            let l = p.entries.len();
            min_l = min_l.min(l);
            max_l = max_l.max(l);
            total += l;
        }
        (min_l, max_l, total as f64 / self.postings.len() as f64)
    }

    /// Incrementally inserts a single vector using LIRE local split + neighbor boundary
    /// reassignment, keeping posting list sizes tightly bounded without global re-clustering.
    pub fn insert_incremental(&mut self, row_id: u64, raw_vec: &[f32]) -> SpFreshMutationStats {
        let mut stats = SpFreshMutationStats {
            inserted: 1,
            ..Default::default()
        };
        let mut vec = raw_vec[..self.dim.min(raw_vec.len())].to_vec();
        if vec.len() < self.dim {
            vec.resize(self.dim, 0.0);
        }
        if self.config.metric == VectorMetric::Cosine {
            normalize_in_place(&mut vec);
        }
        if self.postings.is_empty() {
            let cid = self.next_centroid_id;
            self.next_centroid_id += 1;
            let sq8 = self.quantizer.encode(&vec);
            self.postings.push(SpFreshPostingList {
                centroid_id: cid,
                centroid: vec.clone(),
                entries: vec![SpFreshEntry {
                    row_id,
                    sq8,
                    raw_fp32: self.config.store_raw_in_blob.then_some(vec),
                }],
            });
            return stats;
        }
        let p_idx = nearest_centroid_idx(&self.postings, &vec, self.config.metric);
        let sq8 = self.quantizer.encode(&vec);
        self.postings[p_idx].entries.push(SpFreshEntry {
            row_id,
            sq8,
            raw_fp32: self.config.store_raw_in_blob.then_some(vec),
        });
        if self.postings[p_idx].entries.len() > self.config.max_posting_size {
            let (splits, reassigned) = self.split_posting(p_idx);
            stats.splits += splits;
            stats.reassigned_vectors += reassigned;
        }
        stats
    }

    /// Purges tombstoned row IDs from posting lists and merges under-filled posting lists
    /// into nearby sibling partitions (LIRE merge phase).
    pub fn compact_merge_deleted(&mut self, deleted: &RoaringTreemap) -> SpFreshMutationStats {
        let mut stats = SpFreshMutationStats::default();
        for p in &mut self.postings {
            p.entries.retain(|e| !deleted.contains(e.row_id));
        }
        loop {
            if self.postings.len() <= 1 {
                break;
            }
            let Some(small_idx) = self
                .postings
                .iter()
                .position(|p| p.entries.len() < self.config.min_posting_size)
            else {
                break;
            };
            let removed = self.postings.remove(small_idx);
            stats.merges += 1;
            for entry in removed.entries {
                let decoded;
                let vec_ref: &[f32] = match &entry.raw_fp32 {
                    Some(v) => v.as_slice(),
                    None => {
                        decoded = self.quantizer.decode(&entry.sq8);
                        &decoded
                    }
                };
                let target_idx = nearest_centroid_idx(&self.postings, vec_ref, self.config.metric);
                stats.reassigned_vectors += 1;
                self.postings[target_idx].entries.push(entry);
            }
        }
        self.postings.retain(|p| !p.entries.is_empty());
        stats
    }

    /// Splits a single overloaded posting list via local 2-means and runs LIRE boundary-neighbor
    /// reassignment over the closest 4 sibling posting lists.
    fn split_posting(&mut self, p_idx: usize) -> (usize, usize) {
        if self.postings[p_idx].entries.len() < 4 {
            return (0, 0);
        }
        let old = self.postings.remove(p_idx);
        let decoded_storage: Vec<Vec<f32>> = old
            .entries
            .iter()
            .map(|e| {
                e.raw_fp32
                    .clone()
                    .unwrap_or_else(|| self.quantizer.decode(&e.sq8))
            })
            .collect();
        let refs: Vec<&[f32]> = decoded_storage.iter().map(|v| v.as_slice()).collect();
        let two_centroids = kmeans_cluster(self.dim, &refs, 2, self.config.metric, 8, old.centroid_id as u64);
        if two_centroids.len() < 2 {
            self.postings.insert(p_idx, old);
            return (0, 0);
        }

        let mut left = SpFreshPostingList {
            centroid_id: old.centroid_id,
            centroid: two_centroids[0].clone(),
            entries: Vec::new(),
        };
        let mut right = SpFreshPostingList {
            centroid_id: self.next_centroid_id,
            centroid: two_centroids[1].clone(),
            entries: Vec::new(),
        };
        self.next_centroid_id += 1;

        for (entry, vec) in old.entries.into_iter().zip(decoded_storage.iter()) {
            let dl = vector_distance(vec, &left.centroid, self.config.metric);
            let dr = vector_distance(vec, &right.centroid, self.config.metric);
            if dl <= dr {
                left.entries.push(entry);
            } else {
                right.entries.push(entry);
            }
        }
        // Guard against degenerate identical splits
        if left.entries.is_empty() || right.entries.is_empty() {
            let mut combined = left.entries;
            combined.extend(right.entries);
            let mid = combined.len() / 2;
            right.entries = combined.split_off(mid);
            left.entries = combined;
        }

        let left_centroid = left.centroid.clone();
        let right_centroid = right.centroid.clone();
        let left_pos = self.postings.len();
        self.postings.push(left);
        let right_pos = self.postings.len();
        self.postings.push(right);

        // LIRE local neighbor boundary check: only inspect up to 4 nearest sibling centroids
        let mut sibling_dists: Vec<(f32, usize)> = self
            .postings
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != left_pos && *i != right_pos)
            .map(|(i, p)| {
                (
                    vector_distance(&old.centroid, &p.centroid, self.config.metric),
                    i,
                )
            })
            .collect();
        sibling_dists.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut reassigned = 0usize;
        for (_, sib_idx) in sibling_dists.into_iter().take(4) {
            let sib_centroid = self.postings[sib_idx].centroid.clone();
            let old_entries = std::mem::take(&mut self.postings[sib_idx].entries);
            let mut keep = Vec::with_capacity(old_entries.len());
            for entry in old_entries {
                let decoded;
                let vec_ref: &[f32] = match &entry.raw_fp32 {
                    Some(v) => v.as_slice(),
                    None => {
                        decoded = self.quantizer.decode(&entry.sq8);
                        &decoded
                    }
                };
                let d_cur = vector_distance(vec_ref, &sib_centroid, self.config.metric);
                let d_l = vector_distance(vec_ref, &left_centroid, self.config.metric);
                let d_r = vector_distance(vec_ref, &right_centroid, self.config.metric);
                if d_l < d_cur && d_l <= d_r {
                    self.postings[left_pos].entries.push(entry);
                    reassigned += 1;
                } else if d_r < d_cur {
                    self.postings[right_pos].entries.push(entry);
                    reassigned += 1;
                } else {
                    keep.push(entry);
                }
            }
            self.postings[sib_idx].entries = keep;
        }
        (1, reassigned)
    }

    /// Searches the SPFresh index with SQ8 ADC scoring over `nprobe` posting lists, Roaring DV
    /// tombstone masking, and exact fp32 rerank of the top `top_k * rerank_factor` candidates.
    /// When `external_fp32_lookup` is passed, uses it if `raw_fp32` is omitted from the blob
    /// (modeling cold Vortex column point-rerank).
    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        deleted: Option<&RoaringTreemap>,
    ) -> VectorSearchResult {
        self.search_with_rerank::<fn(u64) -> Option<Vec<f32>>>(
            query,
            top_k,
            nprobe_override,
            deleted,
            None,
        )
    }

    pub fn search_with_rerank<F>(
        &self,
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        deleted: Option<&RoaringTreemap>,
        mut external_fp32: Option<F>,
    ) -> VectorSearchResult
    where
        F: FnMut(u64) -> Option<Vec<f32>>,
    {
        if top_k == 0 || self.postings.is_empty() {
            return VectorSearchResult::default();
        }
        let mut q = query[..self.dim.min(query.len())].to_vec();
        if q.len() < self.dim {
            q.resize(self.dim, 0.0);
        }
        if self.config.metric == VectorMetric::Cosine {
            normalize_in_place(&mut q);
        }

        let nprobe = nprobe_override
            .unwrap_or(self.config.nprobe)
            .clamp(1, self.postings.len());
        let mut distance_evals = 0usize;

        let mut centroid_scores: Vec<ScoredId> = self
            .postings
            .iter()
            .enumerate()
            .map(|(i, p)| {
                distance_evals += 1;
                ScoredId {
                    dist: vector_distance(&q, &p.centroid, self.config.metric),
                    id: i,
                }
            })
            .collect();
        centroid_scores.sort_unstable();
        centroid_scores.truncate(nprobe);

        let lut = self.quantizer.build_adc_table(&q, self.config.metric);
        let candidate_budget = top_k.saturating_mul(self.config.rerank_factor.max(1));
        let mut candidates: BinaryHeap<(ExactCandidate, usize, usize)> =
            BinaryHeap::with_capacity(candidate_budget + 1);

        let mut probed_bytes = 0usize;
        for ScoredId { id: p_idx, .. } in &centroid_scores {
            let posting = &self.postings[*p_idx];
            probed_bytes += posting.entries.len() * self.dim;
            for (e_idx, entry) in posting.entries.iter().enumerate() {
                if deleted.is_some_and(|dv| dv.contains(entry.row_id)) {
                    continue;
                }
                distance_evals += 1;
                let approx_dist = self.quantizer.adc_distance(&lut, &entry.sq8);
                let cand = ExactCandidate {
                    row_id: entry.row_id,
                    dist: approx_dist,
                };
                if candidates.len() < candidate_budget {
                    candidates.push((cand, *p_idx, e_idx));
                } else if let Some((worst, _, _)) = candidates.peek()
                    && approx_dist < worst.dist
                {
                    candidates.pop();
                    candidates.push((cand, *p_idx, e_idx));
                }
            }
        }

        let mut reranked: Vec<VectorHit> = Vec::with_capacity(candidates.len());
        let mut remote_gets = 1 + nprobe; // 1 centroid header read + nprobe parallel range reads
        for (cand, p_idx, e_idx) in candidates {
            let entry = &self.postings[p_idx].entries[e_idx];
            let exact_dist = if let Some(raw) = &entry.raw_fp32 {
                distance_evals += 1;
                vector_distance(&q, raw, self.config.metric)
            } else if let Some(ref mut lookup) = external_fp32
                && let Some(raw) = lookup(entry.row_id)
            {
                distance_evals += 1;
                remote_gets += 1;
                probed_bytes += self.dim * 4;
                vector_distance(&q, &raw, self.config.metric)
            } else {
                // Reconstruct approximate fp32 if Vortex rerank isn't attached
                let approx = self.quantizer.decode(&entry.sq8);
                distance_evals += 1;
                vector_distance(&q, &approx, self.config.metric)
            };
            reranked.push(VectorHit {
                row_id: cand.row_id,
                distance: exact_dist,
                score: distance_to_score(exact_dist, self.config.metric),
            });
        }

        reranked.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.row_id.cmp(&b.row_id))
        });
        reranked.truncate(top_k);

        VectorSearchResult {
            hits: reranked,
            distance_evals,
            probed_lists: nprobe,
            remote_gets,
            remote_bytes: self.postings.len() * self.dim * 4 + probed_bytes,
        }
    }

    /// Serializes `SpFreshIndex` into a `spfresh-vector-v1` Puffin blob with split
    /// header (`SpFreshBlobHeader`) + per-posting byte slices for true range-read paging.
    pub fn to_puffin_input(&self) -> Result<PuffinBlobInput> {
        let mut posting_blobs = Vec::with_capacity(self.postings.len());
        let mut serialized_postings_total = 0usize;
        for p in &self.postings {
            let bytes = bincode::serialize(p)
                .map_err(|e| AsuraError::Storage(format!("serialize spfresh posting: {e}")))?;
            serialized_postings_total += bytes.len();
            posting_blobs.push(bytes);
        }

        // First compute header length using placeholder offsets so final offsets are exact.
        let stub_centroids: Vec<(u32, Vec<f32>, u64, u64)> = self
            .postings
            .iter()
            .zip(posting_blobs.iter())
            .map(|(p, b)| (p.centroid_id, p.centroid.clone(), 0u64, b.len() as u64))
            .collect();
        let mut header = SpFreshBlobHeader {
            dim: self.dim,
            config: self.config.clone(),
            quantizer: self.quantizer.clone(),
            centroids: stub_centroids,
        };
        let stub_header_bytes = bincode::serialize(&header)
            .map_err(|e| AsuraError::Storage(format!("serialize spfresh stub header: {e}")))?;
        let base_offset = 4u64 + 4u64 + stub_header_bytes.len() as u64;
        let mut cur = base_offset;
        for (i, b) in posting_blobs.iter().enumerate() {
            header.centroids[i].2 = cur;
            cur += b.len() as u64;
        }
        let header_bytes = bincode::serialize(&header)
            .map_err(|e| AsuraError::Storage(format!("serialize spfresh header: {e}")))?;
        debug_assert_eq!(header_bytes.len(), stub_header_bytes.len());

        let mut data = Vec::with_capacity(base_offset as usize + serialized_postings_total);
        data.extend_from_slice(SPFRESH_MAGIC);
        data.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        data.extend_from_slice(&header_bytes);
        for pb in posting_blobs {
            data.extend_from_slice(&pb);
        }

        let mut properties = std::collections::BTreeMap::new();
        properties.insert("dim".into(), self.dim.to_string());
        properties.insert("postings".into(), self.postings.len().to_string());
        properties.insert("vectors".into(), self.num_vectors().to_string());

        Ok(PuffinBlobInput {
            blob_type: "spfresh-vector-v1".into(),
            data,
            properties,
        })
    }

    pub fn parse_header(blob: &[u8]) -> Result<SpFreshBlobHeader> {
        if blob.len() < 8 || &blob[0..4] != SPFRESH_MAGIC {
            return Err(AsuraError::Storage("invalid spfresh-vector-v1 magic".into()));
        }
        let header_len = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
        if blob.len() < 8 + header_len {
            return Err(AsuraError::Storage("truncated spfresh header".into()));
        }
        bincode::deserialize(&blob[8..8 + header_len])
            .map_err(|e| AsuraError::Storage(format!("decode spfresh header: {e}")))
    }

    pub fn from_blob(blob: &[u8]) -> Result<Self> {
        let header = Self::parse_header(blob)?;
        let mut postings = Vec::with_capacity(header.centroids.len());
        let mut max_cid = 0u32;
        for (cid, _, offset, len) in &header.centroids {
            let start = *offset as usize;
            let end = start + (*len as usize);
            if end > blob.len() {
                return Err(AsuraError::Storage("truncated spfresh posting range".into()));
            }
            let posting: SpFreshPostingList = bincode::deserialize(&blob[start..end])
                .map_err(|e| AsuraError::Storage(format!("decode spfresh posting {cid}: {e}")))?;
            max_cid = max_cid.max(posting.centroid_id);
            postings.push(posting);
        }
        Ok(Self {
            dim: header.dim,
            config: header.config,
            quantizer: header.quantizer,
            postings,
            next_centroid_id: max_cid + 1,
        })
    }

    /// Cold range-read query path directly over raw `spfresh-vector-v1` bytes without hydrating
    /// unprobed posting lists — models 1 header read + `nprobe` coalesced byte-range GETs.
    pub fn search_blob_range_read(
        blob: &[u8],
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        deleted: Option<&RoaringTreemap>,
    ) -> Result<VectorSearchResult> {
        let header = Self::parse_header(blob)?;
        if top_k == 0 || header.centroids.is_empty() {
            return Ok(VectorSearchResult::default());
        }
        let header_len = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
        let mut q = query[..header.dim.min(query.len())].to_vec();
        if q.len() < header.dim {
            q.resize(header.dim, 0.0);
        }
        if header.config.metric == VectorMetric::Cosine {
            normalize_in_place(&mut q);
        }
        let nprobe = nprobe_override
            .unwrap_or(header.config.nprobe)
            .clamp(1, header.centroids.len());

        let mut distance_evals = 0usize;
        let mut centroid_scores: Vec<ScoredId> = header
            .centroids
            .iter()
            .enumerate()
            .map(|(i, (_, c, _, _))| {
                distance_evals += 1;
                ScoredId {
                    dist: vector_distance(&q, c, header.config.metric),
                    id: i,
                }
            })
            .collect();
        centroid_scores.sort_unstable();
        centroid_scores.truncate(nprobe);

        #[derive(Clone)]
        struct BlobCandidate {
            cand: ExactCandidate,
            sq8: Vec<u8>,
            raw: Option<Vec<f32>>,
        }
        impl PartialEq for BlobCandidate {
            fn eq(&self, other: &Self) -> bool {
                self.cand == other.cand
            }
        }
        impl Eq for BlobCandidate {}
        impl Ord for BlobCandidate {
            fn cmp(&self, other: &Self) -> Ordering {
                self.cand.cmp(&other.cand)
            }
        }
        impl PartialOrd for BlobCandidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let lut = header.quantizer.build_adc_table(&q, header.config.metric);
        let budget = top_k.saturating_mul(header.config.rerank_factor.max(1));
        let mut candidates: BinaryHeap<BlobCandidate> = BinaryHeap::with_capacity(budget + 1);
        let mut remote_bytes = 8 + header_len;

        for ScoredId { id, .. } in &centroid_scores {
            let (_, _, off, len) = header.centroids[*id];
            let start = off as usize;
            let end = start + (len as usize);
            if end > blob.len() {
                return Err(AsuraError::Storage("truncated spfresh range slice".into()));
            }
            remote_bytes += len as usize;
            let posting: SpFreshPostingList = bincode::deserialize(&blob[start..end])
                .map_err(|e| AsuraError::Storage(format!("decode range posting: {e}")))?;
            for entry in posting.entries {
                if deleted.is_some_and(|dv| dv.contains(entry.row_id)) {
                    continue;
                }
                distance_evals += 1;
                let approx_dist = header.quantizer.adc_distance(&lut, &entry.sq8);
                let cand = ExactCandidate {
                    row_id: entry.row_id,
                    dist: approx_dist,
                };
                if candidates.len() < budget {
                    candidates.push(BlobCandidate {
                        cand,
                        sq8: entry.sq8,
                        raw: entry.raw_fp32,
                    });
                } else if let Some(worst) = candidates.peek()
                    && approx_dist < worst.cand.dist
                {
                    candidates.pop();
                    candidates.push(BlobCandidate {
                        cand,
                        sq8: entry.sq8,
                        raw: entry.raw_fp32,
                    });
                }
            }
        }

        let mut reranked: Vec<VectorHit> = candidates
            .into_iter()
            .map(|item| {
                let d = match item.raw {
                    Some(raw) => {
                        distance_evals += 1;
                        vector_distance(&q, &raw, header.config.metric)
                    }
                    None => {
                        let approx = header.quantizer.decode(&item.sq8);
                        distance_evals += 1;
                        vector_distance(&q, &approx, header.config.metric)
                    }
                };
                VectorHit {
                    row_id: item.cand.row_id,
                    distance: d,
                    score: distance_to_score(d, header.config.metric),
                }
            })
            .collect();
        reranked.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.row_id.cmp(&b.row_id))
        });
        reranked.truncate(top_k);

        Ok(VectorSearchResult {
            hits: reranked,
            distance_evals,
            probed_lists: nprobe,
            remote_gets: 1 + nprobe,
            remote_bytes,
        })
    }
}

/// Static IVF-SQ8 comparator baseline (k-means coarse centroids fixed at build time; no LIRE
/// dynamic split/merge under streaming skewed inserts).
pub struct IvfSq8Index {
    pub dim: usize,
    pub metric: VectorMetric,
    pub quantizer: Sq8Quantizer,
    pub centroids: Vec<Vec<f32>>,
    pub lists: Vec<Vec<SpFreshEntry>>,
    pub nprobe: usize,
    pub rerank_factor: usize,
}

impl IvfSq8Index {
    pub fn build<'a>(
        dim: usize,
        items: impl Iterator<Item = (u64, &'a [f32])>,
        num_centroids: usize,
        metric: VectorMetric,
        nprobe: usize,
        rerank_factor: usize,
    ) -> Self {
        let collected: Vec<(u64, Vec<f32>)> = items
            .map(|(id, v)| {
                let mut vec = v[..dim.min(v.len())].to_vec();
                if vec.len() < dim {
                    vec.resize(dim, 0.0);
                }
                if metric == VectorMetric::Cosine {
                    normalize_in_place(&mut vec);
                }
                (id, vec)
            })
            .collect();
        let refs: Vec<&[f32]> = collected.iter().map(|(_, v)| v.as_slice()).collect();
        let quantizer = Sq8Quantizer::fit(dim, &refs);
        let k = num_centroids.clamp(1, collected.len().max(1));
        let centroids = kmeans_cluster(dim, &refs, k, metric, 12, 99);
        let mut lists = vec![Vec::new(); centroids.len()];
        for (row_id, vec) in collected {
            let cid = nearest_vec_idx(&centroids, &vec, metric);
            let sq8 = quantizer.encode(&vec);
            lists[cid].push(SpFreshEntry {
                row_id,
                sq8,
                raw_fp32: Some(vec),
            });
        }
        Self {
            dim,
            metric,
            quantizer,
            centroids,
            lists,
            nprobe,
            rerank_factor,
        }
    }

    pub fn insert_static(&mut self, row_id: u64, raw_vec: &[f32]) {
        if self.centroids.is_empty() {
            return;
        }
        let mut vec = raw_vec[..self.dim.min(raw_vec.len())].to_vec();
        if vec.len() < self.dim {
            vec.resize(self.dim, 0.0);
        }
        if self.metric == VectorMetric::Cosine {
            normalize_in_place(&mut vec);
        }
        let cid = nearest_vec_idx(&self.centroids, &vec, self.metric);
        let sq8 = self.quantizer.encode(&vec);
        self.lists[cid].push(SpFreshEntry {
            row_id,
            sq8,
            raw_fp32: Some(vec),
        });
    }

    pub fn max_min_list_sizes(&self) -> (usize, usize) {
        let mut min_l = usize::MAX;
        let mut max_l = 0usize;
        for l in &self.lists {
            min_l = min_l.min(l.len());
            max_l = max_l.max(l.len());
        }
        (if min_l == usize::MAX { 0 } else { min_l }, max_l)
    }

    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        deleted: Option<&RoaringTreemap>,
    ) -> VectorSearchResult {
        if top_k == 0 || self.centroids.is_empty() {
            return VectorSearchResult::default();
        }
        let mut q = query[..self.dim.min(query.len())].to_vec();
        if q.len() < self.dim {
            q.resize(self.dim, 0.0);
        }
        if self.metric == VectorMetric::Cosine {
            normalize_in_place(&mut q);
        }
        let nprobe = nprobe_override
            .unwrap_or(self.nprobe)
            .clamp(1, self.centroids.len());
        let mut distance_evals = 0usize;
        let mut cscores: Vec<ScoredId> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| {
                distance_evals += 1;
                ScoredId {
                    dist: vector_distance(&q, c, self.metric),
                    id: i,
                }
            })
            .collect();
        cscores.sort_unstable();
        cscores.truncate(nprobe);

        let lut = self.quantizer.build_adc_table(&q, self.metric);
        let budget = top_k.saturating_mul(self.rerank_factor.max(1));
        let mut cands: BinaryHeap<(ExactCandidate, usize, usize)> = BinaryHeap::with_capacity(budget + 1);
        let mut probed_bytes = 0usize;
        for ScoredId { id: cid, .. } in &cscores {
            probed_bytes += self.lists[*cid].len() * self.dim;
            for (e_idx, e) in self.lists[*cid].iter().enumerate() {
                if deleted.is_some_and(|dv| dv.contains(e.row_id)) {
                    continue;
                }
                distance_evals += 1;
                let d = self.quantizer.adc_distance(&lut, &e.sq8);
                let cand = ExactCandidate {
                    row_id: e.row_id,
                    dist: d,
                };
                if cands.len() < budget {
                    cands.push((cand, *cid, e_idx));
                } else if let Some((w, _, _)) = cands.peek()
                    && d < w.dist
                {
                    cands.pop();
                    cands.push((cand, *cid, e_idx));
                }
            }
        }
        let mut hits: Vec<VectorHit> = cands
            .into_iter()
            .map(|(c, cid, e_idx)| {
                let d = match &self.lists[cid][e_idx].raw_fp32 {
                    Some(raw) => {
                        distance_evals += 1;
                        vector_distance(&q, raw, self.metric)
                    }
                    None => c.dist,
                };
                VectorHit {
                    row_id: c.row_id,
                    distance: d,
                    score: distance_to_score(d, self.metric),
                }
            })
            .collect();
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        hits.truncate(top_k);
        VectorSearchResult {
            hits,
            distance_evals,
            probed_lists: nprobe,
            remote_gets: 1 + nprobe,
            remote_bytes: self.centroids.len() * self.dim * 4 + probed_bytes,
        }
    }
}

/// Hierarchical Navigable Small World (HNSW) comparator baseline tracking multi-layer graph hops
/// and memory footprint for comparison against SPFresh on hot RAM vs cold object storage.
struct HnswNode {
    row_id: u64,
    vec: Vec<f32>,
    neighbors: Vec<Vec<usize>>, // neighbors[layer] -> Vec<node_idx>
}

pub struct HnswIndex {
    pub dim: usize,
    pub metric: VectorMetric,
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    nodes: Vec<HnswNode>,
    entry_point: Option<usize>,
    max_level: usize,
    level_mult: f64,
    rng: SplitMix64,
}

impl HnswIndex {
    pub fn new(dim: usize, metric: VectorMetric, m: usize, ef_construction: usize) -> Self {
        let m = m.max(4);
        Self {
            dim,
            metric,
            m,
            m_max0: m * 2,
            ef_construction: ef_construction.max(m),
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
            level_mult: 1.0 / (m as f64).ln(),
            rng: SplitMix64::new(2026),
        }
    }

    pub fn build<'a>(
        dim: usize,
        items: impl Iterator<Item = (u64, &'a [f32])>,
        metric: VectorMetric,
        m: usize,
        ef_construction: usize,
    ) -> Self {
        let mut idx = Self::new(dim, metric, m, ef_construction);
        for (row_id, vec) in items {
            idx.insert(row_id, vec);
        }
        idx
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Estimated RAM footprint in bytes for all fp32 vectors and multi-layer adjacency edge lists.
    pub fn memory_bytes(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| {
                std::mem::size_of::<HnswNode>()
                    + n.vec.len() * 4
                    + n.neighbors.iter().map(|l| 24 + l.len() * 8).sum::<usize>()
            })
            .sum()
    }

    pub fn insert(&mut self, row_id: u64, raw_vec: &[f32]) {
        let mut vec = raw_vec[..self.dim.min(raw_vec.len())].to_vec();
        if vec.len() < self.dim {
            vec.resize(self.dim, 0.0);
        }
        if self.metric == VectorMetric::Cosine {
            normalize_in_place(&mut vec);
        }

        let u = self.rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
        let level = ((-u.ln()) * self.level_mult).floor() as usize;
        let new_idx = self.nodes.len();
        self.nodes.push(HnswNode {
            row_id,
            vec: vec.clone(),
            neighbors: vec![Vec::new(); level + 1],
        });

        let Some(mut curr_obj) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_level = level;
            return;
        };

        let mut curr_dist = vector_distance(&vec, &self.nodes[curr_obj].vec, self.metric);
        // Greedy descent on upper layers down to `level + 1`
        for lc in ((level + 1)..=self.max_level).rev() {
            loop {
                let mut changed = false;
                for &nb in &self.nodes[curr_obj].neighbors[lc] {
                    let d = vector_distance(&vec, &self.nodes[nb].vec, self.metric);
                    if d < curr_dist {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // Link insertion from min(level, max_level) down to layer 0
        for lc in (0..=level.min(self.max_level)).rev() {
            let (mut cands, _) = self.search_layer(&vec, curr_obj, self.ef_construction, lc);
            cands.sort_unstable();
            let max_conn = if lc == 0 { self.m_max0 } else { self.m };
            let selected: Vec<usize> = cands.iter().take(self.m).map(|c| c.id).collect();
            self.nodes[new_idx].neighbors[lc] = selected.clone();

            for &nb in &selected {
                self.nodes[nb].neighbors[lc].push(new_idx);
                if self.nodes[nb].neighbors[lc].len() > max_conn {
                    let nb_vec = self.nodes[nb].vec.clone();
                    let mut scored: Vec<ScoredId> = self.nodes[nb].neighbors[lc]
                        .iter()
                        .map(|&other| ScoredId {
                            dist: vector_distance(&nb_vec, &self.nodes[other].vec, self.metric),
                            id: other,
                        })
                        .collect();
                    scored.sort_unstable();
                    scored.truncate(max_conn);
                    self.nodes[nb].neighbors[lc] = scored.into_iter().map(|s| s.id).collect();
                }
            }
            if let Some(best) = cands.first() {
                curr_obj = best.id;
            }
        }

        if level > self.max_level {
            self.entry_point = Some(new_idx);
            self.max_level = level;
        }
    }

    pub fn search(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: usize,
        deleted: Option<&RoaringTreemap>,
    ) -> VectorSearchResult {
        let Some(mut curr_obj) = self.entry_point else {
            return VectorSearchResult::default();
        };
        if top_k == 0 {
            return VectorSearchResult::default();
        }
        let mut q = query[..self.dim.min(query.len())].to_vec();
        if q.len() < self.dim {
            q.resize(self.dim, 0.0);
        }
        if self.metric == VectorMetric::Cosine {
            normalize_in_place(&mut q);
        }

        let mut distance_evals = 1usize;
        let mut graph_hops = 1usize;
        let mut curr_dist = vector_distance(&q, &self.nodes[curr_obj].vec, self.metric);
        for lc in (1..=self.max_level).rev() {
            loop {
                let mut changed = false;
                for &nb in &self.nodes[curr_obj].neighbors[lc] {
                    distance_evals += 1;
                    let d = vector_distance(&q, &self.nodes[nb].vec, self.metric);
                    if d < curr_dist {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                        graph_hops += 1;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let ef = ef_search.max(top_k);
        let (layer0, evals0) = self.search_layer(&q, curr_obj, ef, 0);
        distance_evals += evals0;
        let visited_pages = graph_hops + evals0.div_ceil(self.m_max0.max(1));

        let mut hits: Vec<VectorHit> = layer0
            .into_iter()
            .filter_map(|s| {
                let row_id = self.nodes[s.id].row_id;
                if deleted.is_some_and(|dv| dv.contains(row_id)) {
                    return None;
                }
                Some(VectorHit {
                    row_id,
                    distance: s.dist,
                    score: distance_to_score(s.dist, self.metric),
                })
            })
            .collect();
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        hits.truncate(top_k);

        VectorSearchResult {
            hits,
            distance_evals,
            probed_lists: 1,
            // Sequential graph node-expansion rounds cannot all be pre-fetched on cold S3
            remote_gets: visited_pages,
            remote_bytes: distance_evals * (self.dim * 4 + self.m_max0 * 8),
        }
    }

    fn search_layer(&self, query: &[f32], entry: usize, ef: usize, layer: usize) -> (Vec<ScoredId>, usize) {
        let mut visited = HashSet::with_capacity(ef * 4);
        visited.insert(entry);
        let d0 = vector_distance(query, &self.nodes[entry].vec, self.metric);
        let mut evals = 1usize;

        // Min-heap of unexplored candidates (using Reverse via ReverseScored)
        let mut candidates: BinaryHeap<ReverseScored> = BinaryHeap::new();
        // Max-heap of best `ef` results so far
        let mut results: BinaryHeap<ScoredId> = BinaryHeap::new();

        candidates.push(ReverseScored(ScoredId {
            dist: d0,
            id: entry,
        }));
        results.push(ScoredId {
            dist: d0,
            id: entry,
        });

        while let Some(ReverseScored(cur)) = candidates.pop() {
            let worst_dist = results.peek().map(|w| w.dist).unwrap_or(f32::INFINITY);
            if cur.dist > worst_dist && results.len() >= ef {
                break;
            }
            for &nb in &self.nodes[cur.id].neighbors[layer] {
                if !visited.insert(nb) {
                    continue;
                }
                evals += 1;
                let d = vector_distance(query, &self.nodes[nb].vec, self.metric);
                let worst = results.peek().map(|w| w.dist).unwrap_or(f32::INFINITY);
                if results.len() < ef || d < worst {
                    candidates.push(ReverseScored(ScoredId { dist: d, id: nb }));
                    results.push(ScoredId { dist: d, id: nb });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        let mut out: Vec<ScoredId> = results.into_iter().collect();
        out.sort_unstable();
        (out, evals)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReverseScored(ScoredId);

impl Ord for ReverseScored {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}
impl PartialOrd for ReverseScored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn nearest_centroid_idx(postings: &[SpFreshPostingList], vec: &[f32], metric: VectorMetric) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, p) in postings.iter().enumerate() {
        let d = vector_distance(vec, &p.centroid, metric);
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    best_idx
}

fn nearest_vec_idx(centroids: &[Vec<f32>], vec: &[f32], metric: VectorMetric) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, c) in centroids.iter().enumerate() {
        let d = vector_distance(vec, c, metric);
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    best_idx
}

/// Fast k-means++ initialization + Lloyd iterations for SPFresh & IVF clustering.
fn kmeans_cluster(
    dim: usize,
    vectors: &[&[f32]],
    k: usize,
    metric: VectorMetric,
    iters: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    if vectors.is_empty() || k == 0 {
        return Vec::new();
    }
    let k = k.min(vectors.len());
    let mut rng = SplitMix64::new(seed);
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    centroids.push(vectors[rng.gen_range(vectors.len())].to_vec());

    // Deterministic k-means++ D^2 farthest-biased seeding (capped sample for speed)
    let mut min_dists = vec![f32::INFINITY; vectors.len()];
    while centroids.len() < k {
        let last = centroids.last().unwrap();
        let mut total_w = 0.0f64;
        for (i, v) in vectors.iter().enumerate() {
            let d = vector_distance(v, last, metric).max(0.0);
            if d < min_dists[i] {
                min_dists[i] = d;
            }
            total_w += min_dists[i] as f64;
        }
        let next_idx = if total_w <= 1e-12 {
            rng.gen_range(vectors.len())
        } else {
            let mut target = rng.next_f64() * total_w;
            let mut chosen = vectors.len() - 1;
            for (i, &w) in min_dists.iter().enumerate() {
                target -= w as f64;
                if target <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        centroids.push(vectors[next_idx].to_vec());
    }

    let mut sums = vec![vec![0.0f32; dim]; k];
    let mut counts = vec![0usize; k];
    for _ in 0..iters {
        for s in &mut sums {
            s.fill(0.0);
        }
        counts.fill(0);
        for v in vectors {
            let cid = nearest_vec_idx(&centroids, v, metric);
            counts[cid] += 1;
            for d in 0..dim.min(v.len()) {
                sums[cid][d] += v[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                for d in 0..dim {
                    centroids[c][d] = sums[c][d] * inv;
                }
                if metric == VectorMetric::Cosine {
                    normalize_in_place(&mut centroids[c]);
                }
            }
        }
    }
    centroids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_clustered_vectors(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);
        let mut centers = Vec::with_capacity(clusters);
        for _ in 0..clusters {
            let mut c = (0..dim).map(|_| (rng.next_f64() as f32) * 2.0 - 1.0).collect::<Vec<_>>();
            normalize_in_place(&mut c);
            centers.push(c);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let base = &centers[i % clusters];
            let mut v: Vec<f32> = base
                .iter()
                .map(|&x| x + ((rng.next_f64() as f32) * 0.24 - 0.12))
                .collect();
            normalize_in_place(&mut v);
            out.push(v);
        }
        out
    }

    #[test]
    fn spfresh_lire_split_merge_dv_and_recall() {
        let dim = 32;
        let data = synthetic_clustered_vectors(400, dim, 8, 7);
        let mut idx = SpFreshIndex::build(
            dim,
            data.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
            SpFreshConfig {
                metric: VectorMetric::Cosine,
                target_posting_size: 24,
                max_posting_size: 48,
                min_posting_size: 6,
                nprobe: 4,
                rerank_factor: 4,
                store_raw_in_blob: true,
            },
        );
        // Trigger LIRE incremental split by inserting 80 clustered vectors into one cluster neighborhood
        let mut total_splits = 0;
        for j in 0..80 {
            let mut v = data[0].clone();
            v[0] += (j as f32) * 0.001;
            normalize_in_place(&mut v);
            let st = idx.insert_incremental(1000 + j as u64, &v);
            total_splits += st.splits;
        }
        assert!(total_splits >= 1, "expected LIRE split under skewed append");
        let (_, max_sz, _) = idx.posting_sizes();
        assert!(max_sz <= 60, "expected bounded posting size after LIRE splits, got {max_sz}");

        // Delete top exact match and verify RoaringTreemap DV exclusion
        let mut deleted = RoaringTreemap::new();
        deleted.insert(5);
        deleted.insert(1000);
        let res = idx.search(&data[5], 5, None, Some(&deleted));
        assert!(!res.hits.iter().any(|h| h.row_id == 5 || h.row_id == 1000));

        // Round-trip via Puffin blob + byte-range search
        let puffin_input = idx.to_puffin_input().unwrap();
        let range_res = SpFreshIndex::search_blob_range_read(
            &puffin_input.data,
            &data[5],
            5,
            None,
            Some(&deleted),
        )
        .unwrap();
        assert_eq!(range_res.hits.len(), 5);
        assert_eq!(res.hits[0].row_id, range_res.hits[0].row_id);

        // Verify recall against exact scan over several queries
        let mut all_items: Vec<(u64, Vec<f32>)> = data
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u64, v.clone()))
            .collect();
        for j in 0..80 {
            let mut v = data[0].clone();
            v[0] += (j as f32) * 0.001;
            normalize_in_place(&mut v);
            all_items.push((1000 + j as u64, v));
        }
        let mut matches = 0usize;
        let q_count = 10usize;
        for q_id in 0..q_count {
            let q = &data[q_id * 17];
            let gt = exact_top_k(
                all_items.iter().map(|(id, v)| (*id, v.as_slice())),
                q,
                VectorMetric::Cosine,
                10,
                Some(&deleted),
            );
            let ann = idx.search(q, 10, Some(6), Some(&deleted));
            let gt_set: HashSet<u64> = gt.iter().map(|h| h.row_id).collect();
            matches += ann.hits.iter().filter(|h| gt_set.contains(&h.row_id)).count();
        }
        let recall = matches as f64 / (q_count * 10) as f64;
        assert!(recall >= 0.85, "unexpectedly low SPFresh recall@10: {recall:.3}");

        // Verify LIRE merge of deleted postings
        let merge_stats = idx.compact_merge_deleted(&deleted);
        assert_eq!(idx.num_vectors(), 480 - 2);
        let _ = merge_stats;
    }

    #[test]
    fn hnsw_and_ivf_sq8_search_recall() {
        let dim = 24;
        let data = synthetic_clustered_vectors(250, dim, 6, 13);
        let hnsw = HnswIndex::build(
            dim,
            data.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
            VectorMetric::Cosine,
            12,
            48,
        );
        let ivf = IvfSq8Index::build(
            dim,
            data.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
            8,
            VectorMetric::Cosine,
            3,
            4,
        );
        let q = &data[11];
        let mut deleted = RoaringTreemap::new();
        deleted.insert(11);
        let h_res = hnsw.search(q, 10, 48, Some(&deleted));
        let i_res = ivf.search(q, 10, None, Some(&deleted));
        assert_eq!(h_res.hits.len(), 10);
        assert_eq!(i_res.hits.len(), 10);
        assert!(!h_res.hits.iter().any(|h| h.row_id == 11));
        assert!(!i_res.hits.iter().any(|h| h.row_id == 11));
    }
}
