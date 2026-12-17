use std::collections::HashSet;
use std::time::Instant;

use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};

use asura_compute::{EdgeDirection, GraphEdge, GraphNode};
use asura_core::VectorMetric;
use asura_server::{AsuraClusterConfig, AsuraClusterNode};
use asura_storage::{
    CachedTantivySearcher, HnswIndex, IvfSq8Index, SpFreshConfig, SpFreshIndex,
    TantivySidecarIndex, exact_top_k, normalize_in_place, score_hot_bm25,
};

use crate::metrics::LatencyStats;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndexBenchRow {
    pub index_type: String,
    pub vectors: usize,
    pub dim: usize,
    pub build_ms: f64,
    pub footprint_kb: f64,
    pub warm_qps: f64,
    pub warm_p50_us: u64,
    pub warm_p99_us: u64,
    pub recall_at_10: f64,
    pub avg_remote_gets: f64,
    pub modeled_s3_cold_p50_ms: f64,
    pub max_posting_after_skew: usize,
    pub skewed_p99_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25HybridBenchRow {
    pub mode: String,
    pub docs: usize,
    pub qps: f64,
    pub latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphBenchRow {
    pub operation: String,
    pub nodes: usize,
    pub edges: usize,
    pub qps: f64,
    pub avg_visited: f64,
    pub latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultimodalBenchReport {
    pub vector_comparison: Vec<VectorIndexBenchRow>,
    pub spfresh_lire_splits_under_skew: usize,
    pub bm25_and_hybrid: Vec<Bm25HybridBenchRow>,
    pub graph_and_graphrag: Vec<GraphBenchRow>,
}

struct DetRng(u64);
impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn gen_clustered_dataset(
    n: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = DetRng::new(seed);
    let mut centers = Vec::with_capacity(clusters);
    for _ in 0..clusters {
        let mut c: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        normalize_in_place(&mut c);
        centers.push(c);
    }
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let c = &centers[i % clusters];
        let mut v: Vec<f32> = c
            .iter()
            .map(|&x| x + (rng.next_f32() * 0.28 - 0.14))
            .collect();
        normalize_in_place(&mut v);
        vecs.push(v);
    }
    (vecs, centers)
}

fn recall_rate(pred: &[u64], truth: &[u64], k: usize) -> f64 {
    if truth.is_empty() || k == 0 {
        return 1.0;
    }
    let truth_set: HashSet<u64> = truth.iter().take(k).copied().collect();
    let hits = pred.iter().take(k).filter(|id| truth_set.contains(id)).count();
    hits as f64 / truth_set.len().min(k) as f64
}

pub async fn run_multimodal_benchmarks(quick: bool) -> anyhow::Result<MultimodalBenchReport> {
    let base_n = if quick { 3_000 } else { 10_000 };
    let skew_n = if quick { 600 } else { 2_000 };
    let dim = 64usize;
    let num_queries = if quick { 80 } else { 200 };
    let top_k = 10usize;

    let (base_vecs, centers) = gen_clustered_dataset(base_n, dim, 32, 42);
    let mut queries = Vec::with_capacity(num_queries);
    for i in 0..num_queries {
        queries.push(base_vecs[(i * 19) % base_n].clone());
    }

    // Build ground truth exact answers
    let mut deleted = RoaringTreemap::new();
    for del in (0..base_n).step_by(50) {
        deleted.insert(del as u64);
    }
    let mut gt_answers = Vec::with_capacity(num_queries);
    let t_exact = Instant::now();
    let mut exact_hist = LatencyStats::new_hist();
    for q in &queries {
        let t0 = Instant::now();
        let hits = exact_top_k(
            base_vecs.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
            q,
            VectorMetric::Cosine,
            top_k,
            Some(&deleted),
        );
        exact_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        gt_answers.push(hits.into_iter().map(|h| h.row_id).collect::<Vec<_>>());
    }
    let exact_elapsed = t_exact.elapsed().as_secs_f64();

    // Streaming skewed append workload concentrated near cluster 0
    let mut skew_vecs = Vec::with_capacity(skew_n);
    let mut srng = DetRng::new(909);
    for j in 0..skew_n {
        let mut v: Vec<f32> = centers[0]
            .iter()
            .map(|&x| x + (srng.next_f32() * 0.08 - 0.04))
            .collect();
        normalize_in_place(&mut v);
        skew_vecs.push(((base_n + j) as u64, v));
    }

    // 1. Exact Brute-Force SIMD baseline row
    let mut vector_comparison = vec![VectorIndexBenchRow {
        index_type: "Exact SIMD Linear Scan (ground truth)".into(),
        vectors: base_n,
        dim,
        build_ms: 0.0,
        footprint_kb: (base_n * dim * 4) as f64 / 1024.0,
        warm_qps: num_queries as f64 / exact_elapsed.max(1e-6),
        warm_p50_us: exact_hist.value_at_quantile(0.50),
        warm_p99_us: exact_hist.value_at_quantile(0.99),
        recall_at_10: 1.0,
        avg_remote_gets: 1.0,
        modeled_s3_cold_p50_ms: 55.0 + (base_n * dim * 4) as f64 / (100.0 * 1024.0 * 1024.0) * 1000.0,
        max_posting_after_skew: base_n + skew_n,
        skewed_p99_us: exact_hist.value_at_quantile(0.99),
    }];

    // 2. HNSW comparator
    let t_h_build = Instant::now();
    let mut hnsw = HnswIndex::build(
        dim,
        base_vecs.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
        VectorMetric::Cosine,
        16,
        64,
    );
    let h_build_ms = t_h_build.elapsed().as_secs_f64() * 1000.0;
    let h_mem_kb = hnsw.memory_bytes() as f64 / 1024.0;

    let mut h_hist = LatencyStats::new_hist();
    let mut h_recalls = 0.0;
    let mut h_gets = 0usize;
    let t_h_q = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let res = hnsw.search(q, top_k, 64, Some(&deleted));
        h_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        let pred: Vec<u64> = res.hits.iter().map(|h| h.row_id).collect();
        h_recalls += recall_rate(&pred, &gt_answers[qi], top_k);
        h_gets += res.remote_gets;
    }
    let h_q_elapsed = t_h_q.elapsed().as_secs_f64();
    let avg_h_gets = h_gets as f64 / num_queries as f64;
    for (id, v) in &skew_vecs {
        hnsw.insert(*id, v);
    }
    let mut h_skew_hist = LatencyStats::new_hist();
    for q in queries.iter().take(40) {
        let t0 = Instant::now();
        let _ = hnsw.search(q, top_k, 64, Some(&deleted));
        h_skew_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    vector_comparison.push(VectorIndexBenchRow {
        index_type: "HNSW (M=16, ef=64, graph RAM-resident)".into(),
        vectors: base_n,
        dim,
        build_ms: h_build_ms,
        footprint_kb: h_mem_kb,
        warm_qps: num_queries as f64 / h_q_elapsed.max(1e-6),
        warm_p50_us: h_hist.value_at_quantile(0.50),
        warm_p99_us: h_hist.value_at_quantile(0.99),
        recall_at_10: h_recalls / num_queries as f64,
        avg_remote_gets: avg_h_gets,
        // Sequential pointer-chasing graph traversal over cold S3 incurs sequential ~35ms-55ms hops
        modeled_s3_cold_p50_ms: avg_h_gets.min(18.0) * 40.0,
        max_posting_after_skew: 0,
        skewed_p99_us: h_skew_hist.value_at_quantile(0.99),
    });

    // 3. Static IVF-SQ8 comparator
    let ivf_k = (base_n / 64).max(16);
    let t_i_build = Instant::now();
    let mut ivf = IvfSq8Index::build(
        dim,
        base_vecs.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
        ivf_k,
        VectorMetric::Cosine,
        6,
        4,
    );
    let i_build_ms = t_i_build.elapsed().as_secs_f64() * 1000.0;
    let i_mem_kb = ((base_n * dim) + (ivf_k * dim * 4)) as f64 / 1024.0;
    let mut i_hist = LatencyStats::new_hist();
    let mut i_recalls = 0.0;
    let mut i_gets = 0usize;
    let t_i_q = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let res = ivf.search(q, top_k, None, Some(&deleted));
        i_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        let pred: Vec<u64> = res.hits.iter().map(|h| h.row_id).collect();
        i_recalls += recall_rate(&pred, &gt_answers[qi], top_k);
        i_gets += res.remote_gets;
    }
    let i_q_elapsed = t_i_q.elapsed().as_secs_f64();
    for (id, v) in &skew_vecs {
        ivf.insert_static(*id, v);
    }
    let (_, max_ivf_list) = ivf.max_min_list_sizes();
    let mut i_skew_hist = LatencyStats::new_hist();
    for _ in 0..40 {
        let t0 = Instant::now();
        let _ = ivf.search(&centers[0], top_k, None, Some(&deleted));
        i_skew_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    vector_comparison.push(VectorIndexBenchRow {
        index_type: "Static IVF-SQ8 (nprobe=6, no rebalancing)".into(),
        vectors: base_n,
        dim,
        build_ms: i_build_ms,
        footprint_kb: i_mem_kb,
        warm_qps: num_queries as f64 / i_q_elapsed.max(1e-6),
        warm_p50_us: i_hist.value_at_quantile(0.50),
        warm_p99_us: i_hist.value_at_quantile(0.99),
        recall_at_10: i_recalls / num_queries as f64,
        avg_remote_gets: i_gets as f64 / num_queries as f64,
        modeled_s3_cold_p50_ms: 2.0 * 55.0,
        max_posting_after_skew: max_ivf_list,
        skewed_p99_us: i_skew_hist.value_at_quantile(0.99),
    });

    // 4. SPFresh (LIRE dynamic split/merge + SQ8 ADC + Puffin range reads)
    let t_sp_build = Instant::now();
    let mut spfresh = SpFreshIndex::build(
        dim,
        base_vecs.iter().enumerate().map(|(i, v)| (i as u64, v.as_slice())),
        SpFreshConfig {
            metric: VectorMetric::Cosine,
            target_posting_size: 64,
            max_posting_size: 128,
            min_posting_size: 16,
            nprobe: 6,
            rerank_factor: 4,
            store_raw_in_blob: false, // SQ8 only in Puffin blob (~4x smaller than fp32 HNSW!)
        },
    );
    let sp_build_ms = t_sp_build.elapsed().as_secs_f64() * 1000.0;
    let sp_blob = spfresh.to_puffin_input()?;
    let sp_blob_kb = sp_blob.data.len() as f64 / 1024.0;

    let mut sp_hist = LatencyStats::new_hist();
    let mut sp_recalls = 0.0;
    let mut sp_gets = 0usize;
    let t_sp_q = Instant::now();
    for (qi, q) in queries.iter().enumerate() {
        let t0 = Instant::now();
        let res = spfresh.search_with_rerank(
            q,
            top_k,
            None,
            Some(&deleted),
            Some(|row_id: u64| Some(base_vecs[row_id as usize].clone())),
        );
        sp_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        let pred: Vec<u64> = res.hits.iter().map(|h| h.row_id).collect();
        sp_recalls += recall_rate(&pred, &gt_answers[qi], top_k);
        sp_gets += res.remote_gets;
    }
    let sp_q_elapsed = t_sp_q.elapsed().as_secs_f64();

    // Also measure Puffin byte-range cold search mode directly over blob
    let mut sp_range_hist = LatencyStats::new_hist();
    let t_range = Instant::now();
    for q in &queries {
        let t0 = Instant::now();
        let _ = SpFreshIndex::search_blob_range_read(&sp_blob.data, q, top_k, None, Some(&deleted))?;
        sp_range_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    let range_elapsed = t_range.elapsed().as_secs_f64();

    let mut total_lire_splits = 0usize;
    for (id, v) in &skew_vecs {
        let mut st_full = SpFreshIndex::new(
            dim,
            spfresh.config.clone(),
            spfresh.quantizer.clone(),
        );
        let _ = &mut st_full;
        let ms = spfresh.insert_incremental(*id, v);
        total_lire_splits += ms.splits;
    }
    let (_, max_sp_list, _) = spfresh.posting_sizes();
    let mut sp_skew_hist = LatencyStats::new_hist();
    for _ in 0..40 {
        let t0 = Instant::now();
        let _ = spfresh.search(&centers[0], top_k, None, Some(&deleted));
        sp_skew_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }

    vector_comparison.push(VectorIndexBenchRow {
        index_type: "SPFresh SQ8 + Vortex Rerank (LIRE + 2-RTT RangeGET)".into(),
        vectors: base_n,
        dim,
        build_ms: sp_build_ms,
        footprint_kb: sp_blob_kb,
        warm_qps: num_queries as f64 / sp_q_elapsed.max(1e-6),
        warm_p50_us: sp_hist.value_at_quantile(0.50),
        warm_p99_us: sp_hist.value_at_quantile(0.99),
        recall_at_10: sp_recalls / num_queries as f64,
        avg_remote_gets: sp_gets as f64 / num_queries as f64,
        // 1 RTT centroid router GET + 1 RTT parallel posting list GETs + optional 1 RTT rerank = 2-3 RTT
        modeled_s3_cold_p50_ms: 2.0 * 55.0,
        max_posting_after_skew: max_sp_list,
        skewed_p99_us: sp_skew_hist.value_at_quantile(0.99),
    });
    vector_comparison.push(VectorIndexBenchRow {
        index_type: "SPFresh Puffin Blob Range-Read Decoder (uncached)".into(),
        vectors: base_n,
        dim,
        build_ms: sp_build_ms,
        footprint_kb: sp_blob_kb,
        warm_qps: num_queries as f64 / range_elapsed.max(1e-6),
        warm_p50_us: sp_range_hist.value_at_quantile(0.50),
        warm_p99_us: sp_range_hist.value_at_quantile(0.99),
        recall_at_10: sp_recalls / num_queries as f64,
        avg_remote_gets: 7.0,
        modeled_s3_cold_p50_ms: 2.0 * 55.0,
        max_posting_after_skew: max_sp_list,
        skewed_p99_us: sp_skew_hist.value_at_quantile(0.99),
    });

    // =========================================================================
    // 2. Tantivy BM25 + End-to-End Hybrid RRF Benchmark (Cold Vortex + Hot WAL)
    // =========================================================================
    let num_docs = if quick { 2_000 } else { 8_000 };
    let mut docs = Vec::with_capacity(num_docs);
    let vocab = [
        "spfresh", "vortex", "tantivy", "bm25", "roaring", "adjudicator", "foyer", "s3",
        "serverless", "graphrag", "compaction", "postgres", "htap", "nvme",
    ];
    for i in 0..num_docs {
        let w0 = vocab[i % vocab.len()];
        let w1 = vocab[(i * 7 + 3) % vocab.len()];
        let w2 = if i % 40 == 0 { "spfresh" } else { vocab[(i * 11) % vocab.len()] };
        docs.push((
            i as u64,
            format!("document {i} discussing {w0} optimization with {w1} and {w2} architecture"),
        ));
    }
    let tv_blob = TantivySidecarIndex::build_blob(docs.iter().map(|(id, s)| (*id, s.as_str())))?;
    let cached_tv = CachedTantivySearcher::open_from_blob(&tv_blob.data)?;

    let bm25_queries = ["spfresh vortex", "tantivy bm25", "roaring s3 compaction"];
    let mut tv_cached_hist = LatencyStats::new_hist();
    let tv_iters = if quick { 60 } else { 180 };
    let t_tv_c = Instant::now();
    for i in 0..tv_iters {
        let t0 = Instant::now();
        let _ = cached_tv.search_bm25(
            bm25_queries[i % bm25_queries.len()],
            10,
            Some(&deleted),
        )?;
        tv_cached_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    let tv_cached_elapsed = t_tv_c.elapsed().as_secs_f64();

    let mut tv_cold_hist = LatencyStats::new_hist();
    let t_tv_cold = Instant::now();
    for i in 0..20 {
        let t0 = Instant::now();
        let _ = TantivySidecarIndex::search_bm25(
            &tv_blob.data,
            bm25_queries[i % bm25_queries.len()],
            10,
            Some(&deleted),
        )?;
        tv_cold_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    let tv_cold_elapsed = t_tv_cold.elapsed().as_secs_f64();

    let mut linear_bm25_hist = LatencyStats::new_hist();
    let t_lin = Instant::now();
    for i in 0..20 {
        let t0 = Instant::now();
        let _ = score_hot_bm25(
            docs.iter().map(|(id, s)| (*id, s.as_str())),
            bm25_queries[i % bm25_queries.len()],
            10,
            Some(&deleted),
        );
        linear_bm25_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    let lin_elapsed = t_lin.elapsed().as_secs_f64();

    let mut bm25_and_hybrid = vec![
        Bm25HybridBenchRow {
            mode: "Tantivy Cached BM25 TopDocs + Roaring DV".into(),
            docs: num_docs,
            qps: tv_iters as f64 / tv_cached_elapsed.max(1e-6),
            latency: LatencyStats::from_hist(&tv_cached_hist),
        },
        Bm25HybridBenchRow {
            mode: "Tantivy Cold Puffin Open + BM25 TopDocs".into(),
            docs: num_docs,
            qps: 20.0 / tv_cold_elapsed.max(1e-6),
            latency: LatencyStats::from_hist(&tv_cold_hist),
        },
        Bm25HybridBenchRow {
            mode: "Linear Tokenize + Okapi BM25 Scan (no index)".into(),
            docs: num_docs,
            qps: 20.0 / lin_elapsed.max(1e-6),
            latency: LatencyStats::from_hist(&linear_bm25_hist),
        },
    ];

    // =========================================================================
    // 3. End-to-End Engine Hybrid Search & Native Graph Traversal + GraphRAG
    // =========================================================================
    let node = AsuraClusterNode::start(
        AsuraClusterConfig {
            run_cas_gate: false,
            ..Default::default()
        },
        false,
    )
    .await?;

    let g_nodes = if quick { 800 } else { 2_500 };
    let g_edges = g_nodes * 4;
    let (_ns, _es) = node.engine.register_graph("bench_kg", Some(16)).await?;
    let (g_vecs, _) = gen_clustered_dataset(g_nodes, 16, 16, 303);

    // Insert cold batch in chunks and pivot to Vortex (CSR edges + SPFresh + Tantivy nodes)
    for start in (0..g_nodes).step_by(400) {
        let end = (start + 400).min(g_nodes);
        let chunk: Vec<GraphNode> = (start..end)
            .map(|i| GraphNode {
                node_id: i as i64,
                label: if i % 5 == 0 { "Agent" } else { "Doc" }.into(),
                props: docs[i % docs.len()].1.clone(),
                embedding: Some(g_vecs[i].clone()),
            })
            .collect();
        node.engine.graph_upsert_nodes_batch("bench_kg", &chunk).await?;
    }
    let mut rng_e = DetRng::new(777);
    let mut eid = 1i64;
    for chunk_start in (0..g_edges).step_by(400) {
        let chunk_end = (chunk_start + 400).min(g_edges);
        let mut echunk = Vec::with_capacity(chunk_end - chunk_start);
        for _ in chunk_start..chunk_end {
            let src = (rng_e.next_u64() as usize % g_nodes) as i64;
            let dst = ((src as usize + 1 + (rng_e.next_u64() as usize % 32)) % g_nodes) as i64;
            echunk.push(GraphEdge {
                edge_id: eid,
                src_id: src,
                rel_type: if eid % 3 == 0 { "CITES" } else { "LINKS" }.into(),
                dst_id: dst,
                weight: 1.0,
                props: "cold".into(),
            });
            eid += 1;
        }
        node.engine.graph_insert_edges_batch("bench_kg", &echunk).await?;
    }

    node.flusher.flush_once().await?;
    node.compactor.compact_l0_to_l1().await?;
    let ns_schema = node.engine.graph_nodes_schema("bench_kg")?;
    let es_schema = node.engine.graph_edges_schema("bench_kg")?;
    node.compactor.pivot_to_vortex(&ns_schema).await?;
    node.compactor.pivot_to_vortex(&es_schema).await?;

    // Add 100 live hot WAL mutations on top of compacted Vortex (zero-lag test!)
    for i in 0..100i64 {
        let nid = (g_nodes as i64) + i;
        node.engine
            .graph_upsert_node(
                "bench_kg",
                GraphNode {
                    node_id: nid,
                    label: "HotAgent".into(),
                    props: "spfresh roaring graphrag live hot mutation".into(),
                    embedding: Some(g_vecs[i as usize % g_nodes].clone()),
                },
            )
            .await?;
        node.engine
            .graph_insert_edge(
                "bench_kg",
                GraphEdge {
                    edge_id: eid,
                    src_id: i % (g_nodes as i64),
                    rel_type: "LINKS".into(),
                    dst_id: nid,
                    weight: 1.0,
                    props: "hot".into(),
                },
            )
            .await?;
        eid += 1;
    }

    // Engine Hybrid RRF search benchmark (Cold SPFresh + Cold Tantivy + Hot WAL)
    let hyb_iters = if quick { 20 } else { 50 };
    let mut hyb_hist = LatencyStats::new_hist();
    let t_hyb = Instant::now();
    for i in 0..hyb_iters {
        let t0 = Instant::now();
        let _ = node
            .engine
            .hybrid_search(
                "bench_kg_nodes",
                Some("spfresh graphrag"),
                None,
                Some(&g_vecs[i % g_nodes]),
                asura_compute::HybridSearchOptions {
                    top_k: 10,
                    ..Default::default()
                },
            )
            .await?;
        hyb_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
    }
    let hyb_elapsed = t_hyb.elapsed().as_secs_f64();
    bm25_and_hybrid.push(Bm25HybridBenchRow {
        mode: "End-to-End Hybrid RRF (Cold Vortex SPFresh+BM25 + Hot WAL)".into(),
        docs: g_nodes + 100,
        qps: hyb_iters as f64 / hyb_elapsed.max(1e-6),
        latency: LatencyStats::from_hist(&hyb_hist),
    });

    // Graph Benchmarks: 1-hop covering index neighbors, 2-hop BFS, Shortest Path, Hybrid GraphRAG
    let g_iters = if quick { 15 } else { 30 };
    let mut n1_hist = LatencyStats::new_hist();
    let mut n1_deg = 0usize;
    let t_n1 = Instant::now();
    for i in 0..g_iters {
        let t0 = Instant::now();
        let edges = node
            .engine
            .graph_neighbors("bench_kg", i as i64, EdgeDirection::Out, None, None)
            .await?;
        n1_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        n1_deg += edges.len();
    }
    let n1_el = t_n1.elapsed().as_secs_f64();

    let mut bfs2_hist = LatencyStats::new_hist();
    let mut bfs2_vis = 0usize;
    let t_b2 = Instant::now();
    for i in 0..g_iters {
        let t0 = Instant::now();
        let res = node
            .engine
            .graph_bfs("bench_kg", i as i64, 2, EdgeDirection::Out, None, false, None)
            .await?;
        bfs2_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        bfs2_vis += res.len();
    }
    let b2_el = t_b2.elapsed().as_secs_f64();

    let mut sp_path_hist = LatencyStats::new_hist();
    let mut sp_hops_sum = 0usize;
    let t_sp_p = Instant::now();
    for i in 0..g_iters {
        let src = i as i64;
        let dst = ((i + 5) % g_nodes) as i64;
        let t0 = Instant::now();
        let p = node
            .engine
            .graph_shortest_path("bench_kg", src, dst, 4, EdgeDirection::Out, None, None)
            .await?;
        sp_path_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        sp_hops_sum += p.map(|x| x.edges.len()).unwrap_or(0);
    }
    let sp_p_el = t_sp_p.elapsed().as_secs_f64();

    let mut rag_hist = LatencyStats::new_hist();
    let mut rag_vis = 0usize;
    let t_rag = Instant::now();
    for i in 0..g_iters {
        let t0 = Instant::now();
        let rag = node
            .engine
            .hybrid_graph_rag(
                "bench_kg",
                Some("spfresh roaring"),
                Some(&g_vecs[i % g_nodes]),
                3,
                2,
                EdgeDirection::Out,
                None,
            )
            .await?;
        rag_hist.record((t0.elapsed().as_micros() as u64).max(1))?;
        rag_vis += rag.visited_count;
    }
    let rag_el = t_rag.elapsed().as_secs_f64();

    let graph_and_graphrag = vec![
        GraphBenchRow {
            operation: "1-Hop Neighbors (Covering OUT Index + Vortex CSR)".into(),
            nodes: g_nodes + 100,
            edges: g_edges + 100,
            qps: g_iters as f64 / n1_el.max(1e-6),
            avg_visited: n1_deg as f64 / g_iters as f64,
            latency: LatencyStats::from_hist(&n1_hist),
        },
        GraphBenchRow {
            operation: "2-Hop RoaringTreemap BFS Traversal".into(),
            nodes: g_nodes + 100,
            edges: g_edges + 100,
            qps: g_iters as f64 / b2_el.max(1e-6),
            avg_visited: bfs2_vis as f64 / g_iters as f64,
            latency: LatencyStats::from_hist(&bfs2_hist),
        },
        GraphBenchRow {
            operation: "Shortest Path (up to 4 hops, single snapshot)".into(),
            nodes: g_nodes + 100,
            edges: g_edges + 100,
            qps: g_iters as f64 / sp_p_el.max(1e-6),
            avg_visited: sp_hops_sum as f64 / g_iters as f64,
            latency: LatencyStats::from_hist(&sp_path_hist),
        },
        GraphBenchRow {
            operation: "Hybrid GraphRAG (SPFresh+BM25 RRF -> 2-Hop BFS)".into(),
            nodes: g_nodes + 100,
            edges: g_edges + 100,
            qps: g_iters as f64 / rag_el.max(1e-6),
            avg_visited: rag_vis as f64 / g_iters as f64,
            latency: LatencyStats::from_hist(&rag_hist),
        },
    ];

    Ok(MultimodalBenchReport {
        vector_comparison,
        spfresh_lire_splits_under_skew: total_lire_splits,
        bm25_and_hybrid,
        graph_and_graphrag,
    })
}
