use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::execution::context::SessionContext;
use datafusion::prelude::ParquetReadOptions;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use url::Url;
use vortex::expr::{ExprBuiltins, eq, lit, root};
use vortex::file::OpenOptionsSessionExt;

use asura_storage::{
    CachePoolKind, CachedTantivySearcher, CachedVortexReadAt, DeletionVectorBlob, FoyerBlockCache,
    FoyerCacheConfig, InstrumentedObjectStore, RangeCoalescer, StorageTierProfile,
    TantivySidecarIndex, default_vortex_session, scan_vortex_to_batches, write_parquet_batches,
    write_vortex_batches,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormatComparisonRow {
    pub format: String,
    pub rows: usize,
    pub file_size_bytes: u64,
    pub write_ms: f64,
    pub write_rows_per_sec: f64,
    pub hot_full_scan_ms: f64,
    pub hot_selective_scan_ms: f64,
    pub s3_sim_selective_scan_ms: f64,
    pub s3_sim_gets: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletionVectorSweepRow {
    pub tombstone_pct: f64,
    pub deleted_rows: u64,
    pub dv_blob_bytes: usize,
    pub pushdown_scan_ms: f64,
    pub post_filter_scan_ms: f64,
    pub pushdown_speedup: f64,
    pub read_amplification: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoalesceSpanRow {
    pub max_span_kib: u64,
    pub raw_range_requests: usize,
    pub coalesced_gets: usize,
    pub get_reduction_factor: f64,
    pub useful_bytes: u64,
    pub fetched_bytes: u64,
    pub waste_pct: f64,
    pub modeled_s3_get_cost_per_1m_reqs_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TantivyVsScanRow {
    pub num_rows: usize,
    pub matched_rows: u64,
    pub tantivy_index_bytes: usize,
    pub tantivy_cold_open_and_search_ms: f64,
    pub tantivy_cached_search_ms: f64,
    pub full_scan_like_ms: f64,
    pub cached_speedup: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OlapVortexBenchReport {
    pub format_comparison: Vec<FormatComparisonRow>,
    pub dv_sweep: Vec<DeletionVectorSweepRow>,
    pub coalescing: Vec<CoalesceSpanRow>,
    pub tantivy: TantivyVsScanRow,
}

pub async fn run_olap_vortex_benchmarks(quick: bool) -> anyhow::Result<OlapVortexBenchReport> {
    let num_rows = if quick { 25_000usize } else { 100_000usize };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("bucket", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("metric", DataType::Float64, false),
        Field::new("log_msg", DataType::Utf8, false),
    ]));

    let regions = ["us-east", "us-west", "eu-central", "ap-south"];
    let mut rng = StdRng::seed_from_u64(777);
    let mut ids = Vec::with_capacity(num_rows);
    let mut buckets = Vec::with_capacity(num_rows);
    let mut regs = Vec::with_capacity(num_rows);
    let mut metrics = Vec::with_capacity(num_rows);
    let mut msgs = Vec::with_capacity(num_rows);

    for i in 0..num_rows {
        ids.push(i as i64);
        buckets.push((i % 256) as i64);
        regs.push(regions[i % regions.len()].to_string());
        metrics.push((rng.random::<f64>() * 1000.0).round());
        if i % 5_000 == 42 {
            msgs.push(format!("alert critical_timeout_77 shard={} node=az1", i % 8));
        } else {
            msgs.push(format!("ok request processed latency_us={}", 100 + (i % 500)));
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Int64Array::from(buckets)),
            Arc::new(StringArray::from(regs)),
            Arc::new(Float64Array::from(metrics)),
            Arc::new(StringArray::from(msgs)),
        ],
    )?;

    let store = Arc::new(InstrumentedObjectStore::new(Arc::new(InMemory::new())));
    let cache = Arc::new(
        FoyerBlockCache::open(FoyerCacheConfig {
            name: "olap-bench".into(),
            pool_kind: CachePoolKind::OlapS3Fifo,
            memory_capacity_bytes: 128 * 1024 * 1024,
            disk_capacity_bytes: 512 * 1024 * 1024,
            ..Default::default()
        })
        .await?,
    );
    let vx_sess = default_vortex_session();
    let mut format_comparison = Vec::new();

    // 1A. Vortex 0.97 Write + Hot Scan + Simulated S3 Scan
    let vx_path = ObjectPath::from("bench/data.vortex");
    let t0 = Instant::now();
    let vx_size = write_vortex_batches(
        &store,
        &vx_path,
        Arc::clone(&schema),
        std::slice::from_ref(&batch),
        &vx_sess,
    )
    .await?;
    let vx_write_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Warm foyer cache with full scan first
    let _ = scan_vortex_to_batches(
        Arc::clone(&store),
        Arc::clone(&cache),
        &vx_path,
        vx_size,
        Arc::clone(&schema),
        None,
        &vx_sess,
    )
    .await?;

    let t1 = Instant::now();
    let full_res = scan_vortex_to_batches(
        Arc::clone(&store),
        Arc::clone(&cache),
        &vx_path,
        vx_size,
        Arc::clone(&schema),
        None,
        &vx_sess,
    )
    .await?;
    let vx_hot_full_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        full_res.iter().map(|b| b.num_rows()).sum::<usize>(),
        num_rows
    );

    // Selective scan (bucket == 7) on hot foyer cache
    let t2 = Instant::now();
    let vx_reader_hot = Arc::new(CachedVortexReadAt::new(
        Arc::clone(&store),
        Arc::clone(&cache),
        vx_path.clone(),
        Some(vx_size),
    ));
    let vx_file = vx_sess
        .open_options()
        .with_file_size(vx_size)
        .open_read(vx_reader_hot)
        .await?;
    let pred = eq(root().get_item("bucket")?, lit(7i64))
        .bind(vx_file.dtype())?
        .optimize_recursive()?;
    let scan_iter = vx_file
        .scan()?
        .with_filter(pred.clone())
        .into_array_stream()?;
    use futures::TryStreamExt;
    let sel_arrays: Vec<_> = scan_iter.try_collect().await?;
    let sel_rows: usize = sel_arrays.iter().map(|a| a.len()).sum();
    let vx_hot_sel_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert!(sel_rows > 0 && sel_rows < num_rows);

    // Simulated cold S3 RTT (19ms GET) selective scan for Vortex without warm cache
    let s3_store = Arc::new(InstrumentedObjectStore::with_simulated_latency(
        Arc::new(InMemory::new()),
        Duration::from_millis(22),
        Duration::from_millis(19),
    ));
    let (vx_bytes, _) = store.get_bytes(&vx_path).await?;
    s3_store
        .put(&vx_path, object_store::PutPayload::from(vx_bytes))
        .await?;
    let cold_cache = Arc::new(
        FoyerBlockCache::open(FoyerCacheConfig {
            name: "cold-s3-vx".into(),
            pool_kind: CachePoolKind::OlapS3Fifo,
            memory_capacity_bytes: 1024 * 1024,
            disk_capacity_bytes: 16 * 1024 * 1024,
            ..Default::default()
        })
        .await?,
    );
    s3_store.metrics().reset();
    let t_s3 = Instant::now();
    let vx_reader_s3 = Arc::new(CachedVortexReadAt::new(
        Arc::clone(&s3_store),
        Arc::clone(&cold_cache),
        vx_path.clone(),
        Some(vx_size),
    ));
    let vx_file_s3 = vx_sess
        .open_options()
        .with_file_size(vx_size)
        .open_read(vx_reader_s3)
        .await?;
    let _: Vec<_> = vx_file_s3
        .scan()?
        .with_filter(pred)
        .into_array_stream()?
        .try_collect()
        .await?;
    let vx_s3_sel_ms = t_s3.elapsed().as_secs_f64() * 1000.0;
    let vx_s3_gets = s3_store.metrics().snapshot().gets;

    format_comparison.push(FormatComparisonRow {
        format: "Vortex 0.97 (BtrBlocks + ZonedLayout)".into(),
        rows: num_rows,
        file_size_bytes: vx_size,
        write_ms: vx_write_ms,
        write_rows_per_sec: num_rows as f64 / (vx_write_ms / 1000.0),
        hot_full_scan_ms: vx_hot_full_ms,
        hot_selective_scan_ms: vx_hot_sel_ms,
        s3_sim_selective_scan_ms: vx_s3_sel_ms,
        s3_sim_gets: vx_s3_gets,
    });

    // 1B. Parquet Zstd Default vs Parquet Tuned (No-Dict, 64KiB Page, Page Stats)
    for (label, tuned, path_str) in [
        ("Parquet Zstd (Default)", false, "bench/default.parquet"),
        ("Parquet Zstd (Tuned: 64KiB Page Index, No-Dict)", true, "bench/tuned.parquet"),
    ] {
        let pq_path = ObjectPath::from(path_str);
        let tw = Instant::now();
        let pq_size = write_parquet_batches(
            &store,
            &pq_path,
            Arc::clone(&schema),
            std::slice::from_ref(&batch),
            tuned,
        )
        .await?;
        let pq_write_ms = tw.elapsed().as_secs_f64() * 1000.0;

        // Register store on DataFusion SessionContext for hot (in-memory) scan
        let ctx = SessionContext::new();
        let url = Url::parse("asura://bench/")?;
        ctx.runtime_env()
            .register_object_store(&url, Arc::clone(&store) as Arc<dyn object_store::ObjectStore>);
        ctx.register_parquet(
            "pq_tbl",
            format!("asura://bench/{path_str}"),
            ParquetReadOptions::default(),
        )
        .await?;

        // Warm once
        let _ = ctx.sql("SELECT * FROM pq_tbl").await?.collect().await?;
        let th_full = Instant::now();
        let full_pq = ctx.sql("SELECT * FROM pq_tbl").await?.collect().await?;
        let pq_hot_full_ms = th_full.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            full_pq.iter().map(|b| b.num_rows()).sum::<usize>(),
            num_rows
        );

        let th_sel = Instant::now();
        let sel_pq = ctx
            .sql("SELECT * FROM pq_tbl WHERE bucket = 7")
            .await?
            .collect()
            .await?;
        let pq_hot_sel_ms = th_sel.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sel_pq.iter().map(|b| b.num_rows()).sum::<usize>(), sel_rows);

        // Simulated S3 RTT selective scan for Parquet
        let (pq_bytes, _) = store.get_bytes(&pq_path).await?;
        s3_store
            .put(&pq_path, object_store::PutPayload::from(pq_bytes))
            .await?;
        let s3_ctx = SessionContext::new();
        s3_ctx.runtime_env().register_object_store(
            &url,
            Arc::clone(&s3_store) as Arc<dyn object_store::ObjectStore>,
        );
        s3_ctx
            .register_parquet(
                "pq_tbl",
                format!("asura://bench/{path_str}"),
                ParquetReadOptions::default(),
            )
            .await?;
        s3_store.metrics().reset();
        let ts3 = Instant::now();
        let _ = s3_ctx
            .sql("SELECT * FROM pq_tbl WHERE bucket = 7")
            .await?
            .collect()
            .await?;
        let pq_s3_sel_ms = ts3.elapsed().as_secs_f64() * 1000.0;
        let pq_s3_gets = s3_store.metrics().snapshot().gets;

        format_comparison.push(FormatComparisonRow {
            format: label.into(),
            rows: num_rows,
            file_size_bytes: pq_size,
            write_ms: pq_write_ms,
            write_rows_per_sec: num_rows as f64 / (pq_write_ms / 1000.0),
            hot_full_scan_ms: pq_hot_full_ms,
            hot_selective_scan_ms: pq_hot_sel_ms,
            s3_sim_selective_scan_ms: pq_s3_sel_ms,
            s3_sim_gets: pq_s3_gets,
        });
    }

    // 2. Iceberg v3 RoaringTreemap Deletion Vector Sweep across 0.1%..50% Tombstones
    let mut dv_sweep = Vec::new();
    for &pct in &[0.1_f64, 1.0, 5.0, 10.0, 15.0, 25.0, 50.0] {
        let del_count = ((num_rows as f64) * (pct / 100.0)).round() as u64;
        let mut dv = RoaringTreemap::new();
        let step = (num_rows as u64 / del_count.max(1)).max(1);
        for k in 0..del_count {
            dv.insert((k * step).min(num_rows as u64 - 1));
        }
        let dv_blob = DeletionVectorBlob {
            delete_seq: 1,
            deleted_rows: dv.clone(),
        };
        let dv_bytes = dv_blob.encode()?;

        // Pushdown scan (Selection::ExcludeRoaring BEFORE decompression)
        let t_push = Instant::now();
        let pushed_batches = scan_vortex_to_batches(
            Arc::clone(&store),
            Arc::clone(&cache),
            &vx_path,
            vx_size,
            Arc::clone(&schema),
            Some(&dv),
            &vx_sess,
        )
        .await?;
        let push_ms = t_push.elapsed().as_secs_f64() * 1000.0;
        let kept_rows: usize = pushed_batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(kept_rows as u64, num_rows as u64 - dv.len());

        // Post-scan filter baseline (decompress all rows then filter by row_id)
        let t_post = Instant::now();
        let all_batches = scan_vortex_to_batches(
            Arc::clone(&store),
            Arc::clone(&cache),
            &vx_path,
            vx_size,
            Arc::clone(&schema),
            None,
            &vx_sess,
        )
        .await?;
        let mut row_offset = 0u64;
        for b in all_batches {
            let ids_col = b.column(0).as_primitive::<Int64Type>();
            let mask_vec: Vec<bool> = (0..b.num_rows())
                .map(|i| {
                    let _ = ids_col.value(i);
                    !dv.contains(row_offset + i as u64)
                })
                .collect();
            let mask = arrow_array::BooleanArray::from(mask_vec);
            let _ = datafusion::arrow::compute::filter_record_batch(&b, &mask)?;
            row_offset += b.num_rows() as u64;
        }
        let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;

        let live_frac = 1.0 - (dv.len() as f64 / num_rows as f64);
        dv_sweep.push(DeletionVectorSweepRow {
            tombstone_pct: pct,
            deleted_rows: dv.len(),
            dv_blob_bytes: dv_bytes.len(),
            pushdown_scan_ms: push_ms,
            post_filter_scan_ms: post_ms,
            pushdown_speedup: post_ms / push_ms.max(0.001),
            read_amplification: 1.0 / live_frac.max(0.01),
        });
    }

    // 3. Bidirectional Range Coalescing Sweep (64 KiB .. 4 MiB) over 256 Fragmented Reads
    let mut coalescing = Vec::new();
    let mut frag_ranges: Vec<Range<u64>> = Vec::with_capacity(256);
    let mut cursor = 0u64;
    for i in 0..256u64 {
        let sz = 16 * 1024 + (i % 4) * 4 * 1024;
        let gap = 4 * 1024 + (i % 3) * 4 * 1024;
        frag_ranges.push(cursor..(cursor + sz));
        cursor += sz + gap;
    }
    let useful_bytes: u64 = frag_ranges.iter().map(|r| r.end - r.start).sum();

    for &span_kib in &[64u64, 256, 1024, 4096] {
        let coalescer = RangeCoalescer::new(64 * 1024, span_kib * 1024, 0.35);
        let plan = coalescer.plan(&frag_ranges);
        let fetched: u64 = plan
            .iter()
            .map(|b| b.fetch_range.end - b.fetch_range.start)
            .sum();
        let waste_pct = (fetched.saturating_sub(useful_bytes) as f64 / fetched.max(1) as f64) * 100.0;
        let cost_per_1m_raw_reads = (plan.len() as f64 / frag_ranges.len() as f64)
            * 1000.0
            * StorageTierProfile::S3Standard.get_cost_per_1k_usd();

        coalescing.push(CoalesceSpanRow {
            max_span_kib: span_kib,
            raw_range_requests: frag_ranges.len(),
            coalesced_gets: plan.len(),
            get_reduction_factor: frag_ranges.len() as f64 / plan.len().max(1) as f64,
            useful_bytes,
            fetched_bytes: fetched,
            waste_pct,
            modeled_s3_get_cost_per_1m_reqs_usd: cost_per_1m_raw_reads,
        });
    }

    // 4. Deterministic Tantivy 0.27 Puffin Index vs Full-Column Substring Scan
    let log_col = batch.column(4).as_string::<i32>();
    let tv_blob = TantivySidecarIndex::build_blob(
        (0..batch.num_rows()).map(|i| (i as u64, log_col.value(i))),
    )?;
    let tv_bytes = tv_blob.data.len();

    let t_tv_cold = Instant::now();
    let tv_searcher = CachedTantivySearcher::open_from_blob(&tv_blob.data)?;
    let tv_hits = tv_searcher.search_row_ids("critical_timeout_77")?;
    let tv_cold_ms = t_tv_cold.elapsed().as_secs_f64() * 1000.0;

    // Warm cached searcher across 50 queries
    let t_tv_warm = Instant::now();
    for _ in 0..50 {
        let _ = tv_searcher.search_row_ids("critical_timeout_77")?;
    }
    let tv_cached_ms = (t_tv_warm.elapsed().as_secs_f64() * 1000.0) / 50.0;

    let t_scan = Instant::now();
    let mut scan_hits = 0u64;
    for _ in 0..50 {
        let mut c = 0u64;
        for i in 0..log_col.len() {
            if log_col.value(i).contains("critical_timeout_77") {
                c += 1;
            }
        }
        scan_hits = c;
    }
    let scan_ms = (t_scan.elapsed().as_secs_f64() * 1000.0) / 50.0;
    assert_eq!(tv_hits.len(), scan_hits);

    Ok(OlapVortexBenchReport {
        format_comparison,
        dv_sweep,
        coalescing,
        tantivy: TantivyVsScanRow {
            num_rows,
            matched_rows: tv_hits.len(),
            tantivy_index_bytes: tv_bytes,
            tantivy_cold_open_and_search_ms: tv_cold_ms,
            tantivy_cached_search_ms: tv_cached_ms,
            full_scan_like_ms: scan_ms,
            cached_speedup: scan_ms / tv_cached_ms.max(0.0001),
        },
    })
}
