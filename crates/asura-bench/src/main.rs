mod bench_htap_isolation;
mod bench_keys_occ;
mod bench_multimodal;
mod bench_olap_vortex;
mod bench_oltp_fastpath;
mod bench_wal;
mod metrics;

use std::path::PathBuf;

use clap::Parser;
use mimalloc::MiMalloc;
use serde::{Deserialize, Serialize};

use bench_htap_isolation::{HtapBenchReport, run_htap_isolation_benchmarks};
use bench_keys_occ::{KeysOccBenchReport, run_keys_and_occ_benchmarks};
use bench_multimodal::{MultimodalBenchReport, run_multimodal_benchmarks};
use bench_olap_vortex::{OlapVortexBenchReport, run_olap_vortex_benchmarks};
use bench_oltp_fastpath::{OltpFastPathBenchReport, run_oltp_fastpath_benchmarks};
use bench_wal::{WalBenchReport, run_wal_benchmarks};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Debug, Parser)]
#[command(name = "asura-bench", about = "AsuraDB Disaggregated HTAP Benchmark Suite")]
struct Cli {
    #[arg(long, default_value_t = false)]
    quick: bool,
    #[arg(long)]
    json_out: Option<PathBuf>,
    #[arg(long, default_value = "all")]
    suite: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct FullBenchReport {
    wal: Option<WalBenchReport>,
    keys_occ: Option<KeysOccBenchReport>,
    oltp_fastpath: Option<OltpFastPathBenchReport>,
    olap_vortex: Option<OlapVortexBenchReport>,
    htap_isolation: Option<HtapBenchReport>,
    multimodal: Option<MultimodalBenchReport>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let run_all = cli.suite == "all";

    let mut report = FullBenchReport {
        wal: None,
        keys_occ: None,
        oltp_fastpath: None,
        olap_vortex: None,
        htap_isolation: None,
        multimodal: None,
    };

    if run_all || cli.suite == "wal" {
        println!("\n=== [1/5] Write & Commit Plane: Consolidated WAL vs Per-Shard & Tiers ===");
        let r = run_wal_benchmarks(cli.quick).await?;
        print_wal(&r);
        report.wal = Some(r);
    }

    if run_all || cli.suite == "keys" {
        println!("\n=== [2/5] Primary-Key Layout (Seq vs UUIDv4 vs Bucketed-UUIDv7) & Multi-Shard OCC ===");
        let r = run_keys_and_occ_benchmarks(cli.quick).await?;
        print_keys_occ(&r);
        report.keys_occ = Some(r);
    }

    if run_all || cli.suite == "oltp" {
        println!("\n=== [3/5] OLTP Point-Lookup FastPlan Bypass vs DataFusion + Bloom/Ribbon Filters ===");
        let r = run_oltp_fastpath_benchmarks(cli.quick).await?;
        print_oltp(&r);
        report.oltp_fastpath = Some(r);
    }

    if run_all || cli.suite == "olap" {
        println!("\n=== [4/5] OLAP Storage: Vortex 0.97 vs Tuned Parquet, Roaring DVs, Coalescing & Tantivy ===");
        let r = run_olap_vortex_benchmarks(cli.quick).await?;
        print_olap(&r);
        report.olap_vortex = Some(r);
    }

    if run_all || cli.suite == "htap" {
        println!("\n=== [5/6] Concurrent HTAP Isolation, Zero-Lag Freshness, DBSP IVM & Flight vs pgwire ===");
        let r = run_htap_isolation_benchmarks(cli.quick).await?;
        print_htap(&r);
        report.htap_isolation = Some(r);
    }

    if run_all || cli.suite == "multimodal" {
        println!("\n=== [6/6] Multimodal: SPFresh vs HNSW vs IVF-SQ8, Tantivy BM25 & GraphRAG ===");
        let r = run_multimodal_benchmarks(cli.quick).await?;
        print_multimodal(&r);
        report.multimodal = Some(r);
    }

    if let Some(out) = &cli.json_out {
        std::fs::write(out, serde_json::to_string_pretty(&report)?)?;
        println!("\nSaved full JSON report to {}", out.display());
    }

    Ok(())
}

fn print_wal(r: &WalBenchReport) {
    println!(
        "{:<44} | {:>9} | {:>8} | {:>8} | {:>8} | {:>9} | {:>12}",
        "Mode", "TPS", "p50(ms)", "p99(ms)", "PUT/1kTx", "LZ4Ratio", "50kTPS $/mo"
    );
    println!("{}", "-".repeat(114));
    for row in &r.rows {
        println!(
            "{:<44} | {:>9.0} | {:>8.2} | {:>8.2} | {:>8.1} | {:>9.2} | ${:>11.0}",
            row.mode,
            row.throughput_tps,
            row.latency.p50_us as f64 / 1000.0,
            row.latency.p99_us as f64 / 1000.0,
            row.puts_per_1k_tx,
            row.compression_ratio,
            row.modeled_monthly_api_cost_at_50k_tps_usd,
        );
    }
    println!(
        "Cold WAL Replay: {} txs in {:.2} ms ({:.0} tx/s)",
        r.cold_replay_txs, r.cold_replay_ms, r.cold_replay_tx_per_sec
    );
}

fn print_keys_occ(r: &KeysOccBenchReport) {
    println!(
        "{:<30} | {:>10} | {:>10} | {:>10} | {:>12} | {:>10}",
        "PK Strategy", "MinShard", "MaxShard", "SkewRatio", "RecentGETs", "CacheHit%"
    );
    println!("{}", "-".repeat(98));
    for k in &r.key_strategies {
        println!(
            "{:<30} | {:>10} | {:>10} | {:>10.2} | {:>12} | {:>9.1}%",
            k.strategy,
            k.min_shard_keys,
            k.max_shard_keys,
            k.shard_skew_ratio,
            k.sst_blocks_touched_for_recent_500_reads,
            k.cache_hit_rate_on_working_set * 100.0
        );
    }
    println!();
    println!(
        "{:<42} | {:>7} | {:>9} | {:>9} | {:>10}",
        "OCC Workload", "Shards", "Committed", "40001(%)", "TPS"
    );
    println!("{}", "-".repeat(90));
    for o in &r.occ_contention {
        println!(
            "{:<42} | {:>7} | {:>9} | {:>8.2}% | {:>10.0}",
            o.workload, o.shards_per_tx, o.committed, o.conflict_rate_pct, o.throughput_tps
        );
    }
}

fn print_oltp(r: &OltpFastPathBenchReport) {
    println!(
        "{:<46} | {:>10} | {:>9} | {:>9} | {:>9}",
        "Point Lookup Path", "QPS", "p50(ms)", "p99(ms)", "mean(ms)"
    );
    println!("{}", "-".repeat(96));
    for p in &r.point_lookups {
        println!(
            "{:<46} | {:>10.0} | {:>9.3} | {:>9.3} | {:>9.3}",
            p.path_name,
            p.throughput_qps,
            p.latency.p50_us as f64 / 1000.0,
            p.latency.p99_us as f64 / 1000.0,
            p.latency.mean_us / 1000.0,
        );
    }
    println!();
    println!(
        "{:<34} | {:>11} | {:>8} | {:>8} | {:>8} | {:>11}",
        "Filter Type", "Bytes", "Bits/Key", "FPR(%)", "Build(ms)", "Probe(M/s)"
    );
    println!("{}", "-".repeat(98));
    for f in &r.filters {
        println!(
            "{:<34} | {:>11} | {:>8.2} | {:>8.3} | {:>8.2} | {:>11.2}",
            f.filter_type,
            f.memory_bytes,
            f.bits_per_key,
            f.empirical_fpr_pct,
            f.build_ms,
            f.probe_mops,
        );
    }
}

fn print_olap(r: &OlapVortexBenchReport) {
    println!(
        "{:<50} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Format", "Size(KB)", "Write(ms)", "HotFull", "HotSel", "S3Sel(ms)"
    );
    println!("{}", "-".repeat(110));
    for f in &r.format_comparison {
        println!(
            "{:<50} | {:>10.1} | {:>9.2} | {:>9.2} | {:>9.2} | {:>9.2}",
            f.format,
            f.file_size_bytes as f64 / 1024.0,
            f.write_ms,
            f.hot_full_scan_ms,
            f.hot_selective_scan_ms,
            f.s3_sim_selective_scan_ms,
        );
    }
    println!();
    println!(
        "{:<10} | {:>10} | {:>11} | {:>11} | {:>10} | {:>9}",
        "Tomb%", "DVBytes", "PushScanMs", "PostFiltMs", "Speedup", "ReadAmp"
    );
    println!("{}", "-".repeat(75));
    for d in &r.dv_sweep {
        println!(
            "{:<10.1} | {:>10} | {:>11.2} | {:>11.2} | {:>9.2}x | {:>8.2}x",
            d.tombstone_pct,
            d.dv_blob_bytes,
            d.pushdown_scan_ms,
            d.post_filter_scan_ms,
            d.pushdown_speedup,
            d.read_amplification,
        );
    }
    println!();
    println!(
        "{:<12} | {:>10} | {:>12} | {:>10} | {:>8} | {:>12}",
        "Span(KiB)", "RawRanges", "CoalescedGET", "Reduction", "Waste%", "$/1M RawReq"
    );
    println!("{}", "-".repeat(78));
    for c in &r.coalescing {
        println!(
            "{:<12} | {:>10} | {:>12} | {:>9.1}x | {:>7.1}% | ${:>10.2}",
            c.max_span_kib,
            c.raw_range_requests,
            c.coalesced_gets,
            c.get_reduction_factor,
            c.waste_pct,
            c.modeled_s3_get_cost_per_1m_reqs_usd,
        );
    }
    println!(
        "\nTantivy Text Index ({} rows, {} matches, {} B): ColdOpen={:.2} ms | CachedSearch={:.3} ms vs FullScan={:.3} ms ({:.2}x faster)",
        r.tantivy.num_rows,
        r.tantivy.matched_rows,
        r.tantivy.tantivy_index_bytes,
        r.tantivy.tantivy_cold_open_and_search_ms,
        r.tantivy.tantivy_cached_search_ms,
        r.tantivy.full_scan_like_ms,
        r.tantivy.cached_speedup,
    );
}

fn print_htap(r: &HtapBenchReport) {
    println!(
        "{:<50} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Isolation Scenario", "OLTP QPS", "p50(ms)", "p99(ms)", "OLAPScans", "Fresh?"
    );
    println!("{}", "-".repeat(110));
    for i in &r.isolation {
        println!(
            "{:<50} | {:>9.0} | {:>9.3} | {:>9.3} | {:>9} | {:>8}",
            i.scenario,
            i.oltp_qps,
            i.oltp_latency.p50_us as f64 / 1000.0,
            i.oltp_latency.p99_us as f64 / 1000.0,
            i.concurrent_olap_scans,
            i.zero_lag_freshness_verified,
        );
    }
    println!();
    for w in &r.wire_protocols {
        println!(
            "Wire Protocol [{:<43}]: {} rows in {:.2} ms ({:.0} rows/s)",
            w.protocol, w.rows_transferred, w.elapsed_ms, w.throughput_rows_per_sec
        );
    }
    println!();
    for m in &r.ivm_vs_full_scan {
        println!(
            "IVM Comparison [{:<46}]: mean={:.2} us, p99={} us ({} ops)",
            m.mode, m.mean_us, m.p99_us, m.ops_or_queries
        );
    }
}

fn print_multimodal(r: &MultimodalBenchReport) {
    println!(
        "{:<54} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>9}",
        "Vector Index", "Size(KB)", "WarmQPS", "p50(us)", "Rec@10", "S3GETs", "Cold(ms)", "SkewMaxL"
    );
    println!("{}", "-".repeat(126));
    for v in &r.vector_comparison {
        println!(
            "{:<54} | {:>8.1} | {:>8.0} | {:>8} | {:>6.3} | {:>8.1} | {:>8.1} | {:>9}",
            v.index_type,
            v.footprint_kb,
            v.warm_qps,
            v.warm_p50_us,
            v.recall_at_10,
            v.avg_remote_gets,
            v.modeled_s3_cold_p50_ms,
            v.max_posting_after_skew,
        );
    }
    println!(
        "SPFresh LIRE dynamic splits triggered under skewed appends: {}\n",
        r.spfresh_lire_splits_under_skew
    );
    println!(
        "{:<58} | {:>9} | {:>9} | {:>9}",
        "BM25 / Hybrid Mode", "QPS", "p50(us)", "p99(us)"
    );
    println!("{}", "-".repeat(94));
    for b in &r.bm25_and_hybrid {
        println!(
            "{:<58} | {:>9.0} | {:>9} | {:>9}",
            b.mode, b.qps, b.latency.p50_us, b.latency.p99_us
        );
    }
    println!();
    println!(
        "{:<58} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Graph / Hybrid GraphRAG Operation", "QPS", "p50(us)", "p99(us)", "AvgVisit"
    );
    println!("{}", "-".repeat(106));
    for g in &r.graph_and_graphrag {
        println!(
            "{:<58} | {:>9.0} | {:>9} | {:>9} | {:>9.1}",
            g.operation, g.qps, g.latency.p50_us, g.latency.p99_us, g.avg_visited
        );
    }
}
