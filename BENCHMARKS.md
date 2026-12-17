# AzuraDB Benchmark Report (HTAP + Multimodal Vector, BM25 & GraphRAG)

All benchmarks below were executed in `--release` (`mimalloc` global allocator) and exported verbatim to [`benchmark_results.json`](benchmark_results.json).

- **Environment:** Linux `7.3.5-2-cachyos` x86_64 · Intel Core Ultra 5 225H (14 CPUs) · 15 GiB RAM · `rustc 1.100.0`
- **Command:** `cargo run --release -p asura-bench -- --json-out benchmark_results.json`

---

## Part 1: Core Disaggregated HTAP Benchmarks (`[1/6]` – `[5/6]`)

### [1/6] Write & Commit Plane: Consolidated WAL vs. Per-Shard & Storage Tiers
Modeled monthly API costs assume sustained **50,000 TPS** (object-store PUT pricing tiers as modeled in [`crates/asura-bench/src/bench_wal.rs`](crates/asura-bench/src/bench_wal.rs) and [`crates/asura-storage/src/object_store_ext.rs`](crates/asura-storage/src/object_store_ext.rs)). S3 RTT rows inject configured async network latency over an in-memory object store.

| Mode | Throughput (TPS) | p50 (ms) | p99 (ms) | PUTs / 1k Tx | LZ4 Ratio | Modeled 50k TPS $/mo |
|---|---:|---:|---:|---:|---:|---:|
| Per-Shard (8 Independent Streams) | 5,146 | 6.21 | 6.75 | 123.9 | 1.00× | \$80,271 |
| Consolidated (1 Stream, 5 ms) | 5,015 | 6.49 | 6.80 | 31.2 | 11.50× | \$2,592 |
| Consolidated (1 Stream, 2 ms) | 10,419 | 3.10 | 3.39 | 31.2 | 11.45× | \$6,480 |
| Consolidated Dual-AZ Express (5 ms) | 5,039 | 6.48 | 6.86 | 31.2 | 11.50× | \$1,172 |
| Consolidated S3 Standard (Sim RTT 22 ms) | 1,081 | 29.65 | 30.30 | 31.2 | 14.35× | \$2,592 |
| Consolidated S3 Express 2-AZ (Sim RTT 4.5 ms) | 2,677 | 11.74 | 13.00 | 31.2 | 14.12× | \$1,172 |
| **Consolidated Local NVMe `fdatasync` (0.5 ms)** | **20,503** | **1.14** | **2.29** | **31.2** | **15.18×** | **\$0** |

- **Cold WAL Replay:** `4,096` transactions replayed in `4.17 ms` (**`981,398 tx/s`**).

---

### [2/6] Primary-Key Layout & Multi-Shard OCC Contention

| PK Strategy (20,000 keys, 8 shards) | Min Shard | Max Shard | Skew Ratio | Recent SST Blocks (500 reads) | Cache Hit Rate |
|---|---:|---:|---:|---:|---:|
| Sequential (`BIGSERIAL`) | 0 | 20,000 | 8.00 | 6 | 98.6% |
| Random `UUIDv4` | 2,461 | 2,590 | 1.04 | 50 | 94.2% |
| **Bucketed `UUIDv7` (64 buckets)** | **2,111** | **3,233** | **1.29** | **47** | **94.5%** |

| OCC Contention Workload | Shards / Tx | Committed | Abort `40001` Rate | Throughput (TPS) |
|---|---:|---:|---:|---:|
| Single-Shard Uniform (1M keys) | 1 | 4,800 / 4,800 | 0.00% | 12,389 |
| Multi-Shard Forwarded 2PC Uniform (1M keys) | 3 | 4,800 / 4,800 | 0.00% | 12,382 |
| Multi-Shard Forwarded 2PC Hot Contention (32 keys) | 2 | 1,495 / 4,800 | 68.85% | 8,351 |

---

### [3/6] OLTP FastPlan Bypass vs. DataFusion Planner & SST Filters

| Point Lookup Path | Throughput (QPS) | p50 (ms) | p99 (ms) | mean (ms) |
|---|---:|---:|---:|---:|
| DataFusion Full Planner (4 partitions) | 180 | 4.891 | 9.047 | 5.565 |
| DataFusion Single-Partition Reused Ctx | 170 | 6.243 | 7.567 | 5.865 |
| **AsuraDB FastPlan Bypass (In-Process + `foyer`)** | **27,782** | **0.035** | **0.057** | **0.035** |
| **End-to-End TCP `pgwire` FastPlan** | **13,459** | **0.071** | **0.160** | **0.074** |

| SST Filter (200,000 keys) | Size (Bytes) | Bits / Key | Empirical FPR | Build (ms) | Probe Rate (M/s) |
|---|---:|---:|---:|---:|---:|
| L0 Blocked Bloom (`10` bits/key) | 250,048 | 10.00 | 1.158% | 1.47 | 63.44 |
| L1 Compact Ribbon (`GF(2)` 7-bit) | 191,625 | 7.67 | 0.750% | 46.81 | 32.29 |

---

### [4/6] OLAP Storage: Vortex 0.97 vs. Parquet, Roaring DVs, Coalescing & Tantivy Boolean

#### Columnar Format Comparison (100,000 rows)
| Format | Size (KB) | Write (ms) | Hot Full Scan (ms) | Hot Selective Scan (ms) | Sim S3 Selective Scan (ms) | S3 GETs |
|---|---:|---:|---:|---:|---:|---:|
| **Vortex 0.97 (`BtrBlocks` + `ZonedLayout`)** | **366.6** | **11.87** | **2.26** | **0.62** | **41.82** | **2** |
| Parquet Zstd (Default) | 428.0 | 12.91 | 2.46 | 2.71 | 45.07 | 5 |
| Parquet Zstd (Tuned: 64 KiB Page Index, No-Dict) | 450.5 | 27.08 | 9.49 | 6.15 | 293.64 | 65 |

#### Iceberg v3 Puffin `RoaringTreemap` Deletion Vector Pushdown (`Selection::ExcludeRoaring`)
| Tombstone % | Deleted Rows | DV Blob Bytes | Pushdown Scan (ms) | Post-Filter Scan (ms) | Speedup | Read Amp |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1% | 100 | 244 | 3.73 | 9.18 | 2.47× | 1.00× |
| 1.0% | 1,000 | 2,044 | 3.34 | 7.52 | 2.25× | 1.01× |
| 5.0% | 5,000 | 10,044 | 3.52 | 8.44 | 2.40× | 1.05× |
| 10.0% | 10,000 | 15,128 | 3.26 | 6.23 | 1.91× | 1.11× |
| 15.0% | 15,000 | 16,390 | 2.69 | 5.35 | 1.99× | 1.18× |
| 25.0% | 25,000 | 16,428 | 2.72 | 5.55 | 2.04× | 1.33× |
| 50.0% | 50,000 | 16,428 | 2.06 | 4.09 | 1.99× | 2.00× |

#### Range Coalescing & Tantivy Boolean Sidecar (100k rows)
- **RangeCoalescer (256 raw ranges):** At `1,024 KiB` max span, coalesces to `8` GETs (**`32.0×` GET reduction**, `26.1%` read-ahead waste, `\$0.01/1M` raw requests modeled cost).
- **Tantivy Sidecar (`100,000` rows, `20` matches, `1,986,885 B`):** Cold open + search `1.89 ms` · Cached search `0.017 ms` vs full scan `0.164 ms` (**`9.51×` faster**).

---

### [5/6] HTAP Isolation, Wire Protocols & DBSP Incremental View Maintenance

| Isolation Scenario | OLTP QPS | OLTP p50 (ms) | OLTP p99 (ms) | Concurrent OLAP Scans | Zero-Lag Fresh? |
|---|---:|---:|---:|---:|:---:|
| OLTP Solo (`OltpSieve` + FastPlan) | 896 | 0.886 | 3.009 | 0 | `true` |
| OLTP Under 4 Concurrent Saturating OLAP Scans | 626 | 1.445 | 2.957 | 4,006 | `true` |

- **Wire Protocol Transfer (`15,001` rows):** Arrow Flight SQL (2 MiB IPC) `42.50 ms` (**`352,985 rows/s`**) vs. PostgreSQL `pgwire` v3 (`DataRow`) `81.54 ms` (**`183,977 rows/s`**).
- **DBSP Z-Set IVM vs. Full Merge-on-Read SQL `GROUP BY`:** Incremental update + instant read **`1.01 us`** mean (`1 us` p99, `200` ops) vs. full SQL re-aggregation **`1,801.10 us`** mean (`2,869 us` p99, `10` ops).

---

## Part 2: Multimodal Vector, Ranked BM25 & GraphRAG Benchmarks (`[6/6]`)

### Vector Index Comparison: `SPFresh` (`LIRE` + SQ8) vs. `HNSW` vs. `Static IVF-SQ8`
Dataset: `10,000` base 64-d vectors (`32` clusters) + `2,000` skewed streaming appends localized around cluster 0, evaluated at top-10 with `2%` deleted vectors masked via `RoaringTreemap`. Modeled cold S3 p50 assumes `40 ms` sequential hop RTT for pointer-chasing cold HNSW pages vs. `2 RTT × 55 ms` for SPFresh centroid header + coalesced posting range GETs.

| Index Type | Build (ms) | Footprint (KB) | Warm QPS | Warm p50 (us) | Warm p99 (us) | Recall@10 | Avg GETs | Modeled S3 Cold p50 | Skew Max Posting | Skew p99 (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact SIMD Linear Scan | 0.0 | 2,500.0 | 1,366 | 729 | 941 | 1.000 | 1.0 | 79.4 ms | 12,000 | 941 |
| HNSW (`M=16, ef=64`) | 794.0 | 5,308.3 | 11,413 | 84 | 161 | 0.824 | 17.0 | 680.6 ms | — | 245 |
| Static IVF-SQ8 (`nprobe=6`) | 1,987.1 | 664.0 | 6,893 | 140 | 209 | 0.992 | 7.0 | 110.0 ms | **1,405** | 609 |
| **SPFresh SQ8 + Vortex Rerank (`LIRE`)** | **1,774.1** | **880.2** | **6,710** | **146** | **206** | **0.996** | 47.0\* | **110.0 ms** | **128** | **227** |
| SPFresh Puffin Range-Read Decoder | 1,774.1 | 880.2 | 4,585 | 216 | 302 | 0.996 | 7.0 | 110.0 ms | 128 | 227 |

*\*Note: `47.0` remote GET count in `SPFresh SQ8 + Vortex Rerank` reflects unbatched per-candidate lookup calls in the micro-benchmark harness; the range-read path probes `1` centroid header + `6` posting lists (`7.0` GETs across 2 network RTTs).*  
- **`LIRE` Dynamic Splits Under Skew:** Triggered **`43` localized posting splits**, capping max posting size at **`128`** (vs **`1,405`** unsplit bottleneck in Static IVF-SQ8) and keeping skewed tail latency flat (**`227 us`** p99 vs `609 us`).

---

### Tantivy BM25 Full-Text & End-to-End Zero-Lag Hybrid RRF
Evaluated over `8,000` tokenized documents (`Cached` / `Cold` / `Linear`) and `2,600` multi-tier nodes (`2,500` cold Vortex + `100` live Hot WAL rows) for end-to-end RRF.

| BM25 / Hybrid Mode | Docs | QPS | p50 (us) | p95 (us) | p99 (us) |
|---|---:|---:|---:|---:|---:|
| **Tantivy Cached BM25 `TopDocs` + Roaring DV** | **8,000** | **29,262** | **34** | **48** | **74** |
| Tantivy Cold Puffin Open + BM25 `TopDocs` | 8,000 | 2,453 | 402 | 424 | 518 |
| Linear Tokenize + Okapi BM25 Scan (no index) | 8,000 | 93 | 10,959 | 11,439 | 11,455 |
| End-to-End Hybrid RRF (Cold Vortex SPFresh+BM25 + Hot WAL) | 2,600 | 374 | 2,643 | 4,057 | 4,259 |

---

### Native Property Graph & Single-Snapshot Hybrid GraphRAG
Evaluated over **`2,600` nodes (`2,500` cold Vortex + `100` hot WAL)** and **`10,100` edges (`10,000` cold Vortex CSR + `100` hot WAL)**.

| Graph / Hybrid GraphRAG Operation | QPS | p50 (us) | p95 (us) | p99 (us) | Avg Visited |
|---|---:|---:|---:|---:|---:|
| 1-Hop Neighbors (Covering `OUT` Index + Vortex CSR) | 529 | 1,802 | 2,225 | 3,493 | 5.0 |
| 2-Hop `RoaringTreemap` BFS Traversal | 281 | 3,541 | 3,837 | 3,953 | 21.0 |
| Shortest Path (up to 4 hops, single snapshot) | 154 | 7,039 | 7,691 | 8,351 | 0.3 |
| Hybrid GraphRAG (SPFresh+BM25 RRF -> 2-Hop BFS w/ Node Hydration) | 14 | 71,359 | 92,671 | 98,559 | 66.9 |
