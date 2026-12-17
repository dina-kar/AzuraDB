# AzuraDB (AsuraDB Engine)

**Serverless, Object-Storage-Native Multimodal HTAP Database in Rust.**  
Single disaggregated storage engine unifying **ACID OLTP**, **Columnar OLAP (Vortex 0.97 + DataFusion 56)**, **SPFresh Vector Search (`LIRE` + SQ8)**, **Tantivy BM25 Full-Text Search**, and **Native Property Graph / Hybrid GraphRAG** on top of S3-compatible object storage and NVMe caches.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

---

## Architecture Overview

AzuraDB implements the five-plane disaggregated architecture detailed in [`docs/Rust HTAP Object Storage Architecture.md`](docs/Rust%20HTAP%20Object%20Storage%20Architecture.md):

1. **Client & Query Plane (`crates/asura-compute`)**
   - **Dual wire protocols:** PostgreSQL v3 (`pgwire 0.43`) for low-latency transactional SQL & BI tools, and **Arrow Flight SQL (`arrow-flight 60.2`)** for high-throughput vectorized analytics (`352,985 rows/s` vs `183,977 rows/s` over `pgwire`).
   - **Two-Path Dispatcher (`TwoPathDispatcher`):** Normalized `FastPlan` bypasses DataFusion planner overhead for OLTP point lookups/writes (`27,782 QPS`, `0.035 ms` p50 in-process; `13,459 QPS`, `0.071 ms` p50 over TCP `pgwire`), falling back automatically to **DataFusion 56** for joins, aggregations, windowing, and multimodal UDTFs.
   - **3-Way Merge-on-Read Fusion (`HtapTableProvider`):** Combines cold L2 **Vortex 0.97** columnar files (with Iceberg v3 Puffin `RoaringTreemap` Deletion Vector pushdown via `Selection::ExcludeRoaring`) with hot L0/L1 SSTs and uncommitted-to-SST Hot WAL deltas anti-filtered via a `hashbrown` `DeletionIndex`.
   - **Compute Routing:** Consistent Hashing with Bounded Loads (CHBL) + deterministic Maglev routing.

2. **Transaction Commit & WAL Plane (`crates/asura-commit`)**
   - **Sharded OCC Adjudicator (`AdjudicatorCluster`):** Key-range partitioned optimistic concurrency control with Forwarded 2PC leases, `Write-Write`, opt-in `SERIALIZABLE` read-write validation, and foreign-key / graph-endpoint **`Write-Exists` (`ParentExistsAssertion`)** checks returning `SQLSTATE 40001`.
   - **Consolidated WAL (`ConsolidatedWalAggregator`):** Multiplexes concurrent transactions across shared shards into LZ4-compressed WAL frames (`11.45×–15.18×` compression), cutting S3 PUT count by ~4× and reducing modeled monthly 50k TPS WAL API cost from **$80,271/mo** (per-shard) to **$2,592/mo** (S3 Standard) or **$1,172/mo** (Dual-AZ Express). Supports Object Store WAL, Dual-AZ Express simulation, Local NVMe `fdatasync`, and cold replay (`981,398 tx/s`).

3. **Storage & Hybrid NVMe Cache Plane (`crates/asura-storage`)**
   - **`foyer 0.22.6` Hybrid Cache:** Isolated `OLTP_CACHE` (**Sieve** eviction) and `OLAP_CACHE` (**S3-FIFO** scan-resistant eviction) backed by `PsyncIoEngineConfig` (strictly avoiding `io_uring` per `foyer#1286`), paired with `RangeCoalescer` and `CachedVortexReadAt`.
   - **MVCC SSTables & Filters:** Bytewise `MvccKey` (`table_id | index_id | null_escaped_key | !commit_ts`), **Blocked Bloom** filters for L0 (`10.0` bits/key, `63.44 M probes/s`) and **GF(2) Compact Ribbon** filters for L1 (`7.67` bits/key, `0.750%` FPR).
   - **Puffin Sidecars (`PuffinFile`):**
     - `deletion-vector-v1`: `roaring::RoaringTreemap` row-position tombstones.
     - `tantivy-inverted-v1`: Serialized **Tantivy 0.27** inverted index segments serving ranked **BM25 (`TopDocs`)** full-text search.
     - `spfresh-vector-v1`: Object-storage-native **SPFresh** vector index with centroid router header + SQ8-quantized posting lists (`Sq8Quantizer`), byte-range reader, and `LIRE` dynamic split/merge rebalancing.

4. **Streaming Compaction, IVM & Maintenance Plane (`crates/asura-compact`)**
   - `MemtableFlusher` -> L0 SSTs, `CompactionCoordinator` (L0 -> L1 Ribbon SSTs, L1 -> L2 **Vortex 0.97** + Puffin sidecars, proactive partial compaction on tombstones), `DbspMaterializedView` incremental Z-Set maintenance (~`1.01 us` vs `1,801 us` full SQL re-aggregation), and **RFC-0026 `.boundary`** fence + active reader checkpoint lease GC (`BoundaryGarbageCollector`).

5. **Multimodal Search & Native Property Graph (`vector_index.rs`, `search.rs`, `graph.rs`, `table_functions.rs`)**
   - **Vector Search (`SPFresh`):** `6,710 QPS` (`146 us` p50), **0.996 recall@10**, **880.2 KB** index size (vs **5,308.3 KB** HNSW and `2,500.0 KB` raw fp32), and **43 `LIRE` local splits** keeping max posting size capped at **128** under heavy skewed appends (vs **1,405** for static IVF-SQ8).
   - **Full-Text Search (Tantivy BM25):** Ranked `TopDocs` BM25 scoring (`29,262 QPS`, `34 us` p50 cached) merged cleanly with `score_hot_bm25` over uncommitted-to-SST Hot WAL rows.
   - **Hybrid RRF Search:** Single-snapshot (`tau_start`) Reciprocal Rank Fusion over cold SPFresh + cold Tantivy + live Hot WAL/L0/L1 deltas.
   - **Property Graph & Hybrid GraphRAG:** Native `{graph}_nodes` (with BM25 + SPFresh) and `{graph}_edges` clustered in physical **Vortex CSR order** `(src_id, rel_type, dst_id)` with dual covering `OUT`/`IN` secondary indexes, ACID endpoint `ParentExistsAssertion` fences, `RoaringTreemap` multi-hop BFS / shortest path / 2-hop pattern matching, and unified-snapshot `hybrid_graph_rag`.

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| [`asura-core`](crates/asura-core) | `ClockProvider` (TrueTime / HLC / Batched TSO), bytewise `MvccKey`, `PrimaryKeyStrategy` (`BucketedUuidV7`), `TableSchema`, `ColumnType::Vector(dim)`, Arrow `FixedSizeList` conversion, tx records |
| [`asura-storage`](crates/asura-storage) | `InstrumentedObjectStore` & CAS gate, Blocked Bloom & Ribbon filters, `FoyerBlockCache` (`PsyncIoEngine`), `RangeCoalescer`, `SstWriter`/`SstReader`, sequenced manifests & RFC-0026 `.boundary`, Puffin DV / Tantivy BM25 / `SpFreshIndex` (+ `HnswIndex`, `IvfSq8Index`), Vortex 0.97 |
| [`asura-commit`](crates/asura-commit) | `AdjudicatorCluster` (Forwarded 2PC, `ParentExistsAssertion`, cold WAL replay, Tonic gRPC), `ConsolidatedWalAggregator` & `HotWalTail` (primary + covering secondary index ranges) |
| [`asura-compact`](crates/asura-compact) | `MemtableFlusher`, `CompactionCoordinator` (Vortex pivot + Puffin SPFresh/Tantivy sidecars, multi-table residual L1 handling), `DbspMaterializedView`, `BoundaryGarbageCollector` |
| [`asura-compute`](crates/asura-compute) | `AsuraEngine`, `TwoPathDispatcher` FastPlan bypass, `HtapTableProvider`, `search` (Vector/BM25/RRF), `graph` (CSR + `OUT`/`IN` + BFS/shortest path/GraphRAG), DataFusion 56 UDTFs, `pgwire` & Flight SQL servers |
| [`asura-server`](crates/asura-server) | Binary node runner (`mimalloc` global allocator), CAS gate validation, Deterministic Simulation Testing suite (`tests/dst_suite.rs`) |
| [`asura-bench`](crates/asura-bench) | 6-suite `--release` benchmark harness generating console tables and structured JSON ([`benchmark_results.json`](benchmark_results.json)) |

---

## SQL Usage Examples (pgwire & Arrow Flight SQL)

Standard OLTP & analytical SQL seamlessly composes with multimodal search and graph traversals through DataFusion 56 table-valued functions (`TableFunctionImpl`):

```sql
-- Vector similarity search (supports ARRAY[...] or '[...]' syntax; merges Cold SPFresh + Hot WAL)
SELECT id, body, _distance, _score
FROM vector_search('docs', ARRAY[0.91, 0.41, 0.0, 0.0], 10);

-- Ranked BM25 full-text search (Tantivy TopDocs + zero-lag Hot WAL scoring)
SELECT id, body, _score
FROM bm25_search('docs', 'spfresh roaring vortex', 10);

-- Hybrid Vector + BM25 Reciprocal Rank Fusion
SELECT id, body, _score, _vector_distance, _bm25_score
FROM hybrid_search('docs', 'serverless htap', ARRAY[0.91, 0.41, 0.0, 0.0], 10);

-- Native property graph traversals (dual OUT/IN SST indexes + Vortex CSR, pinned to one snapshot)
SELECT node_id, hop, via_rel, label
FROM graph_bfs('kg', 1, 3, 'out')
ORDER BY hop, node_id;

SELECT step, src_id, rel_type, dst_id, weight, total_weight
FROM graph_shortest_path('kg', 1, 20, 6, 'out');
```

---

## Build, Test & Benchmark

### Prerequisites
- Rust toolchain (`rustc 1.100+`, edition 2024)

### Run All Unit, Integration & DST Tests
```bash
cargo test --workspace
```
All 20 tests across all crates (`asura-core`, `asura-storage`, `asura-commit`, `asura-compact`, `asura-compute`, and `asura-server/tests/dst_suite.rs`) execute and pass with zero warnings.

### Start the Server
```bash
cargo run --release -p asura-server -- \
  --pg-bind 127.0.0.1:5432 \
  --flight-bind 127.0.0.1:50051 \
  --data-dir ./asura_data
```
*(Run `--cas-gate-only` to validate object-store conditional PUT `If-None-Match` / `If-Match` semantics first.)*

### Run Full Benchmarks
```bash
# Run all 6 suites and export JSON report
cargo run --release -p asura-bench -- --json-out benchmark_results.json

# Run individual suites: wal | keys | oltp | olap | htap | multimodal
cargo run --release -p asura-bench -- --suite multimodal --quick
```

---

## Headline Benchmark Highlights

Full tables and methodology live in [`BENCHMARKS.md`](BENCHMARKS.md) and [`benchmark_results.json`](benchmark_results.json) *(measured in `--release` on 14-core Intel Core Ultra 5 225H, Linux x86_64)*:

| Workload | Measured Result |
|---|---|
| **WAL Consolidation (S3 PUT Cost at 50k TPS)** | **\$2,592/mo** (S3 Std) / **\$1,172/mo** (Dual-AZ Express) vs **\$80,271/mo** per-shard (`11.45×–15.18×` LZ4 compression) |
| **Local NVMe WAL (`fdatasync`) & Cold Replay** | **20,503 TPS** (`1.14 ms` p50) · Cold WAL replay **981,398 tx/s** |
| **FastPlan Point Lookup Bypass** | **27,782 QPS** (`0.035 ms` p50) in-process · **13,459 QPS** (`0.071 ms` p50) via TCP `pgwire` (vs ~`170–180 QPS` DataFusion) |
| **Vortex 0.97 vs Tuned Parquet (100k rows)** | **366.6 KB** file size · **0.62 ms** hot selective scan (vs `2.71 ms` Default / `6.15 ms` Tuned Parquet) |
| **HTAP Isolation (OLTP + 4 Concurrent OLAP Scans)** | OLTP p99 unchanged: **3.009 ms** solo vs **2.957 ms** under **4,006** concurrent OLAP scans (`zero_lag_freshness = true`) |
| **DBSP Z-Set IVM vs Full Re-Aggregation** | **1.01 us** mean update+read vs **1,801.10 us** full Merge-on-Read `GROUP BY` |
| **SPFresh vs HNSW vs Static IVF-SQ8 (10k × 64-d)** | **880.2 KB** (`6.0×` smaller than HNSW) · **0.996 recall@10** · **146 us** p50 · Skew max posting bounded at **128** via **43 `LIRE` splits** (vs **1,405** IVF) |
| **Tantivy Cached BM25 + Roaring DV (8k docs)** | **29,262 QPS** (`34 us` p50, `74 us` p99) vs `93 QPS` (`10,959 us` p50) unindexed BM25 |
| **Property Graph & Hybrid GraphRAG (2.6k nodes / 10.1k edges)** | 1-hop covering index: **1.802 ms** p50 · 2-hop Roaring BFS: **3.541 ms** p50 · Hybrid GraphRAG: **71.36 ms** p50 |

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
