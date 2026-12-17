use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use object_store::path::Path as ObjectPath;
use roaring::RoaringTreemap;

use asura_compact::record_batch_to_rows;
use asura_core::{
    AsuraError, ColumnDef, ColumnType, CommitOutcome, CommitRequest, IndexId, IndexState,
    IsolationLevel, MutationOp, MvccKey, ParentExistsAssertion, Result, Row,
    SecondaryIndexDef, TableSchema, Timestamp, Value, VectorMetric,
};
use asura_storage::scan_vortex_to_batches;

use crate::engine::{AsuraEngine, TransactionSession, build_index_mutations};
use crate::search::{HotDeltaSnapshot, HybridSearchOptions, ScoredRow, collect_hot_deltas};

pub const GRAPH_OUT_INDEX_ID: IndexId = 1;
pub const GRAPH_IN_INDEX_ID: IndexId = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeDirection {
    Out,
    In,
    Both,
}

impl EdgeDirection {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "out" | "outgoing" => Ok(Self::Out),
            "in" | "incoming" => Ok(Self::In),
            "both" | "any" => Ok(Self::Both),
            _ => Err(AsuraError::InvalidArgument(format!(
                "invalid graph direction '{s}', expected 'out', 'in', or 'both'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphNode {
    pub node_id: i64,
    pub label: String,
    pub props: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphEdge {
    pub edge_id: i64,
    pub src_id: i64,
    pub rel_type: String,
    pub dst_id: i64,
    pub weight: f64,
    pub props: String,
}

#[derive(Debug, Clone)]
pub struct GraphHopNode {
    pub node_id: i64,
    pub hop: u32,
    pub via_edge: Option<GraphEdge>,
    pub node: Option<GraphNode>,
}

#[derive(Debug, Clone)]
pub struct GraphPath {
    pub node_ids: Vec<i64>,
    pub edges: Vec<GraphEdge>,
    pub total_weight: f64,
}

#[derive(Debug, Clone)]
pub struct GraphRagResult {
    pub tau_start: Timestamp,
    pub seeds: Vec<ScoredRow>,
    pub hops: Vec<GraphHopNode>,
    pub visited_count: usize,
}

pub fn nodes_table_name(graph: &str) -> String {
    format!("{graph}_nodes")
}

pub fn edges_table_name(graph: &str) -> String {
    format!("{graph}_edges")
}

#[inline]
fn encode_i64_pk(id: i64) -> Vec<u8> {
    ((id as u64) ^ (1u64 << 63)).to_be_bytes().to_vec()
}

#[inline]
fn node_id_to_roaring(id: i64) -> u64 {
    (id as u64) ^ (1u64 << 63)
}

#[inline]
fn encode_adj_prefix(endpoint_id: i64, rel_filter: Option<&str>) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + rel_filter.map(|r| r.len() + 1).unwrap_or(0));
    out.extend_from_slice(&((endpoint_id as u64) ^ (1u64 << 63)).to_be_bytes());
    out.push(0x1F);
    if let Some(rel) = rel_filter {
        out.extend_from_slice(rel.as_bytes());
        out.push(0x1F);
    }
    out
}

fn node_to_row(schema: &TableSchema, node: &GraphNode) -> Result<Row> {
    let mut values = vec![
        Value::Int64(node.node_id),
        Value::Utf8(node.label.clone()),
        Value::Utf8(node.props.clone()),
    ];
    if let Some(emb_col) = schema.columns.get(3) {
        match (&emb_col.col_type, &node.embedding) {
            (ColumnType::Vector(_), Some(v)) => values.push(Value::Vector(v.clone())),
            (ColumnType::Vector(_), None) => values.push(Value::Null),
            _ => {}
        }
    }
    Ok(Row::new(values))
}

fn row_to_node(row: &Row) -> Result<GraphNode> {
    let node_id = match row.values.first() {
        Some(Value::Int64(id)) => *id,
        _ => return Err(AsuraError::Storage("invalid graph node_id column".into())),
    };
    let label = match row.values.get(1) {
        Some(Value::Utf8(s)) => s.clone(),
        _ => String::new(),
    };
    let props = match row.values.get(2) {
        Some(Value::Utf8(s)) => s.clone(),
        _ => String::new(),
    };
    let embedding = match row.values.get(3) {
        Some(Value::Vector(v)) => Some(v.clone()),
        _ => None,
    };
    Ok(GraphNode {
        node_id,
        label,
        props,
        embedding,
    })
}

fn edge_to_row(edge: &GraphEdge) -> Row {
    Row::new(vec![
        Value::Int64(edge.edge_id),
        Value::Int64(edge.src_id),
        Value::Utf8(edge.rel_type.clone()),
        Value::Int64(edge.dst_id),
        Value::Float64(edge.weight),
        Value::Utf8(edge.props.clone()),
    ])
}

fn row_to_edge(row: &Row) -> Result<GraphEdge> {
    let edge_id = match row.values.first() {
        Some(Value::Int64(v)) => *v,
        _ => return Err(AsuraError::Storage("invalid edge_id".into())),
    };
    let src_id = match row.values.get(1) {
        Some(Value::Int64(v)) => *v,
        _ => return Err(AsuraError::Storage("invalid src_id".into())),
    };
    let rel_type = match row.values.get(2) {
        Some(Value::Utf8(s)) => s.clone(),
        _ => return Err(AsuraError::Storage("invalid rel_type".into())),
    };
    let dst_id = match row.values.get(3) {
        Some(Value::Int64(v)) => *v,
        _ => return Err(AsuraError::Storage("invalid dst_id".into())),
    };
    let weight = match row.values.get(4) {
        Some(Value::Float64(w)) => *w,
        Some(Value::Int64(w)) => *w as f64,
        _ => 1.0,
    };
    let props = match row.values.get(5) {
        Some(Value::Utf8(s)) => s.clone(),
        _ => String::new(),
    };
    Ok(GraphEdge {
        edge_id,
        src_id,
        rel_type,
        dst_id,
        weight,
        props,
    })
}

/// Pre-loaded snapshot context allowing fast repeated multi-hop traversals at one pinned `tau_start`.
struct GraphAdjacencyContext<'a> {
    engine: &'a AsuraEngine,
    edges_schema: TableSchema,
    tau_start: Timestamp,
    hot_edges: HotDeltaSnapshot,
    manifest: asura_storage::TabletManifest,
}

impl<'a> GraphAdjacencyContext<'a> {
    async fn load(engine: &'a AsuraEngine, graph: &str, tau_start: Timestamp) -> Result<Self> {
        let edges_schema = engine.graph_edges_schema(graph)?;
        let hot_edges = collect_hot_deltas(engine, &edges_schema, tau_start).await?;
        let manifest = engine
            .manifests
            .init_or_load_tablet(engine.default_tablet_id)
            .await?;
        Ok(Self {
            engine,
            edges_schema,
            tau_start,
            hot_edges,
            manifest,
        })
    }

    /// Resolves all live edges incident to any node ID in `frontier` in the requested direction
    /// at snapshot `tau_start`, reading:
    /// 1. Covering secondary index `idx_out` (`src_id`) / `idx_in` (`dst_id`) in Hot WAL & L0/L1 SSTs
    /// 2. Cold L2 Vortex CSR-sorted files (pushing down Puffin Roaring DVs & anti-filtering `hot_edges`)
    /// Deduplicates cleanly by `edge_id` against latest MVCC state.
    async fn neighbors_for_frontier(
        &self,
        frontier: &[i64],
        dir: EdgeDirection,
        rel_filter: Option<&str>,
    ) -> Result<Vec<GraphEdge>> {
        if frontier.is_empty() {
            return Ok(Vec::new());
        }
        let frontier_set: HashSet<i64> = frontier.iter().copied().collect();
        // Track authoritative edge state keyed by `edge_id`: `hot_live_map` overrides cold entries.
        let mut live_hot_by_id: HashMap<i64, GraphEdge> = HashMap::new();
        for (_, row) in &self.hot_edges.live_rows {
            if let Ok(edge) = row_to_edge(row) {
                live_hot_by_id.insert(edge.edge_id, edge);
            }
        }

        let mut result_by_id: HashMap<i64, GraphEdge> = HashMap::new();

        // Determine which covering adjacency indexes to probe
        let mut index_probes: Vec<(IndexId, bool)> = Vec::new();
        match dir {
            EdgeDirection::Out => index_probes.push((GRAPH_OUT_INDEX_ID, true)),
            EdgeDirection::In => index_probes.push((GRAPH_IN_INDEX_ID, false)),
            EdgeDirection::Both => {
                index_probes.push((GRAPH_OUT_INDEX_ID, true));
                index_probes.push((GRAPH_IN_INDEX_ID, false));
            }
        }

        // 1. Covering secondary index range scans across Hot WAL tail & L0/L1 SSTs
        for (idx_id, is_out) in index_probes {
            for &node_id in frontier {
                let raw_prefix = encode_adj_prefix(node_id, rel_filter);

                // Hot WAL tail secondary index range
                for (_ikey, opt_val) in self.engine.wal.hot_tail().scan_secondary_range(
                    self.edges_schema.table_id,
                    idx_id,
                    &raw_prefix,
                    self.tau_start,
                ) {
                    if let Some(bytes) = opt_val
                        && let Ok(row) = Row::decode_compact(&bytes)
                        && let Ok(edge) = row_to_edge(&row)
                    {
                        self.accept_hot_candidate(
                            edge,
                            &frontier_set,
                            is_out,
                            rel_filter,
                            &live_hot_by_id,
                            &mut result_by_id,
                        )?;
                    }
                }

                // L0 & L1 SST sparse-index pruned secondary index range scan
                let mvcc_prefix = MvccKey::encode_index_range_prefix(
                    self.edges_schema.table_id,
                    idx_id,
                    &raw_prefix,
                );
                for sst in self
                    .manifest
                    .l0_ssts
                    .iter()
                    .rev()
                    .chain(self.manifest.l1_ssts.iter().rev())
                {
                    if sst.min_ts > self.tau_start {
                        continue;
                    }
                    let reader = self
                        .engine
                        .get_or_open_sst(&sst.path, sst.size_bytes)
                        .await?;
                    let found = reader
                        .scan_mvcc_range(
                            Arc::clone(&self.engine.store),
                            Arc::clone(&self.engine.olap_cache),
                            &mvcc_prefix,
                            self.tau_start,
                        )
                        .await?;
                    for (_ukey, opt_val) in found {
                        if let Some(bytes) = opt_val
                            && let Ok(row) = Row::decode_compact(&bytes)
                            && let Ok(edge) = row_to_edge(&row)
                        {
                            self.accept_hot_candidate(
                                edge,
                                &frontier_set,
                                is_out,
                                rel_filter,
                                &live_hot_by_id,
                                &mut result_by_id,
                            )?;
                        }
                    }
                }
            }
        }

        // Also examine hot primary rows directly in case an edge was added/modified via generic SQL
        for edge in live_hot_by_id.values() {
            if rel_filter.is_some_and(|r| edge.rel_type != r) {
                continue;
            }
            let matches = match dir {
                EdgeDirection::Out => frontier_set.contains(&edge.src_id),
                EdgeDirection::In => frontier_set.contains(&edge.dst_id),
                EdgeDirection::Both => {
                    frontier_set.contains(&edge.src_id) || frontier_set.contains(&edge.dst_id)
                }
            };
            if matches {
                result_by_id.insert(edge.edge_id, edge.clone());
            }
        }

        // 2. Cold L2 Vortex CSR files (ordered by src_id, rel_type, dst_id)
        for vx in &self.manifest.l2_vortex_files {
            if !vx.matches_table(self.edges_schema.table_id) {
                continue;
            }
            let dv = self.engine.load_vortex_dv(vx).await?;
            let batches = scan_vortex_to_batches(
                Arc::clone(&self.engine.store),
                Arc::clone(&self.engine.olap_cache),
                &ObjectPath::from(vx.path.clone()),
                vx.size_bytes,
                self.edges_schema.to_arrow_schema(),
                Some(&dv),
                &self.engine.vortex_session,
            )
            .await?;
            for b in &batches {
                for row in record_batch_to_rows(&self.edges_schema, b)? {
                    let pk = self.edges_schema.encode_pk_from_row(&row)?;
                    if self.hot_edges.superseded_pks.contains(&pk) {
                        continue;
                    }
                    let edge = row_to_edge(&row)?;
                    if rel_filter.is_some_and(|r| edge.rel_type != r) {
                        continue;
                    }
                    let matches = match dir {
                        EdgeDirection::Out => frontier_set.contains(&edge.src_id),
                        EdgeDirection::In => frontier_set.contains(&edge.dst_id),
                        EdgeDirection::Both => {
                            frontier_set.contains(&edge.src_id)
                                || frontier_set.contains(&edge.dst_id)
                        }
                    };
                    if matches {
                        result_by_id.insert(edge.edge_id, edge);
                    }
                }
            }
        }

        let mut edges: Vec<GraphEdge> = result_by_id.into_values().collect();
        edges.sort_by_key(|e| (e.src_id, e.dst_id, e.edge_id));
        Ok(edges)
    }

    fn accept_hot_candidate(
        &self,
        edge: GraphEdge,
        frontier_set: &HashSet<i64>,
        is_out: bool,
        rel_filter: Option<&str>,
        live_hot_by_id: &HashMap<i64, GraphEdge>,
        result_by_id: &mut HashMap<i64, GraphEdge>,
    ) -> Result<()> {
        let pk = encode_i64_pk(edge.edge_id);
        // If this edge PK was superseded (updated/deleted in primary index), defer to `live_hot_by_id`
        let authoritative = if self.hot_edges.superseded_pks.contains(&pk) {
            match live_hot_by_id.get(&edge.edge_id) {
                Some(live) => live.clone(),
                None => return Ok(()),
            }
        } else {
            edge
        };
        if rel_filter.is_some_and(|r| authoritative.rel_type != r) {
            return Ok(());
        }
        let endpoint_match = if is_out {
            frontier_set.contains(&authoritative.src_id)
        } else {
            frontier_set.contains(&authoritative.dst_id)
        };
        if endpoint_match {
            result_by_id.insert(authoritative.edge_id, authoritative);
        }
        Ok(())
    }
}

impl AsuraEngine {
    pub fn graph_nodes_schema(&self, graph: &str) -> Result<TableSchema> {
        let name = nodes_table_name(graph);
        self.get_schema_by_name(&name)
            .ok_or_else(|| AsuraError::InvalidArgument(format!("unknown graph '{graph}' (missing {name})")))
    }

    pub fn graph_edges_schema(&self, graph: &str) -> Result<TableSchema> {
        let name = edges_table_name(graph);
        self.get_schema_by_name(&name)
            .ok_or_else(|| AsuraError::InvalidArgument(format!("unknown graph '{graph}' (missing {name})")))
    }

    /// Registers a native property graph backed by two HTAP tables:
    /// - `{graph}_nodes`: node table with Tantivy BM25 text index + optional SPFresh vector index
    /// - `{graph}_edges`: edge table clustered in Vortex CSR order `(src_id, rel_type, dst_id)`
    ///   with dual covering `OUT`/`IN` secondary indexes in SSTs & WAL.
    pub async fn register_graph(
        &self,
        graph: &str,
        embedding_dim: Option<usize>,
    ) -> Result<(TableSchema, TableSchema)> {
        if let (Some(n), Some(e)) = (
            self.get_schema_by_name(&nodes_table_name(graph)),
            self.get_schema_by_name(&edges_table_name(graph)),
        ) {
            return Ok((n, e));
        }
        let next_id = self
            .list_tables()
            .iter()
            .map(|t| t.table_id)
            .max()
            .unwrap_or(0)
            + 1;

        let mut node_cols = vec![
            ColumnDef {
                name: "node_id".into(),
                col_type: ColumnType::Int64,
                nullable: false,
            },
            ColumnDef {
                name: "label".into(),
                col_type: ColumnType::Utf8,
                nullable: false,
            },
            ColumnDef {
                name: "props".into(),
                col_type: ColumnType::Utf8,
                nullable: false,
            },
        ];
        let mut vec_indexes = Vec::new();
        if let Some(dim) = embedding_dim {
            node_cols.push(ColumnDef {
                name: "emb".into(),
                col_type: ColumnType::Vector(dim),
                nullable: true,
            });
            vec_indexes.push(("emb".into(), VectorMetric::Cosine));
        }

        let nodes_schema = TableSchema {
            table_id: next_id,
            name: nodes_table_name(graph),
            columns: node_cols,
            primary_key: vec!["node_id".into()],
            order_by: vec!["node_id".into()],
            text_index_columns: vec!["label".into(), "props".into()],
            vector_index_columns: vec_indexes,
            secondary_indexes: vec![],
            append_only: false,
        };

        let edges_schema = TableSchema {
            table_id: next_id + 1,
            name: edges_table_name(graph),
            columns: vec![
                ColumnDef {
                    name: "edge_id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "src_id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "rel_type".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                ColumnDef {
                    name: "dst_id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "weight".into(),
                    col_type: ColumnType::Float64,
                    nullable: false,
                },
                ColumnDef {
                    name: "props".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
            ],
            primary_key: vec!["edge_id".into()],
            // Analytical Vortex layout forms physical Compressed Sparse Row (CSR) clusters
            order_by: vec!["src_id".into(), "rel_type".into(), "dst_id".into()],
            text_index_columns: vec!["rel_type".into(), "props".into()],
            vector_index_columns: vec![],
            secondary_indexes: vec![
                SecondaryIndexDef {
                    index_id: GRAPH_OUT_INDEX_ID,
                    name: "idx_out".into(),
                    key_columns: vec!["src_id".into(), "rel_type".into(), "dst_id".into()],
                    include_columns: vec!["edge_id".into(), "weight".into(), "props".into()],
                    state: IndexState::Public,
                },
                SecondaryIndexDef {
                    index_id: GRAPH_IN_INDEX_ID,
                    name: "idx_in".into(),
                    key_columns: vec!["dst_id".into(), "rel_type".into(), "src_id".into()],
                    include_columns: vec!["edge_id".into(), "weight".into(), "props".into()],
                    state: IndexState::Public,
                },
            ],
            append_only: false,
        };

        self.register_table(nodes_schema.clone()).await?;
        self.register_table(edges_schema.clone()).await?;
        Ok((nodes_schema, edges_schema))
    }

    pub async fn graph_upsert_node(&self, graph: &str, node: GraphNode) -> Result<CommitOutcome> {
        let schema = self.graph_nodes_schema(graph)?;
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        let row = node_to_row(&schema, &node)?;
        self.buffer_upsert(&mut tx, &schema, row)?;
        self.commit_tx(tx).await
    }

    pub async fn graph_upsert_nodes_batch(
        &self,
        graph: &str,
        nodes: &[GraphNode],
    ) -> Result<CommitOutcome> {
        let schema = self.graph_nodes_schema(graph)?;
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        for node in nodes {
            let row = node_to_row(&schema, node)?;
            self.buffer_upsert(&mut tx, &schema, row)?;
        }
        self.commit_tx(tx).await
    }

    /// Buffers an edge insertion inside an open transaction after verifying both `src_id` and
    /// `dst_id` exist at `tx.tau_start` AND registering Adjudicator `ParentExistsAssertion`
    /// (`Write-Exists`) fences so concurrent endpoint deletes abort with `SerializationConflict`.
    pub async fn graph_insert_edge_in_tx(
        &self,
        graph: &str,
        tx: &mut TransactionSession,
        edge: GraphEdge,
    ) -> Result<()> {
        let nodes_schema = self.graph_nodes_schema(graph)?;
        let edges_schema = self.graph_edges_schema(graph)?;
        let src_pk = encode_i64_pk(edge.src_id);
        let dst_pk = encode_i64_pk(edge.dst_id);

        if self
            .point_lookup_pk(&nodes_schema, &src_pk, Some(tx))
            .await?
            .is_none()
        {
            return Err(AsuraError::InvalidArgument(format!(
                "dangling edge src_id={} not found in graph '{graph}'",
                edge.src_id
            )));
        }
        if self
            .point_lookup_pk(&nodes_schema, &dst_pk, Some(tx))
            .await?
            .is_none()
        {
            return Err(AsuraError::InvalidArgument(format!(
                "dangling edge dst_id={} not found in graph '{graph}'",
                edge.dst_id
            )));
        }

        tx.fk_assertions.push(ParentExistsAssertion {
            table_id: nodes_schema.table_id,
            parent_key: src_pk,
        });
        tx.fk_assertions.push(ParentExistsAssertion {
            table_id: nodes_schema.table_id,
            parent_key: dst_pk,
        });

        let row = edge_to_row(&edge);
        self.buffer_upsert(tx, &edges_schema, row)
    }

    pub async fn graph_insert_edge(&self, graph: &str, edge: GraphEdge) -> Result<CommitOutcome> {
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        self.graph_insert_edge_in_tx(graph, &mut tx, edge).await?;
        self.commit_tx(tx).await
    }

    pub async fn graph_insert_edges_batch(
        &self,
        graph: &str,
        edges: &[GraphEdge],
    ) -> Result<CommitOutcome> {
        let nodes_schema = self.graph_nodes_schema(graph)?;
        let edges_schema = self.graph_edges_schema(graph)?;
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        let mut checked: HashSet<i64> = HashSet::new();
        for edge in edges {
            for nid in [edge.src_id, edge.dst_id] {
                if checked.insert(nid) {
                    let pk = encode_i64_pk(nid);
                    if self
                        .point_lookup_pk(&nodes_schema, &pk, Some(&mut tx))
                        .await?
                        .is_none()
                    {
                        return Err(AsuraError::InvalidArgument(format!(
                            "dangling endpoint node_id={nid} in graph '{graph}'"
                        )));
                    }
                    tx.fk_assertions.push(ParentExistsAssertion {
                        table_id: nodes_schema.table_id,
                        parent_key: pk,
                    });
                }
            }
            self.buffer_upsert(&mut tx, &edges_schema, edge_to_row(edge))?;
        }
        self.commit_tx(tx).await
    }

    pub async fn graph_delete_node(&self, graph: &str, node_id: i64) -> Result<CommitOutcome> {
        let nodes_schema = self.graph_nodes_schema(graph)?;
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        self.buffer_delete(&mut tx, &nodes_schema, encode_i64_pk(node_id));
        self.commit_tx(tx).await
    }

    pub async fn graph_delete_edge(&self, graph: &str, edge_id: i64) -> Result<CommitOutcome> {
        let edges_schema = self.graph_edges_schema(graph)?;
        let mut tx = self.begin_tx(IsolationLevel::SnapshotIsolation);
        let pk = encode_i64_pk(edge_id);
        let existing = self
            .point_lookup_pk(&edges_schema, &pk, Some(&mut tx))
            .await?;
        let idx_muts = existing
            .as_ref()
            .map(|r| build_index_mutations(&edges_schema, r, &pk))
            .unwrap_or_default();
        let req = CommitRequest {
            tx_id: tx.tx_id,
            tau_start: tx.tau_start,
            isolation: tx.isolation,
            mutations: vec![MutationOp::Delete {
                table_id: edges_schema.table_id,
                key: pk,
                secondary_indexes: idx_muts,
            }],
            read_set: tx.read_set,
            fk_assertions: tx.fk_assertions,
        };
        self.adjudicators.commit(req).await
    }

    pub async fn graph_get_node(
        &self,
        graph: &str,
        node_id: i64,
        tau_start: Option<Timestamp>,
    ) -> Result<Option<GraphNode>> {
        let schema = self.graph_nodes_schema(graph)?;
        let snap = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let mut tmp_tx = TransactionSession::new(0, snap, IsolationLevel::SnapshotIsolation);
        let row = self
            .point_lookup_pk(&schema, &encode_i64_pk(node_id), Some(&mut tmp_tx))
            .await?;
        match row {
            Some(r) => Ok(Some(row_to_node(&r)?)),
            None => Ok(None),
        }
    }

    pub async fn graph_neighbors(
        &self,
        graph: &str,
        node_id: i64,
        dir: EdgeDirection,
        rel_filter: Option<&str>,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<GraphEdge>> {
        let snap = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let ctx = GraphAdjacencyContext::load(self, graph, snap).await?;
        ctx.neighbors_for_frontier(&[node_id], dir, rel_filter).await
    }

    /// Level-synchronous `RoaringTreemap` k-hop BFS traversal from `start_id` pinned to one MVCC
    /// snapshot `tau_start`.
    pub async fn graph_bfs(
        &self,
        graph: &str,
        start_id: i64,
        max_hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<&str>,
        include_nodes: bool,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<GraphHopNode>> {
        self.graph_bfs_multi(
            graph,
            &[start_id],
            max_hops,
            dir,
            rel_filter,
            include_nodes,
            tau_start,
        )
        .await
    }

    pub async fn graph_bfs_multi(
        &self,
        graph: &str,
        seed_ids: &[i64],
        max_hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<&str>,
        include_nodes: bool,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<GraphHopNode>> {
        if seed_ids.is_empty() {
            return Ok(Vec::new());
        }
        let snap = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let ctx = GraphAdjacencyContext::load(self, graph, snap).await?;

        let mut visited = RoaringTreemap::new();
        let mut frontier: Vec<i64> = Vec::new();
        let mut out: Vec<GraphHopNode> = Vec::new();

        for &sid in seed_ids {
            if visited.insert(node_id_to_roaring(sid)) {
                frontier.push(sid);
                let node = if include_nodes {
                    self.graph_get_node(graph, sid, Some(snap)).await?
                } else {
                    None
                };
                out.push(GraphHopNode {
                    node_id: sid,
                    hop: 0,
                    via_edge: None,
                    node,
                });
            }
        }

        for hop in 1..=max_hops {
            if frontier.is_empty() {
                break;
            }
            let frontier_set: HashSet<i64> = frontier.iter().copied().collect();
            let edges = ctx
                .neighbors_for_frontier(&frontier, dir, rel_filter)
                .await?;
            let mut next_frontier: Vec<i64> = Vec::new();
            for edge in edges {
                let candidates: Vec<i64> = match dir {
                    EdgeDirection::Out => vec![edge.dst_id],
                    EdgeDirection::In => vec![edge.src_id],
                    EdgeDirection::Both => {
                        let mut c = Vec::with_capacity(2);
                        if frontier_set.contains(&edge.src_id) {
                            c.push(edge.dst_id);
                        }
                        if frontier_set.contains(&edge.dst_id) {
                            c.push(edge.src_id);
                        }
                        c
                    }
                };
                for target in candidates {
                    if visited.insert(node_id_to_roaring(target)) {
                        next_frontier.push(target);
                        let node = if include_nodes {
                            self.graph_get_node(graph, target, Some(snap)).await?
                        } else {
                            None
                        };
                        out.push(GraphHopNode {
                            node_id: target,
                            hop,
                            via_edge: Some(edge.clone()),
                            node,
                        });
                    }
                }
            }
            frontier = next_frontier;
        }
        Ok(out)
    }

    /// Snapshot-consistent unweighted shortest path (BFS) up to `max_hops`.
    pub async fn graph_shortest_path(
        &self,
        graph: &str,
        src_id: i64,
        dst_id: i64,
        max_hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<&str>,
        tau_start: Option<Timestamp>,
    ) -> Result<Option<GraphPath>> {
        if src_id == dst_id {
            return Ok(Some(GraphPath {
                node_ids: vec![src_id],
                edges: Vec::new(),
                total_weight: 0.0,
            }));
        }
        let snap = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let ctx = GraphAdjacencyContext::load(self, graph, snap).await?;

        let mut visited = RoaringTreemap::new();
        visited.insert(node_id_to_roaring(src_id));
        let mut parent: HashMap<i64, (i64, GraphEdge)> = HashMap::new();
        let mut frontier = vec![src_id];

        'search: for _hop in 1..=max_hops {
            if frontier.is_empty() {
                break;
            }
            let frontier_set: HashSet<i64> = frontier.iter().copied().collect();
            let edges = ctx
                .neighbors_for_frontier(&frontier, dir, rel_filter)
                .await?;
            let mut next_frontier = Vec::new();
            for edge in edges {
                let mut pairs = Vec::with_capacity(2);
                if matches!(dir, EdgeDirection::Out | EdgeDirection::Both)
                    && frontier_set.contains(&edge.src_id)
                {
                    pairs.push((edge.src_id, edge.dst_id));
                }
                if matches!(dir, EdgeDirection::In | EdgeDirection::Both)
                    && frontier_set.contains(&edge.dst_id)
                {
                    pairs.push((edge.dst_id, edge.src_id));
                }
                for (u, v) in pairs {
                    if visited.insert(node_id_to_roaring(v)) {
                        parent.insert(v, (u, edge.clone()));
                        if v == dst_id {
                            break 'search;
                        }
                        next_frontier.push(v);
                    }
                }
            }
            frontier = next_frontier;
        }

        if !parent.contains_key(&dst_id) {
            return Ok(None);
        }
        let mut rev_nodes = vec![dst_id];
        let mut rev_edges = Vec::new();
        let mut cur = dst_id;
        while let Some((p, edge)) = parent.get(&cur) {
            rev_edges.push(edge.clone());
            rev_nodes.push(*p);
            if *p == src_id {
                break;
            }
            cur = *p;
        }
        rev_nodes.reverse();
        rev_edges.reverse();
        let total_weight = rev_edges.iter().map(|e| e.weight).sum();
        Ok(Some(GraphPath {
            node_ids: rev_nodes,
            edges: rev_edges,
            total_weight,
        }))
    }

    /// 2-hop property-graph pattern match `(start)-[rel1]->(mid)-[rel2]->(end)` on one snapshot.
    pub async fn graph_match_2hop(
        &self,
        graph: &str,
        start_id: i64,
        rel1: Option<&str>,
        rel2: Option<&str>,
        tau_start: Option<Timestamp>,
    ) -> Result<Vec<(GraphEdge, GraphEdge)>> {
        let snap = tau_start.unwrap_or_else(|| self.adjudicators.clock().read_timestamp());
        let ctx = GraphAdjacencyContext::load(self, graph, snap).await?;
        let hop1 = ctx
            .neighbors_for_frontier(&[start_id], EdgeDirection::Out, rel1)
            .await?;
        if hop1.is_empty() {
            return Ok(Vec::new());
        }
        let mid_ids: Vec<i64> = hop1.iter().map(|e| e.dst_id).collect();
        let hop2 = ctx
            .neighbors_for_frontier(&mid_ids, EdgeDirection::Out, rel2)
            .await?;

        let mut by_mid: HashMap<i64, Vec<GraphEdge>> = HashMap::new();
        for e2 in hop2 {
            by_mid.entry(e2.src_id).or_default().push(e2);
        }
        let mut matches = Vec::new();
        for e1 in hop1 {
            if let Some(nexts) = by_mid.get(&e1.dst_id) {
                for e2 in nexts {
                    matches.push((e1.clone(), e2.clone()));
                }
            }
        }
        Ok(matches)
    }

    /// Hybrid GraphRAG: executes SPFresh Vector + Tantivy BM25 RRF on `{graph}_nodes` and expands
    /// the top `seed_k` entity hits by `hops` graph hops under ONE unified snapshot `tau_start`.
    pub async fn hybrid_graph_rag(
        &self,
        graph: &str,
        text_query: Option<&str>,
        query_vec: Option<&[f32]>,
        seed_k: usize,
        hops: u32,
        dir: EdgeDirection,
        rel_filter: Option<&str>,
    ) -> Result<GraphRagResult> {
        let tau_start = self.adjudicators.clock().read_timestamp();
        let nodes_table = nodes_table_name(graph);
        let seeds = self
            .hybrid_search(
                &nodes_table,
                text_query,
                None,
                query_vec,
                HybridSearchOptions {
                    top_k: seed_k,
                    tau_start: Some(tau_start),
                    ..Default::default()
                },
            )
            .await?;

        let seed_ids: Vec<i64> = seeds
            .iter()
            .filter_map(|s| match s.row.values.first() {
                Some(Value::Int64(id)) => Some(*id),
                _ => None,
            })
            .collect();

        let expanded = self
            .graph_bfs_multi(
                graph,
                &seed_ids,
                hops,
                dir,
                rel_filter,
                true,
                Some(tau_start),
            )
            .await?;
        let visited_count = expanded.len();
        Ok(GraphRagResult {
            tau_start,
            seeds,
            hops: expanded,
            visited_count,
        })
    }
}
