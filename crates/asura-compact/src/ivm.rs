use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use tokio::sync::mpsc;

use asura_core::{CommittedTxRecord, MutationOp, Result, Row, TableId, Value};

/// Signed DBSP Z-Set Delta (`weight = +1` insertion, `weight = -1` retraction).
#[derive(Debug, Clone)]
pub struct ZSetDelta {
    pub weight: i64,
    pub pk: Vec<u8>,
    pub row: Row,
}

#[derive(Debug, Clone, Default)]
pub struct AggregateState {
    pub count: i64,
    pub sum_i64: i64,
    pub sum_f64: f64,
}

/// Feldera-style DBSP Incremental Materialized View Engine (Section 3.3).
/// Tails committed WAL records as signed Z-Sets (`(-1, old_row) + (+1, new_row)`)
/// so mutable OLTP tables stay 100% consistent under arbitrary UPDATE & DELETE mutations
/// without ClickHouse's INSERT-only trigger limitations or `FINAL` query-time deduplication.
pub struct DbspMaterializedView {
    pub view_name: String,
    pub source_table_id: TableId,
    group_col_idx: usize,
    measure_col_idx: usize,
    /// Current base image per primary key so UPDATE/DELETE emits exact `-1` retractions!
    prev_rows: RwLock<HashMap<Vec<u8>, Row>>,
    /// Materialized group-by aggregate state (`group_key` -> `(count, sum_i64, sum_f64)`).
    aggregates: RwLock<BTreeMap<String, AggregateState>>,
    deltas_processed: AtomicU64,
}

impl DbspMaterializedView {
    pub fn new(
        view_name: impl Into<String>,
        source_table_id: TableId,
        group_col_idx: usize,
        measure_col_idx: usize,
    ) -> Self {
        Self {
            view_name: view_name.into(),
            source_table_id,
            group_col_idx,
            measure_col_idx,
            prev_rows: RwLock::new(HashMap::new()),
            aggregates: RwLock::new(BTreeMap::new()),
            deltas_processed: AtomicU64::new(0),
        }
    }

    pub fn deltas_processed(&self) -> u64 {
        self.deltas_processed.load(Ordering::Relaxed)
    }

    /// Processes a committed transaction synchronously or from the WAL IVM stream,
    /// producing exact Z-Set retractions & insertions.
    pub fn apply_tx(&self, tx: &CommittedTxRecord) -> Result<()> {
        let mut zset_deltas = Vec::new();
        {
            let mut prev = self.prev_rows.write();
            for op in &tx.mutations {
                if op.table_id() != self.source_table_id {
                    continue;
                }
                match op {
                    MutationOp::Upsert { key, row_bytes, .. } => {
                        let new_row = Row::decode_compact(row_bytes)?;
                        if let Some(old_row) = prev.insert(key.clone(), new_row.clone()) {
                            zset_deltas.push(ZSetDelta {
                                weight: -1,
                                pk: key.clone(),
                                row: old_row,
                            });
                        }
                        zset_deltas.push(ZSetDelta {
                            weight: 1,
                            pk: key.clone(),
                            row: new_row,
                        });
                    }
                    MutationOp::Delete { key, .. } => {
                        if let Some(old_row) = prev.remove(key) {
                            zset_deltas.push(ZSetDelta {
                                weight: -1,
                                pk: key.clone(),
                                row: old_row,
                            });
                        }
                    }
                }
            }
        }

        if zset_deltas.is_empty() {
            return Ok(());
        }

        let mut aggs = self.aggregates.write();
        for d in &zset_deltas {
            let group_key = match d.row.values.get(self.group_col_idx) {
                Some(Value::Utf8(s)) => s.clone(),
                Some(Value::Int64(i)) => i.to_string(),
                Some(Value::Bool(b)) => b.to_string(),
                _ => "NULL".to_string(),
            };

            let (val_i, val_f) = match d.row.values.get(self.measure_col_idx) {
                Some(Value::Int64(i)) => (*i, *i as f64),
                Some(Value::Float64(f)) => (*f as i64, *f),
                _ => (0, 0.0),
            };

            let entry = aggs.entry(group_key.clone()).or_default();
            entry.count += d.weight;
            entry.sum_i64 += d.weight * val_i;
            entry.sum_f64 += (d.weight as f64) * val_f;

            if entry.count <= 0 {
                aggs.remove(&group_key);
            }
        }
        self.deltas_processed
            .fetch_add(zset_deltas.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn snapshot(&self) -> BTreeMap<String, AggregateState> {
        self.aggregates.read().clone()
    }

    pub fn spawn_wal_tail_worker(
        self: Arc<Self>,
        mut rx: mpsc::UnboundedReceiver<CommittedTxRecord>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            while let Some(tx) = rx.recv().await {
                let _ = self.apply_tx(&tx);
            }
        })
    }
}
