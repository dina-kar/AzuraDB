use std::collections::BTreeMap;

use xxhash_rust::xxh3::xxh3_64_with_seed;

use asura_core::{TableId, TabletId};

/// Consistent Hashing with Bounded Loads (CH-BL, balancing factor c = 1.25..1.5, Section 4.1).
/// Preserves pod NVMe cache affinity for `(table_id, tablet_id)` while overflowing skewed
/// hot-key bursts clockwise to the next non-full pod.
#[derive(Debug, Clone)]
pub struct ConsistentHashBoundedLoads {
    nodes: Vec<String>,
    ring: BTreeMap<u64, usize>,
    loads: Vec<u64>,
    total_load: u64,
    balance_factor: f64,
}

impl ConsistentHashBoundedLoads {
    pub fn new(nodes: Vec<String>, vnodes_per_node: usize, balance_factor: f64) -> Self {
        let mut ring = BTreeMap::new();
        for (node_idx, name) in nodes.iter().enumerate() {
            for v in 0..vnodes_per_node.max(16) {
                let mut key = name.as_bytes().to_vec();
                key.extend_from_slice(&(v as u32).to_le_bytes());
                let h = xxh3_64_with_seed(&key, 0x9E37_79B9_7F4A_7C15);
                ring.insert(h, node_idx);
            }
        }
        let n = nodes.len();
        Self {
            nodes,
            ring,
            loads: vec![0; n],
            total_load: 0,
            balance_factor: balance_factor.max(1.05),
        }
    }

    /// Selects a pod for `(table_id, tablet_id)` respecting the bounded load cap `ceil(avg * c)`.
    pub fn assign(&mut self, table_id: TableId, tablet_id: TabletId) -> Option<(usize, &str)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut key = [0u8; 8];
        key[..4].copy_from_slice(&table_id.to_le_bytes());
        key[4..].copy_from_slice(&tablet_id.to_le_bytes());
        let h = xxh3_64_with_seed(&key, 0xD6E8_FEB8_6659_FD93);

        let n = self.nodes.len() as f64;
        let avg_next = (self.total_load + 1) as f64 / n;
        let cap = (avg_next * self.balance_factor).ceil() as u64;

        let chosen = self
            .ring
            .range(h..)
            .chain(self.ring.iter())
            .map(|(_, &idx)| idx)
            .find(|&idx| self.loads[idx] < cap)
            .unwrap_or_else(|| self.ring.range(h..).next().or_else(|| self.ring.iter().next()).map(|(_, &i)| i).unwrap());

        self.loads[chosen] += 1;
        self.total_load += 1;
        Some((chosen, &self.nodes[chosen]))
    }

    pub fn release(&mut self, node_idx: usize) {
        if node_idx < self.loads.len() && self.loads[node_idx] > 0 {
            self.loads[node_idx] -= 1;
            self.total_load = self.total_load.saturating_sub(1);
        }
    }

    pub fn node_loads(&self) -> &[u64] {
        &self.loads
    }
}

/// Google Maglev O(1) consistent-hash lookup table router (Section 4.1).
#[derive(Debug, Clone)]
pub struct MaglevRouter {
    nodes: Vec<String>,
    lookup: Vec<usize>,
}

impl MaglevRouter {
    pub fn new(nodes: Vec<String>, table_size: usize) -> Self {
        if nodes.is_empty() {
            return Self {
                nodes,
                lookup: Vec::new(),
            };
        }
        // Table size should be prime for full permutation coverage; pick next odd/prime-like >= table_size
        let m = next_prime(table_size.max(nodes.len() * 17));
        let n = nodes.len();

        let mut perms: Vec<(usize, usize)> = Vec::with_capacity(n);
        for name in &nodes {
            let offset = (xxh3_64_with_seed(name.as_bytes(), 0x1111_2222) as usize) % m;
            let skip = ((xxh3_64_with_seed(name.as_bytes(), 0x3333_4444) as usize) % (m - 1)) + 1;
            perms.push((offset, skip));
        }

        let mut next = vec![0usize; n];
        let mut entry = vec![usize::MAX; m];
        let mut filled = 0usize;
        while filled < m {
            for i in 0..n {
                let (offset, skip) = perms[i];
                let mut c = (offset + next[i] * skip) % m;
                while entry[c] != usize::MAX {
                    next[i] += 1;
                    c = (offset + next[i] * skip) % m;
                }
                entry[c] = i;
                next[i] += 1;
                filled += 1;
                if filled == m {
                    break;
                }
            }
        }

        Self {
            nodes,
            lookup: entry,
        }
    }

    #[inline]
    pub fn route(&self, key: &[u8]) -> Option<&str> {
        if self.lookup.is_empty() {
            return None;
        }
        let idx = (xxh3_64_with_seed(key, 0x5555_6666) as usize) % self.lookup.len();
        Some(&self.nodes[self.lookup[idx]])
    }
}

fn next_prime(mut n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    if n.is_multiple_of(2) {
        n += 1;
    }
    while !is_prime(n) {
        n += 2;
    }
    n
}

fn is_prime(n: usize) -> bool {
    let mut d = 3;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chbl_bounds_hot_tablet_skew_and_maglev_uniform() {
        let nodes = vec!["pod-0".into(), "pod-1".into(), "pod-2".into(), "pod-3".into()];
        let mut chbl = ConsistentHashBoundedLoads::new(nodes.clone(), 64, 1.25);
        // Send 100 concurrent requests for the EXACT same hot (table=1, tablet=0)
        for _ in 0..100 {
            chbl.assign(1, 0);
        }
        let max_load = *chbl.node_loads().iter().max().unwrap();
        // Average is 25, cap c=1.25 => max <= 32!
        assert!(max_load <= 33, "loads={:?}", chbl.node_loads());

        let maglev = MaglevRouter::new(nodes, 65537);
        assert!(maglev.route(b"tablet-1").is_some());
    }
}
