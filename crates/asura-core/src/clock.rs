use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub type Timestamp = u64;
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockWindow {
    pub earliest: Timestamp,
    pub latest: Timestamp,
}

impl ClockWindow {
    #[inline]
    pub fn uncertainty(&self) -> u64 {
        self.latest.saturating_sub(self.earliest)
    }
}

/// Abstracts cluster time behind TrueTime/ClockBound, Batched TSO, or HLC.
pub trait ClockProvider: Send + Sync + std::fmt::Debug {
    fn mode_name(&self) -> &'static str;
    fn now(&self) -> ClockWindow;

    /// Read timestamp: zero-wait local pick at t_latest.
    #[inline]
    fn read_timestamp(&self) -> Timestamp {
        self.now().latest
    }

    /// Future-stamp commit timestamp strictly > t_latest and > tau_start.
    fn assign_commit_timestamp(&self, tau_start: Timestamp) -> Timestamp;

    /// Wait until t_earliest > tau_commit (commit-wait for strict linearizability).
    fn commit_wait(&self, tau_commit: Timestamp) -> BoxFuture<'_, ()>;
}

/// Models AWS EC2 Nitro PHC + ClockBound with bounded hardware uncertainty (2*epsilon).
#[derive(Debug)]
pub struct SimulatedTrueTimeClock {
    base_unix_us: u64,
    start_instant: Instant,
    half_bound_us: u64,
    last_assigned: AtomicU64,
}

impl SimulatedTrueTimeClock {
    /// E.g., `half_bound_us = 40` models EC2 Nitro PHC 2*epsilon ≈ 80 us.
    pub fn new(half_bound_us: u64) -> Self {
        let base_unix_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        Self {
            base_unix_us,
            start_instant: Instant::now(),
            half_bound_us,
            last_assigned: AtomicU64::new(base_unix_us),
        }
    }

    #[inline]
    fn raw_us(&self) -> u64 {
        self.base_unix_us + self.start_instant.elapsed().as_micros() as u64
    }
}

impl ClockProvider for SimulatedTrueTimeClock {
    fn mode_name(&self) -> &'static str {
        "nitro-phc-clockbound"
    }

    #[inline]
    fn now(&self) -> ClockWindow {
        let mid = self.raw_us();
        ClockWindow {
            earliest: mid.saturating_sub(self.half_bound_us),
            latest: mid.saturating_add(self.half_bound_us),
        }
    }

    fn assign_commit_timestamp(&self, tau_start: Timestamp) -> Timestamp {
        let t_latest = self.now().latest;
        let candidate = t_latest.max(tau_start).saturating_add(1);
        loop {
            let prev = self.last_assigned.load(Ordering::Acquire);
            let next = candidate.max(prev + 1);
            if self
                .last_assigned
                .compare_exchange_weak(prev, next, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }

    fn commit_wait(&self, tau_commit: Timestamp) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            loop {
                let earliest = self.now().earliest;
                if earliest > tau_commit {
                    break;
                }
                let remaining_us = (tau_commit - earliest) + 1;
                if remaining_us >= 50 {
                    tokio::time::sleep(Duration::from_micros(remaining_us)).await;
                } else {
                    // Sub-50us uncertainty window: short yield/spin avoids OS timer slack bloat.
                    tokio::task::yield_now().await;
                }
            }
        })
    }
}

/// Models an intra-DC Batched Timestamp Oracle (zero NTP commit-wait, sequencer monotonic).
#[derive(Debug)]
pub struct BatchedTsoClock {
    seq: AtomicU64,
    simulated_rpc_us: u64,
}

impl BatchedTsoClock {
    pub fn new(initial_ts: u64, simulated_rpc_us: u64) -> Self {
        Self {
            seq: AtomicU64::new(initial_ts.max(1)),
            simulated_rpc_us,
        }
    }
}

impl ClockProvider for BatchedTsoClock {
    fn mode_name(&self) -> &'static str {
        "batched-tso"
    }

    #[inline]
    fn now(&self) -> ClockWindow {
        let t = self.seq.load(Ordering::Acquire);
        ClockWindow {
            earliest: t,
            latest: t,
        }
    }

    fn assign_commit_timestamp(&self, tau_start: Timestamp) -> Timestamp {
        loop {
            let cur = self.seq.load(Ordering::Acquire);
            let next = cur.max(tau_start) + 1;
            if self
                .seq
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }

    fn commit_wait(&self, _tau_commit: Timestamp) -> BoxFuture<'_, ()> {
        let rpc_us = self.simulated_rpc_us;
        Box::pin(async move {
            if rpc_us > 0 {
                tokio::time::sleep(Duration::from_micros(rpc_us)).await;
            }
        })
    }
}

/// Models Hybrid Logical Clock (HLC) packing 48-bit physical us + 16-bit logical counter.
#[derive(Debug)]
pub struct HybridLogicalClock {
    state: AtomicU64,
    start_instant: Instant,
    base_unix_us: u64,
}

impl HybridLogicalClock {
    pub fn new() -> Self {
        let base_unix_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let initial = (base_unix_us & ((1u64 << 48) - 1)) << 16;
        Self {
            state: AtomicU64::new(initial),
            start_instant: Instant::now(),
            base_unix_us,
        }
    }

    #[inline]
    fn phys_48(&self) -> u64 {
        let us = self.base_unix_us + self.start_instant.elapsed().as_micros() as u64;
        us & ((1u64 << 48) - 1)
    }

    pub fn update_on_receive(&self, remote_ts: Timestamp) -> Timestamp {
        loop {
            let cur = self.state.load(Ordering::Acquire);
            let l_old = cur >> 16;
            let c_old = cur & 0xFFFF;
            let pt = self.phys_48();
            let l_remote = remote_ts >> 16;
            let c_remote = remote_ts & 0xFFFF;

            let l_new = l_old.max(l_remote).max(pt);
            let c_new = if l_new == l_old && l_new == l_remote {
                c_old.max(c_remote) + 1
            } else if l_new == l_old {
                c_old + 1
            } else if l_new == l_remote {
                c_remote + 1
            } else {
                0
            };
            let next = (l_new << 16) | (c_new & 0xFFFF);
            if self
                .state
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }
}

impl Default for HybridLogicalClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ClockProvider for HybridLogicalClock {
    fn mode_name(&self) -> &'static str {
        "hlc-ntp"
    }

    fn now(&self) -> ClockWindow {
        let ts = self.update_on_receive(0);
        ClockWindow {
            earliest: ts,
            latest: ts,
        }
    }

    fn assign_commit_timestamp(&self, tau_start: Timestamp) -> Timestamp {
        self.update_on_receive(tau_start)
    }

    fn commit_wait(&self, _tau_commit: Timestamp) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}
