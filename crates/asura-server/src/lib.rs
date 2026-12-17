use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use tokio::net::TcpListener;

use asura_commit::{
    AdjudicatorCluster, AdjudicatorConfig, ConsolidatedWalAggregator, LocalNvmeWalBackend,
    ObjectStoreWalBackend, WalAggregatorConfig, WalBackend,
};
use asura_compact::{
    BoundaryGarbageCollector, CompactionConfig, CompactionCoordinator, MemtableFlusher,
};
use asura_compute::{AsuraEngine, AsuraFlightSqlService, serve_pgwire};
use asura_core::{ClockProvider, Result, SimulatedTrueTimeClock};
use asura_storage::{
    CachePoolKind, CasGateReport, FoyerBlockCache, FoyerCacheConfig, InstrumentedObjectStore,
    ManifestManager, StorageTierProfile, run_cas_acceptance_gate,
};

#[derive(Debug, Clone)]
pub enum ObjectStoreKind {
    InMemory,
    LocalFs(PathBuf),
}

#[derive(Debug, Clone)]
pub enum WalMode {
    ObjectStore,
    LocalNvmeFdatasync { dir: PathBuf, sync: bool },
}

#[derive(Debug, Clone)]
pub struct AsuraClusterConfig {
    pub store_kind: ObjectStoreKind,
    pub wal_mode: WalMode,
    pub tier_profile: StorageTierProfile,
    pub simulate_cloud_rtt: bool,
    pub prefix: String,
    pub cache_root_dir: Option<PathBuf>,
    pub adjudicator_shards: usize,
    pub wal_streams: usize,
    pub wal_window_us: u64,
    pub oltp_mem_mb: usize,
    pub olap_mem_mb: usize,
    pub clock_half_bound_us: u64,
    pub run_cas_gate: bool,
    pub pg_bind: String,
    pub flight_bind: String,
}

impl Default for AsuraClusterConfig {
    fn default() -> Self {
        Self {
            store_kind: ObjectStoreKind::InMemory,
            wal_mode: WalMode::ObjectStore,
            tier_profile: StorageTierProfile::LocalZeroLatency,
            simulate_cloud_rtt: false,
            prefix: "asura".into(),
            cache_root_dir: None,
            adjudicator_shards: 8,
            wal_streams: 1,
            wal_window_us: 2_000,
            oltp_mem_mb: 64,
            olap_mem_mb: 64,
            clock_half_bound_us: 40,
            run_cas_gate: true,
            pg_bind: "127.0.0.1:0".into(),
            flight_bind: "127.0.0.1:0".into(),
        }
    }
}

/// Complete 5-Plane Disaggregated AsuraDB Node/Cluster orchestrator.
pub struct AsuraClusterNode {
    pub store: Arc<InstrumentedObjectStore>,
    pub oltp_cache: Arc<FoyerBlockCache>,
    pub olap_cache: Arc<FoyerBlockCache>,
    pub manifests: Arc<ManifestManager>,
    pub adjudicators: Arc<AdjudicatorCluster>,
    pub wal: Arc<ConsolidatedWalAggregator>,
    pub engine: Arc<AsuraEngine>,
    pub flusher: Arc<MemtableFlusher>,
    pub compactor: Arc<CompactionCoordinator>,
    pub gc: Arc<BoundaryGarbageCollector>,
    pub cas_gate_report: Option<CasGateReport>,
    pub pg_addr: Option<SocketAddr>,
    pub flight_addr: Option<SocketAddr>,
    _tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl AsuraClusterNode {
    pub async fn start(cfg: AsuraClusterConfig, start_network_servers: bool) -> Result<Self> {
        let base_store: Arc<dyn ObjectStore> = match &cfg.store_kind {
            ObjectStoreKind::InMemory => Arc::new(InMemory::new()),
            ObjectStoreKind::LocalFs(path) => {
                std::fs::create_dir_all(path).map_err(|e| {
                    asura_core::AsuraError::Storage(format!("create object store dir: {e}"))
                })?;
                Arc::new(
                    LocalFileSystem::new_with_prefix(path).map_err(|e| {
                        asura_core::AsuraError::ObjectStore(format!("local store: {e}"))
                    })?,
                )
            }
        };

        let store = if cfg.simulate_cloud_rtt {
            Arc::new(InstrumentedObjectStore::with_simulated_latency(
                base_store,
                cfg.tier_profile.modeled_put_rtt(),
                cfg.tier_profile.modeled_get_rtt(),
            ))
        } else {
            Arc::new(InstrumentedObjectStore::new(base_store))
        };

        let cas_gate_report = if cfg.run_cas_gate {
            let report = run_cas_acceptance_gate(Arc::clone(&store), &cfg.prefix, 32).await?;
            let create_ok = report.create_race_winners == 1
                && report.create_race_preconditions == 31;
            if !create_ok || (matches!(cfg.store_kind, ObjectStoreKind::InMemory) && !report.passed) {
                return Err(asura_core::AsuraError::Storage(format!(
                    "CAS acceptance gate failed: {report:?}"
                )));
            }
            Some(report)
        } else {
            None
        };

        let (oltp_dir, olap_dir) = match &cfg.cache_root_dir {
            Some(root) => (Some(root.join("oltp_cache")), Some(root.join("olap_cache"))),
            None => (None, None),
        };

        let oltp_cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                name: "oltp-pool".into(),
                pool_kind: CachePoolKind::OltpSieve,
                memory_capacity_bytes: cfg.oltp_mem_mb * 1024 * 1024,
                disk_capacity_bytes: (cfg.oltp_mem_mb * 4).max(32) * 1024 * 1024,
                disk_dir: oltp_dir,
                ..Default::default()
            })
            .await?,
        );

        let olap_cache = Arc::new(
            FoyerBlockCache::open(FoyerCacheConfig {
                name: "olap-pool".into(),
                pool_kind: CachePoolKind::OlapS3Fifo,
                memory_capacity_bytes: cfg.olap_mem_mb * 1024 * 1024,
                disk_capacity_bytes: (cfg.olap_mem_mb * 4).max(32) * 1024 * 1024,
                disk_dir: olap_dir,
                ..Default::default()
            })
            .await?,
        );

        let manifests = Arc::new(ManifestManager::new(Arc::clone(&store), cfg.prefix.clone()));
        manifests.init_or_load_catalog().await?;
        manifests.init_or_load_tablet(1).await?;

        let wal_backend: Arc<dyn WalBackend> = match &cfg.wal_mode {
            WalMode::ObjectStore => {
                Arc::new(ObjectStoreWalBackend::new(Arc::clone(&store), cfg.prefix.clone()))
            }
            WalMode::LocalNvmeFdatasync { dir, sync } => {
                Arc::new(LocalNvmeWalBackend::open(dir, *sync)?)
            }
        };

        let wal = ConsolidatedWalAggregator::start(
            WalAggregatorConfig {
                num_streams: cfg.wal_streams.max(1),
                flush_window: Duration::from_micros(cfg.wal_window_us),
                max_batch_txs: 512,
                epoch: 1,
            },
            wal_backend,
        );

        let clock: Arc<dyn ClockProvider> =
            Arc::new(SimulatedTrueTimeClock::new(cfg.clock_half_bound_us));
        let adjudicators = Arc::new(AdjudicatorCluster::new(
            AdjudicatorConfig {
                num_shards: cfg.adjudicator_shards,
                ..Default::default()
            },
            clock,
            Arc::clone(&wal),
        ));

        let engine = AsuraEngine::new(
            Arc::clone(&store),
            Arc::clone(&oltp_cache),
            Arc::clone(&olap_cache),
            Arc::clone(&manifests),
            Arc::clone(&adjudicators),
        );

        let flusher = Arc::new(MemtableFlusher::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            Arc::clone(&wal),
            1,
        ));
        let compactor = Arc::new(CompactionCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&olap_cache),
            Arc::clone(&manifests),
            engine.vortex_session.clone(),
            CompactionConfig::default(),
            1,
        ));
        let gc = Arc::new(BoundaryGarbageCollector::new(
            Arc::clone(&store),
            Arc::clone(&manifests),
            1,
            0,
        ));

        let mut tasks = Vec::new();
        let mut pg_addr = None;
        let mut flight_addr = None;

        if start_network_servers {
            let pg_listener = TcpListener::bind(&cfg.pg_bind)
                .await
                .map_err(|e| asura_core::AsuraError::Transport(format!("pg bind: {e}")))?;
            pg_addr = pg_listener.local_addr().ok();
            tasks.push(serve_pgwire(Arc::clone(&engine), pg_listener).await);

            let fl_listener = TcpListener::bind(&cfg.flight_bind)
                .await
                .map_err(|e| asura_core::AsuraError::Transport(format!("flight bind: {e}")))?;
            flight_addr = fl_listener.local_addr().ok();
            tasks.push(
                AsuraFlightSqlService::new(Arc::clone(&engine)).spawn_on_listener(fl_listener),
            );
        }

        Ok(Self {
            store,
            oltp_cache,
            olap_cache,
            manifests,
            adjudicators,
            wal,
            engine,
            flusher,
            compactor,
            gc,
            cas_gate_report,
            pg_addr,
            flight_addr,
            _tasks: tasks,
        })
    }
}
