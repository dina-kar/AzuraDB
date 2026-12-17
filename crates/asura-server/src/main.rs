use std::path::PathBuf;

use clap::Parser;
use mimalloc::MiMalloc;

use asura_core::{ColumnDef, ColumnType, TableSchema};
use asura_server::{AsuraClusterConfig, AsuraClusterNode, ObjectStoreKind, WalMode};

// Global mimalloc allocator (Section 4.2 & 6 recommendation)
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Debug, Parser)]
#[command(name = "asura-server", about = "AsuraDB Disaggregated HTAP Engine on Object Storage")]
struct Cli {
    #[arg(long)]
    data_dir: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:5432")]
    pg_bind: String,
    #[arg(long, default_value = "127.0.0.1:50051")]
    flight_bind: String,
    #[arg(long, default_value_t = 8)]
    adjudicator_shards: usize,
    #[arg(long, default_value_t = 1)]
    wal_streams: usize,
    #[arg(long, default_value_t = 2000)]
    wal_window_us: u64,
    #[arg(long, default_value_t = false)]
    cas_gate_only: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    let store_kind = match &cli.data_dir {
        Some(dir) => ObjectStoreKind::LocalFs(dir.join("object_store")),
        None => ObjectStoreKind::InMemory,
    };
    let wal_mode = WalMode::ObjectStore;

    let cfg = AsuraClusterConfig {
        store_kind,
        wal_mode,
        cache_root_dir: cli.data_dir.clone(),
        adjudicator_shards: cli.adjudicator_shards,
        wal_streams: cli.wal_streams,
        wal_window_us: cli.wal_window_us,
        pg_bind: cli.pg_bind,
        flight_bind: cli.flight_bind,
        run_cas_gate: true,
        ..Default::default()
    };

    let node = AsuraClusterNode::start(cfg, !cli.cas_gate_only).await?;
    println!(
        "CAS acceptance gate passed: {:?}",
        node.cas_gate_report.as_ref().unwrap()
    );
    if cli.cas_gate_only {
        return Ok(());
    }

    // Register default demo HTAP table
    node.engine
        .register_table(TableSchema {
            table_id: 1,
            name: "events".into(),
            columns: vec![
                ColumnDef {
                    name: "id".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "tenant".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                ColumnDef {
                    name: "amount".into(),
                    col_type: ColumnType::Int64,
                    nullable: false,
                },
                ColumnDef {
                    name: "payload".into(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
            ],
            primary_key: vec!["id".into()],
            order_by: vec!["tenant".into(), "id".into()],
            text_index_columns: vec!["payload".into()],
            vector_index_columns: vec![],
            secondary_indexes: vec![],
            append_only: false,
        })
        .await?;

    println!(
        "AsuraDB listening: pgwire={:?}, arrow-flight-sql={:?}",
        node.pg_addr, node.flight_addr
    );
    tokio::signal::ctrl_c().await?;
    Ok(())
}
