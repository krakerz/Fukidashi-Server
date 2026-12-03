//! `fukidashi-server`: manga OCR server.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use fukidashi_server::api::{self, AppState};
use fukidashi_server::cache::Cache;
use fukidashi_server::config::{Config, Device, Overrides};
use fukidashi_server::engine::{Engine, OCR_VERSION, PageRecognizer};
use fukidashi_server::jobs::{Jobs, JobsConfig};
use fukidashi_server::lrr;
use fukidashi_server::models::{self, Fetch};
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "fukidashi-server", version, about = "Manga OCR server")]
struct Cli {
    #[command(flatten)]
    options: Options,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Args)]
struct Options {
    /// Execution provider: auto, webgpu, directml, cpu or cuda.
    #[arg(long, global = true)]
    device: Option<Device>,
    /// Address to listen on (default 0.0.0.0:8790).
    #[arg(long, global = true)]
    listen: Option<SocketAddr>,
    /// Where the ONNX models live.
    #[arg(long, global = true)]
    models_dir: Option<PathBuf>,
    /// Where page results are cached.
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,
    /// Cache size cap in MB.
    #[arg(long, global = true)]
    cache_max_mb: Option<u64>,
    /// Accept clients outside the local network.
    #[arg(long, global = true)]
    allow_public: bool,
    /// CPU intra-op threads (default: half the logical CPUs).
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Never download models; fail when they are missing.
    #[arg(long, global = true)]
    offline: bool,
    /// Path of a config.toml (default: the user config directory).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the server (the default).
    Serve,
    /// Model management.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// Download missing models and verify checksums.
    Fetch,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn")),
        )
        .init();
    let cli = Cli::parse();
    let o = cli.options;
    let config_path = o.config.clone().or_else(Config::default_file);
    let config = Config::load(
        config_path.as_deref(),
        Overrides {
            listen: o.listen,
            device: o.device,
            models_dir: o.models_dir,
            cache_dir: o.cache_dir,
            cache_max_mb: o.cache_max_mb,
            allow_public: o.allow_public,
            threads: o.threads,
        },
    )?;
    let fetch = if o.offline {
        Fetch::Offline
    } else {
        Fetch::Online
    };
    match cli.command.unwrap_or(Command::Serve) {
        Command::Models {
            action: ModelsAction::Fetch,
        } => {
            models::ensure(&config.models_dir, fetch).await?;
            info!(dir = %config.models_dir.display(), "models ready");
            Ok(())
        }
        Command::Serve => serve(config, fetch).await,
    }
}

async fn serve(config: Config, fetch: Fetch) -> Result<()> {
    models::ensure(&config.models_dir, fetch).await?;
    let engine = {
        let (dir, device, threads) = (config.models_dir.clone(), config.device, config.threads);
        tokio::task::spawn_blocking(move || Engine::load(&dir, device, threads))
            .await?
            .context("loading models")?
    };
    info!(device = engine.device(), "engine ready");
    let engine: Arc<dyn PageRecognizer> = Arc::new(engine);

    let cache = Arc::new(Cache::new(
        &config.cache_dir,
        OCR_VERSION,
        config.cache_max_mb,
    ));
    {
        let cache = Arc::clone(&cache);
        tokio::task::spawn_blocking(move || cache.enforce_cap()).await??;
    }
    let jobs = Jobs::new(
        engine,
        cache,
        JobsConfig {
            fetch_concurrency: config.fetch_concurrency,
            idle: Duration::from_secs(config.job_idle_minutes * 60),
            ..JobsConfig::default()
        },
        lrr::http_client()?,
    );
    let app = api::router(
        AppState {
            jobs: Arc::new(jobs),
        },
        config.allow_public,
    );
    let listener = tokio::net::TcpListener::bind(config.listen)
        .await
        .with_context(|| format!("binding {}", config.listen))?;
    info!(listen = %config.listen, public = config.allow_public, "fukidashi-server {} listening", env!("CARGO_PKG_VERSION"));
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
        info!("shutting down");
    })
    .await?;
    Ok(())
}
