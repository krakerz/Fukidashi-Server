//! Command line and startup shared by the `fukidashi-server` and `fukidashi-tray` binaries.

use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::api::{self, AppState};
use crate::cache::Cache;
use crate::config::{Config, Device, Overrides};
use crate::engine::classify::OnnxRegionClassifier;
use crate::engine::device::Provider;
use crate::engine::inpaint::{Inpainter, LamaInpainter};
use crate::engine::{Engine, OCR_VERSION, PageRecognizer, RegionClassifier, default_threads};
use crate::jobs::{Jobs, JobsConfig, RenderSetup};
use crate::lrr;
use crate::models::{self, Fetch};
use crate::render::LayoutTypesetter;
use crate::render::fonts::FontStore;
use crate::settings::Settings;
use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use tokio::sync::Notify;
use tracing::{info, warn};

/// `fukidashi-server` arguments.
#[derive(Debug, Parser)]
#[command(name = "fukidashi-server", version, about = "Manga OCR server")]
pub struct Cli {
    #[command(flatten)]
    pub options: Options,
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// `fukidashi-tray` arguments: the options of `fukidashi-server tray`.
#[derive(Debug, Parser)]
#[command(
    name = "fukidashi-tray",
    version,
    about = "Manga OCR server with a system tray icon"
)]
pub struct TrayCli {
    #[command(flatten)]
    pub options: Options,
}

/// Options shared by every command.
#[derive(Debug, Clone, Args)]
pub struct Options {
    /// Execution provider: auto, webgpu, directml, coreml, cpu or cuda.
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
    /// Erase text over textured backgrounds (needs a GPU; downloads the LaMa model).
    #[arg(long, global = true)]
    inpaint: bool,
    /// Disable erasing text over textured backgrounds.
    #[arg(long, global = true, conflicts_with = "inpaint")]
    no_inpaint: bool,
    /// Extra dilation around detected text masks when inpainting (0-16 px, default 5).
    #[arg(long, global = true)]
    inpaint_dilate: Option<usize>,
    /// Path to an optional region-classifier ONNX model.
    #[arg(long, global = true)]
    classifier_model: Option<PathBuf>,
    /// Never download models; fail when they are missing.
    #[arg(long, global = true)]
    offline: bool,
    /// Path of a config.toml (default: the user config directory).
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Run without a system tray icon.
    #[arg(long, global = true)]
    pub headless: bool,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the server without a system tray icon.
    Serve,
    /// Run the server with a system tray icon (the default when built with `tray`).
    Tray,
    /// Model management.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    /// Download missing models and verify checksums.
    Fetch,
}

/// Builds the Tokio runtime and runs `command`, keeping the macOS tray event loop on the main
/// thread when applicable.
///
/// # Errors
/// Runtime, config, model or startup failures.
pub fn run_cli(o: Options, command: Command) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building tokio runtime")?;
    let res = {
        #[cfg(all(target_os = "macos", feature = "tray"))]
        if matches!(command, Command::Tray) {
            let fallback_o = o.clone();
            crate::tray::run_main_thread(
                &rt,
                || rt.block_on(run_with_tray(fallback_o, Command::Serve, None)),
                |slot| {
                    let shutdown_slot = slot.clone();
                    rt.spawn(async move {
                        let res = run_with_tray(o, Command::Tray, Some(slot)).await;
                        shutdown_slot.shutdown();
                        res
                    })
                },
            )
        } else {
            rt.block_on(run(o, command))
        }
        #[cfg(not(all(target_os = "macos", feature = "tray")))]
        rt.block_on(run(o, command))
    };
    rt.shutdown_timeout(Duration::from_secs(2));
    res
}

/// Runs `command` with the parsed `o`ptions; logging is already set up.
///
/// # Errors
/// Config, model or startup failures.
pub async fn run(o: Options, command: Command) -> Result<()> {
    run_with_tray(o, command, None).await
}

async fn run_with_tray(
    o: Options,
    command: Command,
    #[cfg(all(target_os = "macos", feature = "tray"))] tray_slot: Option<crate::tray::TraySlot>,
    #[cfg(not(all(target_os = "macos", feature = "tray")))] _tray_slot: Option<()>,
) -> Result<()> {
    let config_path = o.config.clone().or_else(Config::default_file);
    let overrides = Overrides {
        listen: o.listen,
        device: o.device,
        models_dir: o.models_dir,
        cache_dir: o.cache_dir,
        cache_max_mb: o.cache_max_mb,
        allow_public: o.allow_public,
        threads: o.threads,
        inpaint: o.inpaint,
        no_inpaint: o.no_inpaint,
        inpaint_dilate: o.inpaint_dilate,
        classifier_model: o.classifier_model,
    };
    let config = Config::load(config_path.as_deref(), overrides.clone())?;
    let fetch = if o.offline {
        Fetch::Offline
    } else {
        Fetch::Online
    };
    match command {
        Command::Models {
            action: ModelsAction::Fetch,
        } => {
            models::ensure(&config.models_dir, fetch, config.inpaint).await?;
            info!(dir = %config.models_dir.display(), "models ready");
            Ok(())
        }
        Command::Serve => serve(config, fetch, config_path, overrides, Ui::Headless).await,
        Command::Tray => {
            // Fail before loading models when the build has no tray.
            if !cfg!(feature = "tray") {
                anyhow::bail!("this build has no tray (Cargo feature `tray`)");
            }
            let ui = Ui::Tray {
                config_arg: o.config,
                #[cfg(all(target_os = "macos", feature = "tray"))]
                slot: tray_slot,
            };
            serve(config, fetch, config_path, overrides, ui).await
        }
    }
}

/// Loads LaMa on the GPU provider of the OCR models; `None` (with a warning) on CPU
/// or when the model does not load.
async fn load_inpainter(
    config: &Config,
    provider: Provider,
    skip_sfx: Arc<std::sync::atomic::AtomicBool>,
) -> Option<Arc<dyn Inpainter>> {
    if !provider.is_gpu() {
        warn!(%provider, "inpaint needs a GPU device; it stays disabled");
        return None;
    }
    let (dir, threads, tuning) = (
        config.models_dir.clone(),
        config.threads.unwrap_or_else(default_threads),
        config.ort_tuning(),
    );
    let loaded = tokio::task::spawn_blocking(move || {
        LamaInpainter::load_with(&dir, provider, threads, tuning)
            .map(|lama| lama.with_skip_sfx_shared(skip_sfx))
    })
    .await
    .map_err(anyhow::Error::from)
    .and_then(|r| r);
    match loaded {
        Ok(lama) => {
            info!("inpainting ready");
            Some(Arc::new(lama))
        }
        Err(e) => {
            warn!(error = %format!("{e:#}"), "inpaint model did not load; it stays disabled");
            None
        }
    }
}

/// Resolves the region classifier model path: explicit config, or auto-detected bundled/local file.
fn resolve_classifier_path(config: &Config) -> Option<PathBuf> {
    if let Some(path) = &config.classifier_model {
        return Some(path.clone());
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut candidates = vec![config.models_dir.join("region-classifier.onnx")];
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("assets/models/region-classifier.onnx"));
        candidates.push(dir.join("region-classifier.onnx"));
    }
    candidates.push(PathBuf::from("assets/models/region-classifier.onnx"));
    candidates.into_iter().find(|p| p.is_file())
}

/// Loads the optional region classifier if configured or auto-detected; `None` (with a warning) on failure.
async fn load_classifier(config: &Config) -> Option<Arc<dyn RegionClassifier>> {
    let path = resolve_classifier_path(config)?;
    let device = config.device;
    let tuning = config.ort_tuning();
    let log_path = path.display().to_string();
    let loaded =
        tokio::task::spawn_blocking(move || OnnxRegionClassifier::load_with(&path, device, tuning))
            .await
            .map_err(anyhow::Error::from)
            .and_then(|r| r);
    match loaded {
        Ok(classifier) => {
            info!(path = %log_path, "region classifier ready");
            Some(Arc::new(classifier))
        }
        Err(e) => {
            warn!(
                path = %log_path,
                error = %format!("{e:#}"),
                "region classifier did not load; continuing without it"
            );
            None
        }
    }
}

/// How `serve` presents itself.
enum Ui {
    Headless,
    /// `config_arg`: `--config` as given, for the autostart entry.
    Tray {
        config_arg: Option<PathBuf>,
        #[cfg(all(target_os = "macos", feature = "tray"))]
        slot: Option<crate::tray::TraySlot>,
    },
}

async fn serve(
    config: Config,
    fetch: Fetch,
    config_path: Option<PathBuf>,
    overrides: Overrides,
    ui: Ui,
) -> Result<()> {
    models::ensure(&config.models_dir, fetch, config.inpaint).await?;
    let cache = Arc::new(Cache::new(
        &config.cache_dir,
        OCR_VERSION,
        config.cache_max_mb,
    ));
    {
        let cache = Arc::clone(&cache);
        tokio::task::spawn_blocking(move || cache.enforce_cap()).await??;
    }
    let shutdown = Arc::new(Notify::new());
    let settings = Arc::new(Settings::with_shutdown(
        &config,
        config_path,
        overrides,
        Arc::clone(&cache),
        Arc::clone(&shutdown),
    ));
    let layout = settings.layout_shared();
    let engine = {
        let (dir, device, threads, tuning) = (
            config.models_dir.clone(),
            config.device,
            config.threads,
            config.ort_tuning(),
        );
        let layout = Arc::clone(&layout);
        let mocr_batch_size = settings.mocr_batch_size_shared();
        tokio::task::spawn_blocking(move || {
            Engine::load_with(&dir, device, threads, layout, tuning, mocr_batch_size)
        })
        .await?
        .context("loading models")?
    };
    info!(device = engine.device(), "engine ready");
    let (classifier, inpainter) = if config.ort_parallel_load {
        let cls_fut = load_classifier(&config);
        let inp_fut = async {
            if config.inpaint {
                load_inpainter(
                    &config,
                    engine.provider(),
                    settings.skip_sfx_inpaint_shared(),
                )
                .await
            } else {
                None
            }
        };
        tokio::join!(cls_fut, inp_fut)
    } else {
        let classifier = load_classifier(&config).await;
        let inpainter = if config.inpaint {
            load_inpainter(
                &config,
                engine.provider(),
                settings.skip_sfx_inpaint_shared(),
            )
            .await
        } else {
            None
        };
        (classifier, inpainter)
    };
    let engine = engine.with_classifier(classifier);
    let engine: Arc<dyn PageRecognizer> = Arc::new(engine);

    {
        let updater = Arc::clone(settings.updater());
        let _ = tokio::task::spawn_blocking(move || updater.clean_up_previous()).await;
    }
    if config.check_updates && settings.updater().is_bundle() {
        let updater = Arc::clone(settings.updater());
        tokio::spawn(async move {
            let _ = updater.check(true).await;
        });
    }
    let translate_client = crate::translate::http_client()?;
    let fonts = FontStore::new(&config.models_dir, translate_client.clone());
    let region_behavior = settings.region_behavior_shared();
    let jobs = Arc::new(Jobs::with_render(
        engine,
        inpainter,
        cache,
        JobsConfig {
            fetch_concurrency: config.fetch_concurrency,
            translate_concurrency: config.translate_concurrency,
            idle: Duration::from_secs(config.job_idle_minutes.max(1).saturating_mul(60)),
            inpaint_dilate: settings.inpaint_dilate_shared(),
            skip_sfx_inpaint: settings.skip_sfx_inpaint_shared(),
            flat_bubble_cleanup: settings.flat_bubble_cleanup_shared(),
            render_cache: settings.render_cache_shared(),
            render_ahead: settings.render_ahead_shared(),
            region_behavior: Arc::clone(&region_behavior),
            ..JobsConfig::default()
        },
        lrr::http_client()?,
        RenderSetup {
            typesetter: Arc::new(
                LayoutTypesetter::new()
                    .with_font_store(Arc::clone(&fonts))
                    .with_tuning(Arc::clone(&layout))
                    .with_behavior(region_behavior),
            ),
            fonts: Some(fonts),
            client: translate_client,
        },
    ));
    let app = api::router(AppState {
        jobs: Arc::clone(&jobs),
        settings: Arc::clone(&settings),
    });
    let listener = bind_with_retry(config.listen).await?;
    if let Ok(addr) = listener.local_addr() {
        settings.set_bound_addr(addr);
    }
    info!(listen = %config.listen, public = config.allow_public, "fukidashi-server {} listening", env!("CARGO_PKG_VERSION"));
    info!(url = %settings.page_url(), "settings page");
    if let Ui::Tray {
        config_arg,
        #[cfg(all(target_os = "macos", feature = "tray"))]
        slot,
    } = ui
    {
        #[cfg(all(target_os = "macos", feature = "tray"))]
        if let Some(slot) = slot {
            slot.ready(crate::tray::TrayContext {
                jobs: Arc::clone(&jobs),
                settings: Arc::clone(&settings),
                shutdown: Arc::clone(&shutdown),
                config_arg,
            });
        } else {
            start_tray(&jobs, &settings, &shutdown, config_arg)?;
        }
        #[cfg(not(all(target_os = "macos", feature = "tray")))]
        start_tray(&jobs, &settings, &shutdown, config_arg)?;
    }
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let shutdown_signal = Arc::clone(&shutdown);
    let mut serve_fut = std::pin::pin!(
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    // Also wake the tray task so its icon unregisters immediately.
                    shutdown_signal.notify_waiters();
                }
                () = shutdown_signal.notified() => {}
            }
            info!("shutting down");
            let _ = shutdown_tx.send(());
        })
        .into_future()
    );
    tokio::select! {
        res = &mut serve_fut => {
            res?;
        }
        () = async {
            let _ = shutdown_rx.await;
            tokio::time::sleep(SHUTDOWN_DRAIN_TIMEOUT).await;
        } => {
            warn!(
                timeout_secs = SHUTDOWN_DRAIN_TIMEOUT.as_secs(),
                "forcing shutdown after HTTP drain timeout"
            );
        }
    }
    Ok(())
}

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

const BIND_RETRY_INTERVAL: Duration = Duration::from_millis(200);
const BIND_MAX_ATTEMPTS: usize = 50; // ~10s for a restarting process to release the port

async fn bind_with_retry(addr: SocketAddr) -> Result<tokio::net::TcpListener> {
    let mut logged = false;
    let mut attempts = 0;
    loop {
        match tokio::net::TcpListener::bind(addr).await {
            Ok(listener) => return Ok(listener),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse && attempts < BIND_MAX_ATTEMPTS => {
                attempts += 1;
                if !logged {
                    info!(
                        listen = %addr,
                        "port still in use; waiting for previous instance to exit"
                    );
                    logged = true;
                }
                tokio::time::sleep(BIND_RETRY_INTERVAL).await;
            }
            Err(e) => return Err(e).with_context(|| format!("binding {addr}")),
        }
    }
}

#[cfg(feature = "tray")]
fn start_tray(
    jobs: &Arc<Jobs>,
    settings: &Arc<Settings>,
    shutdown: &Arc<Notify>,
    config_arg: Option<PathBuf>,
) -> Result<()> {
    crate::tray::spawn(crate::tray::TrayContext {
        jobs: Arc::clone(jobs),
        settings: Arc::clone(settings),
        shutdown: Arc::clone(shutdown),
        config_arg,
    });
    Ok(())
}

#[cfg(not(feature = "tray"))]
fn start_tray(_: &Arc<Jobs>, _: &Arc<Settings>, _: &Arc<Notify>, _: Option<PathBuf>) -> Result<()> {
    anyhow::bail!("this build has no tray (Cargo feature `tray`)")
}
