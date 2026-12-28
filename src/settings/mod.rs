//! Settings page: live settings, `config.toml` writes, loopback-only routes.

mod guard;
mod routes;
mod store;

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use serde::Serialize;
use tokio::sync::{Mutex, Notify};
use tokio::task::spawn_blocking;
use tracing::{info, warn};

use crate::api::ApiError;
use crate::cache::Cache;
use crate::config::{
    Config, FileConfig, Overrides, TranslateFallback, validate_translate_fallbacks,
};
use crate::engine::classify::{RegionRole, RegionStyle};
use crate::engine::device::{OrtOptLevel, WebGpuValidation};
use crate::jobs::Jobs;
use crate::layout::SharedLayout;
use crate::logging;
use crate::render::RenderProfile;
use crate::render::behavior::{RegionBehavior, RolePolicy, StyleOverride};
use crate::render::fonts;
use crate::render::request::{RenderRequest, TranslateDefaults};
use crate::translate::{BackendKind, PromptStyle, lang};
use crate::update::Updater;

pub use routes::routes;
use store::{FallbackUpdate, SettingsUpdate};

const LIVE: &str = "live";
const RESTART: &str = "restart";

/// Settings that can change while the server runs, plus the `config.toml` they persist to.
#[derive(Debug)]
pub struct Settings {
    /// `config.toml` to write.
    file: Option<PathBuf>,
    /// Command-line flags; they win over the file and are shown as such.
    overrides: Overrides,
    /// Config at start: restart-needed comparison, source of the restart fields.
    started: Config,
    /// Actual bound socket address (updated once the listener binds).
    bound_addr: RwLock<SocketAddr>,
    cache: Arc<Cache>,
    allow_public: AtomicBool,
    settings_allow_remote: AtomicBool,
    settings_allowed_ips: RwLock<Vec<String>>,
    inpaint_dilate: Arc<AtomicUsize>,
    mocr_batch_size: Arc<AtomicUsize>,
    skip_sfx_inpaint: Arc<AtomicBool>,
    flat_bubble_cleanup: Arc<AtomicBool>,
    check_updates: AtomicBool,
    render_cache: Arc<AtomicBool>,
    render_ahead: Arc<AtomicUsize>,
    /// Layout knobs shared with the engine and the typesetter.
    layout: SharedLayout,
    /// Per-role pipeline and per-style typesetting overrides shared with jobs and the typesetter.
    region_behavior: Arc<RwLock<RegionBehavior>>,
    /// Defaults of the render profile of a book, read when it is opened.
    translate: RwLock<TranslateDefaults>,
    /// Normalised base URLs; empty = any server.
    allowed_lrr: RwLock<Vec<String>>,
    /// Serialises `config.toml` writes together with in-memory live updates.
    apply_lock: Mutex<()>,
    restart_pending: AtomicBool,
    updater: Arc<Updater>,
}

impl Settings {
    /// Creates live settings from the startup [`Config`], optional config path, and CLI [`Overrides`].
    pub fn new(
        config: &Config,
        file: Option<PathBuf>,
        overrides: Overrides,
        cache: Arc<Cache>,
    ) -> Self {
        Self::with_shutdown(config, file, overrides, cache, Arc::new(Notify::new()))
    }

    /// Creates live settings wired to the server's graceful-shutdown notifier for self-update restarts.
    pub fn with_shutdown(
        config: &Config,
        file: Option<PathBuf>,
        overrides: Overrides,
        cache: Arc<Cache>,
        shutdown: Arc<Notify>,
    ) -> Self {
        Self {
            file,
            overrides,
            started: config.clone(),
            bound_addr: RwLock::new(config.listen),
            cache,
            allow_public: AtomicBool::new(config.allow_public),
            settings_allow_remote: AtomicBool::new(config.settings_allow_remote),
            settings_allowed_ips: RwLock::new(config.settings_allowed_ips.clone()),
            inpaint_dilate: Arc::new(AtomicUsize::new(config.inpaint_dilate)),
            mocr_batch_size: Arc::new(AtomicUsize::new(config.mocr_batch_size)),
            skip_sfx_inpaint: Arc::new(AtomicBool::new(config.skip_sfx_inpaint)),
            flat_bubble_cleanup: Arc::new(AtomicBool::new(config.flat_bubble_cleanup)),
            check_updates: AtomicBool::new(config.check_updates),
            render_cache: Arc::new(AtomicBool::new(config.render_cache)),
            render_ahead: Arc::new(AtomicUsize::new(config.render_ahead)),
            layout: Arc::new(RwLock::new(config.layout)),
            region_behavior: Arc::new(RwLock::new(config.region_behavior.clone())),
            translate: RwLock::new(TranslateDefaults::from_config(config)),
            allowed_lrr: RwLock::new(config.allowed_lrr_servers.clone()),
            apply_lock: Mutex::new(()),
            restart_pending: AtomicBool::new(false),
            updater: Arc::new(Updater::new(shutdown)),
        }
    }

    /// Updates the bound socket address after the listener binds (e.g. when port `0` is used).
    pub fn set_bound_addr(&self, addr: SocketAddr) {
        *self.bound_addr.write().expect("lock poisoned") = addr;
    }

    /// Bound IP when it is neither unspecified nor loopback.
    fn bound_ip(&self) -> Option<IpAddr> {
        let ip = self
            .bound_addr
            .read()
            .expect("lock poisoned")
            .ip()
            .to_canonical();
        (!ip.is_unspecified() && !ip.is_loopback()).then_some(ip)
    }

    /// Whether peers outside the LAN ranges are accepted.
    pub fn allow_public(&self) -> bool {
        self.allow_public.load(Ordering::Relaxed)
    }

    /// Whether `/settings` and `/v1/settings*` accept non-loopback peers.
    pub fn settings_allow_remote(&self) -> bool {
        self.settings_allow_remote.load(Ordering::Relaxed)
    }

    /// Whether `ip` is allowed to access `/settings` and `/v1/settings*`.
    pub fn settings_ip_allowed(&self, ip: IpAddr) -> bool {
        if self.is_local(ip) {
            return true;
        }
        if !self.settings_allow_remote() {
            return false;
        }
        let list = self.settings_allowed_ips.read().expect("lock poisoned");
        if list.is_empty() {
            crate::lan::is_lan(ip) || self.allow_public()
        } else {
            crate::config::ip_in_whitelist(ip, &list)
        }
    }

    /// Whether startup update checks are enabled.
    pub fn check_updates(&self) -> bool {
        self.check_updates.load(Ordering::Relaxed)
    }

    /// Whether any saved setting requires a server restart to take effect.
    pub fn has_restart_pending(&self) -> bool {
        self.restart_pending.load(Ordering::Relaxed)
    }

    fn any_restart_pending(&self, saved: Option<&FileConfig>) -> bool {
        let default = Config::default();
        let started = &self.started;
        let o = &self.overrides;
        let pending = |overridden: bool, differs: bool| !overridden && differs;

        pending(
            o.listen.is_some(),
            saved.and_then(|f| f.listen).unwrap_or(default.listen) != started.listen,
        ) || pending(
            o.device.is_some(),
            saved.and_then(|f| f.device).unwrap_or(default.device) != started.device,
        ) || pending(
            o.models_dir.is_some(),
            saved
                .and_then(|f| f.models_dir.as_ref())
                .unwrap_or(&default.models_dir)
                != &started.models_dir,
        ) || pending(
            o.cache_dir.is_some(),
            saved
                .and_then(|f| f.cache_dir.as_ref())
                .unwrap_or(&default.cache_dir)
                != &started.cache_dir,
        ) || pending(
            o.inpaint || o.no_inpaint,
            saved.and_then(|f| f.inpaint).unwrap_or(default.inpaint) != started.inpaint,
        ) || pending(
            false,
            saved
                .and_then(|f| f.fetch_concurrency)
                .unwrap_or(default.fetch_concurrency)
                != started.fetch_concurrency,
        ) || pending(
            false,
            saved
                .and_then(|f| f.translate_concurrency)
                .unwrap_or(default.translate_concurrency)
                != started.translate_concurrency,
        ) || pending(
            false,
            saved
                .and_then(|f| f.job_idle_minutes)
                .unwrap_or(default.job_idle_minutes)
                != started.job_idle_minutes,
        ) || pending(
            o.threads.is_some(),
            saved.and_then(|f| f.threads) != started.threads,
        ) || pending(
            false,
            saved
                .and_then(|f| f.ort_opt_level)
                .unwrap_or(default.ort_opt_level)
                != started.ort_opt_level,
        ) || pending(
            false,
            saved
                .and_then(|f| f.ort_cache_optimized)
                .unwrap_or(default.ort_cache_optimized)
                != started.ort_cache_optimized,
        ) || pending(
            false,
            saved
                .and_then(|f| f.ort_parallel_load)
                .unwrap_or(default.ort_parallel_load)
                != started.ort_parallel_load,
        ) || pending(
            false,
            saved
                .and_then(|f| f.ort_memory_pattern)
                .unwrap_or(default.ort_memory_pattern)
                != started.ort_memory_pattern,
        ) || pending(
            false,
            saved
                .and_then(|f| f.webgpu_graph_capture)
                .unwrap_or(default.webgpu_graph_capture)
                != started.webgpu_graph_capture,
        ) || pending(
            false,
            saved
                .and_then(|f| f.webgpu_validation)
                .unwrap_or(default.webgpu_validation)
                != started.webgpu_validation,
        ) || pending(
            o.classifier_model.is_some(),
            saved.and_then(|f| f.classifier_model.as_ref()) != started.classifier_model.as_ref(),
        )
    }

    /// In-app self-updater.
    pub fn updater(&self) -> &Arc<Updater> {
        &self.updater
    }

    /// Shared live `inpaint_dilate` setting for the job worker.
    pub fn inpaint_dilate_shared(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.inpaint_dilate)
    }

    /// Shared live `mocr_batch_size` setting for the OCR recognizer.
    pub fn mocr_batch_size_shared(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.mocr_batch_size)
    }

    /// Shared live `skip_sfx_inpaint` setting for the inpainter and render worker.
    pub fn skip_sfx_inpaint_shared(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.skip_sfx_inpaint)
    }

    /// Shared live `flat_bubble_cleanup` setting for the render worker.
    pub fn flat_bubble_cleanup_shared(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flat_bubble_cleanup)
    }

    /// Shared live `render_cache` setting for the job worker.
    pub fn render_cache_shared(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.render_cache)
    }

    /// Shared live `render_ahead` setting for the job worker.
    pub fn render_ahead_shared(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.render_ahead)
    }

    /// Shared live layout knobs for the engine and the typesetter.
    pub fn layout_shared(&self) -> SharedLayout {
        Arc::clone(&self.layout)
    }

    /// Shared live region behavior (per-role policies and style overrides).
    pub fn region_behavior_shared(&self) -> Arc<RwLock<RegionBehavior>> {
        Arc::clone(&self.region_behavior)
    }

    pub(super) fn translate_defaults(&self) -> TranslateDefaults {
        self.translate.read().expect("lock poisoned").clone()
    }

    /// Builds the render profile of a book from the `render` object of its open request and
    /// the current translation defaults.
    ///
    /// # Errors
    /// [`ApiError::BadRequest`] for an unknown language, font or colour, or a bad URL.
    pub fn render_profile(
        &self,
        request: RenderRequest,
        client: &reqwest::Client,
    ) -> Result<Arc<RenderProfile>, ApiError> {
        let defaults = self.translate.read().expect("lock poisoned").clone();
        let mut profile = request
            .build(&defaults, client)
            .map_err(|e| ApiError::BadRequest(format!("render: {e}")))?;
        profile.split_parts = self.layout.read().expect("lock poisoned").split;
        Ok(Arc::new(profile))
    }

    /// `base` is normalised; an empty list allows every server.
    pub fn lrr_allowed(&self, base: &str) -> bool {
        let list = self.allowed_lrr.read().expect("lock poisoned");
        list.is_empty() || list.iter().any(|b| b == base)
    }

    /// Loopback, or the address the server is bound to (same host).
    pub fn is_local(&self, ip: IpAddr) -> bool {
        let ip = ip.to_canonical();
        ip.is_loopback() || Some(ip) == self.bound_ip()
    }

    /// URL of the settings page as seen from this computer.
    pub fn page_url(&self) -> String {
        let bound = *self.bound_addr.read().expect("lock poisoned");
        let port = bound.port();
        let ip = match self.bound_ip() {
            Some(ip) => ip,
            None if bound.is_ipv6() => IpAddr::V6(Ipv6Addr::LOCALHOST),
            None => IpAddr::V4(Ipv4Addr::LOCALHOST),
        };
        let addr = SocketAddr::new(ip, port);
        format!("http://{addr}/settings")
    }

    /// The file as saved now (hand edits included) and the error when it cannot be read.
    fn read_saved(&self) -> (Option<FileConfig>, Option<String>) {
        let Some(path) = &self.file else {
            return (None, None);
        };
        match FileConfig::read(path) {
            Ok(file) => (file, None),
            Err(e) => (None, Some(format!("{e:#}"))),
        }
    }

    fn view(
        &self,
        jobs: &Jobs,
        saved: Option<&FileConfig>,
        file_error: Option<String>,
        cache_bytes: u64,
    ) -> SettingsView {
        let default = Config::default();
        let started = &self.started;
        let o = &self.overrides;
        let pending = |flag: Option<&str>, differs: bool| flag.is_none() && differs;

        let listen_flag = o.listen.map(|_| "--listen");
        let saved_listen = saved.and_then(|f| f.listen);
        let device_flag = o.device.map(|_| "--device");
        let saved_device = saved.and_then(|f| f.device);
        let models_flag = o.models_dir.as_ref().map(|_| "--models-dir");
        let saved_models = saved.and_then(|f| f.models_dir.clone());
        let cache_dir_flag = o.cache_dir.as_ref().map(|_| "--cache-dir");
        let saved_cache_dir = saved.and_then(|f| f.cache_dir.clone());
        let cache_flag = o.cache_max_mb.map(|_| "--cache-max-mb");
        let public_flag = o.allow_public.then_some("--allow-public");
        let saved_fetch_concurrency = saved.and_then(|f| f.fetch_concurrency);
        let saved_translate_concurrency = saved.and_then(|f| f.translate_concurrency);
        let saved_job_idle_minutes = saved.and_then(|f| f.job_idle_minutes);
        let threads_flag = o.threads.map(|_| "--threads");
        let saved_threads = saved.and_then(|f| f.threads);
        let saved_ort_opt_level = saved.and_then(|f| f.ort_opt_level);
        let saved_ort_cache_optimized = saved.and_then(|f| f.ort_cache_optimized);
        let saved_ort_parallel_load = saved.and_then(|f| f.ort_parallel_load);
        let saved_ort_memory_pattern = saved.and_then(|f| f.ort_memory_pattern);
        let saved_webgpu_graph_capture = saved.and_then(|f| f.webgpu_graph_capture);
        let saved_webgpu_validation = saved.and_then(|f| f.webgpu_validation);
        let inpaint_flag = if o.no_inpaint {
            Some("--no-inpaint")
        } else if o.inpaint {
            Some("--inpaint")
        } else {
            None
        };
        let saved_inpaint = saved.and_then(|f| f.inpaint);
        let inpaint_dilate_flag = o.inpaint_dilate.map(|_| "--inpaint-dilate");
        let classifier_flag = o.classifier_model.as_ref().map(|_| "--classifier-model");
        let saved_classifier = saved.and_then(|f| f.classifier_model.clone());
        let allowed = self.allowed_lrr.read().expect("lock poisoned").clone();
        let tr = self.translate.read().expect("lock poisoned").clone();
        let layout = *self.layout.read().expect("lock poisoned");
        let default_layout = default.layout;
        let behavior = self.region_behavior.read().expect("lock poisoned").clone();
        let default_behavior = RegionBehavior::default();
        let saved_roles = saved.and_then(|f| f.region_roles.as_ref()).map(|ov| {
            let mut b = RegionBehavior::default();
            b.apply_overrides(Some(ov), None, None);
            b.roles
        });
        let saved_styles = saved.and_then(|f| f.region_styles.as_ref()).map(|ov| {
            let mut b = RegionBehavior::default();
            b.apply_overrides(None, Some(ov), None);
            b.styles
        });
        let saved_role_styles = saved.and_then(|f| f.role_styles.as_ref()).map(|ov| {
            let mut b = RegionBehavior::default();
            b.apply_overrides(None, None, Some(ov));
            b.role_styles
        });

        let fields = SettingsFields {
            listen: FieldView {
                value: started.listen.to_string(),
                saved: saved_listen.map(|v| v.to_string()),
                default: default.listen.to_string(),
                flag: listen_flag,
                apply: RESTART,
                restart_pending: pending(
                    listen_flag,
                    saved_listen.unwrap_or(default.listen) != started.listen,
                ),
            },
            device: FieldView {
                value: started.device.as_str(),
                saved: saved_device.map(|v| v.as_str()),
                default: default.device.as_str(),
                flag: device_flag,
                apply: RESTART,
                restart_pending: pending(
                    device_flag,
                    saved_device.unwrap_or(default.device) != started.device,
                ),
            },
            models_dir: FieldView {
                value: started.models_dir.to_string_lossy().into_owned(),
                saved: saved_models
                    .as_ref()
                    .map(|v| v.to_string_lossy().into_owned()),
                default: default.models_dir.to_string_lossy().into_owned(),
                flag: models_flag,
                apply: RESTART,
                restart_pending: pending(
                    models_flag,
                    saved_models.as_ref().unwrap_or(&default.models_dir) != &started.models_dir,
                ),
            },
            cache_dir: FieldView {
                value: started.cache_dir.to_string_lossy().into_owned(),
                saved: saved_cache_dir
                    .as_ref()
                    .map(|v| v.to_string_lossy().into_owned()),
                default: default.cache_dir.to_string_lossy().into_owned(),
                flag: cache_dir_flag,
                apply: RESTART,
                restart_pending: pending(
                    cache_dir_flag,
                    saved_cache_dir.as_ref().unwrap_or(&default.cache_dir) != &started.cache_dir,
                ),
            },
            inpaint: FieldView {
                value: started.inpaint,
                saved: saved_inpaint,
                default: default.inpaint,
                flag: inpaint_flag,
                apply: RESTART,
                restart_pending: pending(
                    inpaint_flag,
                    saved_inpaint.unwrap_or(default.inpaint) != started.inpaint,
                ),
            },
            inpaint_dilate: FieldView {
                value: self.inpaint_dilate.load(Ordering::Relaxed),
                saved: saved.and_then(|f| f.inpaint_dilate),
                default: default.inpaint_dilate,
                flag: inpaint_dilate_flag,
                apply: LIVE,
                restart_pending: false,
            },
            classifier_model: FieldView {
                value: started
                    .classifier_model
                    .as_ref()
                    .map(|v| v.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                saved: saved_classifier
                    .as_ref()
                    .map(|v| v.to_string_lossy().into_owned()),
                default: String::new(),
                flag: classifier_flag,
                apply: RESTART,
                restart_pending: pending(
                    classifier_flag,
                    saved_classifier.as_ref() != started.classifier_model.as_ref(),
                ),
            },
            skip_sfx_inpaint: live_field(
                self.skip_sfx_inpaint.load(Ordering::Relaxed),
                saved.and_then(|f| f.skip_sfx_inpaint),
                default.skip_sfx_inpaint,
            ),
            flat_bubble_cleanup: live_field(
                self.flat_bubble_cleanup.load(Ordering::Relaxed),
                saved.and_then(|f| f.flat_bubble_cleanup),
                default.flat_bubble_cleanup,
            ),
            cache_max_mb: FieldView {
                value: self.cache.max_mb(),
                saved: saved.and_then(|f| f.cache_max_mb),
                default: default.cache_max_mb,
                flag: cache_flag,
                apply: LIVE,
                restart_pending: false,
            },
            allow_public: FieldView {
                value: self.allow_public(),
                saved: saved.and_then(|f| f.allow_public),
                default: default.allow_public,
                flag: public_flag,
                apply: LIVE,
                restart_pending: false,
            },
            settings_allow_remote: FieldView {
                value: self.settings_allow_remote(),
                saved: saved.and_then(|f| f.settings_allow_remote),
                default: default.settings_allow_remote,
                flag: None,
                apply: LIVE,
                restart_pending: false,
            },
            settings_allowed_ips: FieldView {
                value: self
                    .settings_allowed_ips
                    .read()
                    .expect("lock poisoned")
                    .clone(),
                saved: saved.and_then(|f| f.settings_allowed_ips.clone()),
                default: default.settings_allowed_ips,
                flag: None,
                apply: LIVE,
                restart_pending: false,
            },
            fetch_concurrency: FieldView {
                value: started.fetch_concurrency,
                saved: saved_fetch_concurrency,
                default: default.fetch_concurrency,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_fetch_concurrency.unwrap_or(default.fetch_concurrency)
                        != started.fetch_concurrency,
                ),
            },
            translate_concurrency: FieldView {
                value: started.translate_concurrency,
                saved: saved_translate_concurrency,
                default: default.translate_concurrency,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_translate_concurrency.unwrap_or(default.translate_concurrency)
                        != started.translate_concurrency,
                ),
            },
            job_idle_minutes: FieldView {
                value: started.job_idle_minutes,
                saved: saved_job_idle_minutes,
                default: default.job_idle_minutes,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_job_idle_minutes.unwrap_or(default.job_idle_minutes)
                        != started.job_idle_minutes,
                ),
            },
            threads: FieldView {
                value: started.threads,
                saved: saved_threads.map(Some),
                default: default.threads,
                flag: threads_flag,
                apply: RESTART,
                restart_pending: pending(threads_flag, saved_threads != started.threads),
            },
            ort_opt_level: FieldView {
                value: started.ort_opt_level,
                saved: saved_ort_opt_level,
                default: default.ort_opt_level,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_ort_opt_level.unwrap_or(default.ort_opt_level) != started.ort_opt_level,
                ),
            },
            ort_cache_optimized: FieldView {
                value: started.ort_cache_optimized,
                saved: saved_ort_cache_optimized,
                default: default.ort_cache_optimized,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_ort_cache_optimized.unwrap_or(default.ort_cache_optimized)
                        != started.ort_cache_optimized,
                ),
            },
            ort_parallel_load: FieldView {
                value: started.ort_parallel_load,
                saved: saved_ort_parallel_load,
                default: default.ort_parallel_load,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_ort_parallel_load.unwrap_or(default.ort_parallel_load)
                        != started.ort_parallel_load,
                ),
            },
            ort_memory_pattern: FieldView {
                value: started.ort_memory_pattern,
                saved: saved_ort_memory_pattern,
                default: default.ort_memory_pattern,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_ort_memory_pattern.unwrap_or(default.ort_memory_pattern)
                        != started.ort_memory_pattern,
                ),
            },
            webgpu_graph_capture: FieldView {
                value: started.webgpu_graph_capture,
                saved: saved_webgpu_graph_capture,
                default: default.webgpu_graph_capture,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_webgpu_graph_capture.unwrap_or(default.webgpu_graph_capture)
                        != started.webgpu_graph_capture,
                ),
            },
            webgpu_validation: FieldView {
                value: started.webgpu_validation,
                saved: saved_webgpu_validation,
                default: default.webgpu_validation,
                flag: None,
                apply: RESTART,
                restart_pending: pending(
                    None,
                    saved_webgpu_validation.unwrap_or(default.webgpu_validation)
                        != started.webgpu_validation,
                ),
            },
            mocr_batch_size: live_field(
                self.mocr_batch_size.load(Ordering::Relaxed),
                saved.and_then(|f| f.mocr_batch_size),
                default.mocr_batch_size,
            ),
            allowed_lrr_servers: FieldView {
                value: allowed,
                saved: saved.and_then(|f| f.allowed_lrr_servers.clone()),
                default: default.allowed_lrr_servers,
                flag: None,
                apply: LIVE,
                restart_pending: false,
            },
            check_updates: FieldView {
                value: self.check_updates(),
                saved: saved.and_then(|f| f.check_updates),
                default: default.check_updates,
                flag: None,
                apply: LIVE,
                restart_pending: false,
            },
            render_cache: live_field(
                self.render_cache.load(Ordering::Relaxed),
                saved.and_then(|f| f.render_cache),
                default.render_cache,
            ),
            render_ahead: live_field(
                self.render_ahead.load(Ordering::Relaxed),
                saved.and_then(|f| f.render_ahead),
                default.render_ahead,
            ),
            split_bubbles: live_field(
                layout.split,
                saved.and_then(|f| f.split_bubbles),
                default_layout.split,
            ),
            split_waist_ratio: live_field(
                layout.trace.waist_ratio,
                saved.and_then(|f| f.split_waist_ratio),
                default_layout.trace.waist_ratio,
            ),
            split_min_lobe: live_field(
                layout.trace.min_lobe,
                saved.and_then(|f| f.split_min_lobe),
                default_layout.trace.min_lobe,
            ),
            bubble_color_tolerance: live_field(
                layout.trace.color_tol,
                saved.and_then(|f| f.bubble_color_tolerance),
                default_layout.trace.color_tol,
            ),
            bubble_seal_gap: live_field(
                layout.trace.seal_radius,
                saved.and_then(|f| f.bubble_seal_gap),
                default_layout.trace.seal_radius,
            ),
            bubble_border_inset: live_field(
                layout.trace.border_inset,
                saved.and_then(|f| f.bubble_border_inset),
                default_layout.trace.border_inset,
            ),
            bubble_leak_area_max: live_field(
                layout.trace.leak_area_max,
                saved.and_then(|f| f.bubble_leak_area_max),
                default_layout.trace.leak_area_max,
            ),
            bubble_outside_min: live_field(
                layout.trace.outside_min,
                saved.and_then(|f| f.bubble_outside_min),
                default_layout.trace.outside_min,
            ),
            room_max_aspect: live_field(
                layout.trace.room_max_aspect,
                saved.and_then(|f| f.room_max_aspect),
                default_layout.trace.room_max_aspect,
            ),
            room_clean: live_field(
                layout.trace.room_clean,
                saved.and_then(|f| f.room_clean),
                default_layout.trace.room_clean,
            ),
            text_padding: live_field(
                layout.typeset.padding,
                saved.and_then(|f| f.text_padding),
                default_layout.typeset.padding,
            ),
            text_vertical_min_aspect: live_field(
                layout.typeset.vertical_min_aspect,
                saved.and_then(|f| f.text_vertical_min_aspect),
                default_layout.typeset.vertical_min_aspect,
            ),
            text_art_grow: live_field(
                layout.typeset.art_grow,
                saved.and_then(|f| f.text_art_grow),
                default_layout.typeset.art_grow,
            ),
            text_bubble_grow_limit: live_field(
                layout.typeset.grow_limit,
                saved.and_then(|f| f.text_bubble_grow_limit),
                default_layout.typeset.grow_limit,
            ),
            text_art_max_factor: live_field(
                layout.typeset.art_max_factor,
                saved.and_then(|f| f.text_art_max_factor),
                default_layout.typeset.art_max_factor,
            ),
            text_font_size_aware: live_field(
                layout.typeset.font_size_aware,
                saved.and_then(|f| f.text_font_size_aware),
                default_layout.typeset.font_size_aware,
            ),
            text_fill_bubble: live_field(
                layout.typeset.fill_bubble,
                saved.and_then(|f| f.text_fill_bubble),
                default_layout.typeset.fill_bubble,
            ),
            translate_backend: live_field(
                tr.backend.as_str(),
                saved
                    .and_then(|f| f.translate_backend)
                    .map(BackendKind::as_str),
                default.translate_backend.as_str(),
            ),
            translate_target: live_field(
                tr.target.clone(),
                saved.and_then(|f| f.translate_target.clone()),
                default.translate_target.clone(),
            ),
            openai_base_url: live_field(
                tr.openai_base_url.clone(),
                saved.and_then(|f| f.openai_base_url.clone()),
                default.openai_base_url.clone(),
            ),
            openai_model: live_field(
                tr.openai_model.clone(),
                saved.and_then(|f| f.openai_model.clone()),
                default.openai_model.clone(),
            ),
            openai_prompt_style: live_field(
                tr.openai_prompt_style.map_or("auto", |s| s.as_str()),
                saved
                    .and_then(|f| f.openai_prompt_style.as_deref())
                    .and_then(|s| PromptStyle::parse_opt(s).ok())
                    .map(|opt| opt.map_or("auto", |s| s.as_str())),
                default.openai_prompt_style.map_or("auto", |s| s.as_str()),
            ),
            openai_api_key: SecretView {
                set: tr.openai_api_key.is_some(),
                saved: saved.is_some_and(|f| f.openai_api_key.is_some()),
                apply: LIVE,
            },
            translate_ttl: live_field(
                tr.translate_ttl,
                saved.and_then(|f| f.translate_ttl),
                default.translate_ttl,
            ),
            translate_fallbacks: live_field(
                tr.fallbacks.iter().map(fallback_view).collect(),
                saved
                    .and_then(|f| f.translate_fallbacks.clone())
                    .and_then(|list| validate_translate_fallbacks(list).ok())
                    .map(|list| list.iter().map(fallback_view).collect()),
                Vec::new(),
            ),
            translate_fail_threshold: live_field(
                tr.translate_fail_threshold,
                saved.and_then(|f| f.translate_fail_threshold),
                default.translate_fail_threshold,
            ),
            translate_cooldown_minutes: live_field(
                tr.translate_cooldown_minutes,
                saved.and_then(|f| f.translate_cooldown_minutes),
                default.translate_cooldown_minutes,
            ),
            allow_client_translator: live_field(
                tr.allow_client_translator,
                saved.and_then(|f| f.allow_client_translator),
                default.allow_client_translator,
            ),
            region_roles: live_field(behavior.roles, saved_roles, default_behavior.roles),
            region_styles: live_field(behavior.styles, saved_styles, default_behavior.styles),
            role_styles: live_field(
                behavior.role_styles,
                saved_role_styles,
                default_behavior.role_styles,
            ),
        };

        let any_pending = fields.listen.restart_pending
            || fields.device.restart_pending
            || fields.models_dir.restart_pending
            || fields.cache_dir.restart_pending
            || fields.inpaint.restart_pending
            || fields.fetch_concurrency.restart_pending
            || fields.translate_concurrency.restart_pending
            || fields.job_idle_minutes.restart_pending
            || fields.threads.restart_pending
            || fields.ort_opt_level.restart_pending
            || fields.ort_cache_optimized.restart_pending
            || fields.ort_parallel_load.restart_pending
            || fields.ort_memory_pattern.restart_pending
            || fields.webgpu_graph_capture.restart_pending
            || fields.webgpu_validation.restart_pending
            || fields.classifier_model.restart_pending;
        self.restart_pending.store(any_pending, Ordering::Relaxed);

        SettingsView {
            config_file: self.file.as_ref().map(|p| p.display().to_string()),
            log_file: logging::log_pattern(),
            file_error,
            fields,
            choices: SettingsChoices {
                translate_backends: [
                    BackendKind::GoogleWeb,
                    BackendKind::BingWeb,
                    BackendKind::DeeplWeb,
                    BackendKind::Openai,
                ]
                .map(BackendKind::as_str),
                openai_prompt_styles: [
                    "auto",
                    PromptStyle::Plamo.as_str(),
                    PromptStyle::Index.as_str(),
                    PromptStyle::Gemma.as_str(),
                    PromptStyle::ChatJson.as_str(),
                ],
                translate_languages: lang::all()
                    .iter()
                    .map(|l| LangChoice {
                        code: l.code,
                        label: l.label,
                    })
                    .collect(),
                fonts: fonts::FONTS
                    .iter()
                    .map(|f| FontChoice {
                        name: f.name,
                        family: f.family,
                        weight: f.weight,
                    })
                    .collect(),
            },
            status: SettingsStatus {
                version: env!("CARGO_PKG_VERSION"),
                pid: std::process::id(),
                device: jobs.device().to_owned(),
                queue: jobs.queue(),
                pages_read: jobs.pages_read(),
                paused: jobs.is_paused(),
                cache_bytes,
                cache_max_mb: self.cache.max_mb(),
            },
        }
    }

    /// Validates `update`, merges it into `config.toml` and applies the live fields.
    async fn apply(self: Arc<Self>, mut update: SettingsUpdate) -> Result<(), ApiError> {
        update
            .validate()
            .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
        let Some(file) = self.file.clone() else {
            return Err(ApiError::ConfigFile(
                "no config file location; start with --config".into(),
            ));
        };

        let mut changed = Vec::new();
        let mut lowered_cache_cap = false;
        {
            // Keep disk write and in-memory updates in one transaction so concurrent PUTs cannot reorder them.
            let _guard = self.apply_lock.lock().await;
            if let Some(fallbacks) = &mut update.translate_fallbacks {
                let existing = self
                    .translate
                    .read()
                    .expect("lock poisoned")
                    .fallbacks
                    .clone();
                resolve_fallback_keys(fallbacks, &existing);
            }
            let written = update.clone();
            let file_for_read = file.clone();
            let saved = spawn_blocking(move || {
                store::write_file(&file, &written)?;
                Ok::<_, ApiError>(FileConfig::read(&file_for_read).ok().flatten())
            })
            .await
            .map_err(|_| ApiError::Internal)??;
            self.restart_pending
                .store(self.any_restart_pending(saved.as_ref()), Ordering::Relaxed);

            if let Some(mb) = update.cache_max_mb {
                changed.push("cache_max_mb");
                if self.overrides.cache_max_mb.is_none() {
                    let prev = self.cache.max_mb();
                    self.cache.set_max_mb(mb);
                    if mb < prev {
                        lowered_cache_cap = true;
                    }
                }
            }
            if let Some(public) = update.allow_public {
                changed.push("allow_public");
                if !self.overrides.allow_public {
                    self.allow_public.store(public, Ordering::Relaxed);
                }
            }
            if let Some(remote) = update.settings_allow_remote {
                changed.push("settings_allow_remote");
                self.settings_allow_remote.store(remote, Ordering::Relaxed);
            }
            if let Some(list) = update.settings_allowed_ips {
                changed.push("settings_allowed_ips");
                *self.settings_allowed_ips.write().expect("lock poisoned") = list;
            }
            if let Some(dilate) = update.inpaint_dilate {
                changed.push("inpaint_dilate");
                if self.overrides.inpaint_dilate.is_none() {
                    self.inpaint_dilate.store(dilate, Ordering::Relaxed);
                }
            }
            if let Some(batch) = update.mocr_batch_size {
                changed.push("mocr_batch_size");
                self.mocr_batch_size.store(batch, Ordering::Relaxed);
            }
            if let Some(skip) = update.skip_sfx_inpaint {
                changed.push("skip_sfx_inpaint");
                self.skip_sfx_inpaint.store(skip, Ordering::Relaxed);
            }
            if let Some(flat) = update.flat_bubble_cleanup {
                changed.push("flat_bubble_cleanup");
                self.flat_bubble_cleanup.store(flat, Ordering::Relaxed);
            }
            if let Some(v) = update.render_cache {
                changed.push("render_cache");
                self.render_cache.store(v, Ordering::Relaxed);
            }
            if let Some(v) = update.render_ahead {
                changed.push("render_ahead");
                self.render_ahead.store(v, Ordering::Relaxed);
            }
            {
                let mut l = self.layout.write().expect("lock poisoned");
                if let Some(v) = update.split_bubbles {
                    changed.push("split_bubbles");
                    l.split = v;
                }
                if let Some(v) = update.split_waist_ratio {
                    changed.push("split_waist_ratio");
                    l.trace.waist_ratio = v;
                }
                if let Some(v) = update.split_min_lobe {
                    changed.push("split_min_lobe");
                    l.trace.min_lobe = v;
                }
                if let Some(v) = update.bubble_color_tolerance {
                    changed.push("bubble_color_tolerance");
                    l.trace.color_tol = v;
                }
                if let Some(v) = update.bubble_seal_gap {
                    changed.push("bubble_seal_gap");
                    l.trace.seal_radius = v;
                }
                if let Some(v) = update.bubble_border_inset {
                    changed.push("bubble_border_inset");
                    l.trace.border_inset = v;
                }
                if let Some(v) = update.bubble_leak_area_max {
                    changed.push("bubble_leak_area_max");
                    l.trace.leak_area_max = v;
                }
                if let Some(v) = update.bubble_outside_min {
                    changed.push("bubble_outside_min");
                    l.trace.outside_min = v;
                }
                if let Some(v) = update.room_max_aspect {
                    changed.push("room_max_aspect");
                    l.trace.room_max_aspect = v;
                }
                if let Some(v) = update.room_clean {
                    changed.push("room_clean");
                    l.trace.room_clean = v;
                }
                if let Some(v) = update.text_padding {
                    changed.push("text_padding");
                    l.typeset.padding = v;
                }
                if let Some(v) = update.text_vertical_min_aspect {
                    changed.push("text_vertical_min_aspect");
                    l.typeset.vertical_min_aspect = v;
                }
                if let Some(v) = update.text_art_grow {
                    changed.push("text_art_grow");
                    l.typeset.art_grow = v;
                }
                if let Some(v) = update.text_bubble_grow_limit {
                    changed.push("text_bubble_grow_limit");
                    l.typeset.grow_limit = v;
                }
                if let Some(v) = update.text_art_max_factor {
                    changed.push("text_art_max_factor");
                    l.typeset.art_max_factor = v;
                }
                if let Some(v) = update.text_font_size_aware {
                    changed.push("text_font_size_aware");
                    l.typeset.font_size_aware = v;
                }
                if let Some(v) = update.text_fill_bubble {
                    changed.push("text_fill_bubble");
                    l.typeset.fill_bubble = v;
                }
            }
            {
                let mut tr = self.translate.write().expect("lock poisoned");
                let mut reset_health = false;
                if let Some(v) = update.translate_backend {
                    changed.push("translate_backend");
                    tr.backend = v;
                    reset_health = true;
                }
                if let Some(v) = &update.translate_target {
                    changed.push("translate_target");
                    tr.target.clone_from(v);
                }
                if let Some(v) = &update.openai_base_url {
                    changed.push("openai_base_url");
                    tr.openai_base_url.clone_from(v);
                    reset_health = true;
                }
                if let Some(v) = &update.openai_model {
                    changed.push("openai_model");
                    tr.openai_model.clone_from(v);
                    reset_health = true;
                }
                if let Some(v) = &update.openai_prompt_style {
                    changed.push("openai_prompt_style");
                    tr.openai_prompt_style = PromptStyle::parse_opt(v).unwrap_or(None);
                    reset_health = true;
                }
                if let Some(key) = update.openai_api_key {
                    changed.push("openai_api_key");
                    tr.openai_api_key = key;
                    reset_health = true;
                }
                if let Some(v) = update.translate_ttl {
                    changed.push("translate_ttl");
                    tr.translate_ttl = v;
                }
                if let Some(fallbacks) = update.translate_fallbacks {
                    changed.push("translate_fallbacks");
                    tr.fallbacks = fallbacks
                        .into_iter()
                        .map(|fb| TranslateFallback {
                            id: fb.id.unwrap_or_default(),
                            priority: fb.priority,
                            backend: fb.backend,
                            openai_base_url: fb.openai_base_url,
                            openai_model: fb.openai_model,
                            openai_prompt_style: fb
                                .openai_prompt_style
                                .as_deref()
                                .and_then(|s| PromptStyle::parse_opt(s).ok())
                                .flatten(),
                            openai_api_key: fb.openai_api_key.flatten(),
                            translate_ttl: fb.translate_ttl,
                        })
                        .collect();
                    reset_health = true;
                }
                if let Some(v) = update.translate_fail_threshold {
                    changed.push("translate_fail_threshold");
                    tr.translate_fail_threshold = v;
                    reset_health = true;
                }
                if let Some(v) = update.translate_cooldown_minutes {
                    changed.push("translate_cooldown_minutes");
                    tr.translate_cooldown_minutes = v;
                    reset_health = true;
                }
                if let Some(v) = update.allow_client_translator {
                    changed.push("allow_client_translator");
                    tr.allow_client_translator = v;
                }
                if reset_health {
                    tr.health.clear();
                }
            }
            if let Some(list) = update.allowed_lrr_servers {
                changed.push("allowed_lrr_servers");
                *self.allowed_lrr.write().expect("lock poisoned") = list;
            }
            if let Some(check_updates) = update.check_updates {
                changed.push("check_updates");
                self.check_updates.store(check_updates, Ordering::Relaxed);
            }
            if update.region_roles.is_some()
                || update.region_styles.is_some()
                || update.role_styles.is_some()
            {
                let mut b = self.region_behavior.write().expect("lock poisoned");
                let defaults = RegionBehavior::default();
                if update.region_roles.is_some() {
                    changed.push("region_roles");
                    b.roles = defaults.roles;
                }
                if update.region_styles.is_some() {
                    changed.push("region_styles");
                    b.styles = defaults.styles;
                }
                if update.role_styles.is_some() {
                    changed.push("role_styles");
                    b.role_styles = defaults.role_styles;
                }
                b.apply_overrides(
                    update.region_roles.as_ref(),
                    update.region_styles.as_ref(),
                    update.role_styles.as_ref(),
                );
            }
            for (set, key) in [
                (update.listen.is_some(), "listen"),
                (update.device.is_some(), "device"),
                (update.models_dir.is_some(), "models_dir"),
                (update.cache_dir.is_some(), "cache_dir"),
                (update.fetch_concurrency.is_some(), "fetch_concurrency"),
                (
                    update.translate_concurrency.is_some(),
                    "translate_concurrency",
                ),
                (update.job_idle_minutes.is_some(), "job_idle_minutes"),
                (update.threads.is_some(), "threads"),
                (update.ort_opt_level.is_some(), "ort_opt_level"),
                (update.ort_cache_optimized.is_some(), "ort_cache_optimized"),
                (update.ort_parallel_load.is_some(), "ort_parallel_load"),
                (update.ort_memory_pattern.is_some(), "ort_memory_pattern"),
                (
                    update.webgpu_graph_capture.is_some(),
                    "webgpu_graph_capture",
                ),
                (update.webgpu_validation.is_some(), "webgpu_validation"),
                (update.inpaint.is_some(), "inpaint"),
                (update.classifier_model.is_some(), "classifier_model"),
            ] {
                if set {
                    changed.push(key);
                }
            }
        }

        if lowered_cache_cap {
            let cache = Arc::clone(&self.cache);
            match spawn_blocking(move || cache.enforce_cap()).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => warn!(error = %e, "cannot enforce the new cache cap"),
                Err(e) => warn!(error = %e, "cache cap task failed"),
            }
        }
        info!(keys = ?changed, "settings saved");
        Ok(())
    }
}

#[derive(Debug, Serialize)]
struct SettingsView {
    config_file: Option<String>,
    /// Log file name pattern; `None` when file logging is off.
    log_file: Option<String>,
    file_error: Option<String>,
    fields: SettingsFields,
    /// Values the UI offers for select fields.
    choices: SettingsChoices,
    status: SettingsStatus,
}

#[derive(Debug, Serialize)]
struct SettingsChoices {
    translate_backends: [&'static str; 4],
    openai_prompt_styles: [&'static str; 5],
    translate_languages: Vec<LangChoice>,
    fonts: Vec<FontChoice>,
}

#[derive(Debug, Serialize)]
struct FontChoice {
    name: &'static str,
    family: &'static str,
    weight: u16,
}

#[derive(Debug, Serialize)]
struct LangChoice {
    code: &'static str,
    label: &'static str,
}

#[derive(Debug, Serialize)]
struct SettingsFields {
    listen: FieldView<String>,
    device: FieldView<&'static str>,
    models_dir: FieldView<String>,
    cache_dir: FieldView<String>,
    inpaint: FieldView<bool>,
    inpaint_dilate: FieldView<usize>,
    classifier_model: FieldView<String>,
    skip_sfx_inpaint: FieldView<bool>,
    flat_bubble_cleanup: FieldView<bool>,
    cache_max_mb: FieldView<u64>,
    allow_public: FieldView<bool>,
    settings_allow_remote: FieldView<bool>,
    settings_allowed_ips: FieldView<Vec<String>>,
    fetch_concurrency: FieldView<usize>,
    translate_concurrency: FieldView<usize>,
    job_idle_minutes: FieldView<u64>,
    threads: FieldView<Option<usize>>,
    ort_opt_level: FieldView<OrtOptLevel>,
    ort_cache_optimized: FieldView<bool>,
    ort_parallel_load: FieldView<bool>,
    ort_memory_pattern: FieldView<bool>,
    webgpu_graph_capture: FieldView<bool>,
    webgpu_validation: FieldView<WebGpuValidation>,
    mocr_batch_size: FieldView<usize>,
    allowed_lrr_servers: FieldView<Vec<String>>,
    check_updates: FieldView<bool>,
    render_cache: FieldView<bool>,
    render_ahead: FieldView<usize>,
    split_bubbles: FieldView<bool>,
    split_waist_ratio: FieldView<f32>,
    split_min_lobe: FieldView<f32>,
    bubble_color_tolerance: FieldView<u8>,
    bubble_seal_gap: FieldView<u32>,
    bubble_border_inset: FieldView<u32>,
    bubble_leak_area_max: FieldView<f32>,
    bubble_outside_min: FieldView<f32>,
    room_max_aspect: FieldView<f32>,
    room_clean: FieldView<f32>,
    text_padding: FieldView<f32>,
    text_vertical_min_aspect: FieldView<f32>,
    text_art_grow: FieldView<f32>,
    text_bubble_grow_limit: FieldView<f32>,
    text_art_max_factor: FieldView<f32>,
    text_font_size_aware: FieldView<bool>,
    text_fill_bubble: FieldView<bool>,
    translate_backend: FieldView<&'static str>,
    translate_target: FieldView<String>,
    openai_base_url: FieldView<String>,
    openai_model: FieldView<String>,
    openai_prompt_style: FieldView<&'static str>,
    /// Write-only: the key itself is never sent.
    openai_api_key: SecretView,
    translate_ttl: FieldView<u64>,
    translate_fallbacks: FieldView<Vec<FallbackView>>,
    translate_fail_threshold: FieldView<u32>,
    translate_cooldown_minutes: FieldView<u64>,
    allow_client_translator: FieldView<bool>,
    region_roles: FieldView<BTreeMap<RegionRole, RolePolicy>>,
    region_styles: FieldView<BTreeMap<RegionStyle, StyleOverride>>,
    role_styles: FieldView<BTreeMap<RegionRole, StyleOverride>>,
}

/// A fallback translator entry in `SettingsView`; never includes the API key.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct FallbackView {
    id: String,
    priority: u32,
    backend: &'static str,
    openai_base_url: String,
    openai_model: String,
    openai_prompt_style: &'static str,
    openai_api_key_set: bool,
    translate_ttl: u64,
}

fn fallback_view(fb: &TranslateFallback) -> FallbackView {
    FallbackView {
        id: fb.id.clone(),
        priority: fb.priority,
        backend: fb.backend.as_str(),
        openai_base_url: fb.openai_base_url.clone(),
        openai_model: fb.openai_model.clone(),
        openai_prompt_style: fb.openai_prompt_style.map_or("auto", PromptStyle::as_str),
        openai_api_key_set: fb.openai_api_key.is_some(),
        translate_ttl: fb.translate_ttl,
    }
}

/// Preserves saved fallback API keys when the update omits them (or sends `""`).
fn resolve_fallback_keys(updates: &mut [FallbackUpdate], existing: &[TranslateFallback]) {
    for fb in updates {
        if fb.openai_api_key.is_none()
            && let Some(prev) = fb
                .id
                .as_deref()
                .and_then(|id| existing.iter().find(|e| e.id == id))
            && let Some(key) = &prev.openai_api_key
        {
            fb.openai_api_key = Some(Some(key.clone()));
        }
    }
}

/// A secret setting: only whether it is set.
#[derive(Debug, Serialize)]
struct SecretView {
    /// A key is in use now.
    set: bool,
    /// The config file holds a key.
    saved: bool,
    apply: &'static str,
}

/// A field applied while running, set by the file only.
fn live_field<T>(value: T, saved: Option<T>, default: T) -> FieldView<T> {
    FieldView {
        value,
        saved,
        default,
        flag: None,
        apply: LIVE,
        restart_pending: false,
    }
}

#[derive(Debug, Serialize)]
struct FieldView<T> {
    value: T,
    saved: Option<T>,
    default: T,
    flag: Option<&'static str>,
    apply: &'static str,
    restart_pending: bool,
}

#[derive(Debug, Serialize)]
struct SettingsStatus {
    version: &'static str,
    pid: u32,
    device: String,
    queue: usize,
    pages_read: u64,
    paused: bool,
    cache_bytes: u64,
    cache_max_mb: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        Settings::new(&Config::default(), None, Overrides::default(), cache)
    }

    #[test]
    fn mapped_loopback_is_local() {
        let ip: IpAddr = "::ffff:127.0.0.1".parse().unwrap();
        assert!(settings().is_local(ip));
        assert!(!settings().is_local(IpAddr::from([8, 8, 8, 8])));
    }

    #[test]
    fn set_bound_addr_updates_page_url_and_is_local() {
        let s = settings();
        s.set_bound_addr("0.0.0.0:54321".parse().unwrap());
        assert_eq!(s.page_url(), "http://127.0.0.1:54321/settings");

        let bound: SocketAddr = "192.168.1.42:40000".parse().unwrap();
        s.set_bound_addr(bound);
        assert_eq!(s.page_url(), "http://192.168.1.42:40000/settings");
        assert!(s.is_local(bound.ip()));
    }

    struct DummyRecognizer;

    impl crate::engine::PageRecognizer for DummyRecognizer {
        fn recognize(
            &self,
            _img: &image::DynamicImage,
        ) -> anyhow::Result<crate::engine::PageResult> {
            unreachable!()
        }

        fn ocr_version(&self) -> u32 {
            1
        }

        fn device(&self) -> &str {
            "cpu"
        }
    }

    #[tokio::test]
    async fn apply_and_view_track_restart_pending_for_new_fields() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(config_path.clone()),
            Overrides::default(),
            cache,
        ));

        let (saved, err) = s.read_saved();
        assert!(err.is_none());
        let initial = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!s.has_restart_pending());
        assert_eq!(initial.status.pid, std::process::id());
        assert!(!initial.fields.cache_dir.restart_pending);
        assert!(!initial.fields.fetch_concurrency.restart_pending);
        assert!(!initial.fields.translate_concurrency.restart_pending);
        assert!(!initial.fields.job_idle_minutes.restart_pending);
        assert!(!initial.fields.threads.restart_pending);
        assert_eq!(initial.fields.threads.value, None);

        let new_cache = dir.path().join("custom-cache");
        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "cache_dir": new_cache,
            "fetch_concurrency": 6,
            "translate_concurrency": 4,
            "job_idle_minutes": 45,
            "threads": 4
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();

        let (saved, err) = s.read_saved();
        assert!(err.is_none());
        let after = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(s.has_restart_pending());
        assert!(after.fields.cache_dir.restart_pending);
        assert!(after.fields.fetch_concurrency.restart_pending);
        assert!(after.fields.translate_concurrency.restart_pending);
        assert!(after.fields.job_idle_minutes.restart_pending);
        assert!(after.fields.threads.restart_pending);
        assert_eq!(after.fields.threads.saved, Some(Some(4)));

        let clear_threads: SettingsUpdate =
            serde_json::from_value(serde_json::json!({ "threads": 0 })).unwrap();
        Arc::clone(&s).apply(clear_threads).await.unwrap();
        let (saved, err) = s.read_saved();
        let cleared = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(s.has_restart_pending());
        assert!(!cleared.fields.threads.restart_pending);
        assert_eq!(cleared.fields.threads.saved, None);

        // Also verify apply() updates has_restart_pending() without calling view().
        let reset_rest: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "cache_dir": Config::default().cache_dir,
            "fetch_concurrency": Config::default().fetch_concurrency,
            "translate_concurrency": Config::default().translate_concurrency,
            "job_idle_minutes": Config::default().job_idle_minutes
        }))
        .unwrap();
        Arc::clone(&s).apply(reset_rest).await.unwrap();
        assert!(!s.has_restart_pending());
    }

    #[tokio::test]
    async fn view_shows_only_whether_the_api_key_is_set() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(dir.path().join("config.toml")),
            Overrides::default(),
            cache,
        ));
        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "openai_api_key": "sk-never-shown", "translate_target": "de", "render_ahead": 2
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();
        let (saved, err) = s.read_saved();
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        let json = serde_json::to_string(&view).unwrap();
        assert!(!json.contains("sk-never-shown"), "{json}");
        assert!(json.contains("\"openai_api_key\":{\"set\":true,\"saved\":true"));
        assert_eq!(view.fields.translate_target.value, "de");
        assert_eq!(s.render_ahead_shared().load(Ordering::Relaxed), 2);

        let layout: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "text_padding": 0.1, "split_bubbles": false
        }))
        .unwrap();
        Arc::clone(&s).apply(layout).await.unwrap();
        {
            let l = s.layout_shared();
            let l = l.read().unwrap();
            assert!((l.typeset.padding - 0.1).abs() < f32::EPSILON);
            assert!(!l.split);
        }
        let (saved, err) = s.read_saved();
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!view.fields.split_bubbles.value);
        assert_eq!(view.fields.split_bubbles.saved, Some(false));
        assert!(view.fields.split_waist_ratio.saved.is_none());
        assert!(!format!("{s:?}").contains("sk-never-shown"));

        let clear: SettingsUpdate =
            serde_json::from_value(serde_json::json!({ "openai_api_key": null })).unwrap();
        Arc::clone(&s).apply(clear).await.unwrap();
        let (saved, err) = s.read_saved();
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!view.fields.openai_api_key.set && !view.fields.openai_api_key.saved);
    }

    #[tokio::test]
    async fn classifier_model_and_skip_sfx_inpaint_apply_and_track_restart() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(config_path),
            Overrides::default(),
            cache,
        ));
        let shared_skip = s.skip_sfx_inpaint_shared();
        assert!(shared_skip.load(Ordering::Relaxed));

        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "skip_sfx_inpaint": false,
            "classifier_model": "/tmp/custom-classifier.onnx"
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();
        assert!(!shared_skip.load(Ordering::Relaxed));
        assert!(s.has_restart_pending());

        let (saved, err) = s.read_saved();
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!view.fields.skip_sfx_inpaint.value);
        assert_eq!(view.fields.skip_sfx_inpaint.saved, Some(false));
        assert!(view.fields.classifier_model.restart_pending);
        assert_eq!(
            view.fields.classifier_model.saved.as_deref(),
            Some("/tmp/custom-classifier.onnx")
        );

        let clear: SettingsUpdate =
            serde_json::from_value(serde_json::json!({ "classifier_model": "" })).unwrap();
        Arc::clone(&s).apply(clear).await.unwrap();
        assert!(!s.has_restart_pending());
        let (saved, err) = s.read_saved();
        let cleared = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!cleared.fields.classifier_model.restart_pending);
        assert_eq!(cleared.fields.classifier_model.saved, None);
    }

    #[tokio::test]
    async fn region_behavior_applies_live_and_persists_to_config_toml() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let config_path = dir.path().join("config.toml");
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(config_path.clone()),
            Overrides::default(),
            cache,
        ));
        let shared = s.region_behavior_shared();

        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "region_roles": {
                "sfx": { "translate": false, "clean": false, "typeset": false }
            },
            "region_styles": {
                "whisper": { "font": "noto-sans", "font_scale": 0.75, "uppercase": false }
            },
            "role_styles": {
                "sign": { "font_scale": 1.2, "text_color": [255, 240, 200], "stroke_width": 0.15 }
            }
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();
        assert!(!s.has_restart_pending());

        {
            let b = shared.read().unwrap();
            assert!(!b.roles[&RegionRole::Sfx].translate);
            assert_eq!(
                b.styles[&RegionStyle::Whisper].font.as_deref(),
                Some("noto-sans")
            );
            assert_eq!(b.styles[&RegionStyle::Whisper].font_scale, Some(0.75));
            assert_eq!(
                b.role_styles[&RegionRole::Sign].text_color,
                Some([255, 240, 200])
            );
        }

        let raw = std::fs::read_to_string(&config_path).unwrap();
        let parsed = FileConfig::parse(&raw).unwrap();
        let mut reloaded = Config::default();
        reloaded.apply_file(parsed).unwrap();
        assert!(!reloaded.region_behavior.roles[&RegionRole::Sfx].translate);
        assert_eq!(
            reloaded.region_behavior.styles[&RegionStyle::Whisper]
                .font
                .as_deref(),
            Some("noto-sans")
        );

        let (saved, err) = s.read_saved();
        assert!(err.is_none());
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        assert!(!view.choices.fonts.is_empty());
        assert_eq!(
            view.fields.region_styles.value[&RegionStyle::Whisper]
                .font
                .as_deref(),
            Some("noto-sans")
        );

        let bad: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "region_styles": { "regular": { "font": "nonexistent-font" } }
        }))
        .unwrap();
        assert!(Arc::clone(&s).apply(bad).await.is_err());
    }

    #[tokio::test]
    async fn translate_fallbacks_persist_live_and_preserve_or_clear_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let config_path = dir.path().join("config.toml");
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(config_path.clone()),
            Overrides::default(),
            cache,
        ));

        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "translate_fallbacks": [{
                "id": "fb-1",
                "priority": 10,
                "backend": "openai",
                "openai_base_url": "http://127.0.0.1:1234/v1",
                "openai_model": "m1",
                "openai_api_key": "sk-fb-1",
                "translate_ttl": 60
            }]
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();
        assert!(!s.has_restart_pending());
        let (saved, err) = s.read_saved();
        assert!(err.is_none());
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        let json = serde_json::to_string(&view).unwrap();
        assert!(!json.contains("sk-fb-1"));
        assert!(view.fields.translate_fallbacks.value[0].openai_api_key_set);

        // Omit key on edit -> key is preserved.
        let keep: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "translate_fallbacks": [{
                "id": "fb-1",
                "priority": 5,
                "backend": "openai",
                "openai_base_url": "http://127.0.0.1:1234/v1",
                "openai_model": "m2"
            }]
        }))
        .unwrap();
        Arc::clone(&s).apply(keep).await.unwrap();
        let td = s.translate_defaults();
        assert_eq!(td.fallbacks[0].priority, 5);
        assert_eq!(td.fallbacks[0].openai_model, "m2");
        assert_eq!(
            td.fallbacks[0].openai_api_key.as_ref().map(|k| k.expose()),
            Some("sk-fb-1")
        );

        // Explicit null clears key.
        let clear: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "translate_fallbacks": [{
                "id": "fb-1",
                "priority": 5,
                "backend": "openai",
                "openai_base_url": "http://127.0.0.1:1234/v1",
                "openai_model": "m2",
                "openai_api_key": null
            }]
        }))
        .unwrap();
        Arc::clone(&s).apply(clear).await.unwrap();
        assert!(s.translate_defaults().fallbacks[0].openai_api_key.is_none());
        let raw = std::fs::read_to_string(&config_path).unwrap();
        assert!(!raw.contains("sk-fb-1"));
    }

    #[tokio::test]
    async fn translate_circuit_breaker_live_update_and_health_reset() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(Cache::new(dir.path(), 1, 1));
        let jobs = Jobs::new(
            Arc::new(DummyRecognizer),
            Arc::clone(&cache),
            crate::jobs::JobsConfig::default(),
            reqwest::Client::new(),
        );
        let config_path = dir.path().join("config.toml");
        let s = Arc::new(Settings::new(
            &Config::default(),
            Some(config_path),
            Overrides::default(),
            cache,
        ));

        // Mark an endpoint down.
        let now = std::time::Instant::now();
        s.translate_defaults().health.record_failure(
            "openai|http://a:1|m|chat_json|p3",
            1,
            std::time::Duration::from_secs(300),
            now,
        );
        assert!(
            s.translate_defaults()
                .health
                .is_down("openai|http://a:1|m|chat_json|p3", now)
        );

        // Save new threshold/cooldown -> updates live and clears health.
        let update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "translate_fail_threshold": 5,
            "translate_cooldown_minutes": 10
        }))
        .unwrap();
        Arc::clone(&s).apply(update).await.unwrap();
        assert!(!s.has_restart_pending());
        let td = s.translate_defaults();
        assert_eq!(td.translate_fail_threshold, 5);
        assert_eq!(td.translate_cooldown_minutes, 10);
        assert!(!td.health.is_down("openai|http://a:1|m|chat_json|p3", now));

        let (saved, err) = s.read_saved();
        assert!(err.is_none());
        let view = s.view(&jobs, saved.as_ref(), err, 0);
        assert_eq!(view.fields.translate_fail_threshold.value, 5);
        assert_eq!(view.fields.translate_cooldown_minutes.value, 10);

        // Changing a translator field also clears health.
        td.health.record_failure(
            "openai|http://b:1|m|chat_json|p3",
            1,
            std::time::Duration::from_secs(300),
            now,
        );
        let model_update: SettingsUpdate = serde_json::from_value(serde_json::json!({
            "openai_model": "new-model"
        }))
        .unwrap();
        Arc::clone(&s).apply(model_update).await.unwrap();
        assert!(!td.health.is_down("openai|http://b:1|m|chat_json|p3", now));
    }
}
