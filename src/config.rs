//! Server settings: defaults, then `config.toml`, then command-line flags.

use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail};
use directories::ProjectDirs;
use serde::Deserialize;

use crate::engine::classify::{RegionRole, RegionStyle};
use crate::engine::device::{OrtOptLevel, OrtTuning, WebGpuValidation};
use crate::engine::inpaint::{DEFAULT_EXTRA_DILATE, MAX_EXTRA_DILATE};
use crate::jobs::{DEFAULT_RENDER_AHEAD, MAX_RENDER_AHEAD};
use crate::layout::LayoutTuning;
use crate::lrr;
use crate::render::behavior::{RegionBehavior, RolePolicyOverride, StyleOverride};
use crate::translate::lang;
use crate::translate::{BackendKind, PromptStyle, Secret};

/// Port the server listens on unless told otherwise.
pub const DEFAULT_PORT: u16 = 8790;

/// Which execution provider runs the models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// WebGPU, then DirectML (Windows), then CPU.
    #[default]
    Auto,
    WebGpu,
    DirectMl,
    Cpu,
    /// NVIDIA only; needs the `cuda` Cargo feature and is never chosen by `Auto`.
    Cuda,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::WebGpu => "webgpu",
            Self::DirectMl => "directml",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Device {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "webgpu" => Ok(Self::WebGpu),
            "directml" => Ok(Self::DirectMl),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            other => Err(anyhow!(
                "unknown device `{other}` (auto, webgpu, directml, cpu, cuda)"
            )),
        }
    }
}

/// Resolved settings.
#[derive(Debug, Clone)]
pub struct Config {
    pub listen: SocketAddr,
    pub device: Device,
    pub models_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub cache_max_mb: u64,
    /// Accept peers outside the LAN ranges.
    pub allow_public: bool,
    /// Allow accessing `/settings` and `/v1/settings*` from non-loopback peers.
    pub settings_allow_remote: bool,
    /// IP / CIDR whitelist for remote `/settings` access; empty = any LAN peer when enabled.
    pub settings_allowed_ips: Vec<String>,
    /// Pages downloaded from LANraragi at the same time.
    pub fetch_concurrency: usize,
    /// Pages translated at the same time.
    pub translate_concurrency: usize,
    /// Minutes without a request before a book job is dropped.
    pub job_idle_minutes: u64,
    /// Intra-op threads of the CPU EP; `None` = half the logical CPUs.
    pub threads: Option<usize>,
    /// ONNX Runtime graph optimization level.
    pub ort_opt_level: OrtOptLevel,
    /// Cache ORT-optimized ONNX graphs on disk for faster restarts.
    pub ort_cache_optimized: bool,
    /// Load independent ONNX sessions concurrently at startup.
    pub ort_parallel_load: bool,
    /// Enable ORT memory pattern optimization.
    pub ort_memory_pattern: bool,
    /// Enable WebGPU EP graph capture (experimental; best with static-shape models).
    pub webgpu_graph_capture: bool,
    /// WebGPU EP validation mode.
    pub webgpu_validation: WebGpuValidation,
    /// Batch size for `manga-ocr` encoder crops (1–16).
    pub mocr_batch_size: usize,
    /// Normalised LANraragi base URLs books may come from; empty = any.
    pub allowed_lrr_servers: Vec<String>,
    /// Erase text over textured backgrounds (LaMa model, GPU only).
    pub inpaint: bool,
    /// Extra dilation around detected text masks when inpainting, in page pixels.
    pub inpaint_dilate: usize,
    /// Optional ONNX region classifier model path.
    pub classifier_model: Option<PathBuf>,
    /// Skip erasing regions classified as `Sfx` when inpainting.
    pub skip_sfx_inpaint: bool,
    /// Fill uniform light speech bubbles directly instead of running LaMa inpainting.
    pub flat_bubble_cleanup: bool,
    /// Check for updates on startup (installed release builds only).
    pub check_updates: bool,
    /// Keep rendered page images on disk.
    pub render_cache: bool,
    /// Translation service used when a book's render profile names none.
    pub translate_backend: BackendKind,
    /// Target language used when a book's render profile names none.
    pub translate_target: String,
    /// OpenAI-compatible server of the default translator.
    pub openai_base_url: String,
    pub openai_model: String,
    /// Prompt style for OpenAI-compatible translation (`None` = auto-detect from model name).
    pub openai_prompt_style: Option<PromptStyle>,
    /// Stored in plain text in the config file.
    pub openai_api_key: Option<Secret>,
    /// Idle unload TTL in seconds sent to OpenAI-compatible servers (0 = omit).
    pub translate_ttl: u64,
    /// Let clients bring their own translator (and API key).
    pub allow_client_translator: bool,
    /// Pages rendered ahead of the reader, 0 = off.
    pub render_ahead: usize,
    /// Bubble tracing, joined-bubble split and text-fitting knobs.
    pub layout: LayoutTuning,
    /// Per-role pipeline toggles and per-style typesetting overrides.
    pub region_behavior: RegionBehavior,
}

impl Default for Config {
    fn default() -> Self {
        let dirs = ProjectDirs::from("", "", "fukidashi-server");
        let data = dirs
            .as_ref()
            .map_or_else(|| PathBuf::from("."), |d| d.data_dir().to_path_buf());
        let cache = dirs
            .as_ref()
            .map_or_else(|| PathBuf::from("cache"), |d| d.cache_dir().to_path_buf());
        Self {
            listen: SocketAddr::from(([0, 0, 0, 0], DEFAULT_PORT)),
            device: Device::Auto,
            models_dir: data.join("models"),
            cache_dir: cache,
            cache_max_mb: 2048,
            allow_public: false,
            settings_allow_remote: false,
            settings_allowed_ips: Vec::new(),
            fetch_concurrency: 3,
            translate_concurrency: 2,
            job_idle_minutes: 30,
            threads: None,
            ort_opt_level: OrtOptLevel::All,
            ort_cache_optimized: true,
            ort_parallel_load: true,
            ort_memory_pattern: true,
            webgpu_graph_capture: false,
            webgpu_validation: WebGpuValidation::Disabled,
            mocr_batch_size: 4,
            allowed_lrr_servers: Vec::new(),
            inpaint: true,
            inpaint_dilate: DEFAULT_EXTRA_DILATE,
            classifier_model: None,
            skip_sfx_inpaint: true,
            flat_bubble_cleanup: true,
            check_updates: true,
            render_cache: true,
            translate_backend: BackendKind::GoogleWeb,
            translate_target: "en".to_owned(),
            openai_base_url: String::new(),
            openai_model: String::new(),
            openai_prompt_style: None,
            openai_api_key: None,
            translate_ttl: 0,
            allow_client_translator: true,
            render_ahead: DEFAULT_RENDER_AHEAD,
            layout: LayoutTuning::default(),
            region_behavior: RegionBehavior::default(),
        }
    }
}

/// Every key of `config.toml`; all optional.
///
/// Unknown keys are ignored so a newer `config.toml` does not block an older binary from starting.
#[derive(Debug, Default, Clone, Deserialize)]
pub struct FileConfig {
    pub(crate) listen: Option<SocketAddr>,
    pub(crate) device: Option<Device>,
    pub(crate) models_dir: Option<PathBuf>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) cache_max_mb: Option<u64>,
    pub(crate) allow_public: Option<bool>,
    pub(crate) settings_allow_remote: Option<bool>,
    pub(crate) settings_allowed_ips: Option<Vec<String>>,
    pub(crate) fetch_concurrency: Option<usize>,
    pub(crate) translate_concurrency: Option<usize>,
    pub(crate) job_idle_minutes: Option<u64>,
    pub(crate) threads: Option<usize>,
    pub(crate) ort_opt_level: Option<OrtOptLevel>,
    pub(crate) ort_cache_optimized: Option<bool>,
    pub(crate) ort_parallel_load: Option<bool>,
    pub(crate) ort_memory_pattern: Option<bool>,
    pub(crate) webgpu_graph_capture: Option<bool>,
    pub(crate) webgpu_validation: Option<WebGpuValidation>,
    pub(crate) mocr_batch_size: Option<usize>,
    pub(crate) allowed_lrr_servers: Option<Vec<String>>,
    pub(crate) inpaint: Option<bool>,
    pub(crate) inpaint_dilate: Option<usize>,
    pub(crate) classifier_model: Option<PathBuf>,
    pub(crate) skip_sfx_inpaint: Option<bool>,
    pub(crate) flat_bubble_cleanup: Option<bool>,
    pub(crate) check_updates: Option<bool>,
    pub(crate) render_cache: Option<bool>,
    pub(crate) translate_backend: Option<BackendKind>,
    pub(crate) translate_target: Option<String>,
    pub(crate) openai_base_url: Option<String>,
    pub(crate) openai_model: Option<String>,
    pub(crate) openai_prompt_style: Option<String>,
    pub(crate) openai_api_key: Option<Secret>,
    pub(crate) translate_ttl: Option<u64>,
    pub(crate) allow_client_translator: Option<bool>,
    pub(crate) render_ahead: Option<usize>,
    pub(crate) split_bubbles: Option<bool>,
    pub(crate) split_waist_ratio: Option<f32>,
    pub(crate) split_min_lobe: Option<f32>,
    pub(crate) bubble_color_tolerance: Option<u8>,
    pub(crate) bubble_seal_gap: Option<u32>,
    pub(crate) bubble_border_inset: Option<u32>,
    pub(crate) bubble_leak_area_max: Option<f32>,
    pub(crate) bubble_outside_min: Option<f32>,
    pub(crate) room_max_aspect: Option<f32>,
    pub(crate) room_clean: Option<f32>,
    pub(crate) text_padding: Option<f32>,
    pub(crate) text_vertical_min_aspect: Option<f32>,
    pub(crate) text_art_grow: Option<f32>,
    pub(crate) text_bubble_grow_limit: Option<f32>,
    pub(crate) text_art_max_factor: Option<f32>,
    pub(crate) text_font_size_aware: Option<bool>,
    pub(crate) text_fill_bubble: Option<bool>,
    pub(crate) region_roles: Option<BTreeMap<RegionRole, RolePolicyOverride>>,
    pub(crate) region_styles: Option<BTreeMap<RegionStyle, StyleOverride>>,
    pub(crate) role_styles: Option<BTreeMap<RegionRole, StyleOverride>>,
}

impl FileConfig {
    /// Parses `path`; `Ok(None)` when no file exists there.
    ///
    /// # Errors
    /// The file exists but cannot be read or parsed as valid TOML / valid known-field values.
    pub(crate) fn read(path: &Path) -> Result<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text)
            .with_context(|| format!("parsing {}", path.display()))
            .map(Some)
    }

    pub(crate) fn parse(text: &str) -> Result<Self> {
        Ok(toml::from_str(text)?)
    }
}

/// Normalises and de-duplicates `allowed_lrr_servers` entries (order kept).
///
/// # Errors
/// An entry is not an http(s) URL.
pub fn normalize_lrr_list(raw: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::with_capacity(raw.len());
    for entry in raw {
        let base = lrr::normalize_base(entry)
            .with_context(|| format!("allowed_lrr_servers: `{entry}`"))?;
        if !out.contains(&base) {
            out.push(base);
        }
    }
    Ok(out)
}

/// Normalises and de-duplicates `settings_allowed_ips` entries (single IPs or `ip/prefix` CIDRs).
///
/// # Errors
/// An entry is not a valid IP address or CIDR range.
pub fn normalize_ip_whitelist(raw: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::with_capacity(raw.len());
    for entry in raw {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let norm = normalize_ip_rule(trimmed)
            .with_context(|| format!("settings_allowed_ips: `{trimmed}`"))?;
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    Ok(out)
}

fn normalize_ip_rule(raw: &str) -> Result<String> {
    if let Some((addr_str, prefix_str)) = raw.split_once('/') {
        let ip = addr_str.trim().parse::<IpAddr>()?.to_canonical();
        let prefix: u8 = prefix_str.trim().parse()?;
        let max_prefix = if ip.is_ipv4() { 32 } else { 128 };
        if prefix > max_prefix {
            bail!("CIDR prefix /{prefix} exceeds /{max_prefix}");
        }
        Ok(format!("{ip}/{prefix}"))
    } else {
        Ok(raw.parse::<IpAddr>()?.to_canonical().to_string())
    }
}

/// Returns whether `ip` matches any entry in a normalised `settings_allowed_ips` list.
pub fn ip_in_whitelist(ip: IpAddr, list: &[String]) -> bool {
    let ip = ip.to_canonical();
    list.iter().any(|entry| match entry.split_once('/') {
        Some((net_str, prefix_str)) => {
            let Ok(net) = net_str.parse::<IpAddr>() else {
                return false;
            };
            let Ok(prefix) = prefix_str.parse::<u8>() else {
                return false;
            };
            cidr_contains(net.to_canonical(), prefix, ip)
        }
        None => entry
            .parse::<IpAddr>()
            .is_ok_and(|allowed| allowed.to_canonical() == ip),
    })
}

fn cidr_contains(net: IpAddr, prefix: u8, ip: IpAddr) -> bool {
    match (net, ip) {
        (IpAddr::V4(a), IpAddr::V4(b)) if prefix <= 32 => {
            let mask = if prefix == 0 {
                0
            } else {
                u32::MAX << (32 - prefix)
            };
            (u32::from(a) & mask) == (u32::from(b) & mask)
        }
        (IpAddr::V6(a), IpAddr::V6(b)) if prefix <= 128 => {
            let mask = if prefix == 0 {
                0
            } else {
                u128::MAX << (128 - prefix)
            };
            (u128::from(a) & mask) == (u128::from(b) & mask)
        }
        _ => false,
    }
}

/// Command-line overrides.
#[derive(Debug, Default, Clone)]
pub struct Overrides {
    pub listen: Option<SocketAddr>,
    pub device: Option<Device>,
    pub models_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub cache_max_mb: Option<u64>,
    pub allow_public: bool,
    pub threads: Option<usize>,
    pub inpaint: bool,
    pub no_inpaint: bool,
    pub inpaint_dilate: Option<usize>,
    pub classifier_model: Option<PathBuf>,
}

impl Config {
    /// Returns the ONNX Runtime session/provider tuning from this config.
    #[must_use]
    pub fn ort_tuning(&self) -> OrtTuning {
        OrtTuning {
            opt_level: self.ort_opt_level,
            cache_optimized: self.ort_cache_optimized,
            parallel_load: self.ort_parallel_load,
            memory_pattern: self.ort_memory_pattern,
            webgpu_graph_capture: self.webgpu_graph_capture,
            webgpu_validation: self.webgpu_validation,
        }
    }

    /// Default location of `config.toml`.
    pub fn default_file() -> Option<PathBuf> {
        ProjectDirs::from("", "", "fukidashi-server").map(|d| d.config_dir().join("config.toml"))
    }

    /// Layers defaults, the file at `path` (if it exists) and `overrides`.
    ///
    /// # Errors
    /// The file exists but cannot be read or parsed.
    pub fn load(path: Option<&Path>, overrides: Overrides) -> Result<Self> {
        let mut config = Self::default();
        if let Some(path) = path
            && let Some(file) = FileConfig::read(path)?
        {
            config
                .apply_file(file)
                .with_context(|| format!("parsing {}", path.display()))?;
        }
        config.apply_overrides(overrides);
        config.fetch_concurrency = config.fetch_concurrency.max(1);
        config.translate_concurrency = config.translate_concurrency.max(1);
        config.mocr_batch_size = config.mocr_batch_size.clamp(1, 16);
        config.inpaint_dilate = config.inpaint_dilate.min(MAX_EXTRA_DILATE);
        config.render_ahead = config.render_ahead.min(MAX_RENDER_AHEAD);
        Ok(config)
    }

    /// # Errors
    /// An `allowed_lrr_servers` entry is not an http(s) URL.
    pub(crate) fn apply_file(&mut self, f: FileConfig) -> Result<()> {
        self.apply_layout(&f)?;
        self.region_behavior.apply_overrides(
            f.region_roles.as_ref(),
            f.region_styles.as_ref(),
            f.role_styles.as_ref(),
        );
        self.listen = f.listen.unwrap_or(self.listen);
        self.device = f.device.unwrap_or(self.device);
        self.models_dir = f.models_dir.unwrap_or_else(|| self.models_dir.clone());
        self.cache_dir = f.cache_dir.unwrap_or_else(|| self.cache_dir.clone());
        self.cache_max_mb = f.cache_max_mb.unwrap_or(self.cache_max_mb);
        self.allow_public = f.allow_public.unwrap_or(self.allow_public);
        self.settings_allow_remote = f
            .settings_allow_remote
            .unwrap_or(self.settings_allow_remote);
        if let Some(list) = f.settings_allowed_ips {
            self.settings_allowed_ips = normalize_ip_whitelist(&list)?;
        }
        self.fetch_concurrency = f.fetch_concurrency.unwrap_or(self.fetch_concurrency);
        self.translate_concurrency = f
            .translate_concurrency
            .unwrap_or(self.translate_concurrency);
        self.job_idle_minutes = f.job_idle_minutes.unwrap_or(self.job_idle_minutes);
        self.threads = f.threads.or(self.threads);
        self.ort_opt_level = f.ort_opt_level.unwrap_or(self.ort_opt_level);
        self.ort_cache_optimized = f.ort_cache_optimized.unwrap_or(self.ort_cache_optimized);
        self.ort_parallel_load = f.ort_parallel_load.unwrap_or(self.ort_parallel_load);
        self.ort_memory_pattern = f.ort_memory_pattern.unwrap_or(self.ort_memory_pattern);
        self.webgpu_graph_capture = f.webgpu_graph_capture.unwrap_or(self.webgpu_graph_capture);
        self.webgpu_validation = f.webgpu_validation.unwrap_or(self.webgpu_validation);
        self.mocr_batch_size = f.mocr_batch_size.unwrap_or(self.mocr_batch_size);
        self.inpaint = f.inpaint.unwrap_or(self.inpaint);
        self.inpaint_dilate = f.inpaint_dilate.unwrap_or(self.inpaint_dilate);
        self.classifier_model = f.classifier_model.or_else(|| self.classifier_model.take());
        self.skip_sfx_inpaint = f.skip_sfx_inpaint.unwrap_or(self.skip_sfx_inpaint);
        self.flat_bubble_cleanup = f.flat_bubble_cleanup.unwrap_or(self.flat_bubble_cleanup);
        self.check_updates = f.check_updates.unwrap_or(self.check_updates);
        self.render_cache = f.render_cache.unwrap_or(self.render_cache);
        self.translate_backend = f.translate_backend.unwrap_or(self.translate_backend);
        if let Some(target) = f.translate_target {
            if !lang::is_supported_target(&target) {
                bail!("translate_target: unsupported language `{target}`");
            }
            self.translate_target = target;
        }
        self.openai_base_url = f
            .openai_base_url
            .unwrap_or_else(|| self.openai_base_url.clone());
        self.openai_model = f.openai_model.unwrap_or_else(|| self.openai_model.clone());
        if let Some(style) = f.openai_prompt_style {
            self.openai_prompt_style = PromptStyle::parse_opt(&style)?;
        }
        self.openai_api_key = f
            .openai_api_key
            .filter(|k| !k.is_empty())
            .or(self.openai_api_key.take());
        self.translate_ttl = f.translate_ttl.unwrap_or(self.translate_ttl).min(86_400);
        self.allow_client_translator = f
            .allow_client_translator
            .unwrap_or(self.allow_client_translator);
        self.render_ahead = f.render_ahead.unwrap_or(self.render_ahead);
        if let Some(list) = f.allowed_lrr_servers {
            self.allowed_lrr_servers = normalize_lrr_list(&list)?;
        }
        Ok(())
    }

    /// Layers the layout keys of `f` over `self.layout` and range-checks the result.
    fn apply_layout(&mut self, f: &FileConfig) -> Result<()> {
        let l = &mut self.layout;
        l.split = f.split_bubbles.unwrap_or(l.split);
        let t = &mut l.trace;
        t.waist_ratio = f.split_waist_ratio.unwrap_or(t.waist_ratio);
        t.min_lobe = f.split_min_lobe.unwrap_or(t.min_lobe);
        t.color_tol = f.bubble_color_tolerance.unwrap_or(t.color_tol);
        t.seal_radius = f.bubble_seal_gap.unwrap_or(t.seal_radius);
        t.border_inset = f.bubble_border_inset.unwrap_or(t.border_inset);
        t.leak_area_max = f.bubble_leak_area_max.unwrap_or(t.leak_area_max);
        t.outside_min = f.bubble_outside_min.unwrap_or(t.outside_min);
        t.room_max_aspect = f.room_max_aspect.unwrap_or(t.room_max_aspect);
        t.room_clean = f.room_clean.unwrap_or(t.room_clean);
        let s = &mut l.typeset;
        s.padding = f.text_padding.unwrap_or(s.padding);
        s.vertical_min_aspect = f.text_vertical_min_aspect.unwrap_or(s.vertical_min_aspect);
        s.art_grow = f.text_art_grow.unwrap_or(s.art_grow);
        s.grow_limit = f.text_bubble_grow_limit.unwrap_or(s.grow_limit);
        s.art_max_factor = f.text_art_max_factor.unwrap_or(s.art_max_factor);
        s.font_size_aware = f.text_font_size_aware.unwrap_or(s.font_size_aware);
        s.fill_bubble = f.text_fill_bubble.unwrap_or(s.fill_bubble);
        l.validate()
    }

    fn apply_overrides(&mut self, o: Overrides) {
        self.listen = o.listen.unwrap_or(self.listen);
        self.device = o.device.unwrap_or(self.device);
        self.models_dir = o.models_dir.unwrap_or_else(|| self.models_dir.clone());
        self.cache_dir = o.cache_dir.unwrap_or_else(|| self.cache_dir.clone());
        self.cache_max_mb = o.cache_max_mb.unwrap_or(self.cache_max_mb);
        self.allow_public |= o.allow_public;
        self.threads = o.threads.or(self.threads);
        if o.no_inpaint {
            self.inpaint = false;
        } else if o.inpaint {
            self.inpaint = true;
        }
        self.inpaint_dilate = o.inpaint_dilate.unwrap_or(self.inpaint_dilate);
        self.classifier_model = o.classifier_model.or_else(|| self.classifier_model.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parses() {
        assert_eq!("WebGPU".parse::<Device>().unwrap(), Device::WebGpu);
        assert!("tpu".parse::<Device>().is_err());
    }

    #[test]
    fn file_then_flags_override_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "device = \"cpu\"\ncache_max_mb = 10\nlisten = \"127.0.0.1:9000\"\n",
        )
        .unwrap();
        let overrides = Overrides {
            cache_max_mb: Some(20),
            ..Overrides::default()
        };
        let c = Config::load(Some(&path), overrides).unwrap();
        assert_eq!(c.device, Device::Cpu);
        assert_eq!(c.cache_max_mb, 20);
        assert_eq!(c.listen.port(), 9000);
        assert_eq!(c.fetch_concurrency, 3);
        assert!(c.inpaint);
        assert_eq!(c.inpaint_dilate, DEFAULT_EXTRA_DILATE);
        std::fs::write(&path, "inpaint = false\ninpaint_dilate = 99\n").unwrap();
        let loaded = Config::load(Some(&path), Overrides::default()).unwrap();
        assert!(!loaded.inpaint);
        assert_eq!(loaded.inpaint_dilate, MAX_EXTRA_DILATE);
        let overridden = Config::load(
            Some(&path),
            Overrides {
                inpaint: true,
                inpaint_dilate: Some(8),
                ..Overrides::default()
            },
        )
        .unwrap();
        assert!(overridden.inpaint);
        assert_eq!(overridden.inpaint_dilate, 8);
        let disabled = Config::load(
            Some(&path),
            Overrides {
                no_inpaint: true,
                ..Overrides::default()
            },
        )
        .unwrap();
        assert!(!disabled.inpaint);
    }

    #[test]
    fn layout_keys_load_and_validate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert_eq!(c.layout, LayoutTuning::default());
        std::fs::write(
            &path,
            "split_waist_ratio = 0.5\ntext_padding = 0.1\nsplit_bubbles = false\n",
        )
        .unwrap();
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert!((c.layout.trace.waist_ratio - 0.5).abs() < f32::EPSILON);
        assert!((c.layout.typeset.padding - 0.1).abs() < f32::EPSILON);
        assert!(!c.layout.split);
        std::fs::write(&path, "split_waist_ratio = 2.0\n").unwrap();
        let err = Config::load(Some(&path), Overrides::default()).unwrap_err();
        assert!(format!("{err:#}").contains("split_waist_ratio"), "{err:#}");
        std::fs::write(&path, "split_foo = 1\n").unwrap();
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert_eq!(c.layout, LayoutTuning::default());
    }

    #[test]
    fn translate_keys_load_validate_and_hide_the_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert!(c.render_cache && c.allow_client_translator);
        assert_eq!(
            (c.translate_backend, c.translate_target.as_str()),
            (BackendKind::GoogleWeb, "en")
        );
        assert_eq!(c.render_ahead, DEFAULT_RENDER_AHEAD);
        std::fs::write(
            &path,
            "render_cache = false\ntranslate_backend = \"openai\"\ntranslate_target = \"de\"\n\
             openai_base_url = \"http://h:1\"\nopenai_model = \"m\"\nopenai_api_key = \"sk-top-secret\"\n\
             allow_client_translator = false\nrender_ahead = 99\n",
        )
        .unwrap();
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert!(!c.render_cache && !c.allow_client_translator);
        assert_eq!(c.translate_backend, BackendKind::Openai);
        assert_eq!(c.translate_target, "de");
        assert_eq!(c.render_ahead, MAX_RENDER_AHEAD);
        assert_eq!(
            c.openai_api_key.as_ref().map(Secret::expose),
            Some("sk-top-secret")
        );
        assert!(!format!("{c:?}").contains("sk-top-secret"));
        std::fs::write(&path, "translate_target = \"xx\"\n").unwrap();
        assert!(Config::load(Some(&path), Overrides::default()).is_err());
    }

    #[test]
    fn unknown_key_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "future_key = 1\n[future_section.sub]\nflag = true\n").unwrap();
        assert!(Config::load(Some(&path), Overrides::default()).is_ok());
    }

    #[test]
    fn allowed_lrr_servers_are_normalised() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "allowed_lrr_servers = [\"http://LRR.local:3000/\", \"http://lrr.local:3000\"]\n",
        )
        .unwrap();
        let c = Config::load(Some(&path), Overrides::default()).unwrap();
        assert_eq!(c.allowed_lrr_servers, ["http://lrr.local:3000"]);
        std::fs::write(&path, "allowed_lrr_servers = [\"ftp://x\"]\n").unwrap();
        assert!(Config::load(Some(&path), Overrides::default()).is_err());
    }
}
