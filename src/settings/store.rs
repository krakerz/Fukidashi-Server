use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Deserializer};
use toml_edit::{Array, ArrayOfTables, DocumentMut, Item, Table};

use crate::api::ApiError;
use crate::config::{
    Config, Device, FileConfig, MAX_FALLBACK_PRIORITY, MAX_TRANSLATE_COOLDOWN_MINUTES,
    MAX_TRANSLATE_FAIL_THRESHOLD, MAX_TRANSLATE_FALLBACKS, MAX_TRANSLATE_TTL,
    MIN_FALLBACK_PRIORITY, MIN_TRANSLATE_FAIL_THRESHOLD, assign_fallback_id, normalize_lrr_list,
};
use crate::engine::classify::{RegionRole, RegionStyle};
use crate::engine::device::{OrtOptLevel, WebGpuValidation};
use crate::engine::inpaint::MAX_EXTRA_DILATE;
use crate::fs_util;
use crate::jobs::MAX_RENDER_AHEAD;
use crate::layout::{self, check_f32, check_int};
use crate::lrr;
use crate::render::behavior::{RolePolicyOverride, StyleOverride};
use crate::render::fonts;
use crate::translate::{BackendKind, PromptStyle, Secret, lang};

/// Largest accepted `cache_max_mb` (1 PiB).
const MAX_CACHE_MB: u64 = 1_048_576;
/// Largest accepted `threads` override.
const MAX_THREADS: usize = 256;
/// Largest accepted `mocr_batch_size`.
const MAX_MOCR_BATCH_SIZE: usize = 16;
/// Largest accepted `fetch_concurrency`.
const MAX_FETCH_CONCURRENCY: usize = 32;
/// Largest accepted `translate_concurrency`.
const MAX_TRANSLATE_CONCURRENCY: usize = 32;
/// Largest accepted `job_idle_minutes` (24 hours).
const MAX_JOB_IDLE_MINUTES: u64 = 1_440;

/// Longest accepted `openai_base_url`, `openai_model` and API key.
const MAX_TEXT: usize = 2048;

/// Tells an absent field (`None`) from an explicit `null` (`Some(None)`).
fn present<'de, D, T>(d: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(d).map(Some)
}

/// One fallback translator entry sent in `PUT /v1/settings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FallbackUpdate {
    #[serde(default)]
    pub(super) id: Option<String>,
    pub(super) priority: u32,
    pub(super) backend: BackendKind,
    #[serde(default)]
    pub(super) openai_base_url: String,
    #[serde(default)]
    pub(super) openai_model: String,
    #[serde(default)]
    pub(super) openai_prompt_style: Option<String>,
    /// Absent or `""`: keep the stored key for this `id`; `null`: remove it; string: replace.
    #[serde(default, deserialize_with = "present")]
    pub(super) openai_api_key: Option<Option<Secret>>,
    #[serde(default)]
    pub(super) translate_ttl: u64,
}

/// Body of `PUT /v1/settings`: only the fields to change.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SettingsUpdate {
    pub(super) listen: Option<SocketAddr>,
    pub(super) device: Option<Device>,
    pub(super) models_dir: Option<PathBuf>,
    pub(super) cache_dir: Option<PathBuf>,
    pub(super) cache_max_mb: Option<u64>,
    pub(super) allow_public: Option<bool>,
    pub(super) settings_allow_remote: Option<bool>,
    pub(super) settings_allowed_ips: Option<Vec<String>>,
    pub(super) fetch_concurrency: Option<usize>,
    pub(super) translate_concurrency: Option<usize>,
    pub(super) job_idle_minutes: Option<u64>,
    pub(super) threads: Option<usize>,
    pub(super) ort_opt_level: Option<OrtOptLevel>,
    pub(super) ort_cache_optimized: Option<bool>,
    pub(super) ort_parallel_load: Option<bool>,
    pub(super) ort_memory_pattern: Option<bool>,
    pub(super) webgpu_graph_capture: Option<bool>,
    pub(super) webgpu_validation: Option<WebGpuValidation>,
    pub(super) mocr_batch_size: Option<usize>,
    pub(super) allowed_lrr_servers: Option<Vec<String>>,
    pub(super) inpaint: Option<bool>,
    pub(super) inpaint_dilate: Option<usize>,
    pub(super) classifier_model: Option<PathBuf>,
    pub(super) skip_sfx_inpaint: Option<bool>,
    pub(super) flat_bubble_cleanup: Option<bool>,
    pub(super) check_updates: Option<bool>,
    pub(super) render_cache: Option<bool>,
    pub(super) translate_backend: Option<BackendKind>,
    pub(super) translate_target: Option<String>,
    pub(super) openai_base_url: Option<String>,
    pub(super) openai_model: Option<String>,
    pub(super) openai_prompt_style: Option<String>,
    /// Absent or `""`: keep the stored key; `null`: remove it; a string: replace it.
    #[serde(default, deserialize_with = "present")]
    pub(super) openai_api_key: Option<Option<Secret>>,
    pub(super) translate_ttl: Option<u64>,
    pub(super) translate_fallbacks: Option<Vec<FallbackUpdate>>,
    pub(super) translate_fail_threshold: Option<u32>,
    pub(super) translate_cooldown_minutes: Option<u64>,
    pub(super) allow_client_translator: Option<bool>,
    pub(super) render_ahead: Option<usize>,
    pub(super) split_bubbles: Option<bool>,
    pub(super) split_waist_ratio: Option<f32>,
    pub(super) split_min_lobe: Option<f32>,
    pub(super) bubble_color_tolerance: Option<u8>,
    pub(super) bubble_seal_gap: Option<u32>,
    pub(super) bubble_border_inset: Option<u32>,
    pub(super) bubble_leak_area_max: Option<f32>,
    pub(super) bubble_outside_min: Option<f32>,
    pub(super) room_max_aspect: Option<f32>,
    pub(super) room_clean: Option<f32>,
    pub(super) text_padding: Option<f32>,
    pub(super) text_vertical_min_aspect: Option<f32>,
    pub(super) text_art_grow: Option<f32>,
    pub(super) text_bubble_grow_limit: Option<f32>,
    pub(super) text_art_max_factor: Option<f32>,
    pub(super) text_font_size_aware: Option<bool>,
    pub(super) text_fill_bubble: Option<bool>,
    pub(super) region_roles: Option<BTreeMap<RegionRole, RolePolicyOverride>>,
    pub(super) region_styles: Option<BTreeMap<RegionStyle, StyleOverride>>,
    pub(super) role_styles: Option<BTreeMap<RegionRole, StyleOverride>>,
}

impl SettingsUpdate {
    /// Range-checks the layout keys that are present; errors name the key.
    fn check_layout(&self) -> Result<()> {
        if let Some(v) = self.split_waist_ratio {
            check_f32("split_waist_ratio", v, &layout::WAIST_RATIO_RANGE)?;
        }
        if let Some(v) = self.split_min_lobe {
            check_f32("split_min_lobe", v, &layout::MIN_LOBE_RANGE)?;
        }
        if let Some(v) = self.bubble_color_tolerance {
            check_int("bubble_color_tolerance", v, &layout::COLOR_TOL_RANGE)?;
        }
        if let Some(v) = self.bubble_seal_gap {
            check_int("bubble_seal_gap", v, &layout::SEAL_RADIUS_RANGE)?;
        }
        if let Some(v) = self.bubble_border_inset {
            check_int("bubble_border_inset", v, &layout::BORDER_INSET_RANGE)?;
        }
        if let Some(v) = self.bubble_leak_area_max {
            check_f32("bubble_leak_area_max", v, &layout::LEAK_AREA_MAX_RANGE)?;
        }
        if let Some(v) = self.bubble_outside_min {
            check_f32("bubble_outside_min", v, &layout::OUTSIDE_MIN_RANGE)?;
        }
        if let Some(v) = self.room_max_aspect {
            check_f32("room_max_aspect", v, &layout::ROOM_MAX_ASPECT_RANGE)?;
        }
        if let Some(v) = self.room_clean {
            check_f32("room_clean", v, &layout::ROOM_CLEAN_RANGE)?;
        }
        if let Some(v) = self.text_padding {
            check_f32("text_padding", v, &layout::PADDING_RANGE)?;
        }
        if let Some(v) = self.text_vertical_min_aspect {
            check_f32(
                "text_vertical_min_aspect",
                v,
                &layout::VERTICAL_MIN_ASPECT_RANGE,
            )?;
        }
        if let Some(v) = self.text_art_grow {
            check_f32("text_art_grow", v, &layout::ART_GROW_RANGE)?;
        }
        if let Some(v) = self.text_bubble_grow_limit {
            check_f32("text_bubble_grow_limit", v, &layout::GROW_LIMIT_RANGE)?;
        }
        if let Some(v) = self.text_art_max_factor {
            check_f32("text_art_max_factor", v, &layout::ART_MAX_FACTOR_RANGE)?;
        }
        Ok(())
    }

    /// Checks the values and normalises the server list.
    pub(super) fn validate(&mut self) -> Result<()> {
        if let Some(style) = &self.openai_prompt_style {
            PromptStyle::parse_opt(style)?;
        }
        if let Some(mb) = self.cache_max_mb
            && !(1..=MAX_CACHE_MB).contains(&mb)
        {
            bail!("cache_max_mb must be between 1 and {MAX_CACHE_MB}");
        }
        if let Some(dilate) = self.inpaint_dilate
            && dilate > MAX_EXTRA_DILATE
        {
            bail!("inpaint_dilate must be at most {MAX_EXTRA_DILATE}");
        }
        if let Some(ttl) = self.translate_ttl
            && ttl > 86_400
        {
            bail!("translate_ttl must be at most 86400");
        }
        if let Some(dir) = &self.models_dir
            && dir.to_str().is_none_or(|s| s.trim().is_empty())
        {
            bail!("models_dir must be a non-empty path");
        }
        if let Some(dir) = &self.cache_dir
            && dir.to_str().is_none_or(|s| s.trim().is_empty())
        {
            bail!("cache_dir must be a non-empty path");
        }
        if let Some(concurrency) = self.fetch_concurrency
            && !(1..=MAX_FETCH_CONCURRENCY).contains(&concurrency)
        {
            bail!("fetch_concurrency must be between 1 and {MAX_FETCH_CONCURRENCY}");
        }
        if let Some(concurrency) = self.translate_concurrency
            && !(1..=MAX_TRANSLATE_CONCURRENCY).contains(&concurrency)
        {
            bail!("translate_concurrency must be between 1 and {MAX_TRANSLATE_CONCURRENCY}");
        }
        if let Some(minutes) = self.job_idle_minutes
            && !(1..=MAX_JOB_IDLE_MINUTES).contains(&minutes)
        {
            bail!("job_idle_minutes must be between 1 and {MAX_JOB_IDLE_MINUTES}");
        }
        if let Some(threads) = self.threads
            && threads > MAX_THREADS
        {
            bail!("threads must be between 0 (auto) and {MAX_THREADS}");
        }
        if let Some(batch) = self.mocr_batch_size
            && !(1..=MAX_MOCR_BATCH_SIZE).contains(&batch)
        {
            bail!("mocr_batch_size must be between 1 and {MAX_MOCR_BATCH_SIZE}");
        }
        if let Some(list) = &self.allowed_lrr_servers {
            self.allowed_lrr_servers = Some(normalize_lrr_list(list)?);
        }
        if let Some(list) = &self.settings_allowed_ips {
            self.settings_allowed_ips = Some(crate::config::normalize_ip_whitelist(list)?);
        }
        if let Some(target) = &self.translate_target
            && !lang::is_supported_target(target)
        {
            bail!("translate_target `{target}` is not a supported language");
        }
        if let Some(n) = self.render_ahead
            && n > MAX_RENDER_AHEAD
        {
            bail!("render_ahead must be between 0 (off) and {MAX_RENDER_AHEAD}");
        }
        self.check_layout()?;
        if let Some(styles) = &mut self.region_styles {
            for (style, ov) in styles.iter_mut() {
                validate_style_override(style.as_str(), ov)?;
            }
        }
        if let Some(role_styles) = &mut self.role_styles {
            for (role, ov) in role_styles.iter_mut() {
                validate_style_override(role.as_str(), ov)?;
            }
        }
        for (name, value) in [
            ("openai_base_url", &mut self.openai_base_url),
            ("openai_model", &mut self.openai_model),
        ] {
            if let Some(v) = value {
                *v = v.trim().to_owned();
                if v.len() > MAX_TEXT {
                    bail!("{name} is too long");
                }
            }
        }
        if let Some(url) = &self.openai_base_url
            && !url.is_empty()
        {
            lrr::normalize_base(url).context("openai_base_url must be an http(s) URL")?;
        }
        if let Some(Some(key)) = &self.openai_api_key {
            let trimmed = key.expose().trim().to_owned();
            if trimmed.len() > MAX_TEXT {
                bail!("openai_api_key is too long");
            }
            // An empty string keeps the stored key.
            self.openai_api_key = (!trimmed.is_empty()).then(|| Some(Secret::new(trimmed)));
        }
        if let Some(v) = self.translate_fail_threshold
            && !(MIN_TRANSLATE_FAIL_THRESHOLD..=MAX_TRANSLATE_FAIL_THRESHOLD).contains(&v)
        {
            bail!(
                "translate_fail_threshold must be between {MIN_TRANSLATE_FAIL_THRESHOLD} and {MAX_TRANSLATE_FAIL_THRESHOLD}"
            );
        }
        if let Some(v) = self.translate_cooldown_minutes
            && v > MAX_TRANSLATE_COOLDOWN_MINUTES
        {
            bail!(
                "translate_cooldown_minutes must be between 0 and {MAX_TRANSLATE_COOLDOWN_MINUTES}"
            );
        }
        if let Some(fallbacks) = &mut self.translate_fallbacks {
            if fallbacks.len() > MAX_TRANSLATE_FALLBACKS {
                bail!("translate_fallbacks: at most {MAX_TRANSLATE_FALLBACKS} entries allowed");
            }
            let mut used = HashSet::new();
            for (idx, fb) in fallbacks.iter_mut().enumerate() {
                let label = format!("translate_fallbacks[{idx}]");
                if !(MIN_FALLBACK_PRIORITY..=MAX_FALLBACK_PRIORITY).contains(&fb.priority) {
                    bail!(
                        "{label}.priority must be between {MIN_FALLBACK_PRIORITY} and {MAX_FALLBACK_PRIORITY}"
                    );
                }
                if fb.translate_ttl > MAX_TRANSLATE_TTL {
                    bail!("{label}.translate_ttl must be at most {MAX_TRANSLATE_TTL}");
                }
                fb.id = Some(assign_fallback_id(
                    fb.id.as_deref().unwrap_or(""),
                    &mut used,
                ));
                fb.openai_base_url = fb.openai_base_url.trim().to_owned();
                fb.openai_model = fb.openai_model.trim().to_owned();
                if fb.openai_base_url.len() > MAX_TEXT {
                    bail!("{label}.openai_base_url is too long");
                }
                if fb.openai_model.len() > MAX_TEXT {
                    bail!("{label}.openai_model is too long");
                }
                if let Some(style) = &fb.openai_prompt_style {
                    PromptStyle::parse_opt(style).with_context(|| label.clone())?;
                }
                if fb.backend == BackendKind::Openai {
                    if fb.openai_base_url.is_empty() {
                        bail!("{label}.openai_base_url is required for the openai backend");
                    }
                    lrr::normalize_base(&fb.openai_base_url).with_context(|| {
                        format!("{label}.openai_base_url must be an http(s) URL")
                    })?;
                }
                if let Some(Some(key)) = &fb.openai_api_key {
                    let trimmed = key.expose().trim().to_owned();
                    if trimmed.len() > MAX_TEXT {
                        bail!("{label}.openai_api_key is too long");
                    }
                    fb.openai_api_key = (!trimmed.is_empty()).then(|| Some(Secret::new(trimmed)));
                }
            }
        }
        Ok(())
    }
}

/// Reads `file`, merges `update` via [`apply_update`], and atomically writes the result back.
pub(super) fn write_file(file: &Path, update: &SettingsUpdate) -> Result<(), ApiError> {
    let text = match fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            return Err(ApiError::ConfigFile(format!(
                "reading {}: {e}",
                file.display()
            )));
        }
    };
    let out = apply_update(&text, update).map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
    let io_err = |e: io::Error| ApiError::ConfigFile(format!("writing {}: {e}", file.display()));
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent).map_err(io_err)?;
    }
    fs_util::write_atomic(file, out.as_bytes()).map_err(io_err)?;
    // The file may hold the LLM API key: keep it owner-only.
    #[cfg(unix)]
    if out.contains("openai_api_key") {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(file, fs::Permissions::from_mode(0o600)).map_err(io_err)?;
    }
    Ok(())
}

/// A float for the file, rounded to 3 decimals so 0.65 is not written as 0.6499999761581421.
fn float_value(v: f32) -> f64 {
    (f64::from(v) * 1000.0).round() / 1000.0
}

fn validate_style_override(name: &str, ov: &mut StyleOverride) -> Result<()> {
    if let Some(font) = &mut ov.font {
        let trimmed = font.trim();
        if trimmed.is_empty() {
            ov.font = None;
        } else {
            if fonts::info(trimmed).is_none() {
                bail!("{name}.font `{trimmed}` is not a known font");
            }
            *font = trimmed.to_owned();
        }
    }
    if let Some(scale) = ov.font_scale
        && (!scale.is_finite() || !(0.5..=2.0).contains(&scale))
    {
        bail!("{name}.font_scale must be between 0.5 and 2.0");
    }
    if let Some(width) = ov.stroke_width
        && (!width.is_finite() || !(0.0..=0.3).contains(&width))
    {
        bail!("{name}.stroke_width must be between 0.0 and 0.3");
    }
    Ok(())
}

fn rgb_array(rgb: [u8; 3]) -> Array {
    rgb.into_iter().map(i64::from).collect()
}

fn write_role_policies(
    doc: &mut DocumentMut,
    section: &str,
    roles: &BTreeMap<RegionRole, RolePolicyOverride>,
) {
    doc.remove(section);
    let mut parent = Table::new();
    parent.set_implicit(true);
    for (role, ov) in roles {
        let mut entry = Table::new();
        if let Some(v) = ov.translate {
            entry["translate"] = toml_edit::value(v);
        }
        if let Some(v) = ov.clean {
            entry["clean"] = toml_edit::value(v);
        }
        if let Some(v) = ov.typeset {
            entry["typeset"] = toml_edit::value(v);
        }
        if !entry.is_empty() {
            parent[role.as_str()] = Item::Table(entry);
        }
    }
    if !parent.is_empty() {
        doc[section] = Item::Table(parent);
    }
}

fn write_style_overrides<K>(
    doc: &mut DocumentMut,
    section: &str,
    styles: &BTreeMap<K, StyleOverride>,
) where
    K: Ord + Copy + AsStrKey,
{
    doc.remove(section);
    let mut parent = Table::new();
    parent.set_implicit(true);
    for (key, ov) in styles {
        let mut entry = Table::new();
        if let Some(ref f) = ov.font {
            entry["font"] = toml_edit::value(f.as_str());
        }
        if let Some(s) = ov.font_scale {
            entry["font_scale"] = toml_edit::value(float_value(s));
        }
        if let Some(u) = ov.uppercase {
            entry["uppercase"] = toml_edit::value(u);
        }
        if let Some(c) = ov.text_color {
            entry["text_color"] = toml_edit::value(rgb_array(c));
        }
        if let Some(c) = ov.stroke_color {
            entry["stroke_color"] = toml_edit::value(rgb_array(c));
        }
        if let Some(w) = ov.stroke_width {
            entry["stroke_width"] = toml_edit::value(float_value(w));
        }
        if !entry.is_empty() {
            parent[key.as_str_key()] = Item::Table(entry);
        }
    }
    if !parent.is_empty() {
        doc[section] = Item::Table(parent);
    }
}

trait AsStrKey {
    fn as_str_key(&self) -> &'static str;
}

impl AsStrKey for RegionRole {
    fn as_str_key(&self) -> &'static str {
        self.as_str()
    }
}

impl AsStrKey for RegionStyle {
    fn as_str_key(&self) -> &'static str {
        self.as_str()
    }
}

/// Sets the keys of `update` in the `config.toml` text, keeping comments and other keys.
///
/// The result must still load as a [`FileConfig`], while unknown keys already in the file
/// (e.g. from a newer version) are preserved.
fn apply_update(text: &str, update: &SettingsUpdate) -> Result<String> {
    let mut doc: DocumentMut = text.parse().context("config.toml is not valid TOML")?;
    if let Some(v) = update.listen {
        doc["listen"] = toml_edit::value(v.to_string());
    }
    if let Some(v) = update.device {
        doc["device"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = &update.models_dir {
        let s = v
            .to_str()
            .ok_or_else(|| anyhow!("models_dir is not valid UTF-8"))?;
        doc["models_dir"] = toml_edit::value(s);
    }
    if let Some(v) = &update.cache_dir {
        let s = v
            .to_str()
            .ok_or_else(|| anyhow!("cache_dir is not valid UTF-8"))?;
        doc["cache_dir"] = toml_edit::value(s);
    }
    if let Some(v) = update.cache_max_mb {
        doc["cache_max_mb"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.allow_public {
        doc["allow_public"] = toml_edit::value(v);
    }
    if let Some(v) = update.settings_allow_remote {
        doc["settings_allow_remote"] = toml_edit::value(v);
    }
    if let Some(v) = update.fetch_concurrency {
        doc["fetch_concurrency"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.translate_concurrency {
        doc["translate_concurrency"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.job_idle_minutes {
        doc["job_idle_minutes"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.threads {
        if v == 0 {
            doc.remove("threads");
        } else {
            doc["threads"] = toml_edit::value(i64::try_from(v)?);
        }
    }
    if let Some(v) = update.ort_opt_level {
        doc["ort_opt_level"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = update.ort_cache_optimized {
        doc["ort_cache_optimized"] = toml_edit::value(v);
    }
    if let Some(v) = update.ort_parallel_load {
        doc["ort_parallel_load"] = toml_edit::value(v);
    }
    if let Some(v) = update.ort_memory_pattern {
        doc["ort_memory_pattern"] = toml_edit::value(v);
    }
    if let Some(v) = update.webgpu_graph_capture {
        doc["webgpu_graph_capture"] = toml_edit::value(v);
    }
    if let Some(v) = update.webgpu_validation {
        doc["webgpu_validation"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = update.mocr_batch_size {
        doc["mocr_batch_size"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.inpaint {
        doc["inpaint"] = toml_edit::value(v);
    }
    if let Some(v) = update.inpaint_dilate {
        doc["inpaint_dilate"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = &update.classifier_model {
        let s = v
            .to_str()
            .ok_or_else(|| anyhow!("classifier_model is not valid UTF-8"))?
            .trim();
        if s.is_empty() {
            doc.remove("classifier_model");
        } else {
            doc["classifier_model"] = toml_edit::value(s);
        }
    }
    if let Some(v) = update.skip_sfx_inpaint {
        doc["skip_sfx_inpaint"] = toml_edit::value(v);
    }
    if let Some(v) = update.flat_bubble_cleanup {
        doc["flat_bubble_cleanup"] = toml_edit::value(v);
    }
    if let Some(v) = update.check_updates {
        doc["check_updates"] = toml_edit::value(v);
    }
    if let Some(v) = update.render_cache {
        doc["render_cache"] = toml_edit::value(v);
    }
    if let Some(v) = update.translate_backend {
        doc["translate_backend"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = &update.translate_target {
        doc["translate_target"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = &update.openai_base_url {
        doc["openai_base_url"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = &update.openai_model {
        doc["openai_model"] = toml_edit::value(v.as_str());
    }
    if let Some(v) = &update.openai_prompt_style {
        match PromptStyle::parse_opt(v)? {
            Some(s) => doc["openai_prompt_style"] = toml_edit::value(s.as_str()),
            None => {
                doc.remove("openai_prompt_style");
            }
        }
    }
    match &update.openai_api_key {
        Some(Some(key)) => doc["openai_api_key"] = toml_edit::value(key.expose()),
        Some(None) => {
            doc.remove("openai_api_key");
        }
        None => {}
    }
    if let Some(v) = update.translate_ttl {
        doc["translate_ttl"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.translate_fail_threshold {
        doc["translate_fail_threshold"] = toml_edit::value(i64::from(v));
    }
    if let Some(v) = update.translate_cooldown_minutes {
        doc["translate_cooldown_minutes"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(fallbacks) = &update.translate_fallbacks {
        if fallbacks.is_empty() {
            doc.remove("translate_fallbacks");
        } else {
            let mut arr = ArrayOfTables::new();
            for fb in fallbacks {
                let mut t = Table::new();
                t["id"] = toml_edit::value(fb.id.as_deref().unwrap_or(""));
                t["priority"] = toml_edit::value(i64::from(fb.priority));
                t["backend"] = toml_edit::value(fb.backend.as_str());
                if !fb.openai_base_url.is_empty() {
                    t["openai_base_url"] = toml_edit::value(fb.openai_base_url.as_str());
                }
                if !fb.openai_model.is_empty() {
                    t["openai_model"] = toml_edit::value(fb.openai_model.as_str());
                }
                if let Some(style) = &fb.openai_prompt_style
                    && let Some(parsed) = PromptStyle::parse_opt(style)?
                {
                    t["openai_prompt_style"] = toml_edit::value(parsed.as_str());
                }
                if let Some(Some(key)) = &fb.openai_api_key {
                    t["openai_api_key"] = toml_edit::value(key.expose());
                }
                if fb.translate_ttl > 0 {
                    t["translate_ttl"] = toml_edit::value(i64::try_from(fb.translate_ttl)?);
                }
                arr.push(t);
            }
            doc["translate_fallbacks"] = Item::ArrayOfTables(arr);
        }
    }
    if let Some(v) = update.allow_client_translator {
        doc["allow_client_translator"] = toml_edit::value(v);
    }
    if let Some(v) = update.render_ahead {
        doc["render_ahead"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.split_bubbles {
        doc["split_bubbles"] = toml_edit::value(v);
    }
    if let Some(v) = update.split_waist_ratio {
        doc["split_waist_ratio"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.split_min_lobe {
        doc["split_min_lobe"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.bubble_color_tolerance {
        doc["bubble_color_tolerance"] = toml_edit::value(i64::from(v));
    }
    if let Some(v) = update.bubble_seal_gap {
        doc["bubble_seal_gap"] = toml_edit::value(i64::from(v));
    }
    if let Some(v) = update.bubble_border_inset {
        doc["bubble_border_inset"] = toml_edit::value(i64::from(v));
    }
    if let Some(v) = update.bubble_leak_area_max {
        doc["bubble_leak_area_max"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.bubble_outside_min {
        doc["bubble_outside_min"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.room_max_aspect {
        doc["room_max_aspect"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.room_clean {
        doc["room_clean"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_padding {
        doc["text_padding"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_vertical_min_aspect {
        doc["text_vertical_min_aspect"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_art_grow {
        doc["text_art_grow"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_bubble_grow_limit {
        doc["text_bubble_grow_limit"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_art_max_factor {
        doc["text_art_max_factor"] = toml_edit::value(float_value(v));
    }
    if let Some(v) = update.text_font_size_aware {
        doc["text_font_size_aware"] = toml_edit::value(v);
    }
    if let Some(v) = update.text_fill_bubble {
        doc["text_fill_bubble"] = toml_edit::value(v);
    }
    if let Some(list) = &update.allowed_lrr_servers {
        let array: Array = list.iter().map(String::as_str).collect();
        doc["allowed_lrr_servers"] = toml_edit::value(array);
    }
    if let Some(list) = &update.settings_allowed_ips {
        let array: Array = list.iter().map(String::as_str).collect();
        doc["settings_allowed_ips"] = toml_edit::value(array);
    }
    if let Some(roles) = &update.region_roles {
        write_role_policies(&mut doc, "region_roles", roles);
    }
    if let Some(styles) = &update.region_styles {
        write_style_overrides(&mut doc, "region_styles", styles);
    }
    if let Some(role_styles) = &update.role_styles {
        write_style_overrides(&mut doc, "role_styles", role_styles);
    }
    let out = doc.to_string();
    Config::default()
        .apply_file(FileConfig::parse(&out).context("the new config.toml would be invalid")?)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update() -> SettingsUpdate {
        SettingsUpdate {
            cache_max_mb: Some(512),
            allowed_lrr_servers: Some(vec!["http://a:3000".into()]),
            ..SettingsUpdate::default()
        }
    }

    #[test]
    fn update_keeps_comments_and_other_keys() {
        let out = apply_update("# keep me\nthreads = 4\n", &update()).unwrap();
        assert!(out.contains("# keep me"));
        assert!(out.contains("threads = 4"));
        let file = FileConfig::parse(&out).unwrap();
        let mut config = Config::default();
        config.apply_file(file).unwrap();
        assert_eq!(config.cache_max_mb, 512);
        assert_eq!(config.threads, Some(4));
        assert_eq!(config.allowed_lrr_servers, ["http://a:3000"]);
    }

    #[test]
    fn update_preserves_unknown_keys() {
        let out = apply_update("future_key = 1\n", &update()).unwrap();
        assert!(out.contains("future_key = 1"));
    }

    #[test]
    fn update_validation_rejects_bad_values() {
        let mut u = update();
        u.cache_max_mb = Some(0);
        assert!(u.validate().is_err());
        let mut u = update();
        u.allowed_lrr_servers = Some(vec!["ftp://x".into()]);
        assert!(u.validate().is_err());
        let mut u = update();
        u.models_dir = Some(PathBuf::new());
        assert!(u.validate().is_err());
        let mut u = update();
        u.inpaint_dilate = Some(MAX_EXTRA_DILATE + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.cache_dir = Some(PathBuf::from("   "));
        assert!(u.validate().is_err());
        let mut u = update();
        u.fetch_concurrency = Some(0);
        assert!(u.validate().is_err());
        u.fetch_concurrency = Some(MAX_FETCH_CONCURRENCY + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.translate_concurrency = Some(0);
        assert!(u.validate().is_err());
        u.translate_concurrency = Some(MAX_TRANSLATE_CONCURRENCY + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.job_idle_minutes = Some(0);
        assert!(u.validate().is_err());
        u.job_idle_minutes = Some(MAX_JOB_IDLE_MINUTES + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.threads = Some(MAX_THREADS + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.mocr_batch_size = Some(0);
        assert!(u.validate().is_err());
        u.mocr_batch_size = Some(MAX_MOCR_BATCH_SIZE + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.split_waist_ratio = Some(0.1);
        let err = u.validate().unwrap_err().to_string();
        assert!(err.contains("split_waist_ratio"), "{err}");
        let mut u = update();
        u.bubble_seal_gap = Some(9);
        assert!(u.validate().is_err());
        let mut u = update();
        u.text_padding = Some(f32::NAN);
        assert!(u.validate().is_err());
    }

    #[test]
    fn update_applies_and_clears_new_fields() {
        let mut u = update();
        u.cache_dir = Some(PathBuf::from("/tmp/fukidashi-cache"));
        u.fetch_concurrency = Some(6);
        u.job_idle_minutes = Some(45);
        u.threads = Some(8);
        u.validate().unwrap();

        let out = apply_update("", &u).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(
            file.cache_dir.as_deref(),
            Some(Path::new("/tmp/fukidashi-cache"))
        );
        assert_eq!(file.fetch_concurrency, Some(6));
        assert_eq!(file.job_idle_minutes, Some(45));
        assert_eq!(file.threads, Some(8));

        let mut layout = SettingsUpdate {
            split_waist_ratio: Some(0.65),
            split_bubbles: Some(false),
            bubble_seal_gap: Some(2),
            ..SettingsUpdate::default()
        };
        layout.validate().unwrap();
        let out2 = apply_update("", &layout).unwrap();
        assert!(out2.contains("split_waist_ratio = 0.65\n"), "{out2}");
        let file = FileConfig::parse(&out2).unwrap();
        assert_eq!(file.split_bubbles, Some(false));
        assert_eq!(file.bubble_seal_gap, Some(2));

        let mut clear_threads = SettingsUpdate {
            threads: Some(0),
            ..SettingsUpdate::default()
        };
        clear_threads.validate().unwrap();
        let out = apply_update(&out, &clear_threads).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(file.threads, None);
    }

    #[test]
    fn translate_fields_validate_and_round_trip() {
        let body = |v: serde_json::Value| serde_json::from_value::<SettingsUpdate>(v).unwrap();
        let mut bad = body(serde_json::json!({ "translate_target": "xx" }));
        assert!(bad.validate().is_err());
        let mut bad = body(serde_json::json!({ "render_ahead": MAX_RENDER_AHEAD + 1 }));
        assert!(bad.validate().is_err());
        let mut bad = body(serde_json::json!({ "openai_base_url": "ftp://x" }));
        assert!(bad.validate().is_err());

        let mut u = body(serde_json::json!({
            "render_cache": false, "translate_backend": "openai", "translate_target": "fr",
            "openai_base_url": " http://h:1234 ", "openai_model": "m",
            "openai_api_key": " sk-1 ", "allow_client_translator": false, "render_ahead": 0
        }));
        u.validate().unwrap();
        let out = apply_update("", &u).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(file.render_cache, Some(false));
        assert_eq!(file.translate_target.as_deref(), Some("fr"));
        assert_eq!(file.openai_base_url.as_deref(), Some("http://h:1234"));
        assert_eq!(
            file.openai_api_key.as_ref().map(Secret::expose),
            Some("sk-1")
        );
        assert_eq!(file.render_ahead, Some(0));

        // "" keeps, null removes, absent keeps.
        let mut keep = body(serde_json::json!({ "openai_api_key": "" }));
        keep.validate().unwrap();
        assert!(keep.openai_api_key.is_none());
        let kept = apply_update(&out, &keep).unwrap();
        assert!(kept.contains("sk-1"));
        let mut clear = body(serde_json::json!({ "openai_api_key": null }));
        clear.validate().unwrap();
        assert_eq!(clear.openai_api_key, Some(None));
        let cleared = apply_update(&out, &clear).unwrap();
        assert!(!cleared.contains("openai_api_key"));
        assert!(body(serde_json::json!({})).openai_api_key.is_none());
    }

    #[test]
    fn classifier_model_and_skip_sfx_round_trip() {
        let body = |v: serde_json::Value| serde_json::from_value::<SettingsUpdate>(v).unwrap();
        let mut u = body(serde_json::json!({
            "classifier_model": "/tmp/classifier.onnx",
            "skip_sfx_inpaint": false
        }));
        u.validate().unwrap();
        let out = apply_update("", &u).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(
            file.classifier_model.as_deref(),
            Some(std::path::Path::new("/tmp/classifier.onnx"))
        );
        assert_eq!(file.skip_sfx_inpaint, Some(false));

        // Blank string removes classifier_model from config.toml.
        let mut clear = body(serde_json::json!({ "classifier_model": "" }));
        clear.validate().unwrap();
        let cleared = apply_update(&out, &clear).unwrap();
        assert!(!cleared.contains("classifier_model"));
        let file = FileConfig::parse(&cleared).unwrap();
        assert_eq!(file.classifier_model, None);
        assert_eq!(file.skip_sfx_inpaint, Some(false));
    }

    #[test]
    fn translate_fallbacks_validate_and_round_trip() {
        let body = |v: serde_json::Value| serde_json::from_value::<SettingsUpdate>(v).unwrap();
        let mut bad = body(serde_json::json!({
            "translate_fallbacks": [{ "priority": 0, "backend": "google_web" }]
        }));
        assert!(bad.validate().is_err());

        let mut bad = body(serde_json::json!({
            "translate_fallbacks": [{ "priority": 1, "backend": "openai", "openai_base_url": "" }]
        }));
        assert!(bad.validate().is_err());

        let mut u = body(serde_json::json!({
            "translate_fallbacks": [
                {
                    "id": "fb-a",
                    "priority": 10,
                    "backend": "openai",
                    "openai_base_url": " https://example.com/v1 ",
                    "openai_model": " gpt-4o-mini ",
                    "openai_prompt_style": "gemma",
                    "openai_api_key": " sk-1 ",
                    "translate_ttl": 300
                },
                {
                    "priority": 2,
                    "backend": "google_web"
                }
            ]
        }));
        u.validate().unwrap();
        let out = apply_update("", &u).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        let fbs = file.translate_fallbacks.unwrap();
        assert_eq!(fbs.len(), 2);
        assert_eq!(fbs[0].id, "fb-a");
        assert_eq!(fbs[0].openai_base_url, "https://example.com/v1");
        assert_eq!(fbs[0].openai_model, "gpt-4o-mini");
        assert_eq!(
            fbs[0].openai_api_key.as_ref().map(Secret::expose),
            Some("sk-1")
        );
        assert_eq!(fbs[0].translate_ttl, 300);
        assert_eq!(fbs[1].id, "fb-1");

        let mut clear = body(serde_json::json!({ "translate_fallbacks": [] }));
        clear.validate().unwrap();
        let cleared = apply_update(&out, &clear).unwrap();
        assert!(!cleared.contains("translate_fallbacks"));
    }

    #[test]
    fn translate_circuit_breaker_validates_and_persists() {
        let body = |v: serde_json::Value| serde_json::from_value::<SettingsUpdate>(v).unwrap();
        let mut bad_low = body(serde_json::json!({ "translate_fail_threshold": 0 }));
        assert!(bad_low.validate().is_err());

        let mut bad_high = body(serde_json::json!({ "translate_fail_threshold": 21 }));
        assert!(bad_high.validate().is_err());

        let mut bad_cd = body(serde_json::json!({ "translate_cooldown_minutes": 1441 }));
        assert!(bad_cd.validate().is_err());

        let mut u = body(serde_json::json!({
            "translate_fail_threshold": 7,
            "translate_cooldown_minutes": 15
        }));
        u.validate().unwrap();
        let out = apply_update("", &u).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(file.translate_fail_threshold, Some(7));
        assert_eq!(file.translate_cooldown_minutes, Some(15));
    }
}
