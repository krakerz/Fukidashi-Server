//! Execution provider selection for the ONNX sessions.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;

use anyhow::{Result, anyhow, bail};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::config::Device;

/// An execution provider that was actually used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    WebGpu,
    DirectMl,
    CoreMl,
    Cuda,
    Cpu,
}

impl Provider {
    /// Whether the provider runs on a GPU.
    pub fn is_gpu(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WebGpu => "webgpu",
            Self::DirectMl => "directml",
            Self::CoreMl => "coreml",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Providers to try, best first. `Auto` never includes CUDA (NVIDIA only).
fn candidates(device: Device) -> Vec<Provider> {
    match device {
        Device::Auto => {
            let mut list = Vec::new();
            if cfg!(feature = "webgpu") {
                list.push(Provider::WebGpu);
            }
            if cfg!(windows) {
                list.push(Provider::DirectMl);
            }
            if cfg!(target_os = "macos") {
                list.push(Provider::CoreMl);
            }
            list.push(Provider::Cpu);
            list
        }
        Device::WebGpu => vec![Provider::WebGpu],
        Device::DirectMl => vec![Provider::DirectMl],
        Device::CoreMl => vec![Provider::CoreMl],
        Device::Cuda => vec![Provider::Cuda],
        Device::Cpu => vec![Provider::Cpu],
    }
}

/// Returns the process-wide ONNX Runtime environment, creating it on first use
/// (ORT allows only one per process).
///
/// # Errors
/// ONNX Runtime fails to initialise.
pub fn environment() -> Result<Environment> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut slot = ENV.lock().expect("environment lock poisoned");
    if let Some(env) = slot.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::environment::init()
        .with_name("fukidashi-server")
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    Ok(slot.insert(env).clone())
}

/// ONNX Runtime graph optimization level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrtOptLevel {
    Disable,
    Level1,
    Level2,
    Level3,
    #[default]
    All,
}

impl OrtOptLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disable => "disable",
            Self::Level1 => "level1",
            Self::Level2 => "level2",
            Self::Level3 => "level3",
            Self::All => "all",
        }
    }

    fn to_ort(self) -> GraphOptimizationLevel {
        match self {
            Self::Disable => GraphOptimizationLevel::Disable,
            Self::Level1 => GraphOptimizationLevel::Level1,
            Self::Level2 => GraphOptimizationLevel::Level2,
            Self::Level3 => GraphOptimizationLevel::Level3,
            Self::All => GraphOptimizationLevel::All,
        }
    }
}

impl fmt::Display for OrtOptLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OrtOptLevel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "disable" => Ok(Self::Disable),
            "level1" => Ok(Self::Level1),
            "level2" => Ok(Self::Level2),
            "level3" => Ok(Self::Level3),
            "all" => Ok(Self::All),
            other => bail!(
                "unknown ort_opt_level `{other}` (expected disable, level1, level2, level3, or all)"
            ),
        }
    }
}

/// WebGPU execution provider validation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebGpuValidation {
    #[default]
    Disabled,
    WgpuOnly,
    Basic,
    Full,
}

impl WebGpuValidation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::WgpuOnly => "wgpu_only",
            Self::Basic => "basic",
            Self::Full => "full",
        }
    }

    #[cfg(feature = "webgpu")]
    fn to_ort(self) -> ep::webgpu::ValidationMode {
        match self {
            Self::Disabled => ep::webgpu::ValidationMode::Disabled,
            Self::WgpuOnly => ep::webgpu::ValidationMode::WgpuOnly,
            Self::Basic => ep::webgpu::ValidationMode::Basic,
            Self::Full => ep::webgpu::ValidationMode::Full,
        }
    }
}

impl fmt::Display for WebGpuValidation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WebGpuValidation {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "disabled" => Ok(Self::Disabled),
            "wgpu_only" => Ok(Self::WgpuOnly),
            "basic" => Ok(Self::Basic),
            "full" => Ok(Self::Full),
            other => bail!(
                "unknown webgpu_validation `{other}` (expected disabled, wgpu_only, basic, or full)"
            ),
        }
    }
}

/// Session and execution provider tuning for ONNX Runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrtTuning {
    pub opt_level: OrtOptLevel,
    pub cache_optimized: bool,
    pub parallel_load: bool,
    pub memory_pattern: bool,
    pub webgpu_graph_capture: bool,
    pub webgpu_validation: WebGpuValidation,
}

impl Default for OrtTuning {
    fn default() -> Self {
        Self {
            opt_level: OrtOptLevel::All,
            cache_optimized: true,
            parallel_load: true,
            memory_pattern: true,
            webgpu_graph_capture: false,
            webgpu_validation: WebGpuValidation::Disabled,
        }
    }
}

/// Opens `model` on exactly `provider`; a provider that cannot register is an error,
/// never a silent CPU fallback.
///
/// # Errors
/// The provider is not compiled in or not available, or the model fails to load.
pub fn open(
    env: &Environment,
    provider: Provider,
    threads: usize,
    model: &Path,
) -> Result<Session> {
    open_with(env, provider, threads, model, OrtTuning::default())
}

fn optimized_cache_path(model: &Path, provider: Provider, opt_level: OrtOptLevel) -> PathBuf {
    let dir = model.parent().unwrap_or_else(|| Path::new("."));
    let stem = model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    dir.join(".ort-cache")
        .join(provider.as_str())
        .join(format!("{stem}.{}.opt.onnx", opt_level.as_str()))
}

fn is_fresh_cache(cache_path: &Path, source: &Path) -> bool {
    let Ok(cache_meta) = std::fs::metadata(cache_path) else {
        return false;
    };
    if cache_meta.len() == 0 {
        return false;
    }
    let Ok(src_meta) = std::fs::metadata(source) else {
        return false;
    };
    match (cache_meta.modified(), src_meta.modified()) {
        (Ok(c_time), Ok(s_time)) => c_time >= s_time,
        _ => false,
    }
}

fn build_session(
    env: &Environment,
    provider: Provider,
    threads: usize,
    tuning: OrtTuning,
    opt_level: OrtOptLevel,
    save_optimized_to: Option<&Path>,
    model: &Path,
) -> Result<Session> {
    let builder = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    let builder = match provider {
        Provider::Cpu => builder.with_execution_providers([ep::CPU::default().build()]),
        #[cfg(feature = "webgpu")]
        Provider::WebGpu => {
            let mut ep =
                ep::WebGPU::default().with_validation_mode(tuning.webgpu_validation.to_ort());
            if tuning.webgpu_graph_capture {
                ep = ep.with_enable_graph_capture(true);
            }
            builder.with_execution_providers([ep.build().error_on_failure()])
        }
        #[cfg(windows)]
        Provider::DirectMl => {
            builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()])
        }
        #[cfg(target_os = "macos")]
        Provider::CoreMl => {
            builder.with_execution_providers([ep::CoreML::default().build().error_on_failure()])
        }
        #[cfg(feature = "cuda")]
        Provider::Cuda => {
            builder.with_execution_providers([ep::CUDA::default().build().error_on_failure()])
        }
        #[allow(unreachable_patterns, reason = "arms depend on Cargo features")]
        other => bail!("provider {other} is not compiled into this build"),
    }
    .map_err(|e| anyhow!("{e}"))?;
    let mut builder = builder
        .with_optimization_level(opt_level.to_ort())
        .map_err(|e| anyhow!("{e}"))?
        .with_memory_pattern(tuning.memory_pattern)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?;
    if let Some(opt_path) = save_optimized_to {
        if let Some(parent) = opt_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        builder = builder
            .with_optimized_model_path(opt_path)
            .map_err(|e| anyhow!("{e}"))?;
    }
    builder
        .commit_from_file(model)
        .map_err(|e| anyhow!("{}: {e}", model.display()))
}

/// Opens `model` on exactly `provider` with explicit [`OrtTuning`].
///
/// # Errors
/// The provider is not compiled in or not available, or the model fails to load.
pub fn open_with(
    env: &Environment,
    provider: Provider,
    threads: usize,
    model: &Path,
    tuning: OrtTuning,
) -> Result<Session> {
    let use_cache = tuning.cache_optimized && tuning.opt_level != OrtOptLevel::Disable;
    if use_cache {
        let opt_path = optimized_cache_path(model, provider, tuning.opt_level);
        if is_fresh_cache(&opt_path, model) {
            match build_session(
                env,
                provider,
                threads,
                tuning,
                OrtOptLevel::Disable,
                None,
                &opt_path,
            ) {
                Ok(session) => return Ok(session),
                Err(e) => {
                    warn!(
                        path = %opt_path.display(),
                        error = %e,
                        "cached optimized model failed to load, regenerating"
                    );
                    let _ = std::fs::remove_file(&opt_path);
                }
            }
        }
        build_session(
            env,
            provider,
            threads,
            tuning,
            tuning.opt_level,
            Some(&opt_path),
            model,
        )
    } else {
        build_session(
            env,
            provider,
            threads,
            tuning,
            tuning.opt_level,
            None,
            model,
        )
    }
}

/// Opens `model` on the first provider of `device` that works and reports which one.
///
/// # Errors
/// No candidate could open the model.
pub fn open_first(
    env: &Environment,
    device: Device,
    threads: usize,
    model: &Path,
) -> Result<(Session, Provider)> {
    open_first_with(env, device, threads, model, OrtTuning::default())
}

/// Opens `model` on the first provider of `device` that works using [`OrtTuning`].
///
/// # Errors
/// No candidate could open the model.
pub fn open_first_with(
    env: &Environment,
    device: Device,
    threads: usize,
    model: &Path,
    tuning: OrtTuning,
) -> Result<(Session, Provider)> {
    let mut last = None;
    for provider in candidates(device) {
        match open_with(env, provider, threads, model, tuning) {
            Ok(session) => {
                debug!(%provider, "execution provider registered");
                return Ok((session, provider));
            }
            Err(e) => {
                warn!(%provider, error = %e, "execution provider unavailable");
                last = Some(e);
            }
        }
    }
    Err(last.unwrap_or_else(|| anyhow!("no execution provider for {device}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_never_picks_cuda_and_ends_on_cpu() {
        let list = candidates(Device::Auto);
        assert!(!list.contains(&Provider::Cuda));
        assert_eq!(list.last(), Some(&Provider::Cpu));
    }

    #[test]
    fn coreml_candidate_and_metadata() {
        assert_eq!(candidates(Device::CoreMl), vec![Provider::CoreMl]);
        assert_eq!(Provider::CoreMl.as_str(), "coreml");
        assert!(Provider::CoreMl.is_gpu());
    }
}
