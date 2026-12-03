//! Execution provider selection for the ONNX sessions.

use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, anyhow, bail};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use tracing::{info, warn};

use crate::config::Device;

/// An execution provider that was actually used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    WebGpu,
    DirectMl,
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
            list.push(Provider::Cpu);
            list
        }
        Device::WebGpu => vec![Provider::WebGpu],
        Device::DirectMl => vec![Provider::DirectMl],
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
    let builder = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    let builder = match provider {
        Provider::Cpu => builder.with_execution_providers([ep::CPU::default().build()]),
        #[cfg(feature = "webgpu")]
        Provider::WebGpu => {
            builder.with_execution_providers([ep::WebGPU::default().build().error_on_failure()])
        }
        #[cfg(windows)]
        Provider::DirectMl => {
            builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()])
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
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?;
    builder
        .commit_from_file(model)
        .map_err(|e| anyhow!("{}: {e}", model.display()))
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
    let mut last = None;
    for provider in candidates(device) {
        match open(env, provider, threads, model) {
            Ok(session) => {
                info!(%provider, "execution provider registered");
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
}
