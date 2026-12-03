//! Server settings: defaults, then `config.toml`, then command-line flags.

use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result, anyhow};
use directories::ProjectDirs;
use serde::Deserialize;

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
    /// Pages downloaded from LANraragi at the same time.
    pub fetch_concurrency: usize,
    /// Minutes without a request before a book job is dropped.
    pub job_idle_minutes: u64,
    /// Intra-op threads of the CPU EP; `None` = half the logical CPUs.
    pub threads: Option<usize>,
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
            fetch_concurrency: 3,
            job_idle_minutes: 30,
            threads: None,
        }
    }
}

/// Every key of `config.toml`; all optional.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    listen: Option<SocketAddr>,
    device: Option<Device>,
    models_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    cache_max_mb: Option<u64>,
    allow_public: Option<bool>,
    fetch_concurrency: Option<usize>,
    job_idle_minutes: Option<u64>,
    threads: Option<usize>,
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
}

impl Config {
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
        if let Some(path) = path.filter(|p| p.is_file()) {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?;
            let file: FileConfig =
                toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
            config.apply_file(file);
        }
        config.apply_overrides(overrides);
        config.fetch_concurrency = config.fetch_concurrency.max(1);
        Ok(config)
    }

    fn apply_file(&mut self, f: FileConfig) {
        self.listen = f.listen.unwrap_or(self.listen);
        self.device = f.device.unwrap_or(self.device);
        self.models_dir = f.models_dir.unwrap_or_else(|| self.models_dir.clone());
        self.cache_dir = f.cache_dir.unwrap_or_else(|| self.cache_dir.clone());
        self.cache_max_mb = f.cache_max_mb.unwrap_or(self.cache_max_mb);
        self.allow_public = f.allow_public.unwrap_or(self.allow_public);
        self.fetch_concurrency = f.fetch_concurrency.unwrap_or(self.fetch_concurrency);
        self.job_idle_minutes = f.job_idle_minutes.unwrap_or(self.job_idle_minutes);
        self.threads = f.threads.or(self.threads);
    }

    fn apply_overrides(&mut self, o: Overrides) {
        self.listen = o.listen.unwrap_or(self.listen);
        self.device = o.device.unwrap_or(self.device);
        self.models_dir = o.models_dir.unwrap_or_else(|| self.models_dir.clone());
        self.cache_dir = o.cache_dir.unwrap_or_else(|| self.cache_dir.clone());
        self.cache_max_mb = o.cache_max_mb.unwrap_or(self.cache_max_mb);
        self.allow_public |= o.allow_public;
        self.threads = o.threads.or(self.threads);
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
    }

    #[test]
    fn unknown_key_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "bogus = 1\n").unwrap();
        assert!(Config::load(Some(&path), Overrides::default()).is_err());
    }
}
