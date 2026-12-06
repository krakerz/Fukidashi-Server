use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use toml_edit::{Array, DocumentMut};

use crate::api::ApiError;
use crate::config::{Config, Device, FileConfig, normalize_lrr_list};
use crate::engine::inpaint::MAX_EXTRA_DILATE;
use crate::fs_util;

/// Largest accepted `cache_max_mb` (1 PiB).
const MAX_CACHE_MB: u64 = 1_048_576;
/// Largest accepted `threads` override.
const MAX_THREADS: usize = 256;
/// Largest accepted `fetch_concurrency`.
const MAX_FETCH_CONCURRENCY: usize = 32;
/// Largest accepted `job_idle_minutes` (24 hours).
const MAX_JOB_IDLE_MINUTES: u64 = 1_440;

/// Body of `PUT /v1/settings`: only the fields to change.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SettingsUpdate {
    pub(super) listen: Option<SocketAddr>,
    pub(super) device: Option<Device>,
    pub(super) models_dir: Option<PathBuf>,
    pub(super) cache_dir: Option<PathBuf>,
    pub(super) cache_max_mb: Option<u64>,
    pub(super) allow_public: Option<bool>,
    pub(super) fetch_concurrency: Option<usize>,
    pub(super) job_idle_minutes: Option<u64>,
    pub(super) threads: Option<usize>,
    pub(super) allowed_lrr_servers: Option<Vec<String>>,
    pub(super) inpaint: Option<bool>,
    pub(super) inpaint_dilate: Option<usize>,
    pub(super) check_updates: Option<bool>,
}

impl SettingsUpdate {
    /// Checks the values and normalises the server list.
    pub(super) fn validate(&mut self) -> Result<()> {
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
        if let Some(list) = &self.allowed_lrr_servers {
            self.allowed_lrr_servers = Some(normalize_lrr_list(list)?);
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
    fs_util::write_atomic(file, out.as_bytes()).map_err(io_err)
}

/// Sets the keys of `update` in the `config.toml` text, keeping comments and other keys.
///
/// The result must still load as a [`FileConfig`], so an unknown key already in the
/// file is reported instead of written back.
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
    if let Some(v) = update.fetch_concurrency {
        doc["fetch_concurrency"] = toml_edit::value(i64::try_from(v)?);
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
    if let Some(v) = update.inpaint {
        doc["inpaint"] = toml_edit::value(v);
    }
    if let Some(v) = update.inpaint_dilate {
        doc["inpaint_dilate"] = toml_edit::value(i64::try_from(v)?);
    }
    if let Some(v) = update.check_updates {
        doc["check_updates"] = toml_edit::value(v);
    }
    if let Some(list) = &update.allowed_lrr_servers {
        let array: Array = list.iter().map(String::as_str).collect();
        doc["allowed_lrr_servers"] = toml_edit::value(array);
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
            listen: None,
            device: None,
            models_dir: None,
            cache_dir: None,
            cache_max_mb: Some(512),
            allow_public: None,
            fetch_concurrency: None,
            job_idle_minutes: None,
            threads: None,
            allowed_lrr_servers: Some(vec!["http://a:3000".into()]),
            inpaint: None,
            inpaint_dilate: None,
            check_updates: None,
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
    fn update_refuses_a_file_with_unknown_keys() {
        assert!(apply_update("bogus = 1\n", &update()).is_err());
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
        u.job_idle_minutes = Some(0);
        assert!(u.validate().is_err());
        u.job_idle_minutes = Some(MAX_JOB_IDLE_MINUTES + 1);
        assert!(u.validate().is_err());
        let mut u = update();
        u.threads = Some(MAX_THREADS + 1);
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

        let mut clear_threads = SettingsUpdate {
            listen: None,
            device: None,
            models_dir: None,
            cache_dir: None,
            cache_max_mb: None,
            allow_public: None,
            fetch_concurrency: None,
            job_idle_minutes: None,
            threads: Some(0),
            allowed_lrr_servers: None,
            inpaint: None,
            inpaint_dilate: None,
            check_updates: None,
        };
        clear_threads.validate().unwrap();
        let out = apply_update(&out, &clear_threads).unwrap();
        let file = FileConfig::parse(&out).unwrap();
        assert_eq!(file.threads, None);
    }
}
