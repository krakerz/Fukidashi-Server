//! In-app self-update from signed GitHub release bundles.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use directories::ProjectDirs;
use futures_util::StreamExt;
use ring::signature::{ED25519, UnparsedPublicKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::runtime::Handle;
use tokio::sync::{Mutex, Notify};
use tracing::{debug, info, warn};

const LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/krakerz/Fukidashi-Server/releases/latest";
const DOWNLOAD_PREFIX: &str = "https://github.com/krakerz/Fukidashi-Server/releases/download/";
const UPDATE_URL_ENV: &str = "FUKIDASHI_UPDATE_URL";
const USER_AGENT: &str = concat!("fukidashi-server/", env!("CARGO_PKG_VERSION"));

const MAX_API_BYTES: usize = 512 * 1024;
const MAX_SIG_BYTES: usize = 4 * 1024;
const MAX_ASSET_BYTES: u64 = 512 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
const BACKUP_DIR_NAME: &str = ".update-backup";

/// Base64-encoded 32-byte Ed25519 public key used to verify release `.sig` files.
///
/// Set `FUKIDASHI_RELEASE_PUBKEY` at compile time (or replace the fallback string below
/// with your 32-byte base64 public key from `openssl pkey -in signing.key -pubout -outform DER | tail -c 32 | base64 -w0`).
pub const RELEASE_PUBLIC_KEY_B64: &str = match option_env!("FUKIDASHI_RELEASE_PUBKEY") {
    Some(k) => k,
    None => "hM0Pgcv810WPsTF+HXYEFqmon2Z3RR1uQXJvSv+M7ts=",
};

/// Returns `true` when [`RELEASE_PUBLIC_KEY_B64`] decodes to a valid 32-byte key.
#[must_use]
pub fn is_signing_configured() -> bool {
    decode_public_key(RELEASE_PUBLIC_KEY_B64).is_ok()
}

fn decode_public_key(b64: &str) -> Result<[u8; 32]> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .context("release signing key is not valid base64")?;
    raw.try_into()
        .map_err(|_| anyhow!("release signing key must be 32 bytes"))
}

/// How this binary was installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallKind {
    /// Installed from a release bundle directory (`fukidashi-server`, `fukidashi-tray`, shared libs).
    Bundle(PathBuf),
    /// Running from a Cargo `target/debug` or `target/release` build.
    Source,
}

impl InstallKind {
    /// Short human-readable label for UI display.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Bundle(_) => "bundle",
            Self::Source => "source build",
        }
    }
}

/// Detects whether the current executable is running from a Cargo target dir or an installed bundle.
#[must_use]
pub fn detect_install() -> InstallKind {
    let Ok(exe) = std::env::current_exe() else {
        return InstallKind::Source;
    };
    let canon = fs::canonicalize(&exe).unwrap_or(exe);
    detect_install_from_path(&canon)
}

fn detect_install_from_path(exe: &Path) -> InstallKind {
    let parts: Vec<String> = exe
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    let is_cargo_target = parts
        .windows(2)
        .any(|w| w[0] == "target" && (w[1] == "debug" || w[1] == "release"));
    if is_cargo_target {
        return InstallKind::Source;
    }
    match exe.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => InstallKind::Bundle(dir.to_path_buf()),
        _ => InstallKind::Source,
    }
}

/// Parses a `vX.Y.Z` or `X.Y.Z-rc1` tag into a numeric `(major, minor, patch)` tuple.
#[must_use]
pub fn parse_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let trimmed = tag.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Returns `true` when `candidate` is strictly newer than `current` numerically.
#[must_use]
pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_semver(candidate), parse_semver(current)) {
        (Some(c), Some(cur)) => c > cur,
        _ => false,
    }
}

fn current_os() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(windows) {
        "windows"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "macos"
    } else {
        "unsupported"
    }
}

fn expected_asset_name(version: &str, os: &str) -> Option<String> {
    let ver = version.trim_start_matches(['v', 'V']);
    match os {
        "linux" => Some(format!("fukidashi-server-v{ver}-linux-x86_64.tar.gz")),
        "windows" => Some(format!("fukidashi-server-v{ver}-windows-x86_64.zip")),
        "macos" => Some(format!("fukidashi-server-v{ver}-macos-arm64.tar.gz")),
        _ => None,
    }
}

/// Formats byte progress as `"34% · 3.5 / 10.1 MB"` (or `"3.5 MB"` when total is unknown).
#[must_use]
pub fn format_progress(received: u64, total: u64) -> String {
    const MB: f64 = 1_048_576.0;
    let rec_mb = received as f64 / MB;
    if let Some(pct) = received.saturating_mul(100).checked_div(total) {
        let pct = pct.min(100);
        let tot_mb = total as f64 / MB;
        format!("{pct}% · {rec_mb:.1} / {tot_mb:.1} MB")
    } else {
        format!("{rec_mb:.1} MB")
    }
}

/// Live download byte counters updated by the streaming loop.
#[derive(Debug, Default)]
pub struct DownloadProgress {
    pub received: AtomicU64,
    pub total: AtomicU64,
}

impl DownloadProgress {
    fn reset(&self, total: u64) {
        self.received.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }
}

/// Current state of the updater.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate,
    Available {
        version: String,
    },
    Downloading {
        version: String,
        received: u64,
        total: u64,
    },
    Extracting {
        version: String,
    },
    ReadyToRestart {
        version: String,
    },
    Failed {
        message: String,
    },
    Unsupported {
        reason: String,
    },
}

/// Snapshot returned by `GET /v1/settings/update` and `POST /v1/settings/update`.
#[derive(Debug, Clone, Serialize)]
pub struct UpdateView {
    pub current_version: &'static str,
    pub install_kind: &'static str,
    pub signing_configured: bool,
    #[serde(flatten)]
    pub state: UpdateState,
}

#[derive(Debug, Clone)]
struct PendingRelease {
    version: String,
    asset_name: String,
    asset_url: String,
    asset_digest: Option<String>,
    asset_size: u64,
    sig_url: String,
    allow_local_override: bool,
}

#[derive(Debug, Deserialize)]
struct Release {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<ReleaseAsset>,
}

#[derive(Debug, Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    size: u64,
}

/// Coordinates release checks, verified downloads, atomic bundle swaps, and relaunch.
#[derive(Debug)]
pub struct Updater {
    install_kind: InstallKind,
    state: RwLock<UpdateState>,
    pending: RwLock<Option<PendingRelease>>,
    progress: Arc<DownloadProgress>,
    op_lock: Mutex<()>,
    shutdown: Arc<Notify>,
    rt: Option<Handle>,
    exe_path: Option<PathBuf>,
    orig_args: Vec<OsString>,
}

impl Updater {
    /// Creates an updater for the running process.
    #[must_use]
    pub fn new(shutdown: Arc<Notify>) -> Self {
        let install_kind = detect_install();
        let initial_state = match &install_kind {
            InstallKind::Bundle(_) => UpdateState::Idle,
            InstallKind::Source => UpdateState::Unsupported {
                reason: "Updates are only available for installed release builds.".into(),
            },
        };
        let exe_path = std::env::current_exe().ok();
        let orig_args: Vec<OsString> = std::env::args_os().skip(1).collect();
        Self {
            install_kind,
            state: RwLock::new(initial_state),
            pending: RwLock::new(None),
            progress: Arc::new(DownloadProgress::default()),
            op_lock: Mutex::new(()),
            shutdown,
            rt: Handle::try_current().ok(),
            exe_path,
            orig_args,
        }
    }

    /// Returns `true` when running from an installed release bundle.
    #[must_use]
    pub fn is_bundle(&self) -> bool {
        matches!(self.install_kind, InstallKind::Bundle(_))
    }

    /// Removes `.update-backup` left behind by a previous self-update.
    pub fn clean_up_previous(&self) {
        let InstallKind::Bundle(dir) = &self.install_kind else {
            return;
        };
        let backup = dir.join(BACKUP_DIR_NAME);
        if backup.exists()
            && let Err(e) = fs::remove_dir_all(&backup)
        {
            warn!(path = %backup.display(), error = %e, "cannot remove previous update backup");
        }
    }

    /// Current status snapshot (with live download counters).
    #[must_use]
    pub fn view(&self) -> UpdateView {
        let mut state = self.state.read().expect("lock poisoned").clone();
        if let UpdateState::Downloading {
            received, total, ..
        } = &mut state
        {
            *received = self.progress.received.load(Ordering::Relaxed);
            *total = self.progress.total.load(Ordering::Relaxed);
        }
        UpdateView {
            current_version: env!("CARGO_PKG_VERSION"),
            install_kind: self.install_kind.label(),
            signing_configured: is_signing_configured(),
            state,
        }
    }

    fn set_state(&self, state: UpdateState) {
        *self.state.write().expect("lock poisoned") = state;
    }

    /// Spawns a background update check (used by the system tray).
    pub fn trigger_check(self: &Arc<Self>) {
        let Some(rt) = &self.rt else { return };
        // Set before spawning so the caller's reply (and the page) already sees the check.
        if self.is_bundle() {
            self.set_state(UpdateState::Checking);
        }
        let me = Arc::clone(self);
        rt.spawn(async move {
            let _ = me.check(false).await;
        });
    }

    /// Spawns a background update install (used by the system tray and HTTP handler).
    pub fn trigger_install(self: &Arc<Self>) {
        let Some(rt) = &self.rt else { return };
        // Set before spawning so the caller's reply (and the page) already shows the download.
        let version = match &*self.state.read().expect("lock poisoned") {
            UpdateState::Available { version } => Some(version.clone()),
            _ => None,
        };
        if let Some(version) = version {
            self.set_state(UpdateState::Downloading {
                version,
                received: 0,
                total: 0,
            });
        }
        let me = Arc::clone(self);
        rt.spawn(async move {
            if let Err(e) = me.install().await {
                warn!(error = %format!("{e:#}"), "self-update failed");
            }
        });
    }

    /// Checks GitHub Releases for a newer published version.
    ///
    /// When `quiet` is `true` (startup check), errors leave the state unchanged instead of
    /// surfacing a failure banner.
    ///
    /// # Errors
    /// Returns any network, parsing, or validation error when `quiet` is `false`.
    pub async fn check(self: &Arc<Self>, quiet: bool) -> Result<()> {
        if !self.is_bundle() {
            return Ok(());
        }
        let _guard = self.op_lock.lock().await;
        if !quiet {
            self.set_state(UpdateState::Checking);
        }
        match self.check_inner().await {
            Ok(Some(pending)) => {
                let version = pending.version.clone();
                *self.pending.write().expect("lock poisoned") = Some(pending);
                self.set_state(UpdateState::Available { version });
                Ok(())
            }
            Ok(None) => {
                *self.pending.write().expect("lock poisoned") = None;
                if !quiet {
                    self.set_state(UpdateState::UpToDate);
                }
                Ok(())
            }
            Err(e) => {
                if quiet {
                    debug!(error = %format!("{e:#}"), "startup update check failed");
                    Ok(())
                } else {
                    self.set_state(UpdateState::Failed {
                        message: format!("{e:#}"),
                    });
                    Err(e)
                }
            }
        }
    }

    async fn check_inner(&self) -> Result<Option<PendingRelease>> {
        let override_url = std::env::var(UPDATE_URL_ENV)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let allow_local_override = override_url.is_some();
        let api_url = override_url.unwrap_or_else(|| LATEST_RELEASE_URL.to_owned());

        let client = build_http_client(allow_local_override)?;
        let resp = client
            .get(&api_url)
            .header(reqwest::header::ACCEPT, "application/vnd.github+json")
            .send()
            .await
            .context("querying release metadata")?
            .error_for_status()
            .context("release metadata HTTP error")?;

        let body = read_capped_bytes(resp, MAX_API_BYTES)
            .await
            .context("reading release metadata")?;
        let release: Release =
            serde_json::from_slice(&body).context("parsing release metadata JSON")?;

        if release.draft || release.prerelease {
            return Ok(None);
        }
        if !is_newer(&release.tag_name, env!("CARGO_PKG_VERSION")) {
            return Ok(None);
        }

        let version = release.tag_name.trim_start_matches(['v', 'V']).to_owned();
        let asset_name = expected_asset_name(&version, current_os())
            .ok_or_else(|| anyhow!("self-update is not supported on this platform"))?;
        let sig_name = format!("{asset_name}.sig");

        let asset = release
            .assets
            .iter()
            .find(|a| a.name == asset_name)
            .ok_or_else(|| anyhow!("release {version} is missing asset {asset_name}"))?;
        let sig = release
            .assets
            .iter()
            .find(|a| a.name == sig_name)
            .ok_or_else(|| anyhow!("release {version} is missing signature {sig_name}"))?;

        validate_download_url(&asset.browser_download_url, allow_local_override)?;
        validate_download_url(&sig.browser_download_url, allow_local_override)?;

        Ok(Some(PendingRelease {
            version,
            asset_name,
            asset_url: asset.browser_download_url.clone(),
            asset_digest: asset.digest.clone(),
            asset_size: asset.size,
            sig_url: sig.browser_download_url.clone(),
            allow_local_override,
        }))
    }

    /// Downloads, verifies, extracts, and atomically swaps the pending update.
    ///
    /// # Errors
    /// Returns any network, checksum, signature, extraction, or filesystem swap error.
    pub async fn install(self: &Arc<Self>) -> Result<()> {
        let InstallKind::Bundle(install_dir) = &self.install_kind else {
            bail!("updates are only available for installed release builds");
        };
        let install_dir = install_dir.clone();
        let _guard = self.op_lock.lock().await;

        if !is_signing_configured() {
            let err = anyhow!("release signing public key is not configured in this build");
            self.set_state(UpdateState::Failed {
                message: format!("{err:#}"),
            });
            return Err(err);
        }

        let existing = self.pending.read().expect("lock poisoned").clone();
        let pending = match existing {
            Some(p) => p,
            None => match self.check_inner().await {
                Ok(Some(p)) => p,
                Ok(None) => {
                    self.set_state(UpdateState::UpToDate);
                    return Ok(());
                }
                Err(e) => {
                    self.set_state(UpdateState::Failed {
                        message: format!("{e:#}"),
                    });
                    return Err(e);
                }
            },
        };

        let version = pending.version.clone();
        self.progress.reset(pending.asset_size);
        self.set_state(UpdateState::Downloading {
            version: version.clone(),
            received: 0,
            total: pending.asset_size,
        });

        match self.install_inner(&pending, &install_dir).await {
            Ok(()) => {
                info!(version = %version, "update staged; ready to restart");
                self.set_state(UpdateState::ReadyToRestart { version });
                Ok(())
            }
            Err(e) => {
                self.set_state(UpdateState::Failed {
                    message: format!("{e:#}"),
                });
                Err(e)
            }
        }
    }

    async fn install_inner(&self, pending: &PendingRelease, install_dir: &Path) -> Result<()> {
        let staging = staging_dir()?;
        if staging.exists() {
            let _ = fs::remove_dir_all(&staging);
        }
        fs::create_dir_all(&staging).context("creating update staging directory")?;

        let cleanup_staging = StagingGuard(staging.clone());
        let part_path = staging.join(format!("{}.part", pending.asset_name));
        let archive_path = staging.join(&pending.asset_name);

        let client = build_http_client(pending.allow_local_override)?;

        // Stream download and compute SHA-256 on the fly.
        let actual_sha256 =
            download_to_part(&client, &pending.asset_url, &part_path, &self.progress).await?;

        if let Some(digest) = &pending.asset_digest {
            let expected = parse_sha256_digest(digest)?;
            if actual_sha256 != expected {
                bail!(
                    "SHA-256 mismatch for {}: expected {}, got {}",
                    pending.asset_name,
                    hex::encode(expected),
                    hex::encode(actual_sha256)
                );
            }
        }

        // Download and verify Ed25519 signature over the archive bytes before extracting.
        let sig_resp = client
            .get(&pending.sig_url)
            .send()
            .await
            .context("downloading release signature")?
            .error_for_status()
            .context("release signature HTTP error")?;
        let sig_bytes = read_capped_bytes(sig_resp, MAX_SIG_BYTES)
            .await
            .context("reading release signature")?;

        let part_for_verify = part_path.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            let archive_bytes = fs::read(&part_for_verify)
                .context("reading downloaded archive for verification")?;
            verify_signature(&archive_bytes, &sig_bytes)
        })
        .await??;

        fs::rename(&part_path, &archive_path).context("finalising downloaded archive")?;

        self.set_state(UpdateState::Extracting {
            version: pending.version.clone(),
        });

        let extracted_dir = staging.join("extracted");
        let install_dir = install_dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> Result<()> {
            extract_archive(&archive_path, &extracted_dir)?;
            let bundle_root = find_bundle_root(&extracted_dir)?;
            let files = collect_bundle_files(&bundle_root)?;
            if files.is_empty() {
                bail!("no files found in extracted update bundle");
            }
            replace_files_with_rollback(&files, &install_dir)
        })
        .await??;

        drop(cleanup_staging);
        Ok(())
    }

    /// Spawns the newly installed executable with the original arguments and triggers shutdown.
    ///
    /// # Errors
    /// Returns an error if no update is ready to restart or spawning the process fails.
    pub fn relaunch(&self) -> Result<()> {
        let ready = matches!(
            *self.state.read().expect("lock poisoned"),
            UpdateState::ReadyToRestart { .. }
        );
        if !ready {
            bail!("no update is ready to restart");
        }
        self.spawn_and_shutdown()
    }

    /// Spawns a fresh server process with the original arguments and triggers shutdown.
    ///
    /// Works for both installed bundles and source builds, but refuses to run while an
    /// update is being downloaded or installed.
    ///
    /// # Errors
    /// Returns an error if an update is currently downloading or extracting, or if spawning
    /// the new process fails.
    pub fn restart(&self) -> Result<()> {
        let busy = matches!(
            *self.state.read().expect("lock poisoned"),
            UpdateState::Downloading { .. } | UpdateState::Extracting { .. }
        );
        if busy {
            bail!("cannot restart while an update is in progress");
        }
        self.spawn_and_shutdown()
    }

    fn spawn_and_shutdown(&self) -> Result<()> {
        let exe = self
            .exe_path
            .as_ref()
            .ok_or_else(|| anyhow!("cannot determine current executable path"))?;
        Command::new(exe)
            .args(&self.orig_args)
            .stdin(Stdio::null())
            .spawn()
            .with_context(|| format!("relaunching {}", exe.display()))?;
        self.shutdown.notify_waiters();
        Ok(())
    }
}

struct StagingGuard(PathBuf);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn staging_dir() -> Result<PathBuf> {
    let dirs = ProjectDirs::from("", "", "fukidashi-server")
        .ok_or_else(|| anyhow!("cannot locate user cache directory"))?;
    Ok(dirs.cache_dir().join("update"))
}

fn build_http_client(allow_local_override: bool) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(REQUEST_TIMEOUT);
    if !allow_local_override {
        builder = builder.https_only(true);
    }
    builder.build().context("building HTTP client")
}

fn validate_download_url(url: &str, allow_local_override: bool) -> Result<()> {
    if url.starts_with(DOWNLOAD_PREFIX) {
        return Ok(());
    }
    if allow_local_override
        && (url.starts_with("http://127.0.0.1:")
            || url.starts_with("http://127.0.0.1/")
            || url.starts_with("http://localhost:")
            || url.starts_with("http://localhost/"))
    {
        return Ok(());
    }
    bail!("refusing untrusted update download URL: {url}")
}

async fn read_capped_bytes(resp: reqwest::Response, max_bytes: usize) -> Result<Vec<u8>> {
    if let Some(len) = resp.content_length()
        && len > max_bytes as u64
    {
        bail!("response exceeds {max_bytes} byte limit");
    }
    let mut out = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response chunk")?;
        if out.len().saturating_add(chunk.len()) > max_bytes {
            bail!("response exceeds {max_bytes} byte limit");
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn download_to_part(
    client: &reqwest::Client,
    url: &str,
    part_path: &Path,
    progress: &DownloadProgress,
) -> Result<Vec<u8>> {
    let resp = client
        .get(url)
        .send()
        .await
        .context("downloading update bundle")?
        .error_for_status()
        .context("update bundle HTTP error")?;

    let total = resp.content_length().unwrap_or(0);
    if total > MAX_ASSET_BYTES {
        bail!("update bundle exceeds {MAX_ASSET_BYTES} byte limit");
    }
    if total > 0 {
        progress.total.store(total, Ordering::Relaxed);
    }

    let mut file = File::create(part_path).context("creating partial download file")?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    let mut stream = resp.bytes_stream();

    let res: Result<()> = async {
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading download stream")?;
            received = received.saturating_add(chunk.len() as u64);
            if received > MAX_ASSET_BYTES {
                bail!("update bundle exceeds {MAX_ASSET_BYTES} byte limit");
            }
            file.write_all(&chunk).context("writing partial update")?;
            hasher.update(&chunk);
            progress.received.store(received, Ordering::Relaxed);
        }
        file.flush().context("flushing partial update")?;
        Ok(())
    }
    .await;

    if let Err(e) = res {
        drop(file);
        let _ = fs::remove_file(part_path);
        return Err(e);
    }

    Ok(hasher.finalize().to_vec())
}

fn parse_sha256_digest(digest: &str) -> Result<Vec<u8>> {
    let hex_part = digest
        .strip_prefix("sha256:")
        .ok_or_else(|| anyhow!("unsupported digest format: {digest}"))?;
    let bytes = hex::decode(hex_part).context("invalid sha256 hex digest")?;
    if bytes.len() != 32 {
        bail!("sha256 digest must be 32 bytes, got {}", bytes.len());
    }
    Ok(bytes)
}

fn verify_signature(bytes: &[u8], sig: &[u8]) -> Result<()> {
    verify_signature_with_key(bytes, sig, RELEASE_PUBLIC_KEY_B64)
}

fn verify_signature_with_key(bytes: &[u8], sig: &[u8], key_b64: &str) -> Result<()> {
    if sig.len() != 64 {
        bail!(
            "invalid signature length: expected 64 bytes, got {}",
            sig.len()
        );
    }
    let key = decode_public_key(key_b64)?;
    UnparsedPublicKey::new(&ED25519, &key)
        .verify(bytes, sig)
        .map_err(|_| anyhow!("Ed25519 signature verification failed"))
}

fn extract_archive(archive: &Path, dest: &Path) -> Result<()> {
    fs::create_dir_all(dest).context("creating extraction directory")?;
    let mut cmd = Command::new("tar");
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    cmd.arg("--no-same-owner")
        .arg("--no-same-permissions")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(dest);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.arg("-xf")
            .arg(archive)
            .arg("-C")
            .arg(dest)
            .creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    cmd.arg("-xf").arg(archive).arg("-C").arg(dest);

    let out = cmd.output().context("running tar to extract update")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("tar extraction failed ({}): {}", out.status, stderr.trim());
    }
    Ok(())
}

fn server_exe_name() -> &'static str {
    if cfg!(windows) {
        "fukidashi-server.exe"
    } else {
        "fukidashi-server"
    }
}

fn has_regular_file(dir: &Path, name: &str) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if entry.file_name() == name
            && let Ok(ft) = entry.file_type()
            && ft.is_file()
        {
            return true;
        }
    }
    false
}

fn find_bundle_root(extracted: &Path) -> Result<PathBuf> {
    let target_exe = server_exe_name();
    if has_regular_file(extracted, target_exe) {
        return Ok(extracted.to_path_buf());
    }
    let mut subdirs = Vec::new();
    for entry in fs::read_dir(extracted).context("scanning extracted directory")? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            subdirs.push(entry.path());
        }
    }
    if subdirs.len() == 1 && has_regular_file(&subdirs[0], target_exe) {
        return Ok(subdirs.remove(0));
    }
    bail!("extracted archive does not contain {target_exe}");
}

/// Collects regular files (never following symlinks) from `bundle_root`.
fn collect_bundle_files(bundle_root: &Path) -> Result<Vec<(PathBuf, OsString)>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(bundle_root).context("reading extracted bundle")? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_file() {
            files.push((entry.path(), entry.file_name()));
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(files)
}

#[derive(Debug)]
struct SwapRecord {
    dest: PathBuf,
    backup: Option<PathBuf>,
}

fn replace_files_with_rollback(files: &[(PathBuf, OsString)], install_dir: &Path) -> Result<()> {
    let backup_dir = install_dir.join(BACKUP_DIR_NAME);
    if backup_dir.exists() {
        fs::remove_dir_all(&backup_dir).context("clearing stale update backup")?;
    }
    fs::create_dir_all(&backup_dir).context("creating update backup directory")?;

    let mut swaps: Vec<SwapRecord> = Vec::with_capacity(files.len());
    let res = (|| -> Result<()> {
        for (src, name) in files {
            let dest = install_dir.join(name);
            let backup = if fs::symlink_metadata(&dest).is_ok() {
                let bak = backup_dir.join(name);
                fs::rename(&dest, &bak)
                    .with_context(|| format!("moving {} aside", dest.display()))?;
                Some(bak)
            } else {
                None
            };
            swaps.push(SwapRecord {
                dest: dest.clone(),
                backup,
            });
            install_single_file(src, &dest)?;
        }
        Ok(())
    })();

    if let Err(err) = res {
        undo_swaps(&swaps);
        let _ = fs::remove_dir_all(&backup_dir);
        return Err(err);
    }
    Ok(())
}

fn install_single_file(src: &Path, dest: &Path) -> Result<()> {
    if fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp = parent.join(format!(".{name}.update.tmp"));
    let copy_res = (|| -> io::Result<()> {
        fs::copy(src, &tmp)?;
        let perms = fs::metadata(src)?.permissions();
        fs::set_permissions(&tmp, perms)?;
        fs::rename(&tmp, dest)?;
        Ok(())
    })();
    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("installing {}", dest.display()));
    }
    Ok(())
}

fn undo_swaps(swaps: &[SwapRecord]) {
    for rec in swaps.iter().rev() {
        if fs::symlink_metadata(&rec.dest).is_ok() {
            let _ = fs::remove_file(&rec.dest);
        }
        if let Some(bak) = &rec.backup
            && fs::symlink_metadata(bak).is_ok()
        {
            let _ = fs::rename(bak, &rec.dest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::rand::SystemRandom;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    #[test]
    fn semver_parse_and_compare() {
        assert_eq!(parse_semver("v0.3.0"), Some((0, 3, 0)));
        assert_eq!(parse_semver("0.10.2-rc1"), Some((0, 10, 2)));
        assert_eq!(parse_semver("bad"), None);
        assert!(is_newer("v0.10.0", "0.9.9"));
        assert!(is_newer("0.3.1", "0.3.0"));
        assert!(!is_newer("v0.3.0", "0.3.0"));
        assert!(!is_newer("v0.2.9", "0.3.0"));
    }

    #[test]
    fn asset_match_by_os() {
        assert_eq!(
            expected_asset_name("0.3.1", "linux").as_deref(),
            Some("fukidashi-server-v0.3.1-linux-x86_64.tar.gz")
        );
        assert_eq!(
            expected_asset_name("v0.3.1", "windows").as_deref(),
            Some("fukidashi-server-v0.3.1-windows-x86_64.zip")
        );
        assert_eq!(
            expected_asset_name("v0.22.0", "macos").as_deref(),
            Some("fukidashi-server-v0.22.0-macos-arm64.tar.gz")
        );
        assert_eq!(
            expected_asset_name("0.22.0", "macos").as_deref(),
            Some("fukidashi-server-v0.22.0-macos-arm64.tar.gz")
        );
        assert_eq!(expected_asset_name("0.3.1", "freebsd"), None);
    }

    #[test]
    fn source_build_detection() {
        assert_eq!(
            detect_install_from_path(Path::new("/home/u/repo/target/debug/fukidashi-server")),
            InstallKind::Source
        );
        assert_eq!(
            detect_install_from_path(Path::new("/home/u/repo/target/release/fukidashi-tray")),
            InstallKind::Source
        );
        assert_eq!(
            detect_install_from_path(Path::new("/opt/fukidashi/fukidashi-server")),
            InstallKind::Bundle(PathBuf::from("/opt/fukidashi"))
        );
    }

    #[test]
    fn digest_parse_validates_format() {
        let hex_zeros = "0".repeat(64);
        let parsed = parse_sha256_digest(&format!("sha256:{hex_zeros}")).unwrap();
        assert_eq!(parsed, vec![0u8; 32]);
        assert!(parse_sha256_digest("md5:abc").is_err());
        assert!(parse_sha256_digest("sha256:zz").is_err());
        assert!(parse_sha256_digest("sha256:00").is_err());
    }

    #[test]
    fn download_url_pinning() {
        assert!(
            validate_download_url(
                "https://github.com/krakerz/Fukidashi-Server/releases/download/v0.3.1/a.tar.gz",
                false
            )
            .is_ok()
        );
        assert!(validate_download_url("https://evil.example/a.tar.gz", false).is_err());
        assert!(validate_download_url("http://127.0.0.1:8765/a.tar.gz", false).is_err());
        assert!(validate_download_url("http://127.0.0.1:8765/a.tar.gz", true).is_ok());
    }

    #[test]
    fn progress_formatting() {
        assert_eq!(
            format_progress(5 * 1_048_576, 10 * 1_048_576),
            "50% · 5.0 / 10.0 MB"
        );
        assert_eq!(format_progress(3 * 1_048_576, 0), "3.0 MB");
    }

    #[cfg(unix)]
    #[test]
    fn collect_ignores_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("fukidashi-server"), b"bin").unwrap();
        std::os::unix::fs::symlink(
            dir.path().join("fukidashi-server"),
            dir.path().join("evil-link"),
        )
        .unwrap();
        let files = collect_bundle_files(dir.path()).unwrap();
        let names: Vec<_> = files.iter().map(|(_, n)| n.to_string_lossy()).collect();
        assert_eq!(names, ["fukidashi-server"]);
    }

    #[test]
    fn rollback_restores_all_files_on_failure() {
        let install = tempfile::tempdir().unwrap();
        let staging = tempfile::tempdir().unwrap();

        fs::write(install.path().join("a.bin"), b"old-a").unwrap();
        fs::write(install.path().join("b.bin"), b"old-b").unwrap();

        let new_a = staging.path().join("a.bin");
        fs::write(&new_a, b"new-a").unwrap();
        let missing_b = staging.path().join("b.bin"); // does not exist -> copy fails
        let new_c = staging.path().join("c.bin");
        fs::write(&new_c, b"new-c").unwrap();

        let files = vec![
            (new_a, OsString::from("a.bin")),
            (new_c, OsString::from("c.bin")),
            (missing_b, OsString::from("b.bin")),
        ];
        assert!(replace_files_with_rollback(&files, install.path()).is_err());

        assert_eq!(fs::read(install.path().join("a.bin")).unwrap(), b"old-a");
        assert_eq!(fs::read(install.path().join("b.bin")).unwrap(), b"old-b");
        assert!(!install.path().join("c.bin").exists());
        assert!(!install.path().join(BACKUP_DIR_NAME).exists());
    }

    #[test]
    fn ed25519_verify_known_answer_tampered_and_short() {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let pub_b64 = base64::engine::general_purpose::STANDARD.encode(pair.public_key().as_ref());

        let msg = b"fukidashi-server release bundle";
        let sig = pair.sign(msg);

        assert!(verify_signature_with_key(msg, sig.as_ref(), &pub_b64).is_ok());
        assert!(verify_signature_with_key(b"tampered", sig.as_ref(), &pub_b64).is_err());
        assert!(verify_signature_with_key(msg, &sig.as_ref()[..63], &pub_b64).is_err());
    }

    #[test]
    fn restart_rejected_while_downloading_or_extracting() {
        let updater = Updater::new(Arc::new(Notify::new()));
        updater.set_state(UpdateState::Downloading {
            version: "v0.9.9".into(),
            received: 0,
            total: 100,
        });
        assert!(updater.restart().is_err());

        updater.set_state(UpdateState::Extracting {
            version: "v0.9.9".into(),
        });
        assert!(updater.restart().is_err());
    }
}
