//! System tray: status, settings page, pause, autostart, quit.

// Only the Linux, Windows and macOS backends use the shared pieces.
#![cfg_attr(
    not(any(target_os = "linux", windows, target_os = "macos")),
    allow(dead_code)
)]

use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use image::{ImageFormat, RgbaImage};
use tokio::sync::Notify;
use tracing::warn;

use crate::autostart;
use crate::jobs::Jobs;
use crate::logging;
use crate::settings::Settings;
use crate::update::UpdateState;

#[cfg(any(windows, target_os = "macos"))]
mod desktop;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
pub use desktop::{TraySlot, run_main_thread};

/// How often the tray re-reads the server state.
const REFRESH: Duration = Duration::from_secs(2);

const ICON_SMALL: &[u8] = include_bytes!("../../assets/icon-32.png");
const ICON_LARGE: &[u8] = include_bytes!("../../assets/icon-64.png");

/// What the tray needs from the running server.
pub struct TrayContext {
    pub jobs: Arc<Jobs>,
    pub settings: Arc<Settings>,
    /// Notified to stop the server (same path as Ctrl+C).
    pub shutdown: Arc<Notify>,
    /// `--config` as given on the command line, for the autostart entry.
    pub config_arg: Option<PathBuf>,
}

impl fmt::Debug for TrayContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrayContext")
            .field("config_arg", &self.config_arg)
            .finish_non_exhaustive()
    }
}

/// Starts the tray; failures are logged and the server keeps running.
pub fn spawn(ctx: TrayContext) {
    #[cfg(target_os = "linux")]
    tokio::spawn(linux::run(ctx));
    #[cfg(windows)]
    desktop::spawn(ctx);
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = ctx;
        warn!("the tray is not supported via spawn on this platform; running without it");
    }
}

/// What the menu shows; compared to skip redundant updates.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Status {
    device: String,
    queue: usize,
    pages_read: u64,
    paused: bool,
    autostart: bool,
    restart_pending: bool,
    update: UpdateTrayStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum UpdateTrayStatus {
    Hidden,
    Check,
    Checking,
    Available(String),
    Downloading(String),
    Extracting(String),
    Restart(String),
}

impl UpdateTrayStatus {
    fn from_settings(settings: &Settings) -> Self {
        match settings.updater().view().state {
            UpdateState::Unsupported { .. } => Self::Hidden,
            UpdateState::Idle | UpdateState::UpToDate | UpdateState::Failed { .. } => Self::Check,
            UpdateState::Checking => Self::Checking,
            UpdateState::Available { version } => Self::Available(version),
            UpdateState::Downloading { version, .. } => Self::Downloading(version),
            UpdateState::Extracting { version } => Self::Extracting(version),
            UpdateState::ReadyToRestart { version } => Self::Restart(version),
        }
    }
}

impl Status {
    fn read(jobs: &Jobs, settings: &Settings) -> Self {
        Self {
            device: jobs.device().to_owned(),
            queue: jobs.queue(),
            pages_read: jobs.pages_read(),
            paused: jobs.is_paused(),
            autostart: autostart::is_enabled(),
            restart_pending: settings.has_restart_pending(),
            update: UpdateTrayStatus::from_settings(settings),
        }
    }

    async fn read_async(jobs: &Arc<Jobs>, settings: &Arc<Settings>) -> Self {
        let autostart = tokio::task::spawn_blocking(autostart::is_enabled)
            .await
            .unwrap_or(false);
        Self {
            device: jobs.device().to_owned(),
            queue: jobs.queue(),
            pages_read: jobs.pages_read(),
            paused: jobs.is_paused(),
            autostart,
            restart_pending: settings.has_restart_pending(),
            update: UpdateTrayStatus::from_settings(settings),
        }
    }

    fn version_line() -> String {
        format!("Fukidashi Server {}", env!("CARGO_PKG_VERSION"))
    }

    fn device_line(&self) -> String {
        format!("Device: {}", self.device)
    }

    fn queue_line(&self) -> String {
        let paused = if self.paused { " · paused" } else { "" };
        format!(
            "Queue: {} pages · Read: {}{paused}",
            self.queue, self.pages_read
        )
    }

    fn pause_label(&self) -> &'static str {
        if self.paused {
            "Resume OCR"
        } else {
            "Pause OCR"
        }
    }

    fn update_item(&self) -> Option<(String, Option<Action>)> {
        match &self.update {
            UpdateTrayStatus::Hidden => None,
            UpdateTrayStatus::Check => {
                Some(("Check for updates".into(), Some(Action::CheckUpdates)))
            }
            UpdateTrayStatus::Checking => Some(("Checking for updates…".into(), None)),
            UpdateTrayStatus::Available(v) => {
                Some((format!("Update to {v}"), Some(Action::InstallUpdate)))
            }
            UpdateTrayStatus::Downloading(v) => Some((format!("Downloading {v}…"), None)),
            UpdateTrayStatus::Extracting(v) => Some((format!("Installing {v}…"), None)),
            UpdateTrayStatus::Restart(v) => {
                Some((format!("Restart to {v}"), Some(Action::RestartToUpdate)))
            }
        }
    }

    fn restart_item(&self) -> (String, bool) {
        let enabled = !matches!(
            self.update,
            UpdateTrayStatus::Downloading(_) | UpdateTrayStatus::Extracting(_)
        );
        let label = if self.restart_pending {
            "Restart server (settings pending)"
        } else {
            "Restart server"
        };
        (label.into(), enabled)
    }

    fn tooltip(&self) -> String {
        if self.paused {
            "Fukidashi Server: paused".to_owned()
        } else {
            format!("Fukidashi Server: {}, {} queued", self.device, self.queue)
        }
    }

    /// The tray icon, dimmed while paused.
    fn icon(&self, size: IconSize) -> &'static RgbaImage {
        let icons = cached_icons();
        match (size, self.paused) {
            (IconSize::Small, false) => &icons.normal_small,
            (IconSize::Large, false) => &icons.normal_large,
            (IconSize::Small, true) => &icons.paused_small,
            (IconSize::Large, true) => &icons.paused_large,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum IconSize {
    /// 32 px
    Small,
    /// 64 px; only the Linux tray offers a second size.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Large,
}

struct TrayIcons {
    normal_small: RgbaImage,
    normal_large: RgbaImage,
    paused_small: RgbaImage,
    paused_large: RgbaImage,
}

fn dim_icon(base: &RgbaImage) -> RgbaImage {
    let mut img = base.clone();
    for px in img.pixels_mut() {
        let [r, g, b, a] = px.0;
        // Rec. 601 luma
        let grey = ((u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114) / 1000) as u8;
        px.0 = [grey, grey, grey, a / 2];
    }
    img
}

fn cached_icons() -> &'static TrayIcons {
    static ICONS: OnceLock<TrayIcons> = OnceLock::new();
    ICONS.get_or_init(|| {
        let decode = |bytes| {
            image::load_from_memory_with_format(bytes, ImageFormat::Png)
                .expect("embedded tray icon is a valid PNG")
                .to_rgba8()
        };
        let normal_small = decode(ICON_SMALL);
        let normal_large = decode(ICON_LARGE);
        let paused_small = dim_icon(&normal_small);
        let paused_large = dim_icon(&normal_large);
        TrayIcons {
            normal_small,
            normal_large,
            paused_small,
            paused_large,
        }
    })
}

#[derive(Debug, Clone, Copy)]
enum Action {
    OpenSettings,
    OpenLogs,
    TogglePause,
    ToggleAutostart,
    CheckUpdates,
    InstallUpdate,
    RestartToUpdate,
    Restart,
    Quit,
}

fn perform(ctx: &TrayContext, action: Action) {
    match action {
        Action::OpenSettings => {
            if let Err(e) = open::that_detached(ctx.settings.page_url()) {
                warn!(error = %e, "cannot open the settings page");
            }
        }
        Action::OpenLogs => match logging::log_dir() {
            Some(dir) => {
                if let Err(e) = open::that_detached(&dir) {
                    warn!(error = %e, "cannot open the log folder");
                }
            }
            None => warn!("file logging is off; there is no log folder"),
        },
        Action::TogglePause => {
            if ctx.jobs.is_paused() {
                ctx.jobs.resume();
            } else {
                ctx.jobs.pause();
            }
        }
        Action::ToggleAutostart => {
            let result = if autostart::is_enabled() {
                autostart::disable()
            } else {
                autostart::enable(ctx.config_arg.as_deref())
            };
            if let Err(e) = result {
                warn!(error = %e, "cannot change start with system");
            }
        }
        Action::CheckUpdates => ctx.settings.updater().trigger_check(),
        Action::InstallUpdate => ctx.settings.updater().trigger_install(),
        Action::RestartToUpdate => {
            if let Err(e) = ctx.settings.updater().relaunch() {
                warn!(error = %format!("{e:#}"), "cannot restart to apply update");
            }
        }
        Action::Restart => {
            if let Err(e) = ctx.settings.updater().restart() {
                warn!(error = %format!("{e:#}"), "cannot restart server");
            }
        }
        Action::Quit => ctx.shutdown.notify_waiters(),
    }
}
