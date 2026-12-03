//! Log setup: stderr always, plus a daily-rotated file in tray mode.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use directories::ProjectDirs;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

const FILE_PREFIX: &str = "fukidashi-server";
const FILE_SUFFIX: &str = "log";
/// Rotated files kept besides the current one.
const KEEP_FILES: usize = 7;

/// Set once file logging is running.
static LOG_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Where the log files live: `<local data dir>/logs`.
fn default_dir() -> Option<PathBuf> {
    ProjectDirs::from("", "", "fukidashi-server").map(|d| d.data_local_dir().join("logs"))
}

/// The folder the log files are written to; `None` unless file logging is on.
pub fn log_dir() -> Option<PathBuf> {
    LOG_DIR.get().cloned()
}

/// The log file name pattern inside [`log_dir`], for display (one file per UTC day).
pub fn log_pattern() -> Option<String> {
    let dir = LOG_DIR.get()?;
    Some(
        dir.join(format!("{FILE_PREFIX}.YYYY-MM-DD.{FILE_SUFFIX}"))
            .display()
            .to_string(),
    )
}

fn open_file(dir: &Path) -> Result<RollingFileAppender, String> {
    RollingFileAppender::builder()
        .rotation(Rotation::DAILY)
        .filename_prefix(FILE_PREFIX)
        .filename_suffix(FILE_SUFFIX)
        .max_log_files(KEEP_FILES)
        .build(dir)
        .map_err(|e| e.to_string())
}

/// Installs the global subscriber and a panic hook that logs through it.
///
/// With `to_file`, events also go to the rolling log file; keep the returned guard
/// alive until exit so the last lines are flushed.
pub fn init(to_file: bool) -> Option<WorkerGuard> {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn"));
    let stderr = tracing_subscriber::fmt::layer()
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr);

    let mut setup_error = None;
    let mut guard = None;
    let file_layer = if to_file {
        let opened = default_dir()
            .ok_or_else(|| "no home directory".to_owned())
            .and_then(|dir| open_file(&dir).map(|f| (dir, f)));
        match opened {
            Ok((dir, appender)) => {
                let (writer, g) = tracing_appender::non_blocking(appender);
                guard = Some(g);
                let _ = LOG_DIR.set(dir);
                Some(
                    tracing_subscriber::fmt::layer()
                        .with_ansi(false)
                        .with_writer(writer)
                        .boxed(),
                )
            }
            Err(e) => {
                setup_error = Some(e);
                None
            }
        }
    } else {
        None
    };

    tracing_subscriber::registry()
        .with(filter)
        .with(stderr)
        .with(file_layer)
        .init();
    if let Some(e) = setup_error {
        tracing::warn!(error = %e, "cannot write the log file; logging to stderr only");
    }

    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        tracing::error!(%info, "panic");
        previous(info);
    }));
    guard
}
