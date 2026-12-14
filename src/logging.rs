//! Log setup: stderr always, in-memory live buffer, and a daily-rotated file (7 days max).

use std::collections::VecDeque;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use directories::ProjectDirs;
use serde::Serialize;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

const FILE_PREFIX: &str = "fukidashi-server";
const FILE_SUFFIX: &str = "log";
/// Rotated files kept besides the current one.
const KEEP_FILES: usize = 7;
/// Recent log lines kept in memory for the web settings live log viewer.
const MAX_BUFFERED_LINES: usize = 500;

/// Set once file logging is running.
static LOG_DIR: OnceLock<PathBuf> = OnceLock::new();
/// In-memory ring buffer of recent formatted log lines.
static LOG_BUFFER: OnceLock<Mutex<LogRing>> = OnceLock::new();

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub seq: u64,
    pub line: String,
}

#[derive(Default)]
struct LogRing {
    next_seq: u64,
    lines: VecDeque<LogEntry>,
}

impl LogRing {
    fn push_chunk(&mut self, text: &str) {
        for raw in text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            self.next_seq += 1;
            if self.lines.len() >= MAX_BUFFERED_LINES {
                self.lines.pop_front();
            }
            self.lines.push_back(LogEntry {
                seq: self.next_seq,
                line: line.to_owned(),
            });
        }
    }
}

fn ring() -> &'static Mutex<LogRing> {
    LOG_BUFFER.get_or_init(|| Mutex::new(LogRing::default()))
}

/// Returns recent log entries with `seq > after` (or all buffered entries when `None`),
/// along with the latest sequence number.
pub fn recent_logs(after: Option<u64>) -> (u64, Vec<LogEntry>) {
    let guard = ring().lock().expect("log buffer poisoned");
    let min_seq = after.unwrap_or(0);
    let lines = guard
        .lines
        .iter()
        .filter(|e| e.seq > min_seq)
        .cloned()
        .collect();
    (guard.next_seq, lines)
}

#[derive(Clone, Copy)]
struct MemoryMakeWriter;

struct MemoryLineWriter(Vec<u8>);

impl<'a> MakeWriter<'a> for MemoryMakeWriter {
    type Writer = MemoryLineWriter;

    fn make_writer(&'a self) -> Self::Writer {
        MemoryLineWriter(Vec::with_capacity(256))
    }
}

impl Write for MemoryLineWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for MemoryLineWriter {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(&self.0);
        if let Ok(mut guard) = ring().lock() {
            guard.push_chunk(&text);
        }
    }
}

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

fn prune_old_logs(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.starts_with(&format!("{FILE_PREFIX}."))
                        && n.ends_with(&format!(".{FILE_SUFFIX}"))
                })
        })
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort();
    let remove_count = files.len() - keep;
    for old in &files[..remove_count] {
        let _ = std::fs::remove_file(old);
    }
}

fn open_file(dir: &Path) -> Result<RollingFileAppender, String> {
    prune_old_logs(dir, KEEP_FILES);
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
    let memory = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(MemoryMakeWriter);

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
        .with(memory)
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
