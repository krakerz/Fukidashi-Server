//! `fukidashi-tray`: `fukidashi-server tray` as a GUI-subsystem program, so Windows opens no console.

#![cfg_attr(windows, windows_subsystem = "windows")]

use anyhow::Result;
use clap::Parser;
use fukidashi_server::app::{self, Command, TrayCli};
use fukidashi_server::logging;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = TrayCli::parse();
    // Held until exit so the log file is flushed.
    let _log = logging::init(true);
    if let Err(e) = app::run(cli.options, Command::Tray).await {
        tracing::error!(error = %format!("{e:#}"), "startup failed");
        drop(_log);
        return Err(e);
    }
    Ok(())
}
