//! `fukidashi-server`: manga OCR server.

use anyhow::Result;
use clap::Parser;
use fukidashi_server::app::{self, Cli, Command};
use fukidashi_server::logging;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let command = cli.command.unwrap_or(Command::Serve);
    // Held until exit so the log file is flushed.
    let _log = logging::init(matches!(command, Command::Tray));
    app::run(cli.options, command).await
}
