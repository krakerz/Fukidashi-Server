//! `fukidashi-server`: a manga OCR server.

pub mod api;
pub mod app;
#[cfg(feature = "tray")]
pub mod autostart;
pub mod cache;
pub mod config;
pub mod engine;
pub mod fs_util;
pub mod jobs;
pub mod lan;
pub mod layout;
pub mod logging;
pub mod lrr;
pub mod models;
pub mod render;
pub mod settings;
pub mod translate;
#[cfg(feature = "tray")]
pub mod tray;
pub mod update;
