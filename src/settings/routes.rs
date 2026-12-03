use std::sync::Arc;

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::header;
use axum::middleware;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::task::spawn_blocking;
use tracing::{info, warn};

use super::guard::local_only;
use super::store::SettingsUpdate;
use super::{Settings, SettingsView};
use crate::api::{ApiError, AppState};

const CSP: &str = "default-src 'self'; frame-ancestors 'none'";

/// Page + `/v1/settings*` routes behind the loopback-only guard.
pub fn routes(settings: Arc<Settings>) -> Router<AppState> {
    Router::new()
        .route("/settings", get(index))
        .route("/settings/settings.js", get(script))
        .route("/settings/settings.css", get(style))
        .route("/settings/icon.svg", get(icon))
        .route("/v1/settings", get(get_settings).put(put_settings))
        .route("/v1/settings/clear-cache", post(clear_cache))
        .route("/v1/settings/pause", post(pause))
        .route_layer(middleware::from_fn_with_state(settings, local_only))
}

async fn index() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CONTENT_SECURITY_POLICY, CSP),
            (header::CACHE_CONTROL, "no-store"),
        ],
        include_str!("../../assets/settings/index.html"),
    )
}

async fn script() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        include_str!("../../assets/settings/settings.js"),
    )
}

async fn style() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("../../assets/settings/settings.css"),
    )
}

async fn icon() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "image/svg+xml")],
        include_str!("../../assets/icon.svg"),
    )
}

async fn current_view(state: &AppState) -> Result<Json<SettingsView>, ApiError> {
    let settings = Arc::clone(&state.settings);
    let (saved, file_error, cache_bytes) = spawn_blocking(move || {
        let (saved, file_error) = settings.read_saved();
        (saved, file_error, settings.cache.size_bytes())
    })
    .await
    .map_err(|_| ApiError::Internal)?;
    Ok(Json(state.settings.view(
        &state.jobs,
        saved.as_ref(),
        file_error,
        cache_bytes,
    )))
}

async fn get_settings(State(state): State<AppState>) -> Result<Json<SettingsView>, ApiError> {
    current_view(&state).await
}

async fn put_settings(
    State(state): State<AppState>,
    body: Result<Json<SettingsUpdate>, JsonRejection>,
) -> Result<Json<SettingsView>, ApiError> {
    let Json(update) = body.map_err(|r| ApiError::BadRequest(r.body_text()))?;
    Arc::clone(&state.settings).apply(update).await?;
    current_view(&state).await
}

#[derive(Debug, Serialize)]
struct ClearCacheResponse {
    freed_bytes: u64,
}

async fn clear_cache(State(state): State<AppState>) -> Result<Json<ClearCacheResponse>, ApiError> {
    let cache = Arc::clone(&state.settings.cache);
    let freed_bytes = spawn_blocking(move || cache.clear())
        .await
        .map_err(|_| ApiError::Internal)?
        .map_err(|e| {
            warn!(error = %e, "cannot clear the cache");
            ApiError::Internal
        })?;
    info!(freed_bytes, "cache cleared");
    Ok(Json(ClearCacheResponse { freed_bytes }))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PauseBody {
    paused: bool,
}

#[derive(Debug, Serialize)]
struct PauseResponse {
    paused: bool,
}

async fn pause(
    State(state): State<AppState>,
    body: Result<Json<PauseBody>, JsonRejection>,
) -> Result<Json<PauseResponse>, ApiError> {
    let Json(body) = body.map_err(|r| ApiError::BadRequest(r.body_text()))?;
    if body.paused {
        state.jobs.pause();
    } else {
        state.jobs.resume();
    }
    Ok(Json(PauseResponse {
        paused: state.jobs.is_paused(),
    }))
}
