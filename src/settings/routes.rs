use std::sync::Arc;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Query, State};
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
        .route("/v1/settings/restart", post(restart))
        .route("/v1/settings/update", get(get_update).post(post_update))
        .route("/v1/settings/logs", get(get_logs))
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

#[derive(Debug, Deserialize)]
struct LogsQuery {
    after: Option<u64>,
}

#[derive(Debug, Serialize)]
struct LogsResponse {
    next_seq: u64,
    lines: Vec<crate::logging::LogEntry>,
}

async fn get_logs(Query(q): Query<LogsQuery>) -> Json<LogsResponse> {
    let (next_seq, lines) = crate::logging::recent_logs(q.after);
    Json(LogsResponse { next_seq, lines })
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
    state.jobs.clear_memory_cache();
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateActionBody {
    action: UpdateAction,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UpdateAction {
    Check,
    Install,
    Restart,
}

async fn get_update(State(state): State<AppState>) -> Json<crate::update::UpdateView> {
    Json(state.settings.updater().view())
}

async fn post_update(
    State(state): State<AppState>,
    body: Result<Json<UpdateActionBody>, JsonRejection>,
) -> Result<Json<crate::update::UpdateView>, ApiError> {
    let Json(body) = body.map_err(|r| ApiError::BadRequest(r.body_text()))?;
    let updater = Arc::clone(state.settings.updater());
    match body.action {
        UpdateAction::Check => {
            if let Err(e) = updater.check(false).await {
                warn!(error = %format!("{e:#}"), "update check failed");
            }
        }
        UpdateAction::Install => {
            updater.trigger_install();
        }
        UpdateAction::Restart => {
            updater
                .relaunch()
                .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
        }
    }
    Ok(Json(updater.view()))
}

#[derive(Debug, Serialize)]
struct RestartResponse {
    restarting: bool,
}

async fn restart(State(state): State<AppState>) -> Result<Json<RestartResponse>, ApiError> {
    state
        .settings
        .updater()
        .restart()
        .map_err(|e| ApiError::BadRequest(format!("{e:#}")))?;
    Ok(Json(RestartResponse { restarting: true }))
}
