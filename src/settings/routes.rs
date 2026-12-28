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
        .route("/v1/settings/models", get(get_models).post(post_models))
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

#[derive(Debug, Deserialize)]
struct ModelsQuery {
    base_url: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelsRequest {
    base_url: Option<String>,
    api_key: Option<String>,
    fallback_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct TranslateModelItem {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<String>,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    models: Vec<TranslateModelItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawModelsPayload {
    #[serde(default)]
    data: Vec<RawModelEntry>,
}

#[derive(Debug, Deserialize)]
struct RawModelEntry {
    id: String,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    state: Option<String>,
}

fn is_excluded_model(id: &str, kind: Option<&str>) -> bool {
    if kind.is_some_and(|k| {
        k.eq_ignore_ascii_case("embeddings") || k.eq_ignore_ascii_case("embedding")
    }) {
        return true;
    }
    if id.contains("@?") {
        return true;
    }
    let lower = id.to_ascii_lowercase();
    if lower.contains("embed") {
        return true;
    }
    lower
        .split(['-', '_', '/', '.', '@'])
        .any(|part| part == "mtp")
}

fn filter_models_payload(payload: RawModelsPayload) -> Vec<TranslateModelItem> {
    let mut out: Vec<TranslateModelItem> = payload
        .data
        .into_iter()
        .filter(|m| !m.id.trim().is_empty() && !is_excluded_model(&m.id, m.kind.as_deref()))
        .map(|m| TranslateModelItem {
            id: m.id,
            state: m.state,
        })
        .collect();
    // Loaded models first, preserving server order within each group.
    out.sort_by_key(|m| usize::from(m.state.as_deref() != Some("loaded")));
    out
}

async fn fetch_models_json(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
) -> Result<RawModelsPayload, String> {
    let mut req = client.get(url);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.map_err(|e| format!("{e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json::<RawModelsPayload>()
        .await
        .map_err(|e| format!("invalid JSON: {e}"))
}

fn same_origin(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

fn model_probe_urls(base_url: &str) -> Vec<String> {
    let trimmed = base_url.trim_end_matches('/');
    let host_root = match reqwest::Url::parse(trimmed) {
        Ok(parsed) => {
            let mut root = format!("{}://{}", parsed.scheme(), parsed.host_str().unwrap_or(""));
            if let Some(port) = parsed.port() {
                root.push(':');
                root.push_str(&port.to_string());
            }
            root
        }
        Err(_) => trimmed.strip_suffix("/v1").unwrap_or(trimmed).to_owned(),
    };
    let mut urls = Vec::with_capacity(3);
    for candidate in [
        format!("{host_root}/api/v0/models"),
        format!("{trimmed}/models"),
        format!("{host_root}/v1/models"),
    ] {
        if !urls.contains(&candidate) {
            urls.push(candidate);
        }
    }
    urls
}

fn resolve_models_api_key<'a>(
    defaults: &'a crate::render::request::TranslateDefaults,
    target_url: &reqwest::Url,
    req_api_key: Option<&'a str>,
    fallback_id: Option<&str>,
) -> Option<&'a str> {
    if let Some(key) = req_api_key.map(str::trim).filter(|k| !k.is_empty()) {
        return Some(key);
    }
    if let Some(id) = fallback_id.map(str::trim).filter(|s| !s.is_empty())
        && let Some(fb) = defaults.fallbacks.iter().find(|f| f.id == id)
    {
        let matches_host = reqwest::Url::parse(fb.openai_base_url.trim())
            .ok()
            .is_some_and(|cfg_url| same_origin(&cfg_url, target_url));
        if matches_host {
            return fb.openai_api_key.as_ref().map(|k| k.expose());
        }
        return None;
    }
    let same_host = reqwest::Url::parse(defaults.openai_base_url.trim())
        .ok()
        .is_some_and(|cfg_url| same_origin(&cfg_url, target_url));
    same_host
        .then(|| defaults.openai_api_key.as_ref().map(|k| k.expose()))
        .flatten()
}

async fn resolve_models(state: AppState, req: ModelsRequest) -> Json<ModelsResponse> {
    let defaults = state.settings.translate_defaults();
    let raw_base = req
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&defaults.openai_base_url);
    let trimmed = raw_base.trim_end_matches('/');
    if trimmed.is_empty() {
        return Json(ModelsResponse {
            models: Vec::new(),
            error: Some("openai_base_url is not set".into()),
        });
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return Json(ModelsResponse {
            models: Vec::new(),
            error: Some("invalid openai_base_url".into()),
        });
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return Json(ModelsResponse {
            models: Vec::new(),
            error: Some("openai_base_url must be http(s)".into()),
        });
    }
    let api_key = resolve_models_api_key(
        &defaults,
        &parsed,
        req.api_key.as_deref(),
        req.fallback_id.as_deref(),
    );
    let urls = model_probe_urls(trimmed);

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return Json(ModelsResponse {
                models: Vec::new(),
                error: Some(format!("HTTP client error: {e}")),
            });
        }
    };

    let mut last_error = None;
    for url in urls {
        match fetch_models_json(&client, &url, api_key).await {
            Ok(payload) => {
                return Json(ModelsResponse {
                    models: filter_models_payload(payload),
                    error: None,
                });
            }
            Err(e) => last_error = Some(e),
        }
    }
    Json(ModelsResponse {
        models: Vec::new(),
        error: last_error,
    })
}

async fn get_models(
    State(state): State<AppState>,
    Query(q): Query<ModelsQuery>,
) -> Json<ModelsResponse> {
    resolve_models(
        state,
        ModelsRequest {
            base_url: q.base_url,
            ..ModelsRequest::default()
        },
    )
    .await
}

async fn post_models(
    State(state): State<AppState>,
    body: Result<Json<ModelsRequest>, JsonRejection>,
) -> Json<ModelsResponse> {
    let req = match body {
        Ok(Json(req)) => req,
        Err(r) => {
            return Json(ModelsResponse {
                models: Vec::new(),
                error: Some(r.body_text()),
            });
        }
    };
    resolve_models(state, req).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_models_excludes_mtp_embeddings_and_unknown_quant() {
        let payload = RawModelsPayload {
            data: vec![
                RawModelEntry {
                    id: "translate-gemma-4-sub-e4b@?".into(),
                    kind: Some("llm".into()),
                    state: Some("not-loaded".into()),
                },
                RawModelEntry {
                    id: "qwen4-35b-a3b-uncensored-mtp".into(),
                    kind: Some("vlm".into()),
                    state: Some("not-loaded".into()),
                },
                RawModelEntry {
                    id: "text-embedding-nomic-embed-text-v2-moe".into(),
                    kind: Some("embeddings".into()),
                    state: Some("not-loaded".into()),
                },
                RawModelEntry {
                    id: "translate-gemma-4-sub-e4b@q4_k_xl".into(),
                    kind: Some("llm".into()),
                    state: Some("not-loaded".into()),
                },
                RawModelEntry {
                    id: "plamo-3-translate-8b".into(),
                    kind: Some("llm".into()),
                    state: Some("loaded".into()),
                },
            ],
        };
        let filtered = filter_models_payload(payload);
        assert_eq!(
            filtered,
            vec![
                TranslateModelItem {
                    id: "plamo-3-translate-8b".into(),
                    state: Some("loaded".into()),
                },
                TranslateModelItem {
                    id: "translate-gemma-4-sub-e4b@q4_k_xl".into(),
                    state: Some("not-loaded".into()),
                },
            ]
        );
    }

    #[test]
    fn model_probe_urls_preserve_custom_prefixes() {
        assert_eq!(
            model_probe_urls("http://localhost:1234/v1"),
            vec![
                "http://localhost:1234/api/v0/models",
                "http://localhost:1234/v1/models",
            ]
        );
        assert_eq!(
            model_probe_urls("https://generativelanguage.googleapis.com/v1beta/openai/"),
            vec![
                "https://generativelanguage.googleapis.com/api/v0/models",
                "https://generativelanguage.googleapis.com/v1beta/openai/models",
                "https://generativelanguage.googleapis.com/v1/models",
            ]
        );
        assert_eq!(
            model_probe_urls("http://localhost:1234"),
            vec![
                "http://localhost:1234/api/v0/models",
                "http://localhost:1234/models",
                "http://localhost:1234/v1/models",
            ]
        );
    }

    #[test]
    fn resolve_models_api_key_prefers_request_then_matching_host() {
        let defaults = crate::render::request::TranslateDefaults {
            backend: crate::translate::BackendKind::Openai,
            target: "en".into(),
            openai_base_url: "http://primary.local:1234/v1".into(),
            openai_model: "m1".into(),
            openai_prompt_style: None,
            openai_api_key: Some(crate::translate::Secret::new("sk-primary")),
            translate_ttl: 0,
            fallbacks: vec![crate::config::TranslateFallback {
                id: "fb-1".into(),
                priority: 1,
                backend: crate::translate::BackendKind::Openai,
                openai_base_url: "http://fb.local:8080/v1".into(),
                openai_model: "m2".into(),
                openai_prompt_style: None,
                openai_api_key: Some(crate::translate::Secret::new("sk-fb")),
                translate_ttl: 0,
            }],
            translate_fail_threshold: crate::config::DEFAULT_TRANSLATE_FAIL_THRESHOLD,
            translate_cooldown_minutes: crate::config::DEFAULT_TRANSLATE_COOLDOWN_MINUTES,
            health: Arc::new(crate::translate::TranslatorHealth::new()),
            allow_client_translator: true,
        };
        let fb_url = reqwest::Url::parse("http://fb.local:8080/v1").unwrap();
        let other_url = reqwest::Url::parse("http://evil.example/v1").unwrap();
        let primary_url = reqwest::Url::parse("http://primary.local:1234/v1").unwrap();

        assert_eq!(
            resolve_models_api_key(&defaults, &fb_url, Some(" sk-typed "), Some("fb-1")),
            Some("sk-typed")
        );
        assert_eq!(
            resolve_models_api_key(&defaults, &fb_url, None, Some("fb-1")),
            Some("sk-fb")
        );
        assert_eq!(
            resolve_models_api_key(&defaults, &other_url, None, Some("fb-1")),
            None
        );
        assert_eq!(
            resolve_models_api_key(&defaults, &primary_url, None, None),
            Some("sk-primary")
        );
        assert_eq!(
            resolve_models_api_key(&defaults, &other_url, None, None),
            None
        );
    }
}
