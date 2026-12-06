//! HTTP API (`/v1`). JSON, snake_case; errors are `{ "error": code, "message": text }`.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router, middleware};
use serde::{Deserialize, Serialize};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::{DefaultOnResponse, TraceLayer};
use tracing::{Level, info_span};

use crate::engine::PageResult;
use crate::engine::inpaint::{INPAINT_VERSION, Patch};
use crate::engine::mask::Mask;
use crate::jobs::{
    CleanError, CleanRegionInput, CleanWait, ImageError, Jobs, JobsError, PageIntent, PageWait,
};
use crate::lan;
use crate::lrr::{ApiKey, LrrError, normalize_base};
use crate::settings::{self, Settings};

/// Largest accepted request body (uploads).
const MAX_BODY: usize = 25 * 1024 * 1024;
/// Longest long-poll.
const MAX_WAIT: f64 = 30.0;

/// Shared handler state.
#[derive(Clone)]
pub struct AppState {
    pub jobs: Arc<Jobs>,
    pub settings: Arc<Settings>,
}

/// An error answered as JSON with an HTTP status.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    #[error("LANraragi has no such archive")]
    ArchiveNotFound,
    #[error("unknown or expired job, open the book again")]
    JobNotFound,
    #[error("LANraragi unreachable: {0}")]
    LrrUnreachable(String),
    #[error("LANraragi rejected the API key")]
    LrrUnauthorized,
    #[error("unsupported image")]
    UnsupportedImage,
    #[error("internal error")]
    Internal,
    #[error("peer is outside the local network")]
    Forbidden,
    #[error("this LANraragi server is not in the allowed list")]
    LrrNotAllowed,
    #[error("OCR is paused on the server")]
    Paused,
    #[error("settings are only available on this computer")]
    NotLocal,
    #[error("{0}")]
    ConfigFile(String),
    #[error("inpainting is not enabled on this server")]
    InpaintDisabled,
}

impl ApiError {
    fn parts(&self) -> (StatusCode, &'static str) {
        match self {
            Self::BadRequest(_) => (StatusCode::BAD_REQUEST, "bad_request"),
            Self::ArchiveNotFound => (StatusCode::NOT_FOUND, "archive_not_found"),
            Self::JobNotFound => (StatusCode::NOT_FOUND, "job_not_found"),
            Self::LrrUnreachable(_) => (StatusCode::BAD_GATEWAY, "lrr_unreachable"),
            Self::LrrUnauthorized => (StatusCode::UNAUTHORIZED, "lrr_unauthorized"),
            Self::UnsupportedImage => (StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_image"),
            Self::Internal => (StatusCode::INTERNAL_SERVER_ERROR, "internal"),
            Self::Forbidden => (StatusCode::FORBIDDEN, "forbidden"),
            Self::LrrNotAllowed => (StatusCode::FORBIDDEN, "lrr_not_allowed"),
            Self::Paused => (StatusCode::SERVICE_UNAVAILABLE, "paused"),
            Self::NotLocal => (StatusCode::FORBIDDEN, "not_local"),
            Self::ConfigFile(_) => (StatusCode::INTERNAL_SERVER_ERROR, "config_file"),
            Self::InpaintDisabled => (StatusCode::NOT_FOUND, "inpaint_disabled"),
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: &'static str,
    message: String,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code) = self.parts();
        let body = ErrorBody {
            error: code,
            message: self.to_string(),
        };
        (status, Json(body)).into_response()
    }
}

impl From<LrrError> for ApiError {
    fn from(e: LrrError) -> Self {
        match e {
            LrrError::ArchiveNotFound => Self::ArchiveNotFound,
            LrrError::Unauthorized => Self::LrrUnauthorized,
            LrrError::Unreachable(m) => Self::LrrUnreachable(m),
        }
    }
}

impl From<JobsError> for ApiError {
    fn from(e: JobsError) -> Self {
        match e {
            JobsError::JobNotFound => Self::JobNotFound,
            JobsError::BadIndex => Self::BadRequest("page index out of range".into()),
        }
    }
}

impl From<ImageError> for ApiError {
    fn from(e: ImageError) -> Self {
        match e {
            ImageError::Unsupported => Self::UnsupportedImage,
            ImageError::Inference => Self::Internal,
        }
    }
}

impl From<CleanError> for ApiError {
    fn from(e: CleanError) -> Self {
        match e {
            CleanError::Disabled => Self::InpaintDisabled,
            CleanError::Jobs(e) => e.into(),
            CleanError::Download(e) => e.into(),
            CleanError::Unsupported => Self::UnsupportedImage,
            CleanError::Inference => Self::Internal,
        }
    }
}

/// Builds the router; the LAN guard follows the live `allow_public` setting.
pub fn router(state: AppState) -> Router {
    let trace = TraceLayer::new_for_http()
        // Method and path only: query strings are never logged.
        .make_span_with(|req: &axum::http::Request<_>| {
            info_span!("http", method = %req.method(), path = %req.uri().path())
        })
        .on_response(DefaultOnResponse::new().level(Level::INFO));
    let ocr_routes = Router::new()
        .route("/v1/health", get(health))
        .route("/v1/books", post(open_book))
        .route("/v1/books/{job_id}/pages/{index}", get(get_page))
        .route(
            "/v1/books/{job_id}/pages/{index}/clean",
            get(get_clean).post(post_clean),
        )
        .route("/v1/books/{job_id}/pages", get(pages_since))
        .route("/v1/ocr/image", post(ocr_image))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state.settings),
            lan::guard,
        ));
    ocr_routes
        .merge(settings::routes(Arc::clone(&state.settings)))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(RequestBodyLimitLayer::new(MAX_BODY))
        .layer(trace)
        .with_state(state)
}

#[derive(Serialize)]
struct HealthResponse {
    name: &'static str,
    version: &'static str,
    ocr_version: u32,
    device: String,
    queue: usize,
    paused: bool,
    inpaint: bool,
    /// Bumped whenever `/clean` patches change for the same page; clients key patch caches on it.
    inpaint_version: u32,
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        name: "fukidashi-server",
        version: env!("CARGO_PKG_VERSION"),
        ocr_version: state.jobs.ocr_version(),
        device: state.jobs.device().to_owned(),
        queue: state.jobs.queue(),
        paused: state.jobs.is_paused(),
        inpaint: state.jobs.inpaint_enabled(),
        inpaint_version: INPAINT_VERSION,
    })
}

#[derive(Debug, Deserialize)]
struct OpenBook {
    lrr_url: String,
    archive_id: String,
    #[serde(default)]
    page: usize,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Serialize)]
struct OpenBookResponse {
    job_id: String,
    pages: usize,
    ocr_version: u32,
    done: usize,
}

async fn open_book(
    State(state): State<AppState>,
    Json(body): Json<OpenBook>,
) -> Result<Json<OpenBookResponse>, ApiError> {
    let base =
        normalize_base(&body.lrr_url).map_err(|e| ApiError::BadRequest(format!("lrr_url: {e}")))?;
    if !state.settings.lrr_allowed(&base) {
        return Err(ApiError::LrrNotAllowed);
    }
    let id = body.archive_id.trim();
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ApiError::BadRequest("archive_id is not a valid id".into()));
    }
    let key = body.api_key.as_deref().and_then(ApiKey::new);
    let info = state.jobs.open_book(&base, id, body.page, key).await?;
    Ok(Json(OpenBookResponse {
        job_id: info.job_id,
        pages: info.pages,
        ocr_version: state.jobs.ocr_version(),
        done: info.done,
    }))
}

#[derive(Debug, Deserialize)]
struct WaitQuery {
    wait: Option<f64>,
    since: Option<u64>,
    /// `1` or `true`: a speculative page request, see [`PageIntent::Prefetch`].
    prefetch: Option<String>,
    /// `1` or `true`: bypass flat-light bubble skip on `GET .../clean`.
    force: Option<String>,
}

impl WaitQuery {
    /// `wait` in seconds, clamped to 0..=30.
    fn wait(&self) -> Duration {
        let secs = self.wait.filter(|w| w.is_finite()).unwrap_or(0.0);
        Duration::from_secs_f64(secs.clamp(0.0, MAX_WAIT))
    }

    fn intent(&self) -> PageIntent {
        match self.prefetch.as_deref() {
            Some("1" | "true") => PageIntent::Prefetch,
            _ => PageIntent::Focus,
        }
    }

    fn force(&self) -> bool {
        matches!(self.force.as_deref(), Some("1" | "true"))
    }
}

#[derive(Serialize)]
struct PendingPageResponse {
    status: &'static str,
    position: usize,
}

async fn get_page(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
) -> Result<Response, ApiError> {
    let page = state.jobs.page(&job_id, index, q.wait(), q.intent());
    Ok(match page.await? {
        PageWait::Ready(result) => Json(result).into_response(),
        PageWait::Pending { position } => (
            StatusCode::ACCEPTED,
            Json(PendingPageResponse {
                status: "pending",
                position,
            }),
        )
            .into_response(),
    })
}

#[derive(Serialize)]
struct CleanResponse {
    index: usize,
    inpaint_version: u32,
    patches: Vec<Patch>,
}

#[derive(Deserialize)]
struct CleanRequest {
    regions: Vec<CleanRegionRequest>,
}

#[derive(Deserialize)]
struct CleanRegionRequest {
    id: usize,
    #[serde(rename = "box")]
    bbox: Option<[i32; 4]>,
    mask: Option<Mask>,
    #[serde(default)]
    force: bool,
}

async fn get_clean(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
) -> Result<Response, ApiError> {
    clean_response(
        index,
        state
            .jobs
            .clean(&job_id, index, q.wait(), q.intent(), q.force())
            .await?,
    )
}

async fn post_clean(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
    Json(req): Json<CleanRequest>,
) -> Result<Response, ApiError> {
    let inputs = req
        .regions
        .into_iter()
        .map(|r| CleanRegionInput {
            id: r.id,
            bbox: r.bbox,
            mask: r.mask,
            force: r.force,
        })
        .collect();
    clean_response(
        index,
        state
            .jobs
            .clean_custom(&job_id, index, q.wait(), q.intent(), inputs)
            .await?,
    )
}

fn clean_response(index: usize, wait: CleanWait) -> Result<Response, ApiError> {
    Ok(match wait {
        CleanWait::Ready(patches) => Json(CleanResponse {
            index,
            inpaint_version: INPAINT_VERSION,
            patches,
        })
        .into_response(),
        CleanWait::Pending { position } => (
            StatusCode::ACCEPTED,
            Json(PendingPageResponse {
                status: "pending",
                position,
            }),
        )
            .into_response(),
    })
}

#[derive(Serialize)]
struct PagesSinceResponse {
    seq: u64,
    done: usize,
    total: usize,
    pages: Vec<Arc<PageResult>>,
}

async fn pages_since(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Query(q): Query<WaitQuery>,
) -> Result<Json<PagesSinceResponse>, ApiError> {
    let batch = state
        .jobs
        .pages_since(&job_id, q.since.unwrap_or(0), q.wait())
        .await?;
    Ok(Json(PagesSinceResponse {
        seq: batch.seq,
        done: batch.done,
        total: batch.total,
        pages: batch.pages,
    }))
}

async fn ocr_image(
    State(state): State<AppState>,
    mut form: Multipart,
) -> Result<Response, ApiError> {
    if state.jobs.is_paused() {
        return Err(ApiError::Paused);
    }
    let bad = |e: axum::extract::multipart::MultipartError| ApiError::BadRequest(e.to_string());
    while let Some(field) = form.next_field().await.map_err(bad)? {
        if field.name() == Some("image") {
            let bytes = field.bytes().await.map_err(bad)?;
            let result = state.jobs.recognize_image(bytes.to_vec()).await?;
            return Ok(Json(result).into_response());
        }
    }
    Err(ApiError::BadRequest(
        "multipart field `image` is missing".into(),
    ))
}
