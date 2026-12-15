//! HTTP API (`/v1`). JSON, snake_case; errors are `{ "error": code, "message": text }`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, ETAG, IF_NONE_MATCH};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router, middleware};
use serde::{Deserialize, Deserializer, Serialize};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::{DefaultOnResponse, TraceLayer};
use tracing::{Level, debug_span};

use crate::engine::inpaint::{INPAINT_VERSION, Patch};
use crate::engine::mask::Mask;
use crate::engine::{PageResult, Region};
use crate::jobs::{
    CleanError, CleanRegionInput, CleanWait, ImageError, ImageOutput, ImageParts, ImageRenderWait,
    ImageRequest, ImageWait, Jobs, JobsError, PageIntent, PageWait, ProfileChange, RenderError,
    RenderSummary, RenderWait, Rendered, TranslatedWait,
};
use crate::lan;
use crate::lrr::{ApiKey, LrrError, normalize_base};
use crate::render::fonts::{self, FontStatus};
use crate::render::request::RenderRequest;
use crate::render::{ImageFormat, Part, RENDER_VERSION};
use crate::settings::{self, Settings};
use crate::translate::{TRANSLATE_VERSION, TranslateError};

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
    #[error("rendering needs inpainting, which is not enabled on this server")]
    RenderUnavailable,
    #[error("open the book with a render profile")]
    NoRenderProfile,
    #[error("translation failed: {0}")]
    TranslateFailed(String),
    #[error("the translation service is rate limiting requests")]
    TranslateRateLimited,
    #[error("font download failed: {0}")]
    FontUnavailable(String),
    #[error("unknown or evicted image, upload it again")]
    ImageNotFound,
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
            Self::RenderUnavailable => (StatusCode::NOT_FOUND, "render_unavailable"),
            Self::NoRenderProfile => (StatusCode::CONFLICT, "render_profile_missing"),
            Self::TranslateFailed(_) => (StatusCode::BAD_GATEWAY, "translate_failed"),
            Self::TranslateRateLimited => (StatusCode::TOO_MANY_REQUESTS, "translate_rate_limited"),
            Self::FontUnavailable(_) => (StatusCode::BAD_GATEWAY, "font_unavailable"),
            Self::ImageNotFound => (StatusCode::NOT_FOUND, "image_not_found"),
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
        if status.is_server_error() {
            tracing::error!(status = status.as_u16(), code, error = %self, "api error");
        }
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

impl From<RenderError> for ApiError {
    fn from(e: RenderError) -> Self {
        match e {
            RenderError::Unavailable => Self::RenderUnavailable,
            RenderError::NoProfile => Self::NoRenderProfile,
            RenderError::BadLang(l) => Self::BadRequest(format!("unsupported language {l:?}")),
            RenderError::FontUnavailable(name) => Self::FontUnavailable(name),
            RenderError::Clean(e) => e.into(),
            RenderError::Jobs(e) => e.into(),
            RenderError::Translate(TranslateError::RateLimited) => Self::TranslateRateLimited,
            RenderError::Translate(e) => Self::TranslateFailed(e.to_string()),
            RenderError::Encode => Self::Internal,
            RenderError::ImageNotFound => Self::ImageNotFound,
            RenderError::Image(e) => e.into(),
            RenderError::Paused => Self::Paused,
        }
    }
}

/// Builds the router; the LAN guard follows the live `allow_public` setting.
pub fn router(state: AppState) -> Router {
    let trace = TraceLayer::new_for_http()
        // Method and path only: query strings are never logged.
        .make_span_with(|req: &axum::http::Request<_>| {
            debug_span!("http", method = %req.method(), path = %req.uri().path())
        })
        .on_response(DefaultOnResponse::new().level(Level::DEBUG));
    let ocr_routes = Router::new()
        .route("/", get(landing))
        .route("/v1/health", get(health))
        .route("/v1/books", post(open_book))
        .route("/v1/books/{job_id}/pages/{index}", get(get_page))
        .route(
            "/v1/books/{job_id}/pages/{index}/clean",
            get(get_clean).post(post_clean),
        )
        .route(
            "/v1/books/{job_id}/pages/{index}/rendered",
            get(get_rendered),
        )
        .route(
            "/v1/books/{job_id}/pages/{index}/translated",
            get(get_translated),
        )
        .route("/v1/fonts", get(list_fonts))
        .route("/v1/books/{job_id}/pages", get(pages_since))
        .route("/v1/ocr/image", post(ocr_image))
        .route("/v1/images/translate", post(translate_image))
        .route(
            "/v1/images/{image_id}/translated",
            get(get_image_translated),
        )
        .route("/v1/images/{image_id}/rendered", get(get_image_rendered))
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
    /// Server-side rendering of translated pages is available (it needs inpainting).
    render: bool,
    render_version: u32,
    typesetter_version: u32,
    /// Pages the server renders ahead of the reader (0 = off).
    render_ahead: usize,
    /// `POST /v1/images/translate` is available (the engine is loaded); its rendered parts
    /// still need `render`.
    image_translate: bool,
    translate_version: u32,
}

async fn landing(State(state): State<AppState>) -> Html<String> {
    let version = env!("CARGO_PKG_VERSION");
    let device = state.jobs.device();
    let status = if state.jobs.is_paused() {
        "Paused"
    } else {
        "Running"
    };
    let settings_note = if state.settings.settings_allow_remote() {
        "<p><a class=\"btn\" href=\"/settings\">Open Settings</a></p>"
    } else {
        "<p><a class=\"btn\" href=\"/settings\">Open Settings</a></p>\
         <p class=\"hint\">Settings are local-only by default. To open them from another device, enable <code>settings_allow_remote</code> on the server.</p>"
    };
    Html(format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <meta name=\"color-scheme\" content=\"dark light\">\
         <title>Fukidashi Server</title>\
         <style>\
         body{{font-family:system-ui,-apple-system,sans-serif;max-width:34rem;margin:4rem auto;padding:0 1.25rem;line-height:1.5}}\
         h1{{margin:0 0 .25rem}} .meta{{opacity:.75;margin:0 0 1.5rem}}\
         .btn{{display:inline-block;padding:.55rem 1rem;border-radius:8px;background:#2563eb;color:#fff;text-decoration:none;font-weight:600}}\
         .hint{{opacity:.75;font-size:.9rem}} code{{padding:.15em .35em;border-radius:4px;background:rgba(127,127,127,.15)}}\
         .links{{margin-top:1.5rem;font-size:.9rem}}\
         </style></head><body>\
         <h1>Fukidashi Server</h1>\
         <p class=\"meta\">v{version} · {status} · {device}</p>\
         {settings_note}\
         <p class=\"links\"><a href=\"/v1/health\">API Health (<code>/v1/health</code>)</a></p>\
         </body></html>"
    ))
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
        render: state.jobs.inpaint_enabled(),
        render_version: RENDER_VERSION,
        typesetter_version: state.jobs.typesetter_version(),
        render_ahead: state.jobs.render_ahead(),
        image_translate: true,
        translate_version: TRANSLATE_VERSION,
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
    /// Absent keeps the job's profile, an object replaces it, `null` clears it.
    #[serde(default, deserialize_with = "present")]
    render: Option<Option<RenderRequest>>,
}

/// Tells an absent field (`None`) from an explicit `null` (`Some(None)`).
fn present<'de, D, T>(d: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(d).map(Some)
}

#[derive(Serialize)]
struct OpenBookResponse {
    job_id: String,
    pages: usize,
    ocr_version: u32,
    done: usize,
    /// The render profile of the book now (never secrets); absent when it has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    render: Option<RenderSummary>,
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
    let profile = match body.render {
        None => ProfileChange::Keep,
        Some(None) => ProfileChange::Clear,
        Some(Some(request)) => ProfileChange::Set(
            state
                .settings
                .render_profile(request, state.jobs.translate_client())?,
        ),
    };
    let info = state
        .jobs
        .open_book(&base, id, body.page, key, profile)
        .await?;
    Ok(Json(OpenBookResponse {
        job_id: info.job_id,
        pages: info.pages,
        ocr_version: state.jobs.ocr_version(),
        done: info.done,
        render: info.render,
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
    /// Target language of `.../rendered` and `.../translated`, instead of the profile's.
    lang: Option<String>,
    /// Image format of `.../rendered`: `jpeg` (default), `webp` (lossless) or `png`.
    format: Option<String>,
    /// `1` or `true`: image translation also answers with clean patches.
    clean: Option<String>,
    /// `1` or `true`: image translation also answers with per-region crops of the render.
    rendered: Option<String>,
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

    fn image_parts(&self) -> ImageParts {
        let on = |v: &Option<String>| matches!(v.as_deref(), Some("1" | "true"));
        ImageParts {
            clean: on(&self.clean),
            rendered: on(&self.rendered),
        }
    }
}

#[derive(Serialize)]
struct PendingPageResponse {
    status: &'static str,
    position: usize,
}

fn pending(position: usize) -> Response {
    (
        StatusCode::ACCEPTED,
        Json(PendingPageResponse {
            status: "pending",
            position,
        }),
    )
        .into_response()
}

/// A page plus its translated texts, when the server already has them.
#[derive(Serialize)]
struct PageWithTranslation<'a> {
    #[serde(flatten)]
    page: &'a PageResult,
    /// Region id to translated text.
    translated: BTreeMap<String, String>,
    /// Region id to the pieces of a joined bubble, one per lobe.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    translated_parts: BTreeMap<String, Vec<Part>>,
    translated_lang: String,
}

async fn get_page(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
) -> Result<Response, ApiError> {
    let page = state.jobs.page(&job_id, index, q.wait(), q.intent());
    Ok(match page.await? {
        PageWait::Ready(result) => {
            // Only what is stored: asking for a page never starts a translation.
            match state
                .jobs
                .cached_translation(&job_id, index, q.lang.as_deref(), &result)
                .await
            {
                Some(t) => Json(PageWithTranslation {
                    page: &result,
                    translated: t
                        .texts
                        .into_iter()
                        .map(|(id, text)| (id.to_string(), text))
                        .collect(),
                    translated_parts: id_keys(t.parts),
                    translated_lang: t.lang,
                })
                .into_response(),
                None => Json(result).into_response(),
            }
        }
        PageWait::Pending { position } => pending(position),
    })
}

fn image_format(q: &WaitQuery) -> Result<ImageFormat, ApiError> {
    q.format
        .as_deref()
        .map_or(Ok(ImageFormat::default()), str::parse)
        .map_err(|e: crate::render::ImageFormatError| ApiError::BadRequest(e.to_string()))
}

async fn get_rendered(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let format = image_format(&q)?;
    let wait = state
        .jobs
        .rendered(
            &job_id,
            index,
            q.wait(),
            q.intent(),
            q.lang.as_deref(),
            format,
        )
        .await?;
    match wait {
        RenderWait::Ready(image) => Ok(image_response(&image, &headers)),
        RenderWait::Pending { position } => Ok(pending(position)),
    }
}

/// A rendered image with its `ETag`; 304 when the client already has it.
fn image_response(image: &Rendered, headers: &HeaderMap) -> Response {
    let etag = format!("\"{}\"", image.key);
    let mut out_headers = HeaderMap::new();
    out_headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    out_headers.insert(
        "x-fukidashi-render-version",
        HeaderValue::from(RENDER_VERSION),
    );
    if let Ok(v) = HeaderValue::from_str(&etag) {
        out_headers.insert(ETAG, v);
    }
    let unchanged = headers
        .get(IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.trim() == "*"
                || v.split(',')
                    .any(|t| t.trim().trim_start_matches("W/") == etag)
        });
    if unchanged {
        return (StatusCode::NOT_MODIFIED, out_headers).into_response();
    }
    out_headers.insert(CONTENT_TYPE, HeaderValue::from_static(image.content_type));
    (StatusCode::OK, out_headers, image.bytes.as_ref().clone()).into_response()
}

#[derive(Serialize)]
struct TranslatedResponse {
    index: usize,
    lang: String,
    engine: &'static str,
    /// Region id to translated text.
    texts: BTreeMap<String, String>,
    /// Region id to the pieces of a joined bubble, one per lobe.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    parts: BTreeMap<String, Vec<Part>>,
    /// Some regions that have text are missing.
    partial: bool,
}

/// Region ids as JSON object keys.
fn id_keys(parts: BTreeMap<usize, Vec<Part>>) -> BTreeMap<String, Vec<Part>> {
    parts
        .into_iter()
        .map(|(id, p)| (id.to_string(), p))
        .collect()
}

async fn get_translated(
    State(state): State<AppState>,
    Path((job_id, index)): Path<(String, usize)>,
    Query(q): Query<WaitQuery>,
) -> Result<Response, ApiError> {
    let wait = state
        .jobs
        .translated(&job_id, index, q.wait(), q.intent(), q.lang.as_deref())
        .await?;
    Ok(match wait {
        TranslatedWait::Ready(t) => Json(TranslatedResponse {
            index,
            lang: t.lang,
            engine: t.engine,
            texts: t
                .texts
                .into_iter()
                .map(|(id, text)| (id.to_string(), text))
                .collect(),
            parts: id_keys(t.parts),
            partial: t.partial,
        })
        .into_response(),
        TranslatedWait::Pending { position } => pending(position),
    })
}

#[derive(Serialize)]
struct FontEntry {
    name: &'static str,
    family: &'static str,
    scripts: &'static [&'static str],
    bundled: bool,
    /// Bundled fonts always; the others once their first use finished the download.
    downloaded: bool,
    size_bytes: u64,
}

async fn list_fonts(State(state): State<AppState>) -> Json<Vec<FontEntry>> {
    Json(
        fonts::FONTS
            .iter()
            .map(|f| FontEntry {
                name: f.name,
                family: f.family,
                scripts: f.scripts,
                bundled: f.is_bundled(),
                downloaded: f.is_bundled()
                    || state
                        .jobs
                        .font_store()
                        .is_some_and(|s| s.status(f.name) == FontStatus::Ready),
                size_bytes: f.size_bytes(),
            })
            .collect(),
    )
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

/// A region as in a page result, plus its translation (`null` when it has none).
#[derive(Serialize)]
struct TranslatedRegion<'a> {
    #[serde(flatten)]
    region: &'a Region,
    translated: Option<&'a str>,
    /// One piece per lobe of a joined bubble.
    #[serde(skip_serializing_if = "Option::is_none")]
    parts: Option<&'a [Part]>,
}

#[derive(Serialize)]
struct ImageTranslateResponse<'a> {
    image_id: &'a str,
    w: u32,
    h: u32,
    lang: &'a str,
    engine: &'static str,
    /// Some regions that have text are missing a translation.
    partial: bool,
    regions: Vec<TranslatedRegion<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patches: Option<&'a [Patch]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rendered: Option<&'a [Patch]>,
}

fn image_response_json(out: &ImageOutput) -> Response {
    Json(ImageTranslateResponse {
        image_id: &out.image_id,
        w: out.page.w,
        h: out.page.h,
        lang: &out.lang,
        engine: out.engine,
        partial: out.partial,
        regions: out
            .page
            .regions
            .iter()
            .map(|region| TranslatedRegion {
                region,
                translated: out.texts.get(&region.id).map(String::as_str),
                parts: out.parts.get(&region.id).map(Vec::as_slice),
            })
            .collect(),
        patches: out.patches.as_deref(),
        rendered: out.rendered.as_deref(),
    })
    .into_response()
}

#[derive(Serialize)]
struct PendingImageResponse {
    status: &'static str,
    image_id: String,
    position: usize,
}

fn image_wait_response(wait: ImageWait) -> Response {
    match wait {
        ImageWait::Ready(out) => image_response_json(&out),
        ImageWait::Pending { image_id } => (
            StatusCode::ACCEPTED,
            Json(PendingImageResponse {
                status: "pending",
                image_id,
                position: 0,
            }),
        )
            .into_response(),
    }
}

/// `POST /v1/images/translate`: multipart `image`, optional `render` (JSON) and `context`.
async fn translate_image(
    State(state): State<AppState>,
    Query(q): Query<WaitQuery>,
    mut form: Multipart,
) -> Result<Response, ApiError> {
    let bad = |e: axum::extract::multipart::MultipartError| ApiError::BadRequest(e.to_string());
    let (mut image, mut render, mut context) = (None, None, None);
    while let Some(field) = form.next_field().await.map_err(bad)? {
        match field.name() {
            Some("image") => image = Some(field.bytes().await.map_err(bad)?),
            Some("render") => render = Some(field.text().await.map_err(bad)?),
            Some("context") => context = Some(field.text().await.map_err(bad)?),
            _ => {}
        }
    }
    let image =
        image.ok_or_else(|| ApiError::BadRequest("multipart field `image` is missing".into()))?;
    let request: RenderRequest = match render.as_deref().map(str::trim) {
        None | Some("") => serde_json::from_str("{}").map_err(|_| ApiError::Internal)?,
        Some(json) => {
            serde_json::from_str(json).map_err(|e| ApiError::BadRequest(format!("render: {e}")))?
        }
    };
    let profile = state
        .settings
        .render_profile(request, state.jobs.translate_client())?;
    let wait = state
        .jobs
        .translate_image(
            ImageRequest {
                bytes: image.to_vec(),
                profile,
                context,
                force: q.force(),
            },
            q.image_parts(),
            q.wait(),
        )
        .await?;
    Ok(image_wait_response(wait))
}

async fn get_image_translated(
    State(state): State<AppState>,
    Path(image_id): Path<String>,
    Query(q): Query<WaitQuery>,
) -> Result<Response, ApiError> {
    let wait = state
        .jobs
        .translated_image(&image_id, q.image_parts(), q.wait())
        .await?;
    Ok(image_wait_response(wait))
}

async fn get_image_rendered(
    State(state): State<AppState>,
    Path(image_id): Path<String>,
    Query(q): Query<WaitQuery>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let format = image_format(&q)?;
    Ok(
        match state
            .jobs
            .rendered_image(&image_id, format, q.wait())
            .await?
        {
            ImageRenderWait::Ready(image) => image_response(&image, &headers),
            ImageRenderWait::Pending => (
                StatusCode::ACCEPTED,
                Json(PendingImageResponse {
                    status: "pending",
                    image_id,
                    position: 0,
                }),
            )
                .into_response(),
        },
    )
}
