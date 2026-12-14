//! HTTP API tests with a fake recogniser and a fake LANraragi server.

use std::io::Cursor;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::connect_info::MockConnectInfo;
use axum::extract::{Path, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, ETAG, IF_NONE_MATCH};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use fukidashi_server::api::{AppState, router};
use fukidashi_server::cache::Cache;
use fukidashi_server::config::{Config, Overrides};
use fukidashi_server::engine::inpaint::{CleanSpec, Inpainter, Patch};
use fukidashi_server::engine::mask::Mask;
use fukidashi_server::engine::{OCR_VERSION, PageRecognizer, PageResult, Region};
use fukidashi_server::jobs::{Jobs, JobsConfig};
use fukidashi_server::lrr::http_client;
use fukidashi_server::settings::Settings;
use http_body_util::BodyExt;
use image::{DynamicImage, ImageFormat, RgbImage};
use serde_json::{Value, json};
use tower::ServiceExt;

const PAGES: usize = 10;

/// Reads every page as one region whose text is the image width.
#[derive(Default)]
struct FakeEngine {
    widths: Mutex<Vec<u32>>,
}

impl PageRecognizer for FakeEngine {
    fn recognize(&self, img: &DynamicImage) -> anyhow::Result<PageResult> {
        self.widths.lock().unwrap().push(img.width());
        std::thread::sleep(Duration::from_millis(20));
        Ok(PageResult {
            index: 0,
            w: img.width(),
            h: img.height(),
            ocr_version: OCR_VERSION,
            tuning: None,
            ms: 1,
            regions: vec![Region {
                id: 1,
                bbox: [0, 0, 1, 1],
                vertical: true,
                text: format!("w{}", img.width()),
                conf: 1.0,
                lines: Vec::new(),
                mask: Some(Mask {
                    w: 2,
                    h: 1,
                    png: "iVBORw0KGgo=".into(),
                }),
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                lobes: Vec::new(),
                role: None,
                style: None,
                split: None,
                placement: None,
            }],
            error: None,
        })
    }

    fn ocr_version(&self) -> u32 {
        OCR_VERSION
    }

    fn device(&self) -> &str {
        "cpu"
    }
}

/// One patch per region; counts the pages it was asked to clean.
#[derive(Default)]
struct FakeInpainter {
    calls: Mutex<Vec<(u32, u32)>>,
}

impl Inpainter for FakeInpainter {
    fn clean(
        &self,
        page: &RgbImage,
        regions: &[Region],
        _extra_dilate: usize,
    ) -> anyhow::Result<Vec<Patch>> {
        self.calls.lock().unwrap().push(page.dimensions());
        std::thread::sleep(Duration::from_millis(50));
        Ok(regions
            .iter()
            .map(|r| Patch {
                id: r.id,
                bbox: r.bbox,
                png: "UE5H".into(),
            })
            .collect())
    }

    fn clean_specs(
        &self,
        page: &RgbImage,
        specs: &[CleanSpec],
        _extra_dilate: usize,
    ) -> anyhow::Result<Vec<Patch>> {
        self.calls.lock().unwrap().push(page.dimensions());
        Ok(specs
            .iter()
            .map(|s| Patch {
                id: s.id,
                bbox: s.patch_box,
                png: "UE5H".into(),
            })
            .collect())
    }
}

#[derive(Default)]
struct LrrLog {
    /// Authorization header of every request, in order.
    auth: Vec<Option<String>>,
}

type SharedLog = Arc<Mutex<LrrLog>>;

fn png(width: u32) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::new(width, 4))
        .write_to(&mut out, ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn note(log: &SharedLog, headers: &HeaderMap) {
    let value = headers
        .get(AUTHORIZATION)
        .map(|v| v.to_str().unwrap().to_owned());
    log.lock().unwrap().auth.push(value);
}

async fn lrr_files(
    State(log): State<SharedLog>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> axum::response::Response {
    note(&log, &headers);
    if id == "missing" {
        return StatusCode::NOT_FOUND.into_response();
    }
    let pages: Vec<String> = (0..PAGES).map(|i| format!("./img/{i}")).collect();
    Json(json!({ "pages": pages })).into_response()
}

async fn lrr_image(
    State(log): State<SharedLog>,
    headers: HeaderMap,
    Path(i): Path<u32>,
) -> impl IntoResponse {
    note(&log, &headers);
    ([(CONTENT_TYPE, "image/png")], png(10 + i))
}

/// Starts the fake LANraragi; returns its base URL.
async fn start_lrr() -> (String, SharedLog) {
    let log = SharedLog::default();
    let app = Router::new()
        .route("/api/archives/{id}/files", get(lrr_files))
        .route("/img/{i}", get(lrr_image))
        .with_state(Arc::clone(&log));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, log)
}

struct TestApp {
    app: Router,
    engine: Arc<FakeEngine>,
    _jobs: Arc<Jobs>,
    state: AppState,
    config_file: PathBuf,
    _dir: tempfile::TempDir,
}

fn test_app(peer: &str) -> TestApp {
    test_app_with(peer, None)
}

fn test_app_with(peer: &str, inpainter: Option<Arc<dyn Inpainter>>) -> TestApp {
    let dir = tempfile::tempdir().unwrap();
    let engine = Arc::new(FakeEngine::default());
    let cache = Arc::new(Cache::new(dir.path(), OCR_VERSION, 100));
    let jobs = Arc::new(Jobs::with_inpainter(
        Arc::clone(&engine) as Arc<dyn PageRecognizer>,
        inpainter,
        Arc::clone(&cache),
        JobsConfig {
            fetch_concurrency: 1,
            ..JobsConfig::default()
        },
        http_client().unwrap(),
    ));
    let config_file = dir.path().join("config.toml");
    let config = Config {
        cache_dir: dir.path().to_path_buf(),
        cache_max_mb: 100,
        ..Config::default()
    };
    let settings = Arc::new(Settings::new(
        &config,
        Some(config_file.clone()),
        Overrides::default(),
        cache,
    ));
    let state = AppState {
        jobs: Arc::clone(&jobs),
        settings,
    };
    let app = app_for(&state, peer);
    TestApp {
        app,
        engine,
        _jobs: jobs,
        state,
        config_file,
        _dir: dir,
    }
}

fn app_for(state: &AppState, peer: &str) -> Router {
    let peer: SocketAddr = peer.parse().unwrap();
    router(state.clone()).layer(MockConnectInfo(peer))
}

async fn send(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn get_json(app: &Router, uri: &str) -> (StatusCode, Value) {
    send(app, Request::get(uri).body(Body::empty()).unwrap()).await
}

async fn post_json(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    send(
        app,
        Request::post(uri)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

async fn open(app: &Router, lrr: &str, id: &str, page: usize, key: Value) -> (StatusCode, Value) {
    let body = json!({ "lrr_url": lrr, "archive_id": id, "page": page, "api_key": key });
    post_json(app, "/v1/books", body).await
}

#[tokio::test]
async fn open_book_then_wait_for_page() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (status, book) = open(&t.app, &lrr, "arc1", 3, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(book["pages"], PAGES);
    assert_eq!(book["ocr_version"], OCR_VERSION);
    let job = book["job_id"].as_str().unwrap();
    assert_eq!(job.len(), 16);

    let (status, page) = get_json(&t.app, &format!("/v1/books/{job}/pages/3?wait=10")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(page["index"], 3);
    assert_eq!(page["regions"][0]["text"], "w13");
    assert_eq!(page["regions"][0]["box"], json!([0, 0, 1, 1]));
    assert_eq!(
        page["regions"][0]["mask"],
        json!({"w": 2, "h": 1, "png": "iVBORw0KGgo="})
    );
    assert!(page["error"].is_null());

    let (status, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["name"], "fukidashi-server");
    assert_eq!(health["device"], "cpu");
}

#[tokio::test]
async fn clean_is_404_while_inpaint_is_disabled() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(health["inpaint"], false);
    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, body) = get_json(&t.app, &format!("/v1/books/{job}/pages/0/clean?wait=5")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "inpaint_disabled");
}

#[tokio::test]
async fn clean_returns_patches_computed_once() {
    let (lrr, _) = start_lrr().await;
    let fake = Arc::new(FakeInpainter::default());
    let t = test_app_with(
        "127.0.0.1:5000",
        Some(Arc::clone(&fake) as Arc<dyn Inpainter>),
    );
    let (_, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(health["inpaint"], true);
    assert!(health["inpaint_version"].as_u64().is_some_and(|v| v > 0));
    let (_, book) = open(&t.app, &lrr, "arc1", 2, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let uri = format!("/v1/books/{job}/pages/2/clean?wait=10");
    // Two concurrent requests for the same page share one computation.
    let ((s1, a), (s2, b)) = tokio::join!(get_json(&t.app, &uri), get_json(&t.app, &uri));
    assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK));
    assert_eq!(a, b);
    assert_eq!(a["index"], 2);
    assert_eq!(a["inpaint_version"], health["inpaint_version"]);
    assert_eq!(
        a["patches"],
        json!([{ "id": 1, "box": [0, 0, 1, 1], "png": "UE5H" }])
    );
    // A later request is served from the disk cache.
    let (_, c) = get_json(&t.app, &uri).await;
    assert_eq!(a, c);
    assert_eq!(fake.calls.lock().unwrap().as_slice(), [(12, 4)]);
}

#[tokio::test]
async fn clean_of_an_unread_page_is_pending_like_the_page_itself() {
    let (lrr, _) = start_lrr().await;
    let fake = Arc::new(FakeInpainter::default());
    let t = test_app_with("127.0.0.1:5000", Some(fake as Arc<dyn Inpainter>));
    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, body) = get_json(&t.app, &format!("/v1/books/{job}/pages/9/clean")).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(body["status"], "pending");
    assert!(body["position"].is_u64());
    let (status, _) = get_json(&t.app, &format!("/v1/books/{job}/pages/99/clean")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = get_json(&t.app, "/v1/books/nojob/pages/0/clean").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn clean_is_refused_outside_the_lan() {
    let t = test_app_with(
        "8.8.8.8:5000",
        Some(Arc::new(FakeInpainter::default()) as Arc<dyn Inpainter>),
    );
    let (status, _) = get_json(&t.app, "/v1/books/x/pages/0/clean").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn post_clean_uses_custom_boxes_and_skips_cache() {
    let (lrr, _) = start_lrr().await;
    let fake = Arc::new(FakeInpainter::default());
    let t = test_app_with(
        "127.0.0.1:5000",
        Some(Arc::clone(&fake) as Arc<dyn Inpainter>),
    );
    let (_, book) = open(&t.app, &lrr, "arc1", 2, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let uri = format!("/v1/books/{job}/pages/2/clean?wait=10");

    // Empty regions list skips downloading/inpainting altogether.
    let (s, empty) = post_json(&t.app, &uri, json!({ "regions": [] })).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(empty["patches"], json!([]));
    assert!(fake.calls.lock().unwrap().is_empty());

    // Custom box override returns a patch at the requested box without touching GET cache.
    let (s, custom) = post_json(
        &t.app,
        &uri,
        json!({ "regions": [{ "id": 1, "box": [2, 3, 10, 11], "force": true }] }),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        custom["patches"],
        json!([{ "id": 1, "box": [2, 3, 10, 11], "png": "UE5H" }])
    );
    assert_eq!(fake.calls.lock().unwrap().len(), 1);

    // GET .../clean?force=true also runs clean_specs without reading/writing GET cache.
    let (s, forced_get) = get_json(&t.app, &format!("{uri}&force=true")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        forced_get["patches"],
        json!([{ "id": 1, "box": [0, 0, 1, 1], "png": "UE5H" }])
    );
    assert_eq!(fake.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn opening_twice_reuses_the_job() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, a) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let (_, b) = open(&t.app, &format!("{lrr}/"), "arc1", 7, Value::Null).await;
    assert_eq!(a["job_id"], b["job_id"]);
}

#[tokio::test]
async fn pages_are_read_around_the_focus_page() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, book) = open(&t.app, &lrr, "arc1", 5, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    // Wait for the whole book through the batch endpoint.
    let mut seq = 0;
    let mut total = 0;
    while total < PAGES {
        let (status, batch) = get_json(
            &t.app,
            &format!("/v1/books/{job}/pages?since={seq}&wait=10"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let new_seq = batch["seq"].as_u64().unwrap();
        assert!(new_seq >= seq);
        total += batch["pages"].as_array().unwrap().len();
        seq = new_seq;
        assert_eq!(batch["total"], PAGES);
    }
    // Page 5 first, then two ahead and one back (the widths are 10 + index).
    let widths = t.engine.widths.lock().unwrap().clone();
    assert_eq!(widths[..4], [15, 16, 17, 14], "{widths:?}");
}

#[tokio::test]
async fn since_returns_increasing_seq() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (_, first) = get_json(&t.app, &format!("/v1/books/{job}/pages?since=0&wait=10")).await;
    let seq1 = first["seq"].as_u64().unwrap();
    assert!(seq1 >= 1);
    let (_, second) = get_json(
        &t.app,
        &format!("/v1/books/{job}/pages?since={seq1}&wait=10"),
    )
    .await;
    assert!(second["seq"].as_u64().unwrap() > seq1);
}

#[tokio::test]
async fn unknown_archive_and_job_are_404() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (status, body) = open(&t.app, &lrr, "missing", 0, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "archive_not_found");
    let (status, body) = get_json(&t.app, "/v1/books/deadbeefdeadbeef/pages/0").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "job_not_found");
}

#[tokio::test]
async fn bad_requests_and_unreachable_lrr() {
    let t = test_app("127.0.0.1:5000");
    let (status, body) = open(&t.app, "not a url", "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "bad_request");
    // A closed port: nothing listens there.
    let (status, body) = open(&t.app, "http://127.0.0.1:9", "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(body["error"], "lrr_unreachable");
}

#[tokio::test]
async fn page_out_of_range_is_a_bad_request() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, body) = get_json(&t.app, &format!("/v1/books/{job}/pages/99")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "bad_request");
}

fn multipart(bytes: &[u8]) -> Request<Body> {
    let boundary = "XBOUNDARYX";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"p.png\"\r\nContent-Type: image/png\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Request::post("/v1/ocr/image")
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test]
async fn upload_endpoint_reads_and_caches() {
    let t = test_app("127.0.0.1:5000");
    let (status, page) = send(&t.app, multipart(&png(42))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(page["index"], 0);
    assert_eq!(page["w"], 42);
    // Same bytes again: served from the cache, the engine is not asked twice.
    let (status, again) = send(&t.app, multipart(&png(42))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["regions"], page["regions"]);
    assert_eq!(t.engine.widths.lock().unwrap().len(), 1);

    let (status, body) = send(&t.app, multipart(b"not an image")).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(body["error"], "unsupported_image");
}

#[tokio::test]
async fn public_peer_is_refused() {
    let t = test_app("8.8.8.8:5000");
    let (status, body) = get_json(&t.app, "/v1/health").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["error"], "forbidden");
}

#[tokio::test]
async fn api_key_is_forwarded_as_bearer_only_when_set() {
    let (lrr, log) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (status, _) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(log.lock().unwrap().auth.iter().all(Option::is_none));
    // A second fake server: downloads of the first job cannot mix into its log.
    let (lrr, log) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (status, _) = open(&t.app, &lrr, "arc1", 0, json!("secret")).await;
    assert_eq!(status, StatusCode::OK);
    // base64("secret")
    let auth = log.lock().unwrap().auth.clone();
    assert!(!auth.is_empty());
    assert!(
        auth.iter().all(|a| a.as_deref() == Some("Bearer c2VjcmV0")),
        "{auth:?}"
    );
}

/// Sends `body` as JSON; `headers` replace or add to the defaults.
async fn send_json(
    app: &Router,
    method: Method,
    uri: &str,
    body: Value,
    headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(uri);
    if !headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
    {
        request = request.header(CONTENT_TYPE, "application/json");
    }
    for (k, v) in headers {
        if !v.is_empty() {
            request = request.header(*k, *v);
        }
    }
    send(app, request.body(Body::from(body.to_string())).unwrap()).await
}

async fn put_settings(app: &Router, body: Value) -> (StatusCode, Value) {
    send_json(app, Method::PUT, "/v1/settings", body, &[]).await
}

#[tokio::test]
async fn settings_are_loopback_only() {
    let t = test_app("127.0.0.1:5000");
    let (status, view) = get_json(&t.app, "/v1/settings").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["fields"]["cache_max_mb"]["value"], 100);

    let lan = app_for(&t.state, "192.168.1.20:5000");
    for uri in ["/v1/settings", "/settings"] {
        let (status, body) = get_json(&lan, uri).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
        assert_eq!(body["error"], "not_local");
    }

    let page = t
        .app
        .clone()
        .oneshot(Request::get("/settings").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(page.status(), StatusCode::OK);
    assert!(page.headers().contains_key("content-security-policy"));

    // Browser navigation to / when remote settings are disabled gets a non-blank landing page.
    let root = lan
        .clone()
        .oneshot(Request::get("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(root.status(), StatusCode::OK);
    let root_bytes = axum::body::to_bytes(root.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&root_bytes).contains("Fukidashi Server"));

    // Enabling remote settings + IP whitelist allows only whitelisted LAN peers (and loopback).
    let (status, _) = send_json(
        &t.app,
        Method::PUT,
        "/v1/settings",
        json!({
            "settings_allow_remote": true,
            "settings_allowed_ips": ["192.168.1.20"]
        }),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let req = Request::get("/v1/settings")
        .header("host", "192.168.1.10:5000")
        .body(Body::empty())
        .unwrap();
    let res = lan.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let other_lan = app_for(&t.state, "192.168.1.99:5000");
    let (status, body) = get_json(&other_lan, "/v1/settings").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["error"], "not_local");
}

#[tokio::test]
async fn settings_write_needs_json_and_same_origin() {
    let t = test_app("127.0.0.1:5000");
    let body = json!({ "cache_max_mb": 60 });
    let (status, _) = send_json(
        &t.app,
        Method::PUT,
        "/v1/settings",
        body.clone(),
        &[("content-type", "text/plain")],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = send_json(
        &t.app,
        Method::PUT,
        "/v1/settings",
        body.clone(),
        &[("host", "evil.example:8790")],
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = send_json(
        &t.app,
        Method::PUT,
        "/v1/settings",
        body.clone(),
        &[
            ("host", "127.0.0.1:8790"),
            ("origin", "http://evil.example"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = send_json(
        &t.app,
        Method::PUT,
        "/v1/settings",
        body,
        &[
            ("host", "127.0.0.1:8790"),
            ("origin", "http://127.0.0.1:8790"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn settings_put_persists_and_applies_live() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    std::fs::write(&t.config_file, "# keep me\nthreads = 2\n").unwrap();
    let (status, view) = put_settings(
        &t.app,
        json!({ "cache_max_mb": 50, "allowed_lrr_servers": [lrr], "listen": "127.0.0.1:9999" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{view}");
    let text = std::fs::read_to_string(&t.config_file).unwrap();
    assert!(
        text.contains("# keep me") && text.contains("threads = 2"),
        "{text}"
    );
    let config = Config::load(Some(&t.config_file), Overrides::default()).unwrap();
    assert_eq!(config.cache_max_mb, 50);
    assert_eq!(config.listen.port(), 9999);
    assert_eq!(view["fields"]["cache_max_mb"]["value"], 50);
    assert_eq!(view["fields"]["listen"]["value"], "0.0.0.0:8790");
    assert_eq!(view["fields"]["listen"]["saved"], "127.0.0.1:9999");
    assert_eq!(view["fields"]["listen"]["restart_pending"], true);

    let (status, body) = put_settings(&t.app, json!({ "cache_max_mb": 0 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "bad_request");
    let (status, _) = put_settings(&t.app, json!({ "bogus": 1 })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn allowed_lrr_servers_are_enforced() {
    let (first, _) = start_lrr().await;
    let (second, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (status, _) = put_settings(&t.app, json!({ "allowed_lrr_servers": [first] })).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = open(&t.app, &second, "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["error"], "lrr_not_allowed");
    let (status, _) = open(&t.app, &first, "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = put_settings(&t.app, json!({ "allowed_lrr_servers": [] })).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = open(&t.app, &second, "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn allow_public_applies_live() {
    let t = test_app("127.0.0.1:5000");
    let public = app_for(&t.state, "8.8.8.8:5000");
    let (status, _) = get_json(&public, "/v1/health").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = put_settings(&t.app, json!({ "allow_public": true })).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = get_json(&public, "/v1/health").await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = get_json(&public, "/v1/settings").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn pause_holds_new_pages() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let pause = |paused: bool| {
        send_json(
            &t.app,
            Method::POST,
            "/v1/settings/pause",
            json!({ "paused": paused }),
            &[],
        )
    };
    let (status, body) = pause(true).await;
    assert_eq!((status, &body["paused"]), (StatusCode::OK, &json!(true)));
    let (_, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(health["paused"], true);

    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, _) = get_json(&t.app, &format!("/v1/books/{job}/pages/0?wait=0.5")).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let (status, body) = send(&t.app, multipart(&png(42))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "paused");

    pause(false).await;
    let (status, _) = get_json(&t.app, &format!("/v1/books/{job}/pages/0?wait=5")).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn clear_cache_frees_space() {
    let (lrr, _) = start_lrr().await;
    let t = test_app("127.0.0.1:5000");
    let (_, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, _) = get_json(&t.app, &format!("/v1/books/{job}/pages/0?wait=10")).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = send_json(
        &t.app,
        Method::POST,
        "/v1/settings/clear-cache",
        json!({}),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["freed_bytes"].as_u64().unwrap() > 0, "{body}");
}

#[tokio::test]
async fn settings_status_includes_pid_and_restart_is_local_only() {
    let t = test_app("127.0.0.1:5000");
    let (status, view) = get_json(&t.app, "/v1/settings").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        view["status"]["pid"].as_u64(),
        Some(u64::from(std::process::id()))
    );

    let public = app_for(&t.state, "8.8.8.8:5000");
    let (status, _) = send_json(
        &public,
        Method::POST,
        "/v1/settings/restart",
        json!({}),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

// ---- translation and rendering -------------------------------------------------------------

/// Reads every page as one Japanese region covering the whole image.
struct TextEngine;

impl PageRecognizer for TextEngine {
    fn recognize(&self, img: &DynamicImage) -> anyhow::Result<PageResult> {
        Ok(PageResult {
            index: 0,
            w: img.width(),
            h: img.height(),
            ocr_version: OCR_VERSION,
            tuning: None,
            ms: 1,
            regions: vec![Region {
                id: 1,
                bbox: [0, 0, img.width() as i32, img.height() as i32],
                vertical: false,
                text: "こんにちは".into(),
                conf: 1.0,
                lines: Vec::new(),
                mask: Some(Mask {
                    w: 2,
                    h: 1,
                    png: "iVBORw0KGgo=".into(),
                }),
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                lobes: Vec::new(),
                role: None,
                style: None,
                split: None,
                placement: None,
            }],
            error: None,
        })
    }

    fn ocr_version(&self) -> u32 {
        OCR_VERSION
    }

    fn device(&self) -> &str {
        "cpu"
    }
}

/// Patches that are valid white PNGs of the requested boxes; counts its calls.
#[derive(Default)]
struct WhiteInpainter {
    calls: AtomicUsize,
}

impl WhiteInpainter {
    fn white(box_: [i32; 4], id: usize) -> Patch {
        let (w, h) = ((box_[2] - box_[0]) as u32, (box_[3] - box_[1]) as u32);
        let mut out = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255])))
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        Patch {
            id,
            bbox: box_,
            png: STANDARD.encode(out.into_inner()),
        }
    }
}

impl Inpainter for WhiteInpainter {
    fn clean(&self, _: &RgbImage, regions: &[Region], _: usize) -> anyhow::Result<Vec<Patch>> {
        Ok(regions.iter().map(|r| Self::white(r.bbox, r.id)).collect())
    }

    fn clean_specs(
        &self,
        _: &RgbImage,
        specs: &[CleanSpec],
        _: usize,
    ) -> anyhow::Result<Vec<Patch>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(specs
            .iter()
            .map(|s| Self::white(s.patch_box, s.id))
            .collect())
    }
}

/// A fake OpenAI-compatible server; counts the chat requests it answers.
#[derive(Default)]
struct LlmState {
    calls: AtomicUsize,
    fail: AtomicBool,
    /// Milliseconds each chat answer is held back.
    delay_ms: AtomicUsize,
    last_auth: Mutex<Option<String>>,
}

async fn llm_chat(
    State(llm): State<Arc<LlmState>>,
    headers: HeaderMap,
    Json(_body): Json<Value>,
) -> axum::response::Response {
    llm.calls.fetch_add(1, Ordering::SeqCst);
    let delay = llm.delay_ms.load(Ordering::SeqCst);
    if delay > 0 {
        tokio::time::sleep(Duration::from_millis(delay as u64)).await;
    }
    *llm.last_auth.lock().unwrap() = headers
        .get(AUTHORIZATION)
        .map(|v| v.to_str().unwrap().to_owned());
    if llm.fail.load(Ordering::SeqCst) {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    Json(json!({
        "choices": [{ "message": { "content": "{\"1\": \"hello there\"}" }, "finish_reason": "stop" }]
    }))
    .into_response()
}

async fn start_llm() -> (String, Arc<LlmState>) {
    let llm = Arc::new(LlmState::default());
    let app = Router::new()
        .route("/v1/chat/completions", post(llm_chat))
        .with_state(Arc::clone(&llm));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, llm)
}

fn render_app(inpainter: Option<Arc<dyn Inpainter>>) -> TestApp {
    let dir = tempfile::tempdir().unwrap();
    let cache = Arc::new(Cache::new(dir.path(), OCR_VERSION, 100));
    let config_file = dir.path().join("config.toml");
    let config = Config {
        cache_dir: dir.path().to_path_buf(),
        ..Config::default()
    };
    let settings = Arc::new(Settings::new(
        &config,
        Some(config_file.clone()),
        Overrides::default(),
        Arc::clone(&cache),
    ));
    let jobs = Arc::new(Jobs::with_inpainter(
        Arc::new(TextEngine),
        inpainter,
        cache,
        JobsConfig {
            fetch_concurrency: 1,
            render_cache: settings.render_cache_shared(),
            render_ahead: settings.render_ahead_shared(),
            ..JobsConfig::default()
        },
        http_client().unwrap(),
    ));
    let state = AppState {
        jobs: Arc::clone(&jobs),
        settings,
    };
    let app = app_for(&state, "127.0.0.1:5000");
    TestApp {
        app,
        engine: Arc::new(FakeEngine::default()),
        _jobs: jobs,
        state,
        config_file,
        _dir: dir,
    }
}

fn profile(llm: &str) -> Value {
    json!({
        "target_lang": "en",
        "translator": { "kind": "openai", "base_url": llm, "model": "test-model",
                        "api_key": "sk-test-secret", "timeout_s": 5 },
        "style": { "text_color": "#000000" }
    })
}

async fn open_with(
    app: &Router,
    lrr: &str,
    id: &str,
    page: usize,
    extra: Value,
) -> (StatusCode, Value) {
    let mut body = json!({ "lrr_url": lrr, "archive_id": id, "page": page });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    post_json(app, "/v1/books", body).await
}

async fn get_raw(
    app: &Router,
    uri: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut req = Request::get(uri);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let response = app
        .clone()
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let (status, headers) = (response.status(), response.headers().clone());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, headers, bytes.to_vec())
}

#[tokio::test]
async fn open_without_render_keeps_the_old_answer_and_health_announces_rendering() {
    let (lrr, _) = start_lrr().await;
    let t = test_app_with("127.0.0.1:5000", Some(Arc::new(FakeInpainter::default())));
    let (status, book) = open(&t.app, &lrr, "arc1", 0, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let mut keys: Vec<&str> = book
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["done", "job_id", "ocr_version", "pages"]);

    let (_, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(health["render"], true);
    assert!(health["render_version"].as_u64().is_some_and(|v| v > 0));
    assert!(health["typesetter_version"].as_u64().is_some_and(|v| v > 0));
    assert_eq!(
        health["translate_version"],
        fukidashi_server::translate::TRANSLATE_VERSION
    );
    assert_eq!(health["render_ahead"], 3);
    let off = test_app("127.0.0.1:5000");
    let (_, health) = get_json(&off.app, "/v1/health").await;
    assert_eq!(health["render"], false);

    // Page JSON stays as it was while nothing is translated.
    let job = book["job_id"].as_str().unwrap();
    let (_, page) = get_json(&t.app, &format!("/v1/books/{job}/pages/0?wait=10")).await;
    assert!(page.get("translated").is_none() && page.get("translated_lang").is_none());
}

#[tokio::test]
async fn fonts_are_listed() {
    let t = test_app("127.0.0.1:5000");
    let (status, fonts) = get_json(&t.app, "/v1/fonts").await;
    assert_eq!(status, StatusCode::OK);
    let list = fonts.as_array().unwrap();
    let comic = list
        .iter()
        .find(|f| f["name"] == "comic-neue-bold")
        .unwrap();
    assert_eq!(
        (comic["bundled"].as_bool(), comic["downloaded"].as_bool()),
        (Some(true), Some(true))
    );
    assert!(comic["size_bytes"].as_u64().unwrap() > 0);
    let cjk = list
        .iter()
        .find(|f| f["name"] == "noto-sans-cjk-jp")
        .unwrap();
    assert_eq!(
        (cjk["bundled"].as_bool(), cjk["downloaded"].as_bool()),
        (Some(false), Some(false))
    );
}

#[tokio::test]
async fn invalid_render_profile_is_a_bad_request() {
    let (lrr, _) = start_lrr().await;
    let t = test_app_with("127.0.0.1:5000", Some(Arc::new(FakeInpainter::default())));
    for render in [
        json!({ "style": { "font": "papyrus" } }),
        json!({ "style": { "text_color": "red" } }),
        json!({ "target_lang": "xx" }),
        json!({ "translator": { "kind": "openai" } }),
    ] {
        let (status, body) = open_with(&t.app, &lrr, "arc1", 0, json!({ "render": render })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"], "bad_request");
    }
    let (status, body) =
        open_with(&t.app, &lrr, "arc1", 0, json!({ "render": { "bogus": 1 } })).await;
    assert!(
        status.is_client_error(),
        "unknown render fields are refused: {body}"
    );
}

#[tokio::test]
async fn rendered_needs_inpainting_and_a_profile() {
    let (lrr, _) = start_lrr().await;
    let off = test_app("127.0.0.1:5000");
    let (_, book) = open(&off.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, body) = get_json(&off.app, &format!("/v1/books/{job}/pages/0/rendered")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("render_unavailable"))
    );

    let on = test_app_with("127.0.0.1:5000", Some(Arc::new(FakeInpainter::default())));
    let (_, book) = open(&on.app, &lrr, "arc1", 0, Value::Null).await;
    let job = book["job_id"].as_str().unwrap();
    let (status, body) = get_json(&on.app, &format!("/v1/books/{job}/pages/0/rendered")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::CONFLICT, Some("render_profile_missing"))
    );
    let (status, body) = get_json(&on.app, &format!("/v1/books/{job}/pages/0/translated")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::CONFLICT, Some("render_profile_missing"))
    );
}

#[tokio::test]
async fn translated_and_rendered_pages_are_built_once_and_cached() {
    let (lrr, _) = start_lrr().await;
    let (llm_url, llm) = start_llm().await;
    let inpainter = Arc::new(WhiteInpainter::default());
    let t = render_app(Some(Arc::clone(&inpainter) as Arc<dyn Inpainter>));
    let (status, book) = open_with(
        &t.app,
        &lrr,
        "arc1",
        2,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        book["render"],
        json!({ "target_lang": "en", "translator_kind": "openai",
                "translator_source": "client", "font": "comic-neue-bold" })
    );
    assert!(!book.to_string().contains("sk-test-secret"));
    let job = book["job_id"].as_str().unwrap();

    let (status, tr) = get_json(
        &t.app,
        &format!("/v1/books/{job}/pages/2/translated?wait=10"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{tr}");
    assert_eq!(
        tr,
        json!({ "index": 2, "lang": "en", "engine": "openai",
                "texts": { "1": "hello there" }, "partial": false })
    );
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        llm.last_auth.lock().unwrap().as_deref(),
        Some("Bearer sk-test-secret")
    );

    // The page JSON now carries the stored texts.
    let (_, page) = get_json(&t.app, &format!("/v1/books/{job}/pages/2?wait=10")).await;
    assert_eq!(page["translated"], json!({ "1": "hello there" }));
    assert!(page.get("translated_parts").is_none());
    assert_eq!(page["translated_lang"], "en");
    assert_eq!(page["regions"][0]["text"], "こんにちは");

    let uri = format!("/v1/books/{job}/pages/2/rendered?wait=10");
    let (status, headers, bytes) = get_raw(&t.app, &uri, &[]).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(headers[CONTENT_TYPE], "image/jpeg");
    assert_eq!(&bytes[..2], [0xff, 0xd8]);
    assert!(headers.contains_key("x-fukidashi-render-version"));
    let etag = headers[ETAG].to_str().unwrap().to_owned();
    assert_eq!(
        llm.calls.load(Ordering::SeqCst),
        1,
        "texts come from the cache"
    );
    let cleaned = inpainter.calls.load(Ordering::SeqCst);
    assert!(cleaned >= 1);

    // Same request: served from disk, and a matching ETag gives 304.
    let (status, headers, again) = get_raw(&t.app, &uri, &[]).await;
    assert_eq!((status, again), (StatusCode::OK, bytes));
    assert_eq!(headers[ETAG].to_str().unwrap(), etag);
    assert_eq!(inpainter.calls.load(Ordering::SeqCst), cleaned);
    let (status, _, body) = get_raw(&t.app, &uri, &[(IF_NONE_MATCH.as_str(), &etag)]).await;
    assert_eq!((status, body.len()), (StatusCode::NOT_MODIFIED, 0));

    // Another format re-renders from the cached texts; a bad one is refused.
    let (status, headers, png_bytes) = get_raw(
        &t.app,
        &format!("/v1/books/{job}/pages/2/rendered?wait=10&format=png"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers[CONTENT_TYPE], "image/png");
    assert_eq!(&png_bytes[1..4], b"PNG");
    assert_ne!(headers[ETAG].to_str().unwrap(), etag);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);
    let (status, body) = get_json(
        &t.app,
        &format!("/v1/books/{job}/pages/2/rendered?format=gif"),
    )
    .await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_REQUEST, Some("bad_request"))
    );
    let (status, body) =
        get_json(&t.app, &format!("/v1/books/{job}/pages/2/rendered?lang=xx")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_REQUEST, Some("bad_request"))
    );
}

#[tokio::test]
async fn reopening_keeps_replaces_or_clears_the_profile() {
    let (lrr, _) = start_lrr().await;
    let (llm_url, _) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let (_, book) = open_with(
        &t.app,
        &lrr,
        "arc1",
        0,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    let job = book["job_id"].as_str().unwrap().to_owned();
    // Field absent: the profile stays.
    let (_, again) = open_with(&t.app, &lrr, "arc1", 0, json!({})).await;
    assert_eq!(again["job_id"], job.as_str());
    assert_eq!(again["render"]["target_lang"], "en");
    // An object replaces it.
    let mut german = profile(&llm_url);
    german["target_lang"] = json!("de");
    let (_, again) = open_with(&t.app, &lrr, "arc1", 0, json!({ "render": german })).await;
    assert_eq!(again["render"]["target_lang"], "de");
    // null clears it.
    let (_, again) = open_with(&t.app, &lrr, "arc1", 0, json!({ "render": null })).await;
    assert!(again.get("render").is_none());
    let (status, body) = get_json(&t.app, &format!("/v1/books/{job}/pages/0/rendered")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::CONFLICT, Some("render_profile_missing"))
    );
}

#[tokio::test]
async fn pending_translation_and_failed_translators_are_reported() {
    let (lrr, _) = start_lrr().await;
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let (_, book) = open_with(
        &t.app,
        &lrr,
        "arc1",
        0,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    let job = book["job_id"].as_str().unwrap();
    // Page 9 is not read yet: both answer 202 with a position.
    for what in ["translated", "rendered"] {
        let (status, body) = get_json(&t.app, &format!("/v1/books/{job}/pages/9/{what}")).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{what}");
        assert_eq!(body["status"], "pending");
        assert!(body["position"].is_u64());
    }
    llm.fail.store(true, Ordering::SeqCst);
    let (status, body) = get_json(
        &t.app,
        &format!("/v1/books/{job}/pages/0/translated?wait=10"),
    )
    .await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_GATEWAY, Some("translate_failed"))
    );
    assert!(!body.to_string().contains("sk-test-secret"));
    let (status, body) =
        get_json(&t.app, &format!("/v1/books/{job}/pages/0/rendered?wait=10")).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_GATEWAY, Some("translate_failed"))
    );
}

async fn wait_for_calls(llm: &LlmState, want: usize) -> bool {
    for _ in 0..100 {
        if llm.calls.load(Ordering::SeqCst) >= want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

#[tokio::test]
async fn render_ahead_prepares_the_next_pages_and_stops_at_the_window_and_the_book_end() {
    let (lrr, _) = start_lrr().await;
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let (_, book) = open_with(
        &t.app,
        &lrr,
        "arc1",
        2,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    let job = book["job_id"].as_str().unwrap();
    let (status, _, _) = get_raw(
        &t.app,
        &format!("/v1/books/{job}/pages/2/rendered?wait=10"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Pages 2 (asked for) and 3..=5 (render_ahead = 3), nothing beyond.
    assert!(
        wait_for_calls(&llm, 4).await,
        "pages 3-5 are rendered in the background"
    );
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(llm.calls.load(Ordering::SeqCst), 4);
    // The prepared pages are served from the cache without another translation.
    let (status, _, _) = get_raw(&t.app, &format!("/v1/books/{job}/pages/5/rendered"), &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 4);

    // Near the book end the window is clamped to the last page.
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let (_, book) = open_with(
        &t.app,
        &lrr,
        "arc2",
        8,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    let job = book["job_id"].as_str().unwrap();
    let (status, _, _) = get_raw(
        &t.app,
        &format!("/v1/books/{job}/pages/8/rendered?wait=10"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(wait_for_calls(&llm, 2).await);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(llm.calls.load(Ordering::SeqCst), 2);

    // Off: nothing is prepared.
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    t.state
        .settings
        .render_ahead_shared()
        .store(0, Ordering::Relaxed);
    let (_, book) = open_with(
        &t.app,
        &lrr,
        "arc3",
        0,
        json!({ "render": profile(&llm_url) }),
    )
    .await;
    let job = book["job_id"].as_str().unwrap();
    let (status, _, _) = get_raw(
        &t.app,
        &format!("/v1/books/{job}/pages/0/rendered?wait=10"),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);
}

// ---- single-image translation ----------------------------------------------------------------

/// A page-like PNG (grey with a darker block) so decoding and typesetting have real pixels.
fn page_png(w: u32, h: u32) -> Vec<u8> {
    let mut img = RgbImage::from_pixel(w, h, image::Rgb([230, 230, 230]));
    for y in h / 4..h / 2 {
        for x in w / 4..w / 2 {
            img.put_pixel(x, y, image::Rgb([20, 20, 20]));
        }
    }
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut out, ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn image_form(uri: &str, image: &[u8], fields: &[(&str, String)]) -> Request<Body> {
    let boundary = "XBOUNDARYX";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"p.png\"\r\nContent-Type: image/png\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(image);
    body.extend_from_slice(b"\r\n");
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    Request::post(uri)
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap()
}

async fn upload(t: &TestApp, query: &str, image: &[u8], render: &Value) -> (StatusCode, Value) {
    send(
        &t.app,
        image_form(
            &format!("/v1/images/translate{query}"),
            image,
            &[("render", render.to_string())],
        ),
    )
    .await
}

#[tokio::test]
async fn image_translate_answers_texts_and_is_served_from_cache_the_second_time() {
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let (_, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(health["image_translate"], true);

    let image = page_png(200, 120);
    let render = profile(&llm_url);
    let (status, body) = upload(&t, "?wait=10", &image, &render).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let id = body["image_id"].as_str().unwrap().to_owned();
    assert_eq!(id.len(), 64);
    assert_eq!(
        (body["w"].as_u64(), body["h"].as_u64()),
        (Some(200), Some(120))
    );
    assert_eq!(
        (body["lang"].as_str(), body["engine"].as_str()),
        (Some("en"), Some("openai"))
    );
    assert_eq!(body["partial"], false);
    assert_eq!(body["regions"][0]["text"], "こんにちは");
    assert_eq!(body["regions"][0]["translated"], "hello there");
    assert!(body["regions"][0].get("parts").is_none() && body["regions"][0].get("lobes").is_none());
    assert!(body["regions"][0]["box"].is_array());
    assert!(body.get("patches").is_none() && body.get("rendered").is_none());
    assert!(!body.to_string().contains("sk-test-secret"));
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);

    // Same upload and settings: same id, no second translator call.
    let (status, again) = upload(&t, "?wait=10", &image, &render).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again, body);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);

    // By id, without the bytes.
    let (status, by_id) = get_json(&t.app, &format!("/v1/images/{id}/translated?wait=10")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(by_id, body);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);

    // Another style is another image; the context text too.
    let mut styled = render.clone();
    styled["style"]["font_scale"] = json!(1.5);
    let (_, other) = upload(&t, "?wait=10", &image, &styled).await;
    assert_ne!(other["image_id"], body["image_id"]);
    assert_eq!(
        llm.calls.load(Ordering::SeqCst),
        1,
        "a style change does not translate again"
    );
    let (status, with_context) = send(
        &t.app,
        image_form(
            "/v1/images/translate?wait=10",
            &image,
            &[
                ("render", render.to_string()),
                ("context", "previous page".to_owned()),
            ],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_ne!(with_context["image_id"], body["image_id"]);

    // Unknown id.
    let (status, err) =
        get_json(&t.app, &format!("/v1/images/{}/translated", "0".repeat(64))).await;
    assert_eq!(
        (status, err["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("image_not_found"))
    );
    let (status, err) = get_json(&t.app, &format!("/v1/images/{}/rendered", "0".repeat(64))).await;
    assert_eq!(
        (status, err["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("image_not_found"))
    );
}

#[tokio::test]
async fn image_translate_is_pending_while_the_translator_is_slow_and_finishes_in_the_background() {
    let (llm_url, llm) = start_llm().await;
    llm.delay_ms.store(600, Ordering::SeqCst);
    let t = render_app(None);
    let image = page_png(100, 60);
    let render = profile(&llm_url);
    let (status, body) = upload(&t, "?wait=0", &image, &render).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    assert_eq!(body["status"], "pending");
    let id = body["image_id"].as_str().unwrap();
    assert!(body["position"].is_u64());
    // An identical request meanwhile shares the run.
    let (status, done) = get_json(&t.app, &format!("/v1/images/{id}/translated?wait=10")).await;
    assert_eq!(status, StatusCode::OK, "{done}");
    assert_eq!(done["regions"][0]["translated"], "hello there");
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn image_translate_returns_clean_patches_and_rendered_crops() {
    let (llm_url, _llm) = start_llm().await;
    let inpainter = Arc::new(WhiteInpainter::default());
    let t = render_app(Some(Arc::clone(&inpainter) as Arc<dyn Inpainter>));
    let image = page_png(300, 200);
    let render = profile(&llm_url);
    let (status, body) = upload(&t, "?wait=20&clean=1&rendered=1", &image, &render).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let patches = body["patches"].as_array().unwrap();
    assert_eq!(patches.len(), 1);
    assert_eq!(patches[0]["id"], 1);
    assert_eq!(patches[0]["box"], json!([0, 0, 300, 200]));
    let decoded = STANDARD
        .decode(patches[0]["png"].as_str().unwrap())
        .unwrap();
    let patch = image::load_from_memory(&decoded).unwrap();
    assert_eq!((patch.width(), patch.height()), (300, 200));

    let crops = body["rendered"].as_array().unwrap();
    assert_eq!(crops.len(), 1);
    let b: Vec<i64> = crops[0]["box"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert!(
        b[0] >= 0 && b[1] >= 0 && b[2] <= 300 && b[3] <= 200 && b[2] > b[0] && b[3] > b[1],
        "{b:?}"
    );
    let png = STANDARD.decode(crops[0]["png"].as_str().unwrap()).unwrap();
    let crop = image::load_from_memory(&png).unwrap();
    assert_eq!(
        (i64::from(crop.width()), i64::from(crop.height())),
        (b[2] - b[0], b[3] - b[1])
    );

    // The same request again is served without cleaning or rendering anew.
    let calls = inpainter.calls.load(Ordering::SeqCst);
    let (status, again) = upload(&t, "?wait=20&clean=1&rendered=1", &image, &render).await;
    assert_eq!((status, &again), (StatusCode::OK, &body));
    assert_eq!(inpainter.calls.load(Ordering::SeqCst), calls);

    // The full page, with ETag and 304.
    let uri = format!(
        "/v1/images/{}/rendered?wait=20",
        body["image_id"].as_str().unwrap()
    );
    let (status, headers, bytes) = get_raw(&t.app, &uri, &[]).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(headers[CONTENT_TYPE], "image/jpeg");
    let page = image::load_from_memory(&bytes).unwrap();
    assert_eq!((page.width(), page.height()), (300, 200));
    let etag = headers[ETAG].to_str().unwrap().to_owned();
    let (status, _, empty) = get_raw(&t.app, &uri, &[(IF_NONE_MATCH.as_str(), &etag)]).await;
    assert_eq!((status, empty.len()), (StatusCode::NOT_MODIFIED, 0));
    let (status, headers, png) = get_raw(&t.app, &format!("{uri}&format=png"), &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        (headers[CONTENT_TYPE].to_str().unwrap(), &png[1..4]),
        ("image/png", &b"PNG"[..])
    );
    let (status, err) = get_json(&t.app, &format!("{uri}&format=gif")).await;
    assert_eq!(
        (status, err["error"].as_str()),
        (StatusCode::BAD_REQUEST, Some("bad_request"))
    );
}

#[tokio::test]
async fn image_translate_without_inpainting_only_refuses_the_rendered_parts() {
    let (llm_url, _llm) = start_llm().await;
    let t = render_app(None);
    let image = page_png(100, 60);
    let render = profile(&llm_url);
    // Texts work, clean is quietly left out.
    let (status, body) = upload(&t, "?wait=10&clean=1", &image, &render).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["regions"][0]["translated"], "hello there");
    assert!(body.get("patches").is_none());
    // Rendered crops and the full page are unavailable.
    let (status, err) = upload(&t, "?wait=10&rendered=1", &image, &render).await;
    assert_eq!(
        (status, err["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("render_unavailable"))
    );
    let id = body["image_id"].as_str().unwrap();
    let (status, err) = get_json(&t.app, &format!("/v1/images/{id}/rendered")).await;
    assert_eq!(
        (status, err["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("render_unavailable"))
    );
}

#[tokio::test]
async fn image_translate_validates_the_request_and_reports_failures() {
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let image = page_png(100, 60);
    for bad in [
        json!({ "style": { "font": "papyrus" } }),
        json!({ "target_lang": "xx" }),
        json!({ "bogus": 1 }),
    ] {
        let (status, body) = upload(&t, "", &image, &bad).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"], "bad_request");
    }
    let (status, body) = send(
        &t.app,
        image_form(
            "/v1/images/translate",
            &image,
            &[("render", "{nope".to_owned())],
        ),
    )
    .await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_REQUEST, Some("bad_request"))
    );
    let (status, body) = send(
        &t.app,
        image_form("/v1/images/translate", b"not an image", &[]),
    )
    .await;
    assert_eq!(
        (status, body["error"].as_str()),
        (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Some("unsupported_image")
        )
    );
    // Missing image field.
    let (status, _) = send(
        &t.app,
        Request::post("/v1/images/translate")
            .header(CONTENT_TYPE, "multipart/form-data; boundary=B")
            .body(Body::from("--B--\r\n"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    llm.fail.store(true, Ordering::SeqCst);
    let (status, body) = upload(&t, "?wait=10", &image, &profile(&llm_url)).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::BAD_GATEWAY, Some("translate_failed"))
    );
    assert!(!body.to_string().contains("sk-test-secret"));

    let off = test_app("203.0.113.9:1");
    let (status, _) = upload(&off, "", &image, &json!({})).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn image_translate_holds_while_paused_unless_cached() {
    let (llm_url, _llm) = start_llm().await;
    let t = render_app(None);
    let image = page_png(100, 60);
    let render = profile(&llm_url);
    t.state.jobs.pause();
    let (status, body) = upload(&t, "?wait=5", &image, &render).await;
    assert_eq!(
        (status, body["error"].as_str()),
        (StatusCode::SERVICE_UNAVAILABLE, Some("paused"))
    );
    t.state.jobs.resume();
    let (status, _) = upload(&t, "?wait=10", &image, &render).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn image_translate_force_bypasses_cached_translation() {
    let (llm_url, llm) = start_llm().await;
    let t = render_app(Some(Arc::new(WhiteInpainter::default())));
    let image = page_png(200, 120);
    let render = profile(&llm_url);

    let (status, _) = upload(&t, "?wait=10", &image, &render).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);

    let (status, _) = upload(&t, "?wait=10", &image, &render).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 1);

    let (status, _) = upload(&t, "?wait=10&force=1", &image, &render).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(llm.calls.load(Ordering::SeqCst), 2);
}
