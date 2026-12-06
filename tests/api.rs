//! HTTP API tests with a fake recogniser and a fake LANraragi server.

use std::io::Cursor;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::connect_info::MockConnectInfo;
use axum::extract::{Path, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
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
