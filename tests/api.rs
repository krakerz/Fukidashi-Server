//! HTTP API tests with a fake recogniser and a fake LANraragi server.

use std::io::Cursor;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::connect_info::MockConnectInfo;
use axum::extract::{Path, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use fukidashi_server::api::{AppState, router};
use fukidashi_server::cache::Cache;
use fukidashi_server::engine::{OCR_VERSION, PageRecognizer, PageResult, Region};
use fukidashi_server::jobs::{Jobs, JobsConfig};
use fukidashi_server::lrr::http_client;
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
    _dir: tempfile::TempDir,
}

fn test_app(peer: &str) -> TestApp {
    let dir = tempfile::tempdir().unwrap();
    let engine = Arc::new(FakeEngine::default());
    let cache = Arc::new(Cache::new(dir.path(), OCR_VERSION, 100));
    let jobs = Arc::new(Jobs::new(
        Arc::clone(&engine) as Arc<dyn PageRecognizer>,
        cache,
        JobsConfig {
            fetch_concurrency: 1,
            ..JobsConfig::default()
        },
        http_client().unwrap(),
    ));
    let peer: SocketAddr = peer.parse().unwrap();
    let app = router(
        AppState {
            jobs: Arc::clone(&jobs),
        },
        false,
    )
    .layer(MockConnectInfo(peer));
    TestApp {
        app,
        engine,
        _jobs: jobs,
        _dir: dir,
    }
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

async fn open(app: &Router, lrr: &str, id: &str, page: usize, key: Value) -> (StatusCode, Value) {
    let body = json!({ "lrr_url": lrr, "archive_id": id, "page": page, "api_key": key });
    send(
        app,
        Request::post("/v1/books")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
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
    assert!(page["error"].is_null());

    let (status, health) = get_json(&t.app, "/v1/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["name"], "fukidashi-server");
    assert_eq!(health["device"], "cpu");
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
