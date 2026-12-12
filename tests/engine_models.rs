//! Needs the real models and a page image; run with
//! `FUKIDASHI_SERVER_MODELS=<dir> FUKIDASHI_SERVER_PAGE=<image> cargo test --release -- --ignored`.

use fukidashi_server::config::Device;
use fukidashi_server::engine::{Engine, PageRecognizer};

#[test]
#[ignore = "needs the ONNX models (FUKIDASHI_SERVER_MODELS) and a page (FUKIDASHI_SERVER_PAGE)"]
fn cpu_engine_reads_text_from_a_page() {
    let models = std::env::var("FUKIDASHI_SERVER_MODELS").expect("FUKIDASHI_SERVER_MODELS");
    let page = std::env::var("FUKIDASHI_SERVER_PAGE").expect("FUKIDASHI_SERVER_PAGE");
    let engine = Engine::load(
        std::path::Path::new(&models),
        Device::Cpu,
        None,
        std::sync::Arc::default(),
    )
    .unwrap();
    assert_eq!(engine.device(), "cpu");
    let img = image::open(page).unwrap();
    let result = engine.recognize(&img).unwrap();
    assert!(!result.regions.is_empty());
    assert!(result.regions.iter().all(|r| !r.text.is_empty()));
    let ids: Vec<usize> = result.regions.iter().map(|r| r.id).collect();
    assert_eq!(ids, (1..=ids.len()).collect::<Vec<_>>());
}
