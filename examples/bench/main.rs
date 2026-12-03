//! Step 0 spike and permanent benchmark: comic-text-detector + manga-ocr on
//! `ort`, per device. Scoring against hand-made ground truth lives in
//! `bench/score.py`; this binary produces the `PageResult` JSON and timings.
//!
//! ```text
//! cargo run --release --example bench -- --device webgpu \
//!     --models <dir with ctd/ and mocr/> --pages <dir of pages> --out <dir>
//! ```

mod sampler;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use fukidashi_server::config::Device;
use fukidashi_server::engine::{Pipeline, default_threads};
use image::RgbImage;
use serde::Serialize;

use sampler::GpuSampler;

#[derive(Debug, Parser)]
struct Args {
    /// auto, webgpu, directml, cpu or cuda.
    #[arg(long, default_value = "cpu")]
    device: Device,
    /// Directory holding `ctd/comic-text-detector.onnx` and `mocr/{encoder_model,decoder_model}.onnx`, `mocr/vocab.txt`.
    #[arg(long)]
    models: PathBuf,
    /// Page images or directories of images (one level deep).
    #[arg(long, required = true)]
    pages: Vec<PathBuf>,
    /// Output directory for per-page JSON and `summary.json`.
    #[arg(long)]
    out: PathBuf,
    /// Write block crops (and `crops.json`) here, for the Python parity check.
    #[arg(long)]
    dump_crops: Option<PathBuf>,
    /// Total pages to process (cycles through the inputs); default one pass.
    #[arg(long)]
    repeat: Option<usize>,
    /// Intra-op threads for the CPU EP (default: half the logical CPUs).
    #[arg(long)]
    threads: Option<usize>,
    /// Beam width for manga-ocr decoding; 1 = greedy. 4 matches the reference config.
    #[arg(long, default_value_t = 4)]
    beams: usize,
    /// ONNX Runtime verbose log (shows which nodes each EP took).
    #[arg(long)]
    verbose: bool,
}

#[derive(Debug, Serialize)]
struct Timing {
    page: String,
    decode_ms: f64,
    detect_ms: f64,
    recognise_ms: f64,
    total_ms: f64,
    blocks: usize,
}

#[derive(Debug, Serialize)]
struct CropRecord {
    file: String,
    text: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let files = collect_pages(&args.pages)?;
    if files.is_empty() {
        bail!("no page images found");
    }
    fs::create_dir_all(&args.out)?;
    if let Some(dir) = &args.dump_crops {
        fs::create_dir_all(dir)?;
    }
    let threads = args.threads.unwrap_or_else(default_threads);

    let load_start = Instant::now();
    let (mut pipeline, provider) = Pipeline::load(&args.models, args.device, threads, args.beams)?;
    let load_ms = ms(load_start);

    // The first page is run once before timing: it pays for shader/graph setup.
    let warm_start = Instant::now();
    let warm_img = load_image(&files[0])?;
    pipeline.process(&warm_img, 0, None)?;
    let first_run_ms = ms(warm_start);
    eprintln!("provider {provider}, load {load_ms:.0} ms, first page {first_run_ms:.0} ms");

    let sampler = GpuSampler::start();
    let total_pages = args.repeat.unwrap_or(files.len());
    let mut timings = Vec::new();
    let mut crops = Vec::new();
    let wall = Instant::now();
    for n in 0..total_pages {
        let path = &files[n % files.len()];
        let name = page_name(path);
        let t0 = Instant::now();
        let img = load_image(path)?;
        let decode_ms = ms(t0);
        let dump = (n < files.len())
            .then_some(args.dump_crops.as_deref())
            .flatten();
        let mut dump_crop = |k: usize, crop: &RgbImage, text: &str| -> Result<()> {
            if let Some(dir) = dump {
                let file = format!("{name}__b{k:02}.png");
                crop.save(dir.join(&file))?;
                crops.push(CropRecord {
                    file,
                    text: text.to_owned(),
                });
            }
            Ok(())
        };
        let (result, stats) = pipeline.process(&img, n % files.len(), Some(&mut dump_crop))?;
        let total_ms = ms(t0);
        if n < files.len() {
            fs::write(
                args.out.join(format!("{name}.json")),
                serde_json::to_string_pretty(&result)?,
            )?;
        }
        timings.push(Timing {
            page: name,
            decode_ms,
            detect_ms: stats.detect_ms,
            recognise_ms: stats.recognise_ms,
            total_ms,
            blocks: stats.blocks,
        });
    }
    let wall_s = wall.elapsed().as_secs_f64();
    let gpu = sampler.stop();

    let mut totals: Vec<f64> = timings.iter().map(|t| t.total_ms).collect();
    totals.sort_by(f64::total_cmp);
    let pick = |q: f64| totals[((totals.len() - 1) as f64 * q).round() as usize];
    let summary = serde_json::json!({
        "device": provider.as_str(),
        "threads": threads,
        "load_ms": load_ms,
        "first_page_ms": first_run_ms,
        "pages": timings.len(),
        "wall_s": wall_s,
        "median_ms": pick(0.5),
        "p95_ms": pick(0.95),
        "max_ms": pick(1.0),
        "peak_vram_mb": gpu.peak_vram_mb,
        "peak_gpu_busy_percent": gpu.peak_busy,
        "timings": timings,
    });
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    if let Some(dir) = &args.dump_crops {
        fs::write(
            dir.join("crops.json"),
            serde_json::to_string_pretty(&crops)?,
        )?;
    }
    println!(
        "{}: {} pages, median {:.0} ms, p95 {:.0} ms, max {:.0} ms, load {:.0} ms, first {:.0} ms, peak VRAM {:?} MB, peak GPU busy {:?}%",
        provider,
        timings.len(),
        pick(0.5),
        pick(0.95),
        pick(1.0),
        load_ms,
        first_run_ms,
        gpu.peak_vram_mb,
        gpu.peak_busy
    );
    Ok(())
}

fn collect_pages(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        let mut dirs = vec![input.clone()];
        if input.is_dir() {
            dirs = fs::read_dir(input)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .collect();
            dirs.push(input.clone());
        }
        for d in dirs {
            if d.is_dir() {
                for e in fs::read_dir(&d)?.filter_map(Result::ok) {
                    if is_image(&e.path()) {
                        files.push(e.path());
                    }
                }
            } else if is_image(&d) {
                files.push(d);
            }
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn is_image(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "jpg" | "jpeg" | "png" | "webp"
        )
    })
}

fn load_image(path: &Path) -> Result<RgbImage> {
    Ok(image::open(path)
        .with_context(|| format!("decoding {}", path.display()))?
        .to_rgb8())
}

/// `<archive dir>__<stem>`, e.g. `2c91800e__003`.
fn page_name(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("page");
    let dir = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    format!("{dir}__{stem}")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
