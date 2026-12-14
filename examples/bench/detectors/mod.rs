//! Spike-only block detectors that stand in for comic-text-detector's YOLO
//! head. Every kind ends in the same `PageResult` as the production engine
//! (same manga-ocr, same reading order and crops), so `bench/score.py` works
//! on any of them.

mod models;

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use clap::ValueEnum;
use fukidashi_server::config::Device;
use fukidashi_server::engine::detector::{Detection, Detector};
use fukidashi_server::engine::device::{self, Provider};
use fukidashi_server::engine::geom::{BBox, Cand};
use fukidashi_server::engine::order::{is_vertical, lines_in, reading_order};
use fukidashi_server::engine::recognizer::Recognizer;
use fukidashi_server::engine::{CropHook, OCR_VERSION, PageResult, Region, Stats, crop_block};
use fukidashi_server::models as engine_models;
use image::RgbImage;
use ort::environment::Environment;
use ort::ep;
use ort::logging::LogLevel;
use ort::session::Session;
use serde::Serialize;

use models::BlockModel;

/// Which block detector feeds manga-ocr.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Kind {
    Ctd,
    Ogkalu,
    #[value(name = "ogkalu-fp16")]
    OgkaluFp16,
    Koharu,
    Ysg,
    /// ogkalu block boxes, orientation and lines from CTD's DB map.
    #[value(name = "ogkalu+ctd")]
    OgkaluCtd,
}

impl Kind {
    /// ONNX file of the block model below the detector models directory.
    fn file(self) -> Option<&'static str> {
        match self {
            Self::Ctd => None,
            Self::Ogkalu | Self::OgkaluCtd => Some("ogkalu/detector.onnx"),
            Self::OgkaluFp16 => Some("hon-lu/detector.fp16.onnx"),
            Self::Koharu => Some("koharu/rfdetr-seg-2xlarge.onnx"),
            Self::Ysg => Some("ysg/YOLO26.onnx"),
        }
    }
}

/// One raw detection of a block model, before the text/bubble class policy.
#[derive(Debug, Clone, Serialize)]
pub struct Det {
    #[serde(rename = "box")]
    pub bbox: BBox,
    pub score: f32,
    pub class: &'static str,
}

/// Per-page sidecar (`<page>.det.json`): everything `PageResult` cannot carry.
#[derive(Debug, Serialize)]
pub struct Diag {
    /// Per region id (1-based, same order as `regions`): detector score and class.
    pub regions: Vec<RegionDiag>,
    /// Every detection over the model's threshold, blocks and not (bubbles, panels, SFX).
    pub detections: Vec<Det>,
    pub ctd_ms: f64,
    pub model_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct RegionDiag {
    pub id: usize,
    pub score: f32,
    pub class: &'static str,
}

/// Shared ORT session log: `Node placements` lines per model go to a file.
#[derive(Clone)]
pub struct OrtLog(Arc<Mutex<File>>);

impl OrtLog {
    pub fn create(path: &Path) -> Result<Self> {
        Ok(Self(Arc::new(Mutex::new(File::create(path)?))))
    }
}

/// Opens `model` on exactly `provider` (no silent CPU fallback of the whole
/// session; per-node fallback inside ORT still happens). With a log, the
/// session logs at verbose level into it.
fn open(
    env: &Environment,
    provider: Provider,
    threads: usize,
    model: &Path,
    log: Option<&OrtLog>,
) -> Result<Session> {
    let builder = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    let builder = match provider {
        Provider::Cpu => builder.with_execution_providers([ep::CPU::default().build()]),
        // Windows release builds have no WebGPU EP (DirectML only).
        #[cfg(feature = "webgpu")]
        Provider::WebGpu => {
            builder.with_execution_providers([ep::WebGPU::default().build().error_on_failure()])
        }
        other => bail!("spike supports webgpu and cpu only, not {other}"),
    }
    .map_err(|e| anyhow!("{e}"))?;
    let mut builder = builder
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?;
    if let Some(log) = log {
        let sink = Arc::clone(&log.0);
        let tag = model
            .file_name()
            .map_or_else(|| "model".to_owned(), |n| n.to_string_lossy().into_owned());
        builder = builder
            .with_log_level(LogLevel::Verbose)
            .map_err(|e| anyhow!("{e}"))?
            .with_logger(Arc::new(move |level, category, _id, _loc, message| {
                let mut f = sink.lock().expect("ort log poisoned");
                let _ = writeln!(f, "[{tag}] {level:?} {category}: {message}");
            }))
            .map_err(|e| anyhow!("{e}"))?;
    }
    builder
        .commit_from_file(model)
        .map_err(|e| anyhow!("{}: {e}", model.display()))
}

fn provider_for(device: Device) -> Result<Provider> {
    match device {
        Device::Cpu => Ok(Provider::Cpu),
        Device::WebGpu | Device::Auto => Ok(Provider::WebGpu),
        other => bail!("spike supports --device webgpu|cpu, not {other}"),
    }
}

/// Prints a model's inputs and outputs (shape discovery).
pub fn inspect(env: &Environment, model: &Path) -> Result<()> {
    let session = open(env, Provider::Cpu, 1, model, None)?;
    println!("{}", model.display());
    for i in session.inputs() {
        println!("  in  {} {}", i.name(), i.dtype());
    }
    for o in session.outputs() {
        println!("  out {} {}", o.name(), o.dtype());
    }
    Ok(())
}

/// What to load: the detector kind and how to run everything.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub kind: Kind,
    pub device: Device,
    pub threads: usize,
    pub beams: usize,
    /// Koharu: onomatopoeia become OCR blocks too.
    pub include_sfx: bool,
}

/// Detector kind plus the shared manga-ocr.
pub struct Spike {
    kind: Kind,
    block: Option<BlockModel>,
    ctd: Option<Detector>,
    recognizer: Recognizer,
    include_sfx: bool,
}

impl Spike {
    /// Loads manga-ocr and CTD from `models_dir` and the block model from
    /// `det_models`, all on `device`.
    pub fn load(
        opts: &Options,
        models_dir: &Path,
        det_models: &Path,
        log: Option<&OrtLog>,
    ) -> Result<(Self, Provider)> {
        let Options {
            kind,
            device,
            threads,
            beams,
            include_sfx,
        } = *opts;
        let env = device::environment()?;
        let provider = provider_for(device)?;
        let block = match kind.file() {
            Some(file) => {
                let session = open(&env, provider, threads, &det_models.join(file), log)?;
                Some(BlockModel::new(kind, session)?)
            }
            None => None,
        };
        let ctd = if matches!(kind, Kind::Ctd | Kind::OgkaluCtd) {
            let session = open(
                &env,
                provider,
                threads,
                &models_dir.join(engine_models::CTD),
                log,
            )?;
            Some(Detector::new(session))
        } else {
            None
        };
        let encoder = device::open(
            &env,
            provider,
            threads,
            &models_dir.join(engine_models::ENCODER),
        )?;
        let decoder = device::open(
            &env,
            provider,
            threads,
            &models_dir.join(engine_models::DECODER),
        )?;
        let recognizer = Recognizer::new(
            encoder,
            decoder,
            &models_dir.join(engine_models::VOCAB),
            beams,
        )
        .context("loading manga-ocr")?;
        Ok((
            Self {
                kind,
                block,
                ctd,
                recognizer,
                include_sfx,
            },
            provider,
        ))
    }

    /// Detects, orders and recognises one page.
    pub fn process(
        &mut self,
        img: &RgbImage,
        index: usize,
        mut on_crop: Option<CropHook<'_>>,
    ) -> Result<(PageResult, Stats, Diag)> {
        let start = Instant::now();
        let det_start = Instant::now();
        let mut model_ms = 0.0;
        let mut ctd_ms = 0.0;
        let mut detections = Vec::new();
        let mut ctd_det = None;
        if let Some(block) = self.block.as_mut() {
            let t = Instant::now();
            detections = block.detect(img)?;
            model_ms = ms(t);
        }
        if let Some(ctd) = self.ctd.as_mut() {
            let t = Instant::now();
            ctd_det = Some(ctd.detect(img)?);
            ctd_ms = ms(t);
        }
        let detect_ms = ms(det_start);

        // Blocks: CTD's own for `ctd`, else the block model's text classes.
        let (blocks, classes): (Vec<Cand>, Vec<(f32, &'static str)>) = match (&self.kind, &ctd_det)
        {
            (Kind::Ctd, Some(d)) => (
                d.blocks.clone(),
                d.blocks.iter().map(|c| (c.conf, "block")).collect(),
            ),
            _ => detections
                .iter()
                .filter(|d| self.kind_is_block(d.class))
                .map(|d| {
                    (
                        Cand {
                            bbox: d.bbox,
                            conf: d.score,
                        },
                        (d.score, d.class),
                    )
                })
                .unzip(),
        };
        let detection = Detection {
            blocks,
            lines: ctd_det.map(|d| d.lines).unwrap_or_default(),
            seg: None,
        };

        let order = reading_order(&detection, img.height() as f32);
        let rec_start = Instant::now();
        let mut regions = Vec::new();
        let mut region_diag = Vec::new();
        for (k, &bi) in order.iter().enumerate() {
            let block = &detection.blocks[bi];
            let crop = crop_block(img, &block.bbox);
            let rec = self.recognizer.recognise(&crop)?;
            if let Some(hook) = on_crop.as_mut() {
                hook(k, &crop, &rec.text)?;
            }
            if rec.text.is_empty() {
                continue;
            }
            // CTD lines only where the kind asks for them; else the aspect fallback.
            let lines = if matches!(self.kind, Kind::Ctd | Kind::OgkaluCtd) {
                lines_in(&detection, &block.bbox)
            } else {
                Vec::new()
            };
            regions.push(Region {
                id: regions.len() + 1,
                bbox: block.bbox.map(|v| v.round() as i32),
                vertical: is_vertical(&block.bbox, &lines),
                text: rec.text,
                conf: rec.conf,
                lines: lines.iter().map(|l| l.map(|v| v.round() as i32)).collect(),
                mask: None,
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                lobes: Vec::new(),
                role: None,
                style: None,
                split: None,
                placement: None,
            });
            region_diag.push(RegionDiag {
                id: regions.len(),
                score: classes[bi].0,
                class: classes[bi].1,
            });
        }
        let stats = Stats {
            detect_ms,
            recognise_ms: ms(rec_start),
            blocks: detection.blocks.len(),
        };
        let result = PageResult {
            index,
            w: img.width(),
            h: img.height(),
            ocr_version: OCR_VERSION,
            tuning: None,
            ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            regions,
            error: None,
        };
        let diag = Diag {
            regions: region_diag,
            detections,
            ctd_ms,
            model_ms,
        };
        Ok((result, stats, diag))
    }

    /// Class policy: which model classes become OCR blocks.
    fn kind_is_block(&self, class: &str) -> bool {
        match self.kind {
            Kind::Ogkalu | Kind::OgkaluFp16 | Kind::OgkaluCtd => {
                matches!(class, "text_bubble" | "text_free")
            }
            Kind::Koharu => class == "text" || (self.include_sfx && class == "onomatopoeia"),
            // `balloon` is the bubble outline, the rest are text classes.
            Kind::Ysg => class != "balloon",
            Kind::Ctd => false,
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
