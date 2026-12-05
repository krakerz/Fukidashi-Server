//! OCR engine: comic-text-detector finds the bubbles, manga-ocr reads them.

pub mod bubble;
pub mod detector;
pub mod device;
pub mod geom;
pub mod inpaint;
pub mod mask;
pub mod order;
pub mod recognizer;
pub mod text;

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result};
use image::{DynamicImage, RgbImage, imageops};
use serde::{Deserialize, Serialize};

use self::detector::Detector;
use self::device::Provider;
use self::geom::BBox;
use self::mask::Mask;
use self::order::{is_vertical, lines_in, reading_order};
use self::recognizer::Recognizer;
use crate::config::Device;
use crate::models;

/// Version of models plus pre/post-processing. Bump it whenever either changes:
/// it keys the disk cache and the app's cached results.
pub const OCR_VERSION: u32 = 6;

/// Beam width of manga-ocr decoding (the reference generation config).
pub const BEAMS: usize = 4;

/// Crop padding around a block before recognition.
const CROP_PAD: f32 = 0.05;

/// One recognised bubble. Boxes are `[l, t, r, b]` in source-image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Region {
    /// Reading order, from 1.
    pub id: usize,
    #[serde(rename = "box")]
    pub bbox: [i32; 4],
    pub vertical: bool,
    pub text: String,
    pub conf: f32,
    pub lines: Vec<[i32; 4]>,
    /// Text pixels inside `bbox`; absent when none were found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Mask>,
    /// Inscribed rectangle of the surrounding speech bubble, when detected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bubble: Option<[i32; 4]>,
}

/// Result of one page, exactly as the HTTP API returns it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageResult {
    pub index: usize,
    pub w: u32,
    pub h: u32,
    pub ocr_version: u32,
    pub ms: u64,
    pub regions: Vec<Region>,
    pub error: Option<String>,
}

impl PageResult {
    /// A failed page: no regions, never cached.
    pub fn failed(index: usize, code: &str) -> Self {
        Self {
            index,
            w: 0,
            h: 0,
            ocr_version: OCR_VERSION,
            ms: 0,
            regions: Vec::new(),
            error: Some(code.to_owned()),
        }
    }
}

/// Anything that can OCR a decoded page (the real engine, or a fake in tests).
pub trait PageRecognizer: Send + Sync {
    /// Reads one page; the result's `index` is 0 and set by the caller.
    ///
    /// # Errors
    /// Inference failed.
    fn recognize(&self, img: &DynamicImage) -> Result<PageResult>;
    fn ocr_version(&self) -> u32;
    /// Name of the execution provider in use.
    fn device(&self) -> &str;
}

/// Per-stage timings of one page, for the benchmark.
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub detect_ms: f64,
    pub recognise_ms: f64,
    pub blocks: usize,
}

/// Called per recognised block with its order, crop and text (benchmark crop dump).
pub type CropHook<'a> = &'a mut dyn FnMut(usize, &RgbImage, &str) -> Result<()>;

/// Detector plus recogniser; needs `&mut` because ONNX sessions do.
pub struct Pipeline {
    detector: Detector,
    recognizer: Recognizer,
}

impl Pipeline {
    /// Loads the three models from `models_dir` on `device`.
    ///
    /// # Errors
    /// A model file is missing or no execution provider works.
    pub fn load(
        models_dir: &Path,
        device: Device,
        threads: usize,
        beams: usize,
    ) -> Result<(Self, Provider)> {
        let env = device::environment()?;
        let (det_session, provider) =
            device::open_first(&env, device, threads, &models_dir.join(models::CTD))?;
        let encoder = device::open(&env, provider, threads, &models_dir.join(models::ENCODER))?;
        let decoder = device::open(&env, provider, threads, &models_dir.join(models::DECODER))?;
        let recognizer = Recognizer::new(encoder, decoder, &models_dir.join(models::VOCAB), beams)
            .context("loading manga-ocr")?;
        Ok((
            Self {
                detector: Detector::new(det_session),
                recognizer,
            },
            provider,
        ))
    }

    /// Detects, orders and recognises one page.
    ///
    /// # Errors
    /// Inference failed or produced non-finite values.
    pub fn process(
        &mut self,
        img: &RgbImage,
        index: usize,
        mut on_crop: Option<CropHook<'_>>,
    ) -> Result<(PageResult, Stats)> {
        let start = Instant::now();
        let det_start = Instant::now();
        let detection = self.detector.detect(img)?;
        let detect_ms = ms_since(det_start);

        let order = reading_order(&detection, img.height() as f32);
        let rec_start = Instant::now();
        let mut regions = Vec::new();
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
            let lines = lines_in(&detection, &block.bbox);
            // Glyphs the block box clips would stay under the mask erase.
            let bbox = round_box(&block.bbox);
            let bbox = detection.seg.as_ref().map_or(bbox, |seg| seg.fit_box(bbox));
            // The mask covers the rounded box the client sees.
            let mask = detection
                .seg
                .as_ref()
                .and_then(|seg| seg.region_mask(&bbox.map(|v| v as f32)));
            let bubble = bubble::detect_bubble(img, bbox, mask.as_ref());
            regions.push(Region {
                id: regions.len() + 1,
                bbox,
                vertical: is_vertical(&block.bbox, &lines),
                text: rec.text,
                conf: rec.conf,
                lines: lines.iter().map(round_box).collect(),
                mask,
                bubble,
            });
        }
        let stats = Stats {
            detect_ms,
            recognise_ms: ms_since(rec_start),
            blocks: detection.blocks.len(),
        };
        let result = PageResult {
            index,
            w: img.width(),
            h: img.height(),
            ocr_version: OCR_VERSION,
            ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            regions,
            error: None,
        };
        Ok((result, stats))
    }
}

/// The real engine: one pipeline behind a lock, so pages run one at a time.
pub struct Engine {
    pipeline: Mutex<Pipeline>,
    provider: Provider,
}

impl Engine {
    /// Loads the models and picks the execution provider.
    ///
    /// # Errors
    /// See [`Pipeline::load`].
    pub fn load(models_dir: &Path, device: Device, threads: Option<usize>) -> Result<Self> {
        let threads = threads.unwrap_or_else(default_threads);
        let (pipeline, provider) = Pipeline::load(models_dir, device, threads, BEAMS)?;
        Ok(Self {
            pipeline: Mutex::new(pipeline),
            provider,
        })
    }
}

impl Engine {
    /// The execution provider the models run on.
    pub fn provider(&self) -> Provider {
        self.provider
    }
}

impl PageRecognizer for Engine {
    fn recognize(&self, img: &DynamicImage) -> Result<PageResult> {
        let rgb = img.to_rgb8();
        let mut pipeline = self.pipeline.lock().expect("pipeline lock poisoned");
        pipeline.process(&rgb, 0, None).map(|(result, _)| result)
    }

    fn ocr_version(&self) -> u32 {
        OCR_VERSION
    }

    fn device(&self) -> &str {
        self.provider.as_str()
    }
}

/// Half the logical CPUs, at least 1.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(1))
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

pub fn crop_block(img: &RgbImage, b: &BBox) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return RgbImage::new(0, 0);
    }
    let (bw, bh) = ((b[2] - b[0]).max(0.0), (b[3] - b[1]).max(0.0));
    let l = ((b[0] - bw * CROP_PAD).max(0.0) as u32).min(w - 1);
    let t = ((b[1] - bh * CROP_PAD).max(0.0) as u32).min(h - 1);
    let r = ((b[2] + bw * CROP_PAD).ceil().max(0.0) as u32).min(w);
    let btm = ((b[3] + bh * CROP_PAD).ceil().max(0.0) as u32).min(h);
    let cw = r.saturating_sub(l).max(1).min(w - l);
    let ch = btm.saturating_sub(t).max(1).min(h - t);
    imageops::crop_imm(img, l, t, cw, ch).to_image()
}

fn round_box(b: &BBox) -> [i32; 4] {
    b.map(|v| v.round() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_is_padded_and_clamped() {
        let img = RgbImage::new(100, 100);
        let c = crop_block(&img, &[10.0, 10.0, 30.0, 30.0]);
        assert_eq!((c.width(), c.height()), (22, 22));
        let edge = crop_block(&img, &[0.0, 0.0, 100.0, 100.0]);
        assert_eq!((edge.width(), edge.height()), (100, 100));
    }

    #[test]
    fn crop_handles_empty_and_degenerate_boxes() {
        let empty = RgbImage::new(0, 0);
        let c = crop_block(&empty, &[0.0, 0.0, 10.0, 10.0]);
        assert_eq!((c.width(), c.height()), (0, 0));

        let img = RgbImage::new(100, 100);
        let oob = crop_block(&img, &[200.0, 200.0, 300.0, 300.0]);
        assert_eq!((oob.width(), oob.height()), (1, 1));

        let neg = crop_block(&img, &[-20.0, -10.0, -5.0, -2.0]);
        assert_eq!((neg.width(), neg.height()), (1, 1));

        let inverted = crop_block(&img, &[50.0, 50.0, 10.0, 10.0]);
        assert_eq!((inverted.width(), inverted.height()), (1, 1));
    }

    #[test]
    fn page_result_json_shape() {
        let r = PageResult::failed(3, "unsupported_image");
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["index"], 3);
        assert_eq!(v["error"], "unsupported_image");
        assert!(v["regions"].as_array().unwrap().is_empty());
        let region = Region {
            id: 1,
            bbox: [1, 2, 3, 4],
            vertical: true,
            text: "あ".into(),
            conf: 0.5,
            lines: vec![],
            mask: None,
            bubble: None,
        };
        let v = serde_json::to_value(&region).unwrap();
        assert_eq!(v["box"][3], 4);
        assert!(v.get("mask").is_none());
        assert!(v.get("bubble").is_none());
    }
}
