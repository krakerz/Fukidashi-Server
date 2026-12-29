//! OCR engine: comic-text-detector finds the bubbles, manga-ocr reads them.

pub mod bubble;
pub mod bubble_det;
pub mod classify;
pub mod detector;
pub mod device;
pub mod geom;
pub mod inpaint;
pub mod mask;
pub mod order;
pub mod recognizer;
pub mod text;

use std::path::Path;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use image::{DynamicImage, RgbImage, imageops};
use serde::{Deserialize, Serialize};

use self::bubble::{BubbleTrace, LobeTrace};
use self::bubble_det::{BubbleDetection, BubbleDetector};
pub use self::classify::{RegionClassifier, RegionPlacement, RegionRole, RegionSplit, RegionStyle};
use self::detector::Detector;
use self::device::Provider;
use self::geom::BBox;
use self::mask::Mask;
use self::order::{is_vertical, lines_in, reading_order};
use self::recognizer::Recognizer;
use crate::config::Device;
use crate::layout::{SharedLayout, TraceTuning};
use crate::models;

/// Version of models plus pre/post-processing. Bump it whenever either changes:
/// it keys the disk cache and the app's cached results.
pub const OCR_VERSION: u32 = 14;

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
    /// Inscribed rectangle of the surrounding speech bubble, when detected; contains `bbox`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bubble: Option<[i32; 4]>,
    /// Bounding box of the traced bubble interior (only with `bubble`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<[i32; 4]>,
    /// Horizontal `[l, r]` interior spans sampled across `outline` height (only with `bubble`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contour: Vec<[i32; 2]>,
    /// Without a bubble: the text box widened over plain light background only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<[i32; 4]>,
    /// Lobes of a joined bubble with their own source text, in reading order (at least 2, or empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lobes: Vec<Lobe>,
    /// Semantic role predicted by the optional region classifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<RegionRole>,
    /// Visual lettering style predicted by the optional region classifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<RegionStyle>,
    /// Crop-level split prediction from the optional region classifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<RegionSplit>,
    /// Text placement relative to its bubble, predicted by the optional region classifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<RegionPlacement>,
}

/// One lobe of a joined bubble. Boxes are `[l, t, r, b]` in source-image pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lobe {
    /// Union of the region's lines inside this lobe.
    #[serde(rename = "box")]
    pub bbox: [i32; 4],
    /// Inscribed rectangle of the lobe.
    pub bubble: [i32; 4],
    /// Bounding box of the lobe's traced interior.
    pub outline: [i32; 4],
    /// Source text read from this lobe's lines.
    pub text: String,
}

/// Result of one page, exactly as the HTTP API returns it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageResult {
    pub index: usize,
    pub w: u32,
    pub h: u32,
    pub ocr_version: u32,
    /// Hash of non-default tracing settings; a cached result only counts when it matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuning: Option<String>,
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
            tuning: None,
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
    /// Key of the current tracing settings (`None` at defaults); see [`PageResult::tuning`].
    fn tuning_key(&self) -> Option<String> {
        None
    }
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
    bubble_detector: Option<BubbleDetector>,
    recognizer: Recognizer,
    classifier: Option<Arc<dyn RegionClassifier>>,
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
        Self::load_with(
            models_dir,
            device,
            threads,
            beams,
            device::OrtTuning::default(),
            Arc::new(AtomicUsize::new(1)),
        )
    }

    /// Loads the models with explicit [`device::OrtTuning`] and `manga-ocr` encoder batch size.
    ///
    /// # Errors
    /// A model file is missing or no execution provider works.
    pub fn load_with(
        models_dir: &Path,
        device: Device,
        threads: usize,
        beams: usize,
        tuning: device::OrtTuning,
        mocr_batch_size: Arc<AtomicUsize>,
    ) -> Result<(Self, Provider)> {
        let env = device::environment()?;
        let (det_session, provider) =
            device::open_first_with(&env, device, threads, &models_dir.join(models::CTD), tuning)?;
        let bubble_path = models_dir.join(models::BUBBLE_DET);
        let load_bubble = || {
            if !bubble_path.is_file() {
                return None;
            }
            match device::open_first_with(&env, device, threads, &bubble_path, tuning) {
                Ok((sess, _)) => Some(BubbleDetector::new(sess)),
                Err(e) => {
                    tracing::warn!(
                        path = %bubble_path.display(),
                        error = %format!("{e:#}"),
                        "bubble detector did not load; continuing without it"
                    );
                    None
                }
            }
        };
        let (encoder, decoder, bubble_detector) = if tuning.parallel_load {
            std::thread::scope(|s| {
                let enc_h = s.spawn(|| {
                    device::open_with(
                        &env,
                        provider,
                        threads,
                        &models_dir.join(models::ENCODER),
                        tuning,
                    )
                });
                let dec_h = s.spawn(|| {
                    device::open_with(
                        &env,
                        provider,
                        threads,
                        &models_dir.join(models::DECODER),
                        tuning,
                    )
                });
                let bub_h = s.spawn(load_bubble);
                let encoder = enc_h
                    .join()
                    .map_err(|_| anyhow::anyhow!("encoder loader thread panicked"))??;
                let decoder = dec_h
                    .join()
                    .map_err(|_| anyhow::anyhow!("decoder loader thread panicked"))??;
                let bubble_detector = bub_h
                    .join()
                    .map_err(|_| anyhow::anyhow!("bubble detector loader thread panicked"))?;
                Ok::<_, anyhow::Error>((encoder, decoder, bubble_detector))
            })?
        } else {
            let encoder = device::open_with(
                &env,
                provider,
                threads,
                &models_dir.join(models::ENCODER),
                tuning,
            )?;
            let decoder = device::open_with(
                &env,
                provider,
                threads,
                &models_dir.join(models::DECODER),
                tuning,
            )?;
            (encoder, decoder, load_bubble())
        };
        let recognizer = Recognizer::new(encoder, decoder, &models_dir.join(models::VOCAB), beams)
            .context("loading manga-ocr")?
            .with_encoder_batch_size(mocr_batch_size);
        Ok((
            Self {
                detector: Detector::new(det_session),
                bubble_detector,
                recognizer,
                classifier: None,
            },
            provider,
        ))
    }

    /// Attaches an optional region classifier to run after OCR on each page.
    #[must_use]
    pub fn with_classifier(mut self, classifier: Option<Arc<dyn RegionClassifier>>) -> Self {
        self.classifier = classifier;
        self
    }

    /// Detects, orders and recognises one page.
    ///
    /// # Errors
    /// Inference failed or produced non-finite values.
    pub fn process(
        &mut self,
        img: &RgbImage,
        index: usize,
        tuning: &TraceTuning,
        mut on_crop: Option<CropHook<'_>>,
    ) -> Result<(PageResult, Stats)> {
        let start = Instant::now();
        let det_start = Instant::now();
        let mut detection = self.detector.detect(img)?;
        let bubble_det: Option<BubbleDetection> =
            self.bubble_detector
                .as_mut()
                .and_then(|bd| match bd.detect(img) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        tracing::warn!(error = %format!("{e:#}"), "bubble detector failed on page");
                        None
                    }
                });
        let mut blocks: Vec<(geom::Cand, bool)> = Vec::with_capacity(detection.blocks.len());
        if let Some(bd) = bubble_det.as_ref() {
            for block in detection.blocks.drain(..) {
                if let Some(subs) = bd.split_block(&block.bbox) {
                    for sub in subs {
                        blocks.push((
                            geom::Cand {
                                bbox: sub,
                                conf: block.conf,
                            },
                            true,
                        ));
                    }
                } else {
                    blocks.push((block, false));
                }
            }
        } else {
            for block in detection.blocks.drain(..) {
                blocks.push((block, false));
            }
        }
        if let Some(classifier) = self.classifier.as_deref() {
            let unsplit_indices: Vec<usize> = blocks
                .iter()
                .enumerate()
                .filter_map(|(i, (_, already_split))| (!already_split).then_some(i))
                .collect();
            if !unsplit_indices.is_empty() {
                let unsplit_boxes: Vec<[u32; 4]> = unsplit_indices
                    .iter()
                    .map(|&i| {
                        round_box(&blocks[i].0.bbox).map(|v| u32::try_from(v.max(0)).unwrap_or(0))
                    })
                    .collect();
                let preds = classifier.classify(img, &unsplit_boxes);
                let mut split_by_idx: Vec<Option<RegionSplit>> = vec![None; blocks.len()];
                for (idx, pred) in unsplit_indices.into_iter().zip(preds) {
                    split_by_idx[idx] = pred.split;
                }
                let mut expanded = Vec::with_capacity(blocks.len());
                for ((block, _), pred_split) in blocks.into_iter().zip(split_by_idx) {
                    if let Some(split) = pred_split
                        && let Some(subs) =
                            split_block_by_lines(&lines_in(&detection, &block.bbox), split)
                    {
                        for sub in subs {
                            expanded.push(geom::Cand {
                                bbox: sub,
                                conf: block.conf,
                            });
                        }
                    } else {
                        expanded.push(block);
                    }
                }
                detection.blocks = expanded;
            } else {
                detection.blocks = blocks.into_iter().map(|(b, _)| b).collect();
            }
        } else {
            detection.blocks = blocks.into_iter().map(|(b, _)| b).collect();
        }
        detection.blocks = geom::drop_contained(detection.blocks, 0.8);
        let detect_ms = ms_since(det_start);

        let order = reading_order(&detection, img.height() as f32);
        let rec_start = Instant::now();
        let crops: Vec<RgbImage> = order
            .iter()
            .map(|&bi| crop_block(img, &detection.blocks[bi].bbox))
            .collect();
        let recs = self.recognizer.recognise_batch(&crops)?;
        let mut regions = Vec::new();
        for (k, ((&bi, crop), rec)) in order.iter().zip(crops.iter()).zip(recs).enumerate() {
            let block = &detection.blocks[bi];
            if let Some(hook) = on_crop.as_mut() {
                hook(k, crop, &rec.text)?;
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
            let line_boxes: Vec<[i32; 4]> = lines.iter().map(round_box).collect();
            let ml_bubble = bubble_det
                .as_ref()
                .and_then(|bd| bd.match_bubble(&block.bbox))
                .map(|b| round_box(&b));
            let mut trace =
                bubble::trace_bubble_with_lines(img, bbox, mask.as_ref(), &line_boxes, tuning);
            let ml_covers_bbox = ml_bubble.is_some_and(|ml| {
                const MARGIN: i32 = 12;
                bbox[0] >= ml[0] - MARGIN
                    && bbox[1] >= ml[1] - MARGIN
                    && bbox[2] <= ml[2] + MARGIN
                    && bbox[3] <= ml[3] + MARGIN
            });
            let bled_outside_ml = trace.lobes.len() < 2
                && ml_covers_bbox
                && trace.rect.zip(ml_bubble).is_some_and(|(tr, ml)| {
                    const TOL: i32 = 6;
                    tr[0] < ml[0] - TOL
                        || tr[1] < ml[1] - TOL
                        || tr[2] > ml[2] + TOL
                        || tr[3] > ml[3] + TOL
                });
            if (trace.rect.is_none() || bled_outside_ml)
                && ml_covers_bbox
                && let Some(clamped) = ml_bubble
            {
                trace = bubble::trace_bubble_clamped(
                    img,
                    bbox,
                    mask.as_ref(),
                    &line_boxes,
                    tuning,
                    clamped,
                );
            }
            let vertical = is_vertical(&block.bbox, &lines);
            let lobes = self.read_lobes(img, &trace, &lines, vertical)?;
            if lobes.is_empty()
                && trace
                    .rect
                    .is_some_and(|r| !bubble::rect_covers_box(r, bbox))
            {
                trace.rect = None;
                trace.outline = None;
                trace.contour.clear();
            }
            regions.push(Region {
                id: regions.len() + 1,
                bbox,
                vertical,
                text: rec.text,
                conf: rec.conf,
                lines: line_boxes,
                mask,
                bubble: trace.rect,
                outline: trace.outline,
                contour: trace.contour,
                room: trace.room,
                lobes,
                role: None,
                style: None,
                split: None,
                placement: None,
            });
        }
        let boxes: Vec<[i32; 4]> = regions.iter().map(|r| r.bbox).collect();
        let mut rooms: Vec<Option<[i32; 4]>> = regions.iter().map(|r| r.room).collect();
        bubble::clamp_sibling_rooms(&boxes, &mut rooms);
        for (region, room) in regions.iter_mut().zip(rooms) {
            region.room = room;
        }
        if let Some(classifier) = self.classifier.as_deref() {
            apply_classifier(classifier, img, &mut regions);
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
            tuning: None,
            ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            regions,
            error: None,
        };
        Ok((result, stats))
    }

    /// Reads each lobe of a joined bubble from its own lines. Empty (no split) when
    /// the bubble has no lobes, a line cannot be assigned to one lobe, or a lobe's
    /// text is empty.
    fn read_lobes(
        &mut self,
        img: &RgbImage,
        trace: &BubbleTrace,
        lines: &[BBox],
        vertical: bool,
    ) -> Result<Vec<Lobe>> {
        let Some(groups) =
            assign_lines(&trace.lobes, lines).or_else(|| split_disjoint_lobes(&trace.lobes, lines))
        else {
            return Ok(Vec::new());
        };
        let mut lobes = Vec::with_capacity(groups.len());
        for (lobe, group) in trace.lobes.iter().zip(&groups) {
            let union = union_box(group);
            let bbox = round_box(&union);
            if !lobe_rect_covers_box(lobe.rect, bbox) {
                return Ok(Vec::new());
            }
            let text = self
                .recognizer
                .recognise(&crop_block(img, &union))?
                .text
                .trim()
                .to_owned();
            if text.is_empty() {
                return Ok(Vec::new());
            }
            lobes.push(Lobe {
                bbox,
                bubble: lobe.rect,
                outline: lobe.outline,
                text,
            });
        }
        // Lobes come out top to bottom or right to left; horizontal text reads
        // side-by-side lobes left to right.
        if !vertical && !is_stacked(&trace.lobes) {
            lobes.reverse();
        }
        Ok(lobes)
    }
}

/// Whether `rect` covers at least 50% of `bbox` area (prevents placing a lobe
/// into a leaked pocket with little or no overlap with its text).
fn lobe_rect_covers_box(rect: [i32; 4], bbox: [i32; 4]) -> bool {
    let box_w = (bbox[2] - bbox[0]).max(0) as i64;
    let box_h = (bbox[3] - bbox[1]).max(0) as i64;
    let box_area = box_w * box_h;
    if box_area <= 0 {
        return false;
    }
    let iw = (rect[2].min(bbox[2]) - rect[0].max(bbox[0])).max(0) as i64;
    let ih = (rect[3].min(bbox[3]) - rect[1].max(bbox[1])).max(0) as i64;
    iw * ih * 2 >= box_area
}

/// Whether the lobes sit one above the other (else side by side).
fn is_stacked(lobes: &[LobeTrace]) -> bool {
    let (first, last) = (lobes[0].outline, lobes[lobes.len() - 1].outline);
    let dx = (first[0] + first[2] - last[0] - last[2]).abs();
    let dy = (first[1] + first[3] - last[1] - last[3]).abs();
    dy >= dx
}

/// Share of a line's length along the split axis that may reach into another lobe.
const LINE_SPILL_MAX: f32 = 0.25;

/// Groups `lines` by the lobe whose outline holds the line centre. `None` when
/// there are fewer than two lobes, a lobe gets no line, or a line crosses into
/// another lobe's band by more than [`LINE_SPILL_MAX`] of its length.
fn assign_lines(lobes: &[LobeTrace], lines: &[BBox]) -> Option<Vec<Vec<BBox>>> {
    if lobes.len() < 2 {
        return None;
    }
    let stacked = is_stacked(lobes);
    let mut groups = vec![Vec::new(); lobes.len()];
    for line in lines {
        let (cx, cy) = geom::center(line);
        let owner = lobes.iter().position(|l| {
            let o = l.outline.map(|v| v as f32);
            cx >= o[0] && cx <= o[2] && cy >= o[1] && cy <= o[3]
        })?;
        let (lo, hi) = if stacked {
            (line[1], line[3])
        } else {
            (line[0], line[2])
        };
        let len = (hi - lo).max(1.0);
        for other in lobes
            .iter()
            .enumerate()
            .filter_map(|(k, o)| (k != owner).then_some(o))
        {
            let (s, e) = if stacked {
                (other.outline[1] as f32, other.outline[3] as f32)
            } else {
                (other.outline[0] as f32, other.outline[2] as f32)
            };
            if (hi.min(e) - lo.max(s)).max(0.0) > LINE_SPILL_MAX * len {
                return None;
            }
        }
        groups[owner].push(*line);
    }
    groups.iter().all(|g| !g.is_empty()).then_some(groups)
}

/// Fallback for physically disconnected bubbles (e.g. separated by a dark panel
/// border) where CTD merged a line across the gap: clips `lines` to each lobe's
/// outline when consecutive lobes have a strict >=1 px gap along the split axis.
fn split_disjoint_lobes(lobes: &[LobeTrace], lines: &[BBox]) -> Option<Vec<Vec<BBox>>> {
    if lobes.len() < 2 || lines.is_empty() {
        return None;
    }
    let stacked = is_stacked(lobes);
    let separated = lobes.windows(2).all(|w| {
        if stacked {
            w[0].outline[3] < w[1].outline[1]
        } else {
            w[1].outline[2] < w[0].outline[0]
        }
    });
    if !separated {
        return None;
    }
    let mut groups = Vec::with_capacity(lobes.len());
    for lobe in lobes {
        let o = lobe.outline.map(|v| v as f32);
        let clipped: Vec<BBox> = lines
            .iter()
            .filter_map(|ln| {
                let b = [
                    ln[0].max(o[0]),
                    ln[1].max(o[1]),
                    ln[2].min(o[2]),
                    ln[3].min(o[3]),
                ];
                (b[2] - b[0] >= 4.0 && b[3] - b[1] >= 4.0).then_some(b)
            })
            .collect();
        if clipped.is_empty() {
            return None;
        }
        groups.push(clipped);
    }
    Some(groups)
}

fn union_box(boxes: &[BBox]) -> BBox {
    boxes
        .iter()
        .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |u, b| {
            [
                u[0].min(b[0]),
                u[1].min(b[1]),
                u[2].max(b[2]),
                u[3].max(b[3]),
            ]
        })
}

/// The real engine: one pipeline behind a lock, so pages run one at a time.
pub struct Engine {
    pipeline: Mutex<Pipeline>,
    provider: Provider,
    layout: SharedLayout,
}

impl Engine {
    /// Loads the models and picks the execution provider.
    ///
    /// # Errors
    /// See [`Pipeline::load`].
    pub fn load(
        models_dir: &Path,
        device: Device,
        threads: Option<usize>,
        layout: SharedLayout,
    ) -> Result<Self> {
        Self::load_with(
            models_dir,
            device,
            threads,
            layout,
            device::OrtTuning::default(),
            Arc::new(AtomicUsize::new(1)),
        )
    }

    /// Loads the models with explicit [`device::OrtTuning`] and `manga-ocr` encoder batch size.
    ///
    /// # Errors
    /// See [`Pipeline::load_with`].
    pub fn load_with(
        models_dir: &Path,
        device: Device,
        threads: Option<usize>,
        layout: SharedLayout,
        tuning: device::OrtTuning,
        mocr_batch_size: Arc<AtomicUsize>,
    ) -> Result<Self> {
        let threads = threads.unwrap_or_else(default_threads);
        let (pipeline, provider) =
            Pipeline::load_with(models_dir, device, threads, BEAMS, tuning, mocr_batch_size)?;
        Ok(Self {
            pipeline: Mutex::new(pipeline),
            provider,
            layout,
        })
    }
}

impl Engine {
    /// The execution provider the models run on.
    pub fn provider(&self) -> Provider {
        self.provider
    }

    /// Attaches an optional region classifier to the underlying pipeline.
    #[must_use]
    pub fn with_classifier(self, classifier: Option<Arc<dyn RegionClassifier>>) -> Self {
        let mut pipeline = self.pipeline.lock().expect("pipeline lock poisoned");
        pipeline.classifier = classifier;
        drop(pipeline);
        self
    }
}

impl PageRecognizer for Engine {
    fn recognize(&self, img: &DynamicImage) -> Result<PageResult> {
        let rgb = img.to_rgb8();
        let mut pipeline = self.pipeline.lock().expect("pipeline lock poisoned");
        let tuning = *self.layout.read().expect("lock poisoned");
        let (mut result, _) = pipeline.process(&rgb, 0, &tuning.trace, None)?;
        result.tuning = tuning.ocr_key();
        Ok(result)
    }

    fn tuning_key(&self) -> Option<String> {
        self.layout.read().expect("lock poisoned").ocr_key()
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

fn apply_classifier(classifier: &dyn RegionClassifier, img: &RgbImage, regions: &mut [Region]) {
    if regions.is_empty() {
        return;
    }
    let u32_boxes: Vec<[u32; 4]> = regions
        .iter()
        .map(|r| r.bbox.map(|v| u32::try_from(v.max(0)).unwrap_or(0)))
        .collect();
    let preds = classifier.classify(img, &u32_boxes);
    for (region, pred) in regions.iter_mut().zip(preds) {
        region.role = pred.role;
        region.style = pred.style;
        region.split = pred.split;
        region.placement = pred.placement;
    }
}

/// Splits a block's CTD lines into two sub-boxes along the largest positive gap on
/// the classifier's predicted split axis (`SplitV` = X, `SplitH` = Y).
fn split_block_by_lines(lines: &[BBox], split: RegionSplit) -> Option<[BBox; 2]> {
    let axis = match split {
        RegionSplit::Single => return None,
        RegionSplit::SplitV => 0,
        RegionSplit::SplitH => 1,
    };
    if lines.len() < 2 {
        return None;
    }
    let mut sorted = lines.to_vec();
    sorted.sort_by(|a, b| {
        let ca = (a[axis] + a[axis + 2]) * 0.5;
        let cb = (b[axis] + b[axis + 2]) * 0.5;
        ca.total_cmp(&cb)
    });

    let n = sorted.len();
    let mut prefix_max = vec![f32::NEG_INFINITY; n];
    let mut cur_max = f32::NEG_INFINITY;
    for (i, b) in sorted.iter().enumerate() {
        cur_max = cur_max.max(b[axis + 2]);
        prefix_max[i] = cur_max;
    }
    let mut suffix_min = vec![f32::INFINITY; n];
    let mut cur_min = f32::INFINITY;
    for (i, b) in sorted.iter().enumerate().rev() {
        cur_min = cur_min.min(b[axis]);
        suffix_min[i] = cur_min;
    }

    let mut best_k = None;
    let mut best_gap = 0.0f32;
    for k in 1..n {
        let gap = suffix_min[k] - prefix_max[k - 1];
        if gap > best_gap {
            best_gap = gap;
            best_k = Some(k);
        }
    }
    let k = best_k?;
    Some([union_box(&sorted[..k]), union_box(&sorted[k..])])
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
            outline: None,
            contour: Vec::new(),
            room: None,
            lobes: Vec::new(),
            role: None,
            style: None,
            split: None,
            placement: None,
        };
        let v = serde_json::to_value(&region).unwrap();
        assert_eq!(v["box"][3], 4);
        assert!(v.get("mask").is_none());
        assert!(v.get("bubble").is_none());
        assert!(v.get("outline").is_none() && v.get("room").is_none());
        assert!(v.get("lobes").is_none());
        assert!(
            v.get("role").is_none()
                && v.get("style").is_none()
                && v.get("split").is_none()
                && v.get("placement").is_none()
        );
        assert!(serde_json::to_value(&r).unwrap().get("tuning").is_none());
    }

    #[test]
    fn mock_classifier_populates_and_serializes_snake_case() {
        use self::classify::RegionClassification;

        struct MockClassifier;
        impl RegionClassifier for MockClassifier {
            fn classify(&self, _page: &RgbImage, boxes: &[[u32; 4]]) -> Vec<RegionClassification> {
                boxes
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        if i == 0 {
                            RegionClassification {
                                role: Some(RegionRole::Sfx),
                                role_conf: 0.9,
                                style: Some(RegionStyle::BrushSfx),
                                style_conf: 0.85,
                                split: Some(RegionSplit::Single),
                                split_conf: 0.92,
                                placement: Some(RegionPlacement::Borderless),
                                placement_conf: 0.88,
                            }
                        } else {
                            RegionClassification {
                                role: Some(RegionRole::Dialogue),
                                role_conf: 0.95,
                                style: Some(RegionStyle::Shout),
                                style_conf: 0.8,
                                split: Some(RegionSplit::SplitV),
                                split_conf: 0.9,
                                placement: Some(RegionPlacement::LeakedOrClipped),
                                placement_conf: 0.84,
                            }
                        }
                    })
                    .collect()
            }
        }

        let img = RgbImage::new(100, 100);
        let mut regions = vec![
            Region {
                id: 1,
                bbox: [10, 10, 40, 40],
                vertical: false,
                text: "ドカーン".into(),
                conf: 0.9,
                lines: vec![],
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
            },
            Region {
                id: 2,
                bbox: [50, 50, 80, 80],
                vertical: true,
                text: "おい".into(),
                conf: 0.9,
                lines: vec![],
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
            },
        ];

        apply_classifier(&MockClassifier, &img, &mut regions);
        assert_eq!(regions[0].role, Some(RegionRole::Sfx));
        assert_eq!(regions[0].style, Some(RegionStyle::BrushSfx));
        assert_eq!(regions[0].split, Some(RegionSplit::Single));
        assert_eq!(regions[0].placement, Some(RegionPlacement::Borderless));
        assert_eq!(regions[1].role, Some(RegionRole::Dialogue));
        assert_eq!(regions[1].style, Some(RegionStyle::Shout));
        assert_eq!(regions[1].split, Some(RegionSplit::SplitV));
        assert_eq!(regions[1].placement, Some(RegionPlacement::LeakedOrClipped));

        let v0 = serde_json::to_value(&regions[0]).unwrap();
        assert_eq!(v0["role"], "sfx");
        assert_eq!(v0["style"], "brush_sfx");
        assert_eq!(v0["split"], "single");
        assert_eq!(v0["placement"], "borderless");
        let v1 = serde_json::to_value(&regions[1]).unwrap();
        assert_eq!(v1["role"], "dialogue");
        assert_eq!(v1["style"], "shout");
        assert_eq!(v1["split"], "split_v");
        assert_eq!(v1["placement"], "leaked_or_clipped");
    }

    #[test]
    fn split_block_by_lines_splits_v_and_h_and_ignores_overlapping() {
        let side_by_side = [
            [10.0, 20.0, 30.0, 80.0],
            [35.0, 20.0, 50.0, 80.0],
            [90.0, 25.0, 110.0, 85.0],
        ];
        assert!(split_block_by_lines(&side_by_side, RegionSplit::Single).is_none());
        let [left, right] = split_block_by_lines(&side_by_side, RegionSplit::SplitV).unwrap();
        assert_eq!(left, [10.0, 20.0, 50.0, 80.0]);
        assert_eq!(right, [90.0, 25.0, 110.0, 85.0]);

        let stacked = [[20.0, 10.0, 80.0, 30.0], [20.0, 90.0, 80.0, 110.0]];
        let [top, bottom] = split_block_by_lines(&stacked, RegionSplit::SplitH).unwrap();
        assert_eq!(top, [20.0, 10.0, 80.0, 30.0]);
        assert_eq!(bottom, [20.0, 90.0, 80.0, 110.0]);

        let overlapping = [[10.0, 20.0, 40.0, 80.0], [30.0, 20.0, 60.0, 80.0]];
        assert!(split_block_by_lines(&overlapping, RegionSplit::SplitV).is_none());
    }

    fn lobe(outline: [i32; 4]) -> LobeTrace {
        LobeTrace {
            rect: outline,
            outline,
        }
    }

    #[test]
    fn lines_go_to_their_lobe() {
        let lobes = [lobe([0, 0, 100, 100]), lobe([0, 120, 100, 220])];
        let lines = [[10.0, 10.0, 30.0, 90.0], [50.0, 130.0, 70.0, 210.0]];
        let groups = assign_lines(&lobes, &lines).expect("groups");
        assert_eq!(groups, vec![vec![lines[0]], vec![lines[1]]]);
    }

    #[test]
    fn no_split_when_a_line_crosses_or_a_lobe_is_empty() {
        let lobes = [lobe([0, 0, 100, 100]), lobe([0, 120, 100, 220])];
        // The second line reaches 60 px into the first lobe.
        let crossing = [[10.0, 10.0, 30.0, 90.0], [50.0, 40.0, 70.0, 160.0]];
        assert!(assign_lines(&lobes, &crossing).is_none());
        assert!(assign_lines(&lobes, &[[10.0, 10.0, 30.0, 90.0]]).is_none());
        assert!(assign_lines(&lobes[..1], &crossing).is_none());
    }

    #[test]
    fn disjoint_lobes_clip_merged_line() {
        let lobes = [lobe([0, 0, 100, 100]), lobe([0, 120, 100, 220])];
        let merged = [[20.0, 20.0, 80.0, 200.0]];
        let groups = split_disjoint_lobes(&lobes, &merged).expect("disjoint clip");
        assert_eq!(
            groups,
            vec![
                vec![[20.0, 20.0, 80.0, 100.0]],
                vec![[20.0, 120.0, 80.0, 200.0]]
            ]
        );

        // Touching lobes (no gap) must not split a crossing line.
        let touching = [lobe([0, 0, 100, 100]), lobe([0, 100, 100, 220])];
        assert!(split_disjoint_lobes(&touching, &merged).is_none());
    }

    #[test]
    fn side_by_side_lobes_are_not_stacked() {
        assert!(!is_stacked(&[
            lobe([120, 0, 220, 100]),
            lobe([0, 0, 100, 100])
        ]));
        assert!(is_stacked(&[
            lobe([0, 0, 100, 100]),
            lobe([0, 120, 100, 220])
        ]));
    }

    #[test]
    fn lobe_overlap_invariant_rejects_leaked_pocket() {
        // Region 2 Lobe 0: box=[609, 207, 653, 324], leaked rect=[348, 160, 562, 215] -> 0 overlap.
        assert!(!lobe_rect_covers_box(
            [348, 160, 562, 215],
            [609, 207, 653, 324]
        ));
        // Valid lobe: Region 2 Lobe 1: rect=[474, 385, 575, 551], box=[481, 393, 573, 536].
        assert!(lobe_rect_covers_box(
            [474, 385, 575, 551],
            [481, 393, 573, 536]
        ));
    }
}
