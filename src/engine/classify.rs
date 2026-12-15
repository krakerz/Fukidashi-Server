//! Lightweight ONNX classifier for manga text-region role and style.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use image::imageops::{self, FilterType};
use image::{RgbImage, SubImage};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::Device;
use crate::engine::{default_threads, device};

/// Side length of the square RGB input expected by the classifier model.
const INPUT_SIDE: u32 = 160;
/// Context expansion factor around each text box before resizing.
const CONTEXT_EXPANSION: f32 = 1.5;
/// Default minimum softmax confidence required to emit a predicted class.
const DEFAULT_MIN_CONF: f32 = 0.55;
/// ImageNet RGB channel means.
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet RGB channel standard deviations.
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Semantic role of a detected text region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionRole {
    Dialogue,
    Narration,
    Sfx,
    Sign,
    SystemUi,
    Credit,
}

impl RegionRole {
    /// All roles in ONNX logit column order (v1 models emit the first 4; v2 models emit all 6).
    pub const ALL: [Self; 6] = [
        Self::Dialogue,
        Self::Narration,
        Self::Sfx,
        Self::Sign,
        Self::SystemUi,
        Self::Credit,
    ];

    /// Snake-case identifier matching config and JSON serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dialogue => "dialogue",
            Self::Narration => "narration",
            Self::Sfx => "sfx",
            Self::Sign => "sign",
            Self::SystemUi => "system_ui",
            Self::Credit => "credit",
        }
    }
}

/// Visual lettering style of a detected text region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionStyle {
    Regular,
    Shout,
    Thought,
    Narration,
    BrushSfx,
    Whisper,
    Handwritten,
}

impl RegionStyle {
    /// All styles in ONNX logit column order (v1 models emit the first 5; v2 models emit all 7).
    pub const ALL: [Self; 7] = [
        Self::Regular,
        Self::Shout,
        Self::Thought,
        Self::Narration,
        Self::BrushSfx,
        Self::Whisper,
        Self::Handwritten,
    ];

    /// Snake-case identifier matching config and JSON serialization.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::Shout => "shout",
            Self::Thought => "thought",
            Self::Narration => "narration",
            Self::BrushSfx => "brush_sfx",
            Self::Whisper => "whisper",
            Self::Handwritten => "handwritten",
        }
    }
}

/// Crop-level split prediction for merged multi-bubble regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionSplit {
    Single,
    SplitV,
    SplitH,
}

impl RegionSplit {
    const ALL: [Self; 3] = [Self::Single, Self::SplitV, Self::SplitH];
}

/// Crop-level bubble-placement quality judgement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionPlacement {
    InsideBubble,
    LeakedOrClipped,
    Borderless,
}

impl RegionPlacement {
    const ALL: [Self; 3] = [Self::InsideBubble, Self::LeakedOrClipped, Self::Borderless];
}

/// Predicted role, style, split, and placement for one region, gated by confidence.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RegionClassification {
    pub role: Option<RegionRole>,
    pub role_conf: f32,
    pub style: Option<RegionStyle>,
    pub style_conf: f32,
    pub split: Option<RegionSplit>,
    pub split_conf: f32,
    pub placement: Option<RegionPlacement>,
    pub placement_conf: f32,
}

/// Classifies detected text regions on a page into role and style.
pub trait RegionClassifier: Send + Sync {
    fn classify(&self, page: &RgbImage, boxes: &[[u32; 4]]) -> Vec<RegionClassification>;
}

/// ONNX Runtime implementation of [`RegionClassifier`].
pub struct OnnxRegionClassifier {
    session: Mutex<Session>,
    min_conf: f32,
}

impl OnnxRegionClassifier {
    /// Loads the ONNX classifier model from `path` on `device`, allowing both GPU and CPU providers.
    ///
    /// # Errors
    /// The model file is missing or no execution provider can open it.
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        Self::load_with(path, device, device::OrtTuning::default())
    }

    /// Loads the ONNX classifier model from `path` on `device` with explicit [`device::OrtTuning`].
    ///
    /// # Errors
    /// The model file is missing or no execution provider can open it.
    pub fn load_with(path: &Path, device: Device, tuning: device::OrtTuning) -> Result<Self> {
        let env = device::environment()?;
        let (session, _provider) =
            device::open_first_with(&env, device, default_threads(), path, tuning)
                .with_context(|| format!("loading region classifier {}", path.display()))?;
        Ok(Self {
            session: Mutex::new(session),
            min_conf: DEFAULT_MIN_CONF,
        })
    }

    fn run_batch(&self, page: &RgbImage, boxes: &[[u32; 4]]) -> Result<Vec<RegionClassification>> {
        let n = boxes.len();
        let side = INPUT_SIDE as usize;
        let plane = side * side;
        let mut data = vec![0.0_f32; n * 3 * plane];

        let (pw, ph) = page.dimensions();
        for (idx, &bbox) in boxes.iter().enumerate() {
            let crop_rect = context_crop_rect(bbox, pw, ph);
            let sub = crop_view(page, crop_rect);
            let resized = imageops::resize(
                &sub.to_image(),
                INPUT_SIDE,
                INPUT_SIDE,
                FilterType::Triangle,
            );
            write_normalized_chw(&resized, &mut data[idx * 3 * plane..(idx + 1) * 3 * plane]);
        }

        let input = Tensor::from_array(([n, 3, side, side], data))?;
        let mut session = self.session.lock().expect("classifier lock poisoned");
        let outputs = session.run(ort::inputs!["input" => input])?;

        let (role_shape, role_logits) = outputs["role_logits"].try_extract_tensor::<f32>()?;
        let role_cols = usize::try_from(*role_shape.last().unwrap_or(&0)).unwrap_or(0);
        if (role_cols != 4 && role_cols != RegionRole::ALL.len())
            || role_logits.len() < n * role_cols
        {
            anyhow::bail!(
                "unexpected role_logits shape {role_shape:?} (len {})",
                role_logits.len()
            );
        }
        let role_classes = &RegionRole::ALL[..role_cols];

        let style_slice =
            extract_head_logits_any(&outputs, "style_logits", n, &[5, RegionStyle::ALL.len()]);
        let split_slice =
            extract_head_logits_any(&outputs, "split_logits", n, &[RegionSplit::ALL.len()]);
        let placement_slice = extract_head_logits_any(
            &outputs,
            "placement_logits",
            n,
            &[RegionPlacement::ALL.len()],
        );

        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let r_logits = &role_logits[i * role_cols..(i + 1) * role_cols];
            let (role, role_conf) = pick_class(role_classes, r_logits, self.min_conf);
            let (style, style_conf) =
                pick_optional_head(&RegionStyle::ALL, style_slice, i, self.min_conf);
            let (split, split_conf) =
                pick_optional_head(&RegionSplit::ALL, split_slice, i, self.min_conf);
            let (placement, placement_conf) =
                pick_optional_head(&RegionPlacement::ALL, placement_slice, i, self.min_conf);

            results.push(RegionClassification {
                role,
                role_conf,
                style,
                style_conf,
                split,
                split_conf,
                placement,
                placement_conf,
            });
        }
        Ok(results)
    }
}

fn extract_head_logits_any<'a>(
    outputs: &'a ort::session::SessionOutputs<'_>,
    name: &str,
    n: usize,
    allowed_cols: &[usize],
) -> Option<(usize, &'a [f32])> {
    outputs
        .get(name)
        .and_then(|v| v.try_extract_tensor::<f32>().ok())
        .and_then(|(shape, logits)| {
            let cols = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
            (allowed_cols.contains(&cols) && logits.len() >= n * cols).then_some((cols, logits))
        })
}

fn pick_optional_head<T: Copy>(
    classes: &[T],
    slice: Option<(usize, &[f32])>,
    row: usize,
    min_conf: f32,
) -> (Option<T>, f32) {
    match slice {
        Some((cols, logits)) => pick_class(
            &classes[..cols],
            &logits[row * cols..(row + 1) * cols],
            min_conf,
        ),
        None => (None, 0.0),
    }
}

impl RegionClassifier for OnnxRegionClassifier {
    fn classify(&self, page: &RgbImage, boxes: &[[u32; 4]]) -> Vec<RegionClassification> {
        if boxes.is_empty() || page.width() == 0 || page.height() == 0 {
            return vec![RegionClassification::default(); boxes.len()];
        }
        match self.run_batch(page, boxes) {
            Ok(out) => out,
            Err(e) => {
                warn!(error = %format!("{e:#}"), "region classifier inference failed; falling back");
                vec![RegionClassification::default(); boxes.len()]
            }
        }
    }
}

/// Expands `bbox` (`[l, t, r, b]`) by `1.5×` around its center, clamped to `[0, page_w] × [0, page_h]`
/// and guaranteed to be at least 1×1 (when `page_w > 0` and `page_h > 0`).
pub(crate) fn context_crop_rect(bbox: [u32; 4], page_w: u32, page_h: u32) -> [u32; 4] {
    if page_w == 0 || page_h == 0 {
        return [0, 0, 0, 0];
    }
    let l0 = bbox[0].min(bbox[2]) as f32;
    let t0 = bbox[1].min(bbox[3]) as f32;
    let r0 = bbox[0].max(bbox[2]) as f32;
    let b0 = bbox[1].max(bbox[3]) as f32;

    let cx = (l0 + r0) * 0.5;
    let cy = (t0 + b0) * 0.5;
    let half_w = ((r0 - l0).max(1.0) * CONTEXT_EXPANSION) * 0.5;
    let half_h = ((b0 - t0).max(1.0) * CONTEXT_EXPANSION) * 0.5;

    let mut l = (cx - half_w).floor().clamp(0.0, (page_w - 1) as f32) as u32;
    let mut t = (cy - half_h).floor().clamp(0.0, (page_h - 1) as f32) as u32;
    let mut r = (cx + half_w).ceil().clamp(1.0, page_w as f32) as u32;
    let mut b = (cy + half_h).ceil().clamp(1.0, page_h as f32) as u32;

    if r <= l {
        if l < page_w {
            r = l + 1;
        } else {
            l = page_w - 1;
            r = page_w;
        }
    }
    if b <= t {
        if t < page_h {
            b = t + 1;
        } else {
            t = page_h - 1;
            b = page_h;
        }
    }
    [l, t, r, b]
}

fn crop_view(page: &RgbImage, rect: [u32; 4]) -> SubImage<&RgbImage> {
    let [l, t, r, b] = rect;
    imageops::crop_imm(page, l, t, r - l, b - t)
}

/// Writes ImageNet-normalized CHW `f32` pixels from `img` into `dst`.
fn write_normalized_chw(img: &RgbImage, dst: &mut [f32]) {
    let side = INPUT_SIDE as usize;
    let plane = side * side;
    for (x, y, p) in img.enumerate_pixels() {
        let k = y as usize * side + x as usize;
        for c in 0..3 {
            let v = f32::from(p[c]) / 255.0;
            dst[c * plane + k] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
}

/// Computes softmax probabilities over `logits` and returns the highest-scoring class
/// if its probability meets `min_conf`.
fn pick_class<T: Copy>(classes: &[T], logits: &[f32], min_conf: f32) -> (Option<T>, f32) {
    if classes.is_empty() || logits.len() != classes.len() {
        return (None, 0.0);
    }
    let probs = softmax(logits);
    let mut best_idx = 0;
    let mut best_prob = probs[0];
    for (i, &p) in probs.iter().enumerate().skip(1) {
        if p > best_prob {
            best_prob = p;
            best_idx = i;
        }
    }
    if best_prob >= min_conf {
        (Some(classes[best_idx]), best_prob)
    } else {
        (None, best_prob)
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for e in &mut exps {
            *e /= sum;
        }
    } else {
        let uniform = 1.0 / logits.len().max(1) as f32;
        exps.fill(uniform);
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn context_crop_rect_expands_and_clamps() {
        // 100x100 box centered at (200, 200) -> 150x150 -> [125, 125, 275, 275]
        assert_eq!(
            context_crop_rect([150, 150, 250, 250], 500, 500),
            [125, 125, 275, 275]
        );
        // Near top-left corner: clamps to 0 and keeps >= 1x1
        assert_eq!(context_crop_rect([0, 0, 20, 20], 100, 100), [0, 0, 25, 25]);
        // Near bottom-right corner: clamps to page dimensions
        assert_eq!(
            context_crop_rect([80, 80, 100, 100], 100, 100),
            [75, 75, 100, 100]
        );
        // Zero-area bbox at edge still yields at least 1x1
        let tiny = context_crop_rect([100, 100, 100, 100], 100, 100);
        assert!(tiny[2] > tiny[0] && tiny[3] > tiny[1]);
        assert!(tiny[2] <= 100 && tiny[3] <= 100);
    }

    #[test]
    fn softmax_and_threshold_gating() {
        let probs = softmax(&[2.0, 1.0, 0.0, -1.0]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs[0] > probs[1] && probs[1] > probs[2]);

        // Above threshold -> Some (6-class v2 and 4-class v1)
        let (role, conf) = pick_class(&RegionRole::ALL, &[5.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.55);
        assert_eq!(role, Some(RegionRole::Dialogue));
        assert!(conf > 0.90);

        let (role_v1, conf_v1) = pick_class(&RegionRole::ALL[..4], &[5.0, 0.0, 0.0, 0.0], 0.55);
        assert_eq!(role_v1, Some(RegionRole::Dialogue));
        assert!(conf_v1 > 0.95);

        // Uniform logits -> 0.25 < 0.55 -> None
        let (role, conf) = pick_class(&RegionRole::ALL[..4], &[1.0, 1.0, 1.0, 1.0], 0.55);
        assert_eq!(role, None);
        assert!((conf - 0.25).abs() < 1e-5);
    }

    #[test]
    fn tensor_normalization_matches_imagenet() {
        let img = RgbImage::from_pixel(INPUT_SIDE, INPUT_SIDE, Rgb([255, 0, 128]));
        let plane = (INPUT_SIDE as usize) * (INPUT_SIDE as usize);
        let mut buf = vec![0.0_f32; 3 * plane];
        write_normalized_chw(&img, &mut buf);

        let expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        let expected_g = (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        let expected_b = (128.0 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];

        assert!((buf[0] - expected_r).abs() < 1e-5);
        assert!((buf[plane] - expected_g).abs() < 1e-5);
        assert!((buf[2 * plane] - expected_b).abs() < 1e-5);
    }

    #[test]
    fn loads_and_runs_smoke_onnx_when_present() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tools/region-classifier/out/region-classifier.onnx");
        if !model_path.is_file() {
            return;
        }

        let classifier = OnnxRegionClassifier::load(&model_path, Device::Cpu)
            .expect("smoke ONNX model should load on CPU");
        let page = RgbImage::from_pixel(320, 320, Rgb([240, 240, 240]));
        let boxes = [[20, 20, 100, 70], [160, 140, 260, 230]];

        let batch_out = classifier
            .run_batch(&page, &boxes)
            .expect("run_batch should succeed on smoke ONNX model");
        assert_eq!(batch_out.len(), boxes.len());
        for item in &batch_out {
            assert!((0.0..=1.0).contains(&item.role_conf));
            assert!((0.0..=1.0).contains(&item.style_conf));
        }

        let trait_out = classifier.classify(&page, &boxes);
        assert_eq!(trait_out.len(), boxes.len());
    }
}
