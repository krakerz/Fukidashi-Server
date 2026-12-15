//! Speech-bubble and text-block detector (ogkalu RT-DETRv2, Apache-2.0).
//!
//! Used alongside CTD to split merged multi-bubble blocks before OCR and to
//! bound/recover bubble rects when hand-drawn strokes cross bubble borders.

use anyhow::{Result, bail};
use image::{RgbImage, imageops};
use ort::session::Session;
use ort::value::Tensor;

use super::geom::BBox;

/// Network input side (square resize, no letterbox).
const INPUT: usize = 640;
/// Minimum detection score to keep.
const CONF_THRESH: f32 = 0.35;
/// Minimum fraction of a `text_bubble` box that must lie inside a CTD block to
/// count as one of its split sub-blocks.
const SPLIT_CONTAIN_MIN: f32 = 0.55;
/// Minimum sub-block area relative to the parent CTD block (filters tiny noise).
const SPLIT_AREA_MIN_RATIO: f32 = 0.03;
/// IoU above which two `text_bubble` candidates are treated as duplicates.
const SPLIT_DEDUP_IOU: f32 = 0.5;
/// Containment ratio above which one candidate is treated as a duplicate of another.
const SPLIT_DEDUP_CONTAIN: f32 = 0.8;

const LABEL_BUBBLE: i64 = 0;
const LABEL_TEXT_BUBBLE: i64 = 1;
const LABEL_TEXT_FREE: i64 = 2;

/// Page-level bubble and text detections from `BubbleDetector`.
#[derive(Debug, Default, Clone)]
pub struct BubbleDetection {
    pub bubbles: Vec<BBox>,
    pub text_bubbles: Vec<BBox>,
    pub text_free: Vec<BBox>,
}

impl BubbleDetection {
    /// Splits a merged CTD `block` into individual `text_bubble` / `text_free` boxes when 2+
    /// distinct detections lie inside it.
    pub fn split_block(&self, block: &BBox) -> Option<Vec<BBox>> {
        let parent_area = box_area(block);
        if parent_area <= 0.0 {
            return None;
        }
        let mut matches: Vec<BBox> = Vec::new();
        for &tb in self.text_bubbles.iter().chain(self.text_free.iter()) {
            let tb_area = box_area(&tb);
            if tb_area <= 0.0 || tb_area / parent_area < SPLIT_AREA_MIN_RATIO {
                continue;
            }
            let inter = intersection_area(block, &tb);
            if inter / tb_area < SPLIT_CONTAIN_MIN {
                continue;
            }
            let mut skip = false;
            let mut replace: Option<usize> = None;
            for (i, m) in matches.iter().enumerate() {
                if box_iou(m, &tb) > SPLIT_DEDUP_IOU {
                    skip = true;
                    break;
                }
                let m_area = box_area(m);
                let ov = intersection_area(m, &tb);
                // Drop the larger outer box when one match is contained inside another.
                if ov / tb_area >= SPLIT_DEDUP_CONTAIN && tb_area < m_area {
                    replace = Some(i);
                    break;
                }
                if ov / m_area >= SPLIT_DEDUP_CONTAIN && m_area <= tb_area {
                    skip = true;
                    break;
                }
            }
            if skip {
                continue;
            }
            if let Some(i) = replace {
                matches[i] = tb;
            } else {
                matches.push(tb);
            }
        }
        (matches.len() >= 2).then_some(matches)
    }

    /// Returns the `bubble` box that best contains `bbox`, if any.
    pub fn match_bubble(&self, bbox: &BBox) -> Option<BBox> {
        let area = box_area(bbox);
        if area <= 0.0 {
            return None;
        }
        self.bubbles
            .iter()
            .copied()
            .filter_map(|b| {
                let b_area = box_area(&b);
                if b_area <= 0.0 {
                    return None;
                }
                let inter = intersection_area(bbox, &b);
                let contain = inter / area;
                let iou = inter / (area + b_area - inter).max(1.0);
                (contain >= 0.5 || iou >= 0.35).then_some((b, iou))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(b, _)| b)
    }

    /// Whether `bbox` is confident borderless/free text with no matching bubble.
    pub fn is_free_text(&self, bbox: &BBox) -> bool {
        if self.match_bubble(bbox).is_some() {
            return false;
        }
        let area = box_area(bbox);
        if area <= 0.0 {
            return false;
        }
        self.text_free
            .iter()
            .any(|tf| intersection_area(bbox, tf) / area >= 0.5)
    }
}

/// Runs the RT-DETRv2 bubble/text detector on a page.
pub struct BubbleDetector {
    session: Session,
}

impl BubbleDetector {
    pub fn new(session: Session) -> Self {
        Self { session }
    }

    /// Detects bubbles, in-bubble text blocks, and free text blocks on `img`.
    ///
    /// # Errors
    /// ONNX inference failed or returned unexpected tensor shapes.
    pub fn detect(&mut self, img: &RgbImage) -> Result<BubbleDetection> {
        let (w, h) = (img.width() as f32, img.height() as f32);
        let input = prepare_input(img);
        let images = Tensor::from_array(([1usize, 3, INPUT, INPUT], input))?;
        let orig_sizes =
            Tensor::from_array(([1usize, 2], vec![img.width() as i64, img.height() as i64]))?;

        let outputs = self
            .session
            .run(ort::inputs!["images" => images, "orig_target_sizes" => orig_sizes])?;

        let (_, labels) = outputs["labels"].try_extract_tensor::<i64>()?;
        let (boxes_shape, boxes) = outputs["boxes"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["scores"].try_extract_tensor::<f32>()?;

        if boxes_shape.len() != 3 || boxes_shape[2] != 4 {
            bail!("unexpected bubble detector boxes shape {boxes_shape:?}");
        }
        let n = labels.len().min(scores.len()).min(boxes.len() / 4);

        let mut det = BubbleDetection::default();
        for i in 0..n {
            if !scores[i].is_finite() || scores[i] < CONF_THRESH {
                continue;
            }
            let base = i * 4;
            let bbox = [
                boxes[base].clamp(0.0, w),
                boxes[base + 1].clamp(0.0, h),
                boxes[base + 2].clamp(0.0, w),
                boxes[base + 3].clamp(0.0, h),
            ];
            if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
                continue;
            }
            match labels[i] {
                LABEL_BUBBLE => det.bubbles.push(bbox),
                LABEL_TEXT_BUBBLE => det.text_bubbles.push(bbox),
                LABEL_TEXT_FREE => det.text_free.push(bbox),
                _ => {}
            }
        }
        Ok(det)
    }
}

/// Resizes `img` to 640x640, NCHW RGB `[0, 1]`.
fn prepare_input(img: &RgbImage) -> Vec<f32> {
    let resized = imageops::resize(
        img,
        INPUT as u32,
        INPUT as u32,
        imageops::FilterType::Triangle,
    );
    let plane = INPUT * INPUT;
    let mut out = vec![0.0_f32; 3 * plane];
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    for (i, px) in resized.pixels().enumerate() {
        r_plane[i] = f32::from(px[0]) / 255.0;
        g_plane[i] = f32::from(px[1]) / 255.0;
        b_plane[i] = f32::from(px[2]) / 255.0;
    }
    out
}

fn box_area(b: &BBox) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn intersection_area(a: &BBox, b: &BBox) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    w * h
}

fn box_iou(a: &BBox, b: &BBox) -> f32 {
    let inter = intersection_area(a, b);
    let union = box_area(a) + box_area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_block_separates_two_text_bubbles_inside_merged_block() {
        let det = BubbleDetection {
            bubbles: vec![[10.0, 10.0, 110.0, 110.0], [10.0, 115.0, 110.0, 220.0]],
            text_bubbles: vec![
                [25.0, 20.0, 95.0, 95.0],
                [25.0, 125.0, 95.0, 205.0],
                [300.0, 300.0, 380.0, 380.0],
            ],
            text_free: vec![],
        };
        let merged = [20.0, 15.0, 100.0, 210.0];
        let split = det.split_block(&merged).expect("should split into 2");
        assert_eq!(split.len(), 2);
        assert_eq!(split[0], [25.0, 20.0, 95.0, 95.0]);
        assert_eq!(split[1], [25.0, 125.0, 95.0, 205.0]);
    }

    #[test]
    fn split_block_returns_none_for_single_bubble() {
        let det = BubbleDetection {
            bubbles: vec![[10.0, 10.0, 110.0, 110.0]],
            text_bubbles: vec![[25.0, 20.0, 95.0, 95.0]],
            text_free: vec![],
        };
        assert!(det.split_block(&[20.0, 15.0, 100.0, 100.0]).is_none());
    }

    #[test]
    fn match_bubble_and_free_text_distinguish_bubbled_vs_borderless() {
        let det = BubbleDetection {
            bubbles: vec![[10.0, 10.0, 120.0, 150.0]],
            text_bubbles: vec![],
            text_free: vec![[200.0, 50.0, 260.0, 220.0]],
        };
        assert_eq!(
            det.match_bubble(&[30.0, 30.0, 100.0, 120.0]),
            Some([10.0, 10.0, 120.0, 150.0])
        );
        assert!(det.is_free_text(&[205.0, 55.0, 255.0, 215.0]));
        assert!(!det.is_free_text(&[30.0, 30.0, 100.0, 120.0]));
    }
}
