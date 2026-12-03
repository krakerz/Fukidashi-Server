//! comic-text-detector: YOLO text blocks plus a DB text-line map.

use anyhow::{Result, bail};
use image::{RgbImage, imageops};
use ort::session::Session;
use ort::value::Tensor;

use super::geom::{BBox, Cand, components, drop_contained, nms};
use super::mask::SegMap;

/// Network input side (square, letterboxed).
const INPUT: usize = 1024;
/// Letterbox padding value (YOLOv5 convention).
const PAD_GRAY: u8 = 114;
/// Minimum `objectness * class` confidence of a block.
const BLOCK_CONF: f32 = 0.4;
/// NMS IoU threshold between blocks.
const BLOCK_NMS_IOU: f32 = 0.35;
/// A block with at least this share of its area inside a larger block is a
/// duplicate of it and is dropped.
const BLOCK_CONTAINED: f32 = 0.8;
/// Text-line probability threshold.
const LINE_THRESH: f32 = 0.3;
/// Minimum mean probability inside a line component.
const LINE_MEAN_MIN: f32 = 0.6;
/// DB unclip ratio: grows the shrunk line map back to the full line box.
const LINE_UNCLIP: f32 = 2.3;
/// Components smaller than this (in network pixels) are noise.
const LINE_MIN_SIDE: usize = 3;

pub struct Detection {
    pub blocks: Vec<Cand>,
    pub lines: Vec<BBox>,
    /// Text-pixel map for per-region masks; `None` when the model has no `seg` output.
    pub seg: Option<SegMap>,
}

/// Runs comic-text-detector on a page.
pub struct Detector {
    session: Session,
}

impl Detector {
    pub fn new(session: Session) -> Self {
        Self { session }
    }

    pub fn detect(&mut self, img: &RgbImage) -> Result<Detection> {
        let (w, h) = (img.width() as usize, img.height() as usize);
        let scale = (INPUT as f32 / w as f32).min(INPUT as f32 / h as f32);
        let (nw, nh) = (
            ((w as f32 * scale).round() as usize).clamp(1, INPUT),
            ((h as f32 * scale).round() as usize).clamp(1, INPUT),
        );
        let input = letterbox(img, nw, nh);
        let tensor = Tensor::from_array(([1usize, 3, INPUT, INPUT], input))?;
        let outputs = self.session.run(ort::inputs!["images" => tensor])?;
        let (blk_shape, blk) = outputs["blk"].try_extract_tensor::<f32>()?;
        let (_, det) = outputs["det"].try_extract_tensor::<f32>()?;
        let seg = outputs
            .get("seg")
            .map(|v| v.try_extract_tensor::<f32>())
            .transpose()?;
        if blk_shape.len() != 3 || blk_shape[2] != 7 {
            bail!("unexpected blk shape {blk_shape:?}");
        }
        if blk.iter().any(|v| !v.is_finite()) {
            bail!("non-finite detector output");
        }

        let mut cands = Vec::new();
        for row in blk.as_chunks::<7>().0 {
            let obj = row[4];
            if obj <= BLOCK_CONF {
                continue;
            }
            let conf = obj * row[5].max(row[6]);
            if conf <= BLOCK_CONF {
                continue;
            }
            let (cx, cy, bw, bh) = (row[0], row[1], row[2], row[3]);
            let bbox = [
                ((cx - bw / 2.0) / scale).clamp(0.0, w as f32),
                ((cy - bh / 2.0) / scale).clamp(0.0, h as f32),
                ((cx + bw / 2.0) / scale).clamp(0.0, w as f32),
                ((cy + bh / 2.0) / scale).clamp(0.0, h as f32),
            ];
            cands.push(Cand { bbox, conf });
        }
        let blocks = drop_contained(nms(cands, BLOCK_NMS_IOU), BLOCK_CONTAINED);

        // Channel 0 of the DB output is the text probability map.
        let plane = INPUT * INPUT;
        if det.len() < plane {
            bail!(
                "unexpected det length {}, expected at least {plane}",
                det.len()
            );
        }
        let prob = &det[..plane];
        let lines = components(prob, INPUT, nw, nh, LINE_THRESH)
            .into_iter()
            .filter(|c| {
                c.bounds[2] - c.bounds[0] >= LINE_MIN_SIDE
                    && c.bounds[3] - c.bounds[1] >= LINE_MIN_SIDE
                    && c.score_sum / c.pixels as f32 >= LINE_MEAN_MIN
            })
            .map(|c| unclip(c.bounds, scale, w, h))
            .collect();
        // Same letterbox as the other outputs: text probability, 1 channel.
        let seg = seg
            .filter(|(_, s)| s.len() >= plane)
            .map(|(_, s)| SegMap::new(s[..plane].to_vec(), INPUT, scale, nw, nh));
        Ok(Detection { blocks, lines, seg })
    }
}

/// Resizes into the top-left of a gray 1024x1024 canvas, NCHW, RGB, 0..1.
fn letterbox(img: &RgbImage, nw: usize, nh: usize) -> Vec<f32> {
    let small = imageops::resize(img, nw as u32, nh as u32, imageops::FilterType::Triangle);
    let plane = INPUT * INPUT;
    let pad = f32::from(PAD_GRAY) / 255.0;
    let mut data = vec![pad; 3 * plane];
    for (x, y, px) in small.enumerate_pixels() {
        let i = y as usize * INPUT + x as usize;
        for c in 0..3 {
            data[c * plane + i] = f32::from(px[c]) / 255.0;
        }
    }
    data
}

/// DB unclip of an axis-aligned rectangle: offset by `area * ratio / perimeter`.
fn unclip(b: [usize; 4], scale: f32, w: usize, h: usize) -> BBox {
    let (bw, bh) = ((b[2] - b[0]) as f32, (b[3] - b[1]) as f32);
    let d = bw * bh * LINE_UNCLIP / (2.0 * (bw + bh));
    [
        ((b[0] as f32 - d) / scale).clamp(0.0, w as f32),
        ((b[1] as f32 - d) / scale).clamp(0.0, h as f32),
        ((b[2] as f32 + d) / scale).clamp(0.0, w as f32),
        ((b[3] as f32 + d) / scale).clamp(0.0, h as f32),
    ]
}
