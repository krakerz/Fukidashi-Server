//! Pre/post-processing of the three block-model families. Input names, shapes
//! and layouts were read from the ONNX metadata and the model cards.

use anyhow::{Result, bail};
use fukidashi_server::engine::geom::BBox;
use image::{RgbImage, imageops};
use ort::session::Session;
use ort::value::Tensor;

use super::{Det, Kind};

/// ogkalu (RT-DETRv2): plain 640x640 resize, /255, no mean/std
/// (`preprocessor_config.json`: do_normalize false).
const OGKALU_SIDE: usize = 640;
const OGKALU_THR: f32 = 0.3;
const OGKALU_CLASSES: [&str; 3] = ["bubble", "text_bubble", "text_free"];

/// Koharu RF-DETR export: plain 768x768 resize, ImageNet mean/std.
const KOHARU_SIDE: usize = 768;
/// Per-class thresholds from the model card: text, onomatopoeia, bubble, panel.
const KOHARU_THR: [f32; 4] = [0.25, 0.20, 0.50, 0.50];
const KOHARU_CLASSES: [&str; 4] = ["text", "onomatopoeia", "bubble", "panel"];
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// YSG YOLO26 (ultralytics end2end): centred letterbox to 1600, gray 114.
const YSG_SIDE: usize = 1600;
const YSG_THR: f32 = 0.25;
const YSG_PAD: u8 = 114;
/// From the ONNX `names` metadata (the "split" file carries the combined set).
const YSG_CLASSES: [&str; 6] = [
    "balloon",
    "qipao",
    "fangkuai",
    "changfangtiao",
    "kuangwai",
    "other",
];

enum Family {
    Ogkalu,
    Koharu,
    Ysg,
}

/// One ONNX block detector.
pub struct BlockModel {
    family: Family,
    session: Session,
}

impl BlockModel {
    pub fn new(kind: Kind, session: Session) -> Result<Self> {
        let family = match kind {
            Kind::Ogkalu | Kind::OgkaluFp16 | Kind::OgkaluCtd => Family::Ogkalu,
            Kind::Koharu => Family::Koharu,
            Kind::Ysg => Family::Ysg,
            Kind::Ctd => bail!("ctd is not a block model"),
        };
        Ok(Self { family, session })
    }

    /// Every detection over the family threshold, boxes in source pixels.
    pub fn detect(&mut self, img: &RgbImage) -> Result<Vec<Det>> {
        match self.family {
            Family::Ogkalu => self.ogkalu(img),
            Family::Koharu => self.koharu(img),
            Family::Ysg => self.ysg(img),
        }
    }

    fn ogkalu(&mut self, img: &RgbImage) -> Result<Vec<Det>> {
        let (w, h) = (img.width(), img.height());
        let data = nchw(img, OGKALU_SIDE, OGKALU_SIDE, [0.0; 3], [1.0; 3]);
        let images = Tensor::from_array(([1usize, 3, OGKALU_SIDE, OGKALU_SIDE], data))?;
        // [w, h]: the export multiplies normalised boxes by this pair.
        let sizes = Tensor::from_array(([1usize, 2], vec![i64::from(w), i64::from(h)]))?;
        let outputs = self.session.run(ort::inputs![
            "images" => images,
            "orig_target_sizes" => sizes,
        ])?;
        let (_, labels) = outputs["labels"].try_extract_tensor::<i64>()?;
        let (_, boxes) = outputs["boxes"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["scores"].try_extract_tensor::<f32>()?;
        if boxes.len() != scores.len() * 4 || labels.len() != scores.len() {
            bail!(
                "unexpected ogkalu output sizes {} {} {}",
                labels.len(),
                boxes.len(),
                scores.len()
            );
        }
        let mut dets = Vec::new();
        for (i, &score) in scores.iter().enumerate() {
            if !score.is_finite() || score < OGKALU_THR {
                continue;
            }
            let Some(&class) = usize::try_from(labels[i])
                .ok()
                .and_then(|l| OGKALU_CLASSES.get(l))
            else {
                continue;
            };
            let b = &boxes[i * 4..i * 4 + 4];
            dets.push(Det {
                bbox: clamp_box([b[0], b[1], b[2], b[3]], w, h),
                score,
                class,
            });
        }
        Ok(dets)
    }

    fn koharu(&mut self, img: &RgbImage) -> Result<Vec<Det>> {
        let (w, h) = (img.width(), img.height());
        let data = nchw(img, KOHARU_SIDE, KOHARU_SIDE, IMAGENET_MEAN, IMAGENET_STD);
        let input = Tensor::from_array(([1usize, 3, KOHARU_SIDE, KOHARU_SIDE], data))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let (_, dets) = outputs["dets"].try_extract_tensor::<f32>()?;
        let (_, logits) = outputs["labels"].try_extract_tensor::<f32>()?;
        if dets.len() % 4 != 0 || logits.len() != dets.len() / 4 * 5 {
            bail!(
                "unexpected koharu output sizes {} {}",
                dets.len(),
                logits.len()
            );
        }
        let mut out = Vec::new();
        for (d, l) in dets
            .as_chunks::<4>()
            .0
            .iter()
            .zip(logits.as_chunks::<5>().0)
        {
            // Best of the four real classes; the fifth is background.
            let (class, logit) = l[..4]
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .expect("four logits");
            let score = 1.0 / (1.0 + (-logit).exp());
            if !score.is_finite() || score < KOHARU_THR[class] {
                continue;
            }
            let (cx, cy, bw, bh) = (d[0], d[1], d[2], d[3]);
            let (wf, hf) = (w as f32, h as f32);
            out.push(Det {
                bbox: clamp_box(
                    [
                        (cx - bw / 2.0) * wf,
                        (cy - bh / 2.0) * hf,
                        (cx + bw / 2.0) * wf,
                        (cy + bh / 2.0) * hf,
                    ],
                    w,
                    h,
                ),
                score,
                class: KOHARU_CLASSES[class],
            });
        }
        Ok(out)
    }

    fn ysg(&mut self, img: &RgbImage) -> Result<Vec<Det>> {
        let (w, h) = (img.width(), img.height());
        let side = YSG_SIDE as f32;
        let scale = (side / w as f32).min(side / h as f32);
        let (nw, nh) = (
            ((w as f32 * scale).round() as usize).clamp(1, YSG_SIDE),
            ((h as f32 * scale).round() as usize).clamp(1, YSG_SIDE),
        );
        let (pad_x, pad_y) = ((YSG_SIDE - nw) / 2, (YSG_SIDE - nh) / 2);
        let small = imageops::resize(img, nw as u32, nh as u32, imageops::FilterType::Triangle);
        let plane = YSG_SIDE * YSG_SIDE;
        let mut data = vec![f32::from(YSG_PAD) / 255.0; 3 * plane];
        for (x, y, px) in small.enumerate_pixels() {
            let i = (y as usize + pad_y) * YSG_SIDE + x as usize + pad_x;
            for c in 0..3 {
                data[c * plane + i] = f32::from(px[c]) / 255.0;
            }
        }
        let input = Tensor::from_array(([1usize, 3, YSG_SIDE, YSG_SIDE], data))?;
        let outputs = self.session.run(ort::inputs!["images" => input])?;
        let (shape, rows) = outputs["output0"].try_extract_tensor::<f32>()?;
        if shape.len() != 3 || shape[2] != 6 {
            bail!("unexpected ysg output shape {shape:?}");
        }
        let mut out = Vec::new();
        for r in rows.as_chunks::<6>().0 {
            let score = r[4];
            if !score.is_finite() || score < YSG_THR {
                continue;
            }
            let Some(&class) = YSG_CLASSES.get(r[5] as usize) else {
                continue;
            };
            let unmap = |v: f32, pad: usize| (v - pad as f32) / scale;
            out.push(Det {
                bbox: clamp_box(
                    [
                        unmap(r[0], pad_x),
                        unmap(r[1], pad_y),
                        unmap(r[2], pad_x),
                        unmap(r[3], pad_y),
                    ],
                    w,
                    h,
                ),
                score,
                class,
            });
        }
        Ok(out)
    }
}

fn clamp_box(b: BBox, w: u32, h: u32) -> BBox {
    [
        b[0].clamp(0.0, w as f32),
        b[1].clamp(0.0, h as f32),
        b[2].clamp(0.0, w as f32),
        b[3].clamp(0.0, h as f32),
    ]
}

/// Bilinear resize to `side_w` x `side_h`, NCHW, RGB, 0..1 then (x - mean) / std.
fn nchw(img: &RgbImage, side_w: usize, side_h: usize, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let small = imageops::resize(
        img,
        side_w as u32,
        side_h as u32,
        imageops::FilterType::Triangle,
    );
    let plane = side_w * side_h;
    let mut data = vec![0.0; 3 * plane];
    for (x, y, px) in small.enumerate_pixels() {
        let i = y as usize * side_w + x as usize;
        for c in 0..3 {
            data[c * plane + i] = (f32::from(px[c]) / 255.0 - mean[c]) / std[c];
        }
    }
    data
}
