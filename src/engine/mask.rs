//! Per-region text masks cut from comic-text-detector's `seg` map.

use anyhow::Result;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, GrayImage, ImageEncoder, ImageFormat};
use serde::{Deserialize, Serialize};

use super::geom::BBox;

/// Text-pixel probability above which a `seg` pixel counts as text.
pub const SEG_THRESH: f32 = 0.3;
/// Square dilation radius in seg pixels: closes anti-aliased glyph edges.
pub const DILATE_PX: usize = 2;
/// Most a box may grow per side to take in glyph strokes the detector's box clipped,
/// in seg pixels.
pub const GROW_PX: usize = 12;
/// Growth allowed at the end of the reading direction (below a vertical column, right
/// of a horizontal line), where a trailing ♥, … or ！ sits (~17 seg px for a ♥).
/// Larger on every side, boxes ran into hatching and neighbouring columns.
pub const TAIL_GROW_PX: usize = 24;

/// Text pixels of one region at seg resolution, covering exactly its box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub w: u32,
    pub h: u32,
    /// Base64 of an 8-bit grayscale PNG, 255 = text.
    pub png: String,
}

impl Mask {
    /// The mask as an 8-bit grayscale image (255 = text).
    ///
    /// # Errors
    /// The base64 or the PNG is invalid.
    pub fn to_gray(&self) -> Result<GrayImage> {
        let bytes = STANDARD.decode(&self.png)?;
        Ok(image::load_from_memory_with_format(&bytes, ImageFormat::Png)?.into_luma8())
    }
}

/// The detector's text-probability plane plus the page-to-plane mapping.
pub struct SegMap {
    prob: Vec<f32>,
    /// Row length of `prob`.
    stride: usize,
    /// Page pixels to plane pixels (the letterbox scale).
    scale: f32,
    /// Valid (non-padding) area of the plane.
    w: usize,
    h: usize,
}

impl SegMap {
    pub fn new(prob: Vec<f32>, stride: usize, scale: f32, w: usize, h: usize) -> Self {
        Self {
            prob,
            stride,
            scale,
            w,
            h,
        }
    }

    /// `bbox` (page pixels) grown to take in the text strokes that run out of it: the
    /// detector's boxes often clip the first glyph of a column. Only text connected to
    /// the box's own text counts, up to [`GROW_PX`] per side and [`TAIL_GROW_PX`] at the
    /// end of the reading direction.
    pub fn fit_box(&self, bbox: [i32; 4]) -> [i32; 4] {
        let at = |v: i32, max: usize| (v as f32 * self.scale).clamp(0.0, max as f32);
        let (l, r) = (
            at(bbox[0], self.w).floor() as usize,
            at(bbox[2], self.w).ceil() as usize,
        );
        let (t, b) = (
            at(bbox[1], self.h).floor() as usize,
            at(bbox[3], self.h).ceil() as usize,
        );
        if r <= l || b <= t {
            return bbox;
        }
        // Window = box plus the growth margin, with its text dilated like the masks.
        // A taller-than-wide box is a vertical column: its tail is at the bottom.
        let vertical = b - t >= r - l;
        let (grow_r, grow_b) = if vertical {
            (GROW_PX, TAIL_GROW_PX)
        } else {
            (TAIL_GROW_PX, GROW_PX)
        };
        let (wl, wt) = (l.saturating_sub(GROW_PX), t.saturating_sub(GROW_PX));
        let (wr, wb) = ((r + grow_r).min(self.w), (b + grow_b).min(self.h));
        let (ww, wh) = (wr - wl, wb - wt);
        let mut text = vec![0u8; ww * wh];
        for (y, row) in text.chunks_exact_mut(ww).enumerate() {
            let src = &self.prob[(wt + y) * self.stride + wl..][..ww];
            for (dst, &p) in row.iter_mut().zip(src) {
                *dst = if p > SEG_THRESH { 255 } else { 0 };
            }
        }
        let raw = text.clone();
        dilate(&mut text, ww, wh, DILATE_PX);
        // Flood from the text inside the box through the dilated text in the window;
        // the bounds come from the raw strokes reached.
        let mut seen = vec![false; ww * wh];
        let mut stack = Vec::new();
        for y in t - wt..b - wt {
            for x in l - wl..r - wl {
                if text[y * ww + x] != 0 {
                    seen[y * ww + x] = true;
                    stack.push((x, y));
                }
            }
        }
        let (mut gl, mut gt, mut gr, mut gb) = (l - wl, t - wt, r - wl, b - wt);
        while let Some((x, y)) = stack.pop() {
            if raw[y * ww + x] != 0 {
                (gl, gt, gr, gb) = (gl.min(x), gt.min(y), gr.max(x + 1), gb.max(y + 1));
            }
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < ww && ny < wh && !seen[ny * ww + nx] && text[ny * ww + nx] != 0 {
                    seen[ny * ww + nx] = true;
                    stack.push((nx, ny));
                }
            }
        }
        let back = |v: usize, off: usize| (v + off) as f32 / self.scale;
        let (pw, ph) = (self.w as f32 / self.scale, self.h as f32 / self.scale);
        [
            (back(gl, wl).floor() as i32).min(bbox[0]).max(0),
            (back(gt, wt).floor() as i32).min(bbox[1]).max(0),
            (back(gr, wl).ceil() as i32)
                .max(bbox[2])
                .min(pw.floor() as i32),
            (back(gb, wt).ceil() as i32)
                .max(bbox[3])
                .min(ph.floor() as i32),
        ]
    }

    /// Mask of the text inside `bbox` (page pixels); `None` when no pixel is set.
    pub fn region_mask(&self, bbox: &BBox) -> Option<Mask> {
        self.region_mask_at(bbox, SEG_THRESH, DILATE_PX)
    }

    pub fn region_mask_at(&self, bbox: &BBox, thr: f32, dilate_px: usize) -> Option<Mask> {
        let to_x = |v: f32| (v * self.scale).clamp(0.0, self.w as f32);
        let to_y = |v: f32| (v * self.scale).clamp(0.0, self.h as f32);
        let (l, r) = (
            to_x(bbox[0]).floor() as usize,
            to_x(bbox[2]).ceil() as usize,
        );
        let (t, b) = (
            to_y(bbox[1]).floor() as usize,
            to_y(bbox[3]).ceil() as usize,
        );
        if r <= l || b <= t {
            return None;
        }
        let (w, h) = (r - l, b - t);
        let mut pix = vec![0u8; w * h];
        for (y, row) in pix.chunks_exact_mut(w).enumerate() {
            let src = &self.prob[(t + y) * self.stride + l..][..w];
            for (dst, &p) in row.iter_mut().zip(src) {
                *dst = if p > thr { 255 } else { 0 };
            }
        }
        dilate(&mut pix, w, h, dilate_px);
        if !pix.contains(&255) {
            return None;
        }
        let png = encode_png(&pix, w as u32, h as u32)?;
        Some(Mask {
            w: w as u32,
            h: h as u32,
            png,
        })
    }
}

/// Square dilation of a 0/255 image, in place (two separable max passes).
pub(crate) fn dilate(pix: &mut [u8], w: usize, h: usize, r: usize) {
    if r == 0 {
        return;
    }
    let mut tmp = vec![0u8; pix.len()];
    for y in 0..h {
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            tmp[y * w + x] = pix[y * w + lo..=y * w + hi]
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
        }
    }
    for y in 0..h {
        let (lo, hi) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            pix[y * w + x] = (lo..=hi).map(|yy| tmp[yy * w + x]).max().unwrap_or(0);
        }
    }
}

pub(crate) fn encode_png(pix: &[u8], w: u32, h: u32) -> Option<String> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Best, FilterType::Adaptive)
        .write_image(pix, w, h, ExtendedColorType::L8)
        .ok()?;
    Some(STANDARD.encode(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 100x100 plane, scale 0.5 over a 50x40 valid area, one 4x4 text blob at (10,10).
    fn seg() -> SegMap {
        let mut prob = vec![0.0f32; 100 * 100];
        for y in 10..14 {
            for x in 10..14 {
                prob[y * 100 + x] = 0.9;
            }
        }
        prob[30 * 100 + 30] = 0.2; // below threshold
        SegMap::new(prob, 100, 0.5, 50, 40)
    }

    fn decode(m: &Mask) -> image::GrayImage {
        let bytes = STANDARD.decode(&m.png).unwrap();
        image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .into_luma8()
    }

    #[test]
    fn crop_threshold_dilate_roundtrip() {
        // page box (16,16)-(40,40) -> plane (8,8)-(20,20): 12x12 crop.
        let m = seg().region_mask(&[16.0, 16.0, 40.0, 40.0]).unwrap();
        assert_eq!((m.w, m.h), (12, 12));
        let img = decode(&m);
        assert_eq!(img.dimensions(), (12, 12));
        // blob (10..14) -> crop coords 2..6, dilated by 2 -> 0..8, clipped at the crop.
        assert_eq!(img.get_pixel(0, 0).0[0], 255);
        assert_eq!(img.get_pixel(7, 7).0[0], 255);
        assert_eq!(img.get_pixel(8, 8).0[0], 0);
        assert_eq!(img.get_pixel(11, 11).0[0], 0);
    }

    #[test]
    fn fit_box_takes_in_clipped_strokes_only() {
        let mut prob = vec![0.0f32; 100 * 100];
        let mut set = |x: std::ops::Range<usize>, y: std::ops::Range<usize>| {
            for yy in y {
                for xx in x.clone() {
                    prob[yy * 100 + xx] = 0.9;
                }
            }
        };
        set(20..24, 10..30); // stroke running above the box
        set(20..24, 60..64); // unconnected blob below, out of reach
        set(40..44, 28..30); // touches nothing of the box's text
        let s = SegMap::new(prob, 100, 1.0, 100, 100);
        assert_eq!(s.fit_box([18, 20, 30, 40]), [18, 10, 30, 40]);
        // No text inside: unchanged. Degenerate box: unchanged.
        assert_eq!(s.fit_box([70, 70, 80, 80]), [70, 70, 80, 80]);
        assert_eq!(s.fit_box([10, 10, 10, 10]), [10, 10, 10, 10]);
    }

    #[test]
    fn fit_box_growth_is_capped() {
        let mut prob = vec![0.0f32; 100 * 100];
        for y in 0..50 {
            prob[y * 100 + 20] = 0.9;
        }
        let s = SegMap::new(prob, 100, 1.0, 100, 100);
        assert_eq!(
            s.fit_box([15, 30, 25, 50]),
            [15, 30 - GROW_PX as i32, 25, 50]
        );
    }

    #[test]
    fn fit_box_grows_further_at_the_end_of_the_text() {
        let (side, tail) = (GROW_PX as i32, TAIL_GROW_PX as i32);
        // Vertical column: the tail is at the bottom.
        let mut prob = vec![0.0f32; 100 * 100];
        for y in 0..100 {
            prob[y * 100 + 20] = 0.9;
        }
        let s = SegMap::new(prob, 100, 1.0, 100, 100);
        assert_eq!(s.fit_box([15, 30, 25, 50]), [15, 30 - side, 25, 50 + tail]);
        // Horizontal line: the tail is on the right.
        let mut prob = vec![0.0f32; 100 * 100];
        for x in 0..100 {
            prob[20 * 100 + x] = 0.9;
        }
        let s = SegMap::new(prob, 100, 1.0, 100, 100);
        assert_eq!(s.fit_box([30, 15, 50, 25]), [30 - side, 15, 50 + tail, 25]);
    }

    #[test]
    fn empty_or_out_of_plane_is_none() {
        let s = seg();
        assert!(s.region_mask(&[60.0, 40.0, 90.0, 70.0]).is_none());
        // Only the sub-threshold pixel is inside.
        assert!(s.region_mask(&[58.0, 58.0, 64.0, 64.0]).is_none());
        // Outside the valid area (padding) and degenerate boxes.
        assert!(s.region_mask(&[200.0, 200.0, 300.0, 300.0]).is_none());
        assert!(s.region_mask(&[10.0, 10.0, 10.0, 10.0]).is_none());
    }

    #[test]
    fn dilation_is_square_and_zero_radius_is_identity() {
        let mut p = vec![0u8; 25];
        p[12] = 255;
        let mut q = p.clone();
        dilate(&mut q, 5, 5, 0);
        assert_eq!(q, p);
        dilate(&mut p, 5, 5, 1);
        assert_eq!(p.iter().filter(|&&v| v == 255).count(), 9);
    }
}
