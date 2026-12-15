//! Text removal over textured backgrounds with LaMa (manga weights, 512 px window).
//!
//! Flat light bubbles are left alone (the client fills them with a flat colour); every
//! other region (hatching, screentone, art, dark or grey backgrounds) is inpainted.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, GrayImage, ImageEncoder, Luma, Rgb, RgbImage, imageops};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use tracing::debug;

use super::Region;
use super::classify::{RegionRole, RegionStyle};
use super::device::{self, Provider};
use super::mask::{Mask, dilate};
use crate::models;

/// Version of the model and the window/paste-back recipe; keys the clean-patch cache.
pub const INPAINT_VERSION: u32 = 5;

/// Model input side (fixed by the export).
const SIDE: usize = 512;
/// Window side = longest box side times this (30% context each side of the box).
const CONTEXT: f32 = 1.6;
/// Smallest window side in page pixels.
const MIN_WINDOW: u32 = 160;
/// Default extra dilation of the region mask, in page pixels.
pub const DEFAULT_EXTRA_DILATE: usize = 3;
/// Largest accepted extra dilation of the region mask, in page pixels.
pub const MAX_EXTRA_DILATE: usize = 16;
/// Gaussian sigma of the paste-back feather.
const FEATHER_SIGMA: f32 = 1.0;
/// The background ring is sampled between these dilation radii around the mask.
const RING: (usize, usize) = (2, 7);
/// Fewest ring pixels that make the texture estimate meaningful.
const MIN_RING_PIXELS: usize = 32;
/// Luminance standard deviation (0..255) of the ring above which a region counts as
/// textured. On the 6 spike pages flat bubbles measure up to 3.0 and textured ones
/// (hat lines, hatching, shading) from 4.9 up.
pub const TEXTURE_THRESHOLD: f32 = 4.0;
/// Lowest ring mean luminance (0..255) of a flat bubble the client may fill: white and
/// light grey paper measure 245+ on the spike pages, a dark or mid-grey flat region
/// gets a patch instead.
pub const FLAT_LIGHT_MIN: f32 = 200.0;
/// The client (`region_style.dart`) calls a region textured when under 0.6 of the ring
/// just outside its box lies within [`CLIENT_DELTA`] (RGB distance) of the ring's median
/// colour. The bound here is a little higher, so every region the client would not
/// mask-erase gets a patch even though it samples a downscaled page.
const CLIENT_SHARE: f32 = 0.65;
const CLIENT_DELTA: f32 = 40.0;
/// Client ring width in pixels of its 768-wide sample.
const CLIENT_RING: f32 = 3.0;
const CLIENT_WIDTH: f32 = 768.0;

/// The model as a callable: CHW RGB 0..1 image plus 0/1 mask in, CHW RGB 0..1 out.
pub type RunModel<'a> = &'a mut dyn FnMut(&[f32], &[f32]) -> Result<Vec<f32>>;

/// The inpainted pixels of one region's box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Patch {
    /// Region id the patch belongs to.
    pub id: usize,
    /// `[l, t, r, b]` in page pixels, clamped to the page.
    #[serde(rename = "box")]
    pub bbox: [i32; 4],
    /// Base64 of an RGB PNG of exactly `bbox`.
    pub png: String,
}

/// One region to inpaint when the caller overrides the patch box, mask, or texture check.
#[derive(Debug, Clone)]
pub struct CleanSpec {
    pub id: usize,
    /// Output patch bounds `[l, t, r, b]` in page pixels.
    pub patch_box: [i32; 4],
    /// Bounds `[l, t, r, b]` in page pixels where `mask` is positioned.
    pub mask_box: [i32; 4],
    /// Text-pixel mask (`255` = erase). When `None` and `force` is `true`, a contrast-based
    /// foreground mask is derived from the page pixels inside `mask_box`.
    pub mask: Option<Mask>,
    /// Bypass the flat-light texture check and always return a patch.
    pub force: bool,
}

/// Anything that can clean the textured regions of a page (LaMa, or a fake in tests).
pub trait Inpainter: Send + Sync {
    /// One patch per textured region that has a mask; plain bubbles give none.
    ///
    /// # Errors
    /// Inference or PNG encoding failed.
    fn clean(&self, page: &RgbImage, regions: &[Region], extra_dilate: usize)
    -> Result<Vec<Patch>>;

    /// One patch per caller-specified [`CleanSpec`].
    ///
    /// # Errors
    /// Inference or PNG encoding failed.
    fn clean_specs(
        &self,
        page: &RgbImage,
        specs: &[CleanSpec],
        extra_dilate: usize,
    ) -> Result<Vec<Patch>> {
        let regions: Vec<Region> = specs
            .iter()
            .map(|s| Region {
                id: s.id,
                bbox: s.mask_box,
                vertical: false,
                text: String::new(),
                conf: 1.0,
                lines: Vec::new(),
                mask: s.mask.clone(),
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                lobes: Vec::new(),
                role: None,
                style: None,
                split: None,
                placement: None,
            })
            .collect();
        self.clean(page, &regions, extra_dilate)
    }
}

/// The LaMa session; one page at a time.
pub struct LamaInpainter {
    session: Mutex<Session>,
    skip_sfx_inpaint: Arc<AtomicBool>,
}

impl LamaInpainter {
    /// Opens the model on the GPU provider that runs the OCR models.
    ///
    /// # Errors
    /// `provider` is the CPU, or the model is missing or does not load.
    pub fn load(models_dir: &Path, provider: Provider, threads: usize) -> Result<Self> {
        Self::load_with(models_dir, provider, threads, device::OrtTuning::default())
    }

    /// Opens the model on the GPU provider with explicit [`device::OrtTuning`].
    ///
    /// # Errors
    /// `provider` is the CPU, or the model is missing or does not load.
    pub fn load_with(
        models_dir: &Path,
        provider: Provider,
        threads: usize,
        tuning: device::OrtTuning,
    ) -> Result<Self> {
        if !provider.is_gpu() {
            bail!("inpainting needs a GPU provider, not {provider}");
        }
        let env = device::environment()?;
        let session = device::open_with(
            &env,
            provider,
            threads,
            &models_dir.join(models::LAMA),
            tuning,
        )
        .context("loading LaMa")?;
        Ok(Self {
            session: Mutex::new(session),
            skip_sfx_inpaint: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Configures whether art-integrated `Sfx` regions are skipped during inpainting.
    #[must_use]
    pub fn with_skip_sfx(mut self, skip: bool) -> Self {
        self.skip_sfx_inpaint = Arc::new(AtomicBool::new(skip));
        self
    }

    /// Shares a live `skip_sfx_inpaint` flag with the settings store.
    #[must_use]
    pub fn with_skip_sfx_shared(mut self, skip: Arc<AtomicBool>) -> Self {
        self.skip_sfx_inpaint = skip;
        self
    }

    /// `img` is CHW RGB 0..1, `mask` 0/1, both `SIDE` squared. Returns CHW RGB 0..1.
    fn run(&self, img: &[f32], mask: &[f32]) -> Result<Vec<f32>> {
        let plane = SIDE * SIDE;
        // The export takes the masked image and the mask as one 4-channel input.
        let mut data = Vec::with_capacity(4 * plane);
        for c in 0..3 {
            data.extend((0..plane).map(|k| img[c * plane + k] * (1.0 - mask[k])));
        }
        data.extend_from_slice(mask);
        let input = Tensor::from_array(([1usize, 4, SIDE, SIDE], data))?;
        let mut session = self.session.lock().expect("lama lock poisoned");
        let outputs = session.run(ort::inputs!["input" => input])?;
        let (_, out) = outputs["output"].try_extract_tensor::<f32>()?;
        Ok(out.to_vec())
    }
}

impl Inpainter for LamaInpainter {
    fn clean(
        &self,
        page: &RgbImage,
        regions: &[Region],
        extra_dilate: usize,
    ) -> Result<Vec<Patch>> {
        clean_page_with_sfx(
            page,
            regions,
            extra_dilate,
            self.skip_sfx_inpaint.load(Ordering::Relaxed),
            &mut |img, mask| self.run(img, mask),
        )
    }

    fn clean_specs(
        &self,
        page: &RgbImage,
        specs: &[CleanSpec],
        extra_dilate: usize,
    ) -> Result<Vec<Patch>> {
        clean_with_specs(page, specs, extra_dilate, &mut |img, mask| {
            self.run(img, mask)
        })
    }
}

/// A region's text mask at its box size, with the box it sits at.
#[derive(Clone)]
struct BoxMask {
    bbox: [i32; 4],
    gray: GrayImage,
}

impl BoxMask {
    fn from_mask(bbox: [i32; 4], mask: &Mask) -> Option<Self> {
        let gray = mask.to_gray().ok()?;
        let (w, h) = box_size(bbox);
        Some(Self {
            bbox,
            gray: imageops::resize(&gray, w, h, imageops::FilterType::Triangle),
        })
    }

    #[cfg(test)]
    fn new(region: &Region) -> Option<Self> {
        Self::from_mask(region.bbox, region.mask.as_ref()?)
    }

    /// Sets this mask's pixels in `dst`, whose top-left sits at `origin` in page pixels.
    fn paste_into(&self, dst: &mut GrayImage, origin: (i32, i32)) {
        for (x, y, p) in self.gray.enumerate_pixels() {
            if p[0] <= 127 {
                continue;
            }
            let dx = self.bbox[0] + x as i32 - origin.0;
            let dy = self.bbox[1] + y as i32 - origin.1;
            if dx >= 0 && dy >= 0 && (dx as u32) < dst.width() && (dy as u32) < dst.height() {
                dst.put_pixel(dx as u32, dy as u32, Luma([255]));
            }
        }
    }

    fn overlaps(&self, win: Window) -> bool {
        let (l, t) = (win.x as i32, win.y as i32);
        let (r, b) = (l + win.s as i32, t + win.s as i32);
        self.bbox[0] < r && self.bbox[2] > l && self.bbox[1] < b && self.bbox[3] > t
    }
}

fn box_size(b: [i32; 4]) -> (u32, u32) {
    (
        (b[2] - b[0]).max(1).unsigned_abs(),
        (b[3] - b[1]).max(1).unsigned_abs(),
    )
}

/// Square crop window around a box, in page pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    x: u32,
    y: u32,
    s: u32,
}

/// The window around `bbox`: longest side times [`CONTEXT`], at least [`MIN_WINDOW`],
/// clamped to the page. The page must not be empty.
fn window(bbox: [i32; 4], page_w: u32, page_h: u32) -> Window {
    let (bw, bh) = box_size(bbox);
    let max_s = page_w.min(page_h);
    let s = ((bw.max(bh) as f32 * CONTEXT).ceil() as u32).clamp(MIN_WINDOW.min(max_s), max_s);
    let (cx, cy) = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2);
    let half = (s / 2) as i32;
    Window {
        x: (cx - half).clamp(0, (page_w - s) as i32) as u32,
        y: (cy - half).clamp(0, (page_h - s) as i32) as u32,
        s,
    }
}

/// `bbox` clamped to the page; `None` when nothing is left.
fn clamp_box(bbox: [i32; 4], page_w: u32, page_h: u32) -> Option<[i32; 4]> {
    let b = [
        bbox[0].max(0),
        bbox[1].max(0),
        bbox[2].min(page_w as i32),
        bbox[3].min(page_h as i32),
    ];
    (b[2] > b[0] && b[3] > b[1]).then_some(b)
}

fn dilated(m: &GrayImage, r: usize) -> GrayImage {
    let mut out = m.clone();
    let (w, h) = out.dimensions();
    dilate(&mut out, w as usize, h as usize, r);
    out
}

fn luma(p: &Rgb<u8>) -> f32 {
    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
}

/// Luminance statistics (0..255) of a background ring.
#[derive(Debug, Clone, Copy)]
struct RingStats {
    mean: f32,
    std_dev: f32,
}

/// Luminance statistics of the ring just outside region `own`, inside its box and away
/// from every mask. `None` when the ring is too small to tell.
fn ring_stats(
    page: &RgbImage,
    own: &BoxMask,
    all: &[BoxMask],
    extra_dilate: usize,
) -> Option<RingStats> {
    let b = own.bbox;
    let (w, h) = box_size(b);
    let mut mine = GrayImage::new(w, h);
    own.paste_into(&mut mine, (b[0], b[1]));
    let mut every = GrayImage::new(w, h);
    for m in all {
        m.paste_into(&mut every, (b[0], b[1]));
    }
    let core = dilated(&mine, extra_dilate);
    let outer = dilated(&core, RING.1);
    let inner = dilated(&core, RING.0);
    let blocked = dilated(&every, RING.0);
    let (mut n, mut sum, mut sum_sq) = (0usize, 0f64, 0f64);
    for (x, y, o) in outer.enumerate_pixels() {
        if o[0] == 0 || inner.get_pixel(x, y)[0] != 0 || blocked.get_pixel(x, y)[0] != 0 {
            continue;
        }
        let (px, py) = (b[0] + x as i32, b[1] + y as i32);
        if px < 0 || py < 0 || px as u32 >= page.width() || py as u32 >= page.height() {
            continue;
        }
        let l = f64::from(luma(page.get_pixel(px as u32, py as u32)));
        n += 1;
        sum += l;
        sum_sq += l * l;
    }
    if n < MIN_RING_PIXELS {
        return None;
    }
    let mean = sum / n as f64;
    Some(RingStats {
        mean: mean as f32,
        std_dev: ((sum_sq / n as f64 - mean * mean).max(0.0)).sqrt() as f32,
    })
}

/// The client's texture test on the ring just outside `bbox` (page pixels), with the
/// ring scaled from its 768-wide sample to the page. An empty ring counts as plain.
fn client_textured(page: &RgbImage, bbox: [i32; 4]) -> bool {
    let ring = (CLIENT_RING * page.width() as f32 / CLIENT_WIDTH)
        .round()
        .max(CLIENT_RING) as i32;
    let (w, h) = (page.width() as i32, page.height() as i32);
    let mut px = Vec::new();
    for y in (bbox[1] - ring).max(0)..(bbox[3] + ring).min(h) {
        for x in (bbox[0] - ring).max(0)..(bbox[2] + ring).min(w) {
            if x < bbox[0] || x >= bbox[2] || y < bbox[1] || y >= bbox[3] {
                px.push(page.get_pixel(x as u32, y as u32).0);
            }
        }
    }
    if px.is_empty() {
        return false;
    }
    let median = [0, 1, 2].map(|c| {
        let mut v: Vec<u8> = px.iter().map(|p| p[c]).collect();
        v.sort_unstable();
        f32::from(v[v.len() / 2])
    });
    let near = px
        .iter()
        .filter(|p| {
            let d2: f32 = (0..3).map(|c| (f32::from(p[c]) - median[c]).powi(2)).sum();
            d2.sqrt() <= CLIENT_DELTA
        })
        .count();
    (near as f32 / px.len() as f32) < CLIENT_SHARE
}

/// Whether the region needs a patch: everything except a flat light background, which
/// the client fills itself. A ring that cannot be measured counts as needing one.
fn needs_patch(page: &RgbImage, own: &BoxMask, all: &[BoxMask], extra_dilate: usize) -> bool {
    let flat_light = ring_stats(page, own, all, extra_dilate)
        .is_some_and(|s| s.std_dev <= TEXTURE_THRESHOLD && s.mean >= FLAT_LIGHT_MIN);
    !flat_light || client_textured(page, own.bbox)
}

/// Outer background ring (px outside the dilated mask) sampled for halo median luma.
const HALO_BG_RING: (usize, usize) = (8, 14);
/// Maximum distance (px) contrast-guided halo expansion may grow beyond the dilated mask.
const HALO_MAX_PX: usize = 6;
/// Minimum luma difference from the outer background median to count as a halo pixel.
const HALO_LUMA_DELTA: f32 = 38.0;
/// Gentler luma difference for flat light bubbles so faint anti-aliased fringes and specks
/// are caught without eating into the flat background.
const FLAT_HALO_LUMA_DELTA: f32 = 22.0;
/// Largest enclosed unmasked pocket (px) inside thick white-filled SFX strokes to fill.
const MAX_HOLE_AREA: usize = 4000;
/// Maximum distance (px) solid-white highlight/halo expansion may grow beyond `core`.
const WHITE_HALO_MAX_PX: usize = 10;
/// Minimum luma for a pixel to count as part of a white highlight/halo.
const WHITE_HALO_LUMA: f32 = 220.0;
/// Minimum 3x3 neighborhood luma for solid-white halo expansion so screentone gaps are skipped.
const WHITE_HALO_SOLID_MIN: f32 = 205.0;

/// Expands `core` into connected high-contrast halo pixels (`|luma - bg_median| > HALO_LUMA_DELTA`)
/// up to [`HALO_MAX_PX`] px outside `core`, using the `8..14 px` outer ring as background.
fn expand_halo(crop: &RgbImage, core: &GrayImage, every: &GrayImage) -> GrayImage {
    expand_halo_delta(crop, core, every, HALO_LUMA_DELTA)
}

fn expand_halo_delta(
    crop: &RgbImage,
    core: &GrayImage,
    every: &GrayImage,
    delta: f32,
) -> GrayImage {
    let (w, h) = (core.width(), core.height());
    let outer = dilated(core, HALO_BG_RING.1);
    let inner = dilated(core, HALO_BG_RING.0);
    let blocked = dilated(every, 2);
    let mut bg_lumas = Vec::new();
    for (x, y, o) in outer.enumerate_pixels() {
        if o[0] == 0 || inner.get_pixel(x, y)[0] != 0 || blocked.get_pixel(x, y)[0] != 0 {
            continue;
        }
        bg_lumas.push(luma(crop.get_pixel(x, y)));
    }
    if bg_lumas.len() < MIN_RING_PIXELS {
        return core.clone();
    }
    let mid = bg_lumas.len() / 2;
    let (_, &mut bg_median, _) = bg_lumas.select_nth_unstable_by(mid, f32::total_cmp);
    let near_bg = bg_lumas
        .iter()
        .filter(|&&l| (l - bg_median).abs() <= delta)
        .count();
    // Only grow into halo pixels when the outer ring is a coherent background
    // (not alternating hatching/stripes where half the background itself exceeds delta).
    if near_bg * 10 < bg_lumas.len() * 7 {
        return core.clone();
    }

    let mut out = core.clone();
    let mut frontier: Vec<(u32, u32)> = Vec::new();
    for (x, y, p) in core.enumerate_pixels() {
        if p[0] > 0 {
            frontier.push((x, y));
        }
    }
    for _step in 0..HALO_MAX_PX {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for &(x, y) in &frontier {
            let x0 = x.saturating_sub(1);
            let y0 = y.saturating_sub(1);
            let x1 = (x + 1).min(w.saturating_sub(1));
            let y1 = (y + 1).min(h.saturating_sub(1));
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if out.get_pixel(nx, ny)[0] > 0 {
                        continue;
                    }
                    let px_luma = luma(crop.get_pixel(nx, ny));
                    // On light backgrounds, dark/mid-grey pixels outside `core` are line art
                    // (faces, hair, bubble borders) rather than text fringes.
                    if bg_median >= FLAT_LIGHT_MIN && px_luma < 140.0 {
                        continue;
                    }
                    if (px_luma - bg_median).abs() > delta {
                        out.put_pixel(nx, ny, Luma([255]));
                        next.push((nx, ny));
                    }
                }
            }
        }
        frontier = next;
    }
    out
}

/// Fills enclosed `0` pockets in `mask` up to `max_area` px (e.g. unmasked interiors of
/// thick white-filled SFX strokes). Pockets touching the crop border are left alone.
fn fill_small_holes(mask: &GrayImage, max_area: usize) -> GrayImage {
    let (w, h) = (mask.width(), mask.height());
    let mut visited = vec![false; (w * h) as usize];
    let mut out = mask.clone();
    let mut queue = std::collections::VecDeque::new();
    let mut comp = Vec::new();
    for y0 in 0..h {
        for x0 in 0..w {
            let idx0 = (y0 * w + x0) as usize;
            if mask.get_pixel(x0, y0)[0] > 0 || visited[idx0] {
                continue;
            }
            visited[idx0] = true;
            queue.clear();
            comp.clear();
            queue.push_back((x0, y0));
            let mut touches_border = false;
            while let Some((x, y)) = queue.pop_front() {
                comp.push((x, y));
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    touches_border = true;
                }
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let nidx = (ny * w + nx) as usize;
                    if mask.get_pixel(nx, ny)[0] == 0 && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
            if !touches_border && comp.len() <= max_area {
                for &(cx, cy) in &comp {
                    out.put_pixel(cx, cy, Luma([255]));
                }
            }
        }
    }
    out
}

/// Expands `core` into connected solid-white highlights/halos on non-light backgrounds
/// (dark, textured, or screentone), stopping before halftone dots.
fn expand_solid_white_halo(crop: &RgbImage, core: &GrayImage, every: &GrayImage) -> GrayImage {
    let (w, h) = (core.width(), core.height());
    let outer = dilated(core, HALO_BG_RING.1);
    let inner = dilated(core, HALO_BG_RING.0);
    let blocked = dilated(every, 2);
    let mut bg_lumas = Vec::new();
    for (x, y, o) in outer.enumerate_pixels() {
        if o[0] == 0 || inner.get_pixel(x, y)[0] != 0 || blocked.get_pixel(x, y)[0] != 0 {
            continue;
        }
        bg_lumas.push(luma(crop.get_pixel(x, y)));
    }
    if bg_lumas.len() < MIN_RING_PIXELS {
        return core.clone();
    }
    let mid = bg_lumas.len() / 2;
    let (_, &mut bg_median, _) = bg_lumas.select_nth_unstable_by(mid, f32::total_cmp);
    let light_count = bg_lumas.iter().filter(|&&l| l >= FLAT_LIGHT_MIN).count();
    // Skip only when the ring is genuinely flat light (>= 90% bright); light screentone
    // has a bright median too, but dark halftone dots keep the bright share below 90%.
    if bg_median >= FLAT_LIGHT_MIN && light_count * 10 >= bg_lumas.len() * 9 {
        return core.clone();
    }

    let is_solid_white = |x: u32, y: u32| -> bool {
        if luma(crop.get_pixel(x, y)) < WHITE_HALO_LUMA {
            return false;
        }
        let x0 = x.saturating_sub(1);
        let y0 = y.saturating_sub(1);
        let x1 = (x + 1).min(w.saturating_sub(1));
        let y1 = (y + 1).min(h.saturating_sub(1));
        for ny in y0..=y1 {
            for nx in x0..=x1 {
                if core.get_pixel(nx, ny)[0] == 0
                    && luma(crop.get_pixel(nx, ny)) < WHITE_HALO_SOLID_MIN
                {
                    return false;
                }
            }
        }
        true
    };

    let mut out = core.clone();
    let mut frontier: Vec<(u32, u32)> = core
        .enumerate_pixels()
        .filter(|(_, _, p)| p[0] > 0)
        .map(|(x, y, _)| (x, y))
        .collect();
    for _step in 0..WHITE_HALO_MAX_PX {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for &(x, y) in &frontier {
            let x0 = x.saturating_sub(1);
            let y0 = y.saturating_sub(1);
            let x1 = (x + 1).min(w.saturating_sub(1));
            let y1 = (y + 1).min(h.saturating_sub(1));
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if out.get_pixel(nx, ny)[0] == 0 && is_solid_white(nx, ny) {
                        out.put_pixel(nx, ny, Luma([255]));
                        next.push((nx, ny));
                    }
                }
            }
        }
        frontier = next;
    }
    // Catch the 1 px outer anti-aliased edge of the white highlight.
    let mut fringe = Vec::new();
    for (x, y, p) in out.enumerate_pixels() {
        if p[0] == 0 {
            continue;
        }
        let x0 = x.saturating_sub(1);
        let y0 = y.saturating_sub(1);
        let x1 = (x + 1).min(w.saturating_sub(1));
        let y1 = (y + 1).min(h.saturating_sub(1));
        for ny in y0..=y1 {
            for nx in x0..=x1 {
                if out.get_pixel(nx, ny)[0] == 0 && luma(crop.get_pixel(nx, ny)) >= WHITE_HALO_LUMA
                {
                    fringe.push((nx, ny));
                }
            }
        }
    }
    for (fx, fy) in fringe {
        out.put_pixel(fx, fy, Luma([255]));
    }
    out
}

/// Dilates `mask` by `radius` px, stopping at dark bubble/panel borders (`luma < 90`)
/// beyond the immediate 1 px glyph fringe when the immediate background around `mask` is light.
fn dilated_preserving_borders(crop: &RgbImage, mask: &GrayImage, radius: usize) -> GrayImage {
    if radius <= 1 {
        return dilated(mask, radius);
    }
    let inner = dilated(mask, 1);
    let ring = dilated(&inner, 2);
    let mut ring_lumas: Vec<f32> = ring
        .enumerate_pixels()
        .filter(|&(x, y, p)| p[0] > 0 && inner.get_pixel(x, y)[0] == 0)
        .map(|(x, y, _)| luma(crop.get_pixel(x, y)))
        .collect();
    let bg_light = if ring_lumas.len() >= MIN_RING_PIXELS {
        let mid = ring_lumas.len() / 2;
        let (_, &mut med, _) = ring_lumas.select_nth_unstable_by(mid, f32::total_cmp);
        med >= FLAT_LIGHT_MIN
    } else {
        false
    };
    if !bg_light {
        return dilated(mask, radius);
    }
    let mut out = inner;
    let (w, h) = (out.width(), out.height());
    let mut frontier: Vec<(u32, u32)> = out
        .enumerate_pixels()
        .filter(|(_, _, p)| p[0] > 0)
        .map(|(x, y, _)| (x, y))
        .collect();
    for _step in 1..radius {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for &(x, y) in &frontier {
            let x0 = x.saturating_sub(1);
            let y0 = y.saturating_sub(1);
            let x1 = (x + 1).min(w.saturating_sub(1));
            let y1 = (y + 1).min(h.saturating_sub(1));
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if out.get_pixel(nx, ny)[0] > 0 {
                        continue;
                    }
                    // Keep dark/mid-grey bubble outlines and panel borders intact outside the 1 px fringe.
                    if luma(crop.get_pixel(nx, ny)) < 140.0 {
                        continue;
                    }
                    out.put_pixel(nx, ny, Luma([255]));
                    next.push((nx, ny));
                }
            }
        }
        frontier = next;
    }
    out
}

/// Inpaints one region. `run` is the model: CHW RGB 0..1 image plus 0/1 mask in, CHW out.
fn inpaint_region(
    page: &RgbImage,
    clamped: [i32; 4],
    own: &BoxMask,
    all: &[BoxMask],
    extra_dilate: usize,
    run: RunModel<'_>,
) -> Result<RgbImage> {
    let win = window(own.bbox, page.width(), page.height());
    let origin = (win.x as i32, win.y as i32);
    let mut every = GrayImage::new(win.s, win.s);
    for m in all.iter().filter(|m| m.overlaps(win)) {
        m.paste_into(&mut every, origin);
    }
    let mut mine = GrayImage::new(win.s, win.s);
    own.paste_into(&mut mine, origin);

    let crop = imageops::crop_imm(page, win.x, win.y, win.s, win.s).to_image();
    let mut core = dilated_preserving_borders(&crop, &mine, extra_dilate);
    if needs_patch(page, own, all, extra_dilate) {
        core = fill_small_holes(&core, MAX_HOLE_AREA);
        core = expand_halo(&crop, &core, &every);
        core = expand_solid_white_halo(&crop, &core, &every);
    }
    let mut every_dilated = dilated_preserving_borders(&crop, &every, extra_dilate);
    for (x, y, p) in core.enumerate_pixels() {
        if p[0] > 0 {
            every_dilated.put_pixel(x, y, Luma([255]));
        }
    }
    let side = SIDE as u32;
    let small = imageops::resize(&crop, side, side, imageops::FilterType::Lanczos3);
    let mask_small = imageops::resize(&every_dilated, side, side, imageops::FilterType::Nearest);
    let plane = SIDE * SIDE;
    let mut img = vec![0f32; 3 * plane];
    for (x, y, p) in small.enumerate_pixels() {
        let k = y as usize * SIDE + x as usize;
        for c in 0..3 {
            img[c * plane + k] = f32::from(p[c]) / 255.0;
        }
    }
    let mask: Vec<f32> = mask_small.pixels().map(|p| f32::from(p[0] > 127)).collect();
    let out = run(&img, &mask)?;
    if out.len() < 3 * plane {
        bail!(
            "model output has {} values, expected {}",
            out.len(),
            3 * plane
        );
    }
    let mut res = RgbImage::new(side, side);
    for (x, y, p) in res.enumerate_pixels_mut() {
        let k = y as usize * SIDE + x as usize;
        *p = Rgb([0, 1, 2].map(|c| (out[c * plane + k] * 255.0).round().clamp(0.0, 255.0) as u8));
    }
    let inpainted = imageops::resize(&res, win.s, win.s, imageops::FilterType::Lanczos3);

    // Paste back only this region's own mask, with a feathered edge. Blurring a
    // further-dilated mask keeps the alpha at 1 over the whole core.
    let alpha = imageops::blur(&dilated(&core, 1), FEATHER_SIGMA);
    let [l, t, r, b] = clamped;
    let mut patch =
        imageops::crop_imm(page, l as u32, t as u32, (r - l) as u32, (b - t) as u32).to_image();
    for (x, y, a) in alpha.enumerate_pixels() {
        if a[0] == 0 {
            continue;
        }
        let (px, py) = (origin.0 + x as i32, origin.1 + y as i32);
        if px < l || px >= r || py < t || py >= b {
            continue;
        }
        let a = f32::from(a[0]) / 255.0;
        let src = inpainted.get_pixel(x, y);
        let dst = patch.get_pixel_mut((px - l) as u32, (py - t) as u32);
        for c in 0..3 {
            dst[c] = (f32::from(src[c]) * a + f32::from(dst[c]) * (1.0 - a)).round() as u8;
        }
    }
    Ok(patch)
}

fn encode_png(img: &RgbImage) -> Result<String> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive)
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            ExtendedColorType::Rgb8,
        )?;
    Ok(STANDARD.encode(out))
}

/// Patches for every textured region of `page`; `run` is the model (see [`inpaint_region`]).
///
/// # Errors
/// The model failed or a patch cannot be encoded.
pub fn clean_page(
    page: &RgbImage,
    regions: &[Region],
    extra_dilate: usize,
    run: RunModel<'_>,
) -> Result<Vec<Patch>> {
    clean_page_with_sfx(page, regions, extra_dilate, true, run)
}

/// Patches for every textured region of `page`, optionally skipping `RegionRole::Sfx` regions
/// when `skip_sfx_inpaint` is true.
///
/// # Errors
/// The model failed or a patch cannot be encoded.
pub fn clean_page_with_sfx(
    page: &RgbImage,
    regions: &[Region],
    extra_dilate: usize,
    skip_sfx_inpaint: bool,
    run: RunModel<'_>,
) -> Result<Vec<Patch>> {
    let specs: Vec<CleanSpec> = regions
        .iter()
        .filter(|r| {
            !(skip_sfx_inpaint
                && r.role == Some(RegionRole::Sfx)
                && (r.bubble.is_none() || r.style == Some(RegionStyle::BrushSfx)))
        })
        .filter_map(|r| {
            let mask = r.mask.clone()?;
            Some(CleanSpec {
                id: r.id,
                patch_box: r.bbox,
                mask_box: r.bbox,
                mask: Some(mask),
                force: false,
            })
        })
        .collect();
    clean_with_specs(page, &specs, extra_dilate, run)
}

/// Derives a foreground stroke mask from `page` inside `bbox` when `seg` produced no mask.
fn fallback_stroke_mask(page: &RgbImage, bbox: [i32; 4]) -> Option<BoxMask> {
    let clamped = clamp_box(bbox, page.width(), page.height())?;
    let [l, t, r, b] = clamped;
    let (w, h) = ((r - l) as u32, (b - t) as u32);
    let mut lumas = Vec::with_capacity((w * h) as usize);
    for y in t as u32..b as u32 {
        for x in l as u32..r as u32 {
            lumas.push(luma(page.get_pixel(x, y)));
        }
    }
    if lumas.is_empty() {
        return None;
    }
    let mid = lumas.len() / 2;
    let (_, &mut bg, _) = lumas.select_nth_unstable_by(mid, f32::total_cmp);
    let mut gray = GrayImage::new(w, h);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            let px = page.get_pixel(l as u32 + x, t as u32 + y);
            if (luma(px) - bg).abs() >= 45.0 {
                gray.put_pixel(x, y, Luma([255]));
                any = true;
            }
        }
    }
    any.then_some(BoxMask {
        bbox: clamped,
        gray,
    })
}

/// Share of a region box that must still read as strokes after cleaning to run a second pass.
pub const LEFTOVER_MIN_SHARE: f32 = 0.004;

/// Specs for a second cleaning pass over an already cleaned page: regions with a mask whose
/// surroundings are flat (a textured surrounding would read as strokes) and where
/// [`fallback_stroke_mask`] still finds at least [`LEFTOVER_MIN_SHARE`] of the box as strokes.
pub fn leftover_specs(cleaned: &RgbImage, regions: &[Region]) -> Vec<CleanSpec> {
    regions
        .iter()
        .filter(|r| r.mask.is_some() && !client_textured(cleaned, r.bbox))
        .filter(|r| {
            let area =
                ((r.bbox[2] - r.bbox[0]).max(0) as f32) * ((r.bbox[3] - r.bbox[1]).max(0) as f32);
            fallback_stroke_mask(cleaned, r.bbox).is_some_and(|m| {
                let set = m.gray.pixels().filter(|p| p[0] > 0).count() as f32;
                area > 0.0 && set >= LEFTOVER_MIN_SHARE * area
            })
        })
        .map(|r| CleanSpec {
            id: r.id,
            patch_box: r.bbox,
            mask_box: r.bbox,
            mask: None,
            force: true,
        })
        .collect()
}

/// Samples the median RGB of the light background ring around `own`, away from every mask.
fn sample_flat_bg_rgb(
    page: &RgbImage,
    own: &BoxMask,
    all: &[BoxMask],
    extra_dilate: usize,
) -> Option<[u8; 3]> {
    let b = own.bbox;
    let (w, h) = box_size(b);
    let mut mine = GrayImage::new(w, h);
    own.paste_into(&mut mine, (b[0], b[1]));
    let mut every = GrayImage::new(w, h);
    for m in all {
        m.paste_into(&mut every, (b[0], b[1]));
    }
    let core = dilated(&mine, extra_dilate);
    let outer = dilated(&core, RING.1);
    let inner = dilated(&core, RING.0);
    let blocked = dilated(&every, RING.0);
    let mut chans = [Vec::new(), Vec::new(), Vec::new()];
    for (x, y, o) in outer.enumerate_pixels() {
        if o[0] == 0 || inner.get_pixel(x, y)[0] != 0 || blocked.get_pixel(x, y)[0] != 0 {
            continue;
        }
        let (px, py) = (b[0] + x as i32, b[1] + y as i32);
        if px < 0 || py < 0 || px as u32 >= page.width() || py as u32 >= page.height() {
            continue;
        }
        let p = page.get_pixel(px as u32, py as u32);
        if luma(p) < FLAT_LIGHT_MIN - 20.0 {
            continue;
        }
        for c in 0..3 {
            chans[c].push(p[c]);
        }
    }
    if chans[0].len() < MIN_RING_PIXELS {
        return None;
    }
    let mid = chans[0].len() / 2;
    Some([0, 1, 2].map(|c| {
        let (_, &mut med, _) = chans[c].select_nth_unstable(mid);
        med
    }))
}

/// Adds isolated non-background connected components inside `region_rect` (in crop
/// coordinates) that do not touch the `region_rect` boundary, catching tiny specks or
/// missed punctuation without erasing bubble borders that cross the box edge.
fn sweep_isolated_specks(
    crop: &RgbImage,
    core: &mut GrayImage,
    bg: Rgb<u8>,
    region_rect: [u32; 4],
) {
    let [rl, rt, rr, rb] = region_rect;
    if rr <= rl || rb <= rt {
        return;
    }
    let bg_luma = luma(&bg);
    let rw = (rr - rl) as usize;
    let rh = (rb - rt) as usize;
    let mut seen = vec![false; rw * rh];
    let mut stack = Vec::new();
    let mut comp = Vec::new();
    for sy in 0..rh {
        for sx in 0..rw {
            let idx = sy * rw + sx;
            if seen[idx] {
                continue;
            }
            let cx = rl + sx as u32;
            let cy = rt + sy as u32;
            if core.get_pixel(cx, cy)[0] > 0 {
                continue;
            }
            if (luma(crop.get_pixel(cx, cy)) - bg_luma).abs() < FLAT_HALO_LUMA_DELTA {
                continue;
            }
            seen[idx] = true;
            stack.push((sx, sy));
            comp.clear();
            let mut touches_edge = false;
            while let Some((x, y)) = stack.pop() {
                if x == 0 || y == 0 || x + 1 == rw || y + 1 == rh {
                    touches_edge = true;
                }
                comp.push((x, y));
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= rw || ny >= rh {
                        continue;
                    }
                    let nidx = ny * rw + nx;
                    if seen[nidx] {
                        continue;
                    }
                    let px = rl + nx as u32;
                    let py = rt + ny as u32;
                    if core.get_pixel(px, py)[0] > 0 {
                        continue;
                    }
                    if (luma(crop.get_pixel(px, py)) - bg_luma).abs() >= FLAT_HALO_LUMA_DELTA {
                        seen[nidx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            if !touches_edge {
                for &(x, y) in &comp {
                    core.put_pixel(rl + x as u32, rt + y as u32, Luma([255]));
                }
            }
        }
    }
}

/// Fills uniform light speech bubbles directly with their sampled background colour instead
/// of running LaMa, returning `(region_id, cleaned_bbox)` for each region that was filled.
/// Regions with textured, dark, or indeterminate surroundings are left untouched for LaMa.
pub fn clean_flat_bubbles(
    page: &mut RgbImage,
    regions: &[Region],
    extra_dilate: usize,
) -> Vec<(usize, [i32; 4])> {
    if page.width() == 0 || page.height() == 0 {
        return Vec::new();
    }
    let snapshot = page.clone();
    let masks: Vec<Option<BoxMask>> = regions
        .iter()
        .map(|r| r.mask.as_ref().and_then(|m| BoxMask::from_mask(r.bbox, m)))
        .collect();
    let all: Vec<BoxMask> = masks.iter().flatten().cloned().collect();
    let mut cleaned = Vec::new();
    let pad = extra_dilate as i32 + 6;

    for (region, own) in regions.iter().zip(&masks) {
        if region.bubble.is_none() {
            continue;
        }
        let Some(own) = own else { continue };
        if needs_patch(&snapshot, own, &all, extra_dilate) {
            continue;
        }
        let Some(bg_rgb) = sample_flat_bg_rgb(&snapshot, own, &all, extra_dilate) else {
            continue;
        };
        let Some(patch_box) = clamp_box(
            [
                region.bbox[0] - pad,
                region.bbox[1] - pad,
                region.bbox[2] + pad,
                region.bbox[3] + pad,
            ],
            snapshot.width(),
            snapshot.height(),
        ) else {
            continue;
        };
        let [pl, pt, pr, pb] = patch_box;
        let (pw, ph) = ((pr - pl) as u32, (pb - pt) as u32);
        let origin = (pl, pt);

        let mut mine = GrayImage::new(pw, ph);
        own.paste_into(&mut mine, origin);
        let mut every = GrayImage::new(pw, ph);
        for m in &all {
            if m.bbox[0] < pr && m.bbox[2] > pl && m.bbox[1] < pb && m.bbox[3] > pt {
                m.paste_into(&mut every, origin);
            }
        }

        let crop = imageops::crop_imm(&snapshot, pl as u32, pt as u32, pw, ph).to_image();
        let core = dilated_preserving_borders(&crop, &mine, extra_dilate);
        let mut core = expand_halo_delta(&crop, &core, &every, FLAT_HALO_LUMA_DELTA);

        if let Some([rl, rt, rr, rb]) = clamp_box(region.bbox, snapshot.width(), snapshot.height())
        {
            sweep_isolated_specks(
                &crop,
                &mut core,
                Rgb(bg_rgb),
                [
                    (rl - pl) as u32,
                    (rt - pt) as u32,
                    (rr - pl) as u32,
                    (rb - pt) as u32,
                ],
            );
        }

        let alpha = imageops::blur(&dilated(&core, 1), 0.75);
        for (x, y, a) in alpha.enumerate_pixels() {
            if a[0] == 0 {
                continue;
            }
            let px = (pl + x as i32) as u32;
            let py = (pt + y as i32) as u32;
            let dst = page.get_pixel_mut(px, py);
            // Never soften a dark bubble/panel border outside `core`.
            if core.get_pixel(x, y)[0] == 0 && luma(dst) < 90.0 {
                continue;
            }
            let a = f32::from(a[0]) / 255.0;
            for c in 0..3 {
                dst[c] = (f32::from(bg_rgb[c]) * a + f32::from(dst[c]) * (1.0 - a)).round() as u8;
            }
        }
        cleaned.push((region.id, patch_box));
    }
    cleaned
}

/// Patches for caller-specified [`CleanSpec`]s; `run` is the model (see [`inpaint_region`]).
///
/// # Errors
/// The model failed or a patch cannot be encoded.
pub fn clean_with_specs(
    page: &RgbImage,
    specs: &[CleanSpec],
    extra_dilate: usize,
    run: RunModel<'_>,
) -> Result<Vec<Patch>> {
    if page.width() == 0 || page.height() == 0 {
        return Ok(Vec::new());
    }
    let masks: Vec<Option<BoxMask>> = specs
        .iter()
        .map(|s| match &s.mask {
            Some(m) => BoxMask::from_mask(s.mask_box, m),
            None if s.force => fallback_stroke_mask(page, s.mask_box),
            None => None,
        })
        .collect();
    let all: Vec<BoxMask> = masks.iter().flatten().cloned().collect();
    let mut patches = Vec::new();
    for (spec, own) in specs.iter().zip(&masks) {
        let Some(own) = own else { continue };
        let Some(clamped) = clamp_box(spec.patch_box, page.width(), page.height()) else {
            continue;
        };
        if !spec.force && !needs_patch(page, own, &all, extra_dilate) {
            debug!(region = spec.id, "flat light background, not inpainted");
            continue;
        }
        let patch = inpaint_region(page, clamped, own, &all, extra_dilate, run)?;
        patches.push(Patch {
            id: spec.id,
            bbox: clamped,
            png: encode_png(&patch)?,
        });
    }
    Ok(patches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mask::Mask;

    fn region_with_mask(id: usize, bbox: [i32; 4], mask: &GrayImage) -> Region {
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(
                mask.as_raw(),
                mask.width(),
                mask.height(),
                ExtendedColorType::L8,
            )
            .unwrap();
        Region {
            id,
            bbox,
            vertical: true,
            text: "x".into(),
            conf: 1.0,
            lines: Vec::new(),
            mask: Some(Mask {
                w: mask.width(),
                h: mask.height(),
                png: STANDARD.encode(png),
            }),
            bubble: None,
            outline: None,
            contour: Vec::new(),
            room: None,
            lobes: Vec::new(),
            role: None,
            style: None,
            split: None,
            placement: None,
        }
    }

    /// 20x20 box mask with a 4x4 text blob in the middle.
    fn blob_mask() -> GrayImage {
        let mut m = GrayImage::new(20, 20);
        for y in 8..12 {
            for x in 8..12 {
                m.put_pixel(x, y, Luma([255]));
            }
        }
        m
    }

    fn striped_page() -> RgbImage {
        RgbImage::from_fn(200, 200, |_, y| {
            if y % 4 < 2 {
                Rgb([20, 20, 20])
            } else {
                Rgb([235, 235, 235])
            }
        })
    }

    #[test]
    fn leftover_specs_find_strokes_on_a_flat_surrounding_only() {
        let mask = blob_mask();
        let region = region_with_mask(7, [90, 90, 110, 110], &mask);
        let white = RgbImage::from_pixel(200, 200, Rgb([245, 245, 245]));
        assert!(leftover_specs(&white, std::slice::from_ref(&region)).is_empty());

        let mut dirty = white.clone();
        for y in 98..102 {
            for x in 98..102 {
                dirty.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        let specs = leftover_specs(&dirty, std::slice::from_ref(&region));
        assert_eq!(specs.len(), 1);
        assert_eq!((specs[0].id, specs[0].patch_box), (7, [90, 90, 110, 110]));
        assert!(specs[0].mask.is_none() && specs[0].force);

        // Hatched surroundings read as texture: skipped.
        let mut hatched = striped_page();
        for y in 98..102 {
            for x in 98..102 {
                hatched.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        assert!(leftover_specs(&hatched, std::slice::from_ref(&region)).is_empty());
    }

    fn grey_model(_: &[f32], _: &[f32]) -> Result<Vec<f32>> {
        Ok(vec![0.5; 3 * SIDE * SIDE])
    }

    #[test]
    fn window_is_square_padded_and_clamped_to_the_page() {
        // 100 px box: 160 px window centred on it.
        let w = window([400, 400, 500, 500], 1000, 1500);
        assert_eq!((w.s, w.x, w.y), (160, 370, 370));
        // Small box: minimum window.
        assert_eq!(window([400, 400, 420, 420], 1000, 1500).s, 160);
        // Near the corner: pushed inside the page.
        let w = window([0, 0, 100, 100], 1000, 1500);
        assert_eq!((w.x, w.y), (0, 0));
        let w = window([950, 1450, 1000, 1500], 1000, 1500);
        assert_eq!((w.x + w.s, w.y + w.s), (1000, 1500));
        // Page smaller than the minimum window.
        assert_eq!(window([0, 0, 10, 10], 100, 120).s, 100);
    }

    #[test]
    fn box_is_clamped_to_the_page() {
        assert_eq!(
            clamp_box([-5, 10, 50, 300], 100, 200),
            Some([0, 10, 50, 200])
        );
        assert_eq!(clamp_box([120, 0, 150, 10], 100, 200), None);
    }

    #[test]
    fn only_a_flat_light_ring_is_left_to_the_client() {
        let m = blob_mask();
        let region = region_with_mask(1, [90, 90, 110, 110], &m);
        let own = BoxMask::new(&region).unwrap();
        let all = std::slice::from_ref(&own);
        let flat = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        assert!(!needs_patch(&flat, &own, all, DEFAULT_EXTRA_DILATE));
        assert!(
            ring_stats(&flat, &own, all, DEFAULT_EXTRA_DILATE)
                .unwrap()
                .std_dev
                < 1.0
        );
        assert!(needs_patch(
            &striped_page(),
            &own,
            all,
            DEFAULT_EXTRA_DILATE
        ));
        // Flat but dark or mid-grey: the client's own check passes, the server still patches.
        for grey in [20, 120, 190] {
            let page = RgbImage::from_pixel(200, 200, Rgb([grey; 3]));
            assert!(
                needs_patch(&page, &own, all, DEFAULT_EXTRA_DILATE),
                "grey {grey}"
            );
        }
    }

    #[test]
    fn region_the_client_calls_textured_gets_a_patch() {
        // Flat inside the box, but the thin ring just outside it is mostly art.
        let mut page = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        for y in 85..115 {
            for x in 85..115 {
                if (x + y) % 2 == 0 && (!(90..110).contains(&x) || !(90..110).contains(&y)) {
                    page.put_pixel(x, y, Rgb([30, 30, 30]));
                }
            }
        }
        let region = region_with_mask(1, [90, 90, 110, 110], &blob_mask());
        let own = BoxMask::new(&region).unwrap();
        assert!(client_textured(&page, own.bbox));
        assert!(needs_patch(
            &page,
            &own,
            std::slice::from_ref(&own),
            DEFAULT_EXTRA_DILATE
        ));
    }

    #[test]
    fn unmeasurable_ring_gets_a_patch() {
        // The mask fills the whole box: no ring left to prove the background is flat.
        let full = GrayImage::from_pixel(20, 20, Luma([255]));
        let region = region_with_mask(1, [90, 90, 110, 110], &full);
        let own = BoxMask::new(&region).unwrap();
        let flat = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        assert!(
            ring_stats(
                &flat,
                &own,
                std::slice::from_ref(&own),
                DEFAULT_EXTRA_DILATE
            )
            .is_none()
        );
        assert!(needs_patch(
            &flat,
            &own,
            std::slice::from_ref(&own),
            DEFAULT_EXTRA_DILATE
        ));
    }

    #[test]
    fn patch_covers_exactly_the_box_and_only_repaints_the_text() {
        let page = striped_page();
        let bbox = [90, 90, 110, 110];
        let regions = [region_with_mask(7, bbox, &blob_mask())];
        // Extra dilation 2 keeps the 20x20 box corners outside mask + dilation + feather.
        let patches = clean_page(&page, &regions, 2, &mut grey_model).unwrap();
        assert_eq!(patches.len(), 1);
        assert_eq!((patches[0].id, patches[0].bbox), (7, bbox));
        let bytes = STANDARD.decode(&patches[0].png).unwrap();
        let img = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgb8();
        assert_eq!(img.dimensions(), (20, 20));
        // Text centre: replaced by the model's grey.
        assert_eq!(img.get_pixel(10, 10), &Rgb([128, 128, 128]));
        // Box corner is outside mask + dilation + feather: the page pixel.
        assert_eq!(img.get_pixel(0, 0), page.get_pixel(90, 90));
        assert_eq!(img.get_pixel(19, 19), page.get_pixel(109, 109));
    }

    #[test]
    fn plain_page_and_maskless_regions_give_no_patches() {
        let flat = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        let bbox = [90, 90, 110, 110];
        let mut calls = 0;
        let mut counting = |_: &[f32], _: &[f32]| {
            calls += 1;
            grey_model(&[], &[])
        };
        let regions = [region_with_mask(1, bbox, &blob_mask())];
        assert!(
            clean_page(&flat, &regions, DEFAULT_EXTRA_DILATE, &mut counting)
                .unwrap()
                .is_empty()
        );
        let mut none = region_with_mask(2, bbox, &blob_mask());
        none.mask = None;
        assert!(
            clean_page(
                &striped_page(),
                &[none],
                DEFAULT_EXTRA_DILATE,
                &mut counting
            )
            .unwrap()
            .is_empty()
        );
        assert_eq!(calls, 0);
    }

    #[test]
    fn box_poking_out_of_the_page_is_clamped() {
        let page = striped_page();
        let regions = [region_with_mask(1, [-4, 190, 16, 210], &blob_mask())];
        // Extra dilation 2 keeps the 20x20 box corners outside mask + dilation + feather.
        let patches = clean_page(&page, &regions, 2, &mut grey_model).unwrap();
        let bytes = STANDARD.decode(&patches[0].png).unwrap();
        let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(patches[0].bbox, [0, 190, 16, 200]);
        assert_eq!(img.dimensions(), (16, 10));
    }

    #[test]
    fn clean_with_specs_respects_patch_box_and_force() {
        let flat = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        let region = region_with_mask(7, [90, 90, 110, 110], &blob_mask());
        let specs = [CleanSpec {
            id: 7,
            patch_box: [80, 85, 130, 115],
            mask_box: region.bbox,
            mask: region.mask,
            force: true,
        }];
        let patches = clean_with_specs(&flat, &specs, 2, &mut grey_model).unwrap();
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].id, 7);
        assert_eq!(patches[0].bbox, [80, 85, 130, 115]);
        let bytes = STANDARD.decode(&patches[0].png).unwrap();
        let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(img.dimensions(), (50, 30));
    }

    #[test]
    fn clean_with_specs_derives_stroke_mask_when_missing_and_forced() {
        let mut page = RgbImage::from_pixel(200, 200, Rgb([250, 250, 250]));
        for y in 94..106 {
            for x in 96..104 {
                page.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        let specs = [CleanSpec {
            id: 3,
            patch_box: [85, 85, 115, 115],
            mask_box: [85, 85, 115, 115],
            mask: None,
            force: true,
        }];
        let patches = clean_with_specs(&page, &specs, 2, &mut grey_model).unwrap();
        assert_eq!(patches.len(), 1);
        let bytes = STANDARD.decode(&patches[0].png).unwrap();
        let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_ne!(*img.get_pixel(15, 15), Rgb([15, 15, 15]));
    }

    #[test]
    fn default_dilate_preserves_pixels_outside_tight_stroke_margin() {
        let page = striped_page();
        // 40x40 box with a 4x4 blob at the centre (18..22).
        let mut mask = GrayImage::new(40, 40);
        for y in 18..22 {
            for x in 18..22 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let bbox = [80, 80, 120, 120];
        let regions = [region_with_mask(1, bbox, &mask)];
        let patches = clean_page(&page, &regions, DEFAULT_EXTRA_DILATE, &mut grey_model).unwrap();
        assert_eq!(patches.len(), 1);
        let bytes = STANDARD.decode(&patches[0].png).unwrap();
        let img = image::load_from_memory(&bytes).unwrap().to_rgb8();
        // Centre is inpainted.
        assert_eq!(img.get_pixel(20, 20), &Rgb([128, 128, 128]));
        // 8 px away from the 4x4 blob (x=10, y=20) is untouched page artwork.
        assert_eq!(img.get_pixel(10, 20), page.get_pixel(90, 100));
    }

    #[test]
    fn sfx_region_skipped_when_enabled_and_erased_when_disabled_or_none() {
        let page = striped_page();
        let bbox = [90, 90, 110, 110];
        let mut sfx = region_with_mask(1, bbox, &blob_mask());
        sfx.role = Some(RegionRole::Sfx);

        // Skipped when skip_sfx_inpaint = true
        let patches = clean_page_with_sfx(
            &page,
            std::slice::from_ref(&sfx),
            DEFAULT_EXTRA_DILATE,
            true,
            &mut grey_model,
        )
        .unwrap();
        assert!(patches.is_empty());

        // Erased when skip_sfx_inpaint = false
        let patches = clean_page_with_sfx(
            &page,
            std::slice::from_ref(&sfx),
            DEFAULT_EXTRA_DILATE,
            false,
            &mut grey_model,
        )
        .unwrap();
        assert_eq!(patches.len(), 1);

        // Erased when role = None even with skip_sfx_inpaint = true
        let unlabelled = region_with_mask(2, bbox, &blob_mask());
        let patches = clean_page_with_sfx(
            &page,
            &[unlabelled],
            DEFAULT_EXTRA_DILATE,
            true,
            &mut grey_model,
        )
        .unwrap();
        assert_eq!(patches.len(), 1);

        // BrushSfx with a traced bubble is still skipped when skip_sfx_inpaint = true
        let mut brush_sfx_with_bubble = region_with_mask(3, bbox, &blob_mask());
        brush_sfx_with_bubble.role = Some(RegionRole::Sfx);
        brush_sfx_with_bubble.style = Some(RegionStyle::BrushSfx);
        brush_sfx_with_bubble.bubble = Some([0, 0, 128, 128]);
        let patches = clean_page_with_sfx(
            &page,
            &[brush_sfx_with_bubble],
            DEFAULT_EXTRA_DILATE,
            true,
            &mut grey_model,
        )
        .unwrap();
        assert!(patches.is_empty());
    }

    #[test]
    fn halo_expansion_captures_white_outline_on_grey_background() {
        let mut crop = RgbImage::from_pixel(64, 64, Rgb([200, 200, 200]));
        // White 4px outer outline around a 6x6 dark stroke at 29..35.
        for y in 25..39 {
            for x in 25..39 {
                crop.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        for y in 29..35 {
            for x in 29..35 {
                crop.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        let mut core = GrayImage::new(64, 64);
        for y in 28..36 {
            for x in 28..36 {
                core.put_pixel(x, y, Luma([255]));
            }
        }
        let expanded = expand_halo(&crop, &core, &core);
        // White outline at (25, 25) and (38, 38) is 3px outside `core` and must be captured.
        assert_eq!(expanded.get_pixel(25, 25)[0], 255);
        assert_eq!(expanded.get_pixel(38, 38)[0], 255);
        // Grey background outside the outline must remain untouched.
        assert_eq!(expanded.get_pixel(24, 24)[0], 0);
    }

    #[test]
    fn halo_expansion_does_not_bloat_on_uniform_background() {
        let crop = RgbImage::from_pixel(64, 64, Rgb([200, 200, 200]));
        let mut core = GrayImage::new(64, 64);
        for y in 28..36 {
            for x in 28..36 {
                core.put_pixel(x, y, Luma([255]));
            }
        }
        let expanded = expand_halo(&crop, &core, &core);
        assert_eq!(expanded.as_raw(), core.as_raw());
    }

    #[test]
    fn dilation_stops_at_dark_bubble_border_on_light_bg() {
        let mut crop = RgbImage::from_pixel(64, 64, Rgb([250, 250, 250]));
        // Black bubble border at x=20..23
        for y in 10..54 {
            for x in 20..23 {
                crop.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        // Text mask at x=25..35, y=24..40 (2 px away from the border)
        let mut mask = GrayImage::new(64, 64);
        for y in 24..40 {
            for x in 25..35 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let d = dilated_preserving_borders(&crop, &mask, 4);
        // 1px fringe at x=24 is included, but border at x=20..22 is preserved.
        assert_eq!(d.get_pixel(24, 30)[0], 255);
        assert_eq!(d.get_pixel(22, 30)[0], 0);
        assert_eq!(d.get_pixel(21, 30)[0], 0);
    }

    #[test]
    fn clean_flat_bubbles_fills_white_bubble_and_isolated_specks_without_touching_textured() {
        let mut page = RgbImage::from_pixel(200, 120, Rgb([250, 250, 250]));
        // Draw dark text inside region 1's mask, plus a missed isolated speck inside its bbox.
        let mut mask1 = GrayImage::new(40, 40);
        for y in 15..25 {
            for x in 15..25 {
                mask1.put_pixel(x, y, Luma([255]));
                page.put_pixel(20 + x, 20 + y, Rgb([10, 10, 10]));
            }
        }
        // Missed faint speck at (25, 25) inside bbox [20, 20, 60, 60]
        page.put_pixel(25, 25, Rgb([195, 195, 195]));
        let mut r1 = region_with_mask(1, [20, 20, 60, 60], &mask1);
        r1.bubble = Some([10, 10, 70, 70]);

        // Draw stripes on region 2 so it counts as textured and is skipped by flat cleanup.
        for y in 10..70 {
            for x in 110..170 {
                if x % 4 == 0 {
                    page.put_pixel(x, y, Rgb([40, 40, 40]));
                }
            }
        }
        let mut r2 = region_with_mask(2, [120, 20, 160, 60], &blob_mask());
        r2.bubble = Some([110, 10, 170, 70]);

        // Floating text without a bubble (`bubble: None`) must be left for LaMa even on light bg.
        let r3 = region_with_mask(3, [20, 20, 60, 60], &mask1);

        let cleaned = clean_flat_bubbles(&mut page, &[r1, r2, r3], DEFAULT_EXTRA_DILATE);
        assert_eq!(cleaned.len(), 1);
        assert_eq!(cleaned[0].0, 1);
        assert_eq!(page.get_pixel(40, 40), &Rgb([250, 250, 250]));
        assert_eq!(page.get_pixel(25, 25), &Rgb([250, 250, 250]));
        // Region 2's stripes are untouched.
        assert_eq!(page.get_pixel(124, 30), &Rgb([40, 40, 40]));
    }

    #[test]
    fn fill_small_holes_closes_enclosed_pocket_without_touching_border() {
        let mut mask = GrayImage::new(30, 30);
        // Hollow square 6..24 with a 4x4 interior hole at 13..17
        for y in 6..24 {
            for x in 6..24 {
                if !(13..17).contains(&x) || !(13..17).contains(&y) {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
        }
        let filled = fill_small_holes(&mask, MAX_HOLE_AREA);
        assert_eq!(filled.get_pixel(15, 15)[0], 255);
        assert_eq!(filled.get_pixel(0, 0)[0], 0);
    }

    #[test]
    fn expand_solid_white_halo_masks_white_outline_on_screentone_without_leaking() {
        let w = 80;
        let h = 80;
        // Screentone background: alternating dark dots every 4 px
        let mut crop = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
        for y in 0..h {
            for x in 0..w {
                if (x + y) % 3 == 0 {
                    crop.put_pixel(x, y, Rgb([40, 40, 40]));
                }
            }
        }
        // Solid white halo (25..55, 25..55) around black glyph core (33..47, 33..47)
        for y in 27..53 {
            for x in 27..53 {
                crop.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let mut core = GrayImage::new(w, h);
        for y in 33..47 {
            for x in 33..47 {
                crop.put_pixel(x, y, Rgb([10, 10, 10]));
                core.put_pixel(x, y, Luma([255]));
            }
        }
        let out = expand_solid_white_halo(&crop, &core, &core);
        // White halo pixels (e.g. 29, 29) are masked
        assert_eq!(out.get_pixel(29, 29)[0], 255);
        // Screentone pixels outside the halo (e.g. 10, 10) are not leaked into
        assert_eq!(out.get_pixel(10, 10)[0], 0);
    }
}
