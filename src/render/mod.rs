//! Page rendering: the job's render profile, cleaned-page composition and image encoding.
//!
//! Everything here is a pure image/data function (no I/O), so it is unit-testable with
//! synthetic pages. The pipeline that downloads pages, calls the translator and the
//! inpainter and caches results lives in `jobs`.

pub mod behavior;
pub mod fonts;
pub mod request;
pub mod typeset;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat as Container, RgbImage};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tracing::warn;

pub use self::behavior::RegionBehavior;
pub use self::typeset::{
    Drawn, LayoutTypesetter, TextItem, TypesetInput, Typesetter, has_text, normalize_text,
};
use crate::engine::inpaint::{INPAINT_VERSION, Patch};
use crate::engine::{PageResult, Region};
use crate::translate::{Glossary, TRANSLATE_VERSION, Translator, lang, parts};

/// Bumped when the composition (not the typesetter) changes output for the same input.
pub const RENDER_VERSION: u32 = 4;

/// JPEG quality of rendered pages.
const JPEG_QUALITY: u8 = 90;
/// Length of the hex keys (first characters of a sha256).
const KEY_LEN: usize = 16;

/// How the typeset text looks.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RenderStyle {
    /// A name from [`fonts::FONTS`].
    pub font: String,
    /// `None`: the median colour of the original ink (dark ink only in bubbles), else black.
    pub text_color: Option<[u8; 3]>,
    pub stroke_color: [u8; 3],
    /// Outline width as a fraction of the font size, `0..=0.3`.
    pub stroke_width: f32,
    /// Fill for text outside bubbles; falls back to `text_color`.
    pub art_text_color: Option<[u8; 3]>,
    pub min_size_px: Option<u32>,
    pub max_size_px: Option<u32>,
    /// Multiplies the maximum size, `0.5..=2.0`.
    pub font_scale: f32,
    /// Like `font_scale`, for text outside bubbles (art, SFX); `None` = `font_scale`.
    pub art_font_scale: Option<f32>,
    /// Line height as a multiple of the font size, `0.9..=1.6`.
    pub line_spacing: f32,
    pub uppercase: bool,
}

impl Default for RenderStyle {
    fn default() -> Self {
        Self {
            font: "comic-neue-bold".to_owned(),
            text_color: None,
            stroke_color: [255, 255, 255],
            stroke_width: 0.07,
            art_text_color: None,
            min_size_px: None,
            max_size_px: None,
            font_scale: 1.0,
            art_font_scale: None,
            line_spacing: 1.1,
            uppercase: true,
        }
    }
}

/// A style value outside its allowed range or an unknown name.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("{0}")]
pub struct StyleError(String);

impl RenderStyle {
    /// Stable string of every field, hashed into the render cache key.
    pub fn cache_key(&self) -> String {
        serde_json::to_string(self).expect("a style always serialises")
    }

    /// Check names and ranges.
    ///
    /// # Errors
    /// Unknown font (the message lists the valid names), or a number out of range.
    pub fn validate(&self) -> Result<(), StyleError> {
        if fonts::info(&self.font).is_none() {
            let names: Vec<&str> = fonts::FONTS.iter().map(|f| f.name).collect();
            return Err(StyleError(format!(
                "unknown font {:?}; valid fonts: {}",
                self.font,
                names.join(", ")
            )));
        }
        let art_scale = self.art_font_scale.unwrap_or(self.font_scale);
        let ranges = [
            ("art_font_scale", art_scale, 0.5, 2.0),
            ("stroke_width", self.stroke_width, 0.0, 0.3),
            ("font_scale", self.font_scale, 0.5, 2.0),
            ("line_spacing", self.line_spacing, 0.9, 1.6),
        ];
        for (name, v, lo, hi) in ranges {
            if !(lo..=hi).contains(&v) {
                return Err(StyleError(format!("{name} must be {lo}..={hi}, got {v}")));
            }
        }
        Ok(())
    }
}

/// Parse `#rrggbb` (the `#` is optional).
///
/// # Errors
/// Not six hex digits.
pub fn parse_hex_color(s: &str) -> Result<[u8; 3], StyleError> {
    let h = s.strip_prefix('#').unwrap_or(s);
    if h.len() != 6 || !h.is_ascii() {
        return Err(StyleError(format!("colour {s:?} is not #rrggbb")));
    }
    let byte = |i: usize| {
        u8::from_str_radix(&h[i..i + 2], 16)
            .map_err(|_| StyleError(format!("colour {s:?} is not #rrggbb")))
    };
    Ok([byte(0)?, byte(2)?, byte(4)?])
}

/// Format a colour as `#rrggbb`.
pub fn hex_color(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Where the translator in a profile came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslatorSource {
    Client,
    Server,
}

/// Translation and typesetting settings of a job (from `POST /v1/books`).
#[derive(Clone, Debug)]
pub struct RenderProfile {
    /// `"auto"` or a language code.
    pub source_lang: String,
    pub target_lang: String,
    pub translator: Arc<Translator>,
    pub translator_source: TranslatorSource,
    pub style: RenderStyle,
    pub skip_outside_bubbles: bool,
    pub use_context: bool,
    pub glossary: Glossary,
    /// Joined bubbles get one translation piece per lobe.
    pub split_parts: bool,
}

impl RenderProfile {
    /// Level-1 cache key: everything that changes the translated texts.
    pub fn translation_key(&self, ocr_version: u32, tgt: &str) -> String {
        let glossary = hash_parts(
            self.glossary
                .iter()
                .flat_map(|(a, b)| [a.as_str(), b.as_str()]),
        );
        hash_parts([
            &TRANSLATE_VERSION.to_string(),
            &ocr_version.to_string(),
            self.translator.engine_key(),
            &self.source_lang,
            tgt,
            &self.skip_outside_bubbles.to_string(),
            &self.use_context.to_string(),
            &self.split_parts.to_string(),
            &glossary,
        ])
    }

    /// Level-2 cache key: the texts plus everything that changes the drawn image, so a style
    /// change re-renders from the cached texts.
    #[expect(
        clippy::too_many_arguments,
        reason = "one hash key from all render inputs"
    )]
    pub fn render_key(
        &self,
        translation_key: &str,
        dilate: usize,
        format: ImageFormat,
        typesetter_version: u32,
        typeset_key: &str,
        flat_bubble_cleanup: bool,
        skip_sfx_inpaint: bool,
    ) -> String {
        hash_parts([
            translation_key,
            &RENDER_VERSION.to_string(),
            &INPAINT_VERSION.to_string(),
            &dilate.to_string(),
            &self.style.cache_key(),
            &typesetter_version.to_string(),
            typeset_key,
            if flat_bubble_cleanup { "1" } else { "0" },
            if skip_sfx_inpaint { "1" } else { "0" },
            format.extension(),
        ])
    }
}

/// First [`KEY_LEN`] hex characters of the sha256 over the parts (unambiguously separated).
fn hash_parts<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p.as_bytes());
    }
    hex::encode(h.finalize())[..KEY_LEN].to_owned()
}

/// Output image format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    #[default]
    Jpeg,
    /// Lossless only (the `image` crate has no lossy WebP encoder).
    Webp,
    Png,
}

/// An unknown image format name.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("unknown image format {0:?}; use jpeg, webp or png")]
pub struct ImageFormatError(String);

impl std::str::FromStr for ImageFormat {
    type Err = ImageFormatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => Ok(Self::Jpeg),
            "webp" => Ok(Self::Webp),
            "png" => Ok(Self::Png),
            _ => Err(ImageFormatError(s.to_owned())),
        }
    }
}

impl ImageFormat {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
            Self::Png => "image/png",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
            Self::Png => "png",
        }
    }

    /// Encode a page.
    ///
    /// # Errors
    /// The encoder failed.
    pub fn encode(self, page: &RgbImage) -> Result<Vec<u8>> {
        let (w, h) = page.dimensions();
        let mut out = Vec::new();
        match self {
            Self::Jpeg => JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY).write_image(
                page.as_raw(),
                w,
                h,
                ExtendedColorType::Rgb8,
            ),
            Self::Webp => WebPEncoder::new_lossless(&mut out).write_image(
                page.as_raw(),
                w,
                h,
                ExtendedColorType::Rgb8,
            ),
            Self::Png => {
                PngEncoder::new(&mut out).write_image(page.as_raw(), w, h, ExtendedColorType::Rgb8)
            }
        }
        .with_context(|| format!("encoding {}", self.extension()))?;
        Ok(out)
    }
}

/// Paste inpainted patches onto the page at their boxes. A patch whose size does not match
/// its box, or whose box leaves the page, is skipped with a warning.
///
/// # Errors
/// A patch is not valid base64 or PNG.
pub fn apply_patches(page: &mut RgbImage, patches: &[Patch]) -> Result<()> {
    for patch in patches {
        let bytes = STANDARD
            .decode(&patch.png)
            .with_context(|| format!("patch {}: bad base64", patch.id))?;
        let img = image::load_from_memory_with_format(&bytes, Container::Png)
            .with_context(|| format!("patch {}: bad png", patch.id))?
            .into_rgb8();
        let [l, t, r, b] = patch.bbox;
        let fits = l >= 0
            && t >= 0
            && r > l
            && b > t
            && (r as u32) <= page.width()
            && (b as u32) <= page.height();
        if !fits || img.dimensions() != ((r - l) as u32, (b - t) as u32) {
            warn!(id = patch.id, bbox = ?patch.bbox, got = ?img.dimensions(), "patch does not match its box, skipped");
            continue;
        }
        image::imageops::replace(page, &img, i64::from(l), i64::from(t));
    }
    Ok(())
}

/// The crop of a region in a rendered page: the union of its cleaned area and the rectangle
/// its text was drawn in, clamped to the page. `None` when nothing was drawn or the box is
/// empty after clamping.
pub fn crop_box(
    cleaned: Option<[i32; 4]>,
    drawn: [i32; 4],
    (w, h): (u32, u32),
) -> Option<[i32; 4]> {
    let [l, t, r, b] = cleaned.map_or(drawn, |c| {
        [
            c[0].min(drawn[0]),
            c[1].min(drawn[1]),
            c[2].max(drawn[2]),
            c[3].max(drawn[3]),
        ]
    });
    let clamped = [
        l.max(0),
        t.max(0),
        r.min(i32::try_from(w).unwrap_or(i32::MAX)),
        b.min(i32::try_from(h).unwrap_or(i32::MAX)),
    ];
    (clamped[2] > clamped[0] && clamped[3] > clamped[1]).then_some(clamped)
}

/// Per-region crops (PNG, base64) of a rendered page, one for every region whose text was
/// drawn; `cleaned` maps region ids to the boxes that were inpainted.
///
/// # Errors
/// A crop cannot be PNG-encoded.
pub fn region_crops(
    page: &RgbImage,
    cleaned: &BTreeMap<usize, [i32; 4]>,
    drawn: &[Drawn],
) -> Result<Vec<Patch>> {
    // A joined bubble is drawn as several pieces with one id: one patch covers them all.
    let mut rects: Vec<Drawn> = Vec::new();
    for d in drawn {
        match rects.iter_mut().find(|r| r.id == d.id) {
            Some(r) => {
                r.rect = [
                    r.rect[0].min(d.rect[0]),
                    r.rect[1].min(d.rect[1]),
                    r.rect[2].max(d.rect[2]),
                    r.rect[3].max(d.rect[3]),
                ];
            }
            None => rects.push(*d),
        }
    }
    let mut out = Vec::new();
    for d in &rects {
        let Some(bbox) = crop_box(cleaned.get(&d.id).copied(), d.rect, page.dimensions()) else {
            continue;
        };
        let [l, t, r, b] = bbox;
        let crop =
            image::imageops::crop_imm(page, l as u32, t as u32, (r - l) as u32, (b - t) as u32)
                .to_image();
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(
                crop.as_raw(),
                crop.width(),
                crop.height(),
                ExtendedColorType::Rgb8,
            )
            .with_context(|| format!("encoding crop {}", d.id))?;
        out.push(Patch {
            id: d.id,
            bbox,
            png: STANDARD.encode(png),
        });
    }
    Ok(out)
}

/// Median colour of the original ink of a region (its seg mask), when it has one.
fn sample_ink(original: &RgbImage, region: &Region) -> Option<[u8; 3]> {
    let mask = region.mask.as_ref()?.to_gray().ok()?;
    let [l, t, r, b] = region.bbox;
    let (bw, bh) = ((r - l).max(1) as f32, (b - t).max(1) as f32);
    let (mw, mh) = mask.dimensions();
    if mw == 0 || mh == 0 {
        return None;
    }
    let mut ch: [Vec<u8>; 3] = Default::default();
    for (mx, my, v) in mask.enumerate_pixels() {
        if v[0] < 128 {
            continue;
        }
        let x = l + ((mx as f32 + 0.5) * bw / mw as f32) as i32;
        let y = t + ((my as f32 + 0.5) * bh / mh as f32) as i32;
        if x < 0 || y < 0 || x as u32 >= original.width() || y as u32 >= original.height() {
            continue;
        }
        let p = original.get_pixel(x as u32, y as u32);
        for (c, v) in ch.iter_mut().zip(p.0) {
            c.push(v);
        }
    }
    if ch[0].is_empty() {
        return None;
    }
    let mut out = [0u8; 3];
    for (o, c) in out.iter_mut().zip(ch.iter_mut()) {
        c.sort_unstable();
        *o = c[c.len() / 2];
    }
    Some(out)
}

/// Whether `region` should be inpainted and typeset given its `translated` text and target `lang`.
///
/// Regions whose OCR text is already in `lang`, or whose translation is empty, symbol-only,
/// or identical to the original text (trimmed, case-insensitive), keep their original pixels.
#[must_use]
pub fn should_render(region: &Region, translated: &str, lang: &str) -> bool {
    if lang::is_already_target_lang(&region.text, lang) {
        return false;
    }
    let plain = parts::strip_marker(translated);
    let trimmed = plain.trim();
    if !has_text(trimmed) {
        return false;
    }
    trimmed.to_lowercase() != region.text.trim().to_lowercase()
}

/// Draw the translations onto the cleaned page.
///
/// Regions without a non-empty translation are left as cleaned.
///
/// # Errors
/// The typesetter failed.
#[expect(clippy::too_many_arguments, reason = "one pure composition step")]
pub fn compose(
    original: &RgbImage,
    mut cleaned: RgbImage,
    page: &PageResult,
    texts: &BTreeMap<usize, String>,
    style: &RenderStyle,
    lang: &str,
    split: bool,
    typesetter: &dyn Typesetter,
) -> Result<RenderedPage> {
    if original.dimensions() != cleaned.dimensions() {
        bail!(
            "cleaned page is {:?}, original is {:?}",
            cleaned.dimensions(),
            original.dimensions()
        );
    }
    let items: Vec<TextItem> = page
        .regions
        .iter()
        .flat_map(|r| {
            let Some(text) = texts
                .get(&r.id)
                .filter(|t| should_render(r, t, lang))
                .map(|t| t.trim())
            else {
                return Vec::new();
            };
            let ink = sample_ink(original, r);
            let region_font_px = deduce_raw_font_px(&r.lines, r.vertical);
            let item = |text: String, bbox, bubble, outline, contour, room, raw_font_px| TextItem {
                id: r.id,
                text,
                bbox,
                bubble,
                outline,
                contour,
                room,
                vertical: r.vertical,
                ink,
                role: r.role,
                style: r.style,
                raw_font_px,
            };
            let items = match region_parts(r, text, split) {
                Some(pieces) => pieces
                    .into_iter()
                    .map(|p| {
                        let lobe_px =
                            lobe_raw_font_px(&r.lines, p.outline, r.vertical).or(region_font_px);
                        item(
                            p.text,
                            p.bbox,
                            Some(p.bbox),
                            Some(p.outline),
                            Vec::new(),
                            None,
                            lobe_px,
                        )
                    })
                    .collect(),
                None => vec![item(
                    parts::strip_marker(text),
                    r.bbox,
                    r.bubble,
                    r.outline,
                    r.contour.clone(),
                    r.room,
                    region_font_px,
                )],
            };
            items
                .into_iter()
                .filter(|i| has_text(&i.text))
                .collect::<Vec<_>>()
        })
        .collect();
    let drawn = typesetter.typeset(
        &TypesetInput {
            original,
            items: &items,
            style,
            lang,
        },
        &mut cleaned,
    )?;
    Ok(RenderedPage(cleaned, drawn))
}

/// One lobe's piece of a region's translation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Part {
    /// Where to draw it: the lobe's inscribed rectangle.
    #[serde(rename = "box")]
    pub bbox: [i32; 4],
    /// Bounding box of the lobe's traced interior.
    pub outline: [i32; 4],
    pub text: String,
}

/// The pieces of `translated` per lobe of `region`, or `None` (draw one block): the
/// split is off, the region has no lobes, or the text has no clean place to cut.
pub fn region_parts(region: &Region, translated: &str, split: bool) -> Option<Vec<Part>> {
    if !split || region.lobes.len() < 2 {
        return None;
    }
    let weights: Vec<f32> = region
        .lobes
        .iter()
        .map(|l| l.text.chars().count() as f32)
        .collect();
    let pieces = parts::split_parts(translated, &weights)?;
    Some(
        region
            .lobes
            .iter()
            .zip(pieces)
            .map(|(lobe, text)| Part {
                bbox: lobe.bubble,
                outline: lobe.outline,
                text,
            })
            .collect(),
    )
}

/// Estimates the raw source font size (px) as the median line thickness across `lines`.
fn deduce_raw_font_px(lines: &[[i32; 4]], vertical: bool) -> Option<f32> {
    let mut sizes: Vec<f32> = lines
        .iter()
        .map(|l| if vertical { l[2] - l[0] } else { l[3] - l[1] } as f32)
        .filter(|&px| px >= 4.0)
        .collect();
    if sizes.is_empty() {
        return None;
    }
    sizes.sort_by(f32::total_cmp);
    let mid = sizes.len() / 2;
    Some(if sizes.len() % 2 == 1 {
        sizes[mid]
    } else {
        (sizes[mid - 1] + sizes[mid]) / 2.0
    })
}

/// Estimates the raw source font size for a single lobe from the lines whose centres lie inside `outline`.
fn lobe_raw_font_px(lines: &[[i32; 4]], outline: [i32; 4], vertical: bool) -> Option<f32> {
    let in_lobe: Vec<[i32; 4]> = lines
        .iter()
        .copied()
        .filter(|l| {
            let cx = (l[0] + l[2]) / 2;
            let cy = (l[1] + l[3]) / 2;
            cx >= outline[0] && cx <= outline[2] && cy >= outline[1] && cy <= outline[3]
        })
        .collect();
    deduce_raw_font_px(&in_lobe, vertical)
}

/// A finished page image and where each region's text was drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedPage(pub RgbImage, pub Vec<Drawn>);

impl RenderedPage {
    /// Encode in `format`.
    ///
    /// # Errors
    /// The encoder failed.
    pub fn encode(&self, format: ImageFormat) -> Result<Vec<u8>> {
        format.encode(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mask::Mask;
    use crate::translate::{BackendKind, TranslatorSpec};
    use image::{Luma, Rgb};

    fn profile(style: RenderStyle) -> RenderProfile {
        RenderProfile {
            source_lang: "auto".into(),
            target_lang: "en".into(),
            translator: Arc::new(Translator::new(
                TranslatorSpec::new(BackendKind::GoogleWeb),
                reqwest::Client::new(),
            )),
            translator_source: TranslatorSource::Server,
            style,
            skip_outside_bubbles: false,
            use_context: true,
            glossary: vec![],
            split_parts: true,
        }
    }

    fn png_b64(img: &RgbImage) -> String {
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(
                img.as_raw(),
                img.width(),
                img.height(),
                ExtendedColorType::Rgb8,
            )
            .unwrap();
        STANDARD.encode(out)
    }

    fn mask_b64(m: &image::GrayImage) -> Mask {
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(m.as_raw(), m.width(), m.height(), ExtendedColorType::L8)
            .unwrap();
        Mask {
            w: m.width(),
            h: m.height(),
            png: STANDARD.encode(out),
        }
    }

    #[test]
    fn crop_box_unions_clamps_and_skips_empty() {
        let page = (100, 80);
        // union of the cleaned area and the drawn text
        assert_eq!(
            crop_box(Some([10, 10, 40, 30]), [20, 20, 60, 35], page),
            Some([10, 10, 60, 35])
        );
        // no cleaned area: just the text
        assert_eq!(crop_box(None, [5, 5, 20, 20], page), Some([5, 5, 20, 20]));
        // clamped to the page
        assert_eq!(
            crop_box(Some([-10, -5, 30, 30]), [90, 70, 130, 100], page),
            Some([0, 0, 100, 80])
        );
        // entirely off the page
        assert_eq!(crop_box(None, [120, 10, 150, 30], page), None);
    }

    #[test]
    fn region_crops_cut_the_final_page() {
        let mut img = RgbImage::from_pixel(100, 80, image::Rgb([255, 255, 255]));
        img.put_pixel(25, 25, image::Rgb([0, 0, 0]));
        let cleaned = BTreeMap::from([(1, [10, 10, 30, 30])]);
        let drawn = [
            Drawn {
                id: 1,
                rect: [20, 20, 40, 35],
            },
            Drawn {
                id: 2,
                rect: [200, 0, 210, 5],
            },
        ];
        let crops = region_crops(&img, &cleaned, &drawn).unwrap();
        assert_eq!(crops.len(), 1, "off-page text has no crop");
        assert_eq!((crops[0].id, crops[0].bbox), (1, [10, 10, 40, 35]));
        let png = STANDARD.decode(&crops[0].png).unwrap();
        let back = image::load_from_memory(&png).unwrap().into_rgb8();
        assert_eq!(back.dimensions(), (30, 25));
        assert_eq!(back.get_pixel(15, 15), &image::Rgb([0, 0, 0]));
    }

    #[test]
    fn style_keys_and_validation() {
        let a = RenderStyle::default();
        let mut b = a.clone();
        assert_eq!(a.cache_key(), b.cache_key());
        b.stroke_width = 0.1;
        assert_ne!(a.cache_key(), b.cache_key());
        assert!(a.validate().is_ok());
        let bad = RenderStyle {
            font: "papyrus".into(),
            ..RenderStyle::default()
        };
        let msg = bad.validate().unwrap_err().to_string();
        assert!(
            msg.contains("comic-neue-bold") && msg.contains("papyrus"),
            "{msg}"
        );
        let bad = RenderStyle {
            font_scale: 3.0,
            ..RenderStyle::default()
        };
        assert!(bad.validate().is_err());
        let bad = RenderStyle {
            art_font_scale: Some(0.1),
            ..RenderStyle::default()
        };
        assert!(bad.validate().is_err());
        let mut c = a.clone();
        c.art_font_scale = Some(1.5);
        assert_ne!(a.cache_key(), c.cache_key());
    }

    #[test]
    fn colours_parse() {
        assert_eq!(parse_hex_color("#ff8000"), Ok([255, 128, 0]));
        assert_eq!(parse_hex_color("00ff00"), Ok([0, 255, 0]));
        assert!(parse_hex_color("#fff").is_err());
        assert!(parse_hex_color("#gggggg").is_err());
        assert!(parse_hex_color("#ééé").is_err());
        assert_eq!(hex_color([1, 2, 255]), "#0102ff");
    }

    #[test]
    fn style_change_rerenders_but_keeps_translation_key() {
        let p1 = profile(RenderStyle::default());
        let p2 = profile(RenderStyle {
            stroke_width: 0.12,
            ..RenderStyle::default()
        });
        let t1 = p1.translation_key(1, "en");
        assert_eq!(t1, p2.translation_key(1, "en"));
        assert_ne!(t1, p1.translation_key(1, "de"));
        assert_ne!(t1, p1.translation_key(2, "en"));
        let r1 = p1.render_key(&t1, 4, ImageFormat::Jpeg, 1, "", true, true);
        assert_ne!(
            r1,
            p2.render_key(&t1, 4, ImageFormat::Jpeg, 1, "", true, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 4, ImageFormat::Png, 1, "", true, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 5, ImageFormat::Jpeg, 1, "", true, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 4, ImageFormat::Jpeg, 2, "", true, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 4, ImageFormat::Jpeg, 1, "x", true, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 4, ImageFormat::Jpeg, 1, "", false, true)
        );
        assert_ne!(
            r1,
            p1.render_key(&t1, 4, ImageFormat::Jpeg, 1, "", true, false)
        );
        assert_eq!(r1.len(), 16);
    }

    #[test]
    fn formats_parse_and_encode() {
        assert_eq!("JPG".parse(), Ok(ImageFormat::Jpeg));
        assert_eq!("webp".parse(), Ok(ImageFormat::Webp));
        assert!("gif".parse::<ImageFormat>().is_err());
        let img = RgbImage::from_pixel(16, 12, Rgb([10, 200, 30]));
        for (f, magic) in [
            (ImageFormat::Jpeg, &[0xff, 0xd8][..]),
            (ImageFormat::Png, &[0x89, b'P'][..]),
            (ImageFormat::Webp, &b"RIFF"[..]),
        ] {
            let bytes = f.encode(&img).unwrap();
            assert!(bytes.starts_with(magic), "{f:?}");
            let back = image::load_from_memory(&bytes).unwrap();
            assert_eq!((back.width(), back.height()), (16, 12));
        }
    }

    #[test]
    fn patches_are_pasted_and_mismatches_skipped() {
        let mut page = RgbImage::from_pixel(40, 40, Rgb([255, 255, 255]));
        let red = RgbImage::from_pixel(10, 8, Rgb([255, 0, 0]));
        let patches = [
            Patch {
                id: 1,
                bbox: [5, 6, 15, 14],
                png: png_b64(&red),
            },
            // wrong size for its box
            Patch {
                id: 2,
                bbox: [20, 20, 25, 25],
                png: png_b64(&red),
            },
            // outside the page
            Patch {
                id: 3,
                bbox: [35, 35, 45, 43],
                png: png_b64(&red),
            },
        ];
        apply_patches(&mut page, &patches).unwrap();
        assert_eq!(page.get_pixel(5, 6), &Rgb([255, 0, 0]));
        assert_eq!(page.get_pixel(14, 13), &Rgb([255, 0, 0]));
        assert_eq!(page.get_pixel(15, 14), &Rgb([255, 255, 255]));
        assert_eq!(page.get_pixel(22, 22), &Rgb([255, 255, 255]));
        assert_eq!(page.get_pixel(38, 38), &Rgb([255, 255, 255]));
        let bad = Patch {
            id: 4,
            bbox: [0, 0, 1, 1],
            png: "!!".into(),
        };
        assert!(apply_patches(&mut page, &[bad]).is_err());
    }

    fn region(id: usize, bbox: [i32; 4], bubble: Option<[i32; 4]>, mask: Option<Mask>) -> Region {
        Region {
            id,
            bbox,
            vertical: true,
            text: "原文".into(),
            conf: 1.0,
            lines: vec![],
            mask,
            bubble,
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

    #[test]
    fn ink_is_the_median_of_masked_pixels() {
        let mut original = RgbImage::from_pixel(100, 100, Rgb([255, 255, 255]));
        let mut mask = image::GrayImage::new(20, 20);
        for y in 5..10 {
            for x in 5..10 {
                original.put_pixel(30 + x, 30 + y, Rgb([30, 20, 10]));
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let r = region(1, [30, 30, 50, 50], None, Some(mask_b64(&mask)));
        assert_eq!(sample_ink(&original, &r), Some([30, 20, 10]));
        assert_eq!(
            sample_ink(&original, &region(2, [30, 30, 50, 50], None, None)),
            None
        );
    }

    #[test]
    fn compose_draws_only_translated_regions() {
        let original = RgbImage::from_pixel(400, 300, Rgb([255, 255, 255]));
        let cleaned = original.clone();
        let page = PageResult {
            index: 0,
            w: 400,
            h: 300,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![
                region(1, [100, 80, 180, 200], Some([60, 50, 220, 240]), None),
                region(2, [300, 20, 340, 100], None, None),
            ],
            error: None,
        };
        let texts = BTreeMap::from([(1, "Hello there".to_owned()), (2, "  ".to_owned())]);
        let ts = LayoutTypesetter::new();
        let out = compose(
            &original,
            cleaned,
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            true,
            &ts,
        )
        .unwrap();
        assert!(!out.1.is_empty(), "drawn rects are reported");
        let changed = |x0: u32, y0: u32, x1: u32, y1: u32| {
            (y0..y1).any(|y| (x0..x1).any(|x| out.0.get_pixel(x, y) != original.get_pixel(x, y)))
        };
        assert!(changed(60, 50, 220, 240));
        assert!(!changed(250, 0, 400, 300), "untranslated region untouched");
        assert!(
            compose(
                &original,
                RgbImage::new(10, 10),
                &page,
                &texts,
                &RenderStyle::default(),
                "en",
                true,
                &ts
            )
            .is_err()
        );
    }

    fn two_lobe_region() -> Region {
        let mut r = region(1, [100, 40, 140, 360], Some([80, 20, 160, 380]), None);
        r.outline = Some([40, 10, 200, 390]);
        r.lobes = vec![
            crate::engine::Lobe {
                bbox: [100, 40, 140, 160],
                bubble: [60, 30, 180, 170],
                outline: [40, 10, 200, 190],
                text: "あいうえお".into(),
            },
            crate::engine::Lobe {
                bbox: [100, 240, 140, 360],
                bubble: [60, 230, 180, 370],
                outline: [40, 210, 200, 390],
                text: "かきくけこ".into(),
            },
        ];
        r
    }

    #[test]
    fn compose_draws_one_block_per_lobe() {
        let original = RgbImage::from_pixel(240, 400, Rgb([255, 255, 255]));
        let page = PageResult {
            index: 0,
            w: 240,
            h: 400,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![two_lobe_region()],
            error: None,
        };
        let texts = BTreeMap::from([(1, "Hello there. ¶ Bye now.".to_owned())]);
        let ts = LayoutTypesetter::new();
        let run = |split| {
            compose(
                &original,
                original.clone(),
                &page,
                &texts,
                &RenderStyle::default(),
                "en",
                split,
                &ts,
            )
            .unwrap()
        };
        let split = run(true);
        assert_eq!(split.1.len(), 2, "{:?}", split.1);
        assert!(split.1.iter().all(|d| d.id == 1));
        let outlines = [[40, 10, 200, 190], [40, 210, 200, 390]];
        for (d, o) in split.1.iter().zip(outlines) {
            assert!(
                d.rect[0] >= o[0] && d.rect[1] >= o[1] && d.rect[2] <= o[2] && d.rect[3] <= o[3],
                "{d:?} outside {o:?}"
            );
        }
        let one = run(false);
        assert_eq!(one.1.len(), 1, "{:?}", one.1);
        let parts = region_parts(&page.regions[0], &texts[&1], true).expect("parts");
        assert_eq!(parts[1].text, "Bye now.");
        assert!(region_parts(&page.regions[0], &texts[&1], false).is_none());
    }

    #[test]
    fn compose_skips_already_target_lang_and_unchanged_regions() {
        let original = RgbImage::from_pixel(400, 300, Rgb([255, 255, 255]));
        let mut r1 = region(1, [40, 40, 120, 100], Some([20, 20, 140, 120]), None);
        r1.text = "OK".into();
        let mut r2 = region(2, [200, 40, 300, 100], Some([180, 20, 320, 120]), None);
        r2.text = "STOP".into();
        let r3 = region(3, [40, 160, 160, 240], Some([20, 140, 180, 260]), None);
        let page = PageResult {
            index: 0,
            w: 400,
            h: 300,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![r1, r2, r3],
            error: None,
        };
        // r1 is already English, r2 is identical (case-insensitive) to source, r3 is translated.
        let texts = BTreeMap::from([
            (1, "Okay".to_owned()),
            (2, " stop ".to_owned()),
            (3, "Translated".to_owned()),
        ]);
        let ts = LayoutTypesetter::new();
        let out = compose(
            &original,
            original.clone(),
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            true,
            &ts,
        )
        .unwrap();
        assert_eq!(out.1.len(), 1);
        assert_eq!(out.1[0].id, 3);
    }
}
