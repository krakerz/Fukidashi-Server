//! The [`Typesetter`] seam and the deterministic layout typesetter.
//!
//! Fit approach (ideas from the Koharu renderer, own implementation): for every line count
//! the words are broken into balanced lines, the largest font size at which the widest line
//! and the block height fit the target box is computed, and the line count that allows the
//! biggest size wins. Dialogue sizes are then capped to the page median so a page looks even.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::Result;
use cosmic_text::{
    Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Weight, Wrap,
};
use image::{GrayImage, Luma, Rgb, RgbImage};
use tracing::debug;

use super::RenderStyle;
use super::behavior::RegionBehavior;
use super::fonts::{self, FontInfo, FontStatus, FontStore};
use crate::engine::{RegionRole, RegionStyle};
use crate::layout::{LayoutTuning, SharedLayout, TypesetTuning};

/// Art text counts as clearly larger than the dialogue when its box is this many times
/// wider (in the square root of the area) than the median bubble.
const ART_LARGER: f32 = 1.5;
/// Hyphenation must make the text at least this much bigger to be used.
const HYPHEN_GAIN: f32 = 1.20;
/// Letters that must stay on each side of a hyphen.
const HYPHEN_SIDE: usize = 3;
/// Most lines tried per item.
const MAX_LINES: usize = 12;
/// Words with at most this many letters are never hyphenated.
const HYPHEN_MIN_WORD: usize = 6;
/// Size at which text is measured (widths scale linearly with the font size).
const REF_PX: f32 = 64.0;
/// Absolute lower bound of the size range in pixels.
const MIN_PX_FLOOR: f32 = 8.0;
/// Fill and stroke closer than this in luminance get a contrasting stroke.
const MIN_CONTRAST: f32 = 60.0;
/// Minimum gap (px) kept between neighbouring floating text boxes.
const SIBLING_GAP: f32 = 6.0;
/// Minimum padding (px) inside a traced bubble/lobe outline.
const MIN_BUBBLE_PAD: f32 = 4.0;
/// Font size cap multiplier for `RegionStyle::Shout` regions.
const SHOUT_MAX_SCALE: f32 = 1.25;

/// One translated region to draw.
#[derive(Debug, Clone, PartialEq)]
pub struct TextItem {
    pub id: usize,
    pub text: String,
    /// Text box of the region, `[l, t, r, b]` in page pixels.
    pub bbox: [i32; 4],
    /// Inscribed rectangle of the surrounding bubble; `None` for text on art.
    pub bubble: Option<[i32; 4]>,
    /// Bounding box of the traced bubble interior.
    pub outline: Option<[i32; 4]>,
    /// Horizontal `[l, r]` interior spans sampled across `outline` height.
    pub contour: Vec<[i32; 2]>,
    /// Light-background widening room for text without a bubble.
    pub room: Option<[i32; 4]>,
    /// The source text was vertical (columns).
    pub vertical: bool,
    /// Median colour of the original ink, when it could be sampled.
    pub ink: Option<[u8; 3]>,
    /// Semantic role predicted by the region classifier, when available.
    pub role: Option<RegionRole>,
    /// Visual lettering style predicted by the region classifier, when available.
    pub style: Option<RegionStyle>,
    /// Deduced source font size (px) from the raw page's text lines, when available.
    pub raw_font_px: Option<f32>,
}

fn effective_bubble(item: &TextItem) -> Option<[i32; 4]> {
    item.bubble
        .filter(|&b| crate::engine::bubble::rect_covers_box(b, item.bbox))
}

fn is_art(item: &TextItem) -> bool {
    effective_bubble(item).is_none()
}

fn should_fill_bubble(item: &TextItem, tune: &TypesetTuning) -> bool {
    tune.fill_bubble && !is_art(item) && !has_leaked_sfx_bubble(item)
}

fn has_leaked_sfx_bubble(item: &TextItem) -> bool {
    let Some(b) = effective_bubble(item) else {
        return false;
    };
    if item.role != Some(RegionRole::Sfx) {
        return false;
    }
    if item.style != Some(RegionStyle::BrushSfx) && item.outline.is_some() {
        return false;
    }
    let b_rect = Rect::from_i32(b);
    let bbox = Rect::from_i32(item.bbox);
    let both_axes = b_rect.width() > bbox.width() * 2.0 && b_rect.height() > bbox.height() * 2.0;
    let b_area = b_rect.width().max(0.0) * b_rect.height().max(0.0);
    let bbox_area = (bbox.width().max(0.0) * bbox.height().max(0.0)).max(1.0);
    both_axes || b_area > bbox_area * 5.0
}

/// Where an item was drawn: the tight box of its stroke and fill pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drawn {
    pub id: usize,
    /// `[l, t, r, b]` in page pixels.
    pub rect: [i32; 4],
}

/// Everything a typesetter gets for one page.
#[derive(Debug)]
pub struct TypesetInput<'a> {
    /// The untouched page (a model-based typesetter may want it).
    pub original: &'a RgbImage,
    pub items: &'a [TextItem],
    pub style: &'a RenderStyle,
    /// Target language code; selects hyphenation and script fonts.
    pub lang: &'a str,
}

/// Draws translated text onto a cleaned page.
pub trait Typesetter: Send + Sync {
    /// Bumped whenever the output for the same input changes (part of the render cache key).
    fn version(&self) -> u32;

    /// Key of the layout settings in use (empty at defaults); part of the render cache key.
    fn tuning_key(&self) -> String {
        String::new()
    }

    /// Draw every item onto `out`, the cleaned page; returns where each item was drawn
    /// (items with nothing to draw are absent).
    ///
    /// # Errors
    /// The typesetter failed; the page is left as it was or partly drawn.
    fn typeset(&self, input: &TypesetInput<'_>, out: &mut RgbImage) -> Result<Vec<Drawn>>;
}

/// Deterministic typesetter: embedded fonts, cosmic-text shaping, line-count search.
pub struct LayoutTypesetter {
    fonts: Mutex<FontSystem>,
    swash: Mutex<SwashCache>,
    store: Option<Arc<FontStore>>,
    loaded: Mutex<HashSet<&'static str>>,
    tuning: SharedLayout,
    behavior: Arc<RwLock<RegionBehavior>>,
}

impl std::fmt::Debug for LayoutTypesetter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutTypesetter").finish_non_exhaustive()
    }
}

impl Default for LayoutTypesetter {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutTypesetter {
    /// Embedded fonts only.
    pub fn new() -> Self {
        Self {
            fonts: Mutex::new(fonts::font_system()),
            swash: Mutex::new(SwashCache::new()),
            store: None,
            loaded: Mutex::new(HashSet::new()),
            tuning: Arc::new(RwLock::new(LayoutTuning::default())),
            behavior: Arc::new(RwLock::new(RegionBehavior::default())),
        }
    }

    /// Read layout knobs from the live settings.
    #[must_use]
    pub fn with_tuning(mut self, tuning: SharedLayout) -> Self {
        self.tuning = tuning;
        self
    }

    /// Read per-class role/style overrides from the live settings.
    #[must_use]
    pub fn with_behavior(mut self, behavior: Arc<RwLock<RegionBehavior>>) -> Self {
        self.behavior = behavior;
        self
    }

    /// Also use downloaded script fonts (CJK, Thai) once the store has them.
    #[must_use]
    pub fn with_font_store(mut self, store: Arc<FontStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Load the downloaded font a language needs into the font system, once.
    fn load_script_font(&self, lang: &str, fs: &mut FontSystem) {
        let (Some(store), Some(name)) = (&self.store, fonts::script_font_for(lang)) else {
            return;
        };
        let mut loaded = self
            .loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if loaded.contains(name) || store.status(name) != FontStatus::Ready {
            return;
        }
        match store.read(name) {
            Ok(bytes) => {
                fs.db_mut().load_font_data(bytes);
                if let Some(font) = fonts::info(name) {
                    loaded.insert(font.name);
                }
            }
            Err(e) => debug!(font = name, error = %format!("{e:#}"), "script font unreadable"),
        }
    }
}

impl Typesetter for LayoutTypesetter {
    fn version(&self) -> u32 {
        11
    }

    fn tuning_key(&self) -> String {
        self.tuning.read().expect("lock poisoned").typeset_key()
    }

    fn typeset(&self, input: &TypesetInput<'_>, out: &mut RgbImage) -> Result<Vec<Drawn>> {
        let mut fs = self
            .fonts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut swash = self
            .swash
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.load_script_font(input.lang, &mut fs);
        let font = fonts::info(&input.style.font)
            .or_else(|| fonts::info("comic-neue-bold"))
            .expect("the default font exists");
        let hyphenate = input.lang == "en" || input.lang.starts_with("en-");
        let (pw, ph) = out.dimensions();
        let fold = fonts::script_font_for(input.lang).is_none();
        let behavior = self.behavior.read().expect("lock poisoned").clone();
        let mut coverage = Coverage::new(&mut fs);
        let item_styles: Vec<RenderStyle> = input
            .items
            .iter()
            .map(|item| behavior.resolve_style(input.style, item.role, item.style))
            .collect();
        let texts: Vec<String> = input
            .items
            .iter()
            .zip(&item_styles)
            .map(|(item, st)| {
                let text = normalize_text(&item.text, fold);
                let text = if st.uppercase {
                    text.to_uppercase()
                } else {
                    text
                };
                coverage.retain_covered(&text)
            })
            .collect();

        let tune = self.tuning.read().expect("lock poisoned").typeset;
        let active: Vec<(&TextItem, String, RenderStyle)> = input
            .items
            .iter()
            .zip(texts)
            .zip(item_styles)
            .filter(|((_, text), _)| has_text(text))
            .map(|((item, text), st)| (item, text, st))
            .collect();
        let active_items: Vec<&TextItem> = active.iter().map(|(item, _, _)| *item).collect();
        let mut geos: Vec<Geometry> = active_items
            .iter()
            .map(|item| target_box(item, pw, ph, &tune))
            .collect();
        let initial_inners: Vec<Rect> = geos.iter().map(|g| g.inner).collect();
        deoverlap_floating(&active_items, &mut geos, &tune);

        let mut planned = Vec::new();
        for (idx, (((item, text, eff_style), mut geo), init_inner)) in
            active.into_iter().zip(geos).zip(initial_inners).enumerate()
        {
            if geo.inner.width() < 1.0 || geo.inner.height() < 1.0 {
                continue;
            }
            let art = is_art(item);
            let contour = contour_for(idx, &active_items, &geo, &init_inner, &tune);
            let (min_px, mut max_px) = size_bounds(ph, &eff_style, art);
            if item.style == Some(RegionStyle::Shout) {
                max_px *= SHOUT_MAX_SCALE;
            }
            let fit_min = if effective_bubble(item).is_some() && item.outline.is_some() {
                MIN_PX_FLOOR.min(min_px)
            } else {
                min_px
            };
            if should_fill_bubble(item, &tune) {
                if eff_style.max_size_px.is_none() {
                    let h = contour.map_or(geo.inner.height(), |c| {
                        (c.outline.height() - 2.0 * c.pad).max(geo.inner.height())
                    });
                    max_px = max_px.max(h * eff_style.font_scale);
                }
            } else if tune.font_size_aware
                && !tune.fill_bubble
                && let Some(raw_px) = item.raw_font_px
            {
                let scale = if art {
                    eff_style.art_font_scale.unwrap_or(eff_style.font_scale)
                } else {
                    eff_style.font_scale
                };
                max_px = (raw_px * scale).clamp(fit_min, max_px);
            }
            let item_font = fonts::info(&eff_style.font).unwrap_or(font);
            let mut measurer = Measurer::new(&mut fs, item_font);
            let fit = fit_text_with_contour(
                &mut measurer,
                &text,
                &geo.inner,
                contour,
                eff_style.line_spacing,
                (fit_min, max_px),
                hyphenate,
            );
            geo.clip = overflow_clip(&mut measurer, item, &geo, &fit, &eff_style, (pw, ph));
            planned.push(Planned {
                item,
                text,
                geo,
                contour,
                fit,
                bounds: (fit_min, max_px),
                style: eff_style,
                font: item_font,
            });
        }

        // One dialogue size per page: the median fitted bubble size is the baseline; a bubble
        // may grow up to `grow_limit` times it, art text stays at it unless its box is larger.
        let default_bubble_max = size_bounds(ph, input.style, false).1;
        let basis: Vec<(bool, f32, f32)> = planned
            .iter()
            .map(|p| {
                let art = is_art(p.item);
                let px = if should_fill_bubble(p.item, &tune) {
                    p.fit.px.min(default_bubble_max)
                } else {
                    p.fit.px
                };
                (art, px, p.geo.inner.width() * p.geo.inner.height())
            })
            .collect();
        for (p, cap) in planned.iter_mut().zip(size_caps(&basis, &tune)) {
            let fill = should_fill_bubble(p.item, &tune);
            if fill || (tune.font_size_aware && !tune.fill_bubble && p.item.raw_font_px.is_some()) {
                continue;
            }
            let Some(mut cap) = cap else { continue };
            if p.item.style == Some(RegionStyle::Shout) {
                cap *= SHOUT_MAX_SCALE;
            }
            if p.fit.px > cap {
                let mut measurer = Measurer::new(&mut fs, p.font);
                p.fit = fit_text_with_contour(
                    &mut measurer,
                    &p.text,
                    &p.geo.inner,
                    p.contour,
                    p.style.line_spacing,
                    (p.bounds.0, cap.max(p.bounds.0)),
                    hyphenate,
                );
                p.geo.clip =
                    overflow_clip(&mut measurer, p.item, &p.geo, &p.fit, &p.style, (pw, ph));
            }
        }

        let drawn = planned
            .iter()
            .filter_map(|p| {
                draw_item(&mut fs, &mut swash, p.font, p, &p.style, out).map(|rect| Drawn {
                    id: p.item.id,
                    rect,
                })
            })
            .collect();
        Ok(drawn)
    }
}

/// The clip box of an item. It always covers the laid-out text including its stroke (a word
/// wider than the box at the minimum size, hyphen pieces, the outline), so no glyph is cut.
fn overflow_clip(
    m: &mut Measurer<'_>,
    item: &TextItem,
    geo: &Geometry,
    fit: &Fit,
    style: &RenderStyle,
    (pw, ph): (u32, u32),
) -> Rect {
    let widest = fit.lines.iter().map(|l| m.width(l)).fold(0.0_f32, f32::max) * fit.px / REF_PX;
    let height = fit.lines.len() as f32 * fit.px * style.line_spacing;
    let margin = fit.px * style.stroke_width + 2.0;
    let (cx, cy) = geo.inner.centre();
    let text = Rect::with_size(cx, cy, widest + 2.0 * margin, height + 2.0 * margin);
    let expanded = Rect {
        l: geo.clip.l.min(text.l),
        t: geo.clip.t.min(text.t),
        r: geo.clip.r.max(text.r),
        b: geo.clip.b.max(text.b),
    }
    .clamped(pw, ph);
    if effective_bubble(item).is_some()
        && let Some(o) = item.outline
    {
        let o = Rect::from_i32(o).clamped(pw, ph);
        return Rect {
            l: expanded.l.max(o.l),
            t: expanded.t.max(o.t),
            r: expanded.r.min(o.r),
            b: expanded.b.min(o.b),
        };
    }
    expanded
}

/// Whether a text has anything to read: at least one letter or digit. Symbol-only text
/// (hearts, music notes, bare punctuation) is not typeset and its region is not cleaned.
pub fn has_text(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

/// Map fullwidth and typographic forms to plain ASCII (NFKC-like) and drop control
/// characters. With `fold` false (CJK or Thai targets) the fullwidth forms are kept.
pub fn normalize_text(text: &str, fold: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            c if c.is_control() && !c.is_whitespace() => {}
            '\u{3000}' => out.push(' '),
            _ if !fold => out.push(c),
            '\u{FF01}'..='\u{FF5E}' => {
                out.push(char::from_u32(u32::from(c) - 0xFEE0).unwrap_or(c));
            }
            '…' => out.push_str("..."),
            '‥' => out.push_str(".."),
            '。' => out.push('.'),
            '、' => out.push(','),
            '〜' => out.push('~'),
            '「' | '」' | '『' | '』' | '“' | '”' => out.push('"'),
            '‘' | '’' => out.push('\''),
            _ => out.push(c),
        }
    }
    if fold { tidy_punctuation(&out) } else { out }
}

/// Clean up how translators spell Japanese pauses: dot runs split by spaces
/// ("TOUCH. .. .. !") become one ellipsis, and no space is left before `!` or `?`
/// (so the mark can't wrap onto a line of its own).
fn tidy_punctuation(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '.' {
            // Take dots with single spaces between them: ". .. .." is one run.
            let (mut j, mut dots) = (i, 0);
            while j < chars.len() {
                if chars[j] == '.' {
                    dots += 1;
                    j += 1;
                } else if chars[j] == ' ' && chars.get(j + 1) == Some(&'.') {
                    j += 1;
                } else {
                    break;
                }
            }
            out.push_str(if dots >= 2 { "..." } else { "." });
            i = j;
            continue;
        }
        if matches!(chars[i], '!' | '?') {
            while out.ends_with(' ') {
                out.pop();
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Which characters some loaded font has a glyph for.
struct Coverage {
    fonts: Vec<std::sync::Arc<cosmic_text::Font>>,
    cache: HashMap<char, bool>,
}

impl Coverage {
    fn new(fs: &mut FontSystem) -> Self {
        let faces: Vec<_> = fs.db().faces().map(|f| (f.id, f.weight)).collect();
        let fonts = faces
            .into_iter()
            .filter_map(|(id, w)| fs.get_font(id, w))
            .collect();
        Self {
            fonts,
            cache: HashMap::new(),
        }
    }

    fn has(&mut self, c: char) -> bool {
        if c.is_whitespace() || c.is_ascii_graphic() {
            return true;
        }
        let fonts = &self.fonts;
        *self.cache.entry(c).or_insert_with(|| {
            fonts
                .iter()
                .any(|f| f.as_swash().charmap().map(u32::from(c)) != 0)
        })
    }

    /// `text` without the characters no font covers (they would draw as tofu boxes).
    fn retain_covered(&mut self, text: &str) -> String {
        text.chars().filter(|c| self.has(*c)).collect()
    }
}

struct Planned<'a> {
    item: &'a TextItem,
    text: String,
    geo: Geometry,
    contour: Option<Contour<'a>>,
    fit: Fit,
    bounds: (f32, f32),
    style: RenderStyle,
    font: &'static FontInfo,
}

#[derive(Clone, Copy)]
struct Contour<'a> {
    outline: Rect,
    spans: &'a [[i32; 2]],
    pad: f32,
    cy: f32,
}

impl Contour<'_> {
    /// Horizontal `[l, r]` span available across `[y_top, y_bot]` after inset `pad`.
    fn span_at(&self, y_top: f32, y_bot: f32) -> (f32, f32) {
        let h = self.outline.height();
        if h <= 0.0 || self.spans.is_empty() {
            return (0.0, 0.0);
        }
        if y_top < self.outline.t + self.pad || y_bot > self.outline.b - self.pad {
            return (0.0, 0.0);
        }
        let n = self.spans.len();
        let k0 = (((y_top - self.outline.t) / h) * n as f32).floor().max(0.0) as usize;
        let k1 = (((y_bot - self.outline.t) / h) * n as f32).floor().max(0.0) as usize;
        let k0 = k0.min(n - 1);
        let k1 = k1.min(n - 1);
        let mut l = f32::NEG_INFINITY;
        let mut r = f32::INFINITY;
        for &[sl, sr] in &self.spans[k0..=k1] {
            l = l.max(sl as f32 + self.pad);
            r = r.min(sr as f32 - self.pad);
        }
        if r > l { (l, r) } else { (0.0, 0.0) }
    }

    fn top_for(&self, block_h: f32) -> f32 {
        let min_top = self.outline.t + self.pad;
        let max_top = (self.outline.b - self.pad - block_h).max(min_top);
        (self.cy - block_h / 2.0).clamp(min_top, max_top)
    }
}

fn contour_for<'a>(
    idx: usize,
    items: &[&'a TextItem],
    geo: &Geometry,
    init_inner: &Rect,
    tune: &TypesetTuning,
) -> Option<Contour<'a>> {
    let item = items[idx];
    if effective_bubble(item).is_none() || item.contour.is_empty() || has_leaked_sfx_bubble(item) {
        return None;
    }
    // Shared bubbles (split by `deoverlap_floating` or containing multiple regions)
    // keep their rectangular `inner` box so sibling regions never overlap.
    if (geo.inner.l - init_inner.l).abs() > 0.5
        || (geo.inner.r - init_inner.r).abs() > 0.5
        || (geo.inner.t - init_inner.t).abs() > 0.5
        || (geo.inner.b - init_inner.b).abs() > 0.5
    {
        return None;
    }
    let outline_i32 = item.outline?;
    let outline = Rect::from_i32(outline_i32);
    // When `outline` is much larger than `geo.inner` (e.g. a bubble wrapping around an
    // interior chibi), `contour` spans can climb into the obstruction that `bubble` avoided.
    let inner_area = geo.inner.width() * geo.inner.height();
    let outline_area = outline.width() * outline.height();
    if inner_area > 0.0
        && outline_area > inner_area * 1.8
        && outline.height() > geo.inner.height() * 1.3
    {
        return None;
    }
    let shared = items.iter().enumerate().any(|(j, other)| {
        if j == idx {
            return false;
        }
        if other.outline == Some(outline_i32) {
            return true;
        }
        let ob = effective_bubble(other).unwrap_or(other.bbox);
        let ix0 = outline_i32[0].max(ob[0]);
        let iy0 = outline_i32[1].max(ob[1]);
        let ix1 = outline_i32[2].min(ob[2]);
        let iy1 = outline_i32[3].min(ob[3]);
        if ix1 <= ix0 || iy1 <= iy0 {
            return false;
        }
        let inter = f64::from(ix1 - ix0) * f64::from(iy1 - iy0);
        let ob_area = f64::from((ob[2] - ob[0]).max(1)) * f64::from((ob[3] - ob[1]).max(1));
        inter > ob_area.min(f64::from(outline_area)) * 0.15
    });
    if shared {
        return None;
    }
    let pad = (geo.outer.width().min(geo.outer.height()) * tune.padding).max(MIN_BUBBLE_PAD);
    Some(Contour {
        outline,
        spans: &item.contour,
        pad,
        cy: geo.inner.centre().1,
    })
}

/// The size cap of every item, from `(is_art, fitted size, box area)` per item. The
/// baseline is the median fitted size of the bubbles; `None` (no cap) when there are none.
fn size_caps(items: &[(bool, f32, f32)], tune: &TypesetTuning) -> Vec<Option<f32>> {
    let bubbles = || items.iter().filter(|i| !i.0);
    let mut sizes: Vec<f32> = bubbles().map(|i| i.1).collect();
    let mut areas: Vec<f32> = bubbles().map(|i| i.2).collect();
    let (Some(baseline), Some(area)) = (median(&mut sizes), median(&mut areas)) else {
        return vec![None; items.len()];
    };
    items
        .iter()
        .map(|&(art, _, a)| {
            Some(if art {
                let larger = (a / area.max(1.0)).sqrt() / ART_LARGER;
                baseline * larger.clamp(1.0, tune.art_max_factor)
            } else {
                baseline * tune.grow_limit
            })
        })
        .collect()
}

fn median(v: &mut [f32]) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.0
    })
}

/// `[l, t, r, b]` in floating page pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Rect {
    l: f32,
    t: f32,
    r: f32,
    b: f32,
}

impl Rect {
    fn from_i32(b: [i32; 4]) -> Self {
        Self {
            l: b[0] as f32,
            t: b[1] as f32,
            r: b[2] as f32,
            b: b[3] as f32,
        }
    }

    fn width(&self) -> f32 {
        self.r - self.l
    }

    fn height(&self) -> f32 {
        self.b - self.t
    }

    fn centre(&self) -> (f32, f32) {
        ((self.l + self.r) / 2.0, (self.t + self.b) / 2.0)
    }

    fn with_size(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        Self {
            l: cx - w / 2.0,
            t: cy - h / 2.0,
            r: cx + w / 2.0,
            b: cy + h / 2.0,
        }
    }

    fn clamped(self, pw: u32, ph: u32) -> Self {
        Self {
            l: self.l.clamp(0.0, pw as f32),
            t: self.t.clamp(0.0, ph as f32),
            r: self.r.clamp(0.0, pw as f32),
            b: self.b.clamp(0.0, ph as f32),
        }
    }

    fn inset(self, d: f32) -> Self {
        Self {
            l: self.l + d,
            t: self.t + d,
            r: (self.r - d).max(self.l + d),
            b: (self.b - d).max(self.t + d),
        }
    }
}

/// Where one item's text goes.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    /// Target box before padding.
    outer: Rect,
    /// Box the lines are fitted into (padded).
    inner: Rect,
    /// Nothing is drawn outside this (the target box before padding).
    clip: Rect,
}

fn target_box(item: &TextItem, pw: u32, ph: u32, tune: &TypesetTuning) -> Geometry {
    let bbox = Rect::from_i32(item.bbox);
    let bubble = effective_bubble(item);
    let outline = item.outline.map(Rect::from_i32);
    let room = item.room.map(Rect::from_i32);
    let mut outer = match (bubble, room) {
        (Some(b), _) => {
            let b_rect = Rect::from_i32(b);
            if has_leaked_sfx_bubble(item) {
                let g = bbox.width().min(bbox.height()) * tune.art_grow;
                let (cx, cy) = bbox.centre();
                let grown =
                    Rect::with_size(cx, cy, bbox.width() + 2.0 * g, bbox.height() + 2.0 * g);
                let clamped = Rect {
                    l: grown.l.max(b_rect.l),
                    t: grown.t.max(b_rect.t),
                    r: grown.r.min(b_rect.r),
                    b: grown.b.min(b_rect.b),
                };
                if clamped.width() >= 1.0 && clamped.height() >= 1.0 {
                    clamped
                } else {
                    b_rect
                }
            } else {
                b_rect
            }
        }
        (None, Some(room)) => room,
        (None, None) => {
            let g = bbox.width().min(bbox.height()) * tune.art_grow;
            let (cx, cy) = bbox.centre();
            Rect::with_size(cx, cy, bbox.width() + 2.0 * g, bbox.height() + 2.0 * g)
        }
    };
    // How far widening may reach: only light-background room for unbubbled text.
    // Bubbled text (`bubble.is_some()`) already uses an inscribed rectangle
    // computed from the traced fill, so widening toward the axis-aligned `outline`
    // would push text past curved oval walls or notched panel edges.
    let limit = match (bubble, room) {
        (None, Some(room)) => Some(room),
        _ => None,
    };
    // Horizontal output from vertical source: a tall narrow area is widened toward
    // the plugin's minimum aspect, centred and kept inside the limit.
    if item.vertical
        && outer.width() < tune.vertical_min_aspect * outer.height()
        && let Some(limit) = limit
    {
        let (cx, cy) = outer.centre();
        let w = (tune.vertical_min_aspect * outer.height())
            .min(limit.width())
            .max(outer.width());
        let lo = limit.l + w / 2.0;
        let hi = limit.r - w / 2.0;
        let cx = if hi >= lo { cx.clamp(lo, hi) } else { cx };
        outer = Rect::with_size(cx, cy, w, outer.height());
    }
    let outer = outer.clamped(pw, ph);
    let min_pad = if bubble.is_some() && outline.is_some() {
        MIN_BUBBLE_PAD
    } else {
        0.0
    };
    let pad = (outer.width().min(outer.height()) * tune.padding).max(min_pad);
    let clip = match (bubble, outline, room) {
        (Some(_), Some(o), _) => o,
        (None, _, Some(room)) => room,
        _ => outer,
    };
    let clip = clip.clamped(pw, ph);
    let clip = Rect {
        l: clip.l.min(outer.l),
        t: clip.t.min(outer.t),
        r: clip.r.max(outer.r),
        b: clip.b.max(outer.b),
    };
    Geometry {
        outer,
        inner: outer.inset(pad),
        clip,
    }
}

/// Clamps target boxes against siblings' boxes/bubbles so neither floating regions
/// nor widened bubble regions expand into a neighbor, and splits overlapping floating
/// pairs at the midpoint between their original boxes.
fn deoverlap_floating(items: &[&TextItem], geos: &mut [Geometry], tune: &TypesetTuning) {
    let n = items.len().min(geos.len());
    let orig_outers: Vec<Rect> = geos.iter().take(n).map(|g| g.outer).collect();
    for i in 0..n {
        let bi = Rect::from_i32(items[i].bbox);
        let mut oi = geos[i].outer;
        let i_has_bubble = effective_bubble(items[i]).is_some();
        for j in 0..n {
            if i == j {
                continue;
            }
            let j_bubble = effective_bubble(items[j]);
            if i_has_bubble && j_bubble.is_some() {
                continue;
            }
            let sb = if i_has_bubble {
                j_bubble.map_or_else(|| Rect::from_i32(items[j].bbox), Rect::from_i32)
            } else if j_bubble.is_some() {
                geos[j].outer
            } else {
                Rect::from_i32(items[j].bbox)
            };
            let overlap = oi.l < sb.r + SIBLING_GAP
                && oi.r > sb.l - SIBLING_GAP
                && oi.t < sb.b + SIBLING_GAP
                && oi.b > sb.t - SIBLING_GAP;
            if !overlap {
                continue;
            }
            let horiz_sep = (bi.l - sb.r).max(sb.l - bi.r);
            let vert_sep = (bi.t - sb.b).max(sb.t - bi.b);
            if horiz_sep >= vert_sep {
                if sb.l + sb.r <= bi.l + bi.r {
                    oi.l = oi.l.max((sb.r + SIBLING_GAP).min(bi.l));
                } else {
                    oi.r = oi.r.min((sb.l - SIBLING_GAP).max(bi.r));
                }
            } else if sb.t + sb.b <= bi.t + bi.b {
                oi.t = oi.t.max((sb.b + SIBLING_GAP).min(bi.t));
            } else {
                oi.b = oi.b.min((sb.t - SIBLING_GAP).max(bi.b));
            }
        }
        geos[i].outer = oi;
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let (mut oi, mut oj) = (geos[i].outer, geos[j].outer);
            let both_bubbled =
                effective_bubble(items[i]).is_some() && effective_bubble(items[j]).is_some();
            let gap = if both_bubbled { 0.0 } else { SIBLING_GAP };
            let half_gap = gap / 2.0;
            let overlap =
                oi.l < oj.r + gap && oi.r > oj.l - gap && oi.t < oj.b + gap && oi.b > oj.t - gap;
            if !overlap {
                continue;
            }
            let (bi, bj) = (Rect::from_i32(items[i].bbox), Rect::from_i32(items[j].bbox));
            let horiz_sep = (bi.l - bj.r).max(bj.l - bi.r);
            let vert_sep = (bi.t - bj.b).max(bj.t - bi.b);
            let (hi, hj) = split_pair_horiz(oi, oj, bi, bj, half_gap);
            let (vi, vj) = split_pair_vert(oi, oj, bi, bj, half_gap);
            let use_horiz = if horiz_sep < 0.0 && vert_sep < 0.0 {
                let area = |r: Rect| r.width().max(0.0) * r.height().max(0.0);
                let ai = area(oi).max(1.0);
                let aj = area(oj).max(1.0);
                (area(hi) / ai).min(area(hj) / aj) >= (area(vi) / ai).min(area(vj) / aj)
            } else {
                horiz_sep >= vert_sep
            };
            if use_horiz {
                oi = hi;
                oj = hj;
            } else {
                oi = vi;
                oj = vj;
            }
            geos[i].outer = oi;
            geos[j].outer = oj;
        }
    }

    for i in 0..n {
        let outer = geos[i].outer;
        if effective_bubble(items[i]).is_none() {
            let pad = outer.width().min(outer.height()) * tune.padding;
            geos[i].inner = outer.inset(pad);
            geos[i].clip = outer;
        } else if (outer.l - orig_outers[i].l).abs() > f32::EPSILON
            || (outer.t - orig_outers[i].t).abs() > f32::EPSILON
            || (outer.r - orig_outers[i].r).abs() > f32::EPSILON
            || (outer.b - orig_outers[i].b).abs() > f32::EPSILON
        {
            let min_pad = if items[i].outline.is_some() {
                MIN_BUBBLE_PAD
            } else {
                0.0
            };
            let pad = (outer.width().min(outer.height()) * tune.padding).max(min_pad);
            geos[i].inner = outer.inset(pad);
            geos[i].clip = outer;
        }
    }
}

fn split_pair_horiz(mut oi: Rect, mut oj: Rect, bi: Rect, bj: Rect, half_gap: f32) -> (Rect, Rect) {
    let left_first = bi.l + bi.r <= bj.l + bj.r;
    let (bl, br) = if left_first { (bi, bj) } else { (bj, bi) };
    let (ol, or_) = if left_first { (oi, oj) } else { (oj, oi) };
    let mut mid = if bl.r <= br.l {
        (bl.r + br.l) / 2.0
    } else {
        (bl.l + bl.r + br.l + br.r) / 4.0
    };
    if ol.r > or_.l {
        mid = mid.clamp(or_.l, ol.r);
    }
    if left_first {
        oi.r = oi.r.min((mid - half_gap).max(oi.l + 1.0));
        oj.l = oj.l.max((mid + half_gap).min(oj.r - 1.0));
    } else {
        oj.r = oj.r.min((mid - half_gap).max(oj.l + 1.0));
        oi.l = oi.l.max((mid + half_gap).min(oi.r - 1.0));
    }
    (oi, oj)
}

fn split_pair_vert(mut oi: Rect, mut oj: Rect, bi: Rect, bj: Rect, half_gap: f32) -> (Rect, Rect) {
    let top_first = bi.t + bi.b <= bj.t + bj.b;
    let (bt, bb) = if top_first { (bi, bj) } else { (bj, bi) };
    let (ot, ob) = if top_first { (oi, oj) } else { (oj, oi) };
    let mut mid = if bt.b <= bb.t {
        (bt.b + bb.t) / 2.0
    } else {
        (bt.t + bt.b + bb.t + bb.b) / 4.0
    };
    if ot.b > ob.t {
        mid = mid.clamp(ob.t, ot.b);
    }
    if top_first {
        oi.b = oi.b.min((mid - half_gap).max(oi.t + 1.0));
        oj.t = oj.t.max((mid + half_gap).min(oj.b - 1.0));
    } else {
        oj.b = oj.b.min((mid - half_gap).max(oj.t + 1.0));
        oi.t = oi.t.max((mid + half_gap).min(oi.b - 1.0));
    }
    (oi, oj)
}

fn size_bounds(page_h: u32, style: &RenderStyle, art: bool) -> (f32, f32) {
    let scale = if art {
        style.art_font_scale.unwrap_or(style.font_scale)
    } else {
        style.font_scale
    };
    let max = style.max_size_px.map_or(page_h as f32 / 26.0, |v| v as f32) * scale;
    let min = style
        .min_size_px
        .map_or(page_h as f32 / 110.0, |v| v as f32)
        .max(MIN_PX_FLOOR);
    let max = max.max(1.0);
    (min.min(max), max)
}

/// Shapes text at [`REF_PX`] and caches the widths.
struct Measurer<'a> {
    fs: &'a mut FontSystem,
    buf: Buffer,
    family: &'static str,
    weight: Weight,
    cache: HashMap<String, f32>,
}

impl<'a> Measurer<'a> {
    fn new(fs: &'a mut FontSystem, font: &FontInfo) -> Self {
        let mut buf = Buffer::new(fs, Metrics::new(REF_PX, REF_PX * 1.2));
        buf.set_wrap(Wrap::None);
        buf.set_size(None, None);
        Self {
            fs,
            buf,
            family: font.family,
            weight: Weight(font.weight),
            cache: HashMap::new(),
        }
    }

    /// Width of `text` on one line at [`REF_PX`].
    fn width(&mut self, text: &str) -> f32 {
        if let Some(w) = self.cache.get(text) {
            return *w;
        }
        let attrs = Attrs::new()
            .family(Family::Name(self.family))
            .weight(self.weight);
        self.buf.set_text(text, &attrs, Shaping::Advanced, None);
        self.buf.shape_until_scroll(self.fs, false);
        let w = self
            .buf
            .layout_runs()
            .map(|r| r.line_w)
            .fold(0.0_f32, f32::max);
        self.cache.insert(text.to_owned(), w);
        w
    }
}

/// What follows an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sep {
    /// A word boundary.
    Space,
    /// A hyphenation point: a break here prints `-`.
    Soft,
    /// A forced glyph-level split: a break here prints nothing.
    Glue,
    /// End of the text.
    End,
}

#[derive(Debug, Clone)]
struct Atom {
    text: String,
    sep: Sep,
    /// Width at [`REF_PX`].
    w: f32,
}

/// A fitted block: the lines and the font size.
#[derive(Debug, Clone, PartialEq)]
struct Fit {
    lines: Vec<String>,
    px: f32,
    /// The fit had to break words by glyph at the minimum size.
    forced: bool,
}

/// Break `word` at internal `-`, `—`, `–`, or `/` boundaries (keeping the separator on the
/// left piece) so compound words like `HALF-DEMON—THOUGH` can wrap across lines.
fn split_compounds(word: &str) -> Vec<(String, bool)> {
    let chars: Vec<char> = word.chars().collect();
    let mut parts = Vec::new();
    let mut cur = String::new();
    for (idx, &c) in chars.iter().enumerate() {
        cur.push(c);
        let is_sep = matches!(c, '-' | '—' | '–' | '/');
        if is_sep
            && idx > 0
            && chars.get(idx + 1).is_some_and(|n| n.is_alphanumeric())
            && !matches!(chars.get(idx - 1), Some('-' | '—' | '–' | '/'))
        {
            parts.push((std::mem::take(&mut cur), true));
        }
    }
    if !cur.is_empty() {
        parts.push((cur, false));
    }
    parts
}

/// Break `text` into the atoms lines are built from. With `hyphenate`, long words are cut at
/// hyphenation points (at least 2 letters stay on each side).
fn atoms(m: &mut Measurer<'_>, text: &str, hyphenate: bool) -> Vec<Atom> {
    let mut out: Vec<Atom> = Vec::new();
    for word in text.split_whitespace() {
        let compounds = split_compounds(word);
        let last_compound = compounds.len().saturating_sub(1);
        for (ci, (part, glued)) in compounds.into_iter().enumerate() {
            let pieces = if hyphenate {
                hyphen_pieces(&part)
            } else {
                vec![part]
            };
            let last_piece = pieces.len() - 1;
            for (pi, piece) in pieces.into_iter().enumerate() {
                let w = m.width(&piece);
                let sep = if pi < last_piece {
                    Sep::Soft
                } else if ci < last_compound && glued {
                    Sep::Glue
                } else {
                    Sep::Space
                };
                out.push(Atom {
                    text: piece,
                    sep,
                    w,
                });
            }
        }
    }
    if let Some(a) = out.last_mut() {
        a.sep = Sep::End;
    }
    out
}

/// Pieces of one word at its hyphenation points; the word itself when it is short, not
/// alphabetic, or has none. Surrounding punctuation stays attached to the end pieces.
fn hyphen_pieces(word: &str) -> Vec<String> {
    let start = word.find(char::is_alphabetic).unwrap_or(word.len());
    let end = word.rfind(char::is_alphabetic).map_or(start, |i| {
        i + word[i..].chars().next().map_or(0, char::len_utf8)
    });
    let core = &word[start..end];
    if core.chars().count() <= HYPHEN_MIN_WORD || !core.chars().all(char::is_alphabetic) {
        return vec![word.to_owned()];
    }
    // Merge short pieces into their neighbour so every break leaves HYPHEN_SIDE letters.
    let mut pieces: Vec<String> = Vec::new();
    let mut carry = String::new();
    for p in hypher::hyphenate_bounded(core, hypher::Lang::English, HYPHEN_SIDE, HYPHEN_SIDE) {
        carry.push_str(p);
        if carry.chars().count() >= HYPHEN_SIDE {
            pieces.push(std::mem::take(&mut carry));
        }
    }
    if !carry.is_empty() {
        match pieces.last_mut() {
            Some(last) => last.push_str(&carry),
            None => pieces.push(carry),
        }
    }
    if pieces.len() < 2 {
        return vec![word.to_owned()];
    }
    pieces[0].insert_str(0, &word[..start]);
    if let Some(last) = pieces.last_mut() {
        last.push_str(&word[end..]);
    }
    pieces
}

/// Estimated width of atoms `i..=j` on one line at [`REF_PX`].
fn span_width(atoms: &[Atom], i: usize, j: usize, space_w: f32, hyphen_w: f32) -> f32 {
    let mut w: f32 = atoms[i..=j].iter().map(|a| a.w).sum();
    w += atoms[i..j].iter().filter(|a| a.sep == Sep::Space).count() as f32 * space_w;
    if atoms[j].sep == Sep::Soft {
        w += hyphen_w;
    }
    w
}

/// Text of atoms `i..=j` as one line.
fn span_text(atoms: &[Atom], i: usize, j: usize) -> String {
    let mut s = String::new();
    for (k, a) in atoms[i..=j].iter().enumerate() {
        s.push_str(&a.text);
        if i + k < j {
            if a.sep == Sep::Space {
                s.push(' ');
            }
        } else if a.sep == Sep::Soft {
            s.push('-');
        }
    }
    s
}

/// Break the atoms into exactly `n` lines minimising the widest line, then the sum of
/// squared widths (balanced lines). Returns the `(first, last)` atom index of each line.
fn partition(atoms: &[Atom], n: usize, space_w: f32, hyphen_w: f32) -> Option<Vec<(usize, usize)>> {
    let m = atoms.len();
    if n == 0 || n > m {
        return None;
    }
    type Cost = (f32, f32);
    let better = |a: Cost, b: Cost| a.0 < b.0 - 0.01 || ((a.0 - b.0).abs() <= 0.01 && a.1 < b.1);
    let mut best: Vec<Vec<Option<Cost>>> = vec![vec![None; m]; n + 1];
    let mut from: Vec<Vec<usize>> = vec![vec![0; m]; n + 1];
    for (j, cell) in best[1].iter_mut().enumerate() {
        let w = span_width(atoms, 0, j, space_w, hyphen_w);
        *cell = Some((w, w * w));
    }
    for k in 2..=n {
        for j in (k - 1)..m {
            for i in (k - 1)..=j {
                let Some(prev) = best[k - 1][i - 1] else {
                    continue;
                };
                let w = span_width(atoms, i, j, space_w, hyphen_w);
                let cost = (prev.0.max(w), prev.1 + w * w);
                if best[k][j].is_none_or(|cur| better(cost, cur)) {
                    best[k][j] = Some(cost);
                    from[k][j] = i;
                }
            }
        }
    }
    best[n][m - 1]?;
    let mut lines = Vec::with_capacity(n);
    let mut end = m - 1;
    for k in (2..=n).rev() {
        let start = from[k][end];
        lines.push((start, end));
        end = start - 1;
    }
    lines.push((0, end));
    lines.reverse();
    Some(lines)
}

/// The best fit over all line counts: the largest size at which the widest line fits the
/// width and the block fits the height; fewer lines win ties.
#[expect(
    clippy::too_many_arguments,
    reason = "line fitting with optional contour"
)]
fn best_partition(
    m: &mut Measurer<'_>,
    atoms: &[Atom],
    space_w: f32,
    hyphen_w: f32,
    inner: &Rect,
    contour: Option<Contour<'_>>,
    line_spacing: f32,
    max_px: f32,
) -> Option<Fit> {
    let mut best: Option<Fit> = None;
    let is_tall = contour.map_or_else(
        || inner.height() > inner.width() * 1.3,
        |c| c.outline.height() > c.outline.width() * 1.3,
    );
    let max_lines = if is_tall { MAX_LINES * 2 } else { MAX_LINES };
    for n in 1..=atoms.len().min(max_lines) {
        let Some(parts) = partition(atoms, n, space_w, hyphen_w) else {
            continue;
        };
        let lines: Vec<String> = parts.iter().map(|&(i, j)| span_text(atoms, i, j)).collect();
        let line_ws: Vec<f32> = lines.iter().map(|l| m.width(l)).collect();
        let widest = line_ws.iter().copied().fold(0.0_f32, f32::max);
        if widest <= 0.0 {
            continue;
        }
        let px = match contour {
            Some(c) => {
                let avail_h = (c.outline.b - c.pad) - (c.outline.t + c.pad);
                let hi = (avail_h / (n as f32 * line_spacing)).min(max_px).floor() as i32;
                if hi < 1 {
                    continue;
                }
                let fits = |px_try: i32| -> bool {
                    let line_h = px_try as f32 * line_spacing;
                    let top = c.top_for(line_h * n as f32);
                    line_ws.iter().enumerate().all(|(k, &w_ref)| {
                        if w_ref <= 0.0 {
                            return true;
                        }
                        let yt = top + k as f32 * line_h;
                        let (sl, sr) = c.span_at(yt, yt + line_h);
                        w_ref * (px_try as f32) / REF_PX <= (sr - sl).max(0.0)
                    })
                };
                let (mut lo, mut hi_b, mut best_px) = (1, hi, 0);
                while lo <= hi_b {
                    let mid = (lo + hi_b) / 2;
                    if fits(mid) {
                        best_px = mid;
                        lo = mid + 1;
                    } else {
                        hi_b = mid - 1;
                    }
                }
                if best_px < 1 {
                    continue;
                }
                best_px as f32
            }
            None => {
                let px_w = inner.width() * REF_PX / widest;
                let px_h = inner.height() / (n as f32 * line_spacing);
                px_w.min(px_h).min(max_px).floor()
            }
        };
        if best.as_ref().is_none_or(|b| px > b.px) {
            best = Some(Fit {
                lines,
                px,
                forced: false,
            });
        }
    }
    best
}

/// Longest run of consecutive lines that end in a hyphen.
fn hyphen_run(lines: &[String]) -> usize {
    let (mut run, mut longest) = (0, 0);
    for l in lines {
        if l.ends_with('-') {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    longest
}

/// Fit `text` into `inner` (or `contour` when present). Sizes are whole pixels within `bounds`
/// where possible; below the minimum the text is drawn at the minimum with over-long words split by glyph.
#[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
fn fit_text(
    m: &mut Measurer<'_>,
    text: &str,
    inner: &Rect,
    line_spacing: f32,
    bounds: (f32, f32),
    hyphenate: bool,
) -> Fit {
    fit_text_with_contour(m, text, inner, None, line_spacing, bounds, hyphenate)
}

fn fit_text_with_contour(
    m: &mut Measurer<'_>,
    text: &str,
    inner: &Rect,
    contour: Option<Contour<'_>>,
    line_spacing: f32,
    bounds: (f32, f32),
    hyphenate: bool,
) -> Fit {
    let (min_px, max_px) = bounds;
    let space_w = (m.width("x x") - m.width("xx")).max(1.0);
    let hyphen_w = m.width("-");
    let plain = atoms(m, text, false);
    let mut best = best_partition(
        m,
        &plain,
        space_w,
        hyphen_w,
        inner,
        contour,
        line_spacing,
        max_px,
    )
    .unwrap_or(Fit {
        lines: vec![text.trim().to_owned()],
        px: 0.0,
        forced: false,
    });
    if hyphenate {
        let hyph = atoms(m, text, true);
        if hyph.len() > plain.len()
            && let Some(h) = best_partition(
                m,
                &hyph,
                space_w,
                hyphen_w,
                inner,
                contour,
                line_spacing,
                max_px,
            )
            && h.px >= best.px * HYPHEN_GAIN
            && hyphen_run(&h.lines) <= 2
        {
            best = h;
        }
    }
    if best.px >= min_px {
        return best;
    }
    forced_fit(m, text, inner, min_px, (space_w, hyphen_w), hyphenate)
}

/// Whether a word may be split between any two glyphs: scripts written without spaces
/// (Han, kana, hangul, Thai). Other words are never split mid-word.
fn glyph_breakable(word: &str) -> bool {
    word.chars().any(|c| {
        matches!(u32::from(c),
            0x0E00..=0x0E7F | 0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF | 0x20000..=0x2FFFF)
    })
}

/// Layout at exactly `px`: greedy lines over whole words (or hyphenation pieces). A word
/// wider than the box stays whole and overflows, except in unspaced scripts.
fn forced_fit(
    m: &mut Measurer<'_>,
    text: &str,
    inner: &Rect,
    px: f32,
    (space_w, hyphen_w): (f32, f32),
    hyphenate: bool,
) -> Fit {
    let limit = inner.width() * REF_PX / px.max(1.0);
    let mut atoms_out: Vec<Atom> = Vec::new();
    for a in atoms(m, text, hyphenate) {
        if a.w <= limit || !glyph_breakable(&a.text) {
            atoms_out.push(a);
            continue;
        }
        let mut chunk = String::new();
        let chars: Vec<char> = a.text.chars().collect();
        for (idx, c) in chars.iter().enumerate() {
            let mut next = chunk.clone();
            next.push(*c);
            if !chunk.is_empty() && m.width(&next) > limit {
                let w = m.width(&chunk);
                atoms_out.push(Atom {
                    text: std::mem::take(&mut chunk),
                    sep: Sep::Glue,
                    w,
                });
            }
            chunk.push(*c);
            if idx == chars.len() - 1 {
                let w = m.width(&chunk);
                atoms_out.push(Atom {
                    text: std::mem::take(&mut chunk),
                    sep: a.sep,
                    w,
                });
            }
        }
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for j in 0..atoms_out.len() {
        let over = span_width(&atoms_out, start, j, space_w, hyphen_w) > limit;
        if over && j > start {
            lines.push(span_text(&atoms_out, start, j - 1));
            start = j;
        }
    }
    if !atoms_out.is_empty() {
        lines.push(span_text(&atoms_out, start, atoms_out.len() - 1));
    }
    Fit {
        lines,
        px,
        forced: true,
    }
}

fn luma(c: [u8; 3]) -> f32 {
    0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2])
}

/// Fill and stroke colours of one item.
fn colours(item: &TextItem, style: &RenderStyle) -> ([u8; 3], [u8; 3]) {
    let art = is_art(item);
    let fill = if art {
        style.art_text_color.or(style.text_color).or(item.ink)
    } else {
        style.text_color.or(item.ink.filter(|c| luma(*c) < 128.0))
    }
    .unwrap_or([0, 0, 0]);
    let mut stroke = style.stroke_color;
    if (luma(fill) - luma(stroke)).abs() < MIN_CONTRAST {
        stroke = if luma(fill) >= 128.0 {
            [0; 3]
        } else {
            [255; 3]
        };
    }
    (fill, stroke)
}

/// Max filter with a round kernel of radius `r`: the outline around glyph alpha.
fn dilate_round(src: &GrayImage, r: u32) -> GrayImage {
    if r == 0 {
        return src.clone();
    }
    let (w, h) = src.dimensions();
    let ri = r as i64;
    let halves: Vec<i64> = (-ri..=ri)
        .map(|dy| ((ri * ri - dy * dy) as f64 + 0.25).sqrt().floor() as i64)
        .collect();
    let mut out = GrayImage::new(w, h);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut v = 0u8;
            for (k, dy) in (-ri..=ri).enumerate() {
                let yy = y + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                let hw = halves[k];
                let (lo, hi) = ((x - hw).max(0), (x + hw).min(w as i64 - 1));
                for xx in lo..=hi {
                    v = v.max(src.get_pixel(xx as u32, yy as u32)[0]);
                }
            }
            out.put_pixel(x as u32, y as u32, Luma([v]));
        }
    }
    out
}

fn blend(dst: &mut Rgb<u8>, colour: [u8; 3], alpha: u8) {
    if alpha == 0 {
        return;
    }
    let a = u32::from(alpha);
    for c in 0..3 {
        let d = u32::from(dst[c]);
        let s = u32::from(colour[c]);
        dst[c] = ((s * a + d * (255 - a) + 127) / 255) as u8;
    }
}

/// Rasterise the lines of one item and composite stroke then fill onto `out`.
fn draw_item(
    fs: &mut FontSystem,
    swash: &mut SwashCache,
    font: &FontInfo,
    p: &Planned<'_>,
    style: &RenderStyle,
    out: &mut RgbImage,
) -> Option<[i32; 4]> {
    let (pw, ph) = out.dimensions();
    let px = p.fit.px;
    let stroke_r = (px * style.stroke_width).round() as u32;
    // Drawing area: the clip box; the stroke never leaves it.
    let clip = p.geo.clip;
    let (x0, y0) = (
        clip.l.floor().max(0.0) as i64,
        clip.t.floor().max(0.0) as i64,
    );
    let (x1, y1) = (
        (clip.r.ceil() as i64).min(i64::from(pw)),
        (clip.b.ceil() as i64).min(i64::from(ph)),
    );
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (aw, ah) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let mut alpha = GrayImage::new(aw, ah);

    let line_h = px * style.line_spacing;
    let (cx, cy) = p.geo.inner.centre();
    let block_h = line_h * p.fit.lines.len() as f32;
    let top = p.contour.map_or(cy - block_h / 2.0, |c| c.top_for(block_h));
    let attrs = Attrs::new()
        .family(Family::Name(font.family))
        .weight(Weight(font.weight));
    let mut buf = Buffer::new(fs, Metrics::new(px, line_h));
    buf.set_wrap(Wrap::None);
    buf.set_size(None, None);
    for (i, line) in p.fit.lines.iter().enumerate() {
        buf.set_text(line, &attrs, Shaping::Advanced, None);
        buf.shape_until_scroll(fs, false);
        let Some(run) = buf.layout_runs().next() else {
            continue;
        };
        let line_cx = p.contour.map_or(cx, |c| {
            let yt = top + i as f32 * line_h;
            let (sl, sr) = c.span_at(yt, yt + line_h);
            if sr > sl { (sl + sr) / 2.0 } else { cx }
        });
        let ox = line_cx - run.line_w / 2.0;
        let oy = top + i as f32 * line_h + run.line_y;
        let glyphs: Vec<_> = run
            .glyphs
            .iter()
            .map(|g| g.physical((ox, oy), 1.0))
            .collect();
        for g in glyphs {
            swash.with_pixels(fs, g.cache_key, Color::rgb(255, 255, 255), |dx, dy, c| {
                let (x, y) = (i64::from(g.x + dx) - x0, i64::from(g.y + dy) - y0);
                if x >= 0 && y >= 0 && x < i64::from(aw) && y < i64::from(ah) {
                    let cell = alpha.get_pixel_mut(x as u32, y as u32);
                    cell[0] = cell[0].max(c.a());
                }
            });
        }
    }
    let (fill, stroke) = colours(p.item, style);
    let outline = dilate_round(&alpha, stroke_r);
    // Centre the visual ink (cap-height to baseline) on `cy` rather than the line-height box,
    // which includes empty descender/leading space under uppercase manga lettering.
    let mut ink_y: Option<(u32, u32)> = None;
    for y in 0..ah {
        for x in 0..aw {
            if alpha.get_pixel(x, y)[0] > 0 {
                let b = ink_y.get_or_insert((y, y + 1));
                b.0 = b.0.min(y);
                b.1 = b.1.max(y + 1);
            }
        }
    }
    let dy = ink_y.map_or(0i64, |(iy0, iy1)| {
        let ink_cy = y0 as f32 + (iy0 + iy1) as f32 / 2.0;
        let min_dy = -(iy0.saturating_sub(stroke_r) as i64);
        let max_dy = ah.saturating_sub(iy1 + stroke_r) as i64;
        ((cy - ink_cy).round() as i64).clamp(min_dy, max_dy)
    });
    let mut bounds: Option<[u32; 4]> = None;
    for y in 0..ah {
        let dst_y = y as i64 + dy;
        if dst_y < 0 || dst_y >= i64::from(ah) {
            continue;
        }
        let dst_y = dst_y as u32;
        for x in 0..aw {
            let (sa, fa) = (outline.get_pixel(x, y)[0], alpha.get_pixel(x, y)[0]);
            if sa == 0 && fa == 0 {
                continue;
            }
            let dst = out.get_pixel_mut(x0 as u32 + x, y0 as u32 + dst_y);
            if stroke_r > 0 {
                blend(dst, stroke, sa);
            }
            blend(dst, fill, fa);
            let b = bounds.get_or_insert([x, dst_y, x + 1, dst_y + 1]);
            *b = [
                b[0].min(x),
                b[1].min(dst_y),
                b[2].max(x + 1),
                b[3].max(dst_y + 1),
            ];
        }
    }
    bounds.map(|[l, t, r, b]| {
        let (ox, oy) = (x0 as i32, y0 as i32);
        [ox + l as i32, oy + t as i32, ox + r as i32, oy + b as i32]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn larger_padding_shrinks_the_inner_box() {
        let item = TextItem {
            id: 1,
            text: "Hello".into(),
            bbox: [100, 100, 140, 200],
            bubble: Some([60, 80, 200, 320]),
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: false,
            ink: None,
            role: None,
            style: None,
            raw_font_px: None,
        };
        let loose = target_box(&item, 400, 400, &TypesetTuning::default());
        let tight = target_box(
            &item,
            400,
            400,
            &TypesetTuning {
                padding: 0.15,
                ..TypesetTuning::default()
            },
        );
        assert!(tight.inner.width() < loose.inner.width());
        assert!(tight.inner.height() < loose.inner.height());
    }
    #[test]
    fn translator_pauses_and_marks_are_tidied() {
        let t = |s| normalize_text(s, true);
        assert_eq!(
            t("HE'S THE ONE WITH THIS TOUCH. .. .. !"),
            "HE'S THE ONE WITH THIS TOUCH...!"
        );
        assert_eq!(
            t("A LITTLE BIT. .. .. PREPARE FOR MAGIC!"),
            "A LITTLE BIT... PREPARE FOR MAGIC!"
        );
        assert_eq!(t("COOKIE！ ？"), "COOKIE!?");
        assert_eq!(t("Hey. Wait. Really ?"), "Hey. Wait. Really?");
        assert_eq!(t("．．．Oh"), "...Oh");
        assert_eq!(t("Well...."), "Well...");
        // CJK/Thai targets keep their own punctuation untouched.
        assert_eq!(normalize_text("それ ？", false), "それ ？");
    }

    #[test]
    fn very_long_words_do_not_panic() {
        // Drawn-out screams run past hypher's 45-byte limit without its `alloc` feature.
        let scream = format!("AAA{}H!", "A".repeat(80));
        let pieces = hyphen_pieces(&scream);
        assert_eq!(pieces.concat(), scream);
        let multibyte = "Ä".repeat(40);
        assert_eq!(hyphen_pieces(&multibyte).concat(), multibyte);
    }

    fn style() -> RenderStyle {
        RenderStyle::default()
    }

    fn with_measurer<T>(f: impl FnOnce(&mut Measurer<'_>) -> T) -> T {
        let mut fs = fonts::font_system();
        let font = fonts::info("comic-neue-bold").unwrap();
        let mut m = Measurer::new(&mut fs, font);
        f(&mut m)
    }

    fn rect(w: f32, h: f32) -> Rect {
        Rect {
            l: 0.0,
            t: 0.0,
            r: w,
            b: h,
        }
    }

    #[test]
    fn long_sentence_fits_smaller_than_short_one() {
        with_measurer(|m| {
            let inner = rect(200.0, 120.0);
            let short = fit_text(m, "HELLO", &inner, 1.1, (8.0, 60.0), false);
            let long = fit_text(
                m,
                "I TOLD YOU TWICE ALREADY THAT THE DOOR WAS LOCKED, BUT NOBODY LISTENS",
                &inner,
                1.1,
                (8.0, 60.0),
                false,
            );
            assert!(long.px < short.px, "{} !< {}", long.px, short.px);
            assert!(long.lines.len() > short.lines.len());
        });
    }

    #[test]
    fn fit_stays_inside_the_box() {
        with_measurer(|m| {
            let inner = rect(180.0, 100.0);
            let text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG";
            let fit = fit_text(m, text, &inner, 1.1, (8.0, 60.0), false);
            assert!(!fit.forced);
            let widest = fit
                .lines
                .iter()
                .map(|l| m.width(l) * fit.px / REF_PX)
                .fold(0.0_f32, f32::max);
            assert!(widest <= inner.width() + 0.5, "{widest}");
            assert!(fit.lines.len() as f32 * fit.px * 1.1 <= inner.height() + 0.5);
            // all words survive, in order
            assert_eq!(fit.lines.join(" "), text);
        });
    }

    #[test]
    fn wide_box_prefers_fewer_lines_and_balances() {
        with_measurer(|m| {
            let fit = fit_text(
                m,
                "ONE TWO THREE FOUR",
                &rect(600.0, 400.0),
                1.1,
                (8.0, 40.0),
                false,
            );
            assert_eq!(fit.px, 40.0);
            assert_eq!(fit.lines.len(), 1);
            let tall = fit_text(
                m,
                "ONE TWO THREE FOUR",
                &rect(120.0, 400.0),
                1.1,
                (8.0, 80.0),
                false,
            );
            let widths: Vec<f32> = tall.lines.iter().map(|l| m.width(l)).collect();
            let (lo, hi) = widths
                .iter()
                .fold((f32::MAX, 0.0_f32), |(a, b), w| (a.min(*w), b.max(*w)));
            assert!(tall.lines.len() >= 2 && hi < lo * 3.0, "{widths:?}");
        });
    }

    #[test]
    fn hyphenation_splits_long_words_only_when_it_pays() {
        assert_eq!(hyphen_pieces("cat"), vec!["cat"]);
        assert_eq!(hyphen_pieces("hello"), vec!["hello"]);
        let p = hyphen_pieces("extensive,");
        assert!(p.len() >= 2, "{p:?}");
        assert!(
            p.iter()
                .all(|s| s.chars().filter(|c| c.is_alphabetic()).count() >= 2)
        );
        assert_eq!(p.concat(), "extensive,");
        assert_eq!(hyphen_pieces("(wonderful)").concat(), "(wonderful)");
        with_measurer(|m| {
            // a very narrow box: a long word only fits large when it may be hyphenated
            let inner = rect(90.0, 300.0);
            let text = "EXTENSIVE INTERNATIONAL COMMUNICATION";
            let plain = fit_text(m, text, &inner, 1.1, (8.0, 60.0), false);
            let hyph = fit_text(m, text, &inner, 1.1, (8.0, 60.0), true);
            assert!(hyph.px >= plain.px, "{} {}", hyph.px, plain.px);
            if hyph != plain {
                assert!(
                    hyph.lines.iter().any(|l| l.ends_with('-')),
                    "{:?}",
                    hyph.lines
                );
                assert!(hyph.px >= plain.px * HYPHEN_GAIN);
                assert!(hyphen_run(&hyph.lines) <= 2);
                assert_eq!(
                    hyph.lines.join("").replace(['-', ' '], ""),
                    text.replace(' ', "")
                );
            }
        });
    }

    #[test]
    fn short_words_are_not_hyphenated_and_pieces_keep_three_letters() {
        assert_eq!(hyphen_pieces("little"), vec!["little"]);
        assert_eq!(hyphen_pieces("nipples").concat(), "nipples");
        for w in [
            "nipples",
            "obvious",
            "hardening",
            "intense",
            "pretty",
            "extraordinary",
        ] {
            for piece in hyphen_pieces(w) {
                assert!(
                    piece.chars().count() >= HYPHEN_SIDE || piece == w,
                    "{w}: {piece}"
                );
            }
        }
        with_measurer(|m| {
            let text = "MY NIPPLES ARE HARDENING AND LITTLE";
            for width in (60..=200).step_by(10) {
                let inner = rect(width as f32, 220.0);
                let plain = fit_text(m, text, &inner, 1.1, (8.0, 60.0), false);
                let hyph = fit_text(m, text, &inner, 1.1, (8.0, 60.0), true);
                if hyph != plain && !hyph.forced {
                    assert!(
                        hyph.px >= plain.px * HYPHEN_GAIN,
                        "{width}: {} vs {}",
                        hyph.px,
                        plain.px
                    );
                }
                // LITTLE never splits
                assert!(
                    !hyph
                        .lines
                        .iter()
                        .any(|l| l.ends_with("LIT-") || l.starts_with("TLE")),
                    "{:?}",
                    hyph.lines
                );
            }
        });
    }

    #[test]
    fn a_word_is_never_split_without_a_hyphen() {
        with_measurer(|m| {
            let inner = rect(60.0, 200.0);
            let word = "SUPERCALIFRAGILISTICEXPIALIDOCIOUS";
            let fit = fit_text(m, word, &inner, 1.1, (14.0, 40.0), false);
            assert!(fit.forced);
            assert_eq!(fit.px, 14.0);
            assert_eq!(fit.lines, vec![word.to_owned()], "overflows instead");
            // narrow box, short word: shrinks to the minimum, still one piece
            let fit = fit_text(m, "HEIGHT", &rect(40.0, 90.0), 1.1, (14.0, 40.0), false);
            assert_eq!(fit.lines, vec!["HEIGHT".to_owned()]);
            // with hyphenation the only breaks are at hyphenation points
            let fit = fit_text(m, word, &inner, 1.1, (14.0, 40.0), true);
            let joined = fit.lines.join("");
            assert_eq!(joined.replace('-', ""), word);
            assert!(
                fit.lines
                    .iter()
                    .take(fit.lines.len() - 1)
                    .all(|l| l.ends_with('-'))
            );
        });
    }

    #[test]
    fn unspaced_scripts_may_split_between_glyphs() {
        with_measurer(|m| {
            let fit = fit_text(
                m,
                "ありがとうございます",
                &rect(40.0, 300.0),
                1.1,
                (14.0, 40.0),
                false,
            );
            assert!(fit.lines.len() > 1, "{:?}", fit.lines);
            assert_eq!(fit.lines.concat(), "ありがとうございます");
        });
    }

    #[test]
    fn overflowing_word_is_drawn_whole() {
        let page = RgbImage::from_pixel(600, 800, Rgb([255, 255, 255]));
        let item = TextItem {
            id: 1,
            text: "SUPERCALIFRAGILISTICEXPIALIDOCIOUS".into(),
            bbox: [280, 300, 320, 340],
            bubble: Some([260, 280, 340, 360]),
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: false,
            ink: None,
            role: None,
            style: None,
            raw_font_px: None,
        };
        let st = RenderStyle {
            min_size_px: Some(24),
            ..style()
        };
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "de",
        };
        let mut out = page.clone();
        LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        // ink on both sides of the 80 px wide bubble: not cut off by its clip box
        let ink_in = |xs: std::ops::Range<u32>| {
            xs.into_iter()
                .any(|x| (0..800).any(|y| out.get_pixel(x, y) != page.get_pixel(x, y)))
        };
        assert!(ink_in(150..250) && ink_in(350..450));
    }

    #[test]
    fn text_is_normalised_to_ascii() {
        assert_eq!(normalize_text("ＡＢＣ！？１２３", true), "ABC!?123");
        assert_eq!(normalize_text("Wait．．", true), "Wait...");
        assert_eq!(normalize_text("Hmm…", true), "Hmm...");
        assert_eq!(normalize_text("a\u{3000}b", true), "a b");
        assert_eq!(normalize_text("“hi”", true), "\"hi\"");
        assert_eq!(normalize_text("a\u{0}b", true), "ab");
        // CJK targets keep their fullwidth forms
        assert_eq!(normalize_text("！？", false), "！？");
        assert!(has_text("ok") && has_text("3") && has_text("é"));
        assert!(!has_text("") && !has_text("♡") && !has_text("...!?") && !has_text(" "));
    }

    #[test]
    fn uncovered_characters_are_dropped_never_drawn_as_boxes() {
        let mut fs = fonts::font_system();
        let mut cov = Coverage::new(&mut fs);
        assert_eq!(
            cov.retain_covered("Hi, ñ Привет\u{E000}\u{10FFFD}♡"),
            "Hi, ñ Привет"
        );
        assert!(cov.has('é') && cov.has(' ') && !cov.has('あ'));
        // no embedded font has hiragana: dropped for an English target, so nothing is drawn
        let (page, mut item) = bubble_page();
        item.text = "ああ♡".into();
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(out.as_raw(), page.as_raw());
        // fullwidth dots become real dots and are drawn
        item.text = "Well．．".into();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_ne!(out.as_raw(), page.as_raw());
    }

    #[test]
    fn symbol_only_translation_is_not_typeset() {
        let (page, mut item) = bubble_page();
        let st = style();
        for text in ["♡", "...", "!?", "  "] {
            item.text = text.into();
            let input = TypesetInput {
                original: &page,
                items: std::slice::from_ref(&item),
                style: &st,
                lang: "en",
            };
            let mut out = page.clone();
            LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
            assert_eq!(out.as_raw(), page.as_raw(), "{text:?}");
        }
    }

    #[test]
    fn vertical_narrow_box_is_widened() {
        let mut item = TextItem {
            id: 1,
            text: "x".into(),
            bbox: [100, 100, 130, 300],
            bubble: Some([60, 80, 200, 320]),
            outline: Some([40, 70, 220, 330]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: None,
            role: None,
            style: None,
            raw_font_px: None,
        };
        let wide = target_box(&item, 400, 400, &TypesetTuning::default());
        let plain = {
            item.vertical = false;
            target_box(&item, 400, 400, &TypesetTuning::default())
        };
        // the bubble is not shrunk or widened past itself; the clip is the outline
        assert!(
            (plain.clip.width() - 180.0).abs() < 0.5,
            "{}",
            plain.clip.width()
        );
        assert!(
            (wide.outer.width() - 140.0).abs() < 0.5,
            "{}",
            wide.outer.width()
        );
        assert!(
            (wide.inner.width() - plain.inner.width()).abs() < 0.5,
            "{} vs {}",
            wide.inner.width(),
            plain.inner.width()
        );
        assert!(
            (wide.clip.width() - 180.0).abs() < 0.5,
            "{}",
            wide.clip.width()
        );
        // without an outline nothing limits the widening, so the bubble is used as is
        item.vertical = true;
        item.outline = None;
        let g = target_box(&item, 400, 400, &TypesetTuning::default());
        assert!((g.clip.width() - 140.0).abs() < 0.5, "{}", g.clip.width());
        // art text is not widened over the art: bbox plus `art_grow` only
        let art = TextItem {
            bubble: None,
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: true,
            bbox: [100, 100, 120, 300],
            ..item.clone()
        };
        let g = target_box(&art, 400, 400, &TypesetTuning::default());
        assert!((g.clip.width() - 24.0).abs() < 0.5, "{}", g.clip.width());
        // text with room widens inside it, toward the minimum aspect
        let roomy = TextItem {
            room: Some([60, 100, 160, 300]),
            ..art
        };
        let g = target_box(&roomy, 400, 400, &TypesetTuning::default());
        assert!((g.clip.width() - 100.0).abs() < 0.5, "{}", g.clip.width());
    }

    #[test]
    fn vertical_widening_is_centred_and_stays_on_the_page() {
        let item = TextItem {
            id: 1,
            text: "x".into(),
            bbox: [2, 100, 30, 300],
            bubble: Some([0, 80, 40, 320]),
            outline: Some([0, 60, 200, 340]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: None,
            role: None,
            style: None,
            raw_font_px: None,
        };
        let g = target_box(&item, 400, 400, &TypesetTuning::default());
        assert!(g.clip.l >= 0.0 && g.clip.r <= 400.0);
        assert!(g.clip.width() > 100.0, "{}", g.clip.width());
        // the bubble itself stays inside the clip
        assert!(g.clip.l <= 0.0 + 0.01 && g.clip.r >= 40.0);
    }

    /// A narrow vertical bubble: the text area widens past the bubble and nothing is cut.
    fn narrow_vertical_render() -> (RgbImage, Vec<Drawn>, Geometry) {
        let page = RgbImage::from_pixel(400, 1400, Rgb([255, 255, 255]));
        let item = TextItem {
            id: 1,
            text: "YOU'RE VERY POPULAR, AMY.".into(),
            bbox: [165, 650, 195, 840],
            bubble: Some([150, 640, 220, 860]),
            outline: Some([100, 620, 300, 880]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: None,
            style: None,
            raw_font_px: None,
        };
        let geo = target_box(&item, 400, 1400, &TypesetTuning::default());
        let st = style();
        let input = TypesetInput {
            original: &page.clone(),
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        (out, drawn, geo)
    }

    #[test]
    fn narrow_vertical_bubble_stays_inside_bubble_and_cuts_no_glyph() {
        let (_, drawn, geo) = narrow_vertical_render();
        assert!(
            (geo.outer.width() - 70.0).abs() < 0.5,
            "{}",
            geo.outer.width()
        );
        let r = drawn[0].rect;
        assert!(
            r[0] >= 150 && r[2] <= 220,
            "ink expanded outside bubble [150..220]: {r:?}"
        );
        // ink stays strictly inside the outer box and clip
        assert!(
            r[0] as f32 >= geo.outer.l && (r[2] as f32) <= geo.outer.r,
            "{r:?} {geo:?}"
        );
        assert!(
            r[1] as f32 > geo.clip.t && (r[3] as f32) < geo.clip.b,
            "{r:?} {geo:?}"
        );
    }

    #[test]
    fn tall_narrow_oval_stays_inside_bubble() {
        let page = RgbImage::from_pixel(400, 1400, Rgb([255, 255, 255]));
        // Region 6 geometry: tall narrow oval where outline is wider than bubble.
        let bubble = [95, 772, 178, 957];
        let item = TextItem {
            id: 6,
            text: "NOTHING YOU DO WILL MATTER".into(),
            bbox: [98, 803, 178, 935],
            bubble: Some(bubble),
            outline: Some([81, 735, 201, 994]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: None,
            style: None,
            raw_font_px: None,
        };
        let geo = target_box(&item, 400, 1400, &TypesetTuning::default());
        assert!(geo.outer.l >= bubble[0] as f32 && geo.outer.r <= bubble[2] as f32);
        assert!(geo.inner.l >= bubble[0] as f32 && geo.inner.r <= bubble[2] as f32);
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        let r = drawn[0].rect;
        assert!(
            r[0] >= bubble[0] && r[2] <= bubble[2] && r[1] >= bubble[1] && r[3] <= bubble[3],
            "drawn ink {r:?} escaped oval bubble {bubble:?}"
        );
    }

    #[test]
    fn notched_panel_edge_bubble_stays_inside_bubble() {
        let page = RgbImage::from_pixel(1000, 1000, Rgb([255, 255, 255]));
        // Region 4 geometry: notched/panel-edge bubble where outline extends left into hair/border.
        let bubble = [877, 651, 956, 829];
        let item = TextItem {
            id: 4,
            text: "YOU'VE GOT A PLAN, DON'T YOU!?".into(),
            bbox: [877, 673, 943, 816],
            bubble: Some(bubble),
            outline: Some([844, 647, 960, 856]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: None,
            style: None,
            raw_font_px: None,
        };
        let geo = target_box(&item, 1000, 1000, &TypesetTuning::default());
        assert!(geo.outer.l >= bubble[0] as f32 && geo.outer.r <= bubble[2] as f32);
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        let r = drawn[0].rect;
        assert!(
            r[0] >= bubble[0] && r[2] <= bubble[2] && r[1] >= bubble[1] && r[3] <= bubble[3],
            "drawn ink {r:?} escaped notched bubble {bubble:?}"
        );
    }

    #[test]
    fn narrow_vertical_sample_png() {
        let Some(dir) = std::env::var_os("FUKIDASHI_RENDER_SAMPLE_DIR") else {
            return;
        };
        let (out, _, _) = narrow_vertical_render();
        let crop = image::imageops::crop_imm(&out, 60, 600, 280, 300).to_image();
        crop.save(std::path::Path::new(&dir).join("narrow_vertical.png"))
            .unwrap();
    }

    fn bubble_page() -> (RgbImage, TextItem) {
        let page = RgbImage::from_pixel(600, 800, Rgb([255, 255, 255]));
        let item = TextItem {
            id: 1,
            text: "Where do you think you are going with that?".into(),
            bbox: [220, 260, 380, 440],
            bubble: Some([150, 200, 450, 500]),
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([20, 20, 20]),
            role: None,
            style: None,
            raw_font_px: None,
        };
        (page, item)
    }

    #[test]
    fn draws_inside_the_clip_box_only_and_is_deterministic() {
        let (page, item) = bubble_page();
        let ts = LayoutTypesetter::new();
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut a = page.clone();
        ts.typeset(&input, &mut a).unwrap();
        let mut b = page.clone();
        ts.typeset(&input, &mut b).unwrap();
        assert_eq!(a.as_raw(), b.as_raw(), "same input, same bytes");
        let diff = |x: u32, y: u32| a.get_pixel(x, y) != page.get_pixel(x, y);
        let (mut inside, mut outside) = (0, 0);
        for y in 0..800 {
            for x in 0..600 {
                if diff(x, y) {
                    if (150..450).contains(&x) && (200..500).contains(&y) {
                        inside += 1;
                    } else {
                        outside += 1;
                    }
                }
            }
        }
        assert!(inside > 500, "text was drawn ({inside})");
        assert_eq!(outside, 0);
    }

    #[test]
    fn empty_text_draws_nothing_and_items_off_page_are_safe() {
        let (page, mut item) = bubble_page();
        item.text = "   ".into();
        let far = TextItem {
            text: "edge".into(),
            bbox: [590, 790, 700, 900],
            bubble: None,
            outline: None,
            contour: Vec::new(),
            room: None,
            ..item.clone()
        };
        let ts = LayoutTypesetter::new();
        let st = style();
        let items = [item, far];
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        ts.typeset(&input, &mut out).unwrap();
    }

    #[test]
    fn cyrillic_and_vietnamese_use_the_fallback_font() {
        let (page, mut item) = bubble_page();
        item.text = "Привет, как дела? Việt Nam đẹp quá".into();
        let ts = LayoutTypesetter::new();
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "ru",
        };
        let mut out = page.clone();
        ts.typeset(&input, &mut out).unwrap();
        assert_ne!(out.as_raw(), page.as_raw());
    }

    #[test]
    fn dialogue_sizes_share_a_baseline_and_art_stays_near_it() {
        // (art, fitted px, box area): three bubbles around 30 px, one big bubble, art
        let items = [
            (false, 30.0, 10_000.0),
            (false, 28.0, 9_000.0),
            (false, 32.0, 11_000.0),
            (false, 60.0, 40_000.0),
            (true, 70.0, 12_000.0),
            (true, 70.0, 90_000.0),
        ];
        let caps = size_caps(&items, &TypesetTuning::default());
        let baseline = 31.0; // median of 28, 30, 32, 60 is 31
        for c in &caps[..4] {
            assert!(
                (c.unwrap() - baseline * TypesetTuning::default().grow_limit).abs() < 0.01,
                "{caps:?}"
            );
        }
        // a small bubble does not drag the big one below 1.3x the baseline
        assert!(caps[3].unwrap() > 40.0);
        // art of dialogue size is held to the baseline, clearly larger art may go bigger
        assert!((caps[4].unwrap() - baseline).abs() < 0.01, "{caps:?}");
        assert!(
            caps[5].unwrap() > baseline * 1.3
                && caps[5].unwrap() <= baseline * TypesetTuning::default().art_max_factor + 0.01
        );
        // no bubbles on the page: nothing is capped
        assert_eq!(
            size_caps(&[(true, 50.0, 1.0)], &TypesetTuning::default()),
            vec![None]
        );
        assert!(size_caps(&[], &TypesetTuning::default()).is_empty());
    }

    #[test]
    fn typeset_caps_bubbles_and_art_on_a_page() {
        let page = RgbImage::from_pixel(800, 1200, Rgb([255, 255, 255]));
        let mk = |id, text: &str, bbox: [i32; 4], bubble: Option<[i32; 4]>| TextItem {
            id,
            text: text.into(),
            bbox,
            bubble,
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: false,
            ink: None,
            role: None,
            style: None,
            raw_font_px: None,
        };
        let items = [
            mk(1, "NO!", [50, 50, 300, 300], Some([50, 50, 350, 350])),
            mk(
                2,
                "THIS IS A MUCH LONGER LINE OF DIALOGUE THAT NEEDS A SMALLER SIZE",
                [400, 50, 600, 200],
                Some([400, 50, 650, 230]),
            ),
            mk(
                3,
                "THIS IS A MUCH LONGER LINE OF DIALOGUE THAT NEEDS A SMALLER SIZE",
                [400, 400, 600, 550],
                Some([400, 400, 650, 580]),
            ),
            mk(4, "OK", [100, 800, 400, 1100], None),
        ];
        let st = style();
        let ts = LayoutTypesetter::new();
        let sizes = {
            let (pw, ph) = page.dimensions();
            let mut fs = ts.fonts.lock().unwrap();
            let font = fonts::info("comic-neue-bold").unwrap();
            let mut m = Measurer::new(&mut fs, font);
            let nat: Vec<f32> = items
                .iter()
                .map(|it| {
                    let g = target_box(it, pw, ph, &TypesetTuning::default());
                    let b = size_bounds(ph, &st, it.bubble.is_none());
                    fit_text(&mut m, &it.text, &g.inner, 1.1, b, true).px
                })
                .collect();
            nat
        };
        assert!(
            sizes[0] > sizes[1] * TypesetTuning::default().grow_limit,
            "{sizes:?}"
        );
        assert!(
            sizes[3] > sizes[1] * TypesetTuning::default().grow_limit,
            "{sizes:?}"
        );
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        ts.typeset(&input, &mut out).unwrap();
        assert_ne!(out.as_raw(), page.as_raw());
    }

    /// With `FUKIDASHI_FONT_TEST_DIR` = a models dir holding `fonts/` (real downloads), Thai
    /// and Japanese text is drawn through the loaded script fonts.
    #[test]
    fn downloaded_script_fonts_are_used() {
        let Some(dir) = std::env::var_os("FUKIDASHI_FONT_TEST_DIR") else {
            return;
        };
        let store = FontStore::new(std::path::Path::new(&dir), reqwest::Client::new());
        let (page, mut item) = bubble_page();
        for (lang, text) in [("th", "สวัสดีครับ ไปไหนมา"), ("ja", "どこへ行くの？")]
        {
            item.text = text.into();
            let ts = LayoutTypesetter::new().with_font_store(Arc::clone(&store));
            let st = style();
            let input = TypesetInput {
                original: &page,
                items: std::slice::from_ref(&item),
                style: &st,
                lang,
            };
            let mut out = page.clone();
            ts.typeset(&input, &mut out).unwrap();
            let drawn = out
                .pixels()
                .zip(page.pixels())
                .filter(|(a, b)| a != b)
                .count();
            assert!(drawn > 300, "{lang}: {drawn}");
            out.save(std::path::Path::new(&dir).join(format!("{lang}.png")))
                .unwrap();
        }
    }

    /// Writes a sample page to `$FUKIDASHI_RENDER_SAMPLE_DIR` for visual checks.
    #[test]
    fn renders_a_sample_bubble_png() {
        let Some(dir) = std::env::var_os("FUKIDASHI_RENDER_SAMPLE_DIR") else {
            return;
        };
        let mut page = RgbImage::from_pixel(700, 500, Rgb([235, 235, 235]));
        for (cx, cy, rx, ry) in [(200, 160, 150, 110), (500, 330, 160, 120)] {
            for y in 0..500i32 {
                for x in 0..700i32 {
                    let (dx, dy) = ((x - cx) as f32 / rx as f32, (y - cy) as f32 / ry as f32);
                    if dx * dx + dy * dy <= 1.0 {
                        page.put_pixel(x as u32, y as u32, Rgb([255, 255, 255]));
                    }
                }
            }
        }
        let items = [
            TextItem {
                id: 1,
                text: "Where do you think you are going with that extraordinary thing?".into(),
                bbox: [120, 100, 280, 220],
                bubble: Some([95, 82, 305, 238]),
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "Привет! Việt Nam đẹp quá, ¿verdad?".into(),
                bbox: [430, 270, 570, 390],
                bubble: Some([390, 250, 610, 410]),
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: None,
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 3,
                text: "BOOM".into(),
                bbox: [30, 380, 160, 460],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([250, 250, 250]),
                role: None,
                style: None,
                raw_font_px: None,
            },
        ];
        let ts = LayoutTypesetter::new();
        let st = style();
        let input = TypesetInput {
            original: &page.clone(),
            items: &items,
            style: &st,
            lang: "en",
        };
        ts.typeset(&input, &mut page).unwrap();
        page.save(std::path::Path::new(&dir).join("bubble.png"))
            .unwrap();
    }

    #[test]
    fn adjacent_horizontal_floating_regions_do_not_overlap() {
        let page = RgbImage::from_pixel(600, 400, Rgb([255, 255, 255]));
        let items = [
            TextItem {
                id: 1,
                text: "OUR ROSE COMPANY ENDED UP AS A PRISONER OF WAR".into(),
                bbox: [80, 60, 150, 220],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: Some([20, 60, 240, 220]),
                vertical: true,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "DUE TO A SERIES OF MISFORTUNES".into(),
                bbox: [200, 60, 270, 220],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: Some([100, 60, 340, 220]),
                vertical: true,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(drawn.len(), 2);
        let r0 = drawn[0].rect;
        let r1 = drawn[1].rect;
        assert!(r0[2] <= r1[0], "drawn rects overlap: {r0:?} vs {r1:?}");
    }

    #[test]
    fn adjacent_vertical_floating_regions_do_not_overlap() {
        let page = RgbImage::from_pixel(500, 400, Rgb([255, 255, 255]));
        let items = [
            TextItem {
                id: 1,
                text: "TOP FLOATING LINE OF NARRATION".into(),
                bbox: [80, 60, 320, 120],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "BOTTOM FLOATING LINE OF NARRATION".into(),
                bbox: [80, 130, 320, 190],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(drawn.len(), 2);
        let r0 = drawn[0].rect;
        let r1 = drawn[1].rect;
        assert!(
            r0[3] <= r1[1],
            "vertical drawn rects overlap: {r0:?} vs {r1:?}"
        );
    }

    #[test]
    fn narrow_split_lobe_stays_strictly_inside_traced_outline() {
        let page = RgbImage::from_pixel(400, 1500, Rgb([255, 255, 255]));
        let outline = [100, 200, 168, 420];
        let item = TextItem {
            id: 1,
            text: "WHERE'S THE HORSE?!".into(),
            bbox: [110, 210, 158, 410],
            bubble: Some([110, 210, 158, 410]),
            outline: Some(outline),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: None,
            style: None,
            raw_font_px: None,
        };
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(drawn.len(), 1);
        let r = drawn[0].rect;
        assert!(
            r[0] >= outline[0] && r[1] >= outline[1] && r[2] <= outline[2] && r[3] <= outline[3],
            "drawn rect {r:?} spilled outside outline {outline:?}"
        );
    }

    #[test]
    fn widened_margin_bubble_does_not_overlap_sibling_bubble() {
        let page = RgbImage::from_pixel(960, 1365, Rgb([255, 255, 255]));
        let items = vec![
            TextItem {
                id: 6,
                text: "Volume 1 of the manga is now on sale to great acclaim!".into(),
                bbox: [883, 891, 924, 1278],
                bubble: Some([883, 735, 956, 1361]),
                outline: Some([787, 731, 960, 1365]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Narration),
                style: Some(RegionStyle::Narration),
                raw_font_px: None,
            },
            TextItem {
                id: 8,
                text: "I guess... that's to be expected...".into(),
                bbox: [707, 998, 799, 1250],
                bubble: Some([679, 998, 823, 1250]),
                outline: Some([647, 941, 856, 1332]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Dialogue),
                style: Some(RegionStyle::Regular),
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(drawn.len(), 2);
        let r6 = drawn[0].rect;
        let r8 = drawn[1].rect;
        assert!(
            r6[0] >= r8[2],
            "margin caption {r6:?} overlapped sibling speech bubble {r8:?}"
        );
    }

    #[test]
    fn two_blocks_in_same_bubble_do_not_overlap() {
        let page = RgbImage::from_pixel(500, 500, Rgb([255, 255, 255]));
        let shared_bubble = Some([100, 100, 400, 400]);
        let items = [
            TextItem {
                id: 1,
                text: "FIRST LINE OF DIALOGUE".into(),
                bbox: [130, 120, 370, 160],
                bubble: shared_bubble,
                outline: shared_bubble,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "SECOND LINE OF DIALOGUE".into(),
                bbox: [130, 180, 370, 220],
                bubble: shared_bubble,
                outline: shared_bubble,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let mut out = page.clone();
        let drawn = LayoutTypesetter::new().typeset(&input, &mut out).unwrap();
        assert_eq!(drawn.len(), 2);
        let r0 = drawn[0].rect;
        let r1 = drawn[1].rect;
        assert!(
            r0[3] <= r1[1],
            "two blocks in same bubble overlapped: {r0:?} vs {r1:?}"
        );
    }

    #[test]
    fn font_size_aware_caps_size_to_raw_font_px() {
        let page = RgbImage::from_pixel(800, 1200, Rgb([255, 255, 255]));
        let item = TextItem {
            id: 1,
            text: "NO!".into(),
            bbox: [150, 200, 350, 400],
            bubble: Some([100, 150, 400, 450]),
            outline: None,
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: None,
            style: None,
            raw_font_px: Some(16.0),
        };
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: std::slice::from_ref(&item),
            style: &st,
            lang: "en",
        };

        let no_fill_tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                fill_bubble: false,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_default = page.clone();
        let drawn_default = LayoutTypesetter::new()
            .with_tuning(no_fill_tuning)
            .typeset(&input, &mut out_default)
            .unwrap();
        let h_default = drawn_default[0].rect[3] - drawn_default[0].rect[1];

        let tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                font_size_aware: true,
                fill_bubble: false,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_aware = page.clone();
        let drawn_aware = LayoutTypesetter::new()
            .with_tuning(tuning)
            .typeset(&input, &mut out_aware)
            .unwrap();
        let h_aware = drawn_aware[0].rect[3] - drawn_aware[0].rect[1];

        assert!(
            h_aware < h_default / 2,
            "expected font_size_aware height ({h_aware}) to be much smaller than default ({h_default})"
        );
    }

    #[test]
    fn fill_bubble_grows_bubble_text_but_keeps_art_text_capped() {
        let page = RgbImage::from_pixel(800, 1200, Rgb([255, 255, 255]));
        let items = [
            TextItem {
                id: 1,
                text: "NO!".into(),
                bbox: [100, 100, 300, 300],
                bubble: Some([80, 80, 380, 380]),
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: Some(16.0),
            },
            TextItem {
                id: 2,
                text: "THIS IS A MUCH LONGER LINE OF DIALOGUE THAT KEEPS THE MEDIAN SMALL".into(),
                bbox: [420, 100, 620, 220],
                bubble: Some([400, 80, 640, 240]),
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: None,
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 3,
                text: "SFX".into(),
                bbox: [100, 700, 400, 1000],
                bubble: None,
                outline: None,
                contour: Vec::new(),
                room: None,
                vertical: false,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Sfx),
                style: None,
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };

        let no_fill_tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                fill_bubble: false,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_default = page.clone();
        let drawn_default = LayoutTypesetter::new()
            .with_tuning(no_fill_tuning)
            .typeset(&input, &mut out_default)
            .unwrap();
        let bubble_h_default = drawn_default[0].rect[3] - drawn_default[0].rect[1];
        let sfx_h_default = drawn_default[2].rect[3] - drawn_default[2].rect[1];

        // Even with both font_size_aware and fill_bubble enabled, bubble auto-adjusts to fill,
        // while outside-bubble SFX keeps its normal capped size.
        let tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                font_size_aware: true,
                fill_bubble: true,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_fill = page.clone();
        let drawn_fill = LayoutTypesetter::new()
            .with_tuning(tuning)
            .typeset(&input, &mut out_fill)
            .unwrap();
        let bubble_h_fill = drawn_fill[0].rect[3] - drawn_fill[0].rect[1];
        let sfx_h_fill = drawn_fill[2].rect[3] - drawn_fill[2].rect[1];

        assert!(
            bubble_h_fill > bubble_h_default * 2,
            "expected fill_bubble height ({bubble_h_fill}) to be much larger than default ({bubble_h_default})"
        );
        assert_eq!(
            sfx_h_fill, sfx_h_default,
            "outside-bubble SFX should remain untouched"
        );
    }

    #[test]
    fn em_dash_and_hyphen_compounds_wrap_in_tall_box() {
        with_measurer(|m| {
            let text = "THE SAINT AND THE HALF-HUMAN, HALF-DEMON—THOUGH OUR POSITIONS DIFFERED, WE WERE BOTH SHUNNED BEINGS";
            let tall = rect(110.0, 240.0);
            let fit = fit_text(m, text, &tall, 1.1, (8.0, 40.0), true);
            assert!(
                fit.px >= 12.0,
                "compound token should wrap instead of shrinking text to {}px: {:?}",
                fit.px,
                fit.lines
            );
            assert!(
                fit.lines.len() > 6,
                "expected tall wrapping: {:?}",
                fit.lines
            );
        });
    }

    #[test]
    fn deoverlap_separates_overlapping_boxes_in_shared_bubble() {
        let bubble = [20, 20, 220, 260];
        let items = vec![
            TextItem {
                id: 1,
                text: "THIS WOMAN IS TRULY A WITCH.".into(),
                bbox: [115, 25, 210, 170],
                bubble: Some(bubble),
                outline: Some(bubble),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Narration),
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "A WITCH READS HER OPPONENT'S DESIRES AND SEDUCES THEM WITH SWEET WORDS."
                    .into(),
                bbox: [25, 60, 125, 250],
                bubble: Some(bubble),
                outline: Some(bubble),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Narration),
                style: None,
                raw_font_px: None,
            },
        ];
        let original = RgbImage::from_pixel(300, 300, Rgb([255, 255, 255]));
        let mut out = original.clone();
        let style = RenderStyle::default();
        let drawn = LayoutTypesetter::new()
            .typeset(
                &TypesetInput {
                    original: &original,
                    items: &items,
                    style: &style,
                    lang: "en",
                },
                &mut out,
            )
            .unwrap();
        assert_eq!(drawn.len(), 2);
        let r1 = drawn[0].rect;
        let r2 = drawn[1].rect;
        let horiz_overlap = r1[0] < r2[2] && r1[2] > r2[0];
        let vert_overlap = r1[1] < r2[3] && r1[3] > r2[1];
        assert!(
            !(horiz_overlap && vert_overlap),
            "drawn rects overlapped: r1={r1:?}, r2={r2:?}"
        );
    }

    #[test]
    fn oval_contour_allows_larger_text_than_inscribed_rect() {
        with_measurer(|m| {
            // 200x280 oval: inscribed rect is ~141x198, while center bands are ~200px wide.
            let outline = Rect::from_i32([100, 100, 300, 380]);
            let inner = Rect::from_i32([130, 140, 270, 340]);
            let spans: Vec<[i32; 2]> = (0..16)
                .map(|k| {
                    let t = ((k as f32 + 0.5) / 16.0) * 2.0 - 1.0;
                    let half_w = (100.0 * (1.0 - t * t).max(0.0).sqrt()).round() as i32;
                    [200 - half_w, 200 + half_w]
                })
                .collect();
            let contour = Contour {
                outline,
                spans: &spans,
                pad: 6.0,
                cy: inner.centre().1,
            };
            let text = "WE NEED TO MOVE RIGHT NOW BEFORE IT IS TOO LATE";
            let rect_fit = fit_text(m, text, &inner, 1.15, (8.0, 60.0), true);
            let oval_fit =
                fit_text_with_contour(m, text, &inner, Some(contour), 1.15, (8.0, 60.0), true);
            assert!(
                oval_fit.px > rect_fit.px,
                "expected oval contour px ({}) > inscribed rect px ({})",
                oval_fit.px,
                rect_fit.px
            );
        });
    }

    #[test]
    fn fill_bubble_skips_leaked_sfx_bubble_but_fills_real_bubble() {
        let page = RgbImage::from_pixel(800, 1200, Rgb([255, 255, 255]));
        let items = vec![
            TextItem {
                id: 1,
                text: "Hello there, how are you doing today?".into(),
                bbox: [100, 100, 260, 280],
                bubble: Some([80, 80, 280, 300]),
                outline: Some([70, 70, 290, 310]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Dialogue),
                style: None,
                raw_font_px: None,
            },
            // Leaked white-background trace (> 2x bbox): should stay capped, not fill.
            TextItem {
                id: 2,
                text: "IT".into(),
                bbox: [600, 120, 660, 200],
                bubble: Some([350, 100, 670, 220]),
                outline: Some([340, 90, 680, 230]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Sfx),
                style: Some(RegionStyle::BrushSfx),
                raw_font_px: None,
            },
            // Real speech bubble misclassified as Sfx: should still fill its bubble.
            TextItem {
                id: 3,
                text: "MY PART.".into(),
                bbox: [120, 520, 200, 660],
                bubble: Some([100, 500, 240, 680]),
                outline: Some([90, 490, 250, 690]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: Some([10, 10, 10]),
                role: Some(RegionRole::Sfx),
                style: Some(RegionStyle::BrushSfx),
                raw_font_px: None,
            },
        ];
        let st = style();
        let input = TypesetInput {
            original: &page,
            items: &items,
            style: &st,
            lang: "en",
        };
        let no_fill_tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                fill_bubble: false,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_default = page.clone();
        let drawn_default = LayoutTypesetter::new()
            .with_tuning(no_fill_tuning)
            .typeset(&input, &mut out_default)
            .unwrap();
        let leaked_h_default = drawn_default[1].rect[3] - drawn_default[1].rect[1];
        let real_h_default = drawn_default[2].rect[3] - drawn_default[2].rect[1];

        let tuning = Arc::new(RwLock::new(LayoutTuning {
            typeset: TypesetTuning {
                fill_bubble: true,
                ..TypesetTuning::default()
            },
            ..LayoutTuning::default()
        }));
        let mut out_fill = page.clone();
        let drawn_fill = LayoutTypesetter::new()
            .with_tuning(tuning)
            .typeset(&input, &mut out_fill)
            .unwrap();
        let leaked_h_fill = drawn_fill[1].rect[3] - drawn_fill[1].rect[1];
        let real_h_fill = drawn_fill[2].rect[3] - drawn_fill[2].rect[1];
        assert_eq!(
            leaked_h_fill, leaked_h_default,
            "fill_bubble should not blow up leaked RegionRole::Sfx bubble"
        );
        assert!(
            real_h_fill > real_h_default,
            "real bubble misclassified as Sfx should still grow with fill_bubble ({real_h_fill} vs {real_h_default})"
        );
    }

    #[test]
    fn sfx_with_leaked_bubble_anchors_to_bbox() {
        let item = TextItem {
            id: 1,
            text: "IT".into(),
            bbox: [500, 120, 580, 220],
            bubble: Some([100, 100, 590, 240]),
            outline: Some([90, 90, 600, 400]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: Some(RegionRole::Sfx),
            style: Some(RegionStyle::BrushSfx),
            raw_font_px: None,
        };
        let tune = TypesetTuning::default();
        let geo = target_box(&item, 800, 1200, &tune);
        let cx = geo.inner.centre().0;
        assert!(
            (490.0..=590.0).contains(&cx),
            "leaked SFX bubble should anchor near bbox [500..580], got centre x={cx}"
        );
    }

    #[test]
    fn adjacent_bubbles_within_sibling_gap_are_not_shifted() {
        let items = [
            TextItem {
                id: 1,
                text: "AH".into(),
                bbox: [310, 110, 350, 150],
                bubble: Some([300, 100, 360, 160]),
                outline: Some([295, 95, 365, 165]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Sfx),
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "WHAT?!".into(),
                bbox: [250, 175, 295, 225],
                bubble: Some([240, 163, 310, 235]),
                outline: Some([235, 158, 315, 240]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Dialogue),
                style: None,
                raw_font_px: None,
            },
        ];
        let item_refs: Vec<&TextItem> = items.iter().collect();
        let tune = TypesetTuning::default();
        let mut geos: Vec<Geometry> = item_refs
            .iter()
            .map(|it| target_box(it, 800, 1200, &tune))
            .collect();
        let before = geos[0].outer;
        deoverlap_floating(&item_refs, &mut geos, &tune);
        assert_eq!(
            geos[0].outer, before,
            "non-overlapping adjacent bubbles should not be clamped or shifted"
        );
    }

    #[test]
    fn single_column_dialogue_misclassified_as_sfx_keeps_oval_bubble() {
        let item = TextItem {
            id: 1,
            text: "JUST RELAX.".into(),
            bbox: [150, 200, 185, 380],
            bubble: Some([115, 185, 220, 395]),
            outline: Some([110, 180, 225, 400]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: Some([10, 10, 10]),
            role: Some(RegionRole::Sfx),
            style: Some(RegionStyle::BrushSfx),
            raw_font_px: None,
        };
        assert!(
            !has_leaked_sfx_bubble(&item),
            "1-column vertical line inside normal oval bubble should not be flagged as leaked"
        );
        let tune = TypesetTuning {
            fill_bubble: true,
            ..TypesetTuning::default()
        };
        assert!(should_fill_bubble(&item, &tune));
    }

    #[test]
    fn corner_overlapping_bubble_splits_on_less_destructive_axis() {
        let items = [
            TextItem {
                id: 1,
                text: "NARRATION".into(),
                bbox: [60, 1120, 200, 1480],
                bubble: Some([20, 1100, 220, 1500]),
                outline: Some([18, 1098, 222, 1502]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Narration),
                style: None,
                raw_font_px: None,
            },
            TextItem {
                id: 2,
                text: "AH".into(),
                bbox: [15, 1430, 75, 1510],
                bubble: Some([10, 1420, 80, 1520]),
                outline: Some([8, 1418, 82, 1522]),
                contour: Vec::new(),
                room: None,
                vertical: true,
                ink: None,
                role: Some(RegionRole::Dialogue),
                style: None,
                raw_font_px: None,
            },
        ];
        let item_refs: Vec<&TextItem> = items.iter().collect();
        let tune = TypesetTuning::default();
        let mut geos: Vec<Geometry> = item_refs
            .iter()
            .map(|it| target_box(it, 800, 1600, &tune))
            .collect();
        deoverlap_floating(&item_refs, &mut geos, &tune);
        assert!(
            (geos[0].outer.width() - 200.0).abs() < 1.0,
            "narration box should keep full width via vertical split, got {:?}",
            geos[0].outer
        );
        assert!(
            (geos[0].outer.b - 1420.0).abs() < 1.0,
            "vertical split should clamp to overlap edge (1420), not leave a gap above #2, got {:?}",
            geos[0].outer
        );
    }

    #[test]
    fn degenerate_shrunk_bubble_falls_back_to_bbox_centering_and_min_size() {
        let page = RgbImage::from_pixel(1169, 1600, Rgb([255, 255, 255]));
        let item = TextItem {
            id: 1,
            text: "WAIT FOR ME, LIEUTENANT.".into(),
            bbox: [856, 601, 921, 963],
            bubble: Some([878, 715, 897, 958]),
            outline: Some([758, 603, 962, 964]),
            contour: Vec::new(),
            room: None,
            vertical: true,
            ink: None,
            role: Some(RegionRole::Dialogue),
            style: None,
            raw_font_px: None,
        };
        let style = RenderStyle::default();
        let mut out = page.clone();
        let ts = LayoutTypesetter::new();
        let input = TypesetInput {
            original: &page,
            items: &[item],
            style: &style,
            lang: "en",
        };
        let drawn = ts.typeset(&input, &mut out).expect("typeset succeeds");
        assert_eq!(drawn.len(), 1, "expected 1 drawn item");
        let r = drawn[0].rect;
        let cy = (r[1] + r[3]) as f32 / 2.0;
        let width = r[2] - r[0];
        assert!(
            (cy - 782.0).abs() < 38.0,
            "expected vertical center near bbox center (~782), got {cy} for rect {r:?}"
        );
        assert!(
            width > 19,
            "expected drawn width > 19px (not squeezed into sliver), got {width} for rect {r:?}"
        );
    }
}
