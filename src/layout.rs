//! Layout knobs: bubble tracing, joined-bubble split and text fitting.
//!
//! The tracing and lobe knobs act on the OCR side, so they are part of the OCR
//! cache check ([`LayoutTuning::ocr_key`]); the typeset knobs are part of the
//! render cache key ([`LayoutTuning::typeset_key`]). `split` only gates the
//! translation and the drawing, so toggling it never re-reads pages.

use std::fmt::Display;
use std::ops::RangeInclusive;
use std::sync::{Arc, RwLock};

use anyhow::{Result, bail};
use sha2::{Digest, Sha256};

/// Allowed range of `split_waist_ratio`.
pub const WAIST_RATIO_RANGE: RangeInclusive<f32> = 0.40..=0.90;
/// Allowed range of `split_min_lobe`.
pub const MIN_LOBE_RANGE: RangeInclusive<f32> = 0.10..=0.45;
/// Allowed range of `bubble_color_tolerance`.
pub const COLOR_TOL_RANGE: RangeInclusive<u8> = 8..=60;
/// Allowed range of `bubble_seal_gap`.
pub const SEAL_RADIUS_RANGE: RangeInclusive<u32> = 0..=3;
/// Allowed range of `bubble_border_inset`.
pub const BORDER_INSET_RANGE: RangeInclusive<u32> = 0..=16;
/// Allowed range of `bubble_leak_area_max`.
pub const LEAK_AREA_MAX_RANGE: RangeInclusive<f32> = 4.0..=40.0;
/// Allowed range of `bubble_outside_min`.
pub const OUTSIDE_MIN_RANGE: RangeInclusive<f32> = 0.0..=1.0;
/// Allowed range of `room_max_aspect`.
pub const ROOM_MAX_ASPECT_RANGE: RangeInclusive<f32> = 0.30..=1.50;
/// Allowed range of `room_clean`.
pub const ROOM_CLEAN_RANGE: RangeInclusive<f32> = 0.80..=1.00;
/// Allowed range of `text_padding`.
pub const PADDING_RANGE: RangeInclusive<f32> = 0.0..=0.20;
/// Allowed range of `text_vertical_min_aspect`.
pub const VERTICAL_MIN_ASPECT_RANGE: RangeInclusive<f32> = 0.30..=1.50;
/// Allowed range of `text_art_grow`.
pub const ART_GROW_RANGE: RangeInclusive<f32> = 0.0..=0.50;
/// Allowed range of `text_bubble_grow_limit`.
pub const GROW_LIMIT_RANGE: RangeInclusive<f32> = 1.0..=2.0;
/// Allowed range of `text_art_max_factor`.
pub const ART_MAX_FACTOR_RANGE: RangeInclusive<f32> = 1.0..=3.0;

/// Knobs of bubble tracing and lobe detection (OCR side; part of the OCR cache check).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceTuning {
    /// Maximum per-channel RGB distance from the bubble's median background colour.
    pub color_tol: u8,
    /// Gaps in a balloon outline up to this wide (px per side) are sealed before filling.
    pub seal_radius: u32,
    /// Maximum filled area as a multiple of the text box area before the trace is
    /// treated as a leak into open background.
    pub leak_area_max: f32,
    /// Minimum filled area outside the text box, as a multiple of the box area; less
    /// means the flood never left the box (textured art), not a bubble around it.
    pub outside_min: f32,
    /// Margin kept inside the detected bubble outline so overlaid text does not clip.
    pub border_inset: u32,
    /// Widest `room` for text without a bubble, as a share of the box height.
    pub room_max_aspect: f32,
    /// Minimum share of a column's pixels that must be plain background for `room`.
    pub room_clean: f32,
    /// A bubble splits where its width drops below this share of both neighbouring maxima.
    pub waist_ratio: f32,
    /// Shortest lobe, as a share of the bubble's length along the split axis.
    pub min_lobe: f32,
}

impl Default for TraceTuning {
    fn default() -> Self {
        Self {
            color_tol: 26,
            seal_radius: 1,
            leak_area_max: 14.0,
            outside_min: 0.15,
            border_inset: 4,
            room_max_aspect: 0.75,
            room_clean: 0.97,
            waist_ratio: 0.75,
            min_lobe: 0.25,
        }
    }
}

/// Knobs of the server typesetter (part of the render cache key).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypesetTuning {
    /// Padding inside the target box, as a share of its smaller side.
    pub padding: f32,
    /// Vertical source text gets a layout area widened toward this share of its height
    /// (the KomaKit plugin's minimum aspect), but only inside the bubble's outline or the
    /// light `room`.
    pub vertical_min_aspect: f32,
    /// Growth of a box around text on art (no bubble), as a share of its smaller side.
    pub art_grow: f32,
    /// A bubble may grow its text to this multiple of the page's shared dialogue size.
    pub grow_limit: f32,
    /// Largest multiple of the dialogue size art text may reach.
    pub art_max_factor: f32,
    /// Cap each item's font size at the raw source text size deduced from its lines.
    pub font_size_aware: bool,
    /// Grow each bubble's text to fill its bubble as much as possible (ignores page-median cap; excludes art/SFX).
    pub fill_bubble: bool,
}

impl Default for TypesetTuning {
    fn default() -> Self {
        Self {
            padding: 0.06,
            vertical_min_aspect: 0.75,
            art_grow: 0.10,
            grow_limit: 1.3,
            art_max_factor: 1.6,
            font_size_aware: false,
            fill_bubble: false,
        }
    }
}

/// All layout knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutTuning {
    /// Joined bubbles get one translation piece per lobe.
    pub split: bool,
    pub trace: TraceTuning,
    pub typeset: TypesetTuning,
}

impl Default for LayoutTuning {
    fn default() -> Self {
        Self {
            split: true,
            trace: TraceTuning::default(),
            typeset: TypesetTuning::default(),
        }
    }
}

/// Layout knobs shared between settings, the engine and the typesetter.
pub type SharedLayout = Arc<RwLock<LayoutTuning>>;

/// Checks a float against its range; the error names the config key.
///
/// # Errors
/// When `value` is not finite or outside `range`.
pub fn check_f32(key: &str, value: f32, range: &RangeInclusive<f32>) -> Result<()> {
    if !value.is_finite() || !range.contains(&value) {
        bail!(
            "`{key}` must be between {} and {}",
            range.start(),
            range.end()
        );
    }
    Ok(())
}

/// Checks an integer against its range; the error names the config key.
///
/// # Errors
/// When `value` is outside `range`.
pub fn check_int<T: PartialOrd + Display>(
    key: &str,
    value: T,
    range: &RangeInclusive<T>,
) -> Result<()> {
    if !range.contains(&value) {
        bail!(
            "`{key}` must be between {} and {}",
            range.start(),
            range.end()
        );
    }
    Ok(())
}

impl LayoutTuning {
    /// Checks every knob against its range.
    ///
    /// # Errors
    /// Names the first key that is out of range.
    pub fn validate(&self) -> Result<()> {
        let t = &self.trace;
        check_f32("split_waist_ratio", t.waist_ratio, &WAIST_RATIO_RANGE)?;
        check_f32("split_min_lobe", t.min_lobe, &MIN_LOBE_RANGE)?;
        check_int("bubble_color_tolerance", t.color_tol, &COLOR_TOL_RANGE)?;
        check_int("bubble_seal_gap", t.seal_radius, &SEAL_RADIUS_RANGE)?;
        check_int("bubble_border_inset", t.border_inset, &BORDER_INSET_RANGE)?;
        check_f32(
            "bubble_leak_area_max",
            t.leak_area_max,
            &LEAK_AREA_MAX_RANGE,
        )?;
        check_f32("bubble_outside_min", t.outside_min, &OUTSIDE_MIN_RANGE)?;
        check_f32("room_max_aspect", t.room_max_aspect, &ROOM_MAX_ASPECT_RANGE)?;
        check_f32("room_clean", t.room_clean, &ROOM_CLEAN_RANGE)?;
        let s = &self.typeset;
        check_f32("text_padding", s.padding, &PADDING_RANGE)?;
        check_f32(
            "text_vertical_min_aspect",
            s.vertical_min_aspect,
            &VERTICAL_MIN_ASPECT_RANGE,
        )?;
        check_f32("text_art_grow", s.art_grow, &ART_GROW_RANGE)?;
        check_f32("text_bubble_grow_limit", s.grow_limit, &GROW_LIMIT_RANGE)?;
        check_f32(
            "text_art_max_factor",
            s.art_max_factor,
            &ART_MAX_FACTOR_RANGE,
        )?;
        Ok(())
    }

    /// Key of the tracing knobs for the OCR cache: `None` at defaults, else a
    /// 16-hex hash of the values.
    #[must_use]
    pub fn ocr_key(&self) -> Option<String> {
        if self.trace == TraceTuning::default() {
            return None;
        }
        let t = &self.trace;
        Some(hash16(&format!(
            "{}|{}|{:.4}|{:.4}|{}|{:.4}|{:.4}|{:.4}|{:.4}",
            t.color_tol,
            t.seal_radius,
            t.leak_area_max,
            t.outside_min,
            t.border_inset,
            t.room_max_aspect,
            t.room_clean,
            t.waist_ratio,
            t.min_lobe
        )))
    }

    /// Key of the typeset knobs for the render cache: empty at defaults, else a
    /// 16-hex hash of the values.
    #[must_use]
    pub fn typeset_key(&self) -> String {
        if self.typeset == TypesetTuning::default() {
            return String::new();
        }
        let s = &self.typeset;
        hash16(&format!(
            "{:.4}|{:.4}|{:.4}|{:.4}|{:.4}|{}|{}",
            s.padding,
            s.vertical_min_aspect,
            s.art_grow,
            s.grow_limit,
            s.art_max_factor,
            s.font_size_aware,
            s.fill_bubble
        ))
    }
}

fn hash16(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))[..16].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_have_empty_keys() {
        let d = LayoutTuning::default();
        d.validate().expect("defaults are valid");
        assert_eq!(d.ocr_key(), None);
        assert_eq!(d.typeset_key(), "");
    }

    #[test]
    fn keys_change_with_their_knobs() {
        let mut t = LayoutTuning::default();
        t.trace.waist_ratio = 0.5;
        let k = t.ocr_key().expect("key");
        assert_eq!(k.len(), 16);
        assert_eq!(t.typeset_key(), "");
        t.typeset.padding = 0.1;
        assert_eq!(t.typeset_key().len(), 16);
        t.trace.waist_ratio = 0.55;
        assert_ne!(t.ocr_key().expect("key"), k);
    }

    #[test]
    fn out_of_range_names_the_key() {
        let mut t = LayoutTuning::default();
        t.trace.waist_ratio = 0.1;
        let err = t.validate().unwrap_err().to_string();
        assert!(err.contains("split_waist_ratio"), "{err}");
        let mut t = LayoutTuning::default();
        t.trace.seal_radius = 9;
        assert!(
            t.validate()
                .unwrap_err()
                .to_string()
                .contains("bubble_seal_gap")
        );
        let mut t = LayoutTuning::default();
        t.typeset.padding = f32::NAN;
        assert!(
            t.validate()
                .unwrap_err()
                .to_string()
                .contains("text_padding")
        );
    }
}
