//! Speech-bubble interior detection for text layout sizing.
//!
//! `comic-text-detector` returns a tight box around the Japanese glyphs, which
//! can be a narrow vertical strip inside a wide oval bubble. When a client
//! lays out horizontal translated text inside that strip, auto-shrink makes the
//! text unnecessarily small. This module flood-fills uniform bubble interiors
//! around each text block (the whole box counts as interior) and returns an
//! inscribed rectangle that contains the box, with a small border margin. For
//! borderless / textured regions it returns no bubble; text on plain light
//! background still gets a sideways `room`. A bubble made of two or more lobes
//! linked by a narrow waist also reports one inscribed rectangle per lobe.

use image::{GrayImage, Rgb, RgbImage};

use super::mask::Mask;
use crate::layout::TraceTuning;

/// Maximum RGB channel spread (`max - min`) for a bubble's background colour.
/// Manga speech bubbles are nearly achromatic (white/grey/black); this rejects
/// uniform skin-toned or coloured artwork.
const MAX_CHROMA: u8 = 24;
/// Minimum luminance for a light speech bubble (rejects greyscale skin/art shading).
const LIGHT_LUMA_MIN: u16 = 215;
/// Maximum luminance for an inverted dark speech bubble.
const DARK_LUMA_MAX: u16 = 35;
/// Minimum share of non-text pixels inside `bbox` that must match `median`.
const UNIFORM_MIN: f32 = 0.50;
/// Maximum share of the search-window interior perimeter that may be filled
/// before treating the region as borderless / open background.
const LEAK_PERIM_MAX: f32 = 0.50;
/// Most lobes one bubble is split into.
const MAX_LOBES: usize = 3;
/// Shortest lobe along the split axis, in px.
const MIN_LOBE_PX: u32 = 32;
/// A lobe's widest row/column must reach this share of the widest one in the whole
/// fill; rejects tails.
const LOBE_MIN_WIDTH_SHARE: f32 = 0.5;
/// Moving-average radius (px) applied to the width profiles before looking for waists.
const PROFILE_SMOOTH: u32 = 2;
/// Minimum gap (px) kept between a region's `room` and any sibling box or `room`.
const ROOM_SIBLING_GAP: i32 = 6;

/// Number of vertical bands sampled from a traced bubble's horizontal runs.
const CONTOUR_BANDS: usize = 16;

/// Layout areas around one text box, in page pixels `[l, t, r, b]`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BubbleTrace {
    /// Inscribed rectangle of the speech bubble; always contains `bbox`.
    pub rect: Option<[i32; 4]>,
    /// Bounding box of the traced bubble interior (set with `rect`).
    pub outline: Option<[i32; 4]>,
    /// Horizontal `[l, r]` interior spans across `outline` height (`CONTOUR_BANDS` uniform bands).
    pub contour: Vec<[i32; 2]>,
    /// Without a bubble: `bbox` grown sideways only over uniform light background.
    pub room: Option<[i32; 4]>,
    /// Lobes of a joined bubble in reading order (at least 2), empty for a single bubble.
    pub lobes: Vec<LobeTrace>,
}

/// One lobe of a joined bubble, page pixels `[l, t, r, b]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LobeTrace {
    /// Inscribed rectangle of the lobe.
    pub rect: [i32; 4],
    /// Bounding box of the lobe's traced interior.
    pub outline: [i32; 4],
}

/// Result of the flood fill around one text box.
struct Fill {
    rect: [i32; 4],
    outline: [i32; 4],
    contour: Vec<[i32; 2]>,
    lobes: Vec<LobeTrace>,
}

/// Traces the uniform speech bubble around `bbox` (the whole box is treated as
/// bubble interior), or falls back to a light-background `room` when the region
/// sits on textured art or an open borderless area.
pub fn trace_bubble(
    img: &RgbImage,
    bbox: [i32; 4],
    mask: Option<&Mask>,
    t: &TraceTuning,
) -> BubbleTrace {
    trace_bubble_with_lines(img, bbox, mask, &[], t)
}

/// Like [`trace_bubble`], using `lines` (page `[l, t, r, b]`) to compute each
/// lobe's inscribed rectangle against its own assigned lines rather than the
/// whole region's `bbox`.
pub fn trace_bubble_with_lines(
    img: &RgbImage,
    bbox: [i32; 4],
    mask: Option<&Mask>,
    lines: &[[i32; 4]],
    t: &TraceTuning,
) -> BubbleTrace {
    let (iw, ih) = (img.width(), img.height());
    if iw == 0 || ih == 0 {
        return BubbleTrace::default();
    }
    let l = (bbox[0].max(0) as u32).min(iw);
    let top = (bbox[1].max(0) as u32).min(ih);
    let r = (bbox[2].max(0) as u32).min(iw);
    let b = (bbox[3].max(0) as u32).min(ih);
    if r <= l || b <= top {
        return BubbleTrace::default();
    }
    let gray = mask.and_then(|m| m.to_gray().ok());
    let Some(median) = sample_bubble_bg(img, [l, top, r, b], gray.as_ref(), t.color_tol) else {
        return BubbleTrace::default();
    };

    if let Some(fill) = trace_fill(img, [l, top, r, b], gray.as_ref(), lines, median, t) {
        let rect = if gray.is_some() {
            fill.rect
        } else {
            [
                fill.rect[0].min(bbox[0]),
                fill.rect[1].min(bbox[1]),
                fill.rect[2].max(bbox[2]),
                fill.rect[3].max(bbox[3]),
            ]
        };
        return BubbleTrace {
            rect: Some(rect),
            outline: Some(fill.outline),
            contour: fill.contour,
            room: None,
            lobes: fill.lobes,
        };
    }

    let light = luma(median) >= u32::from(LIGHT_LUMA_MIN);
    let room = if light {
        free_room(img, [l, top, r, b], median, t)
    } else {
        None
    };
    BubbleTrace {
        rect: None,
        outline: None,
        contour: Vec::new(),
        room,
        lobes: Vec::new(),
    }
}

/// Like [`trace_bubble_with_lines`], but clamps the flood-fill search window to
/// `clamp` (an ML-detected bubble box) and falls back to an inset rect inside
/// `clamp` if a border-crossing glyph still causes the fill to leak.
pub fn trace_bubble_clamped(
    img: &RgbImage,
    bbox: [i32; 4],
    mask: Option<&Mask>,
    lines: &[[i32; 4]],
    t: &TraceTuning,
    clamp: [i32; 4],
) -> BubbleTrace {
    let (iw, ih) = (img.width(), img.height());
    if iw == 0 || ih == 0 {
        return BubbleTrace::default();
    }
    let l = (bbox[0].max(0) as u32).min(iw);
    let top = (bbox[1].max(0) as u32).min(ih);
    let r = (bbox[2].max(0) as u32).min(iw);
    let b = (bbox[3].max(0) as u32).min(ih);
    if r <= l || b <= top {
        return BubbleTrace::default();
    }
    let cl = (clamp[0].saturating_sub(2).max(0) as u32).min(iw);
    let ct = (clamp[1].saturating_sub(2).max(0) as u32).min(ih);
    let cr = ((clamp[2] + 2).max(0) as u32).min(iw);
    let cb = ((clamp[3] + 2).max(0) as u32).min(ih);
    if cr <= cl || cb <= ct {
        return BubbleTrace::default();
    }
    let gray = mask.and_then(|m| m.to_gray().ok());
    let median = sample_bubble_bg(img, [l, top, r, b], gray.as_ref(), t.color_tol);
    if let Some(m) = median
        && let Some(fill) = trace_fill_with_clamp(
            img,
            [l, top, r, b],
            gray.as_ref(),
            lines,
            m,
            t,
            Some([cl, ct, cr, cb]),
        )
    {
        let rect = if gray.is_some() {
            fill.rect
        } else {
            [
                fill.rect[0].min(bbox[0]),
                fill.rect[1].min(bbox[1]),
                fill.rect[2].max(bbox[2]),
                fill.rect[3].max(bbox[3]),
            ]
        };
        return BubbleTrace {
            rect: Some(rect),
            outline: Some(fill.outline),
            contour: fill.contour,
            room: None,
            lobes: fill.lobes,
        };
    }

    // Fallback when a glyph crosses the bubble border: anchor the rect to `bbox`
    // within `clamp` (inset by 8% per side), allowing up to 16 px horizontal room
    // (or wider clean light background verified by `free_room`) without stretching
    // vertically into interior chibis.
    let cw = (clamp[2] - clamp[0]).max(1);
    let ch = (clamp[3] - clamp[1]).max(1);
    let pad_x = (cw as f32 * 0.08).round() as i32;
    let pad_y = (ch as f32 * 0.08).round() as i32;
    let il = clamp[0] + pad_x;
    let it = clamp[1] + pad_y;
    let ir = clamp[2] - pad_x;
    let ib = clamp[3] - pad_y;
    let mut inset = [
        (bbox[0] - 16).max(il).min(bbox[0].max(clamp[0])),
        bbox[1].max(it).min(bbox[1].max(clamp[1])),
        (bbox[2] + 16).min(ir).max(bbox[2].min(clamp[2])),
        bbox[3].min(ib).max(bbox[3].min(clamp[3])),
    ];
    if let Some(m) = median
        && luma(m) >= u32::from(LIGHT_LUMA_MIN)
        && let Some(room) = free_room(img, [l, top, r, b], m, t)
    {
        inset[0] = inset[0].min(room[0].max(il));
        inset[2] = inset[2].max(room[2].min(ir));
    }
    let rect = (inset[2] > inset[0] && inset[3] > inset[1]).then_some(inset);
    BubbleTrace {
        rect,
        outline: Some(clamp),
        contour: Vec::new(),
        room: None,
        lobes: Vec::new(),
    }
}

/// Flood-fills the bubble interior around `bbox` and returns its inscribed
/// rectangle, the bounding box of the fill and its lobes, or `None` when it leaks.
fn trace_fill(
    img: &RgbImage,
    bbox: [u32; 4],
    gray: Option<&GrayImage>,
    lines: &[[i32; 4]],
    median: Rgb<u8>,
    tune: &TraceTuning,
) -> Option<Fill> {
    trace_fill_with_clamp(img, bbox, gray, lines, median, tune, None)
}

fn trace_fill_with_clamp(
    img: &RgbImage,
    bbox: [u32; 4],
    gray: Option<&GrayImage>,
    lines: &[[i32; 4]],
    median: Rgb<u8>,
    tune: &TraceTuning,
    outer_clamp: Option<[u32; 4]>,
) -> Option<Fill> {
    let (iw, ih) = (img.width(), img.height());
    let [l, t, r, b] = bbox;
    let (bw, bh) = (r - l, b - t);

    // Search window around `bbox`: wide enough for vertical columns inside
    // wide oval bubbles, capped so borderless text cannot flood the whole page.
    let pad_x = (bw * 2).clamp(96, 260);
    let pad_y = (bh / 2 + 48).clamp(48, 160);
    let mut wl = l.saturating_sub(pad_x);
    let mut wt = t.saturating_sub(pad_y);
    let mut wr = (r + pad_x).min(iw);
    let mut wb = (b + pad_y).min(ih);
    if let Some([cl, ct, cr, cb]) = outer_clamp {
        wl = wl.max(cl).min(l);
        wt = wt.max(ct).min(t);
        wr = wr.min(cr).max(r);
        wb = wb.min(cb).max(b);
    }
    let (ww, wh) = (wr - wl, wb - wt);

    // Dilate the text mask inside `bbox` by 2px so anti-aliased glyph edges
    // don't form walls, without bleeding outside `bbox` into bubble borders.
    let dilated_mask = gray.map(|g| {
        let raw: Vec<bool> = (0..bh)
            .flat_map(|ry| (0..bw).map(move |rx| mask_at(g, rx, ry, bw, bh)))
            .collect();
        dilate(&raw, bw, bh, 2)
    });

    let passable: Vec<bool> = (0..wh)
        .flat_map(|y| (0..ww).map(move |x| (x, y)))
        .map(|(x, y)| {
            let ix = wl + x;
            let iy = wt + y;
            let in_mask = ix >= l
                && ix < r
                && iy >= t
                && iy < b
                && dilated_mask
                    .as_ref()
                    .is_some_and(|m| m[((iy - t) * bw + (ix - l)) as usize]);
            in_mask || passable_bg(*img.get_pixel(ix, iy), median, tune.color_tol)
        })
        .collect();
    // Dilate the walls once so 1-px gaps in a balloon outline stay sealed.
    let walls: Vec<bool> = passable.iter().map(|&p| !p).collect();
    let sealed_walls = dilate(&walls, ww, wh, tune.seal_radius);
    let open: Vec<bool> = sealed_walls.iter().map(|&w| !w).collect();

    let mut filled = vec![false; (ww * wh) as usize];
    if let Some(dm) = dilated_mask.as_ref() {
        let mut seeds = Vec::new();
        for y in t..b {
            for x in l..r {
                let midx = ((y - t) * bw + (x - l)) as usize;
                let idx = ((y - wt) * ww + (x - wl)) as usize;
                if dm[midx] && open[idx] {
                    seeds.push((x - wl, y - wt));
                }
            }
        }
        if seeds.is_empty() {
            for y in t..b {
                for x in l..r {
                    let midx = ((y - t) * bw + (x - l)) as usize;
                    let idx = ((y - wt) * ww + (x - wl)) as usize;
                    if dm[midx] && passable[idx] {
                        seeds.push((x - wl, y - wt));
                    }
                }
            }
        }
        if seeds.is_empty() {
            for y in t..b {
                for x in l..r {
                    let idx = ((y - wt) * ww + (x - wl)) as usize;
                    if open[idx] {
                        seeds.push((x - wl, y - wt));
                    }
                }
            }
        }
        // Flood-fill per connected component so a stray exterior mask pixel
        // leaking to the search perimeter does not discard enclosed bubbles.
        let mut visited = vec![false; (ww * wh) as usize];
        let mut stack = Vec::new();
        let mut comp = Vec::new();
        for (sx, sy) in seeds {
            let sidx = (sy * ww + sx) as usize;
            if visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            stack.push((sx, sy));
            comp.clear();
            let mut leaked = false;
            while let Some((wx, wy)) = stack.pop() {
                let idx = (wy * ww + wx) as usize;
                comp.push(idx);
                if (wx == 0 && wl > 0)
                    || (wy == 0 && wt > 0)
                    || (wx + 1 == ww && wr < iw)
                    || (wy + 1 == wh && wb < ih)
                {
                    leaked = true;
                }
                let neighbors = [
                    (wx.wrapping_sub(1), wy, wx > 0),
                    (wx + 1, wy, wx + 1 < ww),
                    (wx, wy.wrapping_sub(1), wy > 0),
                    (wx, wy + 1, wy + 1 < wh),
                ];
                for (nx, ny, ok) in neighbors {
                    if !ok {
                        continue;
                    }
                    let nidx = (ny * ww + nx) as usize;
                    if !visited[nidx] && open[nidx] {
                        visited[nidx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            if !leaked {
                for &idx in &comp {
                    filled[idx] = true;
                }
            }
        }
    } else {
        // Without a text mask, the whole text box counts as bubble interior.
        let mut stack = Vec::new();
        for y in t..b {
            for x in l..r {
                filled[((y - wt) * ww + (x - wl)) as usize] = true;
                if x == l || x + 1 == r || y == t || y + 1 == b {
                    stack.push((x - wl, y - wt));
                }
            }
        }
        while let Some((wx, wy)) = stack.pop() {
            let neighbors = [
                (wx.wrapping_sub(1), wy, wx > 0),
                (wx + 1, wy, wx + 1 < ww),
                (wx, wy.wrapping_sub(1), wy > 0),
                (wx, wy + 1, wy + 1 < wh),
            ];
            for (nx, ny, ok) in neighbors {
                if !ok {
                    continue;
                }
                let nidx = (ny * ww + nx) as usize;
                if !filled[nidx] && open[nidx] {
                    filled[nidx] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }

    // Undo the seal: grow the fill back into originally passable pixels.
    let grown = dilate(&filled, ww, wh, tune.seal_radius);
    for (i, f) in filled.iter_mut().enumerate() {
        *f = *f || (grown[i] && passable[i]);
    }
    if gray.is_some() {
        fill_enclosed_holes(&mut filled, ww, wh, [l - wl, t - wt, r - wl, b - wt]);
    }

    if leaked_to_perimeter(&filled, ww, wh, wl == 0, wt == 0, wr == iw, wb == ih) {
        return None;
    }
    let count = filled.iter().filter(|&&f| f).count();
    let box_area = (bw as f32) * (bh as f32);
    let count = count as f32;
    if count > tune.leak_area_max * box_area {
        return None;
    }

    let (mut x0, mut y0, mut x1, mut y1) = (ww, wh, 0, 0);
    for y in 0..wh {
        for x in 0..ww {
            if filled[(y * ww + x) as usize] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    let touches_edge = x0 == 0 || y0 == 0 || x1 == ww || y1 == wh;
    let outline_area = ((x1.saturating_sub(x0)) as f32) * ((y1.saturating_sub(y0)) as f32);
    if touches_edge && outline_area > 0.0 && (count / outline_area) < 0.40 {
        return None;
    }

    let cx = (l + r) / 2 - wl;
    let (bl, br) = (l - wl, r - wl);
    let runs = horizontal_runs(&filled, ww, wh, cx, bl, br);
    let best = best_inscribed_rect(&runs, [bl, t - wt, br, b - wt], tune.border_inset)?;

    let rect = [
        (wl + best[0]) as i32,
        (wt + best[1]) as i32,
        (wl + best[2]) as i32,
        (wt + best[3]) as i32,
    ];
    let outline = [
        (wl + x0) as i32,
        (wt + y0) as i32,
        (wl + x1) as i32,
        (wt + y1) as i32,
    ];
    let lines_win: Vec<[u32; 4]> = lines
        .iter()
        .filter_map(|ln| {
            let ll = (ln[0].max(0) as u32).saturating_sub(wl).min(ww);
            let lt = (ln[1].max(0) as u32).saturating_sub(wt).min(wh);
            let lr = (ln[2].max(0) as u32).saturating_sub(wl).min(ww);
            let lb = (ln[3].max(0) as u32).saturating_sub(wt).min(wh);
            (lr > ll && lb > lt).then_some([ll, lt, lr, lb])
        })
        .collect();
    let lobes: Vec<LobeTrace> = find_lobes(
        &filled,
        ww,
        wh,
        [bl, t - wt, br, b - wt],
        best,
        &lines_win,
        tune,
    )
    .into_iter()
    .map(|lobe| LobeTrace {
        rect: offset(lobe.rect, wl, wt),
        outline: offset(lobe.outline, wl, wt),
    })
    .collect();
    if lobes.len() < 2
        && (!rect_covers_box(rect, [l as i32, t as i32, r as i32, b as i32])
            || count < (1.0 + tune.outside_min) * box_area)
    {
        return None;
    }
    let contour = sample_contour(&runs, y0, y1, wl, tune.border_inset, rect);
    Some(Fill {
        rect,
        outline,
        contour,
        lobes,
    })
}

fn offset(r: [u32; 4], dx: u32, dy: u32) -> [i32; 4] {
    [
        (dx + r[0]) as i32,
        (dy + r[1]) as i32,
        (dx + r[2]) as i32,
        (dy + r[3]) as i32,
    ]
}

/// A lobe in window coordinates.
struct WindowLobe {
    rect: [u32; 4],
    outline: [u32; 4],
}

/// Splits the fill into lobes at narrow waists of its row (stacked) or column
/// (side by side) width profile. `cover` is the text box in window coordinates.
/// Empty for a single bubble; otherwise at least two lobes in reading order
/// (top to bottom, or right to left).
fn find_lobes(
    filled: &[bool],
    ww: u32,
    wh: u32,
    cover: [u32; 4],
    best_rect: [u32; 4],
    lines_win: &[[u32; 4]],
    tune: &TraceTuning,
) -> Vec<WindowLobe> {
    let rows: Vec<u32> = (0..wh)
        .map(|y| {
            let row = (y * ww) as usize;
            filled[row..row + ww as usize]
                .iter()
                .filter(|&&f| f)
                .count() as u32
        })
        .collect();
    let mut cols = vec![0u32; ww as usize];
    for y in 0..wh {
        let row = (y * ww) as usize;
        for (x, c) in cols.iter_mut().enumerate() {
            *c += u32::from(filled[row + x]);
        }
    }
    let by_rows = axis_cuts(&rows, lines_win, true, tune);
    let by_cols = axis_cuts(&cols, lines_win, false, tune);
    let (stacked, cuts) = match (by_rows, by_cols) {
        (None, None) => match line_gap_cuts(lines_win, best_rect, tune) {
            Some(pair) => pair,
            None => return Vec::new(),
        },
        (Some(r), None) => (true, r.cuts),
        (None, Some(c)) => (false, c.cuts),
        (Some(r), Some(c)) => {
            if r.depth <= c.depth {
                (true, r.cuts)
            } else {
                (false, c.cuts)
            }
        }
    };
    let (start, end) = extent(if stacked { &rows } else { &cols });
    let mut edges = vec![start];
    edges.extend(cuts);
    edges.push(end);

    let mut lobes = Vec::new();
    for pair in edges.windows(2) {
        let Some(lobe) = lobe_in_band(
            filled,
            (ww, wh),
            cover,
            lines_win,
            (pair[0], pair[1]),
            stacked,
            tune,
        ) else {
            return Vec::new();
        };
        lobes.push(lobe);
    }
    if !stacked {
        lobes.reverse();
    }
    lobes
}

/// Fallback for wide-waist joined bubbles where the single-bubble rect misses at
/// least one line (<50% coverage) and `lines_win` separates cleanly into >=2
/// non-overlapping bands along Y (stacked) or X (side by side).
fn line_gap_cuts(
    lines_win: &[[u32; 4]],
    best_rect: [u32; 4],
    tune: &TraceTuning,
) -> Option<(bool, Vec<u32>)> {
    if lines_win.len() < 2 || tune.waist_ratio <= 0.40 {
        return None;
    }
    let misses_line = lines_win.iter().any(|ln| {
        let area = u64::from(ln[2].saturating_sub(ln[0])) * u64::from(ln[3].saturating_sub(ln[1]));
        let iw = u64::from(
            ln[2]
                .min(best_rect[2])
                .saturating_sub(ln[0].max(best_rect[0])),
        );
        let ih = u64::from(
            ln[3]
                .min(best_rect[3])
                .saturating_sub(ln[1].max(best_rect[1])),
        );
        area > 0 && iw * ih * 2 < area
    });
    if !misses_line {
        return None;
    }
    for stacked in [true, false] {
        let mut spans: Vec<(u32, u32)> = lines_win
            .iter()
            .map(|ln| {
                if stacked {
                    (ln[1], ln[3])
                } else {
                    (ln[0], ln[2])
                }
            })
            .collect();
        spans.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (lo, hi) in spans {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
                continue;
            }
            merged.push((lo, hi));
        }
        if merged.len() >= 2 && merged.len() <= MAX_LOBES {
            let cuts = merged.windows(2).map(|w| (w[0].1 + w[1].0) / 2).collect();
            return Some((stacked, cuts));
        }
    }
    None
}

/// Cut positions of one axis plus the depth (`waist / smaller lobe max`, lower is
/// deeper) of the first cut.
struct AxisCuts {
    cuts: Vec<u32>,
    depth: f32,
}

/// First and one-past-last index with a non-zero count.
fn extent(counts: &[u32]) -> (u32, u32) {
    let first = counts.iter().position(|&c| c > 0).unwrap_or(0);
    let last = counts.iter().rposition(|&c| c > 0).map_or(0, |i| i + 1);
    (first as u32, last as u32)
}

fn smooth(counts: &[u32]) -> Vec<f32> {
    let n = counts.len();
    let radius = PROFILE_SMOOTH as usize;
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius + 1).min(n);
            counts[lo..hi].iter().sum::<u32>() as f32 / (hi - lo) as f32
        })
        .collect()
}

fn axis_cuts(
    counts: &[u32],
    lines_win: &[[u32; 4]],
    stacked: bool,
    tune: &TraceTuning,
) -> Option<AxisCuts> {
    let (a, b) = extent(counts);
    if b <= a {
        return None;
    }
    let p = smooth(counts);
    let ctx = CutContext {
        p: &p,
        total: b - a,
        peak: p[a as usize..b as usize]
            .iter()
            .copied()
            .fold(0.0, f32::max),
        lines: lines_win,
        stacked,
        tune,
    };
    let (first, first_depth) = ctx.best_cut(a, b)?;
    let mut cuts = vec![first];
    let mut budget = MAX_LOBES - 2;
    for (lo, hi) in [(a, first), (first, b)] {
        if budget > 0
            && let Some((c, _)) = ctx.best_cut(lo, hi)
        {
            cuts.push(c);
            budget -= 1;
        }
    }
    cuts.sort_unstable();
    Some(AxisCuts {
        cuts,
        depth: first_depth,
    })
}

struct CutContext<'a> {
    p: &'a [f32],
    /// Length of the whole non-empty extent.
    total: u32,
    /// Widest value of the whole extent.
    peak: f32,
    lines: &'a [[u32; 4]],
    stacked: bool,
    tune: &'a TraceTuning,
}

impl CutContext<'_> {
    /// Deepest valid waist inside `a..b` and its depth.
    fn best_cut(&self, a: u32, b: u32) -> Option<(u32, f32)> {
        let min_len = MIN_LOBE_PX.max((self.tune.min_lobe * self.total as f32).ceil() as u32);
        if b < a + 2 * min_len {
            return None;
        }
        let side_min = LOBE_MIN_WIDTH_SHARE * self.peak;
        let mut best: Option<(u32, f32)> = None;
        let mut max_left = 0.0f32;
        // Running maximum of `p[a..c]`; the right side is a suffix maximum.
        let mut suffix = vec![0.0f32; (b - a) as usize + 1];
        for i in (0..(b - a) as usize).rev() {
            suffix[i] = suffix[i + 1].max(self.p[a as usize + i]);
        }
        for c in a..b {
            if c > a {
                max_left = max_left.max(self.p[(c - 1) as usize]);
            }
            if c - a < min_len || b - c < min_len {
                continue;
            }
            let max_right = suffix[(c - a) as usize];
            let waist = self.p[c as usize];
            let smaller = max_left.min(max_right);
            let limit = if self.lines.len() >= 2 {
                let (mut left_n, mut right_n, mut crosses) = (0usize, 0usize, false);
                for ln in self.lines {
                    let (lo, hi) = if self.stacked {
                        (ln[1], ln[3])
                    } else {
                        (ln[0], ln[2])
                    };
                    let center = (lo + hi) / 2;
                    if center >= a && center < c {
                        left_n += 1;
                    } else if center >= c && center < b {
                        right_n += 1;
                    }
                    let spill = (hi.saturating_sub(c)).min(c.saturating_sub(lo));
                    let len = hi.saturating_sub(lo).max(1);
                    if spill * 5 > len {
                        crosses = true;
                    }
                }
                if left_n == 0 || right_n == 0 {
                    continue;
                }
                if crosses {
                    self.tune.waist_ratio
                } else {
                    (self.tune.waist_ratio + 0.17).min(0.92)
                }
            } else {
                self.tune.waist_ratio
            };
            if waist < limit * max_left
                && waist < limit * max_right
                && max_left >= side_min
                && max_right >= side_min
            {
                let depth = waist / smaller;
                if best.is_none_or(|(_, d)| depth < d) {
                    best = Some((c, depth));
                }
            }
        }
        best
    }
}

/// One lobe: the fill masked to the band `s..e` (rows if `stacked`, else columns).
fn lobe_in_band(
    filled: &[bool],
    (ww, wh): (u32, u32),
    cover: [u32; 4],
    lines_win: &[[u32; 4]],
    (s, e): (u32, u32),
    stacked: bool,
    tune: &TraceTuning,
) -> Option<WindowLobe> {
    let mut masked = vec![false; filled.len()];
    let (mut x0, mut y0, mut x1, mut y1) = (ww, wh, 0, 0);
    // Widest row (stacked) or column in the band, as (count, line index).
    let mut widest: (u32, u32) = (0, 0);
    let mut line_counts = vec![0u32; (if stacked { wh } else { ww }) as usize];
    for y in 0..wh {
        for x in 0..ww {
            let inside = if stacked {
                y >= s && y < e
            } else {
                x >= s && x < e
            };
            let idx = (y * ww + x) as usize;
            if inside && filled[idx] {
                masked[idx] = true;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
                let line = if stacked { y } else { x } as usize;
                line_counts[line] += 1;
                if line_counts[line] > widest.0 {
                    widest = (line_counts[line], line as u32);
                }
            }
        }
    }
    if x1 <= x0 {
        return None;
    }
    let outline = [x0, y0, x1, y1];
    let mut band_union: Option<[u32; 4]> = None;
    for ln in lines_win {
        let center = if stacked {
            (ln[1] + ln[3]) / 2
        } else {
            (ln[0] + ln[2]) / 2
        };
        if center >= s && center < e {
            band_union = Some(match band_union {
                None => *ln,
                Some(u) => [
                    u[0].min(ln[0]),
                    u[1].min(ln[1]),
                    u[2].max(ln[2]),
                    u[3].max(ln[3]),
                ],
            });
        }
    }
    let mut lobe_cover = if let Some(u) = band_union {
        [u[0].max(x0), u[1].max(y0), u[2].min(x1), u[3].min(y1)]
    } else if stacked {
        [
            cover[0].max(x0),
            cover[1].max(s).max(y0),
            cover[2].min(x1),
            cover[3].min(e).min(y1),
        ]
    } else {
        [
            cover[0].max(s).max(x0),
            cover[1].max(y0),
            cover[2].min(e).min(x1),
            cover[3].min(y1),
        ]
    };
    if lobe_cover[2] <= lobe_cover[0] || lobe_cover[3] <= lobe_cover[1] {
        // The text box misses this lobe: cover a point at its widest line instead.
        let line = widest.1;
        lobe_cover = if stacked {
            let cx = (x0 + x1) / 2;
            [cx, line, cx + 1, line + 1]
        } else {
            let cy = (y0 + y1) / 2;
            [line, cy, line + 1, cy + 1]
        };
    }
    let cx = (lobe_cover[0] + lobe_cover[2]) / 2;
    let runs = horizontal_runs(&masked, ww, wh, cx, lobe_cover[0], lobe_cover[2]);
    let rect = best_inscribed_rect(&runs, lobe_cover, tune.border_inset)?;
    Some(WindowLobe { rect, outline })
}

/// Marks every pixel within `radius` (8-neighbourhood, square) of a set pixel.
fn dilate(src: &[bool], ww: u32, wh: u32, radius: u32) -> Vec<bool> {
    let mut out = vec![false; src.len()];
    for y in 0..wh {
        for x in 0..ww {
            if !src[(y * ww + x) as usize] {
                continue;
            }
            for ny in y.saturating_sub(radius)..=(y + radius).min(wh - 1) {
                for nx in x.saturating_sub(radius)..=(x + radius).min(ww - 1) {
                    out[(ny * ww + nx) as usize] = true;
                }
            }
        }
    }
    out
}

/// Fills enclosed interior holes inside `text_box` (e.g. unmasked glyph strokes) while
/// leaving concave notches, exterior regions, and non-text drawings (like chibis) unfilled.
fn fill_enclosed_holes(filled: &mut [bool], ww: u32, wh: u32, text_box: [u32; 4]) {
    if ww == 0 || wh == 0 {
        return;
    }
    let mut exterior = vec![false; filled.len()];
    let mut stack = Vec::new();
    let mut seed = |x: u32, y: u32| {
        let idx = (y * ww + x) as usize;
        if !filled[idx] && !exterior[idx] {
            exterior[idx] = true;
            stack.push((x, y));
        }
    };
    for x in 0..ww {
        seed(x, 0);
        seed(x, wh - 1);
    }
    for y in 0..wh {
        seed(0, y);
        seed(ww - 1, y);
    }
    while let Some((wx, wy)) = stack.pop() {
        let neighbors = [
            (wx.wrapping_sub(1), wy, wx > 0),
            (wx + 1, wy, wx + 1 < ww),
            (wx, wy.wrapping_sub(1), wy > 0),
            (wx, wy + 1, wy + 1 < wh),
        ];
        for (nx, ny, ok) in neighbors {
            if !ok {
                continue;
            }
            let nidx = (ny * ww + nx) as usize;
            if !filled[nidx] && !exterior[nidx] {
                exterior[nidx] = true;
                stack.push((nx, ny));
            }
        }
    }
    for y in text_box[1].min(wh)..text_box[3].min(wh) {
        let row = (y * ww) as usize;
        for x in text_box[0].min(ww)..text_box[2].min(ww) {
            let idx = row + x as usize;
            if !exterior[idx] {
                filled[idx] = true;
            }
        }
    }
}

fn luma(c: Rgb<u8>) -> u32 {
    (u32::from(c[0]) * 299 + u32::from(c[1]) * 587 + u32::from(c[2]) * 114) / 1000
}

/// Minimum `bbox` height (px) before `free_room` trims tapered top/bottom oval tips
/// when probing translucent soft-glow columns.
const SOFT_GLOW_MIN_HEIGHT: u32 = 96;
/// Share (`1 / SOFT_GLOW_TIP_DIV` = `12.5%`) trimmed off each vertical end for the
/// soft-glow core band check.
const SOFT_GLOW_TIP_DIV: u32 = 8;
/// Luminance threshold below which a pixel counts as dark line art or a panel border;
/// any such pixel anywhere along `t..b` stops soft-glow `room` growth immediately.
const SOFT_GLOW_DARK_LUMA: u32 = 96;
/// Extra RGB tolerance over `color_tol` allowed for halftone dots attenuated by a
/// translucent white airbrushed glow, capped at [`SOFT_GLOW_TOL_MAX`].
const SOFT_GLOW_TOL_EXTRA: u8 = 20;
/// Upper cap on the widened RGB tolerance for soft-glow halftone columns.
const SOFT_GLOW_TOL_MAX: u8 = 52;
/// Allowed drop from `room_clean` for soft-tolerance coverage in the glow core band.
const SOFT_GLOW_CLEAN_SLACK: f32 = 0.07;
/// Allowed drop from `room_clean` for strict-tolerance coverage in the glow core band
/// so expansion stops once the bright glow fades into surrounding screentone.
const SOFT_GLOW_STRICT_SLACK: f32 = 0.25;

/// Grows `bbox` left and right (never vertically) over plain background, up to
/// `room_max_aspect` of its height, and keeps a margin on the grown sides.
fn free_room(
    img: &RgbImage,
    bbox: [u32; 4],
    median: Rgb<u8>,
    tune: &TraceTuning,
) -> Option<[i32; 4]> {
    let iw = img.width();
    let [l, t, r, b] = bbox;
    let bh = b - t;
    let max_total = (bh as f32 * tune.room_max_aspect) as u32;
    let trim = if bh >= SOFT_GLOW_MIN_HEIGHT {
        bh / SOFT_GLOW_TIP_DIV
    } else {
        0
    };
    let (yt, yb) = (t + trim, b - trim);
    let core_h = (yb - yt).max(1) as f32;
    let soft_tol = tune
        .color_tol
        .saturating_add(SOFT_GLOW_TOL_EXTRA)
        .min(SOFT_GLOW_TOL_MAX);
    let soft_min = (tune.room_clean - SOFT_GLOW_CLEAN_SLACK).clamp(0.80, 0.98) * core_h;
    let strict_min = (tune.room_clean - SOFT_GLOW_STRICT_SLACK).clamp(0.68, 0.95) * core_h;

    let clean = |x: u32| {
        let mut full_ok = 0u32;
        let mut has_dark = false;
        let mut core_strict = 0u32;
        let mut core_soft = 0u32;
        for y in t..b {
            let px = *img.get_pixel(x, y);
            let strict = passable_bg(px, median, tune.color_tol);
            if strict {
                full_ok += 1;
            }
            if luma(px) < SOFT_GLOW_DARK_LUMA {
                has_dark = true;
            }
            if y >= yt && y < yb {
                if strict {
                    core_strict += 1;
                    core_soft += 1;
                } else if passable_bg(px, median, soft_tol) {
                    core_soft += 1;
                }
            }
        }
        (full_ok as f32) >= tune.room_clean * (bh as f32)
            || (!has_dark
                && trim > 0
                && (core_soft as f32) >= soft_min
                && (core_strict as f32) >= strict_min)
    };
    let (mut gl, mut gr) = (0u32, 0u32);
    let (mut left_open, mut right_open) = (true, true);
    while (r - l) + gl + gr < max_total && (left_open || right_open) {
        if left_open {
            if l > gl && clean(l - gl - 1) {
                gl += 1;
            } else {
                left_open = false;
            }
            if (r - l) + gl + gr >= max_total {
                break;
            }
        }
        if right_open {
            if r + gr < iw && clean(r + gr) {
                gr += 1;
            } else {
                right_open = false;
            }
        }
    }
    let (gl, gr) = (
        gl.saturating_sub(tune.border_inset),
        gr.saturating_sub(tune.border_inset),
    );
    if gl == 0 && gr == 0 {
        return None;
    }
    Some([(l - gl) as i32, t as i32, (r + gr) as i32, b as i32])
}

/// Clamps each region's `room` so it never intrudes into any sibling region's `bbox`
/// (keeping [`ROOM_SIBLING_GAP`] px) and splits overlapping sibling `room`s at the
/// midpoint between their original boxes.
pub fn clamp_sibling_rooms(boxes: &[[i32; 4]], rooms: &mut [Option<[i32; 4]>]) {
    let n = boxes.len().min(rooms.len());
    // 1. Clamp each room against every sibling's original bbox.
    for i in 0..n {
        let Some(mut ri) = rooms[i] else { continue };
        let bi = boxes[i];
        for (j, &bj) in boxes.iter().enumerate().take(n) {
            if i == j {
                continue;
            }
            let vert_overlap = ri[1] < bj[3] + ROOM_SIBLING_GAP && ri[3] > bj[1] - ROOM_SIBLING_GAP;
            let horiz_overlap =
                ri[0] < bj[2] + ROOM_SIBLING_GAP && ri[2] > bj[0] - ROOM_SIBLING_GAP;
            if !(vert_overlap && horiz_overlap) {
                continue;
            }
            let horiz_sep = (bi[0] - bj[2]).max(bj[0] - bi[2]);
            let vert_sep = (bi[1] - bj[3]).max(bj[1] - bi[3]);
            if horiz_sep >= vert_sep {
                if bj[0] + bj[2] <= bi[0] + bi[2] {
                    ri[0] = ri[0].max((bj[2] + ROOM_SIBLING_GAP).min(bi[0]));
                } else {
                    ri[2] = ri[2].min((bj[0] - ROOM_SIBLING_GAP).max(bi[2]));
                }
            } else if bj[1] + bj[3] <= bi[1] + bi[3] {
                ri[1] = ri[1].max((bj[3] + ROOM_SIBLING_GAP).min(bi[1]));
            } else {
                ri[3] = ri[3].min((bj[1] - ROOM_SIBLING_GAP).max(bi[3]));
            }
        }
        rooms[i] = Some(ri);
    }

    // 2. Split any remaining overlapping sibling rooms at the midpoint between their boxes.
    let half_gap = ROOM_SIBLING_GAP / 2;
    let other_gap = ROOM_SIBLING_GAP - half_gap;
    for i in 0..n {
        for j in (i + 1)..n {
            let (Some(mut ri), Some(mut rj)) = (rooms[i], rooms[j]) else {
                continue;
            };
            let overlap = ri[0] < rj[2] + ROOM_SIBLING_GAP
                && ri[2] > rj[0] - ROOM_SIBLING_GAP
                && ri[1] < rj[3] + ROOM_SIBLING_GAP
                && ri[3] > rj[1] - ROOM_SIBLING_GAP;
            if !overlap {
                continue;
            }
            let (bi, bj) = (boxes[i], boxes[j]);
            let horiz_sep = (bi[0] - bj[2]).max(bj[0] - bi[2]);
            let vert_sep = (bi[1] - bj[3]).max(bj[1] - bi[3]);
            if horiz_sep >= vert_sep {
                let left_first = bi[0] + bi[2] <= bj[0] + bj[2];
                let (bl, br) = if left_first { (bi, bj) } else { (bj, bi) };
                let mid = if bl[2] <= br[0] {
                    (bl[2] + br[0]) / 2
                } else {
                    (bl[0] + bl[2] + br[0] + br[2]) / 4
                };
                if left_first {
                    ri[2] = ri[2].min((mid - half_gap).max(bi[2]));
                    rj[0] = rj[0].max((mid + other_gap).min(bj[0]));
                } else {
                    rj[2] = rj[2].min((mid - half_gap).max(bj[2]));
                    ri[0] = ri[0].max((mid + other_gap).min(bi[0]));
                }
            } else {
                let top_first = bi[1] + bi[3] <= bj[1] + bj[3];
                let (bt, bb) = if top_first { (bi, bj) } else { (bj, bi) };
                let mid = if bt[3] <= bb[1] {
                    (bt[3] + bb[1]) / 2
                } else {
                    (bt[1] + bt[3] + bb[1] + bb[3]) / 4
                };
                if top_first {
                    ri[3] = ri[3].min((mid - half_gap).max(bi[3]));
                    rj[1] = rj[1].max((mid + other_gap).min(bj[1]));
                } else {
                    rj[3] = rj[3].min((mid - half_gap).max(bj[3]));
                    ri[1] = ri[1].max((mid + other_gap).min(bi[1]));
                }
            }
            rooms[i] = Some(ri);
            rooms[j] = Some(rj);
        }
    }

    // 3. Drop any room that collapsed back into its own bbox.
    for i in 0..n {
        if let Some(r) = rooms[i] {
            let b = boxes[i];
            if r[0] >= b[0] && r[2] <= b[2] && r[1] >= b[1] && r[3] <= b[3] {
                rooms[i] = None;
            }
        }
    }
}

fn mask_at(g: &GrayImage, rx: u32, ry: u32, bw: u32, bh: u32) -> bool {
    let (mw, mh) = (g.width(), g.height());
    if mw == 0 || mh == 0 || bw == 0 || bh == 0 {
        return false;
    }
    let mx = (rx * mw / bw).min(mw - 1);
    let my = (ry * mh / bh).min(mh - 1);
    g.get_pixel(mx, my)[0] > 0
}

fn within_tol(px: Rgb<u8>, median: Rgb<u8>, tol: u8) -> bool {
    px[0].abs_diff(median[0]) <= tol
        && px[1].abs_diff(median[1]) <= tol
        && px[2].abs_diff(median[2]) <= tol
}

fn passable_bg(px: Rgb<u8>, median: Rgb<u8>, tol: u8) -> bool {
    if within_tol(px, median, tol) {
        return true;
    }
    if luma(median) >= u32::from(LIGHT_LUMA_MIN) {
        let max_c = px[0].max(px[1]).max(px[2]);
        let min_c = px[0].min(px[1]).min(px[2]);
        return max_c - min_c <= MAX_CHROMA
            && px[0] >= median[0].saturating_sub(tol)
            && px[1] >= median[1].saturating_sub(tol)
            && px[2] >= median[2].saturating_sub(tol);
    }
    false
}

/// Returns whether a traced bubble `rect` reasonably covers `bbox` (rejecting
/// tiny or shifted Pass-2 slivers).
pub(crate) fn rect_covers_box(rect: [i32; 4], bbox: [i32; 4]) -> bool {
    if rect[2] <= rect[0] || rect[3] <= rect[1] {
        return false;
    }
    if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return true;
    }
    let bw = (bbox[2] - bbox[0]) as f64;
    let bh = (bbox[3] - bbox[1]) as f64;
    let rw = (rect[2] - rect[0]) as f64;
    let rh = (rect[3] - rect[1]) as f64;
    let iw = (rect[2].min(bbox[2]) - rect[0].max(bbox[0])).max(0) as f64;
    let ih = (rect[3].min(bbox[3]) - rect[1].max(bbox[1])).max(0) as f64;
    rw >= bw * 0.65 && rh >= bh * 0.65 && (iw * ih) >= (bw * bh) * 0.50
}

fn sample_bubble_bg(
    img: &RgbImage,
    bbox: [u32; 4],
    gray: Option<&GrayImage>,
    tol: u8,
) -> Option<Rgb<u8>> {
    let [l, t, r, b] = bbox;
    let (bw, bh) = (r - l, b - t);
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();

    for y in t..b {
        for x in l..r {
            if gray.is_some_and(|g| mask_at(g, x - l, y - t, bw, bh)) {
                continue;
            }
            let p = img.get_pixel(x, y);
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }

    if rs.len() < 8 {
        return None;
    }
    let mid = rs.len() / 2;
    let mr = *rs.select_nth_unstable(mid).1;
    let mg = *gs.select_nth_unstable(mid).1;
    let mb = *bs.select_nth_unstable(mid).1;
    let max_c = mr.max(mg).max(mb);
    let min_c = mr.min(mg).min(mb);
    if max_c - min_c > MAX_CHROMA {
        return None;
    }
    let luma = (u32::from(mr) * 299 + u32::from(mg) * 587 + u32::from(mb) * 114) / 1000;
    if luma > u32::from(DARK_LUMA_MAX) && luma < u32::from(LIGHT_LUMA_MIN) {
        return None;
    }
    let median = Rgb([mr, mg, mb]);

    let matching = rs
        .iter()
        .zip(gs.iter())
        .zip(bs.iter())
        .filter(|&((&r, &g), &b)| passable_bg(Rgb([r, g, b]), median, tol))
        .count();
    if (matching as f32) < (rs.len() as f32) * UNIFORM_MIN {
        return None;
    }
    Some(median)
}

fn leaked_to_perimeter(
    filled: &[bool],
    ww: u32,
    wh: u32,
    page_left: bool,
    page_top: bool,
    page_right: bool,
    page_bottom: bool,
) -> bool {
    let top_hit = (0..ww).filter(|&x| filled[x as usize]).count();
    let bottom_row = ((wh - 1) * ww) as usize;
    let bottom_hit = (0..ww).filter(|&x| filled[bottom_row + x as usize]).count();
    let left_hit = (0..wh).filter(|&y| filled[(y * ww) as usize]).count();
    let right_hit = (0..wh)
        .filter(|&y| filled[(y * ww + ww - 1) as usize])
        .count();

    let total = 2 * (ww as usize + wh as usize);
    let hit = top_hit + bottom_hit + left_hit + right_hit;
    if total > 0 && (hit as f32) / (total as f32) > LEAK_PERIM_MAX {
        return true;
    }

    // Reject unbounded strips running along an open page border (e.g. a narrow
    // white page margin): the page-edge side is almost completely filled and
    // the fill also reaches both perpendicular edges of the search window.
    let full_edge = |edge_hit: usize, len: u32| edge_hit * 10 >= (len as usize) * 9;
    (page_left && full_edge(left_hit, wh) && top_hit > 0 && bottom_hit > 0)
        || (page_right && full_edge(right_hit, wh) && top_hit > 0 && bottom_hit > 0)
        || (page_top && full_edge(top_hit, ww) && left_hit > 0 && right_hit > 0)
        || (page_bottom && full_edge(bottom_hit, ww) && left_hit > 0 && right_hit > 0)
}

fn horizontal_runs(
    filled: &[bool],
    ww: u32,
    wh: u32,
    cx: u32,
    bl: u32,
    br: u32,
) -> Vec<Option<(u32, u32)>> {
    (0..wh)
        .map(|y| {
            let row = (y * ww) as usize;
            let span_end = br.min(ww);
            // Pick the longest contiguous filled run overlapping `bl..span_end`
            // (never bridge across an unfilled gap such as a balloon border).
            let mut best: Option<(u32, u32)> = None;
            let mut x = bl;
            while x < span_end {
                if !filled[row + x as usize] {
                    x += 1;
                    continue;
                }
                let mut rl = x;
                while rl > 0 && filled[row + (rl - 1) as usize] {
                    rl -= 1;
                }
                let mut rr = x + 1;
                while rr < ww && filled[row + rr as usize] {
                    rr += 1;
                }
                let better = match best {
                    None => true,
                    Some((bl0, br0)) => {
                        let contains_cx = cx >= rl && cx < rr;
                        let best_contains_cx = cx >= bl0 && cx < br0;
                        (contains_cx && !best_contains_cx)
                            || (contains_cx == best_contains_cx && (rr - rl) > (br0 - bl0))
                    }
                };
                if better {
                    best = Some((rl, rr));
                }
                x = rr;
            }
            best
        })
        .collect()
}

/// Aspect-aware area score: penalizes tall skinny strips (`w/h < 0.65`) so
/// tall ovals prefer a slightly shorter, wider inscribed rectangle.
fn aspect_score(w: u32, h: u32) -> f32 {
    let area = (w as f32) * (h as f32);
    let aspect = (w as f32) / (h as f32).max(1.0);
    let bonus = if aspect < 0.65 {
        0.5 + 0.5 * (aspect / 0.65)
    } else {
        1.0
    };
    area * bonus
}

/// Samples `runs` across `[y0, y1)` into [`CONTOUR_BANDS`] uniform vertical bands,
/// returning page `[l, r]` spans inset by `inset` (minimum span over each band's rows).
fn sample_contour(
    runs: &[Option<(u32, u32)>],
    y0: u32,
    y1: u32,
    wl: u32,
    inset: u32,
    rect: [i32; 4],
) -> Vec<[i32; 2]> {
    let h = y1.saturating_sub(y0);
    if h == 0 {
        return Vec::new();
    }
    let fallback_mid = (rect[0] + rect[2]) / 2;
    (0..CONTOUR_BANDS)
        .map(|k| {
            let by0 = y0 + (h * k as u32) / CONTOUR_BANDS as u32;
            let by1 = (y0 + (h * (k as u32 + 1)) / CONTOUR_BANDS as u32)
                .max(by0 + 1)
                .min(y1);
            let mut max_l = 0u32;
            let mut min_r = u32::MAX;
            let mut valid = true;
            for y in by0..by1 {
                if let Some((rl, rr)) = runs.get(y as usize).copied().flatten() {
                    max_l = max_l.max(rl);
                    min_r = min_r.min(rr);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || min_r <= max_l {
                return [fallback_mid, fallback_mid];
            }
            let l = (wl + max_l + inset) as i32;
            let r = (wl + min_r.saturating_sub(inset)) as i32;
            if r > l {
                [l, r]
            } else {
                let mid = (l + r) / 2;
                [mid, mid]
            }
        })
        .collect()
}

/// Largest rectangle inside the per-row `runs` that contains `cover`
/// (`[l, t, r, b]` in window coordinates), inset by `inset` per side
/// without cutting into `cover`. Falls back to the largest rectangle
/// genuinely inscribed inside `runs` (preferring rectangles overlapping
/// `cover` by at least 30%) when `cover` overhangs a concave notch.
fn best_inscribed_rect(
    runs: &[Option<(u32, u32)>],
    cover: [u32; 4],
    inset: u32,
) -> Option<[u32; 4]> {
    let [cl, ct, cr, cb] = cover;
    let wh = runs.len() as u32;
    let mut best_score = 0.0f32;
    let mut best: Option<[u32; 4]> = None;

    for y0 in 0..=ct.min(wh.saturating_sub(1)) {
        let Some((mut rl, mut rr)) = runs[y0 as usize] else {
            continue;
        };
        if rl > cl || rr < cr {
            continue;
        }
        for y1 in (y0 + 1)..=wh {
            let Some((rowl, rowr)) = runs[(y1 - 1) as usize] else {
                break;
            };
            rl = rl.max(rowl);
            rr = rr.min(rowr);
            if rl > cl || rr < cr {
                break;
            }
            if y1 < cb {
                continue;
            }
            let rect = [
                (rl + inset).min(cl),
                (y0 + inset).min(ct),
                (rr.saturating_sub(inset)).max(cr),
                (y1.saturating_sub(inset)).max(cb),
            ];
            let score = aspect_score(rect[2] - rect[0], rect[3] - rect[1]);
            if score > best_score {
                best_score = score;
                best = Some(rect);
            }
        }
    }
    if best.is_some() {
        return best;
    }

    let cover_area = cr.saturating_sub(cl) * cb.saturating_sub(ct);
    let mut fallback: Option<(bool, f32, [u32; 4])> = None;
    for y0 in 0..wh {
        let Some((mut rl, mut rr)) = runs[y0 as usize] else {
            continue;
        };
        for y1 in (y0 + 1)..=wh {
            let Some((rowl, rowr)) = runs[(y1 - 1) as usize] else {
                break;
            };
            rl = rl.max(rowl);
            rr = rr.min(rowr);
            let x0 = rl + inset;
            let x1 = rr.saturating_sub(inset);
            if x1 <= x0 {
                break;
            }
            let y_top = y0 + inset;
            let y_bot = y1.saturating_sub(inset);
            if y_bot <= y_top {
                continue;
            }
            let inter_w = x1.min(cr).saturating_sub(x0.max(cl));
            let inter_h = y_bot.min(cb).saturating_sub(y_top.max(ct));
            let inter_area = inter_w * inter_h;
            let overlaps = cover_area > 0 && inter_area * 10 >= cover_area * 3;
            // Weight fallback by squared cover-overlap so a 30% corner cannot beat a
            // slightly narrower rectangle that covers most of the text box.
            let coverage = if cover_area > 0 {
                (inter_area as f32) / (cover_area as f32)
            } else {
                0.0
            };
            let score = coverage * coverage * aspect_score(x1 - x0, y_bot - y_top);
            if fallback.is_none_or(|(bo, bs, _)| (overlaps, score) > (bo, bs)) {
                fallback = Some((overlaps, score, [x0, y_top, x1, y_bot]));
            }
        }
    }
    fallback.map(|(_, _, rect)| rect)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_oval_bubble(w: u32, h: u32, cx: i32, cy: i32, rx: i32, ry: i32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([20, 20, 20]));
        for y in 0..h {
            for x in 0..w {
                let dx = (x as i32 - cx) as f32 / rx as f32;
                let dy = (y as i32 - cy) as f32 / ry as f32;
                let d2 = dx * dx + dy * dy;
                if d2 <= 0.92 {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                } else if d2 <= 1.05 {
                    img.put_pixel(x, y, Rgb([10, 10, 10]));
                }
            }
        }
        img
    }

    fn text_mask(bbox: [i32; 4], col_x0: i32, col_x1: i32, col_y0: i32, col_y1: i32) -> Mask {
        let w = (bbox[2] - bbox[0]) as u32;
        let h = (bbox[3] - bbox[1]) as u32;
        let mut pix = vec![0u8; (w * h) as usize];
        for y in col_y0.max(bbox[1])..col_y1.min(bbox[3]) {
            for x in col_x0.max(bbox[0])..col_x1.min(bbox[2]) {
                let idx = ((y - bbox[1]) as u32 * w + (x - bbox[0]) as u32) as usize;
                pix[idx] = 255;
            }
        }
        let png = super::super::mask::encode_png(&pix, w, h).expect("png");
        Mask { w, h, png }
    }

    #[test]
    fn finds_wide_oval_bubble_around_narrow_vertical_text() {
        let mut img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        // Narrow black vertical text column in the middle of the bubble.
        for y in 90..210 {
            for x in 145..155 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        let bbox = [138, 88, 162, 212];
        let mask = text_mask(bbox, 145, 155, 90, 210);
        let bubble = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default())
            .rect
            .expect("bubble detected");
        assert!(
            bubble[2] - bubble[0] >= 100,
            "expected wide bubble width, got {bubble:?}"
        );
        assert!(bubble[0] >= 60 && bubble[2] <= 240);
        assert!(bubble[1] >= 40 && bubble[3] <= 260);
    }

    #[test]
    fn returns_none_on_borderless_open_background() {
        let img = RgbImage::from_pixel(500, 500, Rgb([250, 250, 250]));
        let bbox = [230, 180, 270, 320];
        assert_eq!(
            trace_bubble(&img, bbox, None, &TraceTuning::default()).rect,
            None
        );
    }

    #[test]
    fn returns_none_on_greyscale_skin_shading() {
        let mut img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        for px in img.pixels_mut() {
            if px[0] > 200 {
                *px = Rgb([195, 195, 195]);
            }
        }
        let bbox = [138, 88, 162, 212];
        assert_eq!(
            trace_bubble(&img, bbox, None, &TraceTuning::default()).rect,
            None
        );
    }

    #[test]
    fn returns_none_on_skin_toned_artwork() {
        let img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        // Replace the white interior with smooth skin tone.
        let mut skin = img;
        for px in skin.pixels_mut() {
            if px[0] > 200 {
                *px = Rgb([235, 188, 160]);
            }
        }
        let bbox = [138, 88, 162, 212];
        assert_eq!(
            trace_bubble(&skin, bbox, None, &TraceTuning::default()).rect,
            None
        );
    }

    #[test]
    fn finds_narrow_vertical_balloon() {
        let mut img = draw_oval_bubble(240, 300, 120, 150, 36, 110);
        for y in 70..230 {
            for x in 115..125 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        let bbox = [104, 65, 136, 235];
        let mask = text_mask(bbox, 115, 125, 70, 230);
        let bubble = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default())
            .rect
            .expect("narrow balloon detected");
        assert!(bubble[2] - bubble[0] >= 32, "got {bubble:?}");
        assert!(bubble[0] <= 104 && bubble[2] >= 136);
    }

    #[test]
    fn returns_none_on_noisy_artwork_without_bubble() {
        let mut img = RgbImage::new(240, 240);
        for y in 0..240 {
            for x in 0..240 {
                let v = if (x + y) % 2 == 0 { 30 } else { 220 };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let bbox = [100, 60, 140, 180];
        assert_eq!(
            trace_bubble(&img, bbox, None, &TraceTuning::default()).rect,
            None
        );
    }

    #[test]
    fn horizontal_runs_does_not_bridge_across_border() {
        let mut filled = vec![false; 20];
        // Left span 2..6, dark border 6..9, right span 9..18 (contains cx=12).
        filled[2..6].fill(true);
        filled[9..18].fill(true);
        let runs = horizontal_runs(&filled, 20, 1, 12, 4, 15);
        assert_eq!(runs[0], Some((9, 18)));
    }

    fn contains(outer: [i32; 4], inner: [i32; 4]) -> bool {
        outer[0] <= inner[0] && outer[1] <= inner[1] && outer[2] >= inner[2] && outer[3] >= inner[3]
    }

    fn fill_rect(img: &mut RgbImage, r: [u32; 4], v: u8) {
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
    }

    #[test]
    fn rect_contains_box_in_wide_oval() {
        let img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        let bbox = [138, 88, 162, 212];
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        let rect = tr.rect.expect("bubble");
        assert!(contains(rect, bbox), "{rect:?}");
        assert!(rect[2] - rect[0] >= 2 * (bbox[2] - bbox[0]), "{rect:?}");
        assert!(contains(tr.outline.expect("outline"), rect));
        assert_eq!(tr.room, None);
    }

    #[test]
    fn glyph_edges_outside_mask_do_not_split_rows() {
        let mut img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        let bbox = [138, 88, 162, 212];
        // Grey glyph pixels the mask does not cover, across several rows.
        for y in (92..208).step_by(3) {
            for x in 141..159 {
                img.put_pixel(x, y, Rgb([128, 128, 128]));
            }
        }
        let mask = text_mask(bbox, 145, 155, 90, 210);
        let rect = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default())
            .rect
            .expect("bubble");
        assert!(contains(rect, bbox), "{rect:?}");
        assert!(rect[2] - rect[0] > bbox[2] - bbox[0] + 20, "{rect:?}");
    }

    #[test]
    fn two_lobe_bubble_spans_both() {
        let mut img = RgbImage::from_pixel(300, 500, Rgb([20, 20, 20]));
        for (cy, ry) in [(140, 110), (330, 110)] {
            for y in 0..500u32 {
                for x in 0..300u32 {
                    let dx = (x as f32 - 150.0) / 100.0;
                    let dy = (y as f32 - cy as f32) / ry as f32;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= 0.92 {
                        img.put_pixel(x, y, Rgb([250, 250, 250]));
                    } else if d2 <= 1.05 && img.get_pixel(x, y)[0] < 100 {
                        img.put_pixel(x, y, Rgb([10, 10, 10]));
                    }
                }
            }
        }
        // Waist: the ellipses overlap around y=235; find its width.
        let waist = (0..300u32)
            .filter(|&x| img.get_pixel(x, 235)[0] > 200)
            .count() as i32;
        let bbox = [140, 100, 160, 370];
        let rect = trace_bubble(&img, bbox, None, &TraceTuning::default())
            .rect
            .expect("bubble");
        assert!(contains(rect, bbox), "{rect:?}");
        assert!(rect[2] - rect[0] <= waist, "{rect:?} waist {waist}");
        let lobes = trace_bubble(&img, bbox, None, &TraceTuning::default()).lobes;
        assert_eq!(lobes.len(), 2, "{lobes:?}");
    }

    /// White ellipses `(cx, cy, rx, ry)` with a dark outline on a dark page.
    fn draw_ellipses(w: u32, h: u32, ellipses: &[(f32, f32, f32, f32)]) -> RgbImage {
        let d2 = |x: u32, y: u32, e: &(f32, f32, f32, f32)| {
            let dx = (x as f32 - e.0) / e.2;
            let dy = (y as f32 - e.1) / e.3;
            dx * dx + dy * dy
        };
        let mut img = RgbImage::from_pixel(w, h, Rgb([20, 20, 20]));
        for y in 0..h {
            for x in 0..w {
                if ellipses.iter().any(|e| d2(x, y, e) <= 0.92) {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                }
            }
        }
        img
    }

    /// Two ellipses 280 wide and 300 tall, stacked; the waist is about 160 px wide at y=285.
    fn stacked_fixture() -> (RgbImage, [i32; 4]) {
        (
            draw_ellipses(
                320,
                570,
                &[(160.0, 170.0, 140.0, 150.0), (160.0, 400.0, 140.0, 150.0)],
            ),
            [110, 120, 210, 450],
        )
    }

    #[test]
    fn stacked_two_lobes_split_at_waist() {
        let (img, bbox) = stacked_fixture();
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        assert_eq!(tr.lobes.len(), 2, "{:?}", tr.lobes);
        let (top, bottom) = (tr.lobes[0], tr.lobes[1]);
        assert!(top.outline[3].abs_diff(285) <= 10, "{top:?}");
        assert!(bottom.outline[1].abs_diff(285) <= 10, "{bottom:?}");
        assert!(top.outline[1] < bottom.outline[1]);
        // Each rect stays inside its own ellipse (and so inside its outline).
        assert!(contains(top.outline, top.rect) && contains(bottom.outline, bottom.rect));
        assert!(
            top.rect[3] <= 295 && bottom.rect[1] >= 275,
            "{top:?} {bottom:?}"
        );
        assert!(top.rect[2] - top.rect[0] > bbox[2] - bbox[0]);
    }

    #[test]
    fn side_by_side_two_lobes_right_first() {
        let img = draw_ellipses(
            570,
            320,
            &[(170.0, 160.0, 150.0, 140.0), (400.0, 160.0, 150.0, 140.0)],
        );
        let bbox = [120, 110, 450, 210];
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        assert_eq!(tr.lobes.len(), 2, "{:?}", tr.lobes);
        let (right, left) = (tr.lobes[0], tr.lobes[1]);
        assert!(right.outline[0] > left.outline[0], "{right:?} {left:?}");
        assert!(right.outline[0].abs_diff(285) <= 10, "{right:?}");
        assert!(left.outline[2].abs_diff(285) <= 10, "{left:?}");
    }

    #[test]
    fn dented_single_bubble_does_not_split() {
        let mut img = draw_ellipses(320, 340, &[(160.0, 170.0, 140.0, 150.0)]);
        // Notch: the middle band is cut to 80% of the widest row.
        for y in 150..200 {
            for x in 0..320 {
                if (x as f32 - 160.0).abs() > 107.0 {
                    img.put_pixel(x, y, Rgb([10, 10, 10]));
                }
            }
        }
        let tr = trace_bubble(&img, [110, 120, 210, 220], None, &TraceTuning::default());
        assert!(tr.rect.is_some());
        assert!(tr.lobes.is_empty(), "{:?}", tr.lobes);
    }

    #[test]
    fn tail_is_not_a_lobe() {
        let mut img = draw_ellipses(320, 460, &[(160.0, 170.0, 140.0, 150.0)]);
        for y in 280..420u32 {
            let half = 40.0 * (420 - y) as f32 / 140.0;
            for x in 0..320u32 {
                if (x as f32 - 160.0).abs() <= half {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                }
            }
        }
        let tr = trace_bubble(&img, [110, 120, 210, 220], None, &TraceTuning::default());
        assert!(tr.rect.is_some());
        assert!(tr.lobes.is_empty(), "{:?}", tr.lobes);
    }

    #[test]
    fn waist_ratio_knob_controls_split() {
        let (img, bbox) = stacked_fixture();
        let tune = TraceTuning {
            waist_ratio: 0.40,
            ..TraceTuning::default()
        };
        let tr = trace_bubble(&img, bbox, None, &tune);
        assert!(tr.rect.is_some());
        assert!(tr.lobes.is_empty(), "{:?}", tr.lobes);
    }

    #[test]
    fn bubble_cut_by_panel_border() {
        let mut img = draw_oval_bubble(300, 300, 150, 150, 90, 110);
        fill_rect(&mut img, [0, 215, 300, 222], 10);
        let bbox = [138, 100, 162, 200];
        let rect = trace_bubble(&img, bbox, None, &TraceTuning::default())
            .rect
            .expect("bubble");
        assert!(contains(rect, bbox), "{rect:?}");
        assert!(rect[3] < 215, "{rect:?}");
    }

    #[test]
    fn cut_by_page_edge() {
        let img = draw_oval_bubble(300, 300, 150, 280, 100, 110);
        let bbox = [138, 200, 162, 290];
        let rect = trace_bubble(&img, bbox, None, &TraceTuning::default())
            .rect
            .expect("bubble");
        assert!(contains(rect, bbox), "{rect:?}");
    }

    #[test]
    fn borderless_text_on_white_gets_room() {
        let img = RgbImage::from_pixel(500, 500, Rgb([250, 250, 250]));
        let bbox = [230, 180, 270, 320];
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        assert_eq!(tr.rect, None);
        let room = tr.room.expect("room");
        assert!(contains(room, bbox));
        assert!(room[2] - room[0] > 40, "{room:?}");
        assert!(
            (room[2] - room[0]) as f32 <= 0.75 * 140.0,
            "wider than 0.75 x height: {room:?}"
        );
        assert_eq!((room[1], room[3]), (180, 320));
    }

    #[test]
    fn text_on_art_gets_no_room() {
        let mut img = RgbImage::new(240, 240);
        for y in 0..240 {
            for x in 0..240 {
                let v = if (x + y) % 2 == 0 { 30 } else { 220 };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let tr = trace_bubble(&img, [100, 60, 140, 180], None, &TraceTuning::default());
        assert_eq!(tr, BubbleTrace::default());
        let mid = RgbImage::from_pixel(240, 240, Rgb([120, 120, 120]));
        assert_eq!(
            trace_bubble(&mid, [100, 60, 140, 180], None, &TraceTuning::default()),
            BubbleTrace::default()
        );
    }

    #[test]
    fn narration_strip_at_page_edge() {
        let mut img = RgbImage::from_pixel(200, 400, Rgb([250, 250, 250]));
        fill_rect(&mut img, [100, 0, 108, 400], 10);
        // Dark panel to the left of the line: the open white strip is a page margin, not a bubble.
        fill_rect(&mut img, [0, 0, 100, 400], 60);
        let bbox = [140, 100, 170, 300];
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        assert_eq!(tr.rect, None, "open page margin should not be a bubble");
        let room = tr.room.expect("margin strip still gets room");
        assert!(contains(room, bbox), "{room:?}");
        assert!(room[0] >= 108, "{room:?}");
    }

    #[test]
    fn open_right_margin_is_rejected_even_when_narrow() {
        // 60px white right margin next to dark panel artwork (no top/bottom/right border).
        let mut img = RgbImage::from_pixel(400, 800, Rgb([250, 250, 250]));
        fill_rect(&mut img, [0, 0, 340, 800], 30);
        let bbox = [355, 250, 385, 550];
        let tr = trace_bubble(&img, bbox, None, &TraceTuning::default());
        assert_eq!(tr.rect, None);
        assert_eq!(tr.outline, None);
        let room = tr.room.expect("fallback room");
        assert!(contains(room, bbox), "{room:?}");
        assert!(room[0] >= 340, "{room:?}");
    }

    #[test]
    fn corner_cropped_bubble_at_page_edge_is_still_detected() {
        let img = draw_oval_bubble(300, 300, 270, 30, 100, 100);
        let bbox = [210, 15, 250, 85];
        let rect = trace_bubble(&img, bbox, None, &TraceTuning::default())
            .rect
            .expect("corner-cropped bubble");
        assert!(contains(rect, bbox), "{rect:?}");
    }

    #[test]
    fn best_inscribed_rect_requires_cover() {
        // Rows 0..4 are wide (area 4*60) but the cover rows 4..8 are narrow.
        let mut runs = vec![Some((0, 60)); 4];
        runs.extend(vec![Some((20, 40)); 4]);
        let rect = best_inscribed_rect(&runs, [25, 4, 35, 8], 4).expect("rect");
        assert!(rect[0] <= 25 && rect[2] >= 35 && rect[1] <= 4 && rect[3] >= 8);
        assert!(rect[2] - rect[0] <= 20, "{rect:?}");
    }

    /// Prints the traced rects for three boxes of a real page (`FUKIDASHI_REAL_PAGE`).
    /// With `FUKIDASHI_REAL_RESULT` (the page's cached OCR JSON) the real text masks
    /// are used too, as in production; without a mask the heavy ink of id4 skews
    /// the background estimate, so only id5 and id3 are asserted then.
    #[test]
    #[ignore = "needs a real page image via FUKIDASHI_REAL_PAGE"]
    fn real_page_bubbles() {
        let Ok(path) = std::env::var("FUKIDASHI_REAL_PAGE") else {
            eprintln!("FUKIDASHI_REAL_PAGE not set, skipping");
            return;
        };
        let bytes = std::fs::read(path).expect("read page");
        let img = image::load_from_memory(&bytes)
            .expect("decode page")
            .to_rgb8();
        let boxes = [
            (5, [86, 1196, 224, 1793]),
            (3, [568, 556, 610, 863]),
            (4, [1265, 1106, 1307, 1566]),
        ];
        let result: Option<serde_json::Value> =
            std::env::var("FUKIDASHI_REAL_RESULT").ok().map(|p| {
                serde_json::from_slice(&std::fs::read(p).expect("read result")).expect("json")
            });
        for (id, bbox) in boxes {
            let plain = trace_bubble(&img, bbox, None, &TraceTuning::default());
            eprintln!("id{id} no mask {plain:?}");
            let mask = result.as_ref().and_then(|v| {
                let r = v["regions"].as_array()?.iter().find(|r| r["id"] == id)?;
                serde_json::from_value::<Mask>(r["mask"].clone()).ok()
            });
            let traced = mask
                .as_ref()
                .map(|m| trace_bubble(&img, bbox, Some(m), &TraceTuning::default()));
            if let Some(t) = &traced {
                eprintln!("id{id} masked  {t:?}");
            }
            let t = traced.unwrap_or(plain);
            if id == 4 && result.is_none() {
                continue;
            }
            let rect = t.rect.unwrap_or_else(|| panic!("id{id} bubble"));
            assert!(contains(rect, bbox), "id{id} {rect:?}");
            match id {
                5 => assert!(rect[2] <= 230, "id5 {rect:?}"),
                3 => assert!(rect[2] - rect[0] >= 120, "id3 {rect:?}"),
                _ => {}
            }
        }
    }

    /// Traces id5 of the real page: two lobes split at the waist near y=1440.
    /// With `FUKIDASHI_REAL_RESULT` it also prints which detector lines fall in each lobe.
    #[test]
    #[ignore = "needs a real page image via FUKIDASHI_REAL_PAGE"]
    fn real_page_lobes() {
        let Ok(path) = std::env::var("FUKIDASHI_REAL_PAGE") else {
            eprintln!("FUKIDASHI_REAL_PAGE not set, skipping");
            return;
        };
        let bytes = std::fs::read(path).expect("read page");
        let img = image::load_from_memory(&bytes)
            .expect("decode page")
            .to_rgb8();
        let tr = trace_bubble(&img, [86, 1196, 224, 1793], None, &TraceTuning::default());
        eprintln!("id5 {tr:?}");
        assert_eq!(tr.lobes.len(), 2, "{:?}", tr.lobes);
        let (top, bottom) = (tr.lobes[0], tr.lobes[1]);
        assert!(
            (1400..=1480).contains(&top.outline[3]) && (1400..=1480).contains(&bottom.outline[1]),
            "{top:?} {bottom:?}"
        );
        if let Ok(p) = std::env::var("FUKIDASHI_REAL_RESULT") {
            let v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(p).expect("read result")).expect("json");
            let region = v["regions"]
                .as_array()
                .and_then(|rs| rs.iter().find(|r| r["id"] == 5))
                .expect("id5");
            for line in region["lines"].as_array().expect("lines") {
                let cy = (line[1].as_i64().unwrap_or(0) + line[3].as_i64().unwrap_or(0)) / 2;
                let lobe = usize::from(cy as i32 >= top.outline[3]);
                eprintln!("line {line} -> lobe {lobe}");
            }
        }
    }

    fn draw_joined_ovals(w: u32, h: u32, ovals: &[(i32, i32, i32, i32)]) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([20, 20, 20]));
        for y in 0..h {
            for x in 0..w {
                let mut min_d2 = f32::MAX;
                for &(cx, cy, rx, ry) in ovals {
                    let dx = (x as i32 - cx) as f32 / rx as f32;
                    let dy = (y as i32 - cy) as f32 / ry as f32;
                    min_d2 = min_d2.min(dx * dx + dy * dy);
                }
                if min_d2 <= 0.92 {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                } else if min_d2 <= 1.05 {
                    img.put_pixel(x, y, Rgb([10, 10, 10]));
                }
            }
        }
        img
    }

    fn multi_rect_mask(bbox: [i32; 4], rects: &[[i32; 4]]) -> Mask {
        let w = (bbox[2] - bbox[0]) as u32;
        let h = (bbox[3] - bbox[1]) as u32;
        let mut pix = vec![0u8; (w * h) as usize];
        for r in rects {
            for y in r[1].max(bbox[1])..r[3].min(bbox[3]) {
                for x in r[0].max(bbox[0])..r[2].min(bbox[2]) {
                    let idx = ((y - bbox[1]) as u32 * w + (x - bbox[0]) as u32) as usize;
                    pix[idx] = 255;
                }
            }
        }
        let png = super::super::mask::encode_png(&pix, w, h).expect("png");
        Mask { w, h, png }
    }

    #[test]
    fn side_by_side_unequal_lobes_split_and_respect_notch() {
        let mut img = draw_joined_ovals(380, 400, &[(130, 200, 75, 130), (255, 145, 65, 75)]);
        let text_rects = [[110, 110, 150, 285], [235, 105, 275, 185]];
        for r in &text_rects {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    img.put_pixel(x as u32, y as u32, Rgb([15, 15, 15]));
                }
            }
        }
        let bbox = [100, 100, 285, 295];
        let mask = multi_rect_mask(bbox, &text_rects);
        let tr = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default());
        assert!(tr.rect.is_some(), "expected bubble rect: {tr:?}");
        assert_eq!(tr.lobes.len(), 2, "expected 2 lobes: {tr:?}");
        // Right-to-left reading order: right lobe first, left lobe second.
        let (right, left) = (tr.lobes[0], tr.lobes[1]);
        assert!(
            right.outline[0] > left.outline[0],
            "expected right-to-left order: right={right:?}, left={left:?}"
        );
        // Right lobe is shorter (bottom <= 220); its rect must not cross into the dark notch.
        assert!(
            right.rect[3] <= 220,
            "right lobe rect crossed into bottom-right notch: {right:?}"
        );
        assert!(
            left.rect[1] >= 70 && left.rect[3] <= 330,
            "left lobe rect out of bounds: {left:?}"
        );
    }

    #[test]
    fn stacked_unequal_lobes_split_and_respect_notch() {
        let mut img = draw_joined_ovals(360, 400, &[(180, 115, 70, 65), (180, 255, 115, 85)]);
        let text_rects = [[145, 95, 215, 155], [110, 215, 250, 295]];
        for r in &text_rects {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    img.put_pixel(x as u32, y as u32, Rgb([15, 15, 15]));
                }
            }
        }
        let bbox = [105, 90, 255, 305];
        let mask = multi_rect_mask(bbox, &text_rects);
        let tr = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default());
        assert!(tr.rect.is_some(), "expected bubble rect: {tr:?}");
        assert_eq!(tr.lobes.len(), 2, "expected 2 lobes: {tr:?}");
        // Top-to-bottom reading order.
        let (top, bottom) = (tr.lobes[0], tr.lobes[1]);
        assert!(
            top.outline[1] < bottom.outline[1],
            "expected top-to-bottom order: top={top:?}, bottom={bottom:?}"
        );
        // Top lobe is narrower (x roughly 110..250); its rect must not cross into the side notches.
        assert!(
            top.rect[0] >= 110 && top.rect[2] <= 250,
            "top lobe rect crossed into side notch: {top:?}"
        );
        assert!(
            bottom.rect[0] >= 65 && bottom.rect[2] <= 295,
            "bottom lobe rect out of bounds: {bottom:?}"
        );
    }

    #[test]
    fn concave_l_shaped_bubble_stays_inside_interior() {
        let mut img = RgbImage::from_pixel(360, 360, Rgb([20, 20, 20]));
        // L-shaped bubble: vertical arm 60..190 x 50..290, bottom arm 60..290 x 190..290.
        for y in 45..295 {
            for x in 55..295 {
                let in_arm = (60..190).contains(&x) && (50..290).contains(&y)
                    || (60..290).contains(&x) && (190..290).contains(&y);
                let in_border = (55..195).contains(&x) && (45..295).contains(&y)
                    || (55..295).contains(&x) && (185..295).contains(&y);
                if in_arm {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                } else if in_border {
                    img.put_pixel(x, y, Rgb([10, 10, 10]));
                }
            }
        }
        let text_rects = [[100, 85, 160, 255], [160, 210, 255, 255]];
        for r in &text_rects {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    img.put_pixel(x as u32, y as u32, Rgb([15, 15, 15]));
                }
            }
        }
        let bbox = [85, 80, 260, 265];
        let mask = multi_rect_mask(bbox, &text_rects);
        let tr = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default());
        let rect = tr.rect.expect("concave L-shaped bubble detected");
        // The top-right notch is x >= 195, y <= 185; `rect` must stay inside the white interior.
        assert!(
            rect[2] <= 190 || rect[1] >= 190,
            "bubble rect crossed into dark notch: {rect:?}"
        );
    }

    #[test]
    fn sibling_rooms_split_at_midpoint_without_overlapping() {
        let boxes = [[100, 100, 140, 220], [180, 100, 220, 220]];
        let mut rooms = [Some([20, 100, 260, 220]), Some([60, 100, 300, 220])];
        clamp_sibling_rooms(&boxes, &mut rooms);
        let r0 = rooms[0].expect("left room kept");
        let r1 = rooms[1].expect("right room kept");
        assert!(r0[2] + ROOM_SIBLING_GAP <= r1[0], "r0={r0:?} r1={r1:?}");
        assert!(
            r0[2] <= 160 && r1[0] >= 160,
            "midpoint split: r0={r0:?} r1={r1:?}"
        );
    }

    #[test]
    fn sibling_room_clamps_against_bubble_without_room() {
        let boxes = [[100, 100, 140, 220], [170, 100, 230, 220]];
        let mut rooms = [Some([40, 100, 220, 220]), None];
        clamp_sibling_rooms(&boxes, &mut rooms);
        let r0 = rooms[0].expect("left room kept");
        assert!(r0[2] + ROOM_SIBLING_GAP <= boxes[1][0], "r0={r0:?}");
    }

    #[test]
    fn aspect_aware_best_inscribed_rect_on_tall_ellipse() {
        let (cx, cy, rx, ry) = (150.0f32, 200.0f32, 60.0f32, 130.0f32);
        let runs: Vec<Option<(u32, u32)>> = (0..400u32)
            .map(|y| {
                let dy = (y as f32 + 0.5 - cy) / ry;
                if dy.abs() >= 1.0 {
                    None
                } else {
                    let half_w = rx * (1.0 - dy * dy).sqrt();
                    Some(((cx - half_w).ceil() as u32, (cx + half_w).floor() as u32))
                }
            })
            .collect();
        let rect = best_inscribed_rect(&runs, [140, 180, 160, 220], 4).expect("ellipse rect");
        let w = (rect[2] - rect[0]) as f32;
        let h = (rect[3] - rect[1]) as f32;
        let aspect = w / h;
        assert!(
            aspect >= 0.60,
            "tall ellipse should prefer wider inscribed rect (aspect={aspect:.2}, rect={rect:?})"
        );
    }

    #[test]
    fn two_lobe_bubble_with_speedline_leak_in_upper_lobe() {
        // Dark background with speedlines on the left of Lobe 0, and a 2-lobe bubble on the right.
        let mut img = RgbImage::from_pixel(600, 600, Rgb([20, 20, 20]));
        // Draw white speedline stripes on the left (x=80..420, y=60..280) with low fill density.
        for y in (60..280).step_by(6) {
            for x in 80..420 {
                img.put_pixel(x, y, Rgb([250, 250, 250]));
                img.put_pixel(x, y + 1, Rgb([250, 250, 250]));
            }
        }
        // Upper lobe (Lobe 0): center (460, 180), rx=55, ry=100, with a small leak at left into speedlines.
        for y in 0..600u32 {
            for x in 0..600u32 {
                let dx0 = (x as f32 - 460.0) / 55.0;
                let dy0 = (y as f32 - 180.0) / 100.0;
                let dx1 = (x as f32 - 430.0) / 70.0;
                let dy1 = (y as f32 - 360.0) / 90.0;
                if dx0 * dx0 + dy0 * dy0 <= 1.0 || dx1 * dx1 + dy1 * dy1 <= 1.0 {
                    img.put_pixel(x, y, Rgb([250, 250, 250]));
                }
            }
        }
        // Bridge between Lobe 0 and speedline pocket at y=160..170, x=380..415.
        for y in 160..170 {
            for x in 380..415 {
                img.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        let line0 = [440, 120, 480, 240];
        let line1 = [400, 300, 460, 420];
        let bbox = [400, 120, 480, 420];
        let mut mask_img = GrayImage::new(80, 300);
        for y in 0..120u32 {
            for x in 40..80u32 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        for y in 180..300u32 {
            for x in 0..60u32 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        let mut png = Vec::new();
        use image::ImageEncoder as _;
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(mask_img.as_raw(), 80, 300, image::ExtendedColorType::L8)
            .unwrap();
        let mask = Mask {
            w: 80,
            h: 300,
            png: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, png),
        };
        let tr = trace_bubble_with_lines(
            &img,
            bbox,
            Some(&mask),
            &[line0, line1],
            &TraceTuning::default(),
        );
        // Either the leak guard rejected the fill, or Lobe 0's rect genuinely overlaps line0.
        if let Some(l0) = tr.lobes.first() {
            let iw = (l0.rect[2].min(line0[2]) - l0.rect[0].max(line0[0])).max(0);
            let ih = (l0.rect[3].min(line0[3]) - l0.rect[1].max(line0[1])).max(0);
            assert!(
                iw * ih > 0,
                "Lobe 0 rect {:?} must not jump into speedline pocket away from {line0:?}",
                l0.rect
            );
        }
    }

    #[test]
    fn fallback_inscribed_rect_prefers_high_cover_coverage_over_bottom_corner() {
        // Tall bubble: upper half is 56px wide (x=42..98, y=10..160), lower half widens
        // to 96px (x=22..118, y=160..280), while `cover` spans x=40..100, y=20..270.
        // No single rect inside `runs` contains all of `cover` (upper half is 4px too narrow),
        // so fallback must pick the full-height ~56x270 rect (~90% of cover) instead of the
        // wider bottom-only ~96x120 rect (~44% of cover).
        let mut runs: Vec<Option<(u32, u32)>> = vec![None; 300];
        for row in &mut runs[10..160] {
            *row = Some((42, 98));
        }
        for row in &mut runs[160..280] {
            *row = Some((22, 118));
        }
        let cover = [40, 20, 100, 270];
        let rect = best_inscribed_rect(&runs, cover, 2).expect("fallback rect");
        let inter_h = rect[3].min(cover[3]).saturating_sub(rect[1].max(cover[1]));
        assert!(
            inter_h >= 200,
            "expected full-height fallback covering >=200px of cover, got {rect:?}"
        );
    }

    #[test]
    fn mask_seeding_traces_two_bubbles_across_dark_border_without_leaking() {
        // Two separate white bubbles stacked across a dark horizontal panel border,
        // with white panel gutter in the corners of `bbox`. Without mask-only seeding,
        // seeding the whole `bbox` floods into the white gutter and leaks to perimeter.
        let mut img = RgbImage::from_pixel(640, 720, Rgb([255, 255, 255]));
        // Dark background around the upper bubble (x=220..380, y=220..345)
        for y in 220..345 {
            for x in 220..380 {
                let in_upper = (245..335).contains(&x) && (235..335).contains(&y);
                let border = (242..338).contains(&x) && (232..338).contains(&y) && !in_upper;
                if border {
                    img.put_pixel(x, y, Rgb([20, 20, 20]));
                } else if !in_upper {
                    img.put_pixel(x, y, Rgb([140, 140, 140]));
                }
            }
        }
        // Dark horizontal panel border separating the two panels (y=345..355)
        for y in 345..355 {
            for x in 0..640 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        // Lower bubble shifted left (x=225..315, y=365..475) inside a white panel
        for y in 362..478 {
            for x in 222..318 {
                let in_lower = (225..315).contains(&x) && (365..475).contains(&y);
                if !in_lower {
                    img.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }
        // `bbox` spans both bubbles; its top-left and bottom-right corners sit outside
        // the bubbles (bottom-right is in the white lower panel!).
        let bbox = [225, 235, 335, 475];
        let (mw, mh) = (110u32, 240u32);
        let mut mask_img = GrayImage::new(mw, mh);
        for y in 20..80 {
            for x in 40..80 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        for y in 150..210 {
            for x in 15..55 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        // Stray exterior mask pixel in the white lower panel (must not discard the
        // two enclosed bubbles).
        mask_img.put_pixel(95, 200, image::Luma([255]));
        use base64::Engine as _;
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageLuma8(mask_img)
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        let mask = Mask {
            w: mw,
            h: mh,
            png: base64::engine::general_purpose::STANDARD.encode(&png_bytes),
        };
        let tr = trace_bubble_with_lines(
            &img,
            bbox,
            Some(&mask),
            &[[235, 250, 305, 450]],
            &TraceTuning::default(),
        );
        assert_eq!(
            tr.lobes.len(),
            2,
            "expected 2 lobes across panel border, got {tr:?}"
        );
        assert!(tr.lobes[0].outline[3] < tr.lobes[1].outline[1]);
    }

    #[test]
    fn wide_waist_offset_bubbles_split_when_single_rect_misses_a_line() {
        // Two horizontally offset white bubbles joined with no narrow waist (both ~90px
        // wide at the join), where the single inscribed rect only covers the upper lobe
        // and misses the lower line.
        let mut img = RgbImage::from_pixel(240, 260, Rgb([20, 20, 20]));
        for y in 20..130 {
            for x in 80..170 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        for y in 130..240 {
            for x in 40..130 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let bbox = [60, 35, 150, 225];
        let lines = [[110, 40, 140, 120], [42, 140, 72, 220]];
        let tr = trace_bubble_with_lines(&img, bbox, None, &lines, &TraceTuning::default());
        assert_eq!(
            tr.lobes.len(),
            2,
            "expected 2 lobes via line-gap split: {tr:?}"
        );
    }

    #[test]
    fn light_glow_with_off_white_median_treats_pure_white_as_passable() {
        use base64::Engine;
        // Dark background around a vertical oval bubble whose interior is mostly
        // off-white glow (~223) with pure-white (255) bands that must stay passable.
        let mut img = RgbImage::from_pixel(300, 460, Rgb([40, 40, 40]));
        let (cx, cy, rx, ry) = (150.0f32, 230.0f32, 95.0f32, 195.0f32);
        for y in 0..460u32 {
            for x in 0..300u32 {
                let dx = (x as f32 - cx) / rx;
                let dy = (y as f32 - cy) / ry;
                if dx * dx + dy * dy <= 1.0 {
                    // Majority off-white 223 so median is 223, with pure-white bands
                    // in the center (which exceed 223 + 26 = 249).
                    let v = if (135..165).contains(&x) || (160..220).contains(&y) {
                        255
                    } else {
                        223
                    };
                    img.put_pixel(x, y, Rgb([v, v, v]));
                }
            }
        }
        let bbox = [118, 50, 183, 412];
        let bw = (bbox[2] - bbox[0]) as u32;
        let bh = (bbox[3] - bbox[1]) as u32;
        let mut mask_img = GrayImage::new(bw, bh);
        // Mark a thin central strip so pure-white pixels dominate the interior
        // while the unmasked bbox samples stay mostly 223.
        for y in 20..(bh - 20) {
            for x in (bw / 2 - 6)..(bw / 2 + 6) {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        let mut png_bytes = Vec::new();
        mask_img
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .expect("encode mask png");
        let mask = Mask {
            w: bw,
            h: bh,
            png: base64::engine::general_purpose::STANDARD.encode(&png_bytes),
        };
        let tr = trace_bubble_with_lines(&img, bbox, Some(&mask), &[bbox], &TraceTuning::default());
        let rect = tr.rect.expect("expected traced rect for soft-glow bubble");
        assert!(
            rect_covers_box(rect, bbox),
            "expected rect {rect:?} to cover bbox {bbox:?}"
        );
    }

    #[test]
    fn degenerate_shrunk_pass2_sliver_is_rejected() {
        use base64::Engine;
        // Only a narrow 19px strip in the lower half of a 65x360 bbox is passable
        // while the surrounding area is dark, with a side pocket so filled area
        // exceeds `outside_min`. Pass 2 would produce a tiny shifted sliver without
        // `rect_covers_box`.
        let mut img = RgbImage::from_pixel(300, 460, Rgb([30, 30, 30]));
        let bbox = [118, 50, 183, 410];
        let bw = (bbox[2] - bbox[0]) as u32;
        let bh = (bbox[3] - bbox[1]) as u32;
        for y in 164..407u32 {
            for x in 140..159u32 {
                img.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        // Small upper/side pocket connected to the sliver so fill count > 1.3 * box_area
        // while still preventing a bbox-covering inscribed rect.
        for y in 300..420u32 {
            for x in 40..240u32 {
                img.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        let mut mask_img = GrayImage::new(bw, bh);
        for y in 114..357u32 {
            for x in 22..41u32 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        let mut png_bytes = Vec::new();
        mask_img
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .expect("encode mask png");
        let mask = Mask {
            w: bw,
            h: bh,
            png: base64::engine::general_purpose::STANDARD.encode(&png_bytes),
        };
        let tr = trace_bubble_with_lines(&img, bbox, Some(&mask), &[bbox], &TraceTuning::default());
        assert!(
            tr.rect.is_none(),
            "expected degenerate sliver to be rejected, got {:?}",
            tr.rect
        );
    }

    #[test]
    fn soft_glow_over_halftone_gets_horizontal_room() {
        use base64::Engine;
        // Tall vertical column inside an unenclosed soft white glow (median ~224) over
        // 4px halftone dots (`186..226`) and tapered foliage tips, with a white sky
        // corridor escaping past the right search boundary (as in real CTD-masked OCR)
        // while flanked by darker foliage (`150`) across most of its height.
        let mut img = RgbImage::from_pixel(600, 720, Rgb([150, 150, 150]));
        fill_rect(&mut img, [300, 300, 600, 360], 252);
        for y in 140..500u32 {
            let dy = (y as f32 - 320.0) / 180.0;
            let half_w = (76.0 * (1.0 - 0.25 * dy * dy)).max(0.0);
            for x in 180..420u32 {
                if (x as f32 - 300.0).abs() <= half_w {
                    let is_dot = (y % 2 == 0) && ((x + (y / 2) * 2) % 4 < 1);
                    let v = if is_dot { 186 } else { 226 };
                    img.put_pixel(x, y, Rgb([v, v, v]));
                }
            }
        }
        let bbox = [268, 140, 332, 500];
        let (bw, bh) = (64u32, 360u32);
        let mut mask_img = GrayImage::new(bw, bh);
        for y in 20..340u32 {
            for x in 20..44u32 {
                mask_img.put_pixel(x, y, image::Luma([255]));
            }
        }
        let mut png_bytes = Vec::new();
        mask_img
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .expect("encode mask png");
        let mask = Mask {
            w: bw,
            h: bh,
            png: base64::engine::general_purpose::STANDARD.encode(&png_bytes),
        };
        let tr = trace_bubble(&img, bbox, Some(&mask), &TraceTuning::default());
        assert_eq!(tr.rect, None, "leaked glow should fall back to room");
        let room = tr.room.expect("expected horizontal room across soft glow");
        assert!(contains(room, bbox), "room {room:?} must contain {bbox:?}");
        assert!(
            room[2] - room[0] >= 120 && room[2] - room[0] <= 155,
            "expected room width across glow (~120..155px), got {room:?}"
        );
    }
}
