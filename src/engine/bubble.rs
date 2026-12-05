//! Speech-bubble interior detection for text layout sizing.
//!
//! `comic-text-detector` returns a tight box around the Japanese glyphs, which
//! can be a narrow vertical strip inside a wide oval bubble. When a client
//! lays out horizontal translated text inside that strip, auto-shrink makes the
//! text unnecessarily small. This module flood-fills uniform bubble interiors
//! around each text block and returns an inscribed rectangle with a small
//! border margin, or `None` for borderless / textured regions.

use image::{GrayImage, Rgb, RgbImage};

use super::mask::Mask;

/// Maximum per-channel RGB distance from the bubble's median background colour.
const COLOR_TOL: u8 = 26;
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
/// Margin kept inside the detected bubble outline so overlaid text does not clip.
const BORDER_INSET: u32 = 4;
/// Minimum inscribed area relative to `bbox` (allows inscribed rects inside
/// curved ovals/spiky balloons whose corners `bbox` sticks out of).
const MIN_AREA_RATIO: f32 = 0.40;

/// Finds an inscribed rectangle inside a uniform speech bubble around `bbox`,
/// or `None` when the region sits on textured art or an open borderless area.
pub fn detect_bubble(img: &RgbImage, bbox: [i32; 4], mask: Option<&Mask>) -> Option<[i32; 4]> {
    let (iw, ih) = (img.width(), img.height());
    if iw == 0 || ih == 0 {
        return None;
    }
    let l = (bbox[0].max(0) as u32).min(iw);
    let t = (bbox[1].max(0) as u32).min(ih);
    let r = (bbox[2].max(0) as u32).min(iw);
    let b = (bbox[3].max(0) as u32).min(ih);
    if r <= l || b <= t {
        return None;
    }
    let (bw, bh) = (r - l, b - t);

    let gray = mask.and_then(|m| m.to_gray().ok());
    let median = sample_bubble_bg(img, [l, t, r, b], gray.as_ref())?;

    // Search window around `bbox`: wide enough for vertical columns inside
    // wide oval bubbles, capped so borderless text cannot flood the whole page.
    let pad_x = (bw * 2).clamp(96, 260);
    let pad_y = (bh / 2 + 48).clamp(48, 160);
    let wl = l.saturating_sub(pad_x);
    let wt = t.saturating_sub(pad_y);
    let wr = (r + pad_x).min(iw);
    let wb = (b + pad_y).min(ih);
    let (ww, wh) = (wr - wl, wb - wt);

    let mut filled = vec![false; (ww * wh) as usize];
    let mut stack = Vec::with_capacity((bw * bh) as usize);

    // Seed from background pixels inside `bbox` and allow crossing masked text
    // strokes inside `bbox` so a vertical column does not split the bubble.
    for y in t..b {
        for x in l..r {
            let px = img.get_pixel(x, y);
            let is_text = gray
                .as_ref()
                .is_some_and(|g| mask_at(g, x - l, y - t, bw, bh));
            if is_text || within_tol(*px, median) {
                let idx = ((y - wt) * ww + (x - wl)) as usize;
                if !filled[idx] {
                    filled[idx] = true;
                    stack.push((x - wl, y - wt));
                }
            }
        }
    }
    if stack.is_empty() {
        return None;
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
            if filled[nidx] {
                continue;
            }
            let px = img.get_pixel(wl + nx, wt + ny);
            if within_tol(*px, median) {
                filled[nidx] = true;
                stack.push((nx, ny));
            }
        }
    }

    if leaked_to_perimeter(&filled, ww, wh, wl > 0, wt > 0, wr < iw, wb < ih) {
        return None;
    }

    let cx = (l + r) / 2 - wl;
    let cy = (t + b) / 2 - wt;
    let bl = l - wl;
    let br = r - wl;
    let runs = horizontal_runs(&filled, ww, wh, cx, bl, br);
    let best = best_inscribed_rect(&runs, cy, bw, bh)?;

    let out = [
        (wl + best[0]) as i32,
        (wt + best[1]) as i32,
        (wl + best[2]) as i32,
        (wt + best[3]) as i32,
    ];
    let out_area = ((out[2] - out[0]) as f32) * ((out[3] - out[1]) as f32);
    let box_area = (bw as f32) * (bh as f32);
    if out_area < box_area * MIN_AREA_RATIO {
        return None;
    }
    Some(out)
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

fn within_tol(px: Rgb<u8>, median: Rgb<u8>) -> bool {
    px[0].abs_diff(median[0]) <= COLOR_TOL
        && px[1].abs_diff(median[1]) <= COLOR_TOL
        && px[2].abs_diff(median[2]) <= COLOR_TOL
}

fn sample_bubble_bg(img: &RgbImage, bbox: [u32; 4], gray: Option<&GrayImage>) -> Option<Rgb<u8>> {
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
        .filter(|&((&r, &g), &b)| within_tol(Rgb([r, g, b]), median))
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
    check_left: bool,
    check_top: bool,
    check_right: bool,
    check_bottom: bool,
) -> bool {
    let mut total = 0usize;
    let mut hit = 0usize;
    if check_top {
        total += ww as usize;
        hit += (0..ww).filter(|&x| filled[x as usize]).count();
    }
    if check_bottom {
        total += ww as usize;
        let row = ((wh - 1) * ww) as usize;
        hit += (0..ww).filter(|&x| filled[row + x as usize]).count();
    }
    if check_left {
        total += wh as usize;
        hit += (0..wh).filter(|&y| filled[(y * ww) as usize]).count();
    }
    if check_right {
        total += wh as usize;
        hit += (0..wh)
            .filter(|&y| filled[(y * ww + ww - 1) as usize])
            .count();
    }
    total > 0 && (hit as f32) / (total as f32) > LEAK_PERIM_MAX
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

fn best_inscribed_rect(runs: &[Option<(u32, u32)>], cy: u32, bw: u32, bh: u32) -> Option<[u32; 4]> {
    let wh = runs.len() as u32;
    let min_w = bw.min(40);
    let min_h = (bh * 3 / 4).clamp(16, 48);
    let mut best_area = 0u32;
    let mut best: Option<[u32; 4]> = None;

    for y0 in 0..wh {
        let Some((mut rl, mut rr)) = runs[y0 as usize] else {
            continue;
        };
        for y1 in (y0 + 1)..=wh {
            let Some((cl, cr)) = runs[(y1 - 1) as usize] else {
                break;
            };
            rl = rl.max(cl);
            rr = rr.min(cr);
            if rr <= rl + 2 * BORDER_INSET {
                break;
            }
            // Keep the rectangle anchored over the text block's vertical centre.
            if y1 <= cy || y0 > cy {
                continue;
            }
            let iw = rr - rl - 2 * BORDER_INSET;
            let ih = (y1 - y0).saturating_sub(2 * BORDER_INSET);
            if iw < min_w || ih < min_h {
                continue;
            }
            let area = iw * ih;
            if area > best_area {
                best_area = area;
                best = Some([
                    rl + BORDER_INSET,
                    y0 + BORDER_INSET,
                    rr - BORDER_INSET,
                    y1 - BORDER_INSET,
                ]);
            }
        }
    }
    best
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
        let bubble = detect_bubble(&img, bbox, Some(&mask)).expect("bubble detected");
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
        assert_eq!(detect_bubble(&img, bbox, None), None);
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
        assert_eq!(detect_bubble(&img, bbox, None), None);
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
        assert_eq!(detect_bubble(&skin, bbox, None), None);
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
        let bubble = detect_bubble(&img, bbox, Some(&mask)).expect("narrow balloon detected");
        assert!(bubble[2] - bubble[0] >= 40, "got {bubble:?}");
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
        assert_eq!(detect_bubble(&img, bbox, None), None);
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
}
