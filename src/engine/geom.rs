//! Box geometry shared by the detector: NMS and connected components.

/// Axis-aligned box as `[left, top, right, bottom]` in pixels.
pub type BBox = [f32; 4];

pub fn area(b: &BBox) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

pub fn iou(a: &BBox, b: &BBox) -> f32 {
    let inter = area(&[
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    let union = area(a) + area(b) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

pub fn center(b: &BBox) -> (f32, f32) {
    ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
}

/// A scored candidate box.
#[derive(Debug, Clone, Copy)]
pub struct Cand {
    pub bbox: BBox,
    pub conf: f32,
}

/// Greedy class-agnostic non-maximum suppression, highest confidence first.
pub fn nms(mut cands: Vec<Cand>, iou_thr: f32) -> Vec<Cand> {
    cands.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut keep: Vec<Cand> = Vec::new();
    for c in cands {
        if keep.iter().all(|k| iou(&k.bbox, &c.bbox) <= iou_thr) {
            keep.push(c);
        }
    }
    keep
}

/// Drops every block that lies mostly inside a larger block.
///
/// A block goes when `intersection / own area >= contain_thr` against a kept
/// block of larger area; its lines are then read as part of the larger one.
/// Plain overlap between neighbours stays below the threshold and is kept.
pub fn drop_contained(cands: Vec<Cand>, contain_thr: f32) -> Vec<Cand> {
    let mut by_area = cands;
    by_area.sort_by(|a, b| area(&b.bbox).total_cmp(&area(&a.bbox)));
    let mut keep: Vec<Cand> = Vec::new();
    for c in by_area {
        let own = area(&c.bbox);
        let contained = keep.iter().any(|k| {
            let inter = area(&[
                k.bbox[0].max(c.bbox[0]),
                k.bbox[1].max(c.bbox[1]),
                k.bbox[2].min(c.bbox[2]),
                k.bbox[3].min(c.bbox[3]),
            ]);
            own > 0.0 && area(&k.bbox) > own && inter / own >= contain_thr
        });
        if !contained {
            keep.push(c);
        }
    }
    keep
}

/// One 4-connected component of a binary map.
#[derive(Debug, Clone)]
pub struct Component {
    /// Pixel bounds `[l, t, r, b]`, right/bottom exclusive.
    pub bounds: [usize; 4],
    pub pixels: usize,
    /// Sum of the map values over the component (for mean score).
    pub score_sum: f32,
}

/// Connected components of `map > thr` over the top-left `w`x`h` window of a
/// row-major map with row stride `stride`.
pub fn components(map: &[f32], stride: usize, w: usize, h: usize, thr: f32) -> Vec<Component> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for y0 in 0..h {
        for x0 in 0..w {
            if seen[y0 * w + x0] || map[y0 * stride + x0] <= thr {
                continue;
            }
            let mut comp = Component {
                bounds: [x0, y0, x0 + 1, y0 + 1],
                pixels: 0,
                score_sum: 0.0,
            };
            seen[y0 * w + x0] = true;
            stack.push((x0, y0));
            while let Some((x, y)) = stack.pop() {
                comp.pixels += 1;
                comp.score_sum += map[y * stride + x];
                comp.bounds[0] = comp.bounds[0].min(x);
                comp.bounds[1] = comp.bounds[1].min(y);
                comp.bounds[2] = comp.bounds[2].max(x + 1);
                comp.bounds[3] = comp.bounds[3].max(y + 1);
                let neighbours = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                for (nx, ny) in neighbours {
                    if nx < w && ny < h && !seen[ny * w + nx] && map[ny * stride + nx] > thr {
                        seen[ny * w + nx] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            out.push(comp);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(bbox: BBox, conf: f32) -> Cand {
        Cand { bbox, conf }
    }

    #[test]
    fn contained_block_is_dropped_even_with_higher_confidence() {
        let outer = cand([949.0, 652.0, 1189.0, 1016.0], 0.5);
        let inner = cand([1111.0, 658.0, 1181.0, 842.0], 0.9);
        let kept = drop_contained(vec![inner, outer], 0.8);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].bbox, outer.bbox);
    }

    #[test]
    fn adjacent_blocks_are_kept() {
        let a = cand([0.0, 0.0, 100.0, 200.0], 0.9);
        let b = cand([100.0, 0.0, 200.0, 200.0], 0.8);
        assert_eq!(drop_contained(vec![a, b], 0.8).len(), 2);
    }

    #[test]
    fn slightly_overlapping_blocks_are_kept() {
        let a = cand([0.0, 0.0, 100.0, 200.0], 0.9);
        let b = cand([70.0, 0.0, 170.0, 200.0], 0.8);
        assert_eq!(drop_contained(vec![a, b], 0.8).len(), 2);
    }
}
