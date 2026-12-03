//! Reading order, line assignment and orientation of detected blocks.

use super::detector::Detection;
use super::geom::{BBox, center};

/// Reading-order rows: page height divided by this.
const ORDER_ROWS: f32 = 6.0;
/// A block without detected lines is vertical when taller than this times its width.
const VERTICAL_ASPECT: f32 = 1.2;

/// Block indices in reading order: rows of `ORDER_ROWS` bands top to bottom,
/// right to left inside a row (manga).
pub fn reading_order(det: &Detection, page_h: f32) -> Vec<usize> {
    let band = page_h / ORDER_ROWS;
    let mut idx: Vec<usize> = (0..det.blocks.len()).collect();
    idx.sort_by(|&a, &b| {
        let (ba, bb) = (&det.blocks[a].bbox, &det.blocks[b].bbox);
        let (ra, rb) = ((ba[1] / band).floor(), (bb[1] / band).floor());
        ra.total_cmp(&rb).then(bb[2].total_cmp(&ba[2]))
    });
    idx
}

/// Text lines whose centre lies inside `block`.
pub fn lines_in(det: &Detection, block: &BBox) -> Vec<BBox> {
    det.lines
        .iter()
        .filter(|l| {
            let (cx, cy) = center(l);
            cx >= block[0] && cx <= block[2] && cy >= block[1] && cy <= block[3]
        })
        .copied()
        .collect()
}

/// Vertical when most lines are taller than wide (block shape if no lines).
pub fn is_vertical(block: &BBox, lines: &[BBox]) -> bool {
    if lines.is_empty() {
        return (block[3] - block[1]) > VERTICAL_ASPECT * (block[2] - block[0]);
    }
    let tall = lines
        .iter()
        .filter(|l| (l[3] - l[1]) > (l[2] - l[0]))
        .count();
    tall * 2 > lines.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::geom::Cand;

    fn det(blocks: &[BBox]) -> Detection {
        Detection {
            blocks: blocks
                .iter()
                .map(|&bbox| Cand { bbox, conf: 0.9 })
                .collect(),
            lines: Vec::new(),
            seg: None,
        }
    }

    #[test]
    fn right_to_left_then_top_to_bottom() {
        // page height 600 -> band 100: two blocks in the first band, one below.
        let d = det(&[
            [10.0, 10.0, 50.0, 60.0],
            [200.0, 20.0, 260.0, 80.0],
            [100.0, 300.0, 150.0, 350.0],
        ]);
        assert_eq!(reading_order(&d, 600.0), vec![1, 0, 2]);
    }

    #[test]
    fn orientation_from_lines_or_shape() {
        let block = [0.0, 0.0, 40.0, 100.0];
        assert!(is_vertical(&block, &[]));
        assert!(!is_vertical(&[0.0, 0.0, 100.0, 40.0], &[]));
        let wide = [[0.0, 0.0, 30.0, 10.0], [0.0, 12.0, 30.0, 22.0]];
        assert!(!is_vertical(&block, &wide));
        let tall = [[0.0, 0.0, 10.0, 30.0]];
        assert!(is_vertical(&[0.0, 0.0, 100.0, 40.0], &tall));
    }
}
