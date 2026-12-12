//! Several parts in one translated string: one per lobe of a joined speech bubble.
//!
//! The parts are translated together (so the context stays) with a marker between
//! them. The string is cached as the translator returned it; [`split_parts`] turns it
//! back into parts, and [`strip_marker`] gives clients a plain string.

/// Separates the parts of one region's text; translators are asked to keep it.
pub const PART_MARKER: char = '¶';

/// Marks a translator may turn the marker into.
const MARKER_VARIANTS: [&str; 2] = ["||", "｜"];

/// Share of the text length a sentence break may sit away from its target.
const SENTENCE_TOLERANCE: f32 = 0.20;
/// The same for a clause break, used when no sentence break is near.
const CLAUSE_TOLERANCE: f32 = 0.15;

/// Joins `parts` into one string for the translator: `"a ¶ b"`.
pub fn join_parts<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for part in parts {
        if !out.is_empty() {
            out.push(' ');
            out.push(PART_MARKER);
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

/// Splits `text` at every marker (and its mangled variants), trimming the pieces.
fn marker_pieces(text: &str) -> Vec<&str> {
    let mut pieces = vec![text];
    for marker in MARKER_VARIANTS
        .iter()
        .copied()
        .chain([PART_MARKER.encode_utf8(&mut [0; 4]) as &str])
    {
        pieces = pieces.into_iter().flat_map(|p| p.split(marker)).collect();
    }
    pieces.into_iter().map(str::trim).collect()
}

/// The text without markers: the pieces trimmed and joined by single spaces.
/// Text without a marker comes back unchanged.
pub fn strip_marker(text: &str) -> String {
    if !text.contains(PART_MARKER) && !MARKER_VARIANTS.iter().any(|m| text.contains(m)) {
        return text.to_owned();
    }
    marker_pieces(text)
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Splits `translated` into one piece per entry of `weights` (the source length of
/// each part, at least 2 entries). `None` means: draw it as one block.
///
/// With exactly the right number of markers the pieces are the text between them.
/// Otherwise the markers are dropped and the text is cut at the sentence break (else
/// clause break) nearest to the source-length ratio.
pub fn split_parts(translated: &str, weights: &[f32]) -> Option<Vec<String>> {
    if weights.len() < 2 || translated.trim().is_empty() {
        return None;
    }
    let pieces = marker_pieces(translated);
    if pieces.len() == weights.len() && pieces.iter().all(|p| !p.is_empty()) {
        return Some(pieces.into_iter().map(str::to_owned).collect());
    }
    split_by_breaks(&strip_marker(translated), weights)
}

fn split_by_breaks(text: &str, weights: &[f32]) -> Option<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len() as f32;
    let total: f32 = weights.iter().sum();
    let sentence = breaks(&chars, is_sentence_end);
    let clause = breaks(&chars, is_clause_end);

    let mut cuts = Vec::with_capacity(weights.len() - 1);
    let mut done = 0.0;
    for w in &weights[..weights.len() - 1] {
        done += w;
        let share = if total > 0.0 {
            done / total
        } else {
            (cuts.len() + 1) as f32 / weights.len() as f32
        };
        let target = share * len;
        let last = cuts.last().copied().unwrap_or(0);
        let nearest = |candidates: &[usize], tolerance: f32| {
            candidates
                .iter()
                .copied()
                .filter(|&c| c > last && (c as f32 - target).abs() <= tolerance * len)
                .min_by(|&a, &b| {
                    (a as f32 - target)
                        .abs()
                        .total_cmp(&(b as f32 - target).abs())
                })
        };
        let cut = nearest(&sentence, SENTENCE_TOLERANCE)
            .or_else(|| nearest(&clause, CLAUSE_TOLERANCE))?;
        cuts.push(cut);
    }

    let mut out = Vec::with_capacity(weights.len());
    let mut start = 0;
    for end in cuts.into_iter().chain([chars.len()]) {
        let piece: String = chars[start..end].iter().collect();
        let piece = piece.trim();
        if piece.is_empty() {
            return None;
        }
        out.push(piece.to_owned());
        start = end;
    }
    Some(out)
}

/// Char indices where a piece may end (the char after the break is the next piece's
/// start). A break is a terminator, optional closing quotes or brackets, then
/// whitespace; CJK terminators need no whitespace.
fn breaks(chars: &[char], is_end: fn(char) -> Break) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        let kind = is_end(c);
        if kind == Break::No {
            continue;
        }
        let mut end = i + 1;
        while chars.get(end).is_some_and(|&q| is_closer(q)) {
            end += 1;
        }
        let spaced = chars.get(end).is_some_and(|q| q.is_whitespace());
        if (spaced || kind == Break::Cjk) && end < chars.len() {
            out.push(end);
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Break {
    No,
    /// Needs whitespace after it.
    Spaced,
    /// Breaks without whitespace.
    Cjk,
}

fn is_sentence_end(c: char) -> Break {
    match c {
        '.' | '!' | '?' | '…' => Break::Spaced,
        '。' | '！' | '？' => Break::Cjk,
        _ => Break::No,
    }
}

fn is_clause_end(c: char) -> Break {
    match c {
        ',' | ';' | ':' | '—' | '–' => Break::Spaced,
        '、' | '，' | '；' | '：' => Break::Cjk,
        _ => Break::No,
    }
}

fn is_closer(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | '”' | '’' | ')' | ']' | '」' | '』' | '）' | '»'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn marker_round_trip() {
        let joined = join_parts(["Then Lord Allen...", "I will wait outside."]);
        assert_eq!(joined, "Then Lord Allen... ¶ I will wait outside.");
        assert_eq!(
            split_parts(&joined, &[10.0, 10.0]),
            Some(v(&["Then Lord Allen...", "I will wait outside."]))
        );
        let three = join_parts(["a", "b", "c"]);
        assert_eq!(split_parts(&three, &[1.0; 3]), Some(v(&["a", "b", "c"])));
    }

    #[test]
    fn marker_with_stray_spaces_and_variants() {
        assert_eq!(
            split_parts("one  ¶   two ", &[1.0, 1.0]),
            Some(v(&["one", "two"]))
        );
        assert_eq!(
            split_parts("one||two", &[1.0, 1.0]),
            Some(v(&["one", "two"]))
        );
        assert_eq!(
            split_parts("one ｜ two", &[1.0, 1.0]),
            Some(v(&["one", "two"]))
        );
    }

    #[test]
    fn lost_marker_splits_at_nearest_sentence_break() {
        let text = "Hello there my friend. I will wait for you outside.";
        assert_eq!(
            split_parts(text, &[5.0, 5.0]),
            Some(v(&[
                "Hello there my friend.",
                "I will wait for you outside."
            ]))
        );
    }

    #[test]
    fn skewed_weights_move_the_cut() {
        let text = "Hello. This is the middle part. And the very end.";
        let even = split_parts(text, &[1.0, 1.0]).expect("split");
        assert_eq!(even[0], "Hello. This is the middle part.");
        let short_first = split_parts(text, &[1.0, 3.0]).expect("split");
        assert_eq!(short_first[0], "Hello.");
    }

    #[test]
    fn only_a_comma_gives_a_clause_split() {
        assert_eq!(
            split_parts("Come with me, we are leaving now", &[1.0, 1.0]),
            Some(v(&["Come with me,", "we are leaving now"]))
        );
    }

    #[test]
    fn no_break_within_tolerance_is_no_split() {
        assert_eq!(
            split_parts("Just one long run of words here", &[1.0, 1.0]),
            None
        );
        // A break exists but far from the 50/50 target.
        assert_eq!(
            split_parts(
                "Hi. And then a very long rest of the sentence follows",
                &[1.0, 1.0]
            ),
            None
        );
        assert_eq!(split_parts("   ", &[1.0, 1.0]), None);
    }

    #[test]
    fn more_markers_than_parts_falls_back() {
        let text = "Hello there my friend. ¶ I will wait ¶ for you outside.";
        assert_eq!(
            split_parts(text, &[5.0, 5.0]),
            Some(v(&[
                "Hello there my friend.",
                "I will wait for you outside."
            ]))
        );
    }

    #[test]
    fn strip_marker_joins_with_single_spaces() {
        assert_eq!(strip_marker("a ¶ b"), "a b");
        assert_eq!(strip_marker("a||b"), "a b");
        assert_eq!(strip_marker("plain  text\nhere"), "plain  text\nhere");
    }
}
