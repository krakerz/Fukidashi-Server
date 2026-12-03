//! manga-ocr text post-processing (port of `manga_ocr.utils.post_process`).

/// Removes whitespace, normalises ellipses and widens ASCII to full width.
///
/// `jaconv.h2z(ascii=True, digit=True)` also widens half-width katakana; the
/// model does not emit those, so only the ASCII range is handled here.
pub fn post_process(text: &str) -> String {
    let compact: String = text.split_whitespace().collect();
    let compact = compact.replace('\u{2026}', "...");
    let mut out = String::with_capacity(compact.len());
    let mut chars = compact.chars();
    let mut pending = chars.next();
    while let Some(c) = pending {
        if !matches!(c, '・' | '.') {
            out.push(c);
            pending = chars.next();
            continue;
        }
        // A run of 2+ of `・`/`.` becomes the same number of dots.
        let mut run = 1;
        pending = chars.next();
        while matches!(pending, Some('・' | '.')) {
            run += 1;
            pending = chars.next();
        }
        if run >= 2 {
            out.extend(std::iter::repeat_n('.', run));
        } else {
            out.push(c);
        }
    }
    out.chars().map(widen).collect()
}

fn widen(c: char) -> char {
    match c {
        '!'..='~' => char::from_u32(c as u32 + 0xFEE0).unwrap_or(c),
        _ => c,
    }
}

#[cfg(test)]
mod tests {
    use super::post_process;

    #[test]
    fn strips_spaces_and_widens() {
        assert_eq!(post_process("あ い\nう"), "あいう");
        assert_eq!(post_process("A1!"), "Ａ１！");
    }

    #[test]
    fn normalises_dot_runs() {
        assert_eq!(post_process("暑・・・"), "暑．．．");
        assert_eq!(post_process("え…"), "え．．．");
        assert_eq!(post_process("あ・い"), "あ・い");
    }
}
