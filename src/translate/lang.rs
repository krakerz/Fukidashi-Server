//! Language table shared by the translators and the render profile.

/// One language the server can translate to or from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lang {
    /// Code used in the API: `ja`, `zh` (Simplified), `zh-Hant`, `en`, ...
    pub code: &'static str,
    /// English name, also used in the chat prompt.
    pub label: &'static str,
    /// Target code of the PLaMo translate prompt.
    pub plamo_code: &'static str,
}

/// Source language meaning "let the engine detect it".
pub const AUTO: &str = "auto";

const fn lang(code: &'static str, label: &'static str, plamo_code: &'static str) -> Lang {
    Lang {
        code,
        label,
        plamo_code,
    }
}

static ALL: [Lang; 14] = [
    lang("ja", "Japanese", "ja"),
    lang("zh", "Chinese (Simplified)", "zh-hans"),
    lang("zh-Hant", "Chinese (Traditional)", "zh-hant"),
    lang("ko", "Korean", "ko"),
    lang("en", "English", "en"),
    lang("de", "German", "de"),
    lang("fr", "French", "fr"),
    lang("es", "Spanish", "es"),
    lang("it", "Italian", "it"),
    lang("pt", "Portuguese", "pt"),
    lang("ru", "Russian", "ru"),
    lang("id", "Indonesian", "id"),
    lang("vi", "Vietnamese", "vi"),
    lang("th", "Thai", "th"),
];

/// Every supported language, in display order.
pub fn all() -> &'static [Lang] {
    &ALL
}

/// Looks a language up by its API code (case-sensitive; `auto` is not in the table).
pub fn by_code(code: &str) -> Option<&'static Lang> {
    ALL.iter().find(|l| l.code == code)
}

/// Whether `code` may be used as a render target.
pub fn is_supported_target(code: &str) -> bool {
    by_code(code).is_some()
}

fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (c.is_alphabetic()
            && matches!(
                c,
                '\u{00C0}'..='\u{024F}'
                    | '\u{1E00}'..='\u{1EFF}'
                    | '\u{FF21}'..='\u{FF3A}'
                    | '\u{FF41}'..='\u{FF5A}'
            ))
}

fn is_kana(c: char) -> bool {
    c.is_alphabetic()
        && matches!(
            c,
            '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{FF66}'..='\u{FF9F}'
        )
}

fn is_han(c: char) -> bool {
    matches!(
        c,
        '\u{3005}'..='\u{3006}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2FA1F}'
    )
}

fn is_hangul(c: char) -> bool {
    matches!(
        c,
        '\u{1100}'..='\u{11FF}'
            | '\u{3130}'..='\u{318F}'
            | '\u{A960}'..='\u{A97F}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{D7B0}'..='\u{D7FF}'
    )
}

fn is_cyrillic(c: char) -> bool {
    c.is_alphabetic() && matches!(c, '\u{0400}'..='\u{04FF}' | '\u{0500}'..='\u{052F}')
}

/// Whether `text` is already written in `target_lang` based on its Unicode scripts.
///
/// Conservative: ignores digits, whitespace, and punctuation, and returns `false` when no
/// letters are present or when mixed/ambiguous scripts appear (such as Kanji-only text
/// for `ja`, any text for `zh`, or non-English Latin targets).
#[must_use]
pub fn is_already_target_lang(text: &str, target_lang: &str) -> bool {
    let mut latin = 0usize;
    let mut kana = 0usize;
    let mut han = 0usize;
    let mut hangul = 0usize;
    let mut cyrillic = 0usize;
    let mut other_alpha = 0usize;

    for c in text.chars() {
        if is_latin_letter(c) {
            latin += 1;
        } else if is_kana(c) {
            kana += 1;
        } else if is_han(c) {
            han += 1;
        } else if is_hangul(c) {
            hangul += 1;
        } else if is_cyrillic(c) {
            cyrillic += 1;
        } else if c.is_alphabetic() {
            other_alpha += 1;
        }
    }

    let base = target_lang.split(['-', '_']).next().unwrap_or(target_lang);

    if base.eq_ignore_ascii_case("en") {
        latin > 0 && kana == 0 && han == 0 && hangul == 0 && cyrillic == 0 && other_alpha == 0
    } else if base.eq_ignore_ascii_case("ja") {
        kana > 0 && hangul == 0 && cyrillic == 0 && latin == 0 && other_alpha == 0
    } else if base.eq_ignore_ascii_case("ko") {
        hangul > 0 && kana == 0 && han == 0 && cyrillic == 0 && latin == 0 && other_alpha == 0
    } else if base.eq_ignore_ascii_case("ru") {
        cyrillic > 0 && kana == 0 && han == 0 && hangul == 0 && latin == 0 && other_alpha == 0
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup() {
        assert_eq!(by_code("zh-Hant").map(|l| l.plamo_code), Some("zh-hant"));
        assert!(by_code(AUTO).is_none());
        assert!(!is_supported_target("xx"));
        assert!(is_supported_target("th"));
        assert_eq!(all().len(), 14);
    }

    #[test]
    fn already_target_lang_detection() {
        assert!(is_already_target_lang("OK", "en"));
        assert!(is_already_target_lang("STOP!", "en"));
        assert!(is_already_target_lang("Chapter 2", "en"));

        assert!(!is_already_target_lang("はい", "en"));
        assert!(!is_already_target_lang("ありがとう", "en"));
        assert!(!is_already_target_lang("東京", "en"));
        assert!(!is_already_target_lang("Aさん", "en"));
        assert!(!is_already_target_lang("123", "en"));
        assert!(!is_already_target_lang("...!? ", "en"));

        assert!(is_already_target_lang("こんにちは", "ja"));
        assert!(is_already_target_lang("東京です", "ja"));
        assert!(is_already_target_lang("時々です", "ja"));
        assert!(!is_already_target_lang("你好", "ja"));

        assert!(is_already_target_lang("안녕하세요", "ko"));
        assert!(!is_already_target_lang("Hello", "ko"));

        assert!(is_already_target_lang("Привет", "ru"));
        assert!(!is_already_target_lang("Hello", "ru"));

        assert!(!is_already_target_lang("你好", "zh"));
        assert!(!is_already_target_lang("OK", "de"));
    }
}
