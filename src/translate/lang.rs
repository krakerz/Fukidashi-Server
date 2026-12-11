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
}
