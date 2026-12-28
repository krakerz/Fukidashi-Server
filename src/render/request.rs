//! The `render` object of `POST /v1/books`, and the server defaults it is merged with.

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use url::Url;

use super::{RenderProfile, RenderStyle, TranslatorSource, parse_hex_color};
use crate::config::{Config, TranslateFallback};
use crate::translate::lang::{self, AUTO};
use crate::translate::{
    BackendKind, Glossary, PromptStyle, Secret, Translator, TranslatorHealth, TranslatorSpec,
};

/// Most glossary entries a profile may carry.
const MAX_GLOSSARY: usize = 500;
/// Longest glossary term, in characters.
const MAX_GLOSSARY_TERM: usize = 200;

/// Server-side translation defaults (config keys `translate_*`, `openai_*`).
#[derive(Debug, Clone)]
pub struct TranslateDefaults {
    pub backend: BackendKind,
    pub target: String,
    pub openai_base_url: String,
    pub openai_model: String,
    pub openai_prompt_style: Option<PromptStyle>,
    pub openai_api_key: Option<Secret>,
    /// Idle unload TTL in seconds sent to OpenAI-compatible servers (0 = omit).
    pub translate_ttl: u64,
    /// Fallback translators tried in ascending priority order when the primary fails.
    pub fallbacks: Vec<TranslateFallback>,
    /// Consecutive failures before marking a translator down for cooldown.
    pub translate_fail_threshold: u32,
    /// Minutes to skip a down translator before retrying it (0 = disabled).
    pub translate_cooldown_minutes: u64,
    /// Shared per-API circuit breaker state across requests built from these defaults.
    pub health: Arc<TranslatorHealth>,
    /// Whether a client may bring its own translator (and key).
    pub allow_client_translator: bool,
}

impl TranslateDefaults {
    pub fn from_config(config: &Config) -> Self {
        Self {
            backend: config.translate_backend,
            target: config.translate_target.clone(),
            openai_base_url: config.openai_base_url.clone(),
            openai_model: config.openai_model.clone(),
            openai_prompt_style: config.openai_prompt_style,
            openai_api_key: config.openai_api_key.clone(),
            translate_ttl: config.translate_ttl,
            fallbacks: config.translate_fallbacks.clone(),
            translate_fail_threshold: config.translate_fail_threshold,
            translate_cooldown_minutes: config.translate_cooldown_minutes,
            health: Arc::new(TranslatorHealth::new()),
            allow_client_translator: config.allow_client_translator,
        }
    }
}

/// Body field `render`; every part is optional and falls back to the server defaults.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderRequest {
    source_lang: Option<String>,
    target_lang: Option<String>,
    translator: Option<TranslatorRequest>,
    style: Option<StyleRequest>,
    skip_outside_bubbles: Option<bool>,
    use_context: Option<bool>,
    glossary: Option<Vec<(String, String)>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TranslatorRequest {
    kind: Option<BackendKind>,
    base_url: Option<String>,
    model: Option<String>,
    prompt_style: Option<PromptStyle>,
    json_mode: Option<bool>,
    disable_thinking: Option<bool>,
    unload_other_models: Option<bool>,
    timeout_s: Option<u64>,
    api_key: Option<Secret>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StyleRequest {
    font: Option<String>,
    text_color: Option<String>,
    stroke_color: Option<String>,
    stroke_width: Option<f32>,
    art_text_color: Option<String>,
    art_font_scale: Option<f32>,
    font_scale: Option<f32>,
    min_size_px: Option<u32>,
    max_size_px: Option<u32>,
    line_spacing: Option<f32>,
    uppercase: Option<bool>,
}

impl StyleRequest {
    fn apply(self, style: &mut RenderStyle) -> Result<(), String> {
        let colour = |v: &str| parse_hex_color(v).map_err(|e| e.to_string());
        if let Some(v) = self.font {
            style.font = v;
        }
        if let Some(v) = &self.text_color {
            style.text_color = Some(colour(v)?);
        }
        if let Some(v) = &self.stroke_color {
            style.stroke_color = colour(v)?;
        }
        if let Some(v) = &self.art_text_color {
            style.art_text_color = Some(colour(v)?);
        }
        if let Some(v) = self.stroke_width {
            style.stroke_width = v;
        }
        if let Some(v) = self.art_font_scale {
            style.art_font_scale = Some(v);
        }
        if let Some(v) = self.font_scale {
            style.font_scale = v;
        }
        style.min_size_px = self.min_size_px.or(style.min_size_px);
        style.max_size_px = self.max_size_px.or(style.max_size_px);
        if let Some(v) = self.line_spacing {
            style.line_spacing = v;
        }
        if let Some(v) = self.uppercase {
            style.uppercase = v;
        }
        style.validate().map_err(|e| e.to_string())
    }
}

/// An OpenAI-compatible spec; the base URL must be http(s).
fn openai_spec(
    base_url: &str,
    model: String,
    key: Option<Secret>,
) -> Result<TranslatorSpec, String> {
    let base_url = base_url.trim();
    if base_url.is_empty() {
        return Err("translator.base_url is required for the openai backend".into());
    }
    let parsed = Url::parse(base_url).map_err(|e| format!("translator.base_url: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
        return Err("translator.base_url must be an http(s) URL".into());
    }
    let mut spec = TranslatorSpec::openai(base_url, model);
    spec.api_key = key.filter(|k| !k.is_empty());
    Ok(spec)
}

impl RenderRequest {
    /// Merges the request with the server defaults into a profile.
    ///
    /// A client translator is used only when `allow_client_translator` is set. A client that
    /// names its own `base_url` never gets the server's API key sent there.
    ///
    /// # Errors
    /// A message for the client: unknown language, font or colour, a number out of range, a
    /// bad translator URL.
    pub fn build(
        self,
        defaults: &TranslateDefaults,
        client: &reqwest::Client,
    ) -> Result<RenderProfile, String> {
        let source_lang = self.source_lang.unwrap_or_else(|| AUTO.to_owned());
        if source_lang != AUTO && lang::by_code(&source_lang).is_none() {
            return Err(format!("source_lang: unsupported language {source_lang:?}"));
        }
        let target_lang = self.target_lang.unwrap_or_else(|| defaults.target.clone());
        if !lang::is_supported_target(&target_lang) {
            return Err(format!("target_lang: unsupported language {target_lang:?}"));
        }
        let mut style = RenderStyle::default();
        if let Some(s) = self.style {
            s.apply(&mut style)?;
        } else {
            style.validate().map_err(|e| e.to_string())?;
        }
        let glossary: Glossary = self.glossary.unwrap_or_default();
        if glossary.len() > MAX_GLOSSARY
            || glossary.iter().any(|(a, b)| {
                a.chars().count() > MAX_GLOSSARY_TERM || b.chars().count() > MAX_GLOSSARY_TERM
            })
        {
            return Err(format!(
                "glossary: at most {MAX_GLOSSARY} entries of {MAX_GLOSSARY_TERM} characters"
            ));
        }
        let (translator, translator_source) =
            match self.translator.filter(|_| defaults.allow_client_translator) {
                Some(t) => (
                    Translator::new(client_spec(t, defaults)?, client.clone()),
                    TranslatorSource::Client,
                ),
                None => (
                    Translator::with_fallbacks(
                        server_spec(defaults)?,
                        fallback_specs(&defaults.fallbacks),
                        client.clone(),
                        Arc::clone(&defaults.health),
                        defaults.translate_fail_threshold,
                        Duration::from_secs(defaults.translate_cooldown_minutes.saturating_mul(60)),
                    ),
                    TranslatorSource::Server,
                ),
            };
        Ok(RenderProfile {
            source_lang,
            target_lang,
            translator: Arc::new(translator),
            translator_source,
            style,
            skip_outside_bubbles: self.skip_outside_bubbles.unwrap_or(false),
            use_context: self.use_context.unwrap_or(true),
            glossary,
            // Settings::render_profile applies the live `split_bubbles` setting.
            split_parts: true,
        })
    }
}

fn fallback_specs(fallbacks: &[TranslateFallback]) -> Vec<TranslatorSpec> {
    let mut ordered: Vec<(u32, usize, &TranslateFallback)> = fallbacks
        .iter()
        .enumerate()
        .map(|(idx, fb)| (fb.priority, idx, fb))
        .collect();
    ordered.sort_by_key(|(priority, idx, _)| (*priority, *idx));

    let mut specs = Vec::with_capacity(ordered.len());
    for (_, _, fb) in ordered {
        let spec = match fb.backend {
            BackendKind::Openai => match openai_spec(
                &fb.openai_base_url,
                fb.openai_model.clone(),
                fb.openai_api_key.clone(),
            ) {
                Ok(mut spec) => {
                    if let Some(style) = fb.openai_prompt_style {
                        spec.prompt_style = style;
                    }
                    spec.ttl = (fb.translate_ttl > 0).then_some(fb.translate_ttl);
                    spec
                }
                Err(error) => {
                    tracing::warn!(id = %fb.id, %error, "skipping invalid openai fallback");
                    continue;
                }
            },
            kind => TranslatorSpec::new(kind),
        };
        specs.push(spec);
    }
    specs
}

fn server_spec(d: &TranslateDefaults) -> Result<TranslatorSpec, String> {
    match d.backend {
        BackendKind::Openai => {
            let mut spec = openai_spec(
                &d.openai_base_url,
                d.openai_model.clone(),
                d.openai_api_key.clone(),
            )
            .map_err(|_| {
                "the server has no openai translator configured (openai_base_url)".to_owned()
            })?;
            if let Some(style) = d.openai_prompt_style {
                spec.prompt_style = style;
            }
            spec.ttl = (d.translate_ttl > 0).then_some(d.translate_ttl);
            Ok(spec)
        }
        kind => Ok(TranslatorSpec::new(kind)),
    }
}

fn client_spec(t: TranslatorRequest, d: &TranslateDefaults) -> Result<TranslatorSpec, String> {
    let kind = t.kind.unwrap_or(d.backend);
    let mut spec = if kind == BackendKind::Openai {
        match t.base_url {
            // The client's own endpoint: only the client's key may go there.
            Some(url) => openai_spec(&url, t.model.unwrap_or_default(), t.api_key)?,
            None => {
                let mut spec = openai_spec(
                    &d.openai_base_url,
                    t.model.unwrap_or_else(|| d.openai_model.clone()),
                    t.api_key.or_else(|| d.openai_api_key.clone()),
                )?;
                if let Some(style) = d.openai_prompt_style {
                    spec.prompt_style = style;
                }
                spec
            }
        }
    } else {
        TranslatorSpec::new(kind)
    };
    if let Some(v) = t.prompt_style {
        spec.prompt_style = v;
    }
    spec.json_mode = t.json_mode.unwrap_or(spec.json_mode);
    spec.disable_thinking = t.disable_thinking.unwrap_or(spec.disable_thinking);
    spec.unload_other_models = t.unload_other_models.unwrap_or(spec.unload_other_models);
    if let Some(secs) = t.timeout_s {
        spec.timeout = Duration::from_secs(secs);
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn defaults() -> TranslateDefaults {
        TranslateDefaults::from_config(&Config::default())
    }

    fn request(v: serde_json::Value) -> RenderRequest {
        serde_json::from_value(v).expect("valid request")
    }

    fn build(v: serde_json::Value, d: &TranslateDefaults) -> Result<RenderProfile, String> {
        request(v).build(d, &reqwest::Client::new())
    }

    #[test]
    fn empty_request_takes_the_server_defaults() {
        let p = build(json!({}), &defaults()).unwrap();
        assert_eq!(
            (p.target_lang.as_str(), p.source_lang.as_str()),
            ("en", "auto")
        );
        assert_eq!(p.translator_source, TranslatorSource::Server);
        assert_eq!(p.translator.kind(), BackendKind::GoogleWeb);
        assert!(p.use_context && !p.skip_outside_bubbles);
        assert_eq!(p.style, RenderStyle::default());
    }

    #[test]
    fn unknown_fields_are_rejected() {
        assert!(serde_json::from_value::<RenderRequest>(json!({ "targt_lang": "en" })).is_err());
        assert!(
            serde_json::from_value::<RenderRequest>(json!({ "style": { "colour": "#000000" } }))
                .is_err()
        );
    }

    #[test]
    fn bad_values_are_named() {
        let d = defaults();
        let err = build(json!({ "style": { "font": "papyrus" } }), &d).unwrap_err();
        assert!(err.contains("comic-neue-bold"), "{err}");
        assert!(build(json!({ "style": { "text_color": "red" } }), &d).is_err());
        assert!(build(json!({ "style": { "font_scale": 9.0 } }), &d).is_err());
        assert!(build(json!({ "target_lang": "xx" }), &d).is_err());
        assert!(build(json!({ "source_lang": "xx" }), &d).is_err());
        assert!(
            build(json!({ "translator": { "kind": "openai" } }), &d).is_err(),
            "openai needs a base_url"
        );
    }

    #[test]
    fn client_translator_and_style_are_applied() {
        let p = build(
            json!({
                "target_lang": "de",
                "translator": { "kind": "openai", "base_url": "http://10.0.0.2:1234/v1",
                                "model": "plamo-2-translate", "api_key": "sk-client" },
                "style": { "text_color": "#112233", "art_font_scale": 1.5, "uppercase": false },
                "glossary": [["先輩", "senpai"]]
            }),
            &defaults(),
        )
        .unwrap();
        assert_eq!(p.translator_source, TranslatorSource::Client);
        assert!(
            p.translator
                .engine_key()
                .starts_with("openai|http://10.0.0.2:1234|plamo-2-translate|plamo")
        );
        assert_eq!(p.style.text_color, Some([0x11, 0x22, 0x33]));
        assert_eq!(p.style.art_font_scale, Some(1.5));
        assert!(!p.style.uppercase);
        assert_eq!(p.glossary.len(), 1);
    }

    #[test]
    fn client_translator_is_ignored_when_disallowed() {
        let mut d = defaults();
        d.allow_client_translator = false;
        let p = build(
            json!({ "translator": { "kind": "openai", "base_url": "http://evil.test" } }),
            &d,
        )
        .unwrap();
        assert_eq!(p.translator_source, TranslatorSource::Server);
        assert_eq!(p.translator.kind(), BackendKind::GoogleWeb);
    }

    #[test]
    fn server_key_never_goes_to_a_client_endpoint() {
        let mut d = defaults();
        d.openai_base_url = "http://server.lan:1234".into();
        d.openai_api_key = Some(Secret::new("sk-server"));
        let own = client_spec(
            serde_json::from_value(json!({ "kind": "openai", "base_url": "http://other.test" }))
                .unwrap(),
            &d,
        )
        .unwrap();
        assert!(own.api_key.is_none());
        let shared = client_spec(
            serde_json::from_value(json!({ "kind": "openai" })).unwrap(),
            &d,
        )
        .unwrap();
        assert_eq!(shared.api_key, Some(Secret::new("sk-server")));
        assert_eq!(shared.base_url, "http://server.lan:1234");
    }

    #[test]
    fn fallback_specs_sort_by_priority_then_original_order() {
        let fallbacks = vec![
            TranslateFallback {
                id: "high-num".into(),
                priority: 20,
                backend: BackendKind::BingWeb,
                openai_base_url: String::new(),
                openai_model: String::new(),
                openai_prompt_style: None,
                openai_api_key: None,
                translate_ttl: 0,
            },
            TranslateFallback {
                id: "low-a".into(),
                priority: 5,
                backend: BackendKind::DeeplWeb,
                openai_base_url: String::new(),
                openai_model: String::new(),
                openai_prompt_style: None,
                openai_api_key: None,
                translate_ttl: 0,
            },
            TranslateFallback {
                id: "low-b".into(),
                priority: 5,
                backend: BackendKind::Openai,
                openai_base_url: "http://127.0.0.1:9999/v1".into(),
                openai_model: "m".into(),
                openai_prompt_style: Some(PromptStyle::Index),
                openai_api_key: Some(Secret::new("sk-fb")),
                translate_ttl: 60,
            },
        ];
        let specs = fallback_specs(&fallbacks);
        assert_eq!(specs.len(), 3);
        assert_eq!(specs[0].kind, BackendKind::DeeplWeb);
        assert_eq!(specs[1].kind, BackendKind::Openai);
        assert_eq!(specs[1].prompt_style, PromptStyle::Index);
        assert_eq!(specs[1].ttl, Some(60));
        assert_eq!(specs[2].kind, BackendKind::BingWeb);
    }
}
