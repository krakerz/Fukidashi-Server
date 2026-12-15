//! Translation backends: free public web endpoints (Google, Bing, DeepL) and
//! OpenAI-compatible servers, ported from the BunkoRead app.

use std::collections::BTreeMap;
use std::error::Error as _;
use std::fmt;
use std::time::Duration;

use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};

pub mod lang;
mod openai;
pub mod parts;
pub mod prompt;
mod web;

pub use openai::OpenaiTranslator;
pub use web::WebTranslator;

/// Bump when the output for the same input changes (part of every cache key).
pub const TRANSLATE_VERSION: u32 = 2;
/// Version of the prompt texts; part of the engine key.
pub const PROMPT_VERSION: u32 = 3;

/// Shortest and longest per-request timeout a spec may carry.
const MIN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);
/// Longest body excerpt put into an error message.
const SNIPPET_CHARS: usize = 200;

/// The HTTP client of the translators and font downloads: bounded connect time, a User-Agent.
///
/// # Errors
/// The TLS backend could not be set up.
pub fn http_client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .user_agent(concat!("fukidashi-server/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// One text to translate; `id` is the region id the answer is keyed by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub id: usize,
    pub text: String,
}

/// `(source term, target term)` pairs the model should always use.
pub type Glossary = Vec<(String, String)>;

/// Everything one [`Translator::translate`] call needs.
#[derive(Debug, Clone, Copy)]
pub struct TranslateRequest<'a> {
    pub segments: &'a [Segment],
    /// Source language code or `auto`.
    pub src: &'a str,
    pub tgt: &'a str,
    /// Text of the previous page, for backends that can use it.
    pub context: Option<&'a str>,
    pub glossary: &'a [(String, String)],
}

/// Why a translation failed. Messages never contain keys or request headers.
#[derive(Debug, thiserror::Error)]
pub enum TranslateError {
    #[error("{0}")]
    Unreachable(String),
    #[error("request timed out")]
    Timeout,
    #[error("{0}")]
    BadResponse(String),
    #[error("rate limited (http 429)")]
    RateLimited,
    #[error("unsupported language pair {src}→{tgt}")]
    UnsupportedPair { src: String, tgt: String },
    #[error("unauthorized: check api key")]
    Unauthorized,
}

impl TranslateError {
    /// Maps a transport-level failure (no HTTP status).
    pub fn from_reqwest(e: &reqwest::Error) -> Self {
        if e.is_timeout() {
            return Self::Timeout;
        }
        // The URL can carry the text being translated; leave it out.
        let mut msg = e.to_string();
        if let Some(i) = msg.find(" for url (") {
            msg.truncate(i);
        }
        let mut src = e.source();
        while let Some(s) = src {
            msg.push_str(": ");
            msg.push_str(&s.to_string());
            src = s.source();
        }
        if e.is_connect() {
            Self::Unreachable(format!("could not reach the server ({msg})"))
        } else {
            Self::Unreachable(msg)
        }
    }

    /// Maps a non-2xx answer; `body` is shortened to a snippet.
    pub fn from_status(code: u16, body: &str) -> Self {
        match code {
            429 => Self::RateLimited,
            401 => Self::Unauthorized,
            403 => Self::BadResponse("forbidden (http 403): check api key".into()),
            _ => Self::BadResponse(format!("http {code}: {}", snippet(body))),
        }
    }

    /// Timeouts, connection errors, 429 and 5xx; other 4xx never improve on retry.
    pub fn is_retryable_reqwest(e: &reqwest::Error) -> bool {
        e.is_timeout() || e.is_connect()
    }

    /// 429 and 5xx.
    pub fn is_retryable_status(code: u16) -> bool {
        code == 429 || code >= 500
    }
}

fn snippet(body: &str) -> String {
    if body.chars().count() > SNIPPET_CHARS {
        let cut: String = body.chars().take(SNIPPET_CHARS).collect();
        format!("{cut}…")
    } else {
        body.to_owned()
    }
}

/// A failed HTTP exchange, before it is turned into a [`TranslateError`].
#[derive(Debug)]
pub(crate) enum HttpError {
    Transport(reqwest::Error),
    Status { code: u16, body: String },
    Failure(TranslateError),
}

impl HttpError {
    pub(crate) fn status(&self) -> Option<u16> {
        match self {
            Self::Status { code, .. } => Some(*code),
            _ => None,
        }
    }

    pub(crate) fn is_retryable(&self) -> bool {
        match self {
            Self::Transport(e) => TranslateError::is_retryable_reqwest(e),
            Self::Status { code, .. } => TranslateError::is_retryable_status(*code),
            Self::Failure(_) => false,
        }
    }

    pub(crate) fn into_failure(self) -> TranslateError {
        match self {
            Self::Transport(e) => TranslateError::from_reqwest(&e),
            Self::Status { code, body } => TranslateError::from_status(code, &body),
            Self::Failure(f) => f,
        }
    }
}

impl From<TranslateError> for HttpError {
    fn from(f: TranslateError) -> Self {
        Self::Failure(f)
    }
}

/// A successful (2xx) answer.
pub(crate) struct Reply {
    pub body: String,
    pub headers: HeaderMap,
}

/// Sends `req` and reads the body as text; non-2xx becomes [`HttpError::Status`].
pub(crate) async fn send(req: reqwest::RequestBuilder) -> Result<Reply, HttpError> {
    let resp = req.send().await.map_err(HttpError::Transport)?;
    let code = resp.status();
    let headers = resp.headers().clone();
    let body = resp.text().await.map_err(HttpError::Transport)?;
    if code.is_success() {
        Ok(Reply { body, headers })
    } else {
        Err(HttpError::Status {
            code: code.as_u16(),
            body,
        })
    }
}

/// A secret string whose `Debug` and `Display` never show it.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The secret itself; only for building the `Authorization` header.
    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("***")
    }
}

impl fmt::Display for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("***")
    }
}

/// Which translation service a spec talks to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    GoogleWeb,
    BingWeb,
    DeeplWeb,
    Openai,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GoogleWeb => "google_web",
            Self::BingWeb => "bing_web",
            Self::DeeplWeb => "deepl_web",
            Self::Openai => "openai",
        }
    }
}

/// How the OpenAI-compatible backend phrases its request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptStyle {
    /// PLaMo translate model on `/v1/completions`.
    Plamo,
    /// Chat model answering numbered `[id] text` lines on `/v1/chat/completions`.
    Index,
    /// Gemma / TranslateGemma model on `/v1/chat/completions`.
    Gemma,
    /// Generic chat model answering JSON on `/v1/chat/completions`.
    #[serde(alias = "generic")]
    ChatJson,
}

impl PromptStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plamo => "plamo",
            Self::Index => "index",
            Self::Gemma => "gemma",
            Self::ChatJson => "chat_json",
        }
    }

    /// Parses a config/UI value (`"auto"` or empty -> `None`).
    ///
    /// # Errors
    /// Unrecognised prompt style name.
    pub fn parse_opt(value: &str) -> anyhow::Result<Option<Self>> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(None),
            "plamo" => Ok(Some(Self::Plamo)),
            "index" => Ok(Some(Self::Index)),
            "gemma" | "translategemma" => Ok(Some(Self::Gemma)),
            "generic" | "chat_json" => Ok(Some(Self::ChatJson)),
            other => anyhow::bail!(
                "unknown openai_prompt_style `{other}` (expected auto, plamo, index, gemma, or generic)"
            ),
        }
    }

    /// Picks a prompt style from the model name: PLaMo -> `Plamo`, Gemma -> `Gemma`, else `ChatJson`.
    pub fn suggest(model: &str) -> Self {
        let lower = model.to_lowercase();
        if lower.contains("plamo") {
            Self::Plamo
        } else if lower.contains("gemma") {
            Self::Gemma
        } else {
            Self::ChatJson
        }
    }
}

/// Users paste either the server root or its `/v1` root; both become the root.
pub fn normalize_base_url(value: &str) -> String {
    let mut v = value.trim().trim_end_matches('/');
    if let Some(rest) = v.strip_suffix("/v1") {
        v = rest;
    }
    v.trim_end_matches('/').to_owned()
}

/// Settings of one translator (the app's "translation profile").
#[derive(Debug, Clone)]
pub struct TranslatorSpec {
    pub kind: BackendKind,
    /// OpenAI-compatible only; normalised by [`Translator::new`].
    pub base_url: String,
    pub model: String,
    pub prompt_style: PromptStyle,
    pub json_mode: bool,
    /// Chat style only: sends `reasoning_effort: "none"`.
    pub disable_thinking: bool,
    /// LM Studio 0.4+: unload other loaded models first.
    pub unload_other_models: bool,
    /// Per request; clamped to 5..=120 s by [`Translator::new`].
    pub timeout: Duration,
    /// Optional model idle unload TTL in seconds (LM Studio `ttl`, `None` = omit).
    pub ttl: Option<u64>,
    pub api_key: Option<Secret>,
}

impl TranslatorSpec {
    /// Defaults of the app: chat style (or PLaMo for a PLaMo model), thinking off, 20 s.
    pub fn new(kind: BackendKind) -> Self {
        Self {
            kind,
            base_url: String::new(),
            model: String::new(),
            prompt_style: PromptStyle::ChatJson,
            json_mode: false,
            disable_thinking: true,
            unload_other_models: false,
            timeout: DEFAULT_TIMEOUT,
            ttl: None,
            api_key: None,
        }
    }

    /// An OpenAI-compatible spec; the prompt style follows the model name.
    pub fn openai(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            base_url: base_url.into(),
            prompt_style: PromptStyle::suggest(&model),
            model,
            ..Self::new(BackendKind::Openai)
        }
    }

    /// Identifies the output-relevant settings; never contains the API key.
    pub fn engine_key(&self) -> String {
        match self.kind {
            BackendKind::Openai => format!(
                "{}|{}|{}|{}|p{PROMPT_VERSION}",
                self.kind.as_str(),
                normalize_base_url(&self.base_url),
                self.model,
                self.prompt_style.as_str(),
            ),
            kind => format!("{}|public", kind.as_str()),
        }
    }

    fn normalized(mut self) -> Self {
        self.base_url = normalize_base_url(&self.base_url);
        self.timeout = self.timeout.clamp(MIN_TIMEOUT, MAX_TIMEOUT);
        self
    }
}

/// A ready translator. Build once per job profile and keep it: the web engines'
/// session tokens and the OpenAI "reasoning rejected" flag live in the instance.
#[derive(Debug)]
pub enum Translator {
    Web(WebTranslator),
    Openai(OpenaiTranslator),
}

impl Translator {
    /// `client` should carry a connect timeout (about 5 s) and a user agent.
    pub fn new(spec: TranslatorSpec, client: reqwest::Client) -> Self {
        let spec = spec.normalized();
        match web::WebKind::of(spec.kind) {
            Some(kind) => Self::Web(WebTranslator::new(kind, client, &spec)),
            None => Self::Openai(OpenaiTranslator::new(client, spec)),
        }
    }

    /// Translates the segments; the map holds only ids that got a translation.
    ///
    /// # Errors
    /// Fails when the service can't be reached, rejects the request, or when
    /// nothing usable came back.
    pub async fn translate(
        &self,
        req: TranslateRequest<'_>,
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        match self {
            Self::Web(w) => w.translate(req).await,
            Self::Openai(o) => o.translate(req).await,
        }
    }

    pub fn engine_key(&self) -> &str {
        match self {
            Self::Web(w) => w.engine_key(),
            Self::Openai(o) => o.engine_key(),
        }
    }

    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Web(w) => w.kind(),
            Self::Openai(_) => BackendKind::Openai,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_is_redacted() {
        let s = Secret::new("sk-very-secret");
        assert_eq!(format!("{s:?}"), "***");
        assert_eq!(format!("{s}"), "***");
        let mut spec = TranslatorSpec::openai("http://x", "m");
        spec.api_key = Some(s);
        assert!(!format!("{spec:?}").contains("sk-very-secret"));
    }

    #[test]
    fn secret_deserializes_from_string() {
        let s: Secret = serde_json::from_str("\"abc\"").unwrap();
        assert_eq!(s.expose(), "abc");
    }

    #[test]
    fn engine_key_ignores_the_api_key_and_url_shape() {
        let mut a = TranslatorSpec::openai("http://h:1234/v1/", "plamo-2");
        a.api_key = Some(Secret::new("one"));
        let mut b = TranslatorSpec::openai("http://h:1234", "plamo-2");
        b.api_key = Some(Secret::new("two"));
        assert_eq!(a.engine_key(), b.engine_key());
        assert!(!a.engine_key().contains("one"));
        assert_eq!(a.engine_key(), "openai|http://h:1234|plamo-2|plamo|p3");
        let c = TranslatorSpec::openai("http://h:1234", "gpt");
        assert_ne!(a.engine_key(), c.engine_key());
        assert_eq!(
            TranslatorSpec::new(BackendKind::GoogleWeb).engine_key(),
            "google_web|public"
        );
    }

    #[test]
    fn base_url_normalisation() {
        assert_eq!(normalize_base_url(" http://a/v1// "), "http://a");
        assert_eq!(normalize_base_url("http://a/"), "http://a");
        assert_eq!(normalize_base_url("http://a/v1/v1"), "http://a/v1");
    }

    #[test]
    fn status_mapping_and_snippet() {
        assert!(matches!(
            TranslateError::from_status(429, ""),
            TranslateError::RateLimited
        ));
        assert!(matches!(
            TranslateError::from_status(401, ""),
            TranslateError::Unauthorized
        ));
        let long = "x".repeat(500);
        let msg = TranslateError::from_status(500, &long).to_string();
        assert!(msg.starts_with("http 500: xxx"));
        assert!(msg.chars().count() < 215);
        assert!(TranslateError::is_retryable_status(503));
        assert!(!TranslateError::is_retryable_status(400));
    }

    #[test]
    fn prompt_style_follows_model() {
        assert_eq!(
            PromptStyle::suggest("PLaMo-2-translate"),
            PromptStyle::Plamo
        );
        assert_eq!(
            PromptStyle::suggest("google/translategemma-4b-it"),
            PromptStyle::Gemma
        );
        assert_eq!(PromptStyle::suggest("gemma-4-e2b"), PromptStyle::Gemma);
        assert_eq!(PromptStyle::suggest("qwen"), PromptStyle::ChatJson);
        assert_eq!(PromptStyle::parse_opt("auto").unwrap(), None);
        assert_eq!(
            PromptStyle::parse_opt("generic").unwrap(),
            Some(PromptStyle::ChatJson)
        );
        assert_eq!(
            PromptStyle::parse_opt("index").unwrap(),
            Some(PromptStyle::Index)
        );
    }
}
