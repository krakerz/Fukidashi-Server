//! Translation backends: free public web endpoints (Google, Bing, DeepL) and
//! OpenAI-compatible servers, ported from the BunkoRead app.

use std::collections::{BTreeMap, HashMap};
use std::error::Error as _;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

#[derive(Debug, Default, Clone, Copy)]
struct EndpointHealth {
    consecutive_failures: u32,
    down_until: Option<Instant>,
}

/// Shared per-API circuit breaker state keyed by translator `engine_key`.
#[derive(Debug, Default)]
pub struct TranslatorHealth {
    entries: Mutex<HashMap<String, EndpointHealth>>,
}

impl TranslatorHealth {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all failure counters and cooldown timers.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Returns `true` when `key` is currently inside its cooldown window.
    #[must_use]
    pub fn is_down(&self, key: &str, now: Instant) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .and_then(|e| e.down_until)
            .is_some_and(|until| now < until)
    }

    #[must_use]
    pub fn down_until(&self, key: &str) -> Option<Instant> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .and_then(|e| e.down_until)
    }

    /// Clears health state for `key`. Returns `true` if it previously had failures or a cooldown.
    pub fn record_success(&self, key: &str) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
            .is_some_and(|e| e.down_until.is_some() || e.consecutive_failures > 0)
    }

    /// Records a failure for `key`. Returns `Some(cooldown)` when it is marked down.
    pub fn record_failure(
        &self,
        key: &str,
        threshold: u32,
        cooldown: Duration,
        now: Instant,
    ) -> Option<Duration> {
        if cooldown.is_zero() {
            return None;
        }
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(key.to_owned()).or_default();
        let was_probing = entry.down_until.is_some();
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if entry.consecutive_failures >= threshold.max(1) || was_probing {
            entry.down_until = Some(now + cooldown);
            Some(cooldown)
        } else {
            None
        }
    }
}

/// A ready translator. Build once per job profile and keep it: the web engines'
/// session tokens and the OpenAI "reasoning rejected" flag live in the instance.
#[derive(Debug)]
pub enum Translator {
    Web(WebTranslator),
    Openai(OpenaiTranslator),
    Chain {
        translators: Vec<Translator>,
        engine_key: String,
        health: Arc<TranslatorHealth>,
        fail_threshold: u32,
        cooldown: Duration,
    },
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

    /// Builds a translator that tries `primary` first, then each fallback in order.
    pub fn with_fallbacks(
        primary: TranslatorSpec,
        fallbacks: Vec<TranslatorSpec>,
        client: reqwest::Client,
        health: Arc<TranslatorHealth>,
        fail_threshold: u32,
        cooldown: Duration,
    ) -> Self {
        if fallbacks.is_empty() {
            return Self::new(primary, client);
        }
        let mut translators = Vec::with_capacity(1 + fallbacks.len());
        translators.push(Self::new(primary, client.clone()));
        for spec in fallbacks {
            translators.push(Self::new(spec, client.clone()));
        }
        let engine_key = translators[0].engine_key().to_owned();
        Self::Chain {
            translators,
            engine_key,
            health,
            fail_threshold,
            cooldown,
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
            Self::Chain {
                translators,
                health,
                fail_threshold,
                cooldown,
                ..
            } => {
                if translators.is_empty() {
                    return Err(TranslateError::BadResponse(
                        "no translators configured".into(),
                    ));
                }
                let candidates: Vec<usize> = if cooldown.is_zero() {
                    (0..translators.len()).collect()
                } else {
                    let now = Instant::now();
                    let healthy: Vec<usize> = (0..translators.len())
                        .filter(|&i| !health.is_down(translators[i].engine_key(), now))
                        .collect();
                    if healthy.is_empty() {
                        let mut all: Vec<usize> = (0..translators.len()).collect();
                        all.sort_by_key(|&i| health.down_until(translators[i].engine_key()));
                        all
                    } else {
                        if !healthy.contains(&0) {
                            tracing::debug!(
                                kind = translators[0].kind().as_str(),
                                "primary translator is in cooldown, skipping"
                            );
                        }
                        healthy
                    }
                };
                let last_pos = candidates.len().saturating_sub(1);
                for (pos, &idx) in candidates.iter().enumerate() {
                    let translator = &translators[idx];
                    let result = match translator {
                        Self::Web(w) => w.translate(req).await,
                        Self::Openai(o) => o.translate(req).await,
                        Self::Chain { .. } => {
                            return Err(TranslateError::BadResponse(
                                "nested translator chain is not supported".into(),
                            ));
                        }
                    };
                    match result {
                        Ok(map) => {
                            if health.record_success(translator.engine_key()) {
                                tracing::info!(
                                    attempt = idx,
                                    kind = translator.kind().as_str(),
                                    "translator recovered"
                                );
                            }
                            return Ok(map);
                        }
                        Err(err) => {
                            let is_last = pos == last_pos;
                            if let Some(cd) = health.record_failure(
                                translator.engine_key(),
                                *fail_threshold,
                                *cooldown,
                                Instant::now(),
                            ) {
                                tracing::warn!(
                                    attempt = idx,
                                    kind = translator.kind().as_str(),
                                    cooldown_minutes = cd.as_secs() / 60,
                                    cooldown_secs = cd.as_secs(),
                                    error = %err,
                                    "translator marked down for cooldown, failing over"
                                );
                            } else if !is_last {
                                tracing::warn!(
                                    attempt = idx,
                                    kind = translator.kind().as_str(),
                                    error = %err,
                                    "translator failed, trying fallback"
                                );
                            }
                            if is_last {
                                return Err(err);
                            }
                        }
                    }
                }
                Err(TranslateError::BadResponse(
                    "no translators configured".into(),
                ))
            }
        }
    }

    pub fn engine_key(&self) -> &str {
        match self {
            Self::Web(w) => w.engine_key(),
            Self::Openai(o) => o.engine_key(),
            Self::Chain { engine_key, .. } => engine_key,
        }
    }

    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Web(w) => w.kind(),
            Self::Openai(_) => BackendKind::Openai,
            Self::Chain { translators, .. } => translators
                .first()
                .map_or(BackendKind::GoogleWeb, Self::kind),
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

    async fn mock_openai_server(
        reply_text: Option<&'static str>,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_task = Arc::clone(&hits);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_task.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let (status, body) = match reply_text {
                    Some(text) => (
                        "200 OK",
                        format!(
                            r#"{{"choices":[{{"message":{{"content":"{{\"translations\":[{{\"id\":0,\"text\":\"{text}\"}}]}}"}}}}]}}"#
                        ),
                    ),
                    None => ("400 Bad Request", r#"{"error":"boom"}"#.to_owned()),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://{addr}/v1"), hits)
    }

    #[tokio::test]
    async fn chain_falls_back_in_order() {
        use std::sync::atomic::Ordering;

        let segs = [Segment {
            id: 0,
            text: "こんにちは".into(),
        }];
        let req = TranslateRequest {
            segments: &segs,
            src: "ja",
            tgt: "en",
            context: None,
            glossary: &[],
        };
        let client = reqwest::Client::new();

        let health = Arc::new(TranslatorHealth::new());

        // 1. Primary succeeds -> fallback untouched.
        let (ok1, hits_ok1) = mock_openai_server(Some("hello1")).await;
        let (ok2, hits_ok2) = mock_openai_server(Some("hello2")).await;
        let t = Translator::with_fallbacks(
            TranslatorSpec::openai(ok1, "m1"),
            vec![TranslatorSpec::openai(ok2, "m2")],
            client.clone(),
            Arc::clone(&health),
            3,
            Duration::from_secs(60),
        );
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("hello1")
        );
        assert_eq!(hits_ok1.load(Ordering::SeqCst), 1);
        assert_eq!(hits_ok2.load(Ordering::SeqCst), 0);

        // 2. Primary fails -> fallback 1 succeeds.
        let (bad1, hits_bad1) = mock_openai_server(None).await;
        let (ok_fb1, hits_fb1) = mock_openai_server(Some("from-fb1")).await;
        let (ok_fb2, hits_fb2) = mock_openai_server(Some("from-fb2")).await;
        let t = Translator::with_fallbacks(
            TranslatorSpec::openai(bad1, "m1"),
            vec![
                TranslatorSpec::openai(ok_fb1, "m2"),
                TranslatorSpec::openai(ok_fb2, "m3"),
            ],
            client.clone(),
            Arc::clone(&health),
            3,
            Duration::from_secs(60),
        );
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("from-fb1")
        );
        assert!(hits_bad1.load(Ordering::SeqCst) >= 1);
        assert_eq!(hits_fb1.load(Ordering::SeqCst), 1);
        assert_eq!(hits_fb2.load(Ordering::SeqCst), 0);

        // 3. Primary + fallback 1 fail -> fallback 2 succeeds.
        let (bad2, _) = mock_openai_server(None).await;
        let (bad3, _) = mock_openai_server(None).await;
        let (ok_fb3, hits_fb3) = mock_openai_server(Some("from-fb2")).await;
        let t = Translator::with_fallbacks(
            TranslatorSpec::openai(bad2, "m1"),
            vec![
                TranslatorSpec::openai(bad3, "m2"),
                TranslatorSpec::openai(ok_fb3, "m3"),
            ],
            client.clone(),
            Arc::clone(&health),
            3,
            Duration::from_secs(60),
        );
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("from-fb2")
        );
        assert_eq!(hits_fb3.load(Ordering::SeqCst), 1);

        // 4. All fail -> returns error.
        let (bad4, _) = mock_openai_server(None).await;
        let (bad5, _) = mock_openai_server(None).await;
        let t = Translator::with_fallbacks(
            TranslatorSpec::openai(bad4, "m1"),
            vec![TranslatorSpec::openai(bad5, "m2")],
            client,
            health,
            3,
            Duration::from_secs(60),
        );
        assert!(t.translate(req).await.is_err());
    }

    async fn mock_openai_switchable(
        reply: Arc<Mutex<Option<&'static str>>>,
    ) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_task = Arc::clone(&hits);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_task.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let text = *reply.lock().unwrap();
                let (status, body) = match text {
                    Some(t) => (
                        "200 OK",
                        format!(
                            r#"{{"choices":[{{"message":{{"content":"{{\"translations\":[{{\"id\":0,\"text\":\"{t}\"}}]}}"}}}}]}}"#
                        ),
                    ),
                    None => ("400 Bad Request", r#"{"error":"boom"}"#.to_owned()),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (format!("http://{addr}/v1"), hits)
    }

    #[tokio::test]
    async fn circuit_breaker_skips_down_apis_and_recovers_after_cooldown() {
        use std::sync::atomic::Ordering;

        let segs = [Segment {
            id: 0,
            text: "こんにちは".into(),
        }];
        let req = TranslateRequest {
            segments: &segs,
            src: "ja",
            tgt: "en",
            context: None,
            glossary: &[],
        };
        let client = reqwest::Client::new();
        let health = Arc::new(TranslatorHealth::new());

        let (bad_primary, hits_primary) = mock_openai_server(None).await;
        let (bad_fb1, hits_fb1) = mock_openai_server(None).await;
        let (ok_fb2, hits_fb2) = mock_openai_server(Some("from-fb2")).await;
        let t = Translator::with_fallbacks(
            TranslatorSpec::openai(bad_primary, "m1"),
            vec![
                TranslatorSpec::openai(bad_fb1, "m2"),
                TranslatorSpec::openai(ok_fb2, "m3"),
            ],
            client.clone(),
            Arc::clone(&health),
            2,
            Duration::from_secs(60),
        );

        // Two consecutive failures mark both primary and fallback 1 down independently.
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("from-fb2")
        );
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("from-fb2")
        );
        let p_hits_after_trip = hits_primary.load(Ordering::SeqCst);
        let fb1_hits_after_trip = hits_fb1.load(Ordering::SeqCst);
        assert_eq!(hits_fb2.load(Ordering::SeqCst), 2);

        // Subsequent request skips both primary and fallback 1 completely.
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("from-fb2")
        );
        assert_eq!(hits_primary.load(Ordering::SeqCst), p_hits_after_trip);
        assert_eq!(hits_fb1.load(Ordering::SeqCst), fb1_hits_after_trip);
        assert_eq!(hits_fb2.load(Ordering::SeqCst), 3);

        // Cooldown expiry recovery with short duration.
        let recovery_health = Arc::new(TranslatorHealth::new());
        let primary_reply = Arc::new(Mutex::new(None));
        let (switchable, hits_switch) = mock_openai_switchable(Arc::clone(&primary_reply)).await;
        let (ok_backup, hits_backup) = mock_openai_server(Some("backup")).await;
        let t_recover = Translator::with_fallbacks(
            TranslatorSpec::openai(switchable, "m1"),
            vec![TranslatorSpec::openai(ok_backup, "m2")],
            client.clone(),
            Arc::clone(&recovery_health),
            1,
            Duration::from_millis(50),
        );

        // Trip primary.
        assert_eq!(
            t_recover
                .translate(req)
                .await
                .unwrap()
                .get(&0)
                .map(String::as_str),
            Some("backup")
        );
        let before_skip = hits_switch.load(Ordering::SeqCst);
        // Immediate retry skips primary.
        assert_eq!(
            t_recover
                .translate(req)
                .await
                .unwrap()
                .get(&0)
                .map(String::as_str),
            Some("backup")
        );
        assert_eq!(hits_switch.load(Ordering::SeqCst), before_skip);
        assert_eq!(hits_backup.load(Ordering::SeqCst), 2);

        // Fix primary and wait for cooldown to expire.
        *primary_reply.lock().unwrap() = Some("recovered");
        tokio::time::sleep(Duration::from_millis(70)).await;
        assert_eq!(
            t_recover
                .translate(req)
                .await
                .unwrap()
                .get(&0)
                .map(String::as_str),
            Some("recovered")
        );
        assert!(hits_switch.load(Ordering::SeqCst) > before_skip);
    }

    #[tokio::test]
    async fn circuit_breaker_all_down_probes_earliest_and_zero_disables() {
        use std::sync::atomic::Ordering;

        let segs = [Segment {
            id: 0,
            text: "こんにちは".into(),
        }];
        let req = TranslateRequest {
            segments: &segs,
            src: "ja",
            tgt: "en",
            context: None,
            glossary: &[],
        };
        let client = reqwest::Client::new();

        // All-down: probes earliest down_until first.
        let health = Arc::new(TranslatorHealth::new());
        let (ok_first, hits_first) = mock_openai_server(Some("first")).await;
        let (ok_second, hits_second) = mock_openai_server(Some("second")).await;
        let spec1 = TranslatorSpec::openai(ok_first, "m1");
        let spec2 = TranslatorSpec::openai(ok_second, "m2");
        let now = Instant::now();
        health.record_failure(&spec1.engine_key(), 1, Duration::from_secs(120), now);
        health.record_failure(&spec2.engine_key(), 1, Duration::from_secs(10), now);

        let t = Translator::with_fallbacks(
            spec1,
            vec![spec2],
            client.clone(),
            health,
            1,
            Duration::from_secs(60),
        );
        assert_eq!(
            t.translate(req).await.unwrap().get(&0).map(String::as_str),
            Some("second")
        );
        assert_eq!(hits_first.load(Ordering::SeqCst), 0);
        assert_eq!(hits_second.load(Ordering::SeqCst), 1);

        // Zero cooldown disables circuit breaking: primary is hit every time.
        let zero_health = Arc::new(TranslatorHealth::new());
        let (bad_primary, hits_bad) = mock_openai_server(None).await;
        let (ok_fb, hits_fb) = mock_openai_server(Some("fb")).await;
        let t_zero = Translator::with_fallbacks(
            TranslatorSpec::openai(bad_primary, "m1"),
            vec![TranslatorSpec::openai(ok_fb, "m2")],
            client,
            zero_health,
            1,
            Duration::ZERO,
        );
        assert_eq!(
            t_zero
                .translate(req)
                .await
                .unwrap()
                .get(&0)
                .map(String::as_str),
            Some("fb")
        );
        let after_first = hits_bad.load(Ordering::SeqCst);
        assert!(after_first >= 1);
        assert_eq!(
            t_zero
                .translate(req)
                .await
                .unwrap()
                .get(&0)
                .map(String::as_str),
            Some("fb")
        );
        assert!(hits_bad.load(Ordering::SeqCst) > after_first);
        assert_eq!(hits_fb.load(Ordering::SeqCst), 2);
    }
}
