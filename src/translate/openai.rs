//! OpenAI-compatible backend (LM Studio, llama.cpp server, OpenAI itself, ...).
//!
//! Ported from BunkoRead `openai_compatible_backend.dart`. The API key is only
//! ever put into the `Authorization` header (marked sensitive); request bodies
//! are never logged.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use serde_json::{Value, json};
use tokio::sync::OnceCell;

use super::prompt::{
    ChatOptions, chat_request_body, gemma_request_body, index_request_body, parse_chat_json,
    parse_numbered_lines, plamo_prompt, plamo_request_body,
};
use super::{
    HttpError, PromptStyle, Segment, TranslateError, TranslateRequest, TranslatorSpec, lang, send,
};

/// Pause before the one retry of a batch request.
const RETRY_DELAY: Duration = Duration::from_millis(600);
/// Receive timeout of the per-segment fallback calls.
const SEGMENT_TIMEOUT: Duration = Duration::from_secs(10);
/// Concurrent per-segment fallback calls.
const FALLBACK_WORKERS: usize = 2;

const REASONING_OVERFLOW: &str = "model used its whole token budget on reasoning; \
     turn on 'disable thinking' or use a non-thinking model";
const SHAPE_ERROR: &str = "unexpected response shape from the server";

/// Translator for an OpenAI-compatible `/v1` server.
#[derive(Debug)]
pub struct OpenaiTranslator {
    client: reqwest::Client,
    spec: TranslatorSpec,
    engine_key: String,
    /// Set once the server rejected `reasoning_effort`; lasts for this instance.
    reasoning_rejected: AtomicBool,
    /// Shared by concurrent callers so the LM Studio cleanup runs once.
    prepared: OnceCell<()>,
}

/// Returns whether `translated` still looks like untranslated Japanese source text.
fn looks_untranslated_ja(source: &str, translated: &str) -> bool {
    let tr = translated.trim();
    if tr.is_empty() {
        return true;
    }
    if tr.chars().any(|c| ('\u{3040}'..='\u{30ff}').contains(&c)) {
        return true;
    }
    let src = source.trim();
    let has_ja_letters = src
        .chars()
        .any(|c| ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{4e00}'..='\u{9fff}').contains(&c));
    tr == src && has_ja_letters
}

impl OpenaiTranslator {
    /// `spec` must already be normalised (see `Translator::new`).
    pub(crate) fn new(client: reqwest::Client, spec: TranslatorSpec) -> Self {
        Self {
            client,
            engine_key: spec.engine_key(),
            spec,
            reasoning_rejected: AtomicBool::new(false),
            prepared: OnceCell::new(),
        }
    }

    pub(crate) fn engine_key(&self) -> &str {
        &self.engine_key
    }

    fn request(&self, req: reqwest::RequestBuilder, timeout: Duration) -> reqwest::RequestBuilder {
        let req = req.timeout(timeout);
        match &self.spec.api_key {
            Some(key) if !key.is_empty() => {
                match HeaderValue::from_str(&format!("Bearer {}", key.expose())) {
                    Ok(mut v) => {
                        v.set_sensitive(true);
                        req.header(AUTHORIZATION, v)
                    }
                    // An unusable key (e.g. a newline) is sent as no key at all.
                    Err(_) => req,
                }
            }
            _ => req,
        }
    }

    pub(crate) async fn translate(
        &self,
        req: TranslateRequest<'_>,
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        let segments = req.segments;
        if segments.is_empty() {
            return Ok(BTreeMap::new());
        }
        self.ensure_prepared().await;
        let mut result = self.complete(&req, segments, true, None).await?;
        if req.tgt != "ja" {
            result.retain(|id, tr| {
                segments
                    .iter()
                    .find(|s| s.id == *id)
                    .is_some_and(|s| !looks_untranslated_ja(&s.text, tr))
            });
        }

        let missing: Vec<&Segment> = segments
            .iter()
            .filter(|s| !result.contains_key(&s.id))
            .collect();
        if missing.is_empty() {
            return Ok(result);
        }

        let next = AtomicUsize::new(0);
        let failed = AtomicUsize::new(0);
        let found = Mutex::new(BTreeMap::new());
        let worker = || async {
            loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(seg) = missing.get(i) else { break };
                let one = self
                    .complete(
                        &req,
                        std::slice::from_ref(*seg),
                        false,
                        Some(SEGMENT_TIMEOUT),
                    )
                    .await;
                match one.map(|mut m| m.remove(&seg.id)) {
                    Ok(Some(text)) => {
                        found.lock().expect("lock poisoned").insert(seg.id, text);
                    }
                    Ok(None) | Err(_) => {
                        failed.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
        };
        futures_util::future::join_all((0..FALLBACK_WORKERS).map(|_| worker())).await;
        result.extend(found.into_inner().expect("lock poisoned"));

        if result.is_empty() && failed.load(Ordering::SeqCst) == missing.len() {
            return Err(TranslateError::BadResponse(format!(
                "the model returned no usable translation for {} segments",
                segments.len()
            )));
        }
        Ok(result)
    }

    async fn complete(
        &self,
        req: &TranslateRequest<'_>,
        segs: &[Segment],
        retry: bool,
        timeout: Option<Duration>,
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        let ids: Vec<usize> = segs.iter().map(|s| s.id).collect();
        let style = self.spec.prompt_style;
        let plamo = style == PromptStyle::Plamo;
        let disable_thinking =
            self.spec.disable_thinking && !self.reasoning_rejected.load(Ordering::SeqCst);
        let name = |code: &str| {
            lang::by_code(code).map_or_else(|| code.to_owned(), |l| l.label.to_owned())
        };
        let (path, mut body) = match style {
            PromptStyle::Plamo => {
                let tgt_code = lang::by_code(req.tgt).map_or(req.tgt, |l| l.plamo_code);
                let prompt = plamo_prompt(segs, tgt_code, req.context, req.glossary);
                (
                    "/v1/completions",
                    plamo_request_body(&self.spec.model, &prompt, segs),
                )
            }
            PromptStyle::Index => (
                "/v1/chat/completions",
                index_request_body(
                    &self.spec.model,
                    segs,
                    &name(req.src),
                    &name(req.tgt),
                    req.context,
                    req.glossary,
                    disable_thinking,
                ),
            ),
            PromptStyle::Gemma => (
                "/v1/chat/completions",
                gemma_request_body(
                    &self.spec.model,
                    segs,
                    &name(req.src),
                    &name(req.tgt),
                    req.context,
                    req.glossary,
                    disable_thinking,
                ),
            ),
            PromptStyle::ChatJson => (
                "/v1/chat/completions",
                chat_request_body(
                    &self.spec.model,
                    segs,
                    &name(req.src),
                    &name(req.tgt),
                    req.context,
                    req.glossary,
                    ChatOptions {
                        json_mode: self.spec.json_mode,
                        disable_thinking,
                    },
                ),
            ),
        };

        if let Some(ttl) = self.spec.ttl.filter(|&t| t > 0)
            && let Some(obj) = body.as_object_mut()
        {
            obj.insert("ttl".into(), json!(ttl));
        }
        let raw = self.post(path, body, retry, timeout).await?;
        let shape = || TranslateError::BadResponse(SHAPE_ERROR.into());
        let choice = raw
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .ok_or_else(shape)?;
        let text = if plamo {
            choice
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(shape)?
                .to_owned()
        } else {
            let message = choice
                .get("message")
                .filter(|m| m.is_object())
                .ok_or_else(shape)?;
            let content = match message.get("content") {
                None | Some(Value::Null) => "",
                Some(Value::String(s)) => s,
                Some(_) => return Err(shape()),
            };
            if content.trim().is_empty()
                && (choice.get("finish_reason").and_then(Value::as_str) == Some("length")
                    || has_text(message.get("reasoning_content"))
                    || has_text(message.get("reasoning")))
            {
                return Err(TranslateError::BadResponse(REASONING_OVERFLOW.into()));
            }
            content.to_owned()
        };
        Ok(match style {
            PromptStyle::Plamo | PromptStyle::Index | PromptStyle::Gemma => {
                parse_numbered_lines(&text, Some(&ids))
            }
            PromptStyle::ChatJson => parse_chat_json(&text, Some(&ids)),
        })
    }

    async fn post(
        &self,
        path: &str,
        body: Value,
        retry: bool,
        timeout: Option<Duration>,
    ) -> Result<Value, TranslateError> {
        let mut body = body;
        let mut dropped_reasoning = false;
        let mut attempt = 0;
        let url = format!("{}{path}", self.spec.base_url);
        loop {
            match self.post_once(&url, &body, timeout).await {
                Ok(v) => return Ok(v),
                Err(e) => {
                    if !dropped_reasoning
                        && body.get("reasoning_effort").is_some()
                        && rejects_reasoning(&e)
                    {
                        // Some servers/models refuse the field: resend once without it.
                        dropped_reasoning = true;
                        self.reasoning_rejected.store(true, Ordering::SeqCst);
                        if let Some(obj) = body.as_object_mut() {
                            obj.remove("reasoning_effort");
                        }
                        continue;
                    }
                    if retry && attempt == 0 && e.is_retryable() {
                        attempt += 1;
                        tokio::time::sleep(RETRY_DELAY).await;
                        continue;
                    }
                    return Err(e.into_failure());
                }
            }
        }
    }

    async fn post_once(
        &self,
        url: &str,
        body: &Value,
        timeout: Option<Duration>,
    ) -> Result<Value, HttpError> {
        let req = self
            .client
            .post(url)
            .header(CONTENT_TYPE, "application/json")
            .body(body.to_string());
        let reply = send(self.request(req, timeout.unwrap_or(self.spec.timeout))).await?;
        let decoded: Value = serde_json::from_str(&reply.body)
            .map_err(|_| TranslateError::BadResponse("the server did not return json".into()))?;
        if !decoded.is_object() {
            return Err(TranslateError::BadResponse(SHAPE_ERROR.into()).into());
        }
        Ok(decoded)
    }

    async fn ensure_prepared(&self) {
        if !self.spec.unload_other_models {
            return;
        }
        self.prepared
            .get_or_init(|| async { self.prepare_models().await })
            .await;
    }

    /// LM Studio 0.4+: unload every other LLM, make sure ours is loaded.
    /// Best effort: older servers and non-LM-Studio servers just fail quietly.
    async fn prepare_models(&self) {
        if let Err(e) = self.try_prepare_models().await {
            tracing::debug!("LM Studio model preparation skipped: {}", e.into_failure());
        }
    }

    async fn try_prepare_models(&self) -> Result<(), HttpError> {
        let base = &self.spec.base_url;
        let list = send(self.request(
            self.client.get(format!("{base}/api/v1/models")),
            Duration::from_secs(5),
        ))
        .await?;
        let shape = || HttpError::from(TranslateError::BadResponse(SHAPE_ERROR.into()));
        let decoded: Value = serde_json::from_str(&list.body).map_err(|_| shape())?;
        let models = decoded
            .get("models")
            .and_then(Value::as_array)
            .ok_or_else(shape)?;

        let mut found = false;
        let mut loaded = false;
        for m in models {
            if m.get("type").and_then(Value::as_str) != Some("llm") {
                continue;
            }
            let ids: Vec<&str> = m
                .get("loaded_instances")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|i| i.get("id").and_then(Value::as_str))
                        .collect()
                })
                .unwrap_or_default();
            // The spec may name the model by key or by an instance id (a second
            // instance is "key:2"); either way it is ours and must stay loaded.
            if m.get("key").and_then(Value::as_str) == Some(self.spec.model.as_str())
                || ids.contains(&self.spec.model.as_str())
            {
                found = true;
                loaded = !ids.is_empty();
                continue;
            }
            for id in ids {
                let req = self
                    .client
                    .post(format!("{base}/api/v1/models/unload"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(json!({ "instance_id": id }).to_string());
                if let Err(e) = send(self.request(req, Duration::from_secs(15))).await {
                    tracing::debug!("LM Studio unload failed: {}", e.into_failure());
                }
            }
        }
        if found && !loaded {
            let req = self
                .client
                .post(format!("{base}/api/v1/models/load"))
                .header(CONTENT_TYPE, "application/json")
                .body(json!({ "model": self.spec.model }).to_string());
            let timeout = self.spec.timeout.max(Duration::from_secs(60));
            send(self.request(req, timeout)).await?;
        }
        Ok(())
    }
}

fn has_text(v: Option<&Value>) -> bool {
    v.and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

fn rejects_reasoning(e: &HttpError) -> bool {
    matches!(e, HttpError::Status { code: 400, body } if body.to_lowercase().contains("reasoning"))
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    use super::*;
    use crate::translate::{Secret, Translator};

    /// Serves one canned `(status, body)` per connection, in order, and records the requests.
    fn mock(responses: Vec<(u16, &'static str)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut sock, _)) = listener.accept() else {
                    return;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = sock.read(&mut chunk).unwrap_or(0);
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).into_owned();
                    if let Some(h) = text.find("\r\n\r\n") {
                        let len = text[..h]
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                            })
                            .unwrap_or(0);
                        if buf.len() >= h + 4 + len {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).into_owned());
                let resp = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            }
        });
        (base, seen)
    }

    fn translator(base: &str, key: Option<&str>) -> Translator {
        let mut spec = TranslatorSpec::openai(base, "some-model");
        spec.api_key = key.map(Secret::new);
        Translator::new(spec, reqwest::Client::new())
    }

    fn segs() -> Vec<Segment> {
        vec![
            Segment {
                id: 1,
                text: "こんにちは".into(),
            },
            Segment {
                id: 2,
                text: "さようなら".into(),
            },
        ]
    }

    async fn run(
        t: &Translator,
        segs: &[Segment],
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        t.translate(TranslateRequest {
            segments: segs,
            src: "ja",
            tgt: "en",
            context: None,
            glossary: &[],
        })
        .await
    }

    #[tokio::test]
    async fn batch_then_per_segment_fallback() {
        let (base, seen) = mock(vec![
            (
                200,
                r#"{"choices":[{"message":{"content":"{\"t\":[{\"id\":1,\"text\":\"Hello\"}]}"}}]}"#,
            ),
            (200, r#"{"choices":[{"message":{"content":"[2] Bye"}}]}"#),
        ]);
        let t = translator(&base, Some("sk-test-key"));
        let out = run(&t, &segs()).await.unwrap();
        assert_eq!(out[&1], "Hello");
        assert_eq!(out[&2], "Bye");
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].starts_with("POST /v1/chat/completions"));
        assert!(
            reqs[0]
                .to_lowercase()
                .contains("authorization: bearer sk-test-key")
        );
        assert!(reqs[0].contains("\"reasoning_effort\":\"none\""));
    }

    #[tokio::test]
    async fn reasoning_effort_is_dropped_once_rejected() {
        let (base, seen) = mock(vec![
            (400, r#"{"error":"unknown field reasoning_effort"}"#),
            (
                200,
                r#"{"choices":[{"message":{"content":"{\"t\":[{\"id\":1,\"text\":\"Hello\"}]}"}}]}"#,
            ),
        ]);
        let t = translator(&base, None);
        let one = &segs()[..1];
        let out = run(&t, one).await.unwrap();
        assert_eq!(out[&1], "Hello");
        let reqs = seen.lock().unwrap();
        assert!(reqs[0].contains("reasoning_effort"));
        assert!(!reqs[1].contains("reasoning_effort"));
        assert!(!reqs[0].to_lowercase().contains("authorization"));
    }

    #[tokio::test]
    async fn errors_never_contain_the_key() {
        let (base, _) = mock(vec![(401, "denied"), (401, "denied")]);
        let t = translator(&base, Some("sk-test-key"));
        let err = run(&t, &segs()[..1]).await.unwrap_err();
        assert!(matches!(err, TranslateError::Unauthorized));
        assert!(!format!("{err:?} {err}").contains("sk-test-key"));
        assert!(!format!("{t:?}").contains("sk-test-key"));
    }

    #[tokio::test]
    async fn plamo_uses_completions() {
        let (base, seen) = mock(vec![(
            200,
            r#"{"choices":[{"text":"[1] Hi<|plamo:tag|>"}]}"#,
        )]);
        let spec = TranslatorSpec::openai(&base, "plamo-2-translate");
        let t = Translator::new(spec, reqwest::Client::new());
        let out = run(&t, &segs()[..1]).await.unwrap();
        assert_eq!(out[&1], "Hi");
        assert!(seen.lock().unwrap()[0].starts_with("POST /v1/completions"));
    }

    #[tokio::test]
    async fn empty_content_with_length_finish_is_reasoning_overflow() {
        let (base, _) = mock(vec![(
            200,
            r#"{"choices":[{"finish_reason":"length","message":{"content":""}}]}"#,
        )]);
        let t = translator(&base, None);
        let err = run(&t, &segs()[..1]).await.unwrap_err();
        assert!(err.to_string().contains("token budget"));
    }
}
