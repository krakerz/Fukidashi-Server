//! Public (keyless) web translators: Google, Bing and DeepL free endpoints.
//!
//! Ported from BunkoRead `web_translator_backend.dart`; URLs, headers, chunk
//! sizes and the per-segment fallback match the app. These endpoints are
//! unofficial and can change without notice.

use std::collections::BTreeMap;
use std::hash::RandomState;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::Mutex as AsyncMutex;

use super::{
    BackendKind, HttpError, Reply, Segment, TranslateError, TranslateRequest, TranslatorSpec, send,
};

const CHROME_UA_120: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
     (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
const CHROME_UA_156: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
     (KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36";
const FORM_CONTENT_TYPE: &str = "application/x-www-form-urlencoded";

const GOOGLE_MAX_CHARS: usize = 1200;
const BING_MAX_CHARS: usize = 1000;
const DEEPL_MAX_CHARS: usize = 5000;

/// Language code mappers, ported from the free-endpoint translators in the
/// ocr-translation project. Our codes: ja, zh (Simplified), zh-Hant, ko, en...
fn google_lang(code: &str) -> &str {
    match code {
        "zh" => "zh-CN",
        "zh-Hant" => "zh-TW",
        other => other,
    }
}

/// Bing's public endpoint spells a few codes differently from Azure's API.
fn bing_lang(code: &str) -> &str {
    match code {
        "auto" => "auto-detect",
        "zh" | "zh-CN" => "zh-Hans",
        "zh-TW" => "zh-Hant",
        other => other,
    }
}

/// The oneshot endpoint wants lowercase BCP-47-ish codes.
fn deepl_oneshot_lang(code: &str) -> String {
    match code {
        "auto" => "auto".into(),
        "zh" | "zh-Hans" | "zh-CN" | "ZH" => "zh-hans".into(),
        "zh-Hant" | "ZH-HANT" => "zh-hant".into(),
        other => other.to_lowercase(),
    }
}

/// Google's anti-abuse "tk" token, a checksum over the UTF-16 units of `text`
/// seeded by the page's TKK. Must match Google's own JS bit for bit.
fn google_tk(text: &str, m: i64, s: i64) -> String {
    let units: Vec<i64> = text.encode_utf16().map(i64::from).collect();
    let mut bytes: Vec<i64> = Vec::with_capacity(units.len() * 3);
    let mut v = 0;
    while v < units.len() {
        let mut a = units[v];
        if a < 128 {
            bytes.push(a);
            v += 1;
            continue;
        }
        if a < 2048 {
            bytes.push((a >> 6) | 192);
        } else if (a & 0xFC00) == 0xD800 && v + 1 < units.len() && (units[v + 1] & 0xFC00) == 0xDC00
        {
            v += 1;
            a = 65536 + ((a & 1023) << 10) + (units[v] & 1023);
            bytes.push((a >> 18) | 240);
            bytes.push(((a >> 12) & 63) | 128);
        } else {
            bytes.push((a >> 12) | 224);
            bytes.push(((a >> 6) & 63) | 128);
        }
        bytes.push((63 & a) | 128);
        v += 1;
    }

    let mut p = m;
    for b in bytes {
        p += b;
        p = tk_step(p, b"+-a^+6");
    }
    p = tk_step(p, b"+-3^+b+-f");
    p ^= s;
    if p < 0 {
        p = (2_147_483_647 & p) + 2_147_483_648;
    }
    p %= 1_000_000;
    format!("{p}.{}", p ^ m)
}

fn tk_step(mut r: i64, o: &[u8]) -> i64 {
    for t in o.chunks(3) {
        let mut a = i64::from(t[2]);
        a = if a >= 97 { a - 87 } else { a - 48 };
        a = if t[1] == b'+' { r >> a } else { r << a };
        r = if t[0] == b'+' {
            (r + a) & 4_294_967_295
        } else {
            r ^ a
        };
    }
    r
}

/// Scraped sessions are refreshed after a random 75..125 uses so a long
/// reading session doesn't go stale, without re-scraping on every call.
#[derive(Debug)]
struct SessionCounter {
    count: u32,
    reset_after: u32,
}

impl SessionCounter {
    fn new() -> Self {
        Self {
            count: 0,
            reset_after: Self::next_reset(),
        }
    }

    fn next_reset() -> u32 {
        // `RandomState` is seeded per instance: enough randomness for jitter.
        let r = std::hash::BuildHasher::hash_one(&RandomState::new(), 0u8);
        75 + (r % 51) as u32
    }

    /// True when the session must be (re)fetched before this use.
    fn tick(&mut self) -> bool {
        let needs = self.count == 0 || self.count >= self.reset_after;
        self.count += 1;
        if needs {
            self.count = 1;
            self.reset_after = Self::next_reset();
        }
        needs
    }

    fn invalidate(&mut self) {
        self.count = 0;
    }
}

/// `application/x-www-form-urlencoded` body (also the query-string encoding).
fn form(fields: &[(&str, &str)]) -> String {
    url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(fields)
        .finish()
}

fn with_query(base: &str, fields: &[(&str, &str)]) -> String {
    format!("{base}?{}", form(fields))
}

/// Replaces every whitespace run that holds a line break by one space, then trims.
fn flatten(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut run = String::new();
    let mut breaks = false;
    for c in s.chars() {
        if c.is_whitespace() {
            breaks |= c == '\r' || c == '\n';
            run.push(c);
        } else {
            flush_ws(&mut out, &mut run, &mut breaks);
            out.push(c);
        }
    }
    flush_ws(&mut out, &mut run, &mut breaks);
    out.trim().to_owned()
}

fn flush_ws(out: &mut String, run: &mut String, breaks: &mut bool) {
    if *breaks {
        out.push(' ');
    } else {
        out.push_str(run);
    }
    run.clear();
    *breaks = false;
}

/// Google and Bing only translate one text, so lines are sent joined by
/// newlines and split on the way back.
fn split_joined(count: usize, out: &str) -> Vec<String> {
    if count == 1 {
        return vec![out.trim().to_owned()];
    }
    out.replace('\r', "")
        .split('\n')
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect()
}

fn bad(msg: &str) -> HttpError {
    TranslateError::BadResponse(msg.to_owned()).into()
}

/// Shared HTTP settings of one translator.
#[derive(Debug)]
struct Http {
    client: reqwest::Client,
    timeout: Duration,
}

impl Http {
    async fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<Reply, HttpError> {
        let mut req = self.client.get(url).timeout(self.timeout);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        send(req).await
    }

    async fn post(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        body: String,
    ) -> Result<Reply, HttpError> {
        let mut req = self.client.post(url).timeout(self.timeout).body(body);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        send(req).await
    }
}

#[derive(Debug)]
struct GoogleState {
    counter: SessionCounter,
    m: i64,
    s: i64,
    has_tkk: bool,
}

/// What `session()` hands out: whether a TKK is known, and its two halves.
type Tkk = (bool, i64, i64);

#[derive(Debug)]
struct Google {
    state: AsyncMutex<GoogleState>,
}

impl Google {
    fn new() -> Self {
        Self {
            state: AsyncMutex::new(GoogleState {
                counter: SessionCounter::new(),
                m: 0,
                s: 0,
                has_tkk: false,
            }),
        }
    }

    /// Refreshes the TKK when due (one refresh at a time).
    async fn session(&self, http: &Http, force: bool) -> Tkk {
        let mut st = self.state.lock().await;
        if force {
            st.counter.invalidate();
        }
        if st.counter.tick() {
            match http.get("https://translate.google.com/", &[]).await {
                Ok(page) => match parse_tkk(&page.body) {
                    Some((m, s)) => {
                        st.m = m;
                        st.s = s;
                        st.has_tkk = true;
                    }
                    None => st.has_tkk = false,
                },
                Err(_) => st.has_tkk = false,
            }
        }
        (st.has_tkk, st.m, st.s)
    }

    async fn translate(
        &self,
        http: &Http,
        texts: &[String],
        src: &str,
        tgt: &str,
    ) -> Result<Vec<String>, HttpError> {
        let flat: Vec<String> = texts.iter().map(|t| flatten(t)).collect();
        let q = flat.join("\n");
        let mut tkk = self.session(http, false).await;
        let mut retried = false;
        let out = loop {
            match self.call(http, &q, src, tgt, tkk).await {
                Ok(out) => break out,
                // A rejected token usually means a stale TKK.
                Err(e) if !retried && e.status() == Some(403) && tkk.0 => {
                    retried = true;
                    tkk = self.session(http, true).await;
                }
                Err(e) => return Err(e),
            }
        };
        Ok(split_joined(flat.len(), &out))
    }

    async fn call(
        &self,
        http: &Http,
        q: &str,
        src: &str,
        tgt: &str,
        (has_tkk, m, s): Tkk,
    ) -> Result<String, HttpError> {
        let tk = if has_tkk {
            google_tk(q, m, s)
        } else {
            String::new()
        };
        let mut fields = vec![
            ("client", if has_tkk { "webapp" } else { "gtx" }),
            ("sl", google_lang(src)),
            ("tl", google_lang(tgt)),
            ("dt", "t"),
        ];
        if has_tkk {
            fields.push(("tk", &tk));
        }
        fields.push(("q", q));
        let url = with_query(
            "https://translate.googleapis.com/translate_a/single",
            &fields,
        );
        let reply = http.get(&url, &[]).await?;
        parse_google(&reply.body)
    }
}

fn parse_tkk(html: &str) -> Option<(i64, i64)> {
    for marker in ["tkk:'", "TKK='"] {
        let Some(start) = html.find(marker) else {
            continue;
        };
        let rest = &html[start + marker.len()..];
        let Some(end) = rest.find('\'') else {
            continue;
        };
        let parts: Vec<&str> = rest[..end].split('.').collect();
        if let [m, s] = parts[..]
            && let (Ok(m), Ok(s)) = (m.parse(), s.parse())
        {
            return Some((m, s));
        }
    }
    None
}

fn parse_google(body: &str) -> Result<String, HttpError> {
    let parsed = || -> Option<String> {
        let v: Value = serde_json::from_str(body).ok()?;
        let segments = v.as_array()?.first()?.as_array()?;
        let mut out = String::new();
        for seg in segments {
            if let Some(text) = seg
                .as_array()
                .and_then(|a| a.first())
                .and_then(Value::as_str)
            {
                out.push_str(text);
            }
        }
        Some(out)
    };
    parsed().ok_or_else(|| bad("unexpected response from the google translate endpoint"))
}

#[derive(Debug)]
struct BingState {
    counter: SessionCounter,
    cookies: BTreeMap<String, String>,
    ig: Option<String>,
    iid: Option<String>,
    token: Option<String>,
    key: Option<String>,
    requests: u32,
}

/// A snapshot of the session for one request.
struct BingCall {
    url: String,
    cookie: Option<String>,
    token: Option<(String, String)>,
}

#[derive(Debug)]
struct Bing {
    state: AsyncMutex<BingState>,
}

impl Bing {
    fn new() -> Self {
        Self {
            state: AsyncMutex::new(BingState {
                counter: SessionCounter::new(),
                cookies: BTreeMap::new(),
                ig: None,
                iid: None,
                token: None,
                key: None,
                requests: 0,
            }),
        }
    }

    async fn ensure_session(&self, http: &Http, force: bool) {
        let mut st = self.state.lock().await;
        if force {
            st.counter.invalidate();
        }
        if st.counter.tick() {
            st.refresh(http).await;
        }
    }

    async fn translate(
        &self,
        http: &Http,
        texts: &[String],
        src: &str,
        tgt: &str,
    ) -> Result<Vec<String>, HttpError> {
        let flat: Vec<String> = texts.iter().map(|t| flatten(t)).collect();
        let q = flat.join("\n");
        self.ensure_session(http, false).await;
        let mut attempt = 0;
        let out = loop {
            if let Some(out) = self.call(http, &q, src, tgt).await? {
                break out;
            }
            if attempt == 1 {
                return Err(bad("bing translator rejected the session"));
            }
            attempt += 1;
            self.ensure_session(http, true).await;
        };
        Ok(split_joined(flat.len(), &out))
    }

    /// `None` when Bing answers with a status object (e.g. 205 "stale session").
    async fn call(
        &self,
        http: &Http,
        q: &str,
        src: &str,
        tgt: &str,
    ) -> Result<Option<String>, HttpError> {
        let snap = self.state.lock().await.snapshot();
        let mut fields = vec![
            ("fromLang", bing_lang(src)),
            ("text", q),
            ("to", bing_lang(tgt)),
        ];
        if let Some((token, key)) = &snap.token {
            fields.push(("token", token));
            fields.push(("key", key));
        }
        let mut headers = vec![
            ("User-Agent", CHROME_UA_120),
            ("Accept-Language", "en-US,en;q=0.9"),
        ];
        if let Some(c) = &snap.cookie {
            headers.push(("Cookie", c));
        }
        headers.extend([
            ("Accept", "*/*"),
            ("Referer", "https://www.bing.com/translator"),
            ("Origin", "https://www.bing.com"),
            ("Content-Type", FORM_CONTENT_TYPE),
        ]);
        let reply = http.post(&snap.url, &headers, form(&fields)).await?;
        let decoded: Value = serde_json::from_str(&reply.body)
            .map_err(|_| bad("unexpected response from bing translator"))?;
        let Value::Array(items) = decoded else {
            return Ok(None);
        };
        let text = items
            .first()
            .and_then(|i| i.get("translations"))
            .and_then(|t| t.get(0))
            .and_then(|t| t.get("text"))
            .and_then(Value::as_str);
        Ok(text.filter(|t| !t.is_empty()).map(str::to_owned))
    }
}

impl BingState {
    async fn refresh(&mut self, http: &Http) {
        self.ig = None;
        self.iid = None;
        self.token = None;
        self.key = None;
        self.requests = 0;
        self.cookies.clear();
        let headers = [
            ("User-Agent", CHROME_UA_120),
            ("Accept-Language", "en-US,en;q=0.9"),
        ];
        // A failure here surfaces in the translate call that follows.
        let Ok(page) = http.get("https://www.bing.com/translator", &headers).await else {
            return;
        };
        for c in page.headers.get_all(reqwest::header::SET_COOKIE) {
            let Ok(c) = c.to_str() else { continue };
            let pair = c.split(';').next().unwrap_or_default();
            if let Some(eq) = pair.find('=')
                && eq > 0
            {
                self.cookies
                    .insert(pair[..eq].trim().to_owned(), pair[eq + 1..].to_owned());
            }
        }
        self.ig = lookup(&page.body, "\",IG:\"");
        self.iid = lookup(&page.body, "data-iid=\"");
        if let Some((key, token)) = abuse_params(&page.body) {
            self.key = Some(key);
            self.token = Some(token);
        }
    }

    fn snapshot(&mut self) -> BingCall {
        self.requests += 1;
        let url = match (&self.ig, &self.iid) {
            (Some(ig), Some(iid)) => format!(
                "https://www.bing.com/ttranslatev3?isVertical=1&IG={ig}&IID={iid}.{}",
                self.requests
            ),
            _ => "https://www.bing.com/ttranslatev3?isVertical=1".to_owned(),
        };
        let cookie = (!self.cookies.is_empty()).then(|| {
            self.cookies
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("; ")
        });
        let token = match (&self.token, &self.key) {
            (Some(t), Some(k)) => Some((t.clone(), k.clone())),
            _ => None,
        };
        BingCall { url, cookie, token }
    }
}

fn lookup(html: &str, marker: &str) -> Option<String> {
    let from = html.find(marker)? + marker.len();
    let end = html[from..].find('"')?;
    Some(html[from..from + end].to_owned())
}

/// `params_AbusePreventionHelper = [<key>,"<token>",<ttlMs>]` is a plain JS
/// array literal, not JSON. Returns `(key, token)`.
fn abuse_params(html: &str) -> Option<(String, String)> {
    let at = html.find("params_AbusePreventionHelper")?;
    let open = at + html[at..].find('[')?;
    let close = open + html[open..].find(']')?;
    let parts: Vec<&str> = html[open + 1..close].split(',').collect();
    if parts.len() < 2 {
        return None;
    }
    Some((parts[0].trim().to_owned(), parts[1].trim().replace('"', "")))
}

#[derive(Debug)]
struct Deepl;

impl Deepl {
    async fn translate(
        &self,
        http: &Http,
        texts: &[String],
        src: &str,
        tgt: &str,
    ) -> Result<Vec<String>, HttpError> {
        let body = json!({
            "text": texts.iter().map(|t| flatten(t)).collect::<Vec<_>>(),
            "target_lang": deepl_oneshot_lang(tgt),
            "source_lang": deepl_oneshot_lang(src),
            "usage_type": "Translate",
        })
        .to_string();
        let headers = [
            ("User-Agent", CHROME_UA_156),
            ("Content-Type", "application/json"),
            ("Accept", "*/*"),
            ("Authorization", "None"),
            (
                "Origin",
                "chrome-extension://cofdbpoegempjloogbagkncekinflcnj",
            ),
            ("Sec-Fetch-Site", "cross-site"),
            ("Sec-Fetch-Mode", "cors"),
            ("Sec-Fetch-Dest", "empty"),
        ];
        let reply = http
            .post(
                "https://oneshot-free.www.deepl.com/v1/translate",
                &headers,
                body,
            )
            .await?;
        parse_deepl(&reply.body)
    }
}

fn parse_deepl(body: &str) -> Result<Vec<String>, HttpError> {
    let parsed = || -> Option<Vec<String>> {
        let v: Value = serde_json::from_str(body).ok()?;
        v.get("translations")?
            .as_array()?
            .iter()
            .map(|t| t.get("text")?.as_str().map(str::to_owned))
            .collect()
    };
    parsed().ok_or_else(|| bad("unexpected response from the deepl endpoint"))
}

/// Which public web engine a translator uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WebKind {
    Google,
    Bing,
    Deepl,
}

impl WebKind {
    pub(crate) fn of(kind: BackendKind) -> Option<Self> {
        match kind {
            BackendKind::GoogleWeb => Some(Self::Google),
            BackendKind::BingWeb => Some(Self::Bing),
            BackendKind::DeeplWeb => Some(Self::Deepl),
            BackendKind::Openai => None,
        }
    }

    fn backend(self) -> BackendKind {
        match self {
            Self::Google => BackendKind::GoogleWeb,
            Self::Bing => BackendKind::BingWeb,
            Self::Deepl => BackendKind::DeeplWeb,
        }
    }
}

#[derive(Debug)]
enum Engine {
    Google(Google),
    Bing(Bing),
    Deepl(Deepl),
}

impl Engine {
    /// Request size cap in characters; larger pages go out in several requests.
    fn max_chars(&self) -> usize {
        match self {
            Self::Google(_) => GOOGLE_MAX_CHARS,
            Self::Bing(_) => BING_MAX_CHARS,
            Self::Deepl(_) => DEEPL_MAX_CHARS,
        }
    }

    /// May return a list of a different length than `texts`; the caller then
    /// retries segment by segment.
    async fn translate(
        &self,
        http: &Http,
        texts: &[String],
        src: &str,
        tgt: &str,
    ) -> Result<Vec<String>, HttpError> {
        match self {
            Self::Google(e) => e.translate(http, texts, src, tgt).await,
            Self::Bing(e) => e.translate(http, texts, src, tgt).await,
            Self::Deepl(e) => e.translate(http, texts, src, tgt).await,
        }
    }
}

/// Google, Bing or DeepL through their free public endpoints.
#[derive(Debug)]
pub struct WebTranslator {
    kind: WebKind,
    engine_key: String,
    http: Http,
    engine: Engine,
}

impl WebTranslator {
    pub(crate) fn new(kind: WebKind, client: reqwest::Client, spec: &TranslatorSpec) -> Self {
        let engine = match kind {
            WebKind::Google => Engine::Google(Google::new()),
            WebKind::Bing => Engine::Bing(Bing::new()),
            WebKind::Deepl => Engine::Deepl(Deepl),
        };
        Self {
            kind,
            engine_key: spec.engine_key(),
            http: Http {
                client,
                timeout: spec.timeout,
            },
            engine,
        }
    }

    pub(crate) fn engine_key(&self) -> &str {
        &self.engine_key
    }

    pub(crate) fn kind(&self) -> BackendKind {
        self.kind.backend()
    }

    pub(crate) async fn translate(
        &self,
        req: TranslateRequest<'_>,
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        let live: Vec<&Segment> = req
            .segments
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .collect();
        let mut result = BTreeMap::new();
        for chunk in chunks(&live, self.engine.max_chars()) {
            result.extend(self.translate_chunk(&chunk, req.src, req.tgt).await?);
        }
        Ok(result)
    }

    async fn run(
        &self,
        segs: &[&Segment],
        src: &str,
        tgt: &str,
    ) -> Result<Vec<String>, TranslateError> {
        let texts: Vec<String> = segs.iter().map(|s| s.text.clone()).collect();
        self.engine
            .translate(&self.http, &texts, src, tgt)
            .await
            .map_err(HttpError::into_failure)
    }

    async fn translate_chunk(
        &self,
        chunk: &[&Segment],
        src: &str,
        tgt: &str,
    ) -> Result<BTreeMap<usize, String>, TranslateError> {
        let lines = self.run(chunk, src, tgt).await?;
        if lines.len() == chunk.len() {
            return Ok(chunk
                .iter()
                .zip(lines)
                .filter(|(_, line)| !line.is_empty())
                .map(|(seg, line)| (seg.id, line))
                .collect());
        }

        // The joined reply didn't split back into one line per segment.
        let next = AtomicUsize::new(0);
        let result = Mutex::new(BTreeMap::new());
        let first_failure: Mutex<Option<TranslateError>> = Mutex::new(None);
        let worker = || async {
            loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(seg) = chunk.get(i) else { break };
                match self.run(std::slice::from_ref(seg), src, tgt).await {
                    Ok(one) => {
                        if let Some(text) = one.into_iter().next().filter(|t| !t.is_empty()) {
                            result.lock().expect("lock poisoned").insert(seg.id, text);
                        }
                    }
                    Err(f) => {
                        first_failure
                            .lock()
                            .expect("lock poisoned")
                            .get_or_insert(f);
                    }
                }
            }
        };
        futures_util::future::join(worker(), worker()).await;
        let result = result.into_inner().expect("lock poisoned");
        match first_failure.into_inner().expect("lock poisoned") {
            Some(f) if result.is_empty() => Err(f),
            _ => Ok(result),
        }
    }
}

/// Packs segments into requests of at most `max_chars` (UTF-16 units, like the app).
fn chunks<'a>(segs: &[&'a Segment], max_chars: usize) -> Vec<Vec<&'a Segment>> {
    let mut out = Vec::new();
    let mut cur: Vec<&Segment> = Vec::new();
    let mut size = 0;
    for s in segs {
        let len = s.text.encode_utf16().count() + 1;
        if !cur.is_empty() && size + len > max_chars {
            out.push(std::mem::take(&mut cur));
            size = 0;
        }
        cur.push(s);
        size += len;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(id: usize, text: &str) -> Segment {
        Segment {
            id,
            text: text.to_owned(),
        }
    }

    #[test]
    fn code_mappers() {
        assert_eq!(google_lang("zh"), "zh-CN");
        assert_eq!(google_lang("zh-Hant"), "zh-TW");
        assert_eq!(google_lang("ja"), "ja");
        assert_eq!(bing_lang("auto"), "auto-detect");
        assert_eq!(bing_lang("zh-Hant"), "zh-Hant");
        assert_eq!(bing_lang("zh"), "zh-Hans");
        assert_eq!(bing_lang("zh-TW"), "zh-Hant");
        assert_eq!(deepl_oneshot_lang("EN"), "en");
        assert_eq!(deepl_oneshot_lang("zh"), "zh-hans");
        assert_eq!(deepl_oneshot_lang("zh-Hant"), "zh-hant");
        assert_eq!(deepl_oneshot_lang("auto"), "auto");
    }

    #[test]
    fn chunker_splits_on_limit() {
        let segs = [seg(1, "aaaa"), seg(2, "bbbb"), seg(3, "cc"), seg(4, "d")];
        let refs: Vec<&Segment> = segs.iter().collect();
        // Each costs len + 1: 5, 5, 3, 2.
        let c = chunks(&refs, 10);
        let ids: Vec<Vec<usize>> = c.iter().map(|c| c.iter().map(|s| s.id).collect()).collect();
        assert_eq!(ids, vec![vec![1, 2], vec![3, 4]]);
        // An oversized single segment still goes out alone.
        let big = [seg(1, &"x".repeat(50)), seg(2, "y")];
        let refs: Vec<&Segment> = big.iter().collect();
        assert_eq!(chunks(&refs, 10).len(), 2);
        assert!(chunks(&[], 10).is_empty());
        // UTF-16 length: an emoji counts 2.
        let emoji = [seg(1, "😀😀"), seg(2, "😀")];
        let refs: Vec<&Segment> = emoji.iter().collect();
        assert_eq!(chunks(&refs, 7).len(), 2);
    }

    #[test]
    fn flatten_collapses_line_breaks() {
        assert_eq!(flatten(" a \r\n  b\n\nc  d "), "a b c  d");
        assert_eq!(flatten("x\ty"), "x\ty");
    }

    #[test]
    fn joined_answer_splits() {
        assert_eq!(split_joined(1, " one\ntwo "), vec!["one\ntwo"]);
        assert_eq!(split_joined(2, "a\r\n\nb\n"), vec!["a", "b"]);
    }

    #[test]
    fn tk_is_stable_and_shaped() {
        let a = google_tk("hello", 464_385, 2_007_385_934);
        assert_eq!(a, google_tk("hello", 464_385, 2_007_385_934));
        let (x, y) = a.split_once('.').expect("two parts");
        assert!(x.parse::<i64>().unwrap() < 1_000_000);
        assert!(y.parse::<i64>().is_ok());
        assert_ne!(a, google_tk("hellp", 464_385, 2_007_385_934));
        // Non-ASCII and surrogate pairs don't panic.
        let _ = google_tk("こんにちは😀", 1, 2);
    }

    #[test]
    fn session_counter_refreshes_first_and_after_reset() {
        let mut c = SessionCounter::new();
        assert!((75..=125).contains(&c.reset_after));
        assert!(c.tick(), "first use fetches a session");
        assert!(!c.tick());
        c.invalidate();
        assert!(c.tick());
        c.count = c.reset_after;
        assert!(c.tick());
    }

    #[test]
    fn scrapers() {
        assert_eq!(
            parse_tkk("x tkk:'464385.2007385934' y"),
            Some((464_385, 2_007_385_934))
        );
        assert_eq!(parse_tkk("TKK='1.2'"), Some((1, 2)));
        assert_eq!(parse_tkk("tkk:'a.b'"), None);
        assert_eq!(parse_tkk("nothing"), None);
        let html = r#"x",IG:"ABC123",y data-iid="translator.5022" params_AbusePreventionHelper = [1700000000000,"token",3600000];"#;
        assert_eq!(lookup(html, "\",IG:\"").as_deref(), Some("ABC123"));
        assert_eq!(
            lookup(html, "data-iid=\"").as_deref(),
            Some("translator.5022")
        );
        let (k, t) = abuse_params(html).unwrap();
        assert_eq!(k, "1700000000000");
        assert_eq!(t, "token");
        assert!(abuse_params("nope").is_none());
    }

    #[test]
    fn response_parsers() {
        let g = r#"[[["Hello ","こんにちは",null],["world","世界"]],null,"ja"]"#;
        assert_eq!(parse_google(g).unwrap(), "Hello world");
        assert!(parse_google("not json").is_err());
        let d = r#"{"translations":[{"text":"a"},{"text":"b"}]}"#;
        assert_eq!(parse_deepl(d).unwrap(), vec!["a", "b"]);
        assert!(parse_deepl(r#"{"translations":[{"x":1}]}"#).is_err());
    }

    #[test]
    fn form_encoding() {
        assert_eq!(form(&[("q", "a b&c"), ("k", "é")]), "q=a+b%26c&k=%C3%A9");
        assert_eq!(with_query("http://h/p", &[("a", "1")]), "http://h/p?a=1");
    }
}
