//! Prompt builders and answer parsers for the OpenAI-compatible backend.
//!
//! The prompt text is byte-identical to the app's (prompt version 2); change it
//! only together with `PROMPT_VERSION`.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::Segment;

const TAG: &str = "<|plamo:tag|>";
const BOS: &str = "<|plamo:bos|>";
/// Longest previous-page context sent to the model, in characters.
pub const MAX_CONTEXT_CHARS: usize = 600;

const PLAMO_STOP: [&str; 2] = [TAG, BOS];

/// Collapses line breaks and neutralises `<|` so text can't forge model control tokens.
fn one_line(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_break = false;
    for c in s.chars() {
        if c == '\r' || c == '\n' {
            if !in_break {
                out.push(' ');
            }
            in_break = true;
        } else {
            in_break = false;
            out.push(c);
        }
    }
    out.replace("<|", " ")
}

/// Keeps the tail: the end of the previous page is what precedes this one.
pub fn clamp_context(context: &str, max_chars: usize) -> String {
    let flat = one_line(context).trim().to_owned();
    let n = flat.chars().count();
    if n <= max_chars {
        return flat;
    }
    flat.chars().skip(n - max_chars).collect()
}

fn context_or_empty(context: Option<&str>) -> String {
    context
        .map(|c| clamp_context(c, MAX_CONTEXT_CHARS))
        .unwrap_or_default()
}

/// PFML3 element order is fixed by the model card: dataset, context, glossary, input, output.
pub fn plamo_prompt(
    segs: &[Segment],
    tgt_plamo_code: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
) -> String {
    let mut b = format!("{TAG}dataset<|plamo:msg|>translation");
    let ctx = context_or_empty(context);
    if !ctx.is_empty() {
        b.push_str(&format!("{TAG}context<|plamo:msg|>{ctx}"));
    }
    let terms: Vec<&(String, String)> = glossary
        .iter()
        .filter(|(source, _)| !one_line(source).trim().is_empty())
        .collect();
    if !terms.is_empty() {
        b.push_str(&format!("{TAG}glossary"));
        for (source, target) in terms {
            b.push_str(&format!(
                "<|plamo:index|>{}<|plamo:item|>{}",
                one_line(source).trim(),
                one_line(target).trim()
            ));
        }
    }
    let lines: Vec<String> = segs
        .iter()
        .map(|s| format!("[{}] {}", s.id, one_line(&s.text)))
        .collect();
    b.push_str(&format!(
        "{TAG}input<|plamo:msg|>{}{TAG}output<|plamo:key|>lang<|plamo:val|>{tgt_plamo_code}<|plamo:msg|>",
        lines.join("\n")
    ));
    b
}

fn total_chars(segs: &[Segment]) -> usize {
    segs.iter().map(|s| s.text.chars().count()).sum()
}

fn max_tokens_for(segs: &[Segment]) -> usize {
    (total_chars(segs) * 4 + 64).clamp(128, 2048)
}

/// Room for a compact JSON answer; thinking models still need `reasoning_effort: none`.
fn chat_max_tokens_for(segs: &[Segment]) -> usize {
    (total_chars(segs) * 6 + 256).clamp(256, 4096)
}

/// Body for `/v1/completions` with the PLaMo prompt.
pub fn plamo_request_body(model: &str, prompt: &str, segs: &[Segment]) -> Value {
    json!({
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens_for(segs),
        "stop": PLAMO_STOP,
        "stream": false,
    })
}

fn chat_system_prompt(
    src_name: &str,
    tgt_name: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
) -> String {
    let mut b = format!(
        "You translate manga/comic dialogue from {src_name} to {tgt_name}. \
         Translate every item; keep the same ids. \
         Be natural and concise, like a published translation. \
         Keep names and honorifics (-san, -kun). \
         Short sound effects get a short {tgt_name} equivalent. \
         Keep every ¶ mark where it belongs in the translation; it separates the parts of one speech bubble. \
         Output compact single-line JSON only, no code fence, no explanation: \
         {{\"t\":[{{\"id\":<number>,\"text\":\"<translation>\"}}]}}"
    );
    let ctx = context_or_empty(context);
    if !ctx.is_empty() {
        b.push_str(&format!(
            "\nContext from the previous page (reference only, do not translate): {ctx}"
        ));
    }
    let terms: Vec<String> = glossary
        .iter()
        .filter(|(source, _)| !source.trim().is_empty())
        .map(|(source, target)| {
            format!("{} => {}", one_line(source).trim(), one_line(target).trim())
        })
        .collect();
    if !terms.is_empty() {
        b.push_str(&format!(
            "\nGlossary, always use these translations: {}",
            terms.join("; ")
        ));
    }
    b
}

fn chat_user_prompt(segs: &[Segment]) -> String {
    let items: Vec<Value> = segs
        .iter()
        .map(|s| json!({ "id": s.id, "text": s.text }))
        .collect();
    json!({ "items": items }).to_string()
}

/// Options of [`chat_request_body`] that come from the translator settings.
#[derive(Debug, Clone, Copy)]
pub struct ChatOptions {
    /// Ask for `response_format: json_object`.
    pub json_mode: bool,
    /// Send `reasoning_effort: "none"` so thinking models answer.
    pub disable_thinking: bool,
}

/// Body for `/v1/chat/completions`.
pub fn chat_request_body(
    model: &str,
    segs: &[Segment],
    src_name: &str,
    tgt_name: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
    opts: ChatOptions,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": chat_system_prompt(src_name, tgt_name, context, glossary)},
            {"role": "user", "content": chat_user_prompt(segs)},
        ],
        "temperature": 0.2,
        "max_tokens": chat_max_tokens_for(segs),
        "stream": false,
    });
    if opts.disable_thinking {
        body["reasoning_effort"] = json!("none");
    }
    if opts.json_mode {
        body["response_format"] = json!({"type": "json_object"});
    }
    body
}

fn numbered_instructions(
    src_name: &str,
    tgt_name: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
) -> String {
    let mut b = format!(
        "Translate manga/comic dialogue from {src_name} to {tgt_name}. \
         Be natural and concise, like a published translation. \
         Keep names and honorifics (-san, -kun). \
         Short sound effects get a short {tgt_name} equivalent. \
         Keep every ¶ mark where it belongs in the translation; it separates the parts of one speech bubble. \
         Output only one `[id] translation` line per input item, keeping the exact `[id]` prefix, with no extra commentary."
    );
    let ctx = context_or_empty(context);
    if !ctx.is_empty() {
        b.push_str(&format!(
            "\nContext from the previous page (reference only, do not translate): {ctx}"
        ));
    }
    let terms: Vec<String> = glossary
        .iter()
        .filter(|(source, _)| !source.trim().is_empty())
        .map(|(source, target)| {
            format!("{} => {}", one_line(source).trim(), one_line(target).trim())
        })
        .collect();
    if !terms.is_empty() {
        b.push_str(&format!(
            "\nGlossary, always use these translations: {}",
            terms.join("; ")
        ));
    }
    b
}

fn numbered_lines_input(segs: &[Segment]) -> String {
    segs.iter()
        .map(|s| format!("[{}] {}", s.id, one_line(&s.text)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Body for `/v1/chat/completions` using numbered `[id] text` lines instead of JSON.
pub fn index_request_body(
    model: &str,
    segs: &[Segment],
    src_name: &str,
    tgt_name: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
    disable_thinking: bool,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": numbered_instructions(src_name, tgt_name, context, glossary)},
            {"role": "user", "content": numbered_lines_input(segs)},
        ],
        "temperature": 0.2,
        "max_tokens": chat_max_tokens_for(segs),
        "stream": false,
    });
    if disable_thinking {
        body["reasoning_effort"] = json!("none");
    }
    body
}

/// Body for `/v1/chat/completions` tailored for Gemma / TranslateGemma (single user message, no system role).
pub fn gemma_request_body(
    model: &str,
    segs: &[Segment],
    src_name: &str,
    tgt_name: &str,
    context: Option<&str>,
    glossary: &[(String, String)],
    disable_thinking: bool,
) -> Value {
    let prompt = format!(
        "{}\n\nInput:\n{}",
        numbered_instructions(src_name, tgt_name, context, glossary),
        numbered_lines_input(segs)
    );
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "top_p": 0.95,
        "max_tokens": chat_max_tokens_for(segs),
        "stream": false,
    });
    if disable_thinking {
        body["reasoning_effort"] = json!("none");
    }
    body
}

/// Parses `[id] text` lines (continuation lines are joined); `ids` drops ids nobody asked for.
pub fn parse_numbered_lines(out: &str, ids: Option<&[usize]>) -> BTreeMap<usize, String> {
    let cut = [out.find(TAG), out.find(BOS)]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(out.len());
    let text = &out[..cut];

    let mut result: BTreeMap<usize, String> = BTreeMap::new();
    let mut current: Option<usize> = None;
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if let Some((id, rest)) = numbered_line(line) {
            current = Some(id);
            result.insert(id, rest.trim().to_owned());
        } else if let Some(cur) = current
            && !line.trim().is_empty()
        {
            let prev = result.entry(cur).or_default();
            if prev.is_empty() {
                *prev = line.trim().to_owned();
            } else {
                prev.push(' ');
                prev.push_str(line.trim());
            }
        }
    }
    if result.is_empty()
        && let Some(&[only_id]) = ids
    {
        let fallback = text.trim();
        if !fallback.is_empty() {
            result.insert(only_id, fallback.to_owned());
        }
    }
    finish(result, ids)
}

/// Matches `^\s*\[(\d+)\]\s*(.*)$`.
fn numbered_line(line: &str) -> Option<(usize, &str)> {
    let rest = line.trim_start().strip_prefix('[')?;
    let close = rest.find(']')?;
    let digits = &rest[..close];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let id = digits.parse().ok()?;
    Some((id, rest[close + 1..].trim_start()))
}

fn finish(raw: BTreeMap<usize, String>, ids: Option<&[usize]>) -> BTreeMap<usize, String> {
    raw.into_iter()
        .filter(|(id, text)| !text.is_empty() && ids.is_none_or(|ids| ids.contains(id)))
        .collect()
}

/// Removes `<think>…</think>` blocks (an unclosed one stays).
fn strip_think(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<think>") {
        let after = &rest[start + "<think>".len()..];
        let Some(end) = after.find("</think>") else {
            break;
        };
        out.push_str(&rest[..start]);
        rest = &after[end + "</think>".len()..];
    }
    out.push_str(rest);
    out
}

/// Removes ```` ``` ```` and ```` ```json ```` (case-insensitive) fences.
fn strip_fences(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("```") {
        out.push_str(&rest[..i]);
        rest = &rest[i + 3..];
        if rest
            .get(..4)
            .is_some_and(|t| t.eq_ignore_ascii_case("json"))
        {
            rest = &rest[4..];
        }
    }
    out.push_str(rest);
    out
}

/// Parses a chat answer: JSON in several shapes, falling back to `[id] text` lines.
pub fn parse_chat_json(content: &str, ids: Option<&[usize]>) -> BTreeMap<usize, String> {
    let cleaned = strip_fences(&strip_think(content)).trim().to_owned();
    let result = decode_json_payload(&cleaned)
        .map(|v| entries_from(&v))
        .unwrap_or_default();
    if result.is_empty() {
        return parse_numbered_lines(&cleaned, ids);
    }
    finish(result, ids)
}

fn decode_json_payload(s: &str) -> Option<Value> {
    let first = [s.find('{'), s.find('[')].into_iter().flatten().min()?;
    let last = [s.rfind('}'), s.rfind(']')].into_iter().flatten().max()?;
    if last <= first {
        return None;
    }
    serde_json::from_str(&s[first..=last]).ok()
}

fn entries_from(decoded: &Value) -> BTreeMap<usize, String> {
    let mut out = BTreeMap::new();
    match decoded {
        Value::Array(list) => from_list(list, &mut out),
        Value::Object(map) => {
            let wrapped = ["t", "items", "translations"]
                .iter()
                .filter_map(|k| map.get(*k))
                .find(|v| !v.is_null());
            match wrapped {
                Some(Value::Array(list)) => from_list(list, &mut out),
                _ => {
                    for (k, v) in map {
                        if let (Ok(id), Value::String(text)) = (k.trim().parse::<usize>(), v) {
                            out.insert(id, text.trim().to_owned());
                        }
                    }
                }
            }
        }
        _ => {}
    }
    out
}

fn from_list(list: &[Value], out: &mut BTreeMap<usize, String>) {
    for item in list {
        let Value::Object(m) = item else { continue };
        let text = m
            .get("text")
            .filter(|v| !v.is_null())
            .or_else(|| m.get("translation"));
        if let (Some(id), Some(Value::String(text))) = (m.get("id").and_then(parse_id), text) {
            out.insert(id, text.trim().to_owned());
        }
    }
}

fn parse_id(v: &Value) -> Option<usize> {
    match v {
        Value::Number(n) => n
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .or_else(|| n.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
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
    fn plamo_prompt_layout() {
        let segs = [seg(1, "こんにちは\n世界"), seg(2, "ok")];
        let p = plamo_prompt(
            &segs,
            "en",
            Some("prev <|x|> page"),
            &[("先輩".into(), "senpai".into()), (" ".into(), "x".into())],
        );
        assert_eq!(
            p,
            "<|plamo:tag|>dataset<|plamo:msg|>translation\
             <|plamo:tag|>context<|plamo:msg|>prev  x|> page\
             <|plamo:tag|>glossary<|plamo:index|>先輩<|plamo:item|>senpai\
             <|plamo:tag|>input<|plamo:msg|>[1] こんにちは 世界\n[2] ok\
             <|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>"
        );
    }

    #[test]
    fn clamp_keeps_tail() {
        assert_eq!(clamp_context("  a\nb  ", 10), "a b");
        assert_eq!(clamp_context("abcdef", 3), "def");
    }

    #[test]
    fn chat_body_options() {
        let segs = [seg(7, "やあ")];
        let on = chat_request_body(
            "m",
            &segs,
            "Japanese",
            "English",
            None,
            &[],
            ChatOptions {
                json_mode: true,
                disable_thinking: true,
            },
        );
        assert_eq!(on["reasoning_effort"], "none");
        assert_eq!(on["response_format"]["type"], "json_object");
        assert_eq!(
            on["messages"][1]["content"],
            r#"{"items":[{"id":7,"text":"やあ"}]}"#
        );
        assert!(
            on["messages"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with("You translate manga/comic dialogue from Japanese to English. ")
        );
        let off = chat_request_body(
            "m",
            &segs,
            "Japanese",
            "English",
            None,
            &[("a".into(), "b".into())],
            ChatOptions {
                json_mode: false,
                disable_thinking: false,
            },
        );
        assert!(off.get("reasoning_effort").is_none());
        assert!(off.get("response_format").is_none());
        assert!(
            off["messages"][0]["content"]
                .as_str()
                .unwrap()
                .ends_with("\nGlossary, always use these translations: a => b")
        );
    }

    #[test]
    fn numbered_lines_roundtrip() {
        let out = "[1] Hello\n[2] a\nb\n\n[3]\n[9] extra<|plamo:tag|>[4] cut";
        let all = parse_numbered_lines(out, None);
        assert_eq!(all.get(&1).map(String::as_str), Some("Hello"));
        assert_eq!(all.get(&2).map(String::as_str), Some("a b"));
        assert!(!all.contains_key(&3), "empty text is dropped");
        assert!(all.contains_key(&9));
        assert!(!all.contains_key(&4), "text after a tag is cut");
        let some = parse_numbered_lines(out, Some(&[1, 2]));
        assert_eq!(some.len(), 2);
        let single = parse_numbered_lines("I won't look!!", Some(&[7]));
        assert_eq!(single.get(&7).map(String::as_str), Some("I won't look!!"));
    }

    #[test]
    fn chat_json_shapes() {
        let wrapped = "Sure!\n```json\n{\"t\":[{\"id\":1,\"text\":\" Hi \"},{\"id\":\"2\",\"translation\":\"Yo\"}]}\n```\nbye";
        let r = parse_chat_json(wrapped, Some(&[1, 2, 3]));
        assert_eq!(r.get(&1).map(String::as_str), Some("Hi"));
        assert_eq!(r.get(&2).map(String::as_str), Some("Yo"));
        // Missing id 3 stays absent.
        assert_eq!(r.len(), 2);

        let map = r#"<think>x {"1":"no"} y</think>{"1":"A","2":"B"}"#;
        let r = parse_chat_json(map, None);
        assert_eq!(r.len(), 2);
        assert_eq!(r[&2], "B");

        let list = r#"[{"id":5,"text":"Z"}]"#;
        assert_eq!(parse_chat_json(list, None)[&5], "Z");

        let ids_filter = parse_chat_json(
            r#"{"t":[{"id":1,"text":"a"},{"id":99,"text":"b"}]}"#,
            Some(&[1]),
        );
        assert_eq!(ids_filter.len(), 1);
    }

    #[test]
    fn chat_json_falls_back_to_lines() {
        let r = parse_chat_json("[1] one\n[2] two", None);
        assert_eq!(r.len(), 2);
        assert!(parse_chat_json("no idea", None).is_empty());
    }
}
