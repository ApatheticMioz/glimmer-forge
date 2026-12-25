//! Compiled Zero-Alloc Muse ATEM Chat Template Renderer + Incremental Message Chunking,
//! Multi-Segment Schema-Aware `<atem:function_calls>` Parser, Chunk-Safe Streaming State Machine,
//! and Fast Top-64 JSON Grammar Mask.
//!
//! Matches Meta Muse Glimmer 1.5's GGUF `tokenizer.chat_template` without quadratic Jinja stalls.

use base64::Engine as _;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value, // String or Array of {type: "text"|"image_url"|"tool_use"|"tool_result", ...}
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub enum PromptPart {
    TextChunk(String),
    ImageBytes(Vec<u8>),
}

const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// GGUF fallback IDs for Muse control pieces, used only when
/// `tokenizer.piece_id(...)` does not resolve a piece dynamically.
pub const MUSE_FALLBACK_EOM_ID: u32 = 200007;
pub const MUSE_FALLBACK_EOT_ID: u32 = 200008;
pub const MUSE_FALLBACK_START_ID: u32 = 200022;
pub const MUSE_FALLBACK_MESSAGE_ID: u32 = 200023;

/// Real special-token IDs for Muse channel control pieces.
///
/// Channel segmentation (`parse_assistant_tokens_ex`) and streaming routing
/// (`MuseStreamParser::push_token`) match on these IDs only. A piece whose
/// *text* looks like a control marker but whose ID differs is ordinary BPE
/// text and never splits a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MuseControlIds {
    pub start: Option<u32>,
    pub message: Option<u32>,
    pub eom: Option<u32>,
    pub eot: Option<u32>,
}

impl MuseControlIds {
    /// IDs from the GGUF fallback table above (no tokenizer lookup).
    pub fn fallback() -> Self {
        Self {
            start: Some(MUSE_FALLBACK_START_ID),
            message: Some(MUSE_FALLBACK_MESSAGE_ID),
            eom: Some(MUSE_FALLBACK_EOM_ID),
            eot: Some(MUSE_FALLBACK_EOT_ID),
        }
    }

    /// Resolve dynamically through a `piece_id`-style lookup, falling back
    /// to the GGUF constants when a piece is absent from the vocabulary.
    pub fn resolve_from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<u32>,
    {
        Self {
            start: lookup("<|start|>").or(Some(MUSE_FALLBACK_START_ID)),
            message: lookup("<|message|>").or(Some(MUSE_FALLBACK_MESSAGE_ID)),
            eom: lookup("<|eom|>").or(Some(MUSE_FALLBACK_EOM_ID)),
            eot: lookup("<|eot|>").or(Some(MUSE_FALLBACK_EOT_ID)),
        }
    }

    /// Resolve all four control pieces from a tokenizer's vocabulary.
    pub fn from_tokenizer(tok: &crate::tokenizer::Tokenizer) -> Self {
        Self::resolve_from_lookup(|s| tok.piece_id(s))
    }

    /// True when `id` is any of the four control IDs.
    #[allow(dead_code)]
    pub fn is_control(&self, id: u32) -> bool {
        self.start == Some(id)
            || self.message == Some(id)
            || self.eom == Some(id)
            || self.eot == Some(id)
    }
}

/// Neutralize structural control markers and bare media placeholders in caller-supplied text
/// (matches Meta Muse Glimmer 1.5 GGUF `esc()` macro so reading source files with `<|eot|>` cannot hijack turns).
fn esc_text(value: &str) -> String {
    if !value.contains("<|") && !value.contains("<image>") && !value.contains("<video>") {
        return value.to_string();
    }
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(value: &str) -> String {
    esc_text(value).replace(['\r', '\n'], " ")
}

fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Extract text + any inline base64 images from an OpenAI/Anthropic message `content` field.
fn extract_content_parts(content: &Value, out: &mut Vec<PromptPart>, cur_text: &mut String) {
    match content {
        Value::String(s) => cur_text.push_str(&esc_text(s)),
        Value::Array(arr) => {
            for item in arr {
                let typ = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match typ {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            cur_text.push_str(&esc_text(t));
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = item
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if let Some(b64) = decode_data_uri_base64(url) {
                            if !cur_text.is_empty() {
                                out.push(PromptPart::TextChunk(std::mem::take(cur_text)));
                            }
                            out.push(PromptPart::ImageBytes(b64));
                        }
                    }
                    "image" => {
                        // Anthropic format: {type:"image", source:{type:"base64", data:"..."}}
                        if let Some(data) = item
                            .get("source")
                            .and_then(|s| s.get("data"))
                            .and_then(|v| v.as_str())
                        {
                            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(data.trim()) {
                                if !cur_text.is_empty() {
                                    out.push(PromptPart::TextChunk(std::mem::take(cur_text)));
                                }
                                out.push(PromptPart::ImageBytes(bytes));
                            }
                        }
                    }
                    // Handled structurally by assistant/user role loops
                    "thinking" | "tool_use" | "tool_result" => {}
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn decode_data_uri_base64(url: &str) -> Option<Vec<u8>> {
    if let Some(idx) = url.find("base64,") {
        let raw = &url[idx + 7..];
        base64::engine::general_purpose::STANDARD.decode(raw.trim()).ok()
    } else if std::env::var("GLIMMER_ALLOW_LOCAL_FILES").ok().as_deref() == Some("1") {
        if url.starts_with("file://") {
            std::fs::read(url.trim_start_matches("file://")).ok()
        } else if std::path::Path::new(url).exists() {
            std::fs::read(url).ok()
        } else {
            None
        }
    } else {
        None
    }
}

fn render_atem_call(name: &str, args: &Value, buf: &mut String) {
    buf.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    buf.push_str(&esc_attr(name));
    buf.push_str("\">\n");
    if let Some(obj) = args.as_object() {
        for (k, v) in obj {
            buf.push_str("<atem:parameter name=\"");
            buf.push_str(&esc_attr(k));
            buf.push_str("\">");
            match v {
                Value::Bool(true) => buf.push_str("true"),
                Value::Bool(false) => buf.push_str("false"),
                Value::Null => buf.push_str("null"),
                Value::String(sv) => buf.push_str(&esc_text(sv)),
                Value::Number(n) => buf.push_str(&n.to_string()),
                Value::Array(_) | Value::Object(_) => {
                    if let Ok(js) = serde_json::to_string(v) {
                        buf.push_str(&esc_text(&js));
                    }
                }
            }
            buf.push_str("</atem:parameter>\n");
        }
    }
    buf.push_str("</atem:invoke>\n</atem:function_calls>");
}

fn format_fn_line(name: &str, desc: &str, params: Option<&Value>, deferred: bool) -> String {
    let name_js = esc_text(&serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into()));
    if deferred {
        let d_full = if desc.is_empty() {
            "[deferred: use tool_search to load full schema]".to_string()
        } else {
            format!("{} [deferred: use tool_search to load full schema]", desc)
        };
        let desc_js = esc_text(&serde_json::to_string(&d_full).unwrap_or_else(|_| "\"\"".into()));
        return format!(
            "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
            name_js, desc_js
        );
    }
    let desc_js = esc_text(&serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into()));
    let p_str = match params {
        Some(Value::Object(m)) if m.is_empty() => {
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
        }
        Some(Value::Object(m)) if !m.contains_key("additionalProperties") => {
            let mut raw = serde_json::to_string(m).unwrap_or_else(|_| "{}".into());
            if raw.ends_with('}') {
                raw.pop();
                raw.push_str(", \"additionalProperties\": false}");
            }
            raw
        }
        Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
        None => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        name_js,
        desc_js,
        esc_text(&p_str)
    )
}

/// Format OpenAI (`{type:"function", function:{name,description,parameters}}`),
/// Anthropic (`{name, description, input_schema}`), or namespace tool definitions
/// into Meta Muse Glimmer 1.5's exact GGUF ATEM schema (including parallel tool-call rules).
fn render_tools_block(tools: &[Value]) -> String {
    let mut s = String::with_capacity(tools.len() * 384 + 1400);
    s.push_str("\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");

    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;

    for tool in tools {
        if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns_name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let ns_desc = tool.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let ns_deferred = tool.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
            let members = tool.get("tools").and_then(|v| v.as_array());
            let d_meta = if ns_deferred {
                if ns_desc.is_empty() {
                    "[deferred: use tool_search to discover functions]".to_string()
                } else {
                    format!("{} [deferred: use tool_search to discover functions]", ns_desc)
                }
            } else {
                ns_desc.to_string()
            };
            let ns_name_js = esc_text(&serde_json::to_string(ns_name).unwrap_or_else(|_| "\"\"".into()));
            let d_meta_js = esc_text(&serde_json::to_string(&d_meta).unwrap_or_else(|_| "\"\"".into()));
            if ns_deferred {
                meta.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}",
                    ns_name_js, d_meta_js
                ));
            } else {
                meta.push_str(&format!(
                    "\n{{\"name\": {}, \"description\": {}}}",
                    ns_name_js, d_meta_js
                ));
            }
            if let Some(mems) = members {
                let any_def = mems.iter().any(|m| {
                    let f = m.get("function").unwrap_or(m);
                    f.get("defer_loading").and_then(|v| v.as_bool()) != Some(false)
                });
                let any_eager = mems.iter().any(|m| {
                    let f = m.get("function").unwrap_or(m);
                    f.get("defer_loading").and_then(|v| v.as_bool()) == Some(false)
                });
                for m in mems {
                    let f = m.get("function").unwrap_or(m);
                    let eager = any_def && any_eager && f.get("defer_loading").and_then(|v| v.as_bool()) == Some(false);
                    if !ns_deferred || eager {
                        let fname = format!("{}.{}", ns_name, f.get("name").and_then(|v| v.as_str()).unwrap_or(""));
                        let fdesc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let fparams = f.get("parameters").or_else(|| f.get("input_schema"));
                        let is_def = if ns_deferred {
                            !eager
                        } else {
                            f.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false)
                        };
                        fns.push_str(&format_fn_line(&fname, fdesc, fparams, is_def));
                    }
                }
            }
        } else {
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let f = tool.get("function").unwrap_or(tool);
            let fname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let fdesc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let fparams = f.get("parameters").or_else(|| f.get("input_schema"));
            let is_def = f.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
            fns.push_str(&format_fn_line(fname, fdesc, fparams, is_def));
        }
    }

    s.push_str("// Tool metadata");
    s.push_str(&meta);
    s.push_str("\n// Function schemas");
    s.push_str(&fns);
    s.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    let mut s = String::with_capacity(512);
    s.push_str("\n\nUse the appropriate recipient for each message:\n\n");
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            let mut first_loose: Option<String> = None;
            let mut tool_recs: Vec<String> = Vec::new();
            for tool in tlist {
                if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                    if let Some(n) = tool.get("name").and_then(|v| v.as_str()) {
                        let rec = format!("{}.*", n);
                        if !tool_recs.contains(&rec) {
                            tool_recs.push(rec);
                        }
                    }
                } else if first_loose.is_none() {
                    let f = tool.get("function").unwrap_or(tool);
                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                        if !n.is_empty() {
                            first_loose = Some(n.to_string());
                            tool_recs.push(format!("[func_name] (e.g., {})", n));
                        }
                    }
                }
            }
            tool_recs.sort();
            tool_recs.dedup();
            for r in tool_recs {
                recipients.push(format!("\"{}\"", esc_header(&r)));
            }
            s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }

    recipients.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    s.push_str(&recipients.join(", "));
    s.push('.');
    s
}

/// Build a `tool_call_id -> function_name` lookup across all assistant messages in the conversation
/// so `role == "tool"` and Anthropic `tool_result` messages always render the real tool name!
fn build_tool_id_map(messages: &[ChatMessage]) -> FxHashMap<String, String> {
    let mut map = FxHashMap::default();
    for m in messages {
        if m.role != "assistant" {
            continue;
        }
        if let Some(ref tcs) = m.tool_calls {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| v.as_str());
                let f = tc.get("function").unwrap_or(tc);
                let name = f.get("name").and_then(|v| v.as_str());
                if let (Some(i), Some(n)) = (id, name) {
                    if !i.is_empty() && !n.is_empty() {
                        map.insert(i.to_string(), n.to_string());
                    }
                }
            }
        }
        if let Value::Array(arr) = &m.content {
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                    if let (Some(i), Some(n)) = (
                        item.get("id").and_then(|v| v.as_str()),
                        item.get("name").and_then(|v| v.as_str()),
                    ) {
                        if !i.is_empty() && !n.is_empty() {
                            map.insert(i.to_string(), n.to_string());
                        }
                    }
                }
            }
        }
    }
    map
}

use std::collections::VecDeque;

/// Bounded LRU-ish cache mapping a normalized assistant turn fingerprint to the exact raw
/// Muse segment stream generated by the model (without the opening `<|start|>assistant to=...<|message|>`
/// header or trailing `<|eot|>`/`<|eom|>`). Guarantees 100% token-identical Radix KV prefix reuse
/// across turns even when OpenAI `ChatMessage` is lossy (e.g. `to=tool` vs `to=<func_name>`,
/// `<|eot|>` vs `<|eom|>` after `to=self`, whitespace trimming, or JSON formatting differences).
pub const RAW_TURN_CACHE_MAX_ENTRIES: usize = 256;
pub const RAW_TURN_CACHE_MAX_ENTRY_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct RawTurnEntry {
    pub started_in_thinking: bool,
    pub raw: String,
}

#[derive(Debug, Default)]
pub struct RawTurnCache {
    map: FxHashMap<u64, RawTurnEntry>,
    order: VecDeque<u64>,
}

impl RawTurnCache {
    pub fn get(&self, key: u64) -> Option<&RawTurnEntry> {
        self.map.get(&key)
    }

    pub fn insert(&mut self, key: u64, entry: RawTurnEntry) {
        if entry.raw.is_empty() || entry.raw.len() > RAW_TURN_CACHE_MAX_ENTRY_BYTES {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key) {
            e.insert(entry);
            return;
        }
        while self.order.len() >= RAW_TURN_CACHE_MAX_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(key);
        self.map.insert(key, entry);
    }
}

#[inline]
fn hash_bytes(h: &mut u64, b: &[u8]) {
    let len = b.len() as u64;
    for &x in &len.to_le_bytes() {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Deterministic fingerprint of an assistant turn's OpenAI/Anthropic visible fields:
/// `(reasoning_content, plain_body_text, [(tool_name, tool_arguments_json), ...])`.
pub fn assistant_turn_fingerprint(
    reasoning: &str,
    content: &str,
    calls: &[(String, String)],
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    hash_bytes(&mut h, b"r:");
    hash_bytes(&mut h, reasoning.as_bytes());
    hash_bytes(&mut h, b"c:");
    hash_bytes(&mut h, content.as_bytes());
    hash_bytes(&mut h, b"t:");
    hash_bytes(&mut h, &(calls.len() as u64).to_le_bytes());
    for (name, args) in calls {
        hash_bytes(&mut h, name.as_bytes());
        hash_bytes(&mut h, args.as_bytes());
    }
    h
}

/// Canonical text form for `RawTurnCache` fingerprints: normalize `\r\n`/`\r` to
/// `\n`, trim leading/trailing whitespace, and collapse runs of newlines to a
/// single `\n` so `"\n\n"` segment joins and single-newline streamed joins
/// canonicalize identically.
fn canonicalize_turn_text(s: &str) -> String {
    let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len());
    let mut prev_newline = false;
    for ch in normalized.trim().chars() {
        if ch == '\n' {
            if prev_newline {
                continue;
            }
            prev_newline = true;
        } else {
            prev_newline = false;
        }
        out.push(ch);
    }
    out
}

/// Canonical form of a tool-call `arguments` JSON string: parse and re-serialize
/// with `serde_json::to_string` (which preserves key order via `preserve_order`),
/// falling back to `args.trim()` when the string is not valid JSON.
pub fn canonicalize_tool_arguments(args: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(args) {
        if let Ok(canonical) = serde_json::to_string(&value) {
            return canonical;
        }
    }
    args.trim().to_string()
}

/// ONE shared canonicalization used on both `RawTurnCache` insert
/// (`record_raw_turn` in `server.rs`) and lookup
/// (`render_muse_chat_chunks_with_replay`): canonicalize reasoning/content text,
/// normalize duplicated `X.X` tool names against `declared`, and canonicalize
/// each tool call's `arguments` JSON.
pub fn canonicalize_assistant_turn(
    reasoning: &str,
    content: &str,
    calls: &[(String, String)],
    declared: &[String],
) -> (String, String, Vec<(String, String)>) {
    (
        canonicalize_turn_text(reasoning),
        canonicalize_turn_text(content),
        calls
            .iter()
            .map(|(name, args)| {
                (
                    normalize_duplicated_tool_name(name, declared),
                    canonicalize_tool_arguments(args),
                )
            })
            .collect(),
    )
}

/// Canonical counterpart of [`assistant_turn_fingerprint`]: same hash, but over
/// [`canonicalize_assistant_turn`] output, so whitespace, line-ending,
/// segment-join, JSON-whitespace, and `X.X` → `X` differences all hit.
pub fn canonical_assistant_turn_fingerprint(
    reasoning: &str,
    content: &str,
    calls: &[(String, String)],
    declared: &[String],
) -> u64 {
    let (reasoning, content, calls) = canonicalize_assistant_turn(reasoning, content, calls, declared);
    assistant_turn_fingerprint(&reasoning, &content, &calls)
}

/// Render messages in O(N) single pass into per-message `PromptPart` chunks so `Tokenizer::encode_chunks_cached`
/// achieves O(1) warm re-tokenization even on 450K-token OpenCode conversations!
#[cfg(test)]
pub fn render_muse_chat_chunks(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_strength: u32,
) -> Vec<PromptPart> {
    render_muse_chat_chunks_with_replay(messages, tools, enable_thinking, reasoning_strength, None)
}

/// Same as `render_muse_chat_chunks`, but optionally replays exact raw Muse assistant outputs
/// from `raw_cache` so multi-turn Radix KV prefixes never diverge on lossy OpenAI round-trips.
pub fn render_muse_chat_chunks_with_replay(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_strength: u32,
    raw_cache: Option<&RawTurnCache>,
) -> Vec<PromptPart> {
    let mut parts: Vec<PromptPart> = Vec::with_capacity(messages.len() + 2);
    let tool_id_map = build_tool_id_map(messages);
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);

    // 1. Collect system prompt(s) first (or synthesize Meta Muse Glimmer 1.5 default system prompt)
    let mut sys_text = String::new();
    let mut has_sys = false;
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            if has_sys {
                sys_text.push_str("\n\n");
            }
            if let Some(s) = m.content.as_str() {
                sys_text.push_str(&esc_text(s));
            } else if let Some(arr) = m.content.as_array() {
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        sys_text.push_str(&esc_text(t));
                    }
                }
            }
            has_sys = true;
        }
    }
    let mut sys_chunk = String::with_capacity(sys_text.len() + 512);
    sys_chunk.push_str("<|start|>system<|message|>");
    if has_sys {
        if !sys_text.contains("Meta Superintelligence Labs") {
            sys_chunk.push_str("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
        }
        sys_chunk.push_str(&sys_text);
        if let Some(tlist) = tools {
            if !tlist.is_empty() {
                sys_chunk.push_str(&render_tools_block(tlist));
            }
        }
        if enable_thinking && !sys_text.to_ascii_lowercase().contains("reasoning strength:") {
            sys_chunk.push_str(&format!("\n\nReasoning strength: {}.", reasoning_strength));
        }
    } else if enable_thinking {
        sys_chunk.push_str("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
        if let Some(tlist) = tools {
            if !tlist.is_empty() {
                sys_chunk.push_str(&render_tools_block(tlist));
            }
        }
        sys_chunk.push_str(&format!("\n\nReasoning strength: {}.", reasoning_strength));
    } else {
        sys_chunk.push_str("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
        if let Some(tlist) = tools {
            if !tlist.is_empty() {
                sys_chunk.push_str(&render_tools_block(tlist));
            }
        }
    }
    // Meta Muse Glimmer 1.5 valid-recipients footer (both with AND without tools!)
    if (enable_thinking || has_tools) && !sys_text.contains("# Valid recipients:") {
        sys_chunk.push_str(&render_valid_recipients(tools));
    }
    sys_chunk.push_str("<|eot|>");
    parts.push(PromptPart::TextChunk(sys_chunk));

    // 2. Render each non-system message as its own independent cacheable chunk!
    let non_sys: Vec<&ChatMessage> = messages
        .iter()
        .filter(|m| m.role != "system" && m.role != "developer")
        .collect();

    for (idx, m) in non_sys.iter().enumerate() {
        let same_next_role = idx + 1 < non_sys.len() && non_sys[idx + 1].role == m.role;
        let end_tok = if same_next_role { "<|eom|>" } else { "<|eot|>" };
        let mut buf = String::with_capacity(256);

        match m.role.as_str() {
            "user" => {
                // Check if this Anthropic user message is purely `tool_result` blocks (or mixed!)
                let has_tool_results = m
                    .content
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .any(|it| it.get("type").and_then(|v| v.as_str()) == Some("tool_result"))
                    })
                    .unwrap_or(false);

                if has_tool_results {
                    if let Some(arr) = m.content.as_array() {
                        let mut non_tool_items = Vec::new();
                        for item in arr {
                            if item.get("type").and_then(|v| v.as_str()) == Some("tool_result") {
                                let tid = item
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("tool");
                                let tname = tool_id_map.get(tid).map(|s| s.as_str()).unwrap_or(tid);
                                buf.push_str(&format!(
                                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n",
                                    esc_header(tname),
                                    esc_attr(tname)
                                ));
                                if let Some(c) = item.get("content") {
                                    extract_content_parts(c, &mut parts, &mut buf);
                                }
                                buf.push_str("\n</tool_output><|eot|>");
                            } else {
                                non_tool_items.push(item.clone());
                            }
                        }
                        if !non_tool_items.is_empty() {
                            buf.push_str("<|start|>user<|message|>");
                            extract_content_parts(&Value::Array(non_tool_items), &mut parts, &mut buf);
                            buf.push_str("<|eot|>");
                        }
                    }
                    if !buf.is_empty() {
                        parts.push(PromptPart::TextChunk(buf));
                    }
                } else {
                    buf.push_str("<|start|>user<|message|>");
                    extract_content_parts(&m.content, &mut parts, &mut buf);
                    buf.push_str("<|eot|>");
                    parts.push(PromptPart::TextChunk(buf));
                }
            }
            "assistant" => {
                // Collect any Anthropic `thinking` and `tool_use` blocks if present
                let mut anth_thinking = String::new();
                let mut anth_tool_uses: Vec<(String, Value)> = Vec::new();
                if let Value::Array(arr) = &m.content {
                    for item in arr {
                        match item.get("type").and_then(|v| v.as_str()) {
                            Some("thinking") => {
                                if let Some(t) = item.get("thinking").and_then(|v| v.as_str()) {
                                    if !anth_thinking.is_empty() {
                                        anth_thinking.push_str("\n\n");
                                    }
                                    anth_thinking.push_str(t);
                                }
                            }
                            Some("tool_use") => {
                                let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                if !name.is_empty() {
                                    let inp = item
                                        .get("input")
                                        .cloned()
                                        .unwrap_or_else(|| serde_json::json!({}));
                                    anth_tool_uses.push((name.to_string(), inp));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                let rc_opt = m
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or(if anth_thinking.is_empty() { None } else { Some(anth_thinking.as_str()) });

                // Check if this exact assistant turn was generated by this server instance.
                // If so, replay the exact raw Muse tokens (preserving `to=tool` vs `to=<func_name>`,
                // `<|eot|>` vs `<|eom|>`, exact parameter ordering/formatting, and whitespace).
                let mut replayed = false;
                if let Some(rcache) = raw_cache {
                    let mut plain_body = String::new();
                    let mut has_image = false;
                    match &m.content {
                        Value::String(s) => plain_body.push_str(s),
                        Value::Array(arr) => {
                            for item in arr {
                                match item.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                                    "text" | "output_text" => {
                                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                                            plain_body.push_str(t);
                                        }
                                    }
                                    "image_url" | "input_image" | "image" => has_image = true,
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                    if !has_image {
                        let mut fp_calls: Vec<(String, String)> = Vec::new();
                        if let Some(ref tcs) = m.tool_calls {
                            for tc in tcs {
                                let f = tc.get("function").unwrap_or(tc);
                                let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                if name.is_empty() {
                                    continue;
                                }
                                let args_s = match f.get("arguments") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
                                    None => "{}".into(),
                                };
                                fp_calls.push((name.to_string(), args_s));
                            }
                        } else if !anth_tool_uses.is_empty() {
                            for (name, inp) in &anth_tool_uses {
                                let args_s = serde_json::to_string(inp).unwrap_or_else(|_| "{}".into());
                                fp_calls.push((name.clone(), args_s));
                            }
                        }
                        let fp = assistant_turn_fingerprint(
                            rc_opt.unwrap_or(""),
                            &plain_body,
                            &fp_calls,
                        );
                        // Exact first, then canonical (shared with record_raw_turn):
                        // whitespace / segment-join / JSON re-serialization /
                        // `X.X` -> `X` differences must not drop the replay.
                        let declared = declared_tool_names(tools);
                        let canonical_fp = canonical_assistant_turn_fingerprint(
                            rc_opt.unwrap_or(""),
                            &plain_body,
                            &fp_calls,
                            &declared,
                        );
                        let entry = rcache
                            .get(fp)
                            .or_else(|| if canonical_fp != fp { rcache.get(canonical_fp) } else { None });
                        if let Some(entry) = entry {
                            let hdr = if entry.started_in_thinking {
                                "<|start|>assistant to=self<|message|>"
                            } else {
                                "<|start|>assistant to=user<|message|>"
                            };
                            buf.push_str(hdr);
                            buf.push_str(&entry.raw);
                            buf.push_str(end_tok);
                            parts.push(PromptPart::TextChunk(std::mem::take(&mut buf)));
                            replayed = true;
                        }
                    }
                }
                if replayed {
                    continue;
                }

                // 1) Reasoning block uses `<|eom|>` (exact match to Muse's live generated stream -> 99%+ Radix KV reuse!)
                if let Some(rc) = rc_opt {
                    buf.push_str("<|start|>assistant to=self<|message|>");
                    buf.push_str(&esc_text(rc));
                    buf.push_str("<|eom|>");
                }

                // 2) Extract plain body text
                let mut body_text = String::new();
                extract_content_parts(&m.content, &mut parts, &mut body_text);

                // 3) Collect OpenAI or Anthropic tool calls
                let mut calls: Vec<(String, Value)> = Vec::new();
                if let Some(ref tcs) = m.tool_calls {
                    for tc in tcs {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        let parsed = match f.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
                            Some(v) => v.clone(),
                            None => Value::Null,
                        };
                        calls.push((name.to_string(), parsed));
                    }
                } else if !anth_tool_uses.is_empty() {
                    calls = anth_tool_uses;
                }

                if !calls.is_empty() {
                    if !body_text.is_empty() {
                        buf.push_str("<|start|>assistant to=commentary<|message|>");
                        buf.push_str(&body_text);
                        buf.push_str("<|eom|>");
                    }
                    let n_calls = calls.len();
                    for (ci, (name, args)) in calls.iter().enumerate() {
                        buf.push_str("<|start|>assistant to=");
                        buf.push_str(&esc_header(name));
                        buf.push_str("<|message|>");
                        render_atem_call(name, args, &mut buf);
                        buf.push_str(if ci + 1 == n_calls { end_tok } else { "<|eom|>" });
                    }
                } else {
                    buf.push_str("<|start|>assistant to=user<|message|>");
                    buf.push_str(&body_text);
                    buf.push_str("<|eot|>");
                }
                parts.push(PromptPart::TextChunk(buf));
            }
            "tool" => {
                let tname = m
                    .name
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        m.tool_call_id
                            .as_deref()
                            .and_then(|id| tool_id_map.get(id).map(|s| s.as_str()))
                    })
                    .or(m.tool_call_id.as_deref())
                    .unwrap_or("tool");
                buf.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n",
                    esc_header(tname),
                    esc_attr(tname)
                ));
                extract_content_parts(&m.content, &mut parts, &mut buf);
                buf.push_str("\n</tool_output><|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
            other => {
                buf.push_str(&format!("<|start|>{}<|message|>", esc_header(other)));
                extract_content_parts(&m.content, &mut parts, &mut buf);
                buf.push_str("<|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
        }
    }

    // 3. Generation prompt header: reasoning ON opens `assistant to=self`, reasoning OFF opens `assistant to=user`
    if enable_thinking {
        parts.push(PromptPart::TextChunk("<|start|>assistant to=self<|message|>".to_string()));
    } else {
        parts.push(PromptPart::TextChunk("<|start|>assistant to=user<|message|>".to_string()));
    }
    parts
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // Valid JSON object string
}

#[derive(Debug, Clone)]
pub struct ParsedAssistantOutput {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Expected JSONSchema parameter type for schema-aware ATEM parameter decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamSchemaKind {
    StringOnly,
    NumberOrInt,
    Boolean,
    JsonStructured,
    Any,
}

fn build_param_schema_map(tools: Option<&[Value]>) -> FxHashMap<(String, String), ParamSchemaKind> {
    let mut map = FxHashMap::default();
    let Some(tlist) = tools else {
        return map;
    };

    let mut register_fn = |fname: &str, f: &Value| {
        let params = f.get("parameters").or_else(|| f.get("input_schema"));
        let Some(props) = params.and_then(|p| p.get("properties")).and_then(|v| v.as_object()) else {
            return;
        };
        for (pname, pschema) in props {
            let kind = classify_param_schema(pschema);
            map.insert((fname.to_string(), pname.clone()), kind);
        }
    };

    for tool in tlist {
        if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(mems) = tool.get("tools").and_then(|v| v.as_array()) {
                for m in mems {
                    let f = m.get("function").unwrap_or(m);
                    let mname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if !mname.is_empty() {
                        register_fn(&format!("{}.{}", ns, mname), f);
                        register_fn(mname, f);
                    }
                }
            }
        } else {
            let f = tool.get("function").unwrap_or(tool);
            if let Some(fname) = f.get("name").and_then(|v| v.as_str()) {
                if !fname.is_empty() {
                    register_fn(fname, f);
                }
            }
        }
    }
    map
}

fn classify_param_schema(schema: &Value) -> ParamSchemaKind {
    if let Some(t) = schema.get("type") {
        match t {
            Value::String(s) => match s.as_str() {
                "string" => return ParamSchemaKind::StringOnly,
                "integer" | "number" => return ParamSchemaKind::NumberOrInt,
                "boolean" => return ParamSchemaKind::Boolean,
                "array" | "object" => return ParamSchemaKind::JsonStructured,
                _ => return ParamSchemaKind::Any,
            },
            Value::Array(arr) => {
                let non_null: Vec<&str> = arr
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter(|&s| s != "null")
                    .collect();
                if non_null.len() == 1 {
                    return match non_null[0] {
                        "string" => ParamSchemaKind::StringOnly,
                        "integer" | "number" => ParamSchemaKind::NumberOrInt,
                        "boolean" => ParamSchemaKind::Boolean,
                        "array" | "object" => ParamSchemaKind::JsonStructured,
                        _ => ParamSchemaKind::Any,
                    };
                }
            }
            _ => {}
        }
    }
    ParamSchemaKind::Any
}

/// Decode an `<atem:parameter>` raw body without ever stripping leading/trailing whitespace on strings!
fn decode_atem_param_value(raw_val: &str, kind: ParamSchemaKind) -> Value {
    match kind {
        ParamSchemaKind::StringOnly => Value::String(raw_val.to_string()),
        ParamSchemaKind::Boolean => {
            let t = raw_val.trim();
            match t {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                "null" => Value::Null,
                _ => Value::String(raw_val.to_string()),
            }
        }
        ParamSchemaKind::NumberOrInt => {
            let t = raw_val.trim();
            if t == "null" {
                return Value::Null;
            }
            if let Ok(v) = serde_json::from_str::<Value>(t) {
                if v.is_number() {
                    return v;
                }
            }
            Value::String(raw_val.to_string())
        }
        ParamSchemaKind::JsonStructured => {
            let t = raw_val.trim();
            if let Ok(v) = serde_json::from_str::<Value>(t) {
                if v.is_object() || v.is_array() || v.is_null() {
                    return v;
                }
            }
            Value::String(raw_val.to_string())
        }
        ParamSchemaKind::Any => {
            // Preserve exact whitespace on strings; only parse unambiguous JSON structures/scalars
            let t = raw_val.trim();
            if t.is_empty() {
                return Value::String(raw_val.to_string());
            }
            // If raw_val itself has leading/trailing spaces around non-bracket text, treat as string!
            let starts_struct = t.starts_with('{') || t.starts_with('[');
            if starts_struct {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    return v;
                }
            } else if raw_val == t {
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v.is_boolean() || v.is_number() || v.is_null() {
                        return v;
                    }
                }
            }
            Value::String(raw_val.to_string())
        }
    }
}

#[allow(dead_code)]
fn strip_segment_control_tokens(s: &str) -> String {
    let mut out = s;
    if let Some(p) = out.find("<|eot|>") {
        out = &out[..p];
    }
    if let Some(p) = out.find("<|end_of_text|>") {
        out = &out[..p];
    }
    out.replace("<|eom|>", "")
}

/// Extract all `<atem:invoke ...>...</atem:invoke>` blocks inside an ATEM calls block.
pub fn normalize_duplicated_tool_name(name: &str, declared: &[String]) -> String {
    if declared.iter().any(|d| d.as_str() == name) {
        return name.to_string();
    }
    if let Some((prefix, suffix)) = name.split_once('.') {
        if !prefix.is_empty() && prefix == suffix && declared.iter().any(|d| d.as_str() == prefix) {
            return prefix.to_string();
        }
    }
    name.to_string()
}

pub fn declared_tool_names(tools: Option<&[Value]>) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let Some(tlist) = tools else {
        return names;
    };
    for tool in tlist {
        if tool.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = tool.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(members) = tool.get("tools").and_then(|v| v.as_array()) {
                for m in members {
                    let f = m.get("function").unwrap_or(m);
                    if let Some(mname) = f.get("name").and_then(|v| v.as_str()) {
                        if !ns.is_empty() {
                            let qualified = format!("{}.{}", ns, mname);
                            if !names.contains(&qualified) {
                                names.push(qualified);
                            }
                        }
                        if !names.iter().any(|n| n == mname) {
                            names.push(mname.to_string());
                        }
                    }
                }
            }
        } else {
            let f = tool.get("function").unwrap_or(tool);
            if let Some(fname) = f.get("name").and_then(|v| v.as_str()) {
                if !fname.is_empty() && !names.iter().any(|n| n == fname) {
                    names.push(fname.to_string());
                }
            }
        }
    }
    names
}

/// Advance past ASCII whitespace starting at byte `i` in `s`.
fn skip_ascii_ws(s: &str, mut i: usize) -> usize {
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// True when the invoke-close at byte `pos` in `s` is structural: after
/// optional ASCII whitespace the next thing is another invoke opener, a
/// calls-close, or end-of-block. Literal closes inside code strings (e.g.
/// followed by a raw-string terminator) fail this check.
fn is_structural_invoke_close_at(s: &str, pos: usize) -> bool {
    let after = skip_ascii_ws(s, pos + ATEM_INVOKE_CLOSE.len());
    after >= s.len()
        || s[after..].starts_with(ATEM_INVOKE_OPEN)
        || s[after..].starts_with(ATEM_CALLS_CLOSE)
}

/// First structural invoke-close at or after `from`, or `None` when no
/// candidate is structural (truncated turn: caller recovers to block end,
/// or falls back to the first candidate for prose-followed closes).
fn find_structural_invoke_close(block: &str, from: usize) -> Option<usize> {
    let mut cursor = from.min(block.len());
    while let Some(rel) = block[cursor..].find(ATEM_INVOKE_CLOSE) {
        let pos = cursor + rel;
        if is_structural_invoke_close_at(block, pos) {
            return Some(pos);
        }
        cursor = pos + ATEM_INVOKE_CLOSE.len();
    }
    None
}

/// First structural parameter-close at or after `from` in `inner` (an invoke
/// interior). A close is structural when, after optional ASCII whitespace,
/// the next thing is a parameter opener, a *structural* invoke-close, or
/// end-of-invoke. A close followed by `find(...)`, code, or a literal
/// invoke-close that is itself non-structural is skipped, so parameter
/// values containing code keep their full text.
fn find_structural_param_close(inner: &str, from: usize) -> Option<usize> {
    let mut cursor = from.min(inner.len());
    while let Some(rel) = inner[cursor..].find(ATEM_PARAM_CLOSE) {
        let pos = cursor + rel;
        let after = skip_ascii_ws(inner, pos + ATEM_PARAM_CLOSE.len());
        if after >= inner.len() {
            return Some(pos);
        }
        if inner[after..].starts_with(ATEM_PARAM_OPEN) {
            return Some(pos);
        }
        if inner[after..].starts_with(ATEM_INVOKE_CLOSE)
            && is_structural_invoke_close_at(inner, after)
        {
            return Some(pos);
        }
        cursor = pos + ATEM_PARAM_CLOSE.len();
    }
    None
}

/// Recipient named by a header buffer accumulated between a real start
/// control token and the following message control token, or `None` when
/// the buffer is not an `assistant to=<dest>` header.
fn recipient_from_header_text(header: &str) -> Option<String> {
    let dest = header.trim().strip_prefix("assistant to=")?.trim();
    if dest.is_empty() {
        None
    } else {
        Some(dest.to_string())
    }
}
fn extract_atem_invokes(
    block: &str,
    schema_map: &FxHashMap<(String, String), ParamSchemaKind>,
    declared: &[String],
    req_id: u64,
    call_idx: &mut usize,
    out_calls: &mut Vec<ParsedToolCall>,
) {
    let mut cursor = 0usize;
    while let Some(inv_rel) = block[cursor..].find(ATEM_INVOKE_OPEN) {
        let inv_pos = cursor + inv_rel;
        let tag_end = match block[inv_pos..].find('>') {
            Some(e) => inv_pos + e,
            None => break,
        };
        let tag_hdr = &block[inv_pos..tag_end];
        let name = normalize_duplicated_tool_name(
            &extract_xml_attr(tag_hdr, "name").unwrap_or_default(),
            declared,
        );
        // Structural invoke-close only; literal closes inside code values
        // are skipped. Fall back to the first candidate (prose-followed
        // close) or end-of-block (truncated turn) when none is structural.
        let close_pos = match find_structural_invoke_close(block, tag_end + 1) {
            Some(pos) => pos,
            None => match block[tag_end..].find(ATEM_INVOKE_CLOSE) {
                Some(rel) => tag_end + rel,
                None => block.len(),
            },
        };
        let inner = &block[tag_end + 1..close_pos];

        let mut args_map = serde_json::Map::new();
        let mut pcur = 0usize;
        while let Some(p_rel) = inner[pcur..].find(ATEM_PARAM_OPEN) {
            let p_pos = pcur + p_rel;
            let p_tag_end = match inner[p_pos..].find('>') {
                Some(e) => p_pos + e,
                None => break,
            };
            let pname = extract_xml_attr(&inner[p_pos..p_tag_end], "name").unwrap_or_default();
            match find_structural_param_close(inner, p_tag_end + 1) {
                Some(p_close) => {
                    // CRITICAL: do NOT trim `raw_val` - spaces preserved!
                    let raw_val = &inner[p_tag_end + 1..p_close];
                    let kind = schema_map
                        .get(&(name.clone(), pname.clone()))
                        .copied()
                        .unwrap_or(ParamSchemaKind::Any);
                    let jval = decode_atem_param_value(raw_val, kind);
                    if !pname.is_empty() {
                        args_map.insert(pname, jval);
                    }
                    pcur = (p_close + ATEM_PARAM_CLOSE.len()).min(inner.len());
                }
                None => {
                    // Truncated: last parameter has no closing tag before
                    // invoke-close / end-of-block. Recover its value.
                    let raw_val = &inner[p_tag_end + 1..];
                    let kind = schema_map
                        .get(&(name.clone(), pname.clone()))
                        .copied()
                        .unwrap_or(ParamSchemaKind::Any);
                    let jval = decode_atem_param_value(raw_val, kind);
                    if !pname.is_empty() {
                        args_map.insert(pname, jval);
                    }
                    break;
                }
            }
        }

        if !name.is_empty() {
            *call_idx += 1;
            let id = if req_id > 0 {
                format!("call_{}_{}", req_id, *call_idx)
            } else {
                format!("call_{}", *call_idx)
            };
            out_calls.push(ParsedToolCall {
                id,
                name,
                arguments: serde_json::to_string(&Value::Object(args_map))
                    .unwrap_or_else(|_| "{}".to_string()),
            });
        }
        cursor = if close_pos < block.len() && block[close_pos..].starts_with(ATEM_INVOKE_CLOSE) {
            (close_pos + ATEM_INVOKE_CLOSE.len()).min(block.len())
        } else {
            block.len()
        };
    }
}


/// Extract any real `<atem:function_calls>\s*<atem:invoke ...>...</atem:function_calls>` blocks
fn split_inline_atem_blocks(
    body: &str,
    has_tools: bool,
    schema_map: &FxHashMap<(String, String), ParamSchemaKind>,
    declared: &[String],
    req_id: u64,
    call_idx: &mut usize,
    out_calls: &mut Vec<ParsedToolCall>,
) -> String {
    if !has_tools || !body.contains(ATEM_CALLS_OPEN) {
        return body.to_string();
    }
    let mut clean = String::with_capacity(body.len());
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find(ATEM_CALLS_OPEN) {
        let start = cursor + rel;
        let after_open = start + ATEM_CALLS_OPEN.len();
        let trimmed_after = body[after_open..].trim_start_matches([' ', '\t', '\r', '\n']);
        if trimmed_after.starts_with(ATEM_INVOKE_OPEN) {
            clean.push_str(&body[cursor..start]);
            // Outer block runs to the LAST calls-close in the segment, so a
            // literal calls-close inside a code/markdown parameter value
            // cannot truncate the block; end-of-segment if truncated.
            let (end_content, next_cur) = match body[after_open..].rfind(ATEM_CALLS_CLOSE) {
                Some(close_rel) => (
                    after_open + close_rel,
                    after_open + close_rel + ATEM_CALLS_CLOSE.len(),
                ),
                None => (body.len(), body.len()),
            };
            extract_atem_invokes(&body[start..end_content], schema_map, declared, req_id, call_idx, out_calls);
            cursor = next_cur;
        } else {
            // Prose mention of a calls-open (no invoke follows) - keep verbatim.
            clean.push_str(&body[cursor..after_open]);
            cursor = after_open;
        }
    }
    clean.push_str(&body[cursor..]);
    clean
}


/// Multi-segment, schema-aware parser for Muse Glimmer 1.5 assistant output:
/// Separates ALL `to=self`, `to=commentary`, `to=user`, and `to=<tool_name>` segments cleanly,
/// supports parallel tool calls across consecutive `<|eom|><|start|>assistant to=...` segments,
/// Shared segment-processing core for both the string-based
/// `parse_assistant_output_ex` and the token-ID-based
/// `parse_assistant_tokens_ex`. Segment bodies arrive already bounded
/// (string path strips control substrings; token path dropped control
/// tokens by ID), so ATEM extraction here never re-splits on text.
fn parse_segments(
    segments: Vec<(String, String)>,
    has_tools: bool,
    schema_map: &FxHashMap<(String, String), ParamSchemaKind>,
    declared: &[String],
    req_id: u64,
) -> ParsedAssistantOutput {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut content_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut self_tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut call_idx = 0usize;
    let mut self_call_idx = 0usize;

    for (rec, seg) in &segments {
        match rec.as_str() {
            "self" => {
                let cleaned = split_inline_atem_blocks(
                    seg,
                    has_tools || seg.contains(ATEM_INVOKE_OPEN),
                    schema_map,
                    declared,
                    req_id,
                    &mut self_call_idx,
                    &mut self_tool_calls,
                );
                let t = cleaned.trim();
                if !t.is_empty() {
                    reasoning_parts.push(t.to_string());
                }
            }
            "commentary" | "user" => {
                let cleaned = split_inline_atem_blocks(
                    seg,
                    has_tools || seg.contains(ATEM_INVOKE_OPEN),
                    schema_map,
                    declared,
                    req_id,
                    &mut call_idx,
                    &mut tool_calls,
                );
                let t = cleaned.trim();
                if !t.is_empty() {
                    content_parts.push(t.to_string());
                }
            }
            _tool_recipient => {
                // Dedicated tool recipient -> NEVER emit to content. Bound
                // the calls block from its first open to its LAST close
                // (or end-of-segment when truncated).
                if seg.contains(ATEM_INVOKE_OPEN) {
                    let (from, to) = if let Some(open_rel) = seg.find(ATEM_CALLS_OPEN) {
                        let end = seg[open_rel..]
                            .rfind(ATEM_CALLS_CLOSE)
                            .map(|r| open_rel + r)
                            .unwrap_or(seg.len());
                        (open_rel, end)
                    } else {
                        (0, seg.len())
                    };
                    extract_atem_invokes(&seg[from..to], schema_map, declared, req_id, &mut call_idx, &mut tool_calls);
                }
            }
        }
    }

    // Only promote inline ATEM calls drafted inside `to=self` reasoning if
    // no real commentary/user/tool call was emitted (prevents duplicates).
    if tool_calls.is_empty() && !self_tool_calls.is_empty() {
        tool_calls = self_tool_calls;
    }

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n\n"))
    };
    let content = content_parts.join("\n\n");

    ParsedAssistantOutput { reasoning, content, tool_calls }
}

/// Multi-segment, schema-aware parser for Muse Glimmer 1.5 assistant
/// output (string form, kept for backwards compatibility). Splits on
/// header text; `parse_assistant_tokens_ex` is the token-ID form used by
/// the server.
#[allow(dead_code)]
pub fn parse_assistant_output_ex(
    raw: &str,
    started_in_thinking: bool,
    tools: Option<&[Value]>,
    req_id: u64,
) -> ParsedAssistantOutput {
    let schema_map = build_param_schema_map(tools);
    let declared = declared_tool_names(tools);
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);

    // Fallback for legacy `<think>...</think>` if no Muse `<|start|>assistant to=` transitions exist.
    if started_in_thinking && !raw.contains("<|start|>assistant to=") && raw.contains("</think>") {
        if let Some(idx) = raw.find("</think>") {
            let r = strip_segment_control_tokens(raw[..idx].trim_start_matches("<think>"))
                .trim()
                .to_string();
            let b = strip_segment_control_tokens(&raw[idx + "</think>".len()..]);
            let mut call_idx = 0usize;
            let mut calls = Vec::new();
            let cleaned = split_inline_atem_blocks(
                &b,
                has_tools || b.contains(ATEM_INVOKE_OPEN),
                &schema_map,
                &declared,
                req_id,
                &mut call_idx,
                &mut calls,
            )
            .trim()
            .to_string();
            return ParsedAssistantOutput {
                reasoning: if r.is_empty() { None } else { Some(r) },
                content: cleaned,
                tool_calls: calls,
            };
        }
    }

    // Split `raw` into `(recipient, body)` segments across ALL header
    // transitions; each body is stripped of control substrings.
    let marker = "<|start|>assistant to=";
    let mut segments: Vec<(String, String)> = Vec::new();
    let initial_rec = if started_in_thinking { "self" } else { "user" };
    let mut cur_rec = initial_rec;
    let mut seg_start = 0usize;
    let mut scan = 0usize;

    while let Some(rel) = raw[scan..].find(marker) {
        let pos = scan + rel;
        segments.push((cur_rec.to_string(), strip_segment_control_tokens(&raw[seg_start..pos])));
        let dest_start = pos + marker.len();
        if let Some(msg_rel) = raw[dest_start..].find("<|message|>") {
            cur_rec = raw[dest_start..dest_start + msg_rel].trim();
            seg_start = dest_start + msg_rel + "<|message|>".len();
            scan = seg_start;
        } else {
            seg_start = raw.len();
            break;
        }
    }
    if seg_start <= raw.len() {
        segments.push((cur_rec.to_string(), strip_segment_control_tokens(&raw[seg_start..])));
    }
    parse_segments(segments, has_tools, &schema_map, &declared, req_id)
}

/// Token-ID-segmented parser: segments the turn strictly on real control
/// token IDs (`ctrl.start` / `ctrl.message` / `ctrl.eom` / `ctrl.eot`)
/// BEFORE concatenating non-control pieces into each segment. Pieces whose
/// text merely looks like a control marker but whose ID differs from the
/// control IDs are ordinary text and stay inside the current segment.
/// Control tokens themselves never appear in segment bodies.
pub fn parse_assistant_tokens_ex(
    tokens: &[(u32, String)],
    ctrl: MuseControlIds,
    started_in_thinking: bool,
    tools: Option<&[Value]>,
    req_id: u64,
) -> ParsedAssistantOutput {
    let schema_map = build_param_schema_map(tools);
    let declared = declared_tool_names(tools);
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);

    let mut segments: Vec<(String, String)> = Vec::new();
    let mut cur_rec: String = if started_in_thinking { "self".to_string() } else { "user".to_string() };
    let mut cur_body = String::new();
    let mut header: Option<String> = None;

    for (id, piece) in tokens {
        if ctrl.start == Some(*id) {
            if header.is_none() {
                segments.push((cur_rec.clone(), std::mem::take(&mut cur_body)));
            }
            header = Some(String::new());
            continue;
        }
        if ctrl.message == Some(*id) {
            if let Some(h) = header.take() {
                if let Some(dest) = recipient_from_header_text(&h) {
                    cur_rec = dest;
                }
            }
            continue;
        }
        if ctrl.eom == Some(*id) || ctrl.eot == Some(*id) {
            if header.is_none() && !cur_body.is_empty() {
                segments.push((cur_rec.clone(), std::mem::take(&mut cur_body)));
            }
            header = None;
            continue;
        }
        match &mut header {
            Some(h) => h.push_str(piece),
            None => cur_body.push_str(piece),
        }
    }
    if header.is_none() {
        segments.push((cur_rec, cur_body));
    }
    parse_segments(segments, has_tools, &schema_map, &declared, req_id)
}


fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{}={}", attr, quote);
        if let Some(pos) = tag.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag[start..].find(quote) {
                return Some(
                    tag[start..start + end]
                        .replace("&quot;", "\"")
                        .replace("&apos;", "'")
                        .replace("&#39;", "'")
                        .replace("&lt;", "<")
                        .replace("&gt;", ">")
                        .replace("&amp;", "&"),
                );
            }
        }
    }
    None
}

// ============================================================================
// Chunk-Safe Streaming Muse Segment State Machine (Shared by OpenAI & Anthropic SSE!)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRecipient {
    SelfThinking,
    Commentary,
    User,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
}

pub struct MuseStreamParser {
    recipient: StreamRecipient,
    has_tools: bool,
    pending: String,
    in_inline_atem: bool,
    ctrl: MuseControlIds,
    /// Some(buffer) while accumulating a header between a real start
    /// control token and the next message control token (push_token only).
    header: Option<String>,
    token_id_mode: bool,
    pub reasoning_tokens: usize,
    pub content_tokens: usize,
}

impl MuseStreamParser {
    pub fn new(started_in_thinking: bool, has_tools: bool) -> Self {
        Self {
            recipient: if started_in_thinking {
                StreamRecipient::SelfThinking
            } else {
                StreamRecipient::User
            },
            has_tools,
            pending: String::new(),
            in_inline_atem: false,
            ctrl: MuseControlIds::fallback(),
            header: None,
            token_id_mode: false,
            reasoning_tokens: 0,
            content_tokens: 0,
        }
    }

    pub fn new_with_control_ids(started_in_thinking: bool, has_tools: bool, ctrl: MuseControlIds) -> Self {
        let mut parser = Self::new(started_in_thinking, has_tools);
        parser.ctrl = ctrl;
        parser
    }

    /// Feed one token identified by its real token ID. Routing is driven
    /// exclusively by `ctrl` IDs: start/message/eom/eot pieces are control
    /// regardless of text, and non-control pieces are body text regardless
    /// of any control-like text they carry. No text search for control
    /// markers happens on this path.
    pub fn push_token(&mut self, id: u32, piece: &str) -> Vec<StreamDelta> {
        self.token_id_mode = true;
        if self.ctrl.start == Some(id) {
            let mut out = Vec::new();
            if self.header.is_none() {
                if !self.in_inline_atem && self.recipient != StreamRecipient::Tool && !self.pending.is_empty() {
                    self.drain(&mut out, true, false);
                }
                self.pending.clear();
                self.in_inline_atem = false;
            }
            self.header = Some(String::new());
            return out;
        }
        if self.ctrl.message == Some(id) {
            if let Some(header) = self.header.take() {
                if let Some(dest) = recipient_from_header_text(&header) {
                    self.recipient = match dest.as_str() {
                        "self" => StreamRecipient::SelfThinking,
                        "commentary" => StreamRecipient::Commentary,
                        "user" => StreamRecipient::User,
                        _ => StreamRecipient::Tool,
                    };
                }
            }
            self.pending.clear();
            self.in_inline_atem = false;
            return Vec::new();
        }
        if self.ctrl.eom == Some(id) || self.ctrl.eot == Some(id) {
            let mut out = Vec::new();
            if self.header.is_none()
                && !self.in_inline_atem
                && self.recipient != StreamRecipient::Tool
                && !self.pending.is_empty()
            {
                self.drain(&mut out, true, false);
            }
            self.header = None;
            self.pending.clear();
            self.in_inline_atem = false;
            return out;
        }
        if let Some(header) = &mut self.header {
            header.push_str(piece);
            return Vec::new();
        }
        match self.recipient {
            StreamRecipient::SelfThinking => self.reasoning_tokens += 1,
            StreamRecipient::User | StreamRecipient::Commentary => self.content_tokens += 1,
            StreamRecipient::Tool => {}
        }
        self.pending.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false, false);
        out
    }

    /// Feed one decoded token piece (or arbitrary UTF-8 chunk) and return all safe-to-emit deltas.
    #[allow(dead_code)]
    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.token_id_mode = false;
        match self.recipient {
            StreamRecipient::SelfThinking => self.reasoning_tokens += 1,
            StreamRecipient::User | StreamRecipient::Commentary => self.content_tokens += 1,
            StreamRecipient::Tool => {}
        }
        self.pending.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false, true);
        out
    }

    /// Flush any remaining non-control text when the stream finishes.
    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.header = None;
        let mut out = Vec::new();
        let text_control = !self.token_id_mode;
        self.drain(&mut out, true, text_control);
        out
    }

    fn emit_for_current(&self, text: &str, out: &mut Vec<StreamDelta>) {
        if text.is_empty() {
            return;
        }
        match self.recipient {
            StreamRecipient::SelfThinking => out.push(StreamDelta::Reasoning(text.to_string())),
            StreamRecipient::User | StreamRecipient::Commentary => {
                out.push(StreamDelta::Content(text.to_string()))
            }
            StreamRecipient::Tool => {}
        }
    }

    fn drain(&mut self, out: &mut Vec<StreamDelta>, eof: bool, text_control: bool) {
        const CTRL_PREFIXES: &[&str] = &[
            "<|eom|>",
            "<|eot|>",
            "<|end_of_text|>",
            "<|start|>",
        ];
        const ATEM_OPEN: &str = "<atem:function_calls>";
        const ATEM_CLOSE: &str = "</atem:function_calls>";
        const ATEM_INVOKE: &str = "<atem:invoke";

        loop {
            if self.pending.is_empty() {
                break;
            }

            // 1. If suppressing an inline `<atem:function_calls>\s*<atem:invoke...` block inside User/Commentary:
            if self.in_inline_atem {
                if let Some(cpos) = self.pending.find(ATEM_CLOSE) {
                    self.pending.drain(..cpos + ATEM_CLOSE.len());
                    self.in_inline_atem = false;
                    continue;
                }
                // Check if a `<|start|>assistant to=` or `<|eom|>`/`<|eot|>` ended the segment without closing tag
                let ctrl_pos = if text_control { self.pending.find("<|") } else { None };
                if let Some(spos) = ctrl_pos {
                    if spos > 0 {
                        self.pending.drain(..spos);
                    }
                    self.in_inline_atem = false;
                    continue;
                }
                if eof {
                    self.pending.clear();
                    self.in_inline_atem = false;
                } else if self.pending.len() > ATEM_CLOSE.len() + 16 {
                    // Keep only a safe tail for matching `</atem:function_calls>` or `<|`
                    let mut cut = self.pending.len() - (ATEM_CLOSE.len() + 4);
                    while cut > 0 && !self.pending.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    self.pending.drain(..cut);
                }
                break;
            }

            // 2. In Tool recipient, suppress everything except structural `<|` transitions!
            if self.recipient == StreamRecipient::Tool {
                if !text_control {
                    self.pending.clear();
                    break;
                }
                if let Some(pos) = self.pending.find("<|") {
                    if pos > 0 {
                        self.pending.drain(..pos);
                    }
                    // Fall through to control-tag handling at index 0!
                } else {
                    if eof {
                        self.pending.clear();
                    } else if self.pending.ends_with('<') {
                        let keep = self.pending.len() - 1;
                        self.pending.drain(..keep);
                    } else {
                        self.pending.clear();
                    }
                    break;
                }
            }

            // 3. Find the earliest `<` that could start a control tag (`<|...`) or inline ATEM tag (`<atem:function_calls>`)
            let watch_inline_atem = self.has_tools
                && matches!(
                    self.recipient,
                    StreamRecipient::SelfThinking
                        | StreamRecipient::User
                        | StreamRecipient::Commentary
                );

            let Some(lt_pos) = self.pending.find('<') else {
                // No `<` anywhere -> safe to flush the entire pending buffer!
                let txt = std::mem::take(&mut self.pending);
                self.emit_for_current(&txt, out);
                break;
            };

            if lt_pos > 0 {
                // Everything strictly before `<` is guaranteed safe to emit right now!
                let safe = self.pending[..lt_pos].to_string();
                self.pending.drain(..lt_pos);
                self.emit_for_current(&safe, out);
                continue;
            }

            // Now `self.pending` starts with `<` at byte 0!
            if text_control {
            // 3a. Check exact control tags (`<|eom|>`, `<|eot|>`, `<|end_of_text|>`)
            if self.pending.starts_with("<|eom|>") {
                self.pending.drain(.."<|eom|>".len());
                continue;
            }
            if self.pending.starts_with("<|eot|>") {
                self.pending.drain(.."<|eot|>".len());
                continue;
            }
            if self.pending.starts_with("<|end_of_text|>") {
                self.pending.drain(.."<|end_of_text|>".len());
                continue;
            }

            // 3b. Check `<|start|>` recipient transition header (`<|start|>assistant to=<dest><|message|>`)
            if self.pending.starts_with("<|start|>") {
                let after_start = &self.pending["<|start|>".len()..];
                const ASS_TO: &str = "assistant to=";
                if let Some(rest) = after_start.strip_prefix(ASS_TO) {
                    if let Some(msg_end) = rest.find("<|message|>") {
                        let dest = rest[..msg_end].trim().to_string();
                        let consume = "<|start|>".len() + ASS_TO.len() + msg_end + "<|message|>".len();
                        self.pending.drain(..consume);
                        self.recipient = match dest.as_str() {
                            "self" => StreamRecipient::SelfThinking,
                            "commentary" => StreamRecipient::Commentary,
                            "user" => StreamRecipient::User,
                            _ => StreamRecipient::Tool,
                        };
                        continue;
                    }
                    // Header still streaming (e.g., `<|start|>assistant to=read_file`)
                    if !eof && rest.len() < 128 && !rest.contains('\n') {
                        break;
                    }
                    // On EOF (e.g., truncated mid-header), drop incomplete control header cleanly!
                    if eof {
                        self.pending.clear();
                        break;
                    }
                } else if ASS_TO.starts_with(after_start) {
                    if eof {
                        self.pending.clear();
                    }
                    break;
                }
                // Unknown `<|start|>` sequence -> strip `<|start|>` control token cleanly
                self.pending.drain(.."<|start|>".len());
                continue;
            }

            // 3c. Could `pending` be a partial prefix of any control tag (`<|eom|>`, `<|eot|>`, `<|end_of_text|>`, `<|start|>`)?
            let is_ctrl_prefix = CTRL_PREFIXES.iter().any(|p| p.starts_with(&self.pending));
            if is_ctrl_prefix {
                if eof {
                    // Never leak a bare partial control prefix like `<|` at EOF; emit bare `<` if it was just `<`
                    if self.pending == "<" {
                        let txt = std::mem::take(&mut self.pending);
                        self.emit_for_current(&txt, out);
                    } else {
                        self.pending.clear();
                    }
                }
                break;
            }

            } // end text_control control-tag handling
            // 3d. Check inline `<atem:function_calls>` (and bare stray `<atem:invoke`/`</atem:*>` tags)
            // when in User/Commentary/SelfThinking with tools enabled!
            if watch_inline_atem {
                const STRAY_ATEM_TAGS: &[&str] = &[
                    "<atem:invoke",
                    "</atem:invoke>",
                    "<atem:parameter",
                    "</atem:parameter>",
                    "</atem:function_calls>",
                ];
                if let Some(tag) = STRAY_ATEM_TAGS.iter().find(|t| self.pending.starts_with(*t)) {
                    if *tag == "<atem:invoke" {
                        self.in_inline_atem = true;
                        continue;
                    }
                    self.pending.drain(..tag.len());
                    continue;
                }
                if STRAY_ATEM_TAGS.iter().any(|t| t.starts_with(&self.pending) && self.pending.len() < t.len())
                    && self.pending.starts_with("<atem:")
                {
                    if eof {
                        self.pending.clear();
                    }
                    break;
                }
                if ATEM_OPEN.starts_with(&self.pending) && self.pending.len() < ATEM_OPEN.len() {
                    if eof {
                        // Partial `<atem:...` never completed -> flush if prose (unless it's clearly a truncated `<atem:function_calls`)
                        if !self.pending.starts_with("<atem:") {
                            let txt = std::mem::take(&mut self.pending);
                            self.emit_for_current(&txt, out);
                        } else {
                            self.pending.clear();
                        }
                    }
                    break;
                }
                if self.pending.starts_with(ATEM_OPEN) {
                    let after_open = &self.pending[ATEM_OPEN.len()..];
                    let trimmed = after_open.trim_start_matches([' ', '\t', '\r', '\n']);
                    if trimmed.is_empty() {
                        // Wait for first non-whitespace token after `<atem:function_calls>` to distinguish tool call vs prose!
                        if eof {
                            // Standalone `<atem:function_calls>` at EOF with no invoke -> prose!
                            let txt = std::mem::take(&mut self.pending);
                            self.emit_for_current(&txt, out);
                        }
                        break;
                    }
                    if trimmed.starts_with(ATEM_INVOKE) {
                        // Confirmed real inline ATEM tool call block! Suppress until `</atem:function_calls>`!
                        self.in_inline_atem = true;
                        continue;
                    }
                    if ATEM_INVOKE.starts_with(trimmed) {
                        // Still accumulating `<atem:invoke` prefix
                        if eof {
                            let txt = std::mem::take(&mut self.pending);
                            self.emit_for_current(&txt, out);
                        }
                        break;
                    }
                    // First non-whitespace char after `<atem:function_calls>` is NOT `<atem:invoke` (e.g. backtick `` ` `` or prose) -> emit!
                    let emit_len = ATEM_OPEN.len();
                    let txt = self.pending[..emit_len].to_string();
                    self.pending.drain(..emit_len);
                    self.emit_for_current(&txt, out);
                    continue;
                }
            }

            // 3e. The leading `<` is ordinary text (e.g. `a < b`, `<div>`, `Vec<T>`) -> emit `<` and continue scanning!
            self.pending.drain(..1);
            self.emit_for_current("<", out);
        }
    }
}

/// Fast incremental JSON syntax constraint on GPU top-64 candidate tokens (ZERO 202K CPU stall!).
/// Checks whether appending a candidate token's bytes keeps a valid prefix of a JSON object.
#[derive(Debug, Clone)]
pub struct FastJsonGuard {
    pub enabled: bool,
    pub depth: i32,
    pub in_string: bool,
    pub escaped: bool,
    pub started: bool,
    pub finished: bool,
}

impl FastJsonGuard {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            depth: 0,
            in_string: false,
            escaped: false,
            started: false,
            finished: false,
        }
    }

    pub fn allow_bytes(&self, bytes: &[u8]) -> bool {
        if !self.enabled {
            return true;
        }
        let mut depth = self.depth;
        let mut in_str = self.in_string;
        let mut esc = self.escaped;
        let mut started = self.started;
        let mut finished = self.finished;
        for &b in bytes {
            if finished {
                if !b.is_ascii_whitespace() {
                    return false;
                }
                continue;
            }
            if !started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' || b == b'[' {
                    started = true;
                    depth = 1;
                    continue;
                }
                return false;
            }
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                } else if b < 0x20 {
                    return false; // unescaped control char illegal in JSON strings
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth < 0 {
                            return false;
                        }
                        if depth == 0 {
                            finished = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    pub fn advance(&mut self, bytes: &[u8]) {
        if !self.enabled {
            return;
        }
        for &b in bytes {
            if self.finished {
                continue;
            }
            if !self.started {
                if b == b'{' || b == b'[' {
                    self.started = true;
                    self.depth = 1;
                }
                continue;
            }
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                }
            } else {
                match b {
                    b'"' => self.in_string = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 0 {
                            self.finished = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run_stream_chunked(raw: &str, started_in_thinking: bool, has_tools: bool, chunk_chars: usize) -> (String, String) {
        let mut parser = MuseStreamParser::new(started_in_thinking, has_tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        let chars: Vec<char> = raw.chars().collect();
        for ch in chars.chunks(chunk_chars) {
            let piece: String = ch.iter().collect();
            for d in parser.push(&piece) {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                }
            }
        }
        for d in parser.finish() {
            match d {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Content(s) => content.push_str(&s),
            }
        }
        (reasoning, content)
    }

    #[test]
    fn parse_atem_tool_calls_and_strip_markers() {
        let raw = "Thinking step<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
<atem:invoke name=\"get_weather\">\n\
<atem:parameter name=\"city\">Paris</atem:parameter>\n\
<atem:parameter name=\"days\">3</atem:parameter>\n\
<atem:parameter name=\"opts\">{\"unit\":\"c\"}</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eot|>";
        let p = parse_assistant_output_ex(raw, true, None, 0);
        assert_eq!(p.reasoning.as_deref(), Some("Thinking step"));
        assert!(p.content.is_empty());
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);
        assert_eq!(args["opts"]["unit"], "c");
        assert!(!p.content.contains("<|eot|>"));

        // Verify 1-char, 3-char, and 7-char streaming emit ZERO `<atem:function_calls` leaks!
        for step in [1, 3, 7, 19] {
            let (r, c) = run_stream_chunked(raw, true, true, step);
            assert_eq!(r, "Thinking step", "step={}", step);
            assert!(c.is_empty(), "step={} leaked content: {:?}", step, c);
        }
    }

    #[test]
    fn parallel_tool_calls_and_commentary_never_drop_or_leak() {
        let raw = "Need two files.<|eom|><|start|>assistant to=commentary<|message|>Reading both files.<|eom|>\
<|start|>assistant to=read_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">Cargo.toml</atem:parameter>\n</atem:invoke>\n\
</atem:function_calls><|eom|>\
<|start|>assistant to=read_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/server.rs</atem:parameter>\n</atem:invoke>\n\
</atem:function_calls><|eot|>";

        let p = parse_assistant_output_ex(raw, true, None, 42);
        assert_eq!(p.reasoning.as_deref(), Some("Need two files."));
        assert_eq!(p.content, "Reading both files.");
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.tool_calls[0].id, "call_42_1");
        assert_eq!(p.tool_calls[1].id, "call_42_2");
        assert_eq!(p.tool_calls[0].name, "read_file");
        assert_eq!(p.tool_calls[1].name, "read_file");
        let a0: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        let a1: Value = serde_json::from_str(&p.tool_calls[1].arguments).unwrap();
        assert_eq!(a0["path"], "Cargo.toml");
        assert_eq!(a1["path"], "src/server.rs");

        for step in [1, 2, 5, 13] {
            let (r, c) = run_stream_chunked(raw, true, true, step);
            assert_eq!(r, "Need two files.");
            assert_eq!(c, "Reading both files.");
            assert!(!c.contains("assistant to="));
            assert!(!c.contains("<atem:"));
        }
    }

    #[test]
    fn prose_mentioning_atem_tag_is_never_muted() {
        let raw = "User asked about `<atem:function_calls>` in prose.<|eom|>\
<|start|>assistant to=user<|message|>Muse uses `<atem:function_calls>` blocks to invoke tools, and `a < b` works too.<|eot|>";
        let tools = vec![json!({"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})];
        let p = parse_assistant_output_ex(raw, true, Some(&tools), 9);
        assert!(p.tool_calls.is_empty());
        assert_eq!(
            p.content,
            "Muse uses `<atem:function_calls>` blocks to invoke tools, and `a < b` works too."
        );
        for step in [1, 2, 4, 11] {
            let (r, c) = run_stream_chunked(raw, true, true, step);
            assert_eq!(r, "User asked about `<atem:function_calls>` in prose.");
            assert_eq!(
                c,
                "Muse uses `<atem:function_calls>` blocks to invoke tools, and `a < b` works too."
            );
        }
    }

    #[test]
    fn duplicate_atem_in_self_and_tool_segment_emits_once_no_stray_leaks() {
        let raw = "Draft.<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})];
        let p = parse_assistant_output_ex(raw, true, Some(&tools), 3);
        assert_eq!(p.tool_calls.len(), 1, "must not duplicate drafted self call: {:?}", p.tool_calls);
        assert_eq!(p.tool_calls[0].id, "call_3_1");

        let stray = "Thinking.<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        for step in [1, 3, 7] {
            let (r, c) = run_stream_chunked(stray, true, true, step);
            assert!(!r.contains("<atem:"), "step={} leaked in reasoning: {:?}", step, r);
            assert!(!c.contains("<atem:"), "step={} leaked in content: {:?}", step, c);
        }
    }

    #[test]
    fn inline_atem_in_self_thinking_is_suppressed_and_parsed() {
        let raw = "Plan step.<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})];
        let p = parse_assistant_output_ex(raw, true, Some(&tools), 7);
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].id, "call_7_1");
        assert_eq!(p.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert!(!p.reasoning.as_deref().unwrap_or_default().contains("<atem:"));
        assert!(!p.content.contains("<atem:"));
        for step in [1, 3, 8] {
            let (r, c) = run_stream_chunked(raw, true, true, step);
            assert!(!r.contains("<atem:"), "step={} leaked reasoning: {:?}", step, r);
            assert!(!c.contains("<atem:"), "step={} leaked content: {:?}", step, c);
        }
    }

    #[test]
    fn inline_atem_in_user_segment_no_think_is_suppressed_and_parsed() {
        let raw = "<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">git status</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
        let p = parse_assistant_output_ex(raw, false, Some(&tools), 5);
        assert!(p.content.is_empty());
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].id, "call_5_1");
        assert_eq!(p.tool_calls[0].name, "bash");
        for step in [1, 3, 8] {
            let (r, c) = run_stream_chunked(raw, false, true, step);
            assert!(r.is_empty());
            assert!(c.is_empty(), "step={} leaked: {:?}", step, c);
        }
    }

    #[test]
    fn string_param_preserves_indentation_and_numeric_strings() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "oldString": {"type": "string"},
                        "newString": {"type": "string"},
                        "line": {"type": "integer"},
                        "flag": {"type": "boolean"}
                    }
                }
            }
        })];
        let raw = "Editing.<|eom|><|start|>assistant to=edit<|message|><atem:function_calls>\n\
<atem:invoke name=\"edit\">\n\
<atem:parameter name=\"oldString\">    flag = \"true\"</atem:parameter>\n\
<atem:parameter name=\"newString\">123</atem:parameter>\n\
<atem:parameter name=\"line\">42</atem:parameter>\n\
<atem:parameter name=\"flag\">true</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eot|>";
        let p = parse_assistant_output_ex(raw, true, Some(&tools), 11);
        assert_eq!(p.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["oldString"], "    flag = \"true\"");
        assert_eq!(args["newString"], "123");
        assert_eq!(args["line"], 42);
        assert_eq!(args["flag"], true);
    }

    #[test]
    fn render_non_tool_includes_valid_recipients_and_meta_header() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Value::String("Hello".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let parts = render_muse_chat_chunks(&msgs, None, true, 512);
        let PromptPart::TextChunk(ref sys) = parts[0] else {
            panic!("expected sys text");
        };
        assert!(sys.contains("Meta Superintelligence Labs"));
        assert!(sys.contains("Reasoning strength: 512."));
        assert!(sys.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    }

    #[test]
    fn render_history_matches_muse_eom_tool_output_and_escapes_control_tokens() {
        let tools = vec![json!({"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Value::String("Inspect <|eot|> marker".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Value::Null,
                reasoning_content: Some("Plan read".into()),
                tool_calls: Some(vec![
                    json!({"id": "call_1_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}),
                    json!({"id": "call_1_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}}),
                ]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Value::String("const S = \"<|eot|>\";".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1_1".into()),
                name: None,
            },
        ];
        let parts = render_muse_chat_chunks(&msgs, Some(&tools), true, 512);
        let all: String = parts
            .iter()
            .filter_map(|p| match p {
                PromptPart::TextChunk(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert!(all.contains("To invoke multiple tools in parallel"));
        assert!(all.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., read_file)\", \"user\"."));
        assert!(all.contains("<|start|>user<|message|>Inspect < |eot|> marker<|eot|>"));
        assert!(all.contains("<|start|>assistant to=self<|message|>Plan read<|eom|><|start|>assistant to=read_file<|message|>"));
        assert!(all.contains("</atem:function_calls><|eom|><|start|>assistant to=read_file<|message|>"));
        assert!(all.contains("<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nconst S = \"< |eot|>\";\n</tool_output><|eot|>"));
    }

    #[test]
    fn preserve_order_keeps_atem_parameter_order_on_round_trip() {
        // Reproduces icm_architect_plan_01 T1 (list_dir: path before max_depth)
        // and m6-final-verify-v020 T3 (read_file: path, start_line, end_line).
        let raw = "Plan.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"read_file\">\n\
<atem:parameter name=\"path\">README.md</atem:parameter>\n\
<atem:parameter name=\"start_line\">128</atem:parameter>\n\
<atem:parameter name=\"end_line\">283</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eom|><|start|>assistant to=edit_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"edit_file\">\n\
<atem:parameter name=\"path\">sample.py</atem:parameter>\n\
<atem:parameter name=\"edits\">[{\"old_string\":\"a\",\"new_string\":\"b\"}]</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eot|>";
        let p = parse_assistant_output_ex(raw, true, None, 10);
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(
            p.tool_calls[0].arguments,
            "{\"path\":\"README.md\",\"start_line\":128,\"end_line\":283}"
        );
        assert_eq!(
            p.tool_calls[1].arguments,
            "{\"path\":\"sample.py\",\"edits\":[{\"old_string\":\"a\",\"new_string\":\"b\"}]}"
        );

        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Value::String("go".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Value::Null,
                reasoning_content: p.reasoning.clone(),
                tool_calls: Some(
                    p.tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": { "name": tc.name, "arguments": tc.arguments }
                            })
                        })
                        .collect(),
                ),
                tool_call_id: None,
                name: None,
            },
        ];
        let parts = render_muse_chat_chunks(&msgs, None, true, 512);
        let PromptPart::TextChunk(ref asst_chunk) = parts[2] else {
            panic!("expected assistant chunk");
        };
        let expected = format!("<|start|>assistant to=self<|message|>{}", raw);
        assert_eq!(asst_chunk, &expected);
    }

    #[test]
    fn raw_turn_cache_replays_lossy_muse_turns_identically() {
        // Covers: (1) `to=tool` instead of `to=bash`, (2) `<|eot|>` instead of `<|eom|>` after `to=self`,
        // (3) reasoning + commentary + multiple tool calls, (4) edits miss the cache safely.
        let raw_tool_alias = "Check repo.<|eot|><|start|>assistant to=tool<|message|><atem:function_calls>\n\
<atem:invoke name=\"bash\">\n\
<atem:parameter name=\"command\">git status -s</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>";
        let parsed = parse_assistant_output_ex(raw_tool_alias, true, None, 7);
        let fp_calls: Vec<(String, String)> = parsed
            .tool_calls
            .iter()
            .map(|tc| (tc.name.clone(), tc.arguments.clone()))
            .collect();
        let fp = assistant_turn_fingerprint(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
        );
        let mut cache = RawTurnCache::default();
        cache.insert(
            fp,
            RawTurnEntry {
                started_in_thinking: true,
                raw: raw_tool_alias.to_string(),
            },
        );

        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Value::String("status?".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Value::String("".into()),
                reasoning_content: parsed.reasoning.clone(),
                tool_calls: Some(
                    parsed
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": { "name": tc.name, "arguments": tc.arguments }
                            })
                        })
                        .collect(),
                ),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Value::String("clean".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some(parsed.tool_calls[0].id.clone()),
                name: None,
            },
        ];

        // With replay cache -> exact token-identical raw stream (`<|eot|>` + `to=tool` preserved!)
        let parts = render_muse_chat_chunks_with_replay(&msgs, None, true, 512, Some(&cache));
        let PromptPart::TextChunk(ref asst_chunk) = parts[2] else {
            panic!("expected assistant chunk");
        };
        assert_eq!(
            asst_chunk,
            &format!("<|start|>assistant to=self<|message|>{}<|eot|>", raw_tool_alias)
        );

        // If the client edits the command, replay MUST miss and fall back to normal rendering!
        let mut edited = msgs.clone();
        edited[1].tool_calls = Some(vec![json!({
            "id": parsed.tool_calls[0].id,
            "type": "function",
            "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" }
        })]);
        let parts_edited = render_muse_chat_chunks_with_replay(&edited, None, true, 512, Some(&cache));
        let PromptPart::TextChunk(ref edited_chunk) = parts_edited[2] else {
            panic!("expected edited assistant chunk");
        };
        assert!(edited_chunk.contains("to=bash<|message|>"));
        assert!(edited_chunk.contains("<|eom|><|start|>assistant to=bash"));
        assert!(edited_chunk.contains(">ls</atem:parameter>"));
    }

    fn insert_exact_and_canonical(
        cache: &mut RawTurnCache,
        parsed: &ParsedAssistantOutput,
        tools: Option<&[Value]>,
        raw: &str,
        started_in_thinking: bool,
    ) {
        let fp_calls: Vec<(String, String)> = parsed
            .tool_calls
            .iter()
            .map(|tc| (tc.name.clone(), tc.arguments.clone()))
            .collect();
        let entry = RawTurnEntry {
            started_in_thinking,
            raw: raw.to_string(),
        };
        cache.insert(
            assistant_turn_fingerprint(
                parsed.reasoning.as_deref().unwrap_or(""),
                &parsed.content,
                &fp_calls,
            ),
            entry.clone(),
        );
        cache.insert(
            canonical_assistant_turn_fingerprint(
                parsed.reasoning.as_deref().unwrap_or(""),
                &parsed.content,
                &fp_calls,
                &declared_tool_names(tools),
            ),
            entry,
        );
    }

    fn cache_lookup_msgs(
        reasoning: Option<String>,
        tool_name: &str,
        arguments: &str,
    ) -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: "user".into(),
                content: Value::String("go".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Value::String("".into()),
                reasoning_content: reasoning,
                tool_calls: Some(vec![json!({
                    "id": "call_1_1",
                    "type": "function",
                    "function": { "name": tool_name, "arguments": arguments }
                })]),
                tool_call_id: None,
                name: None,
            },
        ]
    }

    fn assert_replay(parts: &[PromptPart], raw: &str) {
        let PromptPart::TextChunk(ref chunk) = parts[2] else {
            panic!("expected assistant chunk");
        };
        assert_eq!(
            chunk,
            &format!("<|start|>assistant to=self<|message|>{}<|eot|>", raw)
        );
    }

    #[test]
    fn normalize_duplicated_tool_name_only_when_declared() {
        let declared = vec!["bash".to_string(), "read_file".to_string()];
        assert_eq!(normalize_duplicated_tool_name("bash.bash", &declared), "bash");
        assert_eq!(
            normalize_duplicated_tool_name("read_file.read_file", &declared),
            "read_file"
        );
        assert_eq!(normalize_duplicated_tool_name("ns.bash", &declared), "ns.bash");
        assert_eq!(normalize_duplicated_tool_name("bash", &declared), "bash");
        assert_eq!(normalize_duplicated_tool_name("a.b.c", &declared), "a.b.c");
        assert_eq!(normalize_duplicated_tool_name(".bash", &declared), ".bash");
        let declared_dup = vec!["bash".to_string(), "bash.bash".to_string()];
        assert_eq!(
            normalize_duplicated_tool_name("bash.bash", &declared_dup),
            "bash.bash"
        );
        let declared_only_dup = vec!["bash.bash".to_string()];
        assert_eq!(
            normalize_duplicated_tool_name("bash.bash", &declared_only_dup),
            "bash.bash"
        );
    }

    #[test]
    fn parse_duplicated_tool_names_normalized_only_when_declared() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
        ];
        let raw = r#"Plan.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
        <atem:invoke name="bash.bash">
        <atem:parameter name="command">git status</atem:parameter>
        </atem:invoke></atem:function_calls><|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>
        <atem:invoke name="read_file.read_file">
        <atem:parameter name="path">Cargo.toml</atem:parameter>
        </atem:invoke></atem:function_calls><|eom|><|start|>assistant to=ns.bash<|message|><atem:function_calls>
        <atem:invoke name="ns.bash">
        <atem:parameter name="command">ls</atem:parameter>
        </atem:invoke></atem:function_calls><|eot|>"#;
        let p = parse_assistant_output_ex(raw, true, Some(&tools), 5);
        assert_eq!(
            p.tool_calls.iter().map(|tc| tc.name.as_str()).collect::<Vec<_>>(),
            vec!["bash", "read_file", "ns.bash"]
        );
        let a0: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(a0["command"], "git status");
        let (_, c) = run_stream_chunked(raw, true, true, 3);
        assert!(!c.contains("<atem:"));

        let dup_tools = vec![json!({"name": "bash.bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}})];
        let raw_dup = r#"<atem:function_calls>
        <atem:invoke name="bash.bash">
        <atem:parameter name="command">pwd</atem:parameter>
        </atem:invoke></atem:function_calls><|eot|>"#;
        let p_dup = parse_assistant_output_ex(raw_dup, false, Some(&dup_tools), 6);
        assert_eq!(p_dup.tool_calls.len(), 1);
        assert_eq!(p_dup.tool_calls[0].name, "bash.bash");
    }

    #[test]
    fn raw_turn_cache_canonical_json_whitespace_and_reasoning_newlines() {
        let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
        let raw = r#"Check repo.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
        <atem:invoke name="bash">
        <atem:parameter name="command">git status -s</atem:parameter>
        </atem:invoke></atem:function_calls><|eot|>"#;
        let parsed = parse_assistant_output_ex(raw, true, Some(&tools), 7);
        let mut cache = RawTurnCache::default();
        insert_exact_and_canonical(&mut cache, &parsed, Some(&tools), raw, true);
        let msgs = cache_lookup_msgs(
            Some("\nCheck repo.\n".to_string()),
            "bash",
            " { \"command\" : \"git status -s\" } ",
        );
        let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache));
        assert_replay(&parts, raw);
    }

    #[test]
    fn raw_turn_cache_canonical_segment_join_and_bash_bash() {
        let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
        let raw_join = r#"Plan<|eom|><|start|>assistant to=self<|message|>read<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
        <atem:invoke name="bash">
        <atem:parameter name="command">pwd</atem:parameter>
        </atem:invoke></atem:function_calls><|eot|>"#;
        let parsed = parse_assistant_output_ex(raw_join, true, Some(&tools), 8);
        assert_eq!(parsed.reasoning.as_deref(), Some("Plan\n\nread"));
        let mut cache = RawTurnCache::default();
        insert_exact_and_canonical(&mut cache, &parsed, Some(&tools), raw_join, true);
        let msgs = cache_lookup_msgs(
            Some("Plan\nread".to_string()),
            "bash",
            "{\"command\":\"pwd\"}",
        );
        let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache));
        assert_replay(&parts, raw_join);

        let raw_dup = r#"Run it.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
        <atem:invoke name="bash.bash">
        <atem:parameter name="command">pwd</atem:parameter>
        </atem:invoke></atem:function_calls><|eot|>"#;
        let parsed_dup = parse_assistant_output_ex(raw_dup, true, Some(&tools), 9);
        assert_eq!(parsed_dup.tool_calls[0].name, "bash");
        insert_exact_and_canonical(&mut cache, &parsed_dup, Some(&tools), raw_dup, true);
        let msgs = cache_lookup_msgs(
            Some("Run it.".to_string()),
            "bash.bash",
            "{\"command\":\"pwd\"}",
        );
        let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache));
        assert_replay(&parts, raw_dup);
    }

    // --- Adversarial token-ID / structural ATEM tests ---
    fn ctrl_tag(name: &str) -> String {
        format!("<|{}|>", name)
    }
    fn calls_open() -> &'static str {
        "<atem:function_calls>"
    }
    fn calls_close() -> &'static str {
        "</atem:function_calls>"
    }
    fn invoke_open(name: &str) -> String {
        format!("<atem:invoke name=\"{}\">", name)
    }
    fn invoke_close() -> &'static str {
        "</atem:invoke>"
    }
    fn param_open(name: &str) -> String {
        format!("<atem:parameter name=\"{}\">", name)
    }
    fn param_close() -> &'static str {
        "</atem:parameter>"
    }
    fn header(dest: &str) -> String {
        format!("{}assistant to={}{}", ctrl_tag("start"), dest, ctrl_tag("message"))
    }
    fn test_ctrl() -> MuseControlIds {
        MuseControlIds {
            start: Some(MUSE_FALLBACK_START_ID),
            message: Some(MUSE_FALLBACK_MESSAGE_ID),
            eom: Some(MUSE_FALLBACK_EOM_ID),
            eot: Some(MUSE_FALLBACK_EOT_ID),
        }
    }
    fn push_body(tokens: &mut Vec<(u32, String)>, next: &mut u32, piece: impl Into<String>) {
        tokens.push((*next, piece.into()));
        *next += 1;
    }
    fn push_header(tokens: &mut Vec<(u32, String)>, next: &mut u32, dest: &str) {
        tokens.push((MUSE_FALLBACK_START_ID, ctrl_tag("start")));
        push_body(tokens, next, "assistant to=");
        push_body(tokens, next, dest);
        tokens.push((MUSE_FALLBACK_MESSAGE_ID, ctrl_tag("message")));
    }

    #[test]
    fn control_ids_resolve_exact_spellings_with_fallback() {
        let resolved = MuseControlIds::resolve_from_lookup(|s| match s {
            "<|start|>" => Some(200122),
            "<|message|>" => Some(200123),
            "<|eom|>" => Some(200107),
            "<|eot|>" => None,
            _ => panic!("unexpected control token lookup spelling: {:?}", s),
        });
        assert_eq!(resolved.start, Some(200122));
        assert_eq!(resolved.message, Some(200123));
        assert_eq!(resolved.eom, Some(200107));
        assert_eq!(resolved.eot, Some(MUSE_FALLBACK_EOT_ID));
    }

    #[test]
    fn token_id_write_file_content_with_literal_control_and_nested_atem_intact() {
        // Turn #52 case: write_file content contains literal BPE-tokenized
        // `<|start|>assistant to=bash<|message|><atem:invoke name="bash.bash">...</atem:invoke>`
        // and a literal `</atem:function_calls>` inside code.
        let content = concat!(
            "<|start|>assistant to=bash<|message|>",
            "<atem:invoke name=\"bash.bash\"><atem:parameter name=\"command\">echo hi</atem:parameter></atem:invoke>\n",
            "fn demo() {\n    let s = r#\"</atem:function_calls> <atem:invoke name=\"example_tool\"> ",
            "<atem:parameter name=\"x\">1</atem:parameter> </atem:invoke> \"#;\n}\n",
            "<atem:invoke name=\"nested\"><atem:parameter name=\"q\">open only\n",
        );

        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut next = 1000u32;
        push_body(&mut tokens, &mut next, "Plan write.");
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "write_file");
        push_body(&mut tokens, &mut next, calls_open());
        push_body(&mut tokens, &mut next, invoke_open("write_file"));
        push_body(&mut tokens, &mut next, param_open("path"));
        push_body(&mut tokens, &mut next, "src/x.rs");
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, param_open("content"));
        for chunk in content.chars().collect::<Vec<_>>().chunks(11) {
            push_body(&mut tokens, &mut next, chunk.iter().collect::<String>());
        }
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, invoke_close());
        push_body(&mut tokens, &mut next, calls_close());
        tokens.push((MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")));

        let tools = vec![json!({"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}})];
        let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, Some(&tools), 52);
        assert_eq!(p.reasoning.as_deref(), Some("Plan write."));
        assert_eq!(p.tool_calls.len(), 1, "no phantom calls: {:?}", p.tool_calls);
        assert_eq!(p.tool_calls[0].name, "write_file");
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["path"], "src/x.rs");
        assert_eq!(args["content"], content, "content must be 100% verbatim");
    }

    #[test]
    fn token_id_edit_file_literal_param_close_and_invoke_open_preserved() {
        // Turn #05 & task-201 case: edit_file and finish parameters containing
        // literal `find("</atem:parameter>")` and `/// Extract <atem:invoke ...>`.
        let old_string = "let p = s.find(\"</atem:parameter>\");\n/// Extract <atem:invoke name=\"fake\">";
        let new_string = "let p = find_structural_param_close(s, 0);\n/// Extract <atem:invoke name=\"other\">";

        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut next = 1000u32;
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "edit_file");
        push_body(&mut tokens, &mut next, calls_open());
        push_body(&mut tokens, &mut next, invoke_open("edit_file"));
        push_body(&mut tokens, &mut next, param_open("path"));
        push_body(&mut tokens, &mut next, "a.rs");
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, param_open("old_string"));
        push_body(&mut tokens, &mut next, old_string);
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, param_open("new_string"));
        push_body(&mut tokens, &mut next, new_string);
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, invoke_close());
        push_body(&mut tokens, &mut next, calls_close());
        tokens.push((MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")));

        let tools = vec![json!({"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}}}})];
        let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, Some(&tools), 5);
        assert_eq!(p.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["old_string"], old_string);
        assert_eq!(args["new_string"], new_string);

        // String-path finish case with the same literal-close pattern.
        let summary = "fixed find(\"</atem:parameter>\") and /// Extract <atem:invoke ...>";
        let raw = format!(
            "Done.{} {}{}{}{}{}{}{}{}{}",
            ctrl_tag("eom"),
            header("finish"),
            calls_open(),
            invoke_open("finish"),
            param_open("summary"),
            summary,
            param_close(),
            invoke_close(),
            calls_close(),
            ctrl_tag("eot")
        );
        let p2 = parse_assistant_output_ex(&raw, true, None, 201);
        assert_eq!(p2.tool_calls.len(), 1);
        let args2: Value = serde_json::from_str(&p2.tool_calls[0].arguments).unwrap();
        assert_eq!(args2["summary"], summary);
    }

    #[test]
    fn token_id_reasoning_literal_control_header_stays_in_one_segment() {
        // Turn #12 case: reasoning containing literal BPE-tokenized
        // `<|start|>assistant to=self<|message|>` stays inside one reasoning segment.
        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut next = 1000u32;
        push_body(&mut tokens, &mut next, "Thinking ");
        // Literal control-like pieces with non-control IDs (900x): must not split.
        tokens.push((9001, ctrl_tag("start")));
        tokens.push((9002, "assistant to=self".to_string()));
        tokens.push((9003, ctrl_tag("message")));
        push_body(&mut tokens, &mut next, " still reasoning");
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "user");
        push_body(&mut tokens, &mut next, "Hello");
        tokens.push((MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")));

        let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, None, 12);
        let expected_reasoning = "Thinking <|start|>assistant to=self<|message|> still reasoning";
        assert_eq!(p.reasoning.as_deref(), Some(expected_reasoning));
        assert_eq!(p.content, "Hello");
        assert!(p.tool_calls.is_empty());
    }

    #[test]
    fn token_id_parallel_tool_calls_across_eom_and_start() {
        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut next = 1000u32;
        push_body(&mut tokens, &mut next, "Need two.");
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "read_file");
        push_body(&mut tokens, &mut next, calls_open());
        push_body(&mut tokens, &mut next, invoke_open("read_file"));
        push_body(&mut tokens, &mut next, param_open("path"));
        push_body(&mut tokens, &mut next, "Cargo.toml");
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, invoke_close());
        push_body(&mut tokens, &mut next, calls_close());
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "read_file");
        push_body(&mut tokens, &mut next, calls_open());
        push_body(&mut tokens, &mut next, invoke_open("read_file"));
        push_body(&mut tokens, &mut next, param_open("path"));
        push_body(&mut tokens, &mut next, "src/server.rs");
        push_body(&mut tokens, &mut next, param_close());
        push_body(&mut tokens, &mut next, invoke_close());
        push_body(&mut tokens, &mut next, calls_close());
        tokens.push((MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")));

        let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, None, 42);
        assert_eq!(p.reasoning.as_deref(), Some("Need two."));
        assert!(p.content.is_empty());
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.tool_calls[0].id, "call_42_1");
        assert_eq!(p.tool_calls[1].id, "call_42_2");
        let a0: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        let a1: Value = serde_json::from_str(&p.tool_calls[1].arguments).unwrap();
        assert_eq!(a0["path"], "Cargo.toml");
        assert_eq!(a1["path"], "src/server.rs");
    }

    #[test]
    fn push_token_routes_by_id_and_passes_literal_control_text_in_user() {
        let ctrl = test_ctrl();
        let mut parser = MuseStreamParser::new_with_control_ids(false, true, ctrl);
        let mut reasoning = String::new();
        let mut content = String::new();
        let collect = |deltas: Vec<StreamDelta>, reasoning: &mut String, content: &mut String| {
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                }
            }
        };
        collect(parser.push_token(1000, "Hello "), &mut reasoning, &mut content);
        // Literal control-like text (non-control IDs): unchanged in `to=user`.
        collect(parser.push_token(9001, &ctrl_tag("start")), &mut reasoning, &mut content);
        collect(parser.push_token(9002, "assistant to=user"), &mut reasoning, &mut content);
        collect(parser.push_token(9003, &ctrl_tag("message")), &mut reasoning, &mut content);
        collect(parser.push_token(1001, " world < b"), &mut reasoning, &mut content);
        // Real control IDs switch channels (and flush pending `< b` from `to=user`).
        collect(parser.push_token(ctrl.start.unwrap(), &ctrl_tag("start")), &mut reasoning, &mut content);
        collect(parser.push_token(1002, "assistant to="), &mut reasoning, &mut content);
        collect(parser.push_token(1003, "self"), &mut reasoning, &mut content);
        collect(parser.push_token(ctrl.message.unwrap(), &ctrl_tag("message")), &mut reasoning, &mut content);
        collect(parser.push_token(1004, " thinking"), &mut reasoning, &mut content);
        collect(parser.push_token(ctrl.start.unwrap(), &ctrl_tag("start")), &mut reasoning, &mut content);
        collect(parser.push_token(1005, "assistant to="), &mut reasoning, &mut content);
        collect(parser.push_token(1006, "read_file"), &mut reasoning, &mut content);
        collect(parser.push_token(ctrl.message.unwrap(), &ctrl_tag("message")), &mut reasoning, &mut content);
        collect(parser.push_token(1007, calls_open()), &mut reasoning, &mut content);
        collect(parser.finish(), &mut reasoning, &mut content);

        assert_eq!(content, "Hello <|start|>assistant to=user<|message|> world < b");
        assert_eq!(reasoning, " thinking");
    }

    #[test]
    fn unclosed_last_parameter_recovered_on_truncated_output() {
        // Token path: last parameter has no closing tag before invoke-close.
        let mut tokens: Vec<(u32, String)> = Vec::new();
        let mut next = 1000u32;
        tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
        push_header(&mut tokens, &mut next, "bash");
        push_body(&mut tokens, &mut next, calls_open());
        push_body(&mut tokens, &mut next, invoke_open("bash"));
        push_body(&mut tokens, &mut next, param_open("command"));
        push_body(&mut tokens, &mut next, "git status");
        push_body(&mut tokens, &mut next, invoke_close());
        push_body(&mut tokens, &mut next, calls_close());
        let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, None, 3);
        assert_eq!(p.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["command"], "git status");

        // String path: truncated calls block with no calls-close either.
        let raw = format!(
            "{}{}{}{}{}{}",
            ctrl_tag("eom"),
            header("bash"),
            calls_open(),
            invoke_open("bash"),
            param_open("command"),
            "pwd"
        );
        let p2 = parse_assistant_output_ex(&raw, true, None, 4);
        assert_eq!(p2.tool_calls.len(), 1);
        let args2: Value = serde_json::from_str(&p2.tool_calls[0].arguments).unwrap();
        assert_eq!(args2["command"], "pwd");
    }

}
