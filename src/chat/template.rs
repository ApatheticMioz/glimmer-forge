//! Muse ATEM prompt rendering: `PromptPart`, content-part extraction,
//! and `render_muse_chat_chunks*` (with raw-turn replay).

use base64::Engine as _;
use data_url::DataUrl;
use serde_json::Value;
use super::control::{declared_tool_names, esc_attr, esc_header, esc_text, ChatMessage};
use super::raw_turn_cache::{
    assistant_turn_key, canonical_assistant_turn_key, RawTurnCache,
};
use super::render_tools::{record_assistant_tool_ids, render_tools_block, render_valid_recipients};
use rustc_hash::FxHashMap;

#[derive(Debug, Clone)]
pub enum PromptPart {
    TextChunk(String),
    ImageBytes(Vec<u8>),
}

/// Extract text + any inline base64 images from an OpenAI/Anthropic message `content` field.
/// Returns an error instead of silently dropping unsupported or invalid media parts.
pub(crate) fn extract_content_parts(
    content: &Value,
    out: &mut Vec<PromptPart>,
    cur_text: &mut String,
    video_cfg: Option<&crate::video::VideoConfig>,
) -> Result<(), String> {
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
                        if url.is_empty() {
                            return Err("image_url / input_image content part is missing a URL".to_string());
                        }
                        let bytes = decode_data_uri_base64_checked(url)?;
                        if !cur_text.is_empty() {
                            out.push(PromptPart::TextChunk(std::mem::take(cur_text)));
                        }
                        out.push(PromptPart::ImageBytes(bytes));
                    }
                    "image" => {
                        // Anthropic format: {type:"image", source:{type:"base64", data:"..."}}
                        let src = item.get("source");
                        let src_type = src
                            .and_then(|s| s.get("type"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("base64");
                        if src_type != "base64" {
                            return Err(format!(
                                "only base64 image sources are supported (got '{}')",
                                src_type
                            ));
                        }
                        let data = src
                            .and_then(|s| s.get("data"))
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "image content part is missing source.data".to_string())?;
                        let bytes = base64::engine::general_purpose::STANDARD
                            .decode(data.trim())
                            .map_err(|e| format!("invalid base64 image data: {}", e))?;
                        if !cur_text.is_empty() {
                            out.push(PromptPart::TextChunk(std::mem::take(cur_text)));
                        }
                        out.push(PromptPart::ImageBytes(bytes));
                    }
                    "video_url" | "input_video" | "video" => {
                        let Some(cfg) = video_cfg else {
                            return Err(format!(
                                "{} content parts are not enabled on this endpoint",
                                typ
                            ));
                        };
                        let raw = extract_video_bytes(item, typ)?;
                        let (_probe, frames) = crate::video::extract_video_frames_png(&raw, cfg)?;
                        if !cur_text.is_empty() {
                            out.push(PromptPart::TextChunk(std::mem::take(cur_text)));
                        }
                        for frame in frames {
                            out.push(PromptPart::ImageBytes(frame));
                        }
                    }
                    "audio_url" | "input_audio" | "audio" => {
                        return Err(format!("{} content parts are not yet supported", typ));
                    }
                    // Handled structurally by assistant/user role loops
                    "thinking" | "tool_use" | "tool_result" => {}
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn decode_data_uri_base64_rfc2397(trimmed: &str, expected_type: &str) -> Result<Vec<u8>, String> {
    let header = trimmed
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .map(|(h, _)| h)
        .ok_or_else(|| format!("invalid data: {} URI", expected_type))?;
    let is_base64 = header
        .split(';')
        .skip(1)
        .any(|param| param.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err(format!("only base64-encoded data: {} URIs are supported", expected_type));
    }
    let url = DataUrl::process(trimmed)
        .map_err(|e| format!("invalid data: {} URI: {:?}", expected_type, e))?;
    if !url.mime_type().type_.eq_ignore_ascii_case(expected_type) {
        return Err(format!(
            "expected data: {}/... URI, got '{}/{}'",
            expected_type,
            url.mime_type().type_,
            url.mime_type().subtype
        ));
    }
    let (body, _fragment) = url
        .decode_to_vec()
        .map_err(|e| format!("invalid base64 in data: {} URI: {:?}", expected_type, e))?;
    Ok(body)
}

fn decode_data_uri_base64_checked(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("data:") {
        return decode_data_uri_base64_rfc2397(trimmed, "image");
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err("only data: image URIs are supported (remote http/https image_url is not supported)".to_string());
    }
    if std::env::var("GLIMMER_ALLOW_LOCAL_FILES").ok().as_deref() == Some("1") {
        if let Some(path) = trimmed.strip_prefix("file://") {
            let path = path.strip_prefix("localhost").unwrap_or(path);
            return std::fs::read(path)
                .map_err(|e| format!("failed to read local image file '{}': {}", path, e));
        }
        if std::path::Path::new(trimmed).exists() {
            return std::fs::read(trimmed)
                .map_err(|e| format!("failed to read local image file '{}': {}", trimmed, e));
        }
    }
    Err("only data: image URIs are supported".to_string())
}

fn decode_video_data_uri_base64_checked(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "only data: video URIs are supported (remote http/https video URLs are rejected)"
                .to_string(),
        );
    }
    if !trimmed.starts_with("data:") {
        return Err("only base64-encoded data: video URIs are supported".to_string());
    }
    decode_data_uri_base64_rfc2397(trimmed, "video")
}

fn extract_video_bytes(item: &Value, typ: &str) -> Result<Vec<u8>, String> {
    if typ == "video" {
        if let Some(src) = item.get("source") {
            let src_type = src
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("base64");
            if src_type != "base64" {
                return Err(format!(
                    "only base64 video sources are supported (got '{}')",
                    src_type
                ));
            }
            let data = src
                .get("data")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "video content part is missing source.data".to_string())?;
            return base64::engine::general_purpose::STANDARD
                .decode(data.trim())
                .map_err(|e| format!("invalid base64 video data: {}", e));
        }
    }
    let url = item
        .get(typ)
        .and_then(|u| u.get("url").or(Some(u)))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if url.is_empty() {
        return Err(format!("{} content part is missing a URL", typ));
    }
    decode_video_data_uri_base64_checked(url)
}

pub(crate) fn render_atem_call(name: &str, args: &Value, buf: &mut String) {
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

/// Render messages in O(N) single pass into per-message `PromptPart` chunks so `Tokenizer::encode_chunks_cached`
/// achieves O(1) warm re-tokenization even on 450K-token OpenCode conversations!
#[cfg(test)]
pub fn render_muse_chat_chunks(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_strength: u32,
) -> Vec<PromptPart> {
    render_muse_chat_chunks_with_replay(
        messages,
        tools,
        enable_thinking,
        reasoning_strength,
        None,
        None,
    )
    .expect("test prompt rendering failed")
}

/// Same as `render_muse_chat_chunks`, but optionally replays exact raw Muse assistant outputs
/// from `raw_cache` so multi-turn Radix KV prefixes never diverge on lossy OpenAI round-trips.
/// Returns `Err` on unsupported or invalid media content parts instead of silently dropping them.
pub fn render_muse_chat_chunks_with_replay(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_strength: u32,
    raw_cache: Option<&RawTurnCache>,
    video_cfg: Option<&crate::video::VideoConfig>,
) -> Result<Vec<PromptPart>, String> {
    let mut parts: Vec<PromptPart> = Vec::with_capacity(messages.len() + 2);
    let mut tool_id_map: FxHashMap<String, String> = FxHashMap::default();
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
        // Causal tool-id scoping: record only the assistant messages visited
        // so far, so a later turn reusing an earlier `tool_call_id` for a
        // different tool cannot retroactively rewrite earlier tool outputs.
        if m.role == "assistant" {
            record_assistant_tool_ids(m, &mut tool_id_map);
        }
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
                                    extract_content_parts(c, &mut parts, &mut buf, video_cfg)?;
                                }
                                buf.push_str("\n</tool_output><|eot|>");
                            } else {
                                non_tool_items.push(item.clone());
                            }
                        }
                        if !non_tool_items.is_empty() {
                            buf.push_str("<|start|>user<|message|>");
                            extract_content_parts(
                                &Value::Array(non_tool_items),
                                &mut parts,
                                &mut buf,
                                video_cfg,
                            )?;
                            buf.push_str(end_tok);
                        }
                    }
                    if !buf.is_empty() {
                        parts.push(PromptPart::TextChunk(buf));
                    }
                } else {
                    buf.push_str("<|start|>user<|message|>");
                    extract_content_parts(&m.content, &mut parts, &mut buf, video_cfg)?;
                    buf.push_str(end_tok);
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
                                    "text" | "input_text" | "output_text" => {
                                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                                            plain_body.push_str(t);
                                        }
                                    }
                                    "image_url" | "input_image" | "image" | "video_url" | "input_video" | "video" => has_image = true,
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
                        let fp = assistant_turn_key(
                            rc_opt.unwrap_or(""),
                            &plain_body,
                            &fp_calls,
                        );
                        // Exact first, then canonical (shared with record_raw_turn):
                        // whitespace / segment-join / JSON re-serialization /
                        // `X.X` -> `X` differences must not drop the replay.
                        let declared = declared_tool_names(tools);
                        let canonical_fp = canonical_assistant_turn_key(
                            rc_opt.unwrap_or(""),
                            &plain_body,
                            &fp_calls,
                            &declared,
                        );
                        let entry = rcache
                            .get(&fp)
                            .or_else(|| if canonical_fp != fp { rcache.get(&canonical_fp) } else { None });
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
                extract_content_parts(&m.content, &mut parts, &mut body_text, video_cfg)?;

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
                            Some(Value::String(s)) if s.trim().is_empty() => {
                                Value::Object(serde_json::Map::new())
                            }
                            Some(Value::String(s)) => serde_json::from_str(s).map_err(|e| {
                                format!(
                                    "invalid JSON in historical assistant tool_calls arguments for '{}': {}",
                                    name, e
                                )
                            })?,
                            Some(v) => v.clone(),
                            None => Value::Object(serde_json::Map::new()),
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
                    buf.push_str(end_tok);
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
                extract_content_parts(&m.content, &mut parts, &mut buf, video_cfg)?;
                // Tool outputs always end with `<|eot|>` (matching the
                // Anthropic `tool_result` path above), even when the next
                // message is also a tool output: `end_tok` would emit
                // `<|eom|>` for adjacent `tool` messages.
                buf.push_str("\n</tool_output><|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
            other => {
                buf.push_str(&format!("<|start|>{}<|message|>", esc_header(other)));
                extract_content_parts(&m.content, &mut parts, &mut buf, video_cfg)?;
                buf.push_str(end_tok);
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
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_openai_tool_messages_both_end_with_eot() {
        let tool_msg = |id: &str, body: &str| ChatMessage {
            role: "tool".into(),
            content: Value::String(body.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(id.into()),
            name: None,
        };
        // Two adjacent `tool` messages: the first must not take the
        // same-next-role `<|eom|>` terminator.
        let msgs = vec![tool_msg("call_1", "first result"), tool_msg("call_2", "second result")];
        let parts = render_muse_chat_chunks(&msgs, None, true, 512);
        let chunks: Vec<&str> = parts
            .iter()
            .filter_map(|p| match p {
                PromptPart::TextChunk(s) => Some(s.as_str()),
                PromptPart::ImageBytes(_) => None,
            })
            .collect();
        // chunks[0] is the system prompt; chunks[1..=2] are the tool outputs.
        assert_eq!(chunks.len(), 4, "system + 2 tool chunks + generation header");
        assert!(
            chunks[1].ends_with("\n</tool_output><|eot|>"),
            "first tool chunk must end with eot, got: {}",
            chunks[1]
        );
        assert!(
            chunks[2].ends_with("\n</tool_output><|eot|>"),
            "second tool chunk must end with eot, got: {}",
            chunks[2]
        );
        assert!(!chunks[1].contains("<|eom|>"), "first tool chunk leaked eom: {}", chunks[1]);
        assert!(!chunks[2].contains("<|eom|>"), "second tool chunk leaked eom: {}", chunks[2]);
    }
}
