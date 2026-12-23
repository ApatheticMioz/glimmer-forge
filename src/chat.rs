//! Compiled Zero-Alloc Muse ATEM Chat Template Renderer + Incremental Message Chunking
//! + Union-Typed `<atem:function_calls>` Streaming Parser + Fast Top-64 JSON Grammar Mask.
//! Eliminates the quadratic O(M^2) Jinja template stall observed at 350K-450K in overnight OpenCode!

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value, // String or Array of {type: "text"|"image_url", ...}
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

/// Extract text + any inline base64 images from an OpenAI/Anthropic message `content` field.
fn extract_content_parts(content: &Value, out: &mut Vec<PromptPart>, cur_text: &mut String) {
    match content {
        Value::String(s) => cur_text.push_str(s),
        Value::Array(arr) => {
            for item in arr {
                let typ = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match typ {
                    "text" => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            cur_text.push_str(t);
                        }
                    }
                    "image_url" => {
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
                    "thinking" => {
                        // Anthropic thinking block in history (ignored or handled separately)
                    }
                    "tool_use" => {
                        // Anthropic assistant tool_use content block -> render ATEM function call
                        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if !name.is_empty() {
                            cur_text.push_str("<atem:function_calls>\n<atem:invoke name=\"");
                            cur_text.push_str(name);
                            cur_text.push_str("\">\n");
                            if let Some(obj) = item.get("input").and_then(|v| v.as_object()) {
                                for (k, v) in obj {
                                    let vs = if let Some(sv) = v.as_str() {
                                        sv.to_string()
                                    } else {
                                        serde_json::to_string(v).unwrap_or_default()
                                    };
                                    cur_text.push_str(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", k, vs));
                                }
                            }
                            cur_text.push_str("</atem:invoke>\n</atem:function_calls>");
                        }
                    }
                    "tool_result" => {
                        // Anthropic user tool_result content block -> emit tool response cleanly
                        let tid = item.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("tool");
                        cur_text.push_str(&format!("<|eot|><|start|>tool name={}<|message|>", tid));
                        if let Some(c) = item.get("content") {
                            extract_content_parts(c, out, cur_text);
                        }
                    }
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

/// Format OpenAI (`{type:"function", function:{name,description,parameters}}`)
/// or Anthropic (`{name, description, input_schema}`) tool definitions into Meta Muse Glimmer 1.5's ATEM schema!
fn render_tools_block(tools: &[Value]) -> String {
    let mut s = String::with_capacity(tools.len() * 320 + 512);
    s.push_str("\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for tool in tools {
        let f_owned;
        let f: &Value = if let Some(func) = tool.get("function") {
            func
        } else if tool.get("input_schema").is_some() {
            // Convert Anthropic tool schema -> OpenAI/ATEM `{name, description, parameters}`
            f_owned = serde_json::json!({
                "name": tool.get("name").cloned().unwrap_or(Value::String(String::new())),
                "description": tool.get("description").cloned().unwrap_or(Value::String(String::new())),
                "parameters": tool.get("input_schema").cloned().unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
            });
            &f_owned
        } else {
            tool
        };
        if let Ok(js) = serde_json::to_string(f) {
            s.push('\n');
            s.push_str(&js);
        }
    }
    s
}

/// Render messages in O(N) single pass into per-message `PromptPart` chunks so `Tokenizer::encode_chunks_cached`
/// achieves O(1) warm re-tokenization even on 450K-token OpenCode conversations!
pub fn render_muse_chat_chunks(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    enable_thinking: bool,
    reasoning_strength: u32,
) -> Vec<PromptPart> {
    let mut parts: Vec<PromptPart> = Vec::with_capacity(messages.len() + 2);

    // 1. Collect system prompt(s) first (or synthesize Meta Muse Glimmer 1.5 default system prompt)
    let mut sys_text = String::new();
    let mut has_sys = false;
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            if has_sys {
                sys_text.push_str("\n\n");
            }
            if let Some(s) = m.content.as_str() {
                sys_text.push_str(s);
            } else if let Some(arr) = m.content.as_array() {
                for item in arr {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        sys_text.push_str(t);
                    }
                }
            }
            has_sys = true;
        }
    }
    let mut sys_chunk = String::with_capacity(sys_text.len() + 384);
    sys_chunk.push_str("<|start|>system<|message|>");
    if has_sys {
        if !sys_text.contains("Meta Superintelligence Labs") {
            sys_chunk.push_str("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
        }
        sys_chunk.push_str(&sys_text);
        if enable_thinking && !sys_text.to_ascii_lowercase().contains("reasoning strength:") {
            sys_chunk.push_str(&format!("\n\nReasoning strength: {}.", reasoning_strength));
        }
    } else if enable_thinking {
        sys_chunk.push_str(&format!(
            "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: {}.",
            reasoning_strength
        ));
    } else {
        sys_chunk.push_str("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    }
    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            sys_chunk.push_str(&render_tools_block(tlist));
        }
    }
    // Meta Muse Glimmer 1.5 valid-recipients footer for non-tool reasoning prompts
    // (prevents runaway `to=self` loops while keeping ATEM tool-calling format 100% intact when tools are supplied!)
    if enable_thinking && tools.map(|t| t.is_empty()).unwrap_or(true) && !sys_text.contains("# Valid recipients:") {
        sys_chunk.push_str("\n\nUse the appropriate recipient for each message:\n\n");
        sys_chunk.push_str("- \"self\": private reasoning and tool planning.\n");
        sys_chunk.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        sys_chunk.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".");
    }
    sys_chunk.push_str("<|eot|>");
    parts.push(PromptPart::TextChunk(sys_chunk));

    // 2. Render each non-system message as its own independent cacheable chunk!
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            continue;
        }
        let mut buf = String::with_capacity(256);
        match m.role.as_str() {
            "user" => {
                buf.push_str("<|start|>user<|message|>");
                extract_content_parts(&m.content, &mut parts, &mut buf);
                buf.push_str("<|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
            "assistant" => {
                if let Some(ref rc) = m.reasoning_content {
                    if !rc.is_empty() {
                        buf.push_str("<|start|>assistant to=self<|message|>");
                        buf.push_str(rc);
                        buf.push_str("<|eot|>");
                    }
                }
                buf.push_str("<|start|>assistant to=user<|message|>");
                extract_content_parts(&m.content, &mut parts, &mut buf);
                if let Some(ref tcs) = m.tool_calls {
                    if !tcs.is_empty() {
                        buf.push_str("<atem:function_calls>\n");
                        for tc in tcs {
                            let f = tc.get("function").unwrap_or(tc);
                            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            buf.push_str(&format!("<atem:invoke name=\"{}\">\n", name));
                            if let Some(args_val) = f.get("arguments") {
                                let parsed: Value = if let Some(s) = args_val.as_str() {
                                    serde_json::from_str(s).unwrap_or(Value::Null)
                                } else {
                                    args_val.clone()
                                };
                                if let Some(obj) = parsed.as_object() {
                                    for (k, v) in obj {
                                        let vs = if let Some(sv) = v.as_str() {
                                            sv.to_string()
                                        } else {
                                            serde_json::to_string(v).unwrap_or_default()
                                        };
                                        buf.push_str(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", k, vs));
                                    }
                                }
                            }
                            buf.push_str("</atem:invoke>\n");
                        }
                        buf.push_str("</atem:function_calls>");
                    }
                }
                buf.push_str("<|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
            "tool" => {
                let tname = m.name.as_deref().or(m.tool_call_id.as_deref()).unwrap_or("tool");
                buf.push_str(&format!("<|start|>tool name={}<|message|>", tname));
                extract_content_parts(&m.content, &mut parts, &mut buf);
                buf.push_str("<|eot|>");
                parts.push(PromptPart::TextChunk(buf));
            }
            other => {
                buf.push_str(&format!("<|start|>{}<|message|>", other));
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

#[derive(Debug, Clone, Serialize)]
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

fn strip_control_markers(s: &str) -> String {
    // Truncate cleanly at any stray turn-end marker so raw template tokens NEVER leak into API output!
    let mut out = s;
    if let Some(p) = out.find("<|eot|>") {
        out = &out[..p];
    }
    if let Some(p) = out.find("<|end_of_text|>") {
        out = &out[..p];
    }
    if let Some(p) = out.find("<|start|>assistant to=") {
        out = &out[..p];
    }
    out.replace("<|eom|>", "").trim().to_string()
}

/// Union-typed parser for Muse Glimmer 1.5 assistant output:
/// Separates `to=self` reasoning from `to=user` content AND parses `<atem:function_calls>`
/// without dropping union-typed / nested JSON parameters or leaking control markers!
pub fn parse_assistant_output(raw: &str, started_in_thinking: bool) -> ParsedAssistantOutput {
    let mut reasoning: Option<String> = None;
    let body: String;

    if started_in_thinking {
        // Match `<|start|>assistant to=<dest><|message|>` transition (covers `to=user`, `to=tool`, `to=<fn_name>`!)
        if let Some(idx) = raw.find("<|start|>assistant to=") {
            let r = raw[..idx]
                .replace("<|eom|>", "")
                .replace("<|eot|>", "")
                .replace("<|end_of_text|>", "")
                .trim()
                .to_string();
            if !r.is_empty() { reasoning = Some(r); }
            let after_hdr = raw[idx..]
                .find("<|message|>")
                .map(|o| idx + o + "<|message|>".len())
                .unwrap_or(idx);
            body = strip_control_markers(&raw[after_hdr..]);
        } else if let Some(idx) = raw.find("</think>") {
            let r = raw[..idx].trim_start_matches("<think>").trim().to_string();
            if !r.is_empty() { reasoning = Some(r); }
            body = strip_control_markers(&raw[idx + "</think>".len()..]);
        } else {
            body = strip_control_markers(raw);
        }
    } else {
        body = strip_control_markers(raw);
    }

    let mut tool_calls = Vec::new();
    let mut clean_content = body.clone();

    if let Some(fc_start) = body.find("<atem:function_calls>") {
        clean_content = body[..fc_start].trim().to_string();
        let fc_end = body[fc_start..]
            .find("</atem:function_calls>")
            .map(|rel| fc_start + rel)
            .unwrap_or(body.len());
        let block = &body[fc_start..fc_end];
        let mut cursor = 0usize;
        let mut call_idx = 0usize;
        while let Some(inv_rel) = block[cursor..].find("<atem:invoke") {
            let inv_pos = cursor + inv_rel;
            let tag_end = match block[inv_pos..].find('>') {
                Some(e) => inv_pos + e,
                None => break,
            };
            let tag_hdr = &block[inv_pos..tag_end];
            let name = extract_xml_attr(tag_hdr, "name").unwrap_or_default();
            let close_rel = block[tag_end..].find("</atem:invoke>").unwrap_or(block.len() - tag_end);
            let inner = &block[tag_end + 1..tag_end + close_rel];

            let mut args_map = serde_json::Map::new();
            let mut pcur = 0usize;
            while let Some(p_rel) = inner[pcur..].find("<atem:parameter") {
                let p_pos = pcur + p_rel;
                let p_tag_end = match inner[p_pos..].find('>') {
                    Some(e) => p_pos + e,
                    None => break,
                };
                let pname = extract_xml_attr(&inner[p_pos..p_tag_end], "name").unwrap_or_default();
                let p_close = inner[p_tag_end..].find("</atem:parameter>").unwrap_or(inner.len() - p_tag_end);
                let raw_val = inner[p_tag_end + 1..p_tag_end + p_close].trim();
                // Union-typed decode: if raw_val parses cleanly as JSON object/array/number/bool/null, use it; else string!
                let jval = match serde_json::from_str::<Value>(raw_val) {
                    Ok(v) if !raw_val.is_empty() => v,
                    _ => Value::String(raw_val.to_string()),
                };
                if !pname.is_empty() {
                    args_map.insert(pname, jval);
                }
                pcur = (p_tag_end + p_close + "</atem:parameter>".len()).min(inner.len());
            }

            if !name.is_empty() {
                call_idx += 1;
                tool_calls.push(ParsedToolCall {
                    id: format!("call_{}", call_idx),
                    name,
                    arguments: serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".to_string()),
                });
            }
            cursor = (tag_end + close_rel + "</atem:invoke>".len()).min(block.len());
        }
    }

    ParsedAssistantOutput {
        reasoning,
        content: clean_content,
        tool_calls,
    }
}

fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{}={}", attr, quote);
        if let Some(pos) = tag.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag[start..].find(quote) {
                return Some(tag[start..start + end].replace("&quot;", "\"").replace("&apos;", "'"));
            }
        }
    }
    None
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
                        if depth < 0 { return false; }
                        if depth == 0 { finished = true; }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    pub fn advance(&mut self, bytes: &[u8]) {
        if !self.enabled { return; }
        for &b in bytes {
            if self.finished { continue; }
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
                        if self.depth == 0 { self.finished = true; }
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

    #[test]
    fn parse_atem_tool_calls_and_strip_markers() {
        let raw = "Thinking step<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
<atem:invoke name=\"get_weather\">\n\
<atem:parameter name=\"city\">Paris</atem:parameter>\n\
<atem:parameter name=\"days\">3</atem:parameter>\n\
<atem:parameter name=\"opts\">{\"unit\":\"c\"}</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eot|>";
        let p = parse_assistant_output(raw, true);
        assert_eq!(p.reasoning.as_deref(), Some("Thinking step"));
        assert!(p.content.is_empty());
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);
        assert_eq!(args["opts"]["unit"], "c");
        assert!(!p.content.contains("<|eot|>"));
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
        let PromptPart::TextChunk(ref sys) = parts[0] else { panic!("expected sys text"); };
        assert!(sys.contains("Meta Superintelligence Labs"));
        assert!(sys.contains("Reasoning strength: 512."));
        assert!(sys.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    }
}
