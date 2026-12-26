//! Muse control token IDs, channel-segmentation helpers, and the
//! `ChatMessage` wire type. No rendering or parsing logic lives here.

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
/// Neutralize structural control markers and bare media placeholders in caller-supplied text
/// (matches Meta Muse Glimmer 1.5 GGUF `esc()` macro so reading source files with `< |eot|>` cannot hijack turns).
pub(crate) fn esc_text(value: &str) -> String {
    if !value.contains("<|") && !value.contains("<image>") && !value.contains("<video>") {
        return value.to_string();
    }
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub(crate) fn esc_header(value: &str) -> String {
    esc_text(value).replace(['\r', '\n'], " ")
}

pub(crate) fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[allow(dead_code)]
pub(crate) fn strip_segment_control_tokens(s: &str) -> String {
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
