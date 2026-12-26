//! Shared helpers for the chat test suites.

use super::*;

pub(crate) fn ctrl_tag(name: &str) -> String {
    format!("<|{}|>", name)
}
pub(crate) fn calls_open() -> &'static str {
    "<atem:function_calls>"
}
pub(crate) fn calls_close() -> &'static str {
    "</atem:function_calls>"
}
pub(crate) fn invoke_open(name: &str) -> String {
    format!("<atem:invoke name=\"{}\">", name)
}
pub(crate) fn invoke_close() -> &'static str {
    "</atem:invoke>"
}
pub(crate) fn param_open(name: &str) -> String {
    format!("<atem:parameter name=\"{}\">", name)
}
pub(crate) fn param_close() -> &'static str {
    "</atem:parameter>"
}
pub(crate) fn header(dest: &str) -> String {
    format!("{}assistant to={}{}", ctrl_tag("start"), dest, ctrl_tag("message"))
}
pub(crate) fn test_ctrl() -> MuseControlIds {
    MuseControlIds {
        start: Some(MUSE_FALLBACK_START_ID),
        message: Some(MUSE_FALLBACK_MESSAGE_ID),
        eom: Some(MUSE_FALLBACK_EOM_ID),
        eot: Some(MUSE_FALLBACK_EOT_ID),
    }
}
pub(crate) fn push_body(tokens: &mut Vec<(u32, String)>, next: &mut u32, piece: impl Into<String>) {
    tokens.push((*next, piece.into()));
    *next += 1;
}
pub(crate) fn push_header(tokens: &mut Vec<(u32, String)>, next: &mut u32, dest: &str) {
    tokens.push((MUSE_FALLBACK_START_ID, ctrl_tag("start")));
    push_body(tokens, next, "assistant to=");
    push_body(tokens, next, dest);
    tokens.push((MUSE_FALLBACK_MESSAGE_ID, ctrl_tag("message")));
}


pub(crate) fn run_stream_chunked(raw: &str, started_in_thinking: bool, has_tools: bool, chunk_chars: usize) -> (String, String) {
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
