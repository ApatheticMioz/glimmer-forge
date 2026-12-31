//! Chunk-safe `MuseStreamParser` state machine for streaming ATEM.
//!
//! This parser emits only reasoning/content text deltas. ATEM tool-call
//! blocks (inline in reasoning/commentary and in tool-recipient segments) are
//! suppressed until the turn ends; tool calls are parsed from the complete
//! token list by `parse_assistant_tokens_ex` because parameter decoding and
//! declared-tool-name validation are schema-aware and cannot be finalized
//! from a partial buffer without duplicating that parser state.

use super::atem_parser::recipient_from_header_text;
use super::control::MuseControlIds;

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
                    self.pending.drain(..tag.len());
                    continue;
                }
                if STRAY_ATEM_TAGS.iter().any(|t| t.starts_with(&self.pending) && self.pending.len() < t.len()) {
                    if eof {
                        if self.pending.starts_with("<atem:") || self.pending.starts_with("</atem:") {
                            self.pending.clear();
                        } else {
                            let txt = std::mem::take(&mut self.pending);
                            self.emit_for_current(&txt, out);
                        }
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
