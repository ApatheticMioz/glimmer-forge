//! Structural-lookahead ATEM parser: invoke/parameter segmentation and
//! non-streaming assistant-output parsing.

use serde_json::Value;
use super::control::{
    declared_tool_names, normalize_duplicated_tool_name, strip_segment_control_tokens,
    MuseControlIds,
};
use super::schema::{build_param_schema_map, decode_atem_param_value, ParamSchemaKind};

use rustc_hash::FxHashMap;
use serde::Serialize;
pub(crate) const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
pub(crate) const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";
pub(crate) const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
pub(crate) const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
pub(crate) const ATEM_PARAM_OPEN: &str = "<atem:parameter";
pub(crate) const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";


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

/// Advance past ASCII whitespace starting at byte `i` in `s`.
pub(crate) fn skip_ascii_ws(s: &str, mut i: usize) -> usize {
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// True when `b` can legally terminate an ATEM tag name (`<atem:invoke` / `<atem:parameter`).
#[inline]
fn is_tag_boundary_byte(b: u8) -> bool {
    b.is_ascii_whitespace() || b == b'>'
}

/// True when `s` starts with `tag` followed by ASCII whitespace or `>`.
#[inline]
fn starts_with_tag_boundary(s: &str, tag: &str) -> bool {
    s.strip_prefix(tag)
        .and_then(|rest| rest.as_bytes().first())
        .is_some_and(|&b| is_tag_boundary_byte(b))
}

/// First occurrence of `tag` in `s[from..]` followed by ASCII whitespace or `>`.
fn find_tag_with_boundary(s: &str, from: usize, tag: &str) -> Option<usize> {
    let mut cursor = from.min(s.len());
    while let Some(rel) = s[cursor..].find(tag) {
        let pos = cursor + rel;
        let after = pos + tag.len();
        if after < s.len() && is_tag_boundary_byte(s.as_bytes()[after]) {
            return Some(pos);
        }
        cursor = after;
    }
    None
}

/// Valid ATEM tool or parameter name: non-empty, no XML metacharacters, quotes, `=`, or whitespace.
#[inline]
fn is_valid_atem_name(name: &str) -> bool {
    !name.is_empty()
        && !name.bytes().any(|b| {
            matches!(b, b'<' | b'>' | b'"' | b'\'' | b'=') || b.is_ascii_whitespace()
        })
}

/// True when the invoke-close at byte `pos` in `s` is structural: after
/// optional ASCII whitespace the next thing is another invoke opener, a
/// calls-close, or end-of-block. Literal closes inside code strings (e.g.
/// followed by a raw-string terminator) fail this check.
pub(crate) fn is_structural_invoke_close_at(s: &str, pos: usize) -> bool {
    let after = skip_ascii_ws(s, pos + ATEM_INVOKE_CLOSE.len());
    after >= s.len()
        || starts_with_tag_boundary(&s[after..], ATEM_INVOKE_OPEN)
        || s[after..].starts_with(ATEM_CALLS_CLOSE)
}

/// First structural invoke-close at or after `from`, or `None` when no
/// candidate is structural (truncated turn: caller recovers to block end,
/// or falls back to the first candidate for prose-followed closes).
pub(crate) fn find_structural_invoke_close(block: &str, from: usize) -> Option<usize> {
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
pub(crate) fn find_structural_param_close(inner: &str, from: usize) -> Option<usize> {
    let mut cursor = from.min(inner.len());
    while let Some(rel) = inner[cursor..].find(ATEM_PARAM_CLOSE) {
        let pos = cursor + rel;
        let after = skip_ascii_ws(inner, pos + ATEM_PARAM_CLOSE.len());
        if after >= inner.len() {
            return Some(pos);
        }
        if starts_with_tag_boundary(&inner[after..], ATEM_PARAM_OPEN) {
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

/// First structural `</atem:function_calls>` closing a block that started at
/// `from`. Requires a preceding `</atem:invoke>` (modulo ASCII whitespace) and
/// rejects closes inside an outer parameter value (where an unmatched
/// `</atem:parameter>` or `</atem:invoke>` follows before the next
/// `<atem:function_calls>`). Preserves prose between separate inline blocks
/// while keeping literal `</atem:function_calls>` inside code values intact.
fn find_structural_calls_close(seg: &str, from: usize) -> Option<usize> {
    let mut cursor = from.min(seg.len());
    while let Some(rel) = seg[cursor..].find(ATEM_CALLS_CLOSE) {
        let pos = cursor + rel;
        let after = skip_ascii_ws(seg, pos + ATEM_CALLS_CLOSE.len());
        if seg[from..pos].trim_end().ends_with(ATEM_INVOKE_CLOSE) {
            let tail_limit = seg[after..]
                .find(ATEM_CALLS_OPEN)
                .map(|r| after + r)
                .unwrap_or(seg.len());
            let tail = &seg[after..tail_limit];
            let has_outer_param_close = tail.contains(ATEM_PARAM_CLOSE);
            let has_outer_invoke_close = tail.contains(ATEM_INVOKE_CLOSE)
                && find_tag_with_boundary(tail, 0, ATEM_INVOKE_OPEN).is_none();
            if !has_outer_param_close && !has_outer_invoke_close {
                return Some(pos);
            }
        }
        cursor = pos + ATEM_CALLS_CLOSE.len();
    }
    None
}

/// Extract an unclosed attribute value (e.g. `name="web` when `">` was dropped
/// right before `<atem:parameter`).
fn extract_unclosed_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{}={}", attr, quote);
        if let Some(pos) = tag.find(&needle) {
            let start = pos + needle.len();
            let rest = tag[start..].trim_end();
            let rest = rest.strip_suffix(quote).unwrap_or(rest).trim_end();
            return Some(unescape_xml_attr(rest));
        }
    }
    None
}

/// Parse an `<atem:invoke ...>` header starting at `inv_pos`.
/// Returns `Ok(Some((name, inner_start)))` for a valid (or cleanly repaired)
/// invoke, `Ok(None)` to skip a malformed invoke safely and continue at
/// `next_cursor`, or `Err(())` when truncated with no closing delimiter.
fn parse_invoke_header(
    block: &str,
    inv_pos: usize,
    declared: &[String],
) -> Result<(Option<String>, usize), ()> {
    let hdr_start = inv_pos + ATEM_INVOKE_OPEN.len();
    let next_gt = block[hdr_start..].find('>').map(|e| hdr_start + e);
    let next_param = find_tag_with_boundary(block, hdr_start, ATEM_PARAM_OPEN);
    let next_invoke = find_tag_with_boundary(block, hdr_start, ATEM_INVOKE_OPEN);
    let next_inv_close = block[hdr_start..].find(ATEM_INVOKE_CLOSE).map(|e| hdr_start + e);

    // Malformed opener missing `">` directly before `<atem:parameter`:
    // e.g. `<atem:invoke name="web<atem:parameter name="query">...`
    if let Some(p_pos) = next_param {
        let before_gt = next_gt.is_none_or(|gt| p_pos < gt);
        let before_inv = next_invoke.is_none_or(|ni| p_pos < ni)
            && next_inv_close.is_none_or(|nc| p_pos < nc);
        if before_gt && before_inv {
            let raw_hdr = &block[hdr_start..p_pos];
            let raw_name = extract_xml_attr(raw_hdr, "name")
                .or_else(|| extract_unclosed_xml_attr(raw_hdr, "name"))
                .unwrap_or_default();
            let name = normalize_duplicated_tool_name(&raw_name, declared);
            let allowed = is_valid_atem_name(&name)
                && (declared.is_empty() || declared.iter().any(|d| d == &name));
            return Ok((if allowed { Some(name) } else { None }, p_pos));
        }
    }

    let Some(tag_end) = next_gt else {
        return Err(());
    };
    if let Some(ni) = next_invoke.filter(|&ni| ni < tag_end) {
        return Ok((None, ni));
    }
    if let Some(nc) = next_inv_close.filter(|&nc| nc < tag_end) {
        return Ok((None, nc));
    }

    let tag_hdr = &block[hdr_start..tag_end];
    let raw_name = extract_xml_attr(tag_hdr, "name").unwrap_or_default();
    let name = normalize_duplicated_tool_name(&raw_name, declared);
    let valid = is_valid_atem_name(&name);
    Ok((if valid { Some(name) } else { None }, tag_end + 1))
}

/// Parse an `<atem:parameter ...>` header starting at `p_pos` inside `inner`.
fn parse_param_header(inner: &str, p_pos: usize) -> Result<(Option<String>, usize), ()> {
    let hdr_start = p_pos + ATEM_PARAM_OPEN.len();
    let next_gt = inner[hdr_start..].find('>').map(|e| hdr_start + e);
    let next_param = find_tag_with_boundary(inner, hdr_start, ATEM_PARAM_OPEN);
    let next_close = inner[hdr_start..].find(ATEM_PARAM_CLOSE).map(|e| hdr_start + e);

    // Do not swallow across a following parameter opener or close when `">` is missing.
    if let Some(np) = next_param.filter(|&np| next_gt.is_none_or(|gt| np < gt)) {
        return Ok((None, np));
    }
    if let Some(nc) = next_close.filter(|&nc| next_gt.is_none_or(|gt| nc < gt)) {
        return Ok((None, (nc + ATEM_PARAM_CLOSE.len()).min(inner.len())));
    }

    let Some(p_tag_end) = next_gt else {
        return Err(());
    };
    let pname = extract_xml_attr(&inner[hdr_start..p_tag_end], "name").unwrap_or_default();
    let valid = is_valid_atem_name(&pname);
    Ok((if valid { Some(pname) } else { None }, p_tag_end + 1))
}

/// Detect a line-start unclosed-parameter boundary before another declared
/// parameter of the same tool that has not yet been populated. Only activates
/// when `schema_map` is populated, so literal `<atem:parameter` text inside
/// code parameters (like `write_file`) is never split.
fn find_unclosed_param_next_opener(
    inner: &str,
    from: usize,
    tool_name: &str,
    schema_map: &FxHashMap<(String, String), ParamSchemaKind>,
    seen: &serde_json::Map<String, Value>,
) -> Option<usize> {
    if schema_map.is_empty() {
        return None;
    }
    let mut cursor = from.min(inner.len());
    while let Some(np) = find_tag_with_boundary(inner, cursor, ATEM_PARAM_OPEN) {
        let prefix = &inner[from..np];
        // A preceding `</atem:parameter>` means the current parameter may be closed or holding code.
        if prefix.contains(ATEM_PARAM_CLOSE) {
            return None;
        }
        // Require the candidate opener to sit at the start of a new line.
        let line_prefix_ok = if let Some(nl) = prefix.rfind('\n') {
            prefix[nl + 1..].bytes().all(|b| b == b' ' || b == b'\t' || b == b'\r')
        } else {
            false
        };
        if line_prefix_ok {
            if let Ok((Some(next_pname), _)) = parse_param_header(inner, np) {
                if !seen.contains_key(&next_pname)
                    && schema_map.contains_key(&(tool_name.to_string(), next_pname))
                {
                    return Some(np);
                }
            }
        }
        cursor = np + ATEM_PARAM_OPEN.len();
    }
    None
}

/// Recipient named by a header buffer accumulated between a real start
/// control token and the following message control token, or `None` when
/// the buffer is not an `assistant to=<dest>` header.
pub(crate) fn recipient_from_header_text(header: &str) -> Option<String> {
    let dest = header.trim().strip_prefix("assistant to=")?.trim();
    if dest.is_empty() {
        None
    } else {
        Some(dest.to_string())
    }
}
pub(crate) fn extract_atem_invokes(
    block: &str,
    schema_map: &FxHashMap<(String, String), ParamSchemaKind>,
    declared: &[String],
    req_id: u64,
    call_idx: &mut usize,
    out_calls: &mut Vec<ParsedToolCall>,
) {
    let mut cursor = 0usize;
    while let Some(inv_pos) = find_tag_with_boundary(block, cursor, ATEM_INVOKE_OPEN) {
        let (maybe_name, inner_start) = match parse_invoke_header(block, inv_pos, declared) {
            Ok(v) => v,
            Err(()) => break,
        };
        let Some(name) = maybe_name else {
            // Invalid/malformed invoke name: advance past the broken opener
            // without emitting a bogus tool call (and if `inner_start` points
            // to a following invoke/close, let the next iteration handle it).
            if inner_start > inv_pos + ATEM_INVOKE_OPEN.len()
                && (starts_with_tag_boundary(&block[inner_start..], ATEM_INVOKE_OPEN)
                    || block[inner_start..].starts_with(ATEM_INVOKE_CLOSE))
            {
                cursor = inner_start;
            } else {
                cursor = match find_structural_invoke_close(block, inner_start) {
                    Some(pos) => (pos + ATEM_INVOKE_CLOSE.len()).min(block.len()),
                    None => inner_start.max(inv_pos + ATEM_INVOKE_OPEN.len()),
                };
            }
            continue;
        };
        // Structural invoke-close only; literal closes inside code values
        // are skipped. Fall back to the first candidate (prose-followed
        // close) or end-of-block (truncated turn) when none is structural.
        let close_pos = match find_structural_invoke_close(block, inner_start) {
            Some(pos) => pos,
            None => match block[inner_start..].find(ATEM_INVOKE_CLOSE) {
                Some(rel) => inner_start + rel,
                None => block.len(),
            },
        };
        let inner = &block[inner_start..close_pos];

        let mut args_map = serde_json::Map::new();
        let mut pcur = 0usize;
        while let Some(p_pos) = find_tag_with_boundary(inner, pcur, ATEM_PARAM_OPEN) {
            let (maybe_pname, val_start) = match parse_param_header(inner, p_pos) {
                Ok(v) => v,
                Err(()) => break,
            };
            let Some(pname) = maybe_pname else {
                pcur = val_start.max(p_pos + ATEM_PARAM_OPEN.len());
                continue;
            };
            if let Some(next_op) =
                find_unclosed_param_next_opener(inner, val_start, &name, schema_map, &args_map)
            {
                let raw_val = inner[val_start..next_op]
                    .strip_suffix("\r\n")
                    .or_else(|| inner[val_start..next_op].strip_suffix('\n'))
                    .unwrap_or(&inner[val_start..next_op]);
                let kind = schema_map
                    .get(&(name.clone(), pname.clone()))
                    .copied()
                    .unwrap_or(ParamSchemaKind::Any);
                args_map.insert(pname, decode_atem_param_value(raw_val, kind));
                pcur = next_op;
                continue;
            }
            match find_structural_param_close(inner, val_start) {
                Some(p_close) => {
                    // CRITICAL: do NOT trim `raw_val` - spaces preserved!
                    let raw_val = &inner[val_start..p_close];
                    let kind = schema_map
                        .get(&(name.clone(), pname.clone()))
                        .copied()
                        .unwrap_or(ParamSchemaKind::Any);
                    let jval = decode_atem_param_value(raw_val, kind);
                    args_map.insert(pname, jval);
                    pcur = (p_close + ATEM_PARAM_CLOSE.len()).min(inner.len());
                }
                None => {
                    // Truncated: last parameter has no closing tag before
                    // invoke-close / end-of-block. Recover its value.
                    let raw_val = &inner[val_start..];
                    let kind = schema_map
                        .get(&(name.clone(), pname.clone()))
                        .copied()
                        .unwrap_or(ParamSchemaKind::Any);
                    let jval = decode_atem_param_value(raw_val, kind);
                    args_map.insert(pname, jval);
                    break;
                }
            }
        }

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
        cursor = if close_pos < block.len() && block[close_pos..].starts_with(ATEM_INVOKE_CLOSE) {
            (close_pos + ATEM_INVOKE_CLOSE.len()).min(block.len())
        } else {
            block.len()
        };
    }
}


/// Extract any real `<atem:function_calls>\s*<atem:invoke ...>...</atem:function_calls>` blocks
pub(crate) fn split_inline_atem_blocks(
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
        if starts_with_tag_boundary(trimmed_after, ATEM_INVOKE_OPEN) {
            clean.push_str(&body[cursor..start]);
            // Structural close preserves prose between separate inline blocks
            // while skipping literal `</atem:function_calls>` inside code values.
            let (end_content, next_cur) = match find_structural_calls_close(body, after_open) {
                Some(close_pos) => (close_pos, close_pos + ATEM_CALLS_CLOSE.len()),
                None => match body[after_open..].rfind(ATEM_CALLS_CLOSE) {
                    Some(close_rel) => (
                        after_open + close_rel,
                        after_open + close_rel + ATEM_CALLS_CLOSE.len(),
                    ),
                    None => (body.len(), body.len()),
                },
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
pub(crate) fn parse_segments(
    segments: &[(String, String)],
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

    for (rec, seg) in segments {
        match rec.as_str() {
            "self" => {
                let cleaned = split_inline_atem_blocks(
                    seg,
                    has_tools,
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
                    has_tools,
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
                // Dedicated tool recipient -> NEVER emit to content. Match
                // structurally across one or more calls blocks in the segment.
                let mut cur = 0usize;
                while let Some(inv_pos) = find_tag_with_boundary(seg, cur, ATEM_INVOKE_OPEN) {
                    if let Some(open_rel) = seg[cur..inv_pos].find(ATEM_CALLS_OPEN) {
                        let open_pos = cur + open_rel;
                        let after_open = open_pos + ATEM_CALLS_OPEN.len();
                        let (end, next_cur) = match find_structural_calls_close(seg, after_open) {
                            Some(pos) => (pos, pos + ATEM_CALLS_CLOSE.len()),
                            None => match seg[after_open..].rfind(ATEM_CALLS_CLOSE) {
                                Some(r) => (after_open + r, after_open + r + ATEM_CALLS_CLOSE.len()),
                                None => (seg.len(), seg.len()),
                            },
                        };
                        extract_atem_invokes(&seg[open_pos..end], schema_map, declared, req_id, &mut call_idx, &mut tool_calls);
                        cur = next_cur;
                    } else {
                        extract_atem_invokes(&seg[inv_pos..], schema_map, declared, req_id, &mut call_idx, &mut tool_calls);
                        break;
                    }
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
    parse_segments(&segments, has_tools, &schema_map, &declared, req_id)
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
    parse_segments(&segments, has_tools, &schema_map, &declared, req_id)
}


fn unescape_xml_attr(raw: &str) -> String {
    raw.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

pub(crate) fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{}={}", attr, quote);
        if let Some(pos) = tag.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag[start..].find(quote) {
                return Some(unescape_xml_attr(&tag[start..start + end]));
            }
        }
    }
    None
}

