//! `quick-xml`-backed ATEM tag-boundary scanning, opening-tag header parsing,
//! and XML attribute extraction/unescaping.

use quick_xml::events::Event;
use quick_xml::Reader;
use super::atem_parser::{ATEM_INVOKE_CLOSE, ATEM_INVOKE_OPEN, ATEM_PARAM_CLOSE, ATEM_PARAM_OPEN};
use super::control::normalize_duplicated_tool_name;

/// True when `b` can legally terminate an ATEM tag name (`<atem:invoke` / `<atem:parameter`).
#[inline]
pub(super) fn is_tag_boundary_byte(b: u8) -> bool {
    b.is_ascii_whitespace() || b == b'>'
}

/// True when `s` starts with `tag` followed by ASCII whitespace or `>`.
#[inline]
pub(super) fn starts_with_tag_boundary(s: &str, tag: &str) -> bool {
    s.strip_prefix(tag)
        .and_then(|rest| rest.as_bytes().first())
        .is_some_and(|&b| is_tag_boundary_byte(b))
}

/// First occurrence of `tag` in `s[from..]` followed by ASCII whitespace or `>`.
pub(super) fn find_tag_with_boundary(s: &str, from: usize, tag: &str) -> Option<usize> {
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
pub(super) fn is_valid_atem_name(name: &str) -> bool {
    !name.is_empty()
        && !name.bytes().any(|b| {
            matches!(b, b'<' | b'>' | b'"' | b'\'' | b'=') || b.is_ascii_whitespace()
        })
}

fn unescape_xml_attr(raw: &str) -> String {
    quick_xml::escape::unescape(raw)
        .map(|cow| cow.into_owned())
        .unwrap_or_else(|_| raw.to_string())
}

/// Parse an XML attribute from the interior of an opening ATEM tag using
/// `quick-xml` (handles quote styles, whitespace around `=`, attribute-name
/// boundaries so `filename="wrong"` never matches `name="right"`, and entities).
pub(crate) fn extract_xml_attr(tag: &str, attr: &str) -> Option<String> {
    let wrapped = format!("<t {}/>", tag);
    let mut reader = Reader::from_str(&wrapped);
    reader.config_mut().trim_text(false);
    let Ok(Event::Empty(e)) = reader.read_event() else {
        return None;
    };
    let target = attr.as_bytes();
    for a in e.attributes().flatten() {
        if a.key.as_ref() == target {
            return a.unescape_value().ok().map(|cow| cow.into_owned());
        }
    }
    None
}

/// Extract an unclosed attribute value (e.g. `name="web` when `">` was dropped
/// right before `<atem:parameter`).
fn extract_unclosed_xml_attr(tag: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{}={}", attr, quote);
        let mut search = 0usize;
        while let Some(rel) = tag[search..].find(&needle) {
            let pos = search + rel;
            if pos > 0 && !tag.as_bytes()[pos - 1].is_ascii_whitespace() {
                search = pos + needle.len();
                continue;
            }
            let start = pos + needle.len();
            let rest = tag[start..].trim_end();
            let rest = rest.strip_suffix(quote).unwrap_or(rest).trim_end();
            return Some(unescape_xml_attr(rest));
        }
    }
    None
}

/// A parsed tool name is allowed when it is well-formed and either no tools
/// were declared (free-form/legacy) or it matches exactly one declared name
/// after duplicate-name canonicalization.
fn allowed_tool_name(name: &str, declared: &[String]) -> bool {
    is_valid_atem_name(name) && (declared.is_empty() || declared.iter().any(|d| d == name))
}

/// Parse an `<atem:invoke ...>` header starting at `inv_pos`.
/// Returns `Ok((Some(name), inner_start))` for a valid (or cleanly repaired)
/// invoke, `Ok((None, next_cursor))` to skip a malformed or undeclared invoke
/// safely, or `Err(())` when truncated with no closing delimiter.
pub(super) fn parse_invoke_header(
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
            return Ok((if allowed_tool_name(&name, declared) { Some(name) } else { None }, p_pos));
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
    Ok((if allowed_tool_name(&name, declared) { Some(name) } else { None }, tag_end + 1))
}

/// Parse an `<atem:parameter ...>` header starting at `p_pos` inside `inner`.
pub(super) fn parse_param_header(inner: &str, p_pos: usize) -> Result<(Option<String>, usize), ()> {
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

#[cfg(test)]
mod tests {
    use super::extract_xml_attr;

    #[test]
    fn quick_xml_attr_respects_boundaries_and_entities() {
        assert_eq!(
            extract_xml_attr(r#"filename="wrong" name="right""#, "name").as_deref(),
            Some("right")
        );
        assert_eq!(
            extract_xml_attr(r#"name='a&amp;b &quot;c&quot; &#39;d&#39; &lt;e&gt;'"#, "name").as_deref(),
            Some("a&b \"c\" 'd' <e>")
        );
        assert_eq!(extract_xml_attr(r#"filename="only""#, "name"), None);
    }
}
