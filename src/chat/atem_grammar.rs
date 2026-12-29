//! `llguidance` Lark grammar generator for declared Muse ATEM tool calls.
//!
//! Opt-in at serving time via `GLIMMER_ATEM_GRAMMAR=1` (default off so
//! unconstrained `680–889 tok/s` coding throughput is unchanged unless enabled).

use super::control::declared_tool_names;
use super::schema::{build_param_schema_map, ParamSchemaKind};
use serde_json::Value;

/// True when generation-time ATEM Lark grammar enforcement is enabled via
/// `GLIMMER_ATEM_GRAMMAR=1`.
pub fn atem_grammar_enabled() -> bool {
    std::env::var("GLIMMER_ATEM_GRAMMAR").ok().as_deref() == Some("1")
}

/// Escape a string literal for `llguidance` Lark double-quoted terminals.
fn lark_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn param_value_rule(kind: ParamSchemaKind) -> &'static str {
    match kind {
        ParamSchemaKind::Boolean => r#"/(true|false|null)/"#,
        ParamSchemaKind::NumberOrInt => r#"/(null|-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?)/"#,
        ParamSchemaKind::JsonStructured => "json_value",
        ParamSchemaKind::StringOnly | ParamSchemaKind::Any => "param_body",
    }
}

/// Build an `llguidance` Lark grammar enforcing valid `<atem:function_calls>`
/// blocks restricted to the declared tools and their declared parameters.
///
/// Missing `">"` (e.g. `<atem:invoke name="web<atem:parameter name=`),
/// undeclared tool names, and malformed closing tags are rejected at generation time.
/// `StringOnly`/`Any` parameter bodies stay open (lazy until `</atem:parameter>`).
pub fn build_atem_tool_grammar(tools: &[Value]) -> Option<String> {
    let declared = declared_tool_names(Some(tools));
    if declared.is_empty() {
        return None;
    }
    let schema_map = build_param_schema_map(Some(tools));

    let mut rules = Vec::with_capacity(declared.len());
    let mut tool_alts = Vec::with_capacity(declared.len());
    let mut uses_json = false;

    for (ti, tname) in declared.iter().enumerate() {
        let rule_name = format!("invoke_{}", ti);
        tool_alts.push(rule_name.clone());

        let mut params: Vec<(String, ParamSchemaKind)> = schema_map
            .iter()
            .filter(|((fn_name, _), _)| fn_name == tname)
            .map(|((_, p_name), &kind)| (p_name.clone(), kind))
            .collect();
        params.sort_by(|a, b| a.0.cmp(&b.0));

        let open_inv = lark_quote(&format!("<atem:invoke name=\"{}\">", tname));
        let close_inv = lark_quote("</atem:invoke>");

        if params.is_empty() {
            rules.push(format!("{}: {} /\\s*/ {}", rule_name, open_inv, close_inv));
        } else {
            let mut param_alts = Vec::with_capacity(params.len());
            for (pname, kind) in &params {
                if *kind == ParamSchemaKind::JsonStructured {
                    uses_json = true;
                }
                let p_open = lark_quote(&format!("<atem:parameter name=\"{}\">", pname));
                match kind {
                    ParamSchemaKind::StringOnly | ParamSchemaKind::Any => {
                        param_alts.push(format!("({} param_body)", p_open));
                    }
                    _ => {
                        let p_close = lark_quote("</atem:parameter>");
                        param_alts.push(format!("({} {} {})", p_open, param_value_rule(*kind), p_close));
                    }
                }
            }
            let param_rule = format!("param_{}", ti);
            rules.push(format!("{}: {}", param_rule, param_alts.join(" | ")));
            rules.push(format!(
                "{}: {} (/\\s*/ {})* /\\s*/ {}",
                rule_name, open_inv, param_rule, close_inv
            ));
        }
    }

    let mut g = String::with_capacity(1024);
    g.push_str("start: \"<atem:function_calls>\" (/\\s*/ invoke_any)+ /\\s*/ \"</atem:function_calls>\"\n");
    g.push_str(&format!("invoke_any: {}\n", tool_alts.join(" | ")));
    for r in rules {
        g.push_str(&r);
        g.push('\n');
    }
    // StringOnly/Any parameter body: lazy generation terminating on `</atem:parameter>`.
    g.push_str("param_body[stop=\"</atem:parameter>\"]: /(.|\\n)*/\n");
    if uses_json {
        g.push_str("json_value: %json {\"type\": [\"object\", \"array\", \"null\"]}\n");
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::json_guard::GrammarEngine;
    use serde_json::json;

    fn matches_grammar(engine: &GrammarEngine, lark: &str, text: &[u8]) -> bool {
        let mut m = engine.compile_lark(lark.to_string()).expect("valid ATEM Lark grammar");
        for &b in text {
            if m.is_stopped() {
                return false;
            }
            if m.consume_token(b as u32).is_err() {
                return false;
            }
        }
        m.is_accepting().unwrap_or(false)
    }

    #[test]
    fn atem_lark_grammar_accepts_valid_and_blocks_missing_gt_and_undeclared() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "web",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "limit": { "type": "integer" }
                    }
                }
            }
        })];
        let lark = build_atem_tool_grammar(&tools).expect("grammar generated");
        let engine = GrammarEngine::single_byte().unwrap();

        let valid = b"<atem:function_calls><atem:invoke name=\"web\"><atem:parameter name=\"query\">rust llguidance</atem:parameter><atem:parameter name=\"limit\">5</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(matches_grammar(&engine, &lark, valid));

        // Blocks missing `">` before `<atem:parameter name=`!
        let missing_gt = b"<atem:function_calls><atem:invoke name=\"web<atem:parameter name=\"query\">x</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(!matches_grammar(&engine, &lark, missing_gt));

        // Blocks undeclared tool name!
        let undeclared = b"<atem:function_calls><atem:invoke name=\"evil\"><atem:parameter name=\"query\">x</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(!matches_grammar(&engine, &lark, undeclared));

        // Blocks undeclared parameter name!
        let bad_param = b"<atem:function_calls><atem:invoke name=\"web\"><atem:parameter name=\"bogus\">x</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(!matches_grammar(&engine, &lark, bad_param));

        // Blocks non-integer value for `limit`!
        let bad_type = b"<atem:function_calls><atem:invoke name=\"web\"><atem:parameter name=\"limit\">five</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(!matches_grammar(&engine, &lark, bad_type));
    }
}
