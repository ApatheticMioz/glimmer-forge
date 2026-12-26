//! Tool-block rendering for the Muse ATEM template.

use rustc_hash::FxHashMap;
use serde_json::Value;
use super::control::{esc_header, esc_text, ChatMessage};

pub(crate) fn format_fn_line(name: &str, desc: &str, params: Option<&Value>, deferred: bool) -> String {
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
pub(crate) fn render_tools_block(tools: &[Value]) -> String {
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

pub(crate) fn render_valid_recipients(tools: Option<&[Value]>) -> String {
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
pub(crate) fn build_tool_id_map(messages: &[ChatMessage]) -> FxHashMap<String, String> {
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
