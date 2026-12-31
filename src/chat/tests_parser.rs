//! Parser and streaming state-machine tests.

use super::*;
use super::tests::*;
use serde_json::json;

use serde_json::Value;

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
        assert!(!r.contains("<atem:"), "step={} leaked open tag in reasoning: {:?}", step, r);
        assert!(!c.contains("<atem:"), "step={} leaked open tag in content: {:?}", step, c);
        assert!(!r.contains("</atem:"), "step={} leaked close tag in reasoning: {:?}", step, r);
        assert!(!c.contains("</atem:"), "step={} leaked close tag in content: {:?}", step, c);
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

#[test]
fn yahtzee_missing_quote_gt_before_param_recovers_tool_and_args() {
    // Exact p1n16-yahtzee turn #02 regression: missing `">` between `web` and `<atem:parameter`.
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "web",
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string" } }
            }
        }
    })];
    let query = "Yahtzee multiple Yahtzee bonus 100 points rules";
    let mut tokens: Vec<(u32, String)> = Vec::new();
    let mut next = 1000u32;
    push_body(&mut tokens, &mut next, "Search web.");
    tokens.push((MUSE_FALLBACK_EOM_ID, ctrl_tag("eom")));
    push_header(&mut tokens, &mut next, "web");
    push_body(&mut tokens, &mut next, calls_open());
    push_body(&mut tokens, &mut next, "<atem:invoke name=\"web");
    push_body(&mut tokens, &mut next, param_open("query"));
    push_body(&mut tokens, &mut next, query);
    push_body(&mut tokens, &mut next, param_close());
    push_body(&mut tokens, &mut next, invoke_close());
    push_body(&mut tokens, &mut next, calls_close());
    tokens.push((MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")));

    let p = parse_assistant_tokens_ex(&tokens, test_ctrl(), true, Some(&tools), 48);
    assert_eq!(p.tool_calls.len(), 1, "expected 1 repaired call: {:?}", p.tool_calls);
    assert_eq!(p.tool_calls[0].name, "web");
    let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
    assert_eq!(args["query"], query);
    assert_eq!(p.reasoning.as_deref(), Some("Search web."));

    // Also recover when closing quote was emitted but `>` was omitted (`name="web"<atem:parameter...`).
    let raw_missing_gt = format!(
        "{}{}{}<atem:invoke name=\"web\"{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("web"),
        calls_open(),
        param_open("query"),
        query,
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p2 = parse_assistant_output_ex(&raw_missing_gt, true, Some(&tools), 49);
    assert_eq!(p2.tool_calls.len(), 1);
    assert_eq!(p2.tool_calls[0].name, "web");
    let args2: Value = serde_json::from_str(&p2.tool_calls[0].arguments).unwrap();
    assert_eq!(args2["query"], query);
}

#[test]
fn invalid_and_undeclared_malformed_tool_names_are_rejected() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "web",
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string" } }
            }
        }
    })];
    // Garbage `<bad>` name inside well-formed quotes must be rejected.
    let raw_bad = format!(
        "{}{}{}<atem:invoke name=\"foo<bad>\">{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("web"),
        calls_open(),
        param_open("query"),
        "hi",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p = parse_assistant_output_ex(&raw_bad, true, Some(&tools), 1);
    assert!(p.tool_calls.is_empty(), "garbage name must be rejected: {:?}", p.tool_calls);

    // Undeclared tool with missing `">` must not be repaired when `declared` is non-empty.
    let raw_undec = format!(
        "{}{}{}<atem:invoke name=\"nope{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("nope"),
        calls_open(),
        param_open("query"),
        "hi",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p2 = parse_assistant_output_ex(&raw_undec, true, Some(&tools), 2);
    assert!(p2.tool_calls.is_empty(), "undeclared malformed name must be rejected: {:?}", p2.tool_calls);
}

#[test]
fn malformed_param_opener_does_not_swallow_next_parameter() {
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
    let raw = format!(
        "{}{}{}{}<atem:parameter name=\"query{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("web"),
        calls_open(),
        invoke_open("web"),
        param_open("limit"),
        "5",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p = parse_assistant_output_ex(&raw, true, Some(&tools), 3);
    assert_eq!(p.tool_calls.len(), 1);
    let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
    assert_eq!(args.get("query"), None);
    assert_eq!(args["limit"], 5);
}

#[test]
fn unclosed_param_before_declared_next_param_recovers_both() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "line": { "type": "integer" }
                }
            }
        }
    })];
    let raw = format!(
        "{}{}{}{}<atem:parameter name=\"path\">foo.py\n<atem:parameter name=\"line\">42</atem:parameter>{}{}{}",
        ctrl_tag("eom"),
        header("edit"),
        calls_open(),
        invoke_open("edit"),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p = parse_assistant_output_ex(&raw, true, Some(&tools), 4);
    assert_eq!(p.tool_calls.len(), 1);
    let args: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
    assert_eq!(args["path"], "foo.py");
    assert_eq!(args["line"], 42);
}

#[test]
fn two_inline_atem_blocks_preserve_middle_prose() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": { "host": { "type": "string" } }
            }
        }
    })];
    let raw = format!(
        "Start.{}{}{}{}{}{}{}\nMiddle prose mentioning `<atem:invoke name=\"fake\">`.\n{}{}{}{}{}{}{}Done.{}",
        calls_open(),
        invoke_open("ping"),
        param_open("host"),
        "a",
        param_close(),
        invoke_close(),
        calls_close(),
        calls_open(),
        invoke_open("ping"),
        param_open("host"),
        "b",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p = parse_assistant_output_ex(&raw, false, Some(&tools), 10);
    assert_eq!(p.tool_calls.len(), 2, "expected 2 calls: {:?}", p.tool_calls);
    assert_eq!(p.tool_calls[0].name, "ping");
    assert_eq!(p.tool_calls[1].name, "ping");
    let a0: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
    let a1: Value = serde_json::from_str(&p.tool_calls[1].arguments).unwrap();
    assert_eq!(a0["host"], "a");
    assert_eq!(a1["host"], "b");
    assert!(p.content.contains("Middle prose"), "lost middle prose: {:?}", p.content);
    assert!(p.content.contains("Start.") && p.content.contains("Done."), "lost outer prose: {:?}", p.content);
}

#[test]
fn has_tools_false_does_not_extract_inline_atem_blocks() {
    let raw = format!(
        "Example: {}{}{}{}{}{}{} end.{}",
        calls_open(),
        invoke_open("bash"),
        param_open("command"),
        "echo hi",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p = parse_assistant_output_ex(&raw, true, None, 20);
    assert!(p.tool_calls.is_empty(), "must not invent calls when has_tools=false");
    assert!(p.reasoning.as_deref().unwrap_or_default().contains("<atem:function_calls>"));
    let (r, c) = run_stream_chunked(&raw, true, false, 5);
    assert!(r.contains("<atem:function_calls>"));
    assert!(c.is_empty());
}

#[test]
fn stream_bare_atem_invoke_does_not_swallow_rest_of_reply() {
    let raw = "Use `<atem:invoke name=\"foo\">` to call a tool, then keep reading this tail!<|eot|>";
    for step in [1, 3, 7, 16] {
        let (r, c) = run_stream_chunked(raw, false, true, step);
        assert!(r.is_empty());
        assert!(
            c.contains("then keep reading this tail!"),
            "step={step} swallowed tail: {c:?}"
        );
    }
}

#[test]
fn tag_prefix_boundary_ignores_invoker_and_parameters() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {
                "type": "object",
                "properties": { "host": { "type": "string" } }
            }
        }
    })];
    let raw = "Docs mention <atem:function_calls><atem:invoker name=\"x\"><atem:parameters name=\"y\">z</atem:parameters></atem:invoker></atem:function_calls> ok.<|eot|>";
    let p = parse_assistant_output_ex(raw, false, Some(&tools), 30);
    assert!(p.tool_calls.is_empty(), "prefix tags must not parse as calls: {:?}", p.tool_calls);
    assert!(p.content.contains("<atem:invoker"));
    assert!(p.content.contains("<atem:parameters"));
}

#[test]
fn stream_split_closing_atem_tags_never_leak_and_preserve_html() {
    let chunks = [
        "Keep </a> and </div> ",
        "</", "atem", ":parameter", ">",
        " mid ",
        "</atem:invoke", ">",
        " tail ",
        "</a", "tem:function_calls>",
        " end",
    ];
    let mut sp = MuseStreamParser::new(true, true);
    let mut r = String::new();
    let mut c = String::new();
    for ch in chunks {
        for ev in sp.push(ch) {
            match ev {
                StreamDelta::Reasoning(s) => r.push_str(&s),
                StreamDelta::Content(s) => c.push_str(&s),
            }
        }
    }
    for ev in sp.finish() {
        match ev {
            StreamDelta::Reasoning(s) => r.push_str(&s),
            StreamDelta::Content(s) => c.push_str(&s),
        }
    }
    assert!(!r.contains("</atem:") && !r.contains("<atem:"), "leaked in reasoning: {r:?}");
    assert!(c.is_empty());
    assert!(r.contains("Keep </a> and </div>"), "ordinary HTML lost: {r:?}");
    assert!(r.contains("mid") && r.contains("tail") && r.contains("end"), "prose lost: {r:?}");

    // Truncated closing ATEM tag at EOF must be dropped, while short `</` prose is preserved.
    let mut sp2 = MuseStreamParser::new(true, true);
    let mut r2 = String::new();
    for ev in sp2.push("Draft </atem:param") {
        if let StreamDelta::Reasoning(s) = ev { r2.push_str(&s); }
    }
    for ev in sp2.finish() {
        if let StreamDelta::Reasoning(s) = ev { r2.push_str(&s); }
    }
    assert!(!r2.contains("</atem:"), "truncated close tag leaked: {r2:?}");
}

fn declared_bash_tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
        json!({"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
    ]
}

fn tool_turn_tokens(body: &str) -> Vec<(u32, String)> {
    vec![
        (MUSE_FALLBACK_START_ID, ctrl_tag("start")),
        (1000, "assistant to=bash".to_string()),
        (MUSE_FALLBACK_MESSAGE_ID, ctrl_tag("message")),
        (1001, body.to_string()),
        (MUSE_FALLBACK_EOT_ID, ctrl_tag("eot")),
    ]
}

#[test]
fn declared_tool_names_enforced_and_duplicates_canonicalized_in_all_paths() {
    let tools = declared_bash_tools();
    let cases: &[(&str, Option<&str>)] = &[
        ("bash.bash", Some("bash")),
        ("read_file.read_file", Some("read_file")),
        ("bash.bash_command", None),
        ("ns.bash", None),
    ];
    for (name, expected) in cases {
        let body = format!(
            "{}{}{}{}{}{}{}",
            calls_open(),
            invoke_open(name),
            param_open("command"),
            "pwd",
            param_close(),
            invoke_close(),
            calls_close()
        );
        let raw = format!(
            "{}{}{}{}",
            ctrl_tag("eom"),
            header("bash"),
            body,
            ctrl_tag("eot")
        );
        let expected_names: Vec<&str> = expected.iter().copied().collect();
        let p = parse_assistant_output_ex(&raw, true, Some(&tools), 60);
        let names: Vec<&str> = p.tool_calls.iter().map(|tc| tc.name.as_str()).collect();
        assert_eq!(names, expected_names, "string path name={name}");
        let p_tok = parse_assistant_tokens_ex(&tool_turn_tokens(&body), test_ctrl(), true, Some(&tools), 61);
        let tok_names: Vec<&str> = p_tok.tool_calls.iter().map(|tc| tc.name.as_str()).collect();
        assert_eq!(tok_names, expected_names, "token path name={name}");
        for step in [1, 5, 17] {
            let (r, c) = run_stream_chunked(&raw, true, true, step);
            assert!(!r.contains("<atem:") && !c.contains("<atem:"), "leaked ATEM for {name} step={step}");
        }
    }

    // Malformed opener: declared name still recovers; undeclared name is rejected.
    let malformed_declared = format!(
        "{}{}{}<atem:invoke name=\"bash{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("bash"),
        calls_open(),
        param_open("command"),
        "pwd",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p_ok = parse_assistant_output_ex(&malformed_declared, true, Some(&tools), 62);
    assert_eq!(p_ok.tool_calls.len(), 1);
    assert_eq!(p_ok.tool_calls[0].name, "bash");

    let malformed_undeclared = format!(
        "{}{}{}<atem:invoke name=\"bash.bash_command{}{}{}{}{}{}",
        ctrl_tag("eom"),
        header("bash"),
        calls_open(),
        param_open("command"),
        "pwd",
        param_close(),
        invoke_close(),
        calls_close(),
        ctrl_tag("eot")
    );
    let p_bad = parse_assistant_output_ex(&malformed_undeclared, true, Some(&tools), 63);
    assert!(p_bad.tool_calls.is_empty(), "malformed undeclared name slipped: {:?}", p_bad.tool_calls);
}

