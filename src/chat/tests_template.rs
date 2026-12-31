//! Template rendering and raw-turn-cache replay tests.

use super::*;
use super::tests::*;
use serde_json::{json, Value};
use super::template::render_muse_chat_chunks;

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
    let PromptPart::TextChunk(ref sys) = parts[0] else {
        panic!("expected sys text");
    };
    assert!(sys.contains("Meta Superintelligence Labs"));
    assert!(sys.contains("Reasoning strength: 512."));
    assert!(sys.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
}

#[test]
fn render_history_matches_muse_eom_tool_output_and_escapes_control_tokens() {
    let tools = vec![json!({"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})];
    let msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("Inspect <|eot|> marker".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: Value::Null,
            reasoning_content: Some("Plan read".into()),
            tool_calls: Some(vec![
                json!({"id": "call_1_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}),
                json!({"id": "call_1_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}}),
            ]),
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Value::String("const S = \"<|eot|>\";".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("call_1_1".into()),
            name: None,
        },
    ];
    let parts = render_muse_chat_chunks(&msgs, Some(&tools), true, 512);
    let all: String = parts
        .iter()
        .filter_map(|p| match p {
            PromptPart::TextChunk(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert!(all.contains("To invoke multiple tools in parallel"));
    assert!(all.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., read_file)\", \"user\"."));
    assert!(all.contains("<|start|>user<|message|>Inspect < |eot|> marker<|eot|>"));
    assert!(all.contains("<|start|>assistant to=self<|message|>Plan read<|eom|><|start|>assistant to=read_file<|message|>"));
    assert!(all.contains("</atem:function_calls><|eom|><|start|>assistant to=read_file<|message|>"));
    assert!(all.contains("<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nconst S = \"< |eot|>\";\n</tool_output><|eot|>"));
}

#[test]
fn preserve_order_keeps_atem_parameter_order_on_round_trip() {
    // Reproduces icm_architect_plan_01 T1 (list_dir: path before max_depth)
    // and m6-final-verify-v020 T3 (read_file: path, start_line, end_line).
    let raw = "Plan.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"read_file\">\n\
<atem:parameter name=\"path\">README.md</atem:parameter>\n\
<atem:parameter name=\"start_line\">128</atem:parameter>\n\
<atem:parameter name=\"end_line\">283</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eom|><|start|>assistant to=edit_file<|message|><atem:function_calls>\n\
<atem:invoke name=\"edit_file\">\n\
<atem:parameter name=\"path\">sample.py</atem:parameter>\n\
<atem:parameter name=\"edits\">[{\"old_string\":\"a\",\"new_string\":\"b\"}]</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls><|eot|>";
    let p = parse_assistant_output_ex(raw, true, None, 10);
    assert_eq!(p.tool_calls.len(), 2);
    assert_eq!(
        p.tool_calls[0].arguments,
        "{\"path\":\"README.md\",\"start_line\":128,\"end_line\":283}"
    );
    assert_eq!(
        p.tool_calls[1].arguments,
        "{\"path\":\"sample.py\",\"edits\":[{\"old_string\":\"a\",\"new_string\":\"b\"}]}"
    );

    let msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("go".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: Value::Null,
            reasoning_content: p.reasoning.clone(),
            tool_calls: Some(
                p.tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments }
                        })
                    })
                    .collect(),
            ),
            tool_call_id: None,
            name: None,
        },
    ];
    let parts = render_muse_chat_chunks(&msgs, None, true, 512);
    let PromptPart::TextChunk(ref asst_chunk) = parts[2] else {
        panic!("expected assistant chunk");
    };
    let expected = format!("<|start|>assistant to=self<|message|>{}", raw);
    assert_eq!(asst_chunk, &expected);
}

#[test]
fn raw_turn_cache_replays_lossy_muse_turns_identically() {
    // Covers: (1) `to=tool` instead of `to=bash`, (2) `<|eot|>` instead of `<|eom|>` after `to=self`,
    // (3) reasoning + commentary + multiple tool calls, (4) edits miss the cache safely.
    let raw_tool_alias = "Check repo.<|eot|><|start|>assistant to=tool<|message|><atem:function_calls>\n\
<atem:invoke name=\"bash\">\n\
<atem:parameter name=\"command\">git status -s</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>";
    let parsed = parse_assistant_output_ex(raw_tool_alias, true, None, 7);
    let fp_calls: Vec<(String, String)> = parsed
        .tool_calls
        .iter()
        .map(|tc| (tc.name.clone(), tc.arguments.clone()))
        .collect();
    let fp = assistant_turn_key(
        parsed.reasoning.as_deref().unwrap_or(""),
        &parsed.content,
        &fp_calls,
    );
    let mut cache = RawTurnCache::default();
    cache.insert(
        fp,
        RawTurnEntry {
            started_in_thinking: true,
            raw: raw_tool_alias.to_string(),
        },
    );

    let msgs = vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("status?".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: Value::String("".into()),
            reasoning_content: parsed.reasoning.clone(),
            tool_calls: Some(
                parsed
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments }
                        })
                    })
                    .collect(),
            ),
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Value::String("clean".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(parsed.tool_calls[0].id.clone()),
            name: None,
        },
    ];

    // With replay cache -> exact token-identical raw stream (`<|eot|>` + `to=tool` preserved!)
    let parts = render_muse_chat_chunks_with_replay(&msgs, None, true, 512, Some(&cache), None).unwrap();
    let PromptPart::TextChunk(ref asst_chunk) = parts[2] else {
        panic!("expected assistant chunk");
    };
    assert_eq!(
        asst_chunk,
        &format!("<|start|>assistant to=self<|message|>{}<|eot|>", raw_tool_alias)
    );

    // If the client edits the command, replay MUST miss and fall back to normal rendering!
    let mut edited = msgs;
    edited[1].tool_calls = Some(vec![json!({
        "id": parsed.tool_calls[0].id,
        "type": "function",
        "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" }
    })]);
    let parts_edited = render_muse_chat_chunks_with_replay(&edited, None, true, 512, Some(&cache), None).unwrap();
    let PromptPart::TextChunk(ref edited_chunk) = parts_edited[2] else {
        panic!("expected edited assistant chunk");
    };
    assert!(edited_chunk.contains("to=bash<|message|>"));
    assert!(edited_chunk.contains("<|eom|><|start|>assistant to=bash"));
    assert!(edited_chunk.contains(">ls</atem:parameter>"));
}

fn insert_exact_and_canonical(
    cache: &mut RawTurnCache,
    parsed: &ParsedAssistantOutput,
    tools: Option<&[Value]>,
    raw: &str,
    started_in_thinking: bool,
) {
    let fp_calls: Vec<(String, String)> = parsed
        .tool_calls
        .iter()
        .map(|tc| (tc.name.clone(), tc.arguments.clone()))
        .collect();
    let entry = RawTurnEntry {
        started_in_thinking,
        raw: raw.to_string(),
    };
    cache.insert(
        assistant_turn_key(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
        ),
        entry.clone(),
    );
    cache.insert(
        canonical_assistant_turn_key(
            parsed.reasoning.as_deref().unwrap_or(""),
            &parsed.content,
            &fp_calls,
            &declared_tool_names(tools),
        ),
        entry,
    );
}

fn cache_lookup_msgs(
    reasoning: Option<String>,
    tool_name: &str,
    arguments: &str,
) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("go".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: Value::String("".into()),
            reasoning_content: reasoning,
            tool_calls: Some(vec![json!({
                "id": "call_1_1",
                "type": "function",
                "function": { "name": tool_name, "arguments": arguments }
            })]),
            tool_call_id: None,
            name: None,
        },
    ]
}

fn assert_replay(parts: &[PromptPart], raw: &str) {
    let PromptPart::TextChunk(ref chunk) = parts[2] else {
        panic!("expected assistant chunk");
    };
    assert_eq!(
        chunk,
        &format!("<|start|>assistant to=self<|message|>{}<|eot|>", raw)
    );
}

#[test]
fn normalize_duplicated_tool_name_only_when_declared() {
    let declared = vec!["bash".to_string(), "read_file".to_string()];
    assert_eq!(normalize_duplicated_tool_name("bash.bash", &declared), "bash");
    assert_eq!(
        normalize_duplicated_tool_name("read_file.read_file", &declared),
        "read_file"
    );
    assert_eq!(normalize_duplicated_tool_name("ns.bash", &declared), "ns.bash");
    assert_eq!(normalize_duplicated_tool_name("bash", &declared), "bash");
    assert_eq!(normalize_duplicated_tool_name("a.b.c", &declared), "a.b.c");
    assert_eq!(normalize_duplicated_tool_name(".bash", &declared), ".bash");
    let declared_dup = vec!["bash".to_string(), "bash.bash".to_string()];
    assert_eq!(
        normalize_duplicated_tool_name("bash.bash", &declared_dup),
        "bash.bash"
    );
    let declared_only_dup = vec!["bash.bash".to_string()];
    assert_eq!(
        normalize_duplicated_tool_name("bash.bash", &declared_only_dup),
        "bash.bash"
    );
}

#[test]
fn parse_duplicated_tool_names_normalized_only_when_declared() {
    let tools = vec![
        json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}),
        json!({"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
    ];
    let raw = r#"Plan.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
    <atem:invoke name="bash.bash">
    <atem:parameter name="command">git status</atem:parameter>
    </atem:invoke></atem:function_calls><|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>
    <atem:invoke name="read_file.read_file">
    <atem:parameter name="path">Cargo.toml</atem:parameter>
    </atem:invoke></atem:function_calls><|eom|><|start|>assistant to=ns.bash<|message|><atem:function_calls>
    <atem:invoke name="ns.bash">
    <atem:parameter name="command">ls</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let p = parse_assistant_output_ex(raw, true, Some(&tools), 5);
    assert_eq!(
        p.tool_calls.iter().map(|tc| tc.name.as_str()).collect::<Vec<_>>(),
        vec!["bash", "read_file"],
        "undeclared namespaced name must be rejected: {:?}",
        p.tool_calls
    );
    let a0: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
    assert_eq!(a0["command"], "git status");
    let (_, c) = run_stream_chunked(raw, true, true, 3);
    assert!(!c.contains("<atem:"));

    let ns_tools = vec![json!({
        "type": "namespace",
        "name": "ns",
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
    })];
    let raw_ns = r#"<atem:function_calls>
    <atem:invoke name="ns.bash">
    <atem:parameter name="command">ls</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let p_ns = parse_assistant_output_ex(raw_ns, false, Some(&ns_tools), 10);
    assert_eq!(
        p_ns.tool_calls.iter().map(|tc| tc.name.as_str()).collect::<Vec<_>>(),
        vec!["ns.bash"]
    );

    let dup_tools = vec![json!({"name": "bash.bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}})];
    let raw_dup = r#"<atem:function_calls>
    <atem:invoke name="bash.bash">
    <atem:parameter name="command">pwd</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let p_dup = parse_assistant_output_ex(raw_dup, false, Some(&dup_tools), 6);
    assert_eq!(p_dup.tool_calls.len(), 1);
    assert_eq!(p_dup.tool_calls[0].name, "bash.bash");
}

#[test]
fn raw_turn_cache_canonical_json_whitespace_and_reasoning_newlines() {
    let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
    let raw = r#"Check repo.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
    <atem:invoke name="bash">
    <atem:parameter name="command">git status -s</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let parsed = parse_assistant_output_ex(raw, true, Some(&tools), 7);
    let mut cache = RawTurnCache::default();
    insert_exact_and_canonical(&mut cache, &parsed, Some(&tools), raw, true);
    let msgs = cache_lookup_msgs(
        Some("\nCheck repo.\n".to_string()),
        "bash",
        " { \"command\" : \"git status -s\" } ",
    );
    let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache), None).unwrap();
    assert_replay(&parts, raw);
}

#[test]
fn raw_turn_cache_canonical_segment_join_and_bash_bash() {
    let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
    let raw_join = r#"Plan<|eom|><|start|>assistant to=self<|message|>read<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
    <atem:invoke name="bash">
    <atem:parameter name="command">pwd</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let parsed = parse_assistant_output_ex(raw_join, true, Some(&tools), 8);
    assert_eq!(parsed.reasoning.as_deref(), Some("Plan\n\nread"));
    let mut cache = RawTurnCache::default();
    insert_exact_and_canonical(&mut cache, &parsed, Some(&tools), raw_join, true);
    let msgs = cache_lookup_msgs(
        Some("Plan\nread".to_string()),
        "bash",
        "{\"command\":\"pwd\"}",
    );
    let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache), None).unwrap();
    assert_replay(&parts, raw_join);

    let raw_dup = r#"Run it.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>
    <atem:invoke name="bash.bash">
    <atem:parameter name="command">pwd</atem:parameter>
    </atem:invoke></atem:function_calls><|eot|>"#;
    let parsed_dup = parse_assistant_output_ex(raw_dup, true, Some(&tools), 9);
    assert_eq!(parsed_dup.tool_calls[0].name, "bash");
    insert_exact_and_canonical(&mut cache, &parsed_dup, Some(&tools), raw_dup, true);
    let msgs = cache_lookup_msgs(
        Some("Run it.".to_string()),
        "bash.bash",
        "{\"command\":\"pwd\"}",
    );
    let parts = render_muse_chat_chunks_with_replay(&msgs, Some(&tools), true, 512, Some(&cache), None).unwrap();
    assert_replay(&parts, raw_dup);
}

// --- Adversarial token-ID / structural ATEM tests ---

#[test]
fn control_ids_resolve_exact_spellings_with_fallback() {
    let resolved = MuseControlIds::resolve_from_lookup(|s| match s {
        "<|start|>" => Some(200122),
        "<|message|>" => Some(200123),
        "<|eom|>" => Some(200107),
        "<|eot|>" => None,
        _ => panic!("unexpected control token lookup spelling: {:?}", s),
    });
    assert_eq!(resolved.start, Some(200122));
    assert_eq!(resolved.message, Some(200123));
    assert_eq!(resolved.eom, Some(200107));
    assert_eq!(resolved.eot, Some(MUSE_FALLBACK_EOT_ID));
}

#[test]
fn unsupported_media_parts_return_error_not_silent_drop() {
    let remote_img = vec![ChatMessage {
        role: "user".into(),
        content: json!([
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
        ]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let err = render_muse_chat_chunks_with_replay(&remote_img, None, false, 0, None, None)
        .expect_err("remote image_url must be rejected");
    assert!(err.contains("data:"), "unexpected error: {err}");

    let video = vec![ChatMessage {
        role: "user".into(),
        content: json!([
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}
        ]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let err = render_muse_chat_chunks_with_replay(&video, None, false, 0, None, None)
        .expect_err("video_url with video_cfg=None must be rejected");
    assert!(err.contains("not enabled"), "unexpected error: {err}");

    let vcfg = crate::video::VideoConfig::default();
    let remote_video = vec![ChatMessage {
        role: "user".into(),
        content: json!([
            {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
        ]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let err = render_muse_chat_chunks_with_replay(&remote_video, None, false, 0, None, Some(&vcfg))
        .expect_err("remote https video_url must be rejected even when video_cfg is Some");
    assert!(err.contains("data:"), "unexpected error: {err}");
}

#[test]
fn data_url_rfc2397_validation_and_whitespace_stripping() {
    // Valid image data URL with ASCII whitespace inside base64 payload succeeds.
    let ok_img = vec![ChatMessage {
        role: "user".into(),
        content: json!([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVB OR\n 0K"}}
        ]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let parts = render_muse_chat_chunks_with_replay(&ok_img, None, false, 0, None, None).unwrap();
    assert!(parts.iter().any(|p| matches!(p, PromptPart::ImageBytes(b) if !b.is_empty())));

    // Spoofed media type or non-base64 data URI must be rejected.
    for bad in [
        "data:text/plain;foo=base64,AAAA",
        "data:image/png,not-base64",
        "data:video/mp4;base64,AAAA",
    ] {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: json!([{"type": "image_url", "image_url": {"url": bad}}]),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        assert!(
            render_muse_chat_chunks_with_replay(&msgs, None, false, 0, None, None).is_err(),
            "expected reject for {bad}"
        );
    }
}

#[test]
fn raw_turn_cache_is_true_lru_and_handles_input_text_and_bad_args() {
    let mut cache = RawTurnCache::default();
    let entry = |s: &str| RawTurnEntry {
        started_in_thinking: true,
        raw: s.to_string(),
    };
    let k0 = assistant_turn_key("r0", "c0", &[]);
    let k1 = assistant_turn_key("r1", "c1", &[]);
    cache.insert(k0.clone(), entry("e0"));
    cache.insert(k1.clone(), entry("e1"));
    for i in 2..RAW_TURN_CACHE_MAX_ENTRIES {
        cache.insert(assistant_turn_key(&format!("r{i}"), "c", &[]), entry(&format!("e{i}")));
    }
    // Touch k0 so it moves to MRU; inserting one more must evict k1, not k0.
    assert_eq!(cache.get(&k0).unwrap().raw, "e0");
    cache.insert(assistant_turn_key("r_new", "c", &[]), entry("enew"));
    assert_eq!(cache.len(), RAW_TURN_CACHE_MAX_ENTRIES);
    assert!(cache.get(&k0).is_some(), "LRU must keep recently-read k0");
    assert!(cache.get(&k1).is_none(), "LRU must evict oldest-unused k1");

    // input_text content part participates in replay lookup.
    let key_it = assistant_turn_key("", "hello input", &[]);
    cache.insert(key_it, entry("RAW_IT"));
    let msgs = vec![ChatMessage {
        role: "assistant".into(),
        content: json!([{"type": "input_text", "text": "hello input"}]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let parts = render_muse_chat_chunks_with_replay(&msgs, None, false, 0, Some(&cache), None).unwrap();
    assert!(matches!(&parts[1], PromptPart::TextChunk(s) if s.contains("RAW_IT")));

    // Malformed historical tool_calls arguments fail loudly; empty string becomes `{}`.
    let bad_args = vec![ChatMessage {
        role: "assistant".into(),
        content: Value::Null,
        reasoning_content: None,
        tool_calls: Some(vec![json!({
            "id": "call_1",
            "type": "function",
            "function": { "name": "bash", "arguments": "{not-json" }
        })]),
        tool_call_id: None,
        name: None,
    }];
    assert!(render_muse_chat_chunks_with_replay(&bad_args, None, false, 0, None, None).is_err());

    let empty_args = vec![ChatMessage {
        role: "assistant".into(),
        content: Value::Null,
        reasoning_content: None,
        tool_calls: Some(vec![json!({
            "id": "call_2",
            "type": "function",
            "function": { "name": "ping", "arguments": "" }
        })]),
        tool_call_id: None,
        name: None,
    }];
    let ok = render_muse_chat_chunks_with_replay(&empty_args, None, false, 0, None, None).unwrap();
    assert!(matches!(&ok[1], PromptPart::TextChunk(s) if s.contains("name=\"ping\"")));
}

#[test]
fn render_tools_adds_additional_properties_via_json_map() {
    let params = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    let line = super::render_tools::format_fn_line("fn_a", "desc", Some(&params), false);
    let parsed: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(parsed["parameters"]["additionalProperties"], json!(false));
    assert_eq!(parsed["parameters"]["properties"]["a"]["type"], json!("string"));
}

#[test]
fn causal_tool_id_map_never_retroactively_rewrites_earlier_tool_outputs() {
    fn text_chunks(parts: &[PromptPart]) -> Vec<String> {
        parts
            .iter()
            .map(|p| match p {
                PromptPart::TextChunk(s) => s.clone(),
                PromptPart::ImageBytes(_) => panic!("expected text-only chunks"),
            })
            .collect()
    }
    // Header tags are assembled from fragments so the control-token
    // literals are not written out directly in this source file.
    let start_tag = format!("<{}start{}>", "|", "|");
    let message_tag = format!("<{}message{}>", "|", "|");
    let tool_output_tag = |name: &str| format!("<tool_output name=\"{}\">", name);
    let expected_tool_header = |name: &str| {
        format!(
            "{}tool {}{}{}",
            start_tag,
            name,
            message_tag,
            tool_output_tag(name)
        )
    };

    // OpenAI role "tool" path: call_32_1 is list_dir first, then a later
    // turn reuses the same id for bash. The earlier chunks must stay
    // byte-identical; only the new tool output renders as bash.
    let openai_base = vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("first".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: Value::Null,
            reasoning_content: None,
            tool_calls: Some(vec![json!({
                "id": "call_32_1",
                "type": "function",
                "function": { "name": "list_dir", "arguments": "{\"path\":\".\"}" }
            })]),
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Value::String("earlier listing".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some("call_32_1".into()),
            name: None,
        },
    ];
    let mut openai_extended = openai_base.clone();
    openai_extended.push(ChatMessage {
        role: "assistant".into(),
        content: Value::Null,
        reasoning_content: None,
        tool_calls: Some(vec![json!({
            "id": "call_32_1",
            "type": "function",
            "function": { "name": "bash", "arguments": "{\"command\":\"pwd\"}" }
        })]),
        tool_call_id: None,
        name: None,
    });
    openai_extended.push(ChatMessage {
        role: "tool".into(),
        content: Value::String("later output".into()),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: Some("call_32_1".into()),
        name: None,
    });
    let base_chunks = text_chunks(&render_muse_chat_chunks(&openai_base, None, true, 512));
    let ext_chunks = text_chunks(&render_muse_chat_chunks(&openai_extended, None, true, 512));
    // Every chunk except the trailing generation header is in the same
    // position in both renders, so the earlier turns must match exactly.
    assert_eq!(&ext_chunks[..base_chunks.len() - 1], &base_chunks[..base_chunks.len() - 1]);
    assert!(base_chunks[3].contains(&expected_tool_header("list_dir")));
    assert!(base_chunks[3].contains("earlier listing"));
    assert!(!base_chunks[3].contains("bash"));
    let new_tool_chunk = &ext_chunks[ext_chunks.len() - 2];
    assert!(new_tool_chunk.contains(&expected_tool_header("bash")));
    assert!(new_tool_chunk.contains("later output"));
    assert!(!new_tool_chunk.contains("list_dir"));

    // Anthropic tool_result path: same collision through tool_use blocks.
    let anthropic_base = vec![
        ChatMessage {
            role: "user".into(),
            content: Value::String("first".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "assistant".into(),
            content: json!([{
                "type": "tool_use",
                "id": "call_32_1",
                "name": "list_dir",
                "input": { "path": "." }
            }]),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".into(),
            content: json!([{
                "type": "tool_result",
                "tool_use_id": "call_32_1",
                "content": "earlier listing"
            }]),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ];
    let mut anthropic_extended = anthropic_base.clone();
    anthropic_extended.push(ChatMessage {
        role: "assistant".into(),
        content: json!([{
            "type": "tool_use",
            "id": "call_32_1",
            "name": "bash",
            "input": { "command": "pwd" }
        }]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    anthropic_extended.push(ChatMessage {
        role: "user".into(),
        content: json!([{
            "type": "tool_result",
            "tool_use_id": "call_32_1",
            "content": "later output"
        }]),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    let base_chunks = text_chunks(&render_muse_chat_chunks(&anthropic_base, None, true, 512));
    let ext_chunks = text_chunks(&render_muse_chat_chunks(&anthropic_extended, None, true, 512));
    assert_eq!(&ext_chunks[..base_chunks.len() - 1], &base_chunks[..base_chunks.len() - 1]);
    assert!(base_chunks[3].contains(&expected_tool_header("list_dir")));
    assert!(base_chunks[3].contains("earlier listing"));
    assert!(!base_chunks[3].contains("bash"));
    let new_tool_chunk = &ext_chunks[ext_chunks.len() - 2];
    assert!(new_tool_chunk.contains(&expected_tool_header("bash")));
    assert!(new_tool_chunk.contains("later output"));
    assert!(!new_tool_chunk.contains("list_dir"));
}
