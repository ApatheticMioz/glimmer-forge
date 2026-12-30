//! Unit and in-process HTTP router tests for Prometheus `/metrics`, discovery
//! endpoints, OpenAI/Anthropic schema fidelity, strict validation, and auth.

use super::health::PROM_CONTENT_TYPE;
use super::openai::{atem_tool_grammar_lark, response_format_type, validate_json_schema_meta};
use super::stream::{format_openai_usage_chunk, format_prompt_progress_chunk};
use super::types::{
    parse_anthropic_thinking, parse_default_reasoning_effort, parse_openai_logprobs_params,
    parse_reasoning_effort, parse_reasoning_effort_with_default,
    validate_unsupported_openai_params, ChatCompletionReq,
};
use super::telemetry::{PromTelemetry, SlotSnapshot};
use super::{
    build_router_with_options, constant_time_eq, record_raw_turn, AppState, ServerOptions,
};
use crate::chat::{
    assistant_turn_key, canonical_assistant_turn_key, declared_tool_names, ChatMessage,
    MuseControlIds, ParsedAssistantOutput, ParsedToolCall, RawTurnCache, RawTurnKey,
    RAW_TURN_CACHE_MAX_ENTRIES,
};
use crate::scheduler::{
    initial_req_id, EngineSchedulerHandle, GenRequest, ServerMetrics, StreamEvent,
};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

fn make_metrics(model_name: &str) -> Arc<ServerMetrics> {
    Arc::new(ServerMetrics {
        requests_total: AtomicU64::new(0), active_seqs: AtomicU64::new(1), waiting_seqs: AtomicU64::new(2),
        prompt_tokens_total: AtomicU64::new(100), cached_tokens_total: AtomicU64::new(40), gen_tokens_total: AtomicU64::new(50),
        spec_steps_total: AtomicU64::new(10), spec_accepted_total: AtomicU64::new(25),
        radix_evictions_total: AtomicU64::new(3), snap_evictions_total: AtomicU64::new(4),
        hidraft_strips_total: AtomicU64::new(5), radix_miss_no_snap_total: AtomicU64::new(6),
        queue_wait_ms_total: AtomicU64::new(20), queue_wait_ms_last: AtomicU64::new(7),
        swa_snaps_count: AtomicU64::new(8),
        swa_dflash_bytes: AtomicU64::new(1024),
        hidraft_snap_bytes: AtomicU64::new(2048),
        vis_cache_bytes: AtomicU64::new(4096),
        dflash_strips_total: AtomicU64::new(11),
        kv_ram_spills_total: AtomicU64::new(12),
        kv_ram_restores_total: AtomicU64::new(13),
        kv_ram_evictions_total: AtomicU64::new(14),
        kv_ram_bytes: AtomicU64::new(8192),
        kv_disk_writes_total: AtomicU64::new(15),
        kv_disk_restores_total: AtomicU64::new(16),
        kv_disk_errors_total: AtomicU64::new(17),
        kv_disk_evictions_total: AtomicU64::new(18),
        kv_disk_dropped_total: AtomicU64::new(19),
        kv_disk_free_bytes: AtomicU64::new(0), kv_disk_reserve_bytes: AtomicU64::new(0),
        kv_disk_drops_by_reason: [const { AtomicU64::new(0) }; 14],
        kv_disk_evictions_by_reason: [const { AtomicU64::new(0) }; 14],
        kv_disk_pending_jobs: AtomicU64::new(0), kv_disk_pending_bytes: AtomicU64::new(0),
        kv_disk_dropped_duplicate: AtomicU64::new(0), diag_dropped_events: AtomicU64::new(0),
        kv_disk_bytes: AtomicU64::new(16384),
        max_ctx: 131072,
        max_slots: 4,
        model_name: model_name.to_string(),
    })
}

fn make_test_state() -> (Arc<AppState>, mpsc::Receiver<GenRequest>) {
    let (req_tx, req_rx) = mpsc::channel(64);
    let state = Arc::new(AppState {
        sched: EngineSchedulerHandle {
            req_tx,
            metrics: make_metrics("muse-test"),
            next_req_id: AtomicU64::new(initial_req_id()),
        },
        aliases: vec!["muse-test".to_string()],
        raw_turn_cache: RwLock::new(RawTurnCache::default()),
        control_ids: MuseControlIds::fallback(),
        diagnostics: None,
    });
    (state, req_rx)
}

fn make_test_tokenizer() -> Arc<Tokenizer> {
    Arc::new(Tokenizer::from_test_pieces(&[
        ("hello", false),
        ("world", false),
        ("<|eot|>", true),
    ]))
}

async fn spawn_server(
    state: Arc<AppState>,
    opts: ServerOptions,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let app = build_router_with_options(state, opts);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, handle)
}

async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, String, String) {
    let body_bytes = body.unwrap_or("").as_bytes().to_vec();
    let has_body = body.is_some();
    let mut raw = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n",
        method, path
    );
    for (k, v) in headers {
        raw.push_str(&format!("{}: {}\r\n", k, v));
    }
    if has_body {
        raw.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    raw.push_str("\r\n");

    let resp = tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        if !body_bytes.is_empty() {
            stream.write_all(&body_bytes).unwrap();
        }
        stream.flush().unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).unwrap();
        buf
    })
    .await
    .unwrap();

    let text = String::from_utf8_lossy(&resp).into_owned();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let content_type = lines
        .find(|l| l.to_ascii_lowercase().starts_with("content-type:"))
        .map(|l| l.split_once(':').unwrap().1.trim().to_string())
        .unwrap_or_default();
    (status, content_type, body_part.to_string())
}

#[test]
fn openai_logprobs_validation_matrix() {
    assert_eq!(parse_openai_logprobs_params(None, None), Ok(None));
    assert_eq!(
        parse_openai_logprobs_params(Some(&json!(null)), None),
        Ok(None)
    );
    assert_eq!(
        parse_openai_logprobs_params(Some(&json!(false)), None),
        Ok(None)
    );
    assert_eq!(
        parse_openai_logprobs_params(Some(&json!(true)), None),
        Ok(Some(0))
    );
    assert_eq!(
        parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(0))),
        Ok(Some(0))
    );
    assert_eq!(
        parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(20))),
        Ok(Some(20))
    );

    assert!(parse_openai_logprobs_params(Some(&json!("yes")), None).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(1)), None).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(21))).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(-1))).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!(1.5))).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(true)), Some(&json!("5"))).is_err());
    assert!(parse_openai_logprobs_params(None, Some(&json!(0))).is_err());
    assert!(parse_openai_logprobs_params(Some(&json!(false)), Some(&json!(5))).is_err());
}

#[test]
fn record_raw_turn_inserts_canonical_and_streamed_fingerprints() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": { "type": "object", "properties": { "command": { "type": "string" } } }
        }
    })];
    let parsed = ParsedAssistantOutput {
        reasoning: Some("Run it.".to_string()),
        content: String::new(),
        tool_calls: vec![ParsedToolCall {
            id: "call_1_1".to_string(),
            name: "bash.bash".to_string(),
            arguments: " { \"command\" : \"pwd\" } ".to_string(),
        }],
    };
    let cache = RwLock::new(RawTurnCache::default());
    record_raw_turn(
        &cache,
        true,
        "Run it.",
        Some("\nRun it.\n"),
        Some(""),
        &parsed,
        Some(&tools),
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
            content: Value::String("".into()),
            reasoning_content: Some("Run it.".to_string()),
            tool_calls: Some(vec![json!({
                "id": "call_1_1",
                "type": "function",
                "function": { "name": "bash", "arguments": "{\"command\":\"pwd\"}" }
            })]),
            tool_call_id: None,
            name: None,
        },
    ];
    let guard = cache.read().unwrap();
    let parts = crate::chat::render_muse_chat_chunks_with_replay(
        &msgs,
        Some(&tools),
        true,
        512,
        Some(&*guard), None,
    )
    .unwrap();
    let crate::chat::PromptPart::TextChunk(ref chunk) = parts[2] else {
        panic!("expected assistant chunk");
    };
    assert!(chunk.contains("Run it."));
}

/// Record one turn through `record_raw_turn` and return its distinct aliases.
fn record_turn(cache: &RwLock<RawTurnCache>, reasoning: &str, content: &str, command: &str, raw: &str) -> Vec<RawTurnKey> {
    let tools = vec![json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}})];
    let parsed = ParsedAssistantOutput {
        reasoning: Some(reasoning.to_string()), content: content.to_string(),
        tool_calls: vec![ParsedToolCall { id: "call_1_1".to_string(), name: "bash.bash".to_string(), arguments: format!(" {{ \"command\" : \"{command}\" }} ") }],
    };
    let (rc, sc) = (format!("\n{reasoning}\n"), format!("\n{content}\n"));
    record_raw_turn(cache, true, raw, Some(&rc), Some(&sc), &parsed, Some(&tools));
    let calls: Vec<(String, String)> = parsed.tool_calls.iter().map(|tc| (tc.name.clone(), tc.arguments.clone())).collect();
    let declared = declared_tool_names(Some(&tools));
    let r = parsed.reasoning.as_deref().unwrap_or("");
    let candidates = [
        assistant_turn_key(r, &parsed.content, &calls),
        canonical_assistant_turn_key(r, &parsed.content, &calls, &declared),
        assistant_turn_key(&rc, &sc, &calls),
        canonical_assistant_turn_key(&rc, &sc, &calls, &declared),
    ];
    candidates.into_iter().fold(Vec::new(), |mut keys, key| {
        if !keys.contains(&key) { keys.push(key); }
        keys
    })
}

#[test]
fn record_raw_turn_with_multiple_aliases_is_one_entry() {
    let cache = RwLock::new(RawTurnCache::default());
    let raw = "R".repeat(2048);
    let keys = record_turn(&cache, "Main plan.", "Main content.", "pwd", &raw);
    assert!((3..=4).contains(&keys.len()), "expected parsed/canonical/streamed aliases");
    let guard = cache.read().unwrap();
    assert_eq!(guard.len(), 1, "all aliases must map to one unique turn");
    assert!(raw.len() <= guard.total_bytes() && guard.total_bytes() < raw.len() * 2, "charged once, not per alias");
    for key in &keys { assert_eq!(guard.get(key).unwrap().raw, raw); }
}

#[test]
fn record_raw_turn_main_survives_heavy_subagent_interleaving() {
    let cache = RwLock::new(RawTurnCache::default());
    let main_keys = record_turn(&cache, "Main plan.", "Main content.", "pwd", "RAW-MAIN");
    for i in 0..600 {
        record_turn(&cache, &format!("Subagent {i} plan."), &format!("Subagent {i} notes."), &format!("work {i}"), &format!("RAW-SUBAGENT-{i}"));
        if i == 199 { assert_eq!(cache.read().unwrap().len(), 201); } // 201 unique turns, not up to 800 alias slots
        if i % 50 == 49 { assert_eq!(cache.read().unwrap().get(&main_keys[i % main_keys.len()]).unwrap().raw, "RAW-MAIN"); }
    }
    assert_eq!(cache.read().unwrap().len(), RAW_TURN_CACHE_MAX_ENTRIES);
    for key in &main_keys { assert_eq!(cache.read().unwrap().get(key).unwrap().raw, "RAW-MAIN"); }
}

#[test]
fn return_progress_req_and_sse_chunk_match_llama_cpp_shape() {
    let req_default: ChatCompletionReq =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
    assert_eq!(req_default.return_progress, None);

    let req_on: ChatCompletionReq = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"return_progress":true}"#,
    )
    .unwrap();
    assert_eq!(req_on.return_progress, Some(true));

    let raw = format_prompt_progress_chunk("chatcmpl-7", 1700000000, "muse", 512, 128, 256, 42);
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["id"], "chatcmpl-7");
    assert_eq!(v["object"], "chat.completion.chunk");
    assert_eq!(v["created"], 1700000000);
    assert_eq!(v["model"], "muse");
    assert_eq!(v["choices"][0]["index"], 0);
    assert_eq!(v["choices"][0]["delta"], json!({}));
    assert!(v["choices"][0]["finish_reason"].is_null());
    assert_eq!(
        v["prompt_progress"],
        json!({ "total": 512, "cache": 128, "processed": 256, "time_ms": 42 })
    );
}

#[test]
fn prompt_progress_warm_cache_includes_cached_tokens() {
    let hit_raw =
        format_prompt_progress_chunk("chatcmpl-8", 1700000001, "muse", 25801, 25760, 25760, 0);
    let hit: Value = serde_json::from_str(&hit_raw).unwrap();
    assert_eq!(
        hit["prompt_progress"],
        json!({ "total": 25801, "cache": 25760, "processed": 25760, "time_ms": 0 })
    );
    let done_raw =
        format_prompt_progress_chunk("chatcmpl-8", 1700000001, "muse", 25801, 25760, 25801, 95);
    let done: Value = serde_json::from_str(&done_raw).unwrap();
    assert_eq!(
        done["prompt_progress"],
        json!({ "total": 25801, "cache": 25760, "processed": 25801, "time_ms": 95 })
    );
}

#[test]
fn strict_validation_helpers_reject_unknown_and_unsupported() {
    assert_eq!(parse_reasoning_effort(None), Ok(512));
    assert_eq!(parse_reasoning_effort(Some("low")), Ok(8));
    assert_eq!(parse_reasoning_effort(Some("none")), Ok(0));
    assert!(parse_reasoning_effort(Some("ultra_mega")).is_err());
    assert_eq!(parse_default_reasoning_effort(None), Ok(512));
    assert_eq!(parse_default_reasoning_effort(Some(" medium ")), Ok(32));
    assert_eq!(parse_default_reasoning_effort(Some("none")), Ok(0));
    assert!(parse_default_reasoning_effort(Some("typo")).is_err());
    assert!(parse_default_reasoning_effort(Some("")).is_err());
    assert_eq!(parse_reasoning_effort_with_default(None, 32), Ok(32));
    assert_eq!(parse_reasoning_effort_with_default(Some("high"), 32), Ok(256));

    assert!(validate_unsupported_openai_params(None, None, None, None).is_ok());
    assert!(validate_unsupported_openai_params(
        Some(0.0),
        Some(0.0),
        Some(&json!({})),
        Some(&json!("auto"))
    )
    .is_ok());
    assert_eq!(
        validate_unsupported_openai_params(Some(0.5), None, None, None)
            .unwrap_err()
            .1,
        "presence_penalty"
    );
    assert_eq!(
        validate_unsupported_openai_params(None, Some(-0.1), None, None)
            .unwrap_err()
            .1,
        "frequency_penalty"
    );
    assert_eq!(
        validate_unsupported_openai_params(None, None, Some(&json!({"12": 1.0})), None)
            .unwrap_err()
            .1,
        "logit_bias"
    );
    assert_eq!(
        validate_unsupported_openai_params(None, None, None, Some(&json!("required")))
            .unwrap_err()
            .1,
        "tool_choice"
    );

    assert_eq!(parse_anthropic_thinking(None, None), Ok((true, 512)));
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "disabled"})), None),
        Ok((false, 0))
    );
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 1024})), Some("medium")),
        Ok((true, 32))
    );
    assert!(parse_anthropic_thinking(Some(&json!({"type": "bogus"})), None).is_err());
    assert!(parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 0})), None).is_err());
    assert!(parse_anthropic_thinking(Some(&json!("yes")), None).is_err());
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 6})), None),
        Ok((true, 8))
    );
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 32})), None),
        Ok((true, 32))
    );
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 200})), None),
        Ok((true, 256))
    );
    assert_eq!(
        parse_anthropic_thinking(Some(&json!({"type": "enabled", "budget_tokens": 4096})), None),
        Ok((true, 512))
    );
}

#[test]
fn sse_prefix_escapes_model_id_and_cid_as_valid_json() {
    let prefix = super::stream::format_openai_sse_prefix("chatcmpl-\"1\"", 1770000123, "foo\"bar\\baz\nqux");
    let chunk = format!("{}\"content\":\"ok\"}},\"logprobs\":null,\"finish_reason\":null}}]}}", prefix);
    let v: Value = serde_json::from_str(&chunk).expect("SSE chunk must remain valid JSON");
    assert_eq!(v["id"], "chatcmpl-\"1\"");
    assert_eq!(v["model"], "foo\"bar\\baz\nqux");
    assert_eq!(v["choices"][0]["delta"]["content"], "ok");
}

#[test]
fn constant_time_eq_matrix() {
    assert!(constant_time_eq(b"secret", b"secret"));
    assert!(!constant_time_eq(b"secret", b"secreu"));
    assert!(!constant_time_eq(b"secret", b"short"));
    assert!(constant_time_eq(b"", b""));
}

#[test]
fn usage_chunk_preserves_created_reasoning_tokens_and_timings() {
    let v = format_openai_usage_chunk("chatcmpl-9", 1770000123, "muse", 100, 40, 20, 12, 50.0, 200.0, 14);
    assert_eq!(v["created"], 1770000123);
    assert_eq!(v["choices"], json!([]));
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 12);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 40);
    assert_eq!(v["timings"]["draft_n_accepted"], 14);
}

#[tokio::test]
async fn prometheus_metrics_and_no_metrics_json() {
    let (state, _rx) = make_test_state();
    // reason 0 = low_space (page idx 0, snap idx 1), reason 1 = cap_full.
    state.sched.metrics.kv_disk_drops_by_reason[0].store(7, Ordering::Relaxed);
    state.sched.metrics.kv_disk_drops_by_reason[1].store(3, Ordering::Relaxed);
    state.sched.metrics.kv_disk_drops_by_reason[3].store(5, Ordering::Relaxed);
    let telemetry = Arc::new(PromTelemetry::default());
    telemetry.set_kv_pages(256, 1024, 128);
    telemetry.preemptions_total.store(2, Ordering::Relaxed);
    telemetry.ttft_seconds.observe_seconds(0.05);
    telemetry.ttft_seconds.observe_seconds(0.5);
    telemetry.itl_seconds.observe_seconds(0.015);
    telemetry.request_queue_time_seconds.observe_seconds(0.02);
    telemetry.request_prefill_time_seconds.observe_seconds(0.04);
    telemetry.request_decode_time_seconds.observe_seconds(0.2);

    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            telemetry,
            started_unix: 1770000000,
            vision_enabled: true,
            tok: Some(make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;

    let (status, ct, body) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    assert_eq!(ct, PROM_CONTENT_TYPE);
    assert!(!body.contains("gpu_cache_usage_perc"));
    // Labeled drop family: exactly one HELP/TYPE, raw reason/kind labels
    // with no `model_name=` wrapper on these samples.
    assert_eq!(body.matches("# HELP forge_kv_disk_drops_by_reason_total ").count(), 1);
    assert_eq!(body.matches("# TYPE forge_kv_disk_drops_by_reason_total counter").count(), 1);
    assert!(body.contains("forge_kv_disk_drops_by_reason_total{reason=\"low_space\",kind=\"page\"} 7"));
    assert!(body.contains("forge_kv_disk_drops_by_reason_total{reason=\"low_space\",kind=\"snap\"} 3"));
    assert!(body.contains("forge_kv_disk_drops_by_reason_total{reason=\"cap_full\",kind=\"snap\"} 5"));
    assert!(!body.contains("forge_kv_disk_drops_by_reason_total{model_name="));

    for expected in [
        "vllm:num_requests_running{model_name=\"muse-test\"} 1",
        "vllm:num_requests_waiting{model_name=\"muse-test\"} 2",
        "vllm:kv_cache_usage_perc{model_name=\"muse-test\"} 0.250000",
        "vllm:prefix_cache_queries_total{model_name=\"muse-test\"} 100",
        "vllm:prefix_cache_hits_total{model_name=\"muse-test\"} 40",
        "vllm:prompt_tokens_total{model_name=\"muse-test\"} 100",
        "vllm:generation_tokens_total{model_name=\"muse-test\"} 50",
        "vllm:num_preemptions_total{model_name=\"muse-test\"} 2",
        "vllm:time_to_first_token_seconds_bucket{model_name=\"muse-test\",le=\"0.06\"} 1",
        "vllm:time_to_first_token_seconds_bucket{model_name=\"muse-test\",le=\"0.5\"} 2",
        "vllm:time_to_first_token_seconds_bucket{model_name=\"muse-test\",le=\"+Inf\"} 2",
        "vllm:time_to_first_token_seconds_sum{model_name=\"muse-test\"} 0.550000",
        "vllm:time_to_first_token_seconds_count{model_name=\"muse-test\"} 2",
        "vllm:inter_token_latency_seconds_count{model_name=\"muse-test\"} 1",
        "vllm:request_queue_time_seconds_count{model_name=\"muse-test\"} 1",
        "vllm:request_prefill_time_seconds_count{model_name=\"muse-test\"} 1",
        "vllm:request_decode_time_seconds_count{model_name=\"muse-test\"} 1",
        "forge_radix_evictions_total 3",
        "forge_snap_evictions_total 4",
        "forge_hidraft_strips_total 5",
        "forge_radix_miss_no_snap_total 6",
        "forge_swa_snaps_count 8",
        "forge_swa_dflash_bytes 1024",
        "forge_hidraft_snap_bytes 2048",
        "forge_vis_cache_bytes 4096",
        "forge_dflash_strips_total 11",
        "forge_kv_ram_spills_total 12",
        "forge_kv_ram_restores_total 13",
        "forge_kv_ram_evictions_total 14",
        "forge_kv_ram_bytes 8192",
        "forge_kv_disk_writes_total 15",
        "forge_kv_disk_restores_total 16",
        "forge_kv_disk_errors_total 17",
        "forge_kv_disk_evictions_total 18",
        "forge_kv_disk_dropped_total 19",
        "forge_kv_disk_bytes 16384",
        "forge_spec_steps_total 10",
        "forge_spec_accepted_total 25",
        "forge_spec_avg_tok_per_step 2.5000",
        "forge_vram_used_bytes",
        "forge_vram_free_bytes",
        "forge_queue_wait_ms_last 7",
    ] {
        assert!(body.contains(expected), "missing metric line: {}", expected);
    }

    let (status_json, _, _) = http_req(addr, "GET", "/metrics.json", &[], None).await;
    assert_eq!(status_json, 404);
    handle.abort();
}

#[tokio::test]
async fn discovery_tokenize_detokenize_and_count_tokens_endpoints() {
    let (state, _rx) = make_test_state();
    let telemetry = Arc::new(PromTelemetry::default());
    telemetry.set_slots(vec![SlotSnapshot {
        id: 0,
        n_ctx: 131072,
        is_processing: true,
        id_task: 9,
        n_prompt_tokens: 120,
        n_prompt_tokens_processed: 120, n_prompt_tokens_cache: 0,
        n_decoded: 15,
        n_remaining: 85,
        spec_accepted: 9,
        state: 1,
    }]);

    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            telemetry,
            started_unix: 1770001234,
            vision_enabled: true,
            tok: Some(make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;

    let (s, _, b) = http_req(addr, "GET", "/v1/models", &[], None).await;
    assert_eq!(s, 200);
    let models: Value = serde_json::from_str(&b).unwrap();
    let m0 = &models["data"][0];
    assert_eq!(m0["created"], 1770001234);
    assert_eq!(m0["max_model_len"], 131072);
    assert_eq!(m0["max_num_seqs"], 4);
    assert_eq!(m0["input_modalities"], json!(["text", "image"]));
    assert_eq!(m0["kv_pool_tokens"], 131072);

    let (s, _, b) = http_req(addr, "GET", "/props", &[], None).await;
    assert_eq!(s, 200);
    let props: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(props["total_slots"], 4);
    assert_eq!(props["model_alias"], "muse-test");
    assert_eq!(props["modalities"]["vision"], true);
    assert_eq!(props["default_generation_settings"]["n_ctx"], 131072);
    assert!(props["build_info"].as_str().unwrap().contains("glimmer-forge"));

    let (s, _, b) = http_req(addr, "GET", "/slots", &[], None).await;
    assert_eq!(s, 200);
    let slots: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(slots[0]["id_task"], 9);
    assert_eq!(slots[0]["spec_accepted"], 9);

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/tokenize",
        &[("Content-Type", "application/json")],
        Some(r#"{"content":"hello","with_pieces":true}"#),
    ).await;
    assert_eq!(s, 200);
    let tok_v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(tok_v["tokens"], json!([{ "id": 0, "piece": "hello" }]));

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/tokenize",
        &[("Content-Type", "application/json")],
        Some(r#"{"content":"hello","parse_special":false}"#),
    ).await;
    assert_eq!(s, 200);
    let tok_v: Value = serde_json::from_str(&b).unwrap(); assert_eq!(tok_v["tokens"], json!([0]));

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/detokenize",
        &[("Content-Type", "application/json")],
        Some(r#"{"tokens":[0,1]}"#),
    ).await;
    assert_eq!(s, 200);
    let detok_v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(detok_v["content"], "helloworld");

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/messages/count_tokens",
        &[("Content-Type", "application/json")],
        Some(r#"{"model":"muse-test","messages":[{"role":"user","content":"hello"}]}"#),
    ).await;
    assert_eq!(s, 200);
    let ct_v: Value = serde_json::from_str(&b).unwrap();
    assert!(ct_v["input_tokens"].is_u64());
    handle.abort();
}

#[tokio::test]
async fn openai_and_anthropic_schema_errors_and_responses() {
    let (state, mut req_rx) = make_test_state();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::Token {
                id: 0,
                text: "hello".to_string(),
                logprob: None,
            });
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 10,
                cached_tokens: 4,
                completion_tokens: 1,
                ttft_ms: 12.0,
                gen_ms: 20.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: crate::scheduler::RequestTimings::default(),
            });
        }
    });

    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;

    // Unknown reasoning_effort -> HTTP 400
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"bogus"}"#),
    )
    .await;
    assert_eq!(s, 400);
    let err: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "reasoning_effort");

    // Non-stream OpenAI response includes real created + completion_tokens_details
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"ignore_eos":true,"cache_prompt":false}"#),
    ).await;
    assert_eq!(s, 200);
    let resp: Value = serde_json::from_str(&b).unwrap();
    assert!(resp["created"].as_u64().unwrap() >= 1700000000);
    assert!(resp["usage"]["completion_tokens_details"]["reasoning_tokens"].is_u64());

    // Stream with include_usage emits trailing choices: [] chunk with timings
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#),
    ).await;
    assert_eq!(s, 200);
    assert!(b.contains("\"choices\":[]"));
    assert!(b.contains("\"created\":"));
    assert!(b.contains("\"timings\":"));
    assert!(b.contains("[DONE]"));

    // Anthropic malformed JSON -> Anthropic-shaped HTTP 400
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[("Content-Type", "application/json")],
        Some("{not-valid-json"),
    )
    .await;
    assert_eq!(s, 400);
    let aerr: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(aerr["type"], "error");
    assert_eq!(aerr["error"]["type"], "invalid_request_error");

    // Anthropic non-stream response includes stop_sequence + cache_creation_input_tokens
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[("Content-Type", "application/json")],
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#),
    ).await;
    assert_eq!(s, 200);
    let aresp: Value = serde_json::from_str(&b).unwrap();
    assert!(aresp.get("stop_sequence").is_some());
    assert_eq!(aresp["usage"]["cache_creation_input_tokens"], 0);
    handle.abort();
}

#[tokio::test]
async fn bearer_and_x_api_key_auth_middleware() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            api_key: Some("forge-secret-123".to_string()),
            tok: Some(make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;

    // Open endpoints remain accessible without a key.
    for path in ["/health", "/v1/health", "/metrics"] {
        let (s, _, _) = http_req(addr, "GET", path, &[], None).await;
        assert_eq!(s, 200, "open endpoint {} must stay unauthenticated", path);
    }

    // Protected endpoints reject missing and wrong keys.
    for (method, path) in [
        ("GET", "/v1/models"),
        ("GET", "/props"),
        ("GET", "/slots"),
        ("POST", "/tokenize"),
        ("POST", "/detokenize"),
        ("POST", "/v1/messages/count_tokens"),
    ] {
        let (s, _, b) = http_req(addr, method, path, &[], None).await;
        assert_eq!(s, 401, "{} {} must require auth", method, path);
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["error"]["type"], "authentication_error");

        let (s2, _, _) = http_req(
            addr,
            method,
            path,
            &[("Authorization", "Bearer wrong-key")],
            None,
        )
        .await;
        assert_eq!(s2, 401);
    }

    // Bearer header works.
    let (s, _, _) = http_req(
        addr,
        "GET",
        "/v1/models",
        &[("Authorization", "Bearer forge-secret-123")],
        None,
    ).await;
    assert_eq!(s, 200);

    // x-api-key header works.
    let (s, _, _) = http_req(
        addr,
        "GET",
        "/props",
        &[("x-api-key", "forge-secret-123")],
        None,
    ).await;
    assert_eq!(s, 200);
    handle.abort();
}

#[tokio::test]
async fn small_endpoints_reject_oversized_body_with_413() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;
    let big = format!("{{\"content\":\"{}\"}}", "a".repeat(5 * 1024 * 1024));
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/tokenize",
        &[("Content-Type", "application/json")],
        Some(&big),
    )
    .await;
    assert_eq!(s, 413, "oversized /tokenize body must return 413: {b}");
    let err: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    handle.abort();
}

#[test]
fn json_schema_meta_validation_rejects_non_bool_strict_and_empty_name() {
    assert!(validate_json_schema_meta(&json!({"type": "json_schema"})).is_ok());
    assert!(validate_json_schema_meta(
        &json!({"type": "json_schema", "json_schema": {"name": "out", "strict": true, "schema": {}}})
    )
    .is_ok());
    for strict in [json!("yes"), json!(1), json!(null), json!([])] {
        let err = validate_json_schema_meta(&json!({
            "type": "json_schema",
            "json_schema": {"name": "out", "strict": strict, "schema": {}}
        }))
        .unwrap_err();
        assert!(err.contains("strict"), "unexpected error: {err}");
    }
    for name in [json!(""), json!("   "), json!(42), json!(null), json!(true)] {
        let err = validate_json_schema_meta(&json!({
            "type": "json_schema",
            "json_schema": {"name": name, "schema": {}}
        }))
        .unwrap_err();
        assert!(err.contains("name"), "unexpected error: {err}");
    }
}

#[tokio::test]
async fn response_format_without_grammar_engine_is_explicit_503() {
    // Default ServerOptions has no tokenizer, so HttpState.grammar is None.
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#),
    )
    .await;
    assert_eq!(s, 503, "body: {b}");
    let err: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(err["error"]["type"], "server_error");
    assert!(
        err["error"]["message"].as_str().unwrap_or("").contains("grammar engine unavailable"),
        "body: {b}"
    );

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"out","strict":true,"schema":{"type":"object"}}}}"#),
    )
    .await;
    assert_eq!(s, 503, "body: {b}");
    let err: Value = serde_json::from_str(&b).unwrap();
    assert!(
        err["error"]["message"].as_str().unwrap_or("").contains("grammar engine unavailable"),
        "body: {b}"
    );

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"out","strict":"yes","schema":{"type":"object"}}}}"#),
    )
    .await;
    assert_eq!(s, 400, "body: {b}");
    let err: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "response_format");

    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"","schema":{"type":"object"}}}}"#),
    )
    .await;
    assert_eq!(s, 400, "body: {b}");
    let err: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "response_format");

    handle.abort();
}

#[test]
fn response_format_type_rejects_malformed_shapes() {
    for bad in [json!("str"), json!(123), json!(true), json!({}), json!({"type": 123}), json!({"type": ""}), json!({"type": null}), json!({"type": ["text"]})] {
        assert!(response_format_type(&bad).is_err(), "{bad} must be rejected");
    }
    for (good, want) in [("text", "text"), ("json_object", "json_object"), ("json_schema", "json_schema"), ("bogus", "bogus")] {
        assert_eq!(response_format_type(&json!({"type": good})), Ok(want));
    }
}

#[test]
fn atem_tool_grammar_lark_rejects_tools_without_valid_names() {
    const MSG: &str = "tools must declare at least one valid tool name when GLIMMER_ATEM_GRAMMAR=1";
    for tools in [vec![], vec![json!("not-a-tool")], vec![json!({"type": "function", "function": {}})], vec![json!({"type": "function", "function": {"name": ""}})], vec![json!({"type": "function", "function": {"name": 42}})] ] {
        assert_eq!(atem_tool_grammar_lark(&tools).unwrap_err(), MSG);
    }
    let ok = atem_tool_grammar_lark(&[json!({"type": "function", "function": {"name": "web", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}})]).unwrap();
    let lark = ok;
    assert!(lark.contains("invoke_0"), "unexpected grammar: {lark}");
}

#[tokio::test]
async fn response_format_malformed_is_400_over_http() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(state, ServerOptions { started_unix: 1770000500, ..ServerOptions::default() }).await;
    let headers = [("Content-Type", "application/json")];
    for rf in [r#""str""#, r#"{"type": 123}"#, r#"{"type": ""}"#, r#"{"type": null}"#, r#"{}"#] {
        let (s, _, b) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"response_format":{}}}"#, rf))).await;
        assert_eq!(s, 400, "rf={rf} body: {b}");
        let err: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert_eq!(err["error"]["param"], "response_format");
    }
    handle.abort();
}

#[tokio::test]
async fn non_stream_dropped_scheduler_channel_is_error_not_200() {
    let (state, mut req_rx) = make_test_state();
    // Drop every GenRequest (and its tx) without sending Done: the
    // non-streaming handlers must surface a server error, never 200.
    tokio::spawn(async move { while let Some(_req) = req_rx.recv().await {} });
    let (addr, handle) = spawn_server(state, ServerOptions { started_unix: 1770000500, ..ServerOptions::default() }).await;
    let headers = [("Content-Type", "application/json")];
    let (s, _, b) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#)).await;
    assert!(matches!(s, 500 | 503), "openai dropped-channel status must be 500/503, got {s}: {b}");
    assert!(b.contains("inference stream closed unexpectedly"), "openai body: {b}");
    let (s, _, b) = http_req(addr, "POST", "/v1/messages", &headers, Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#)).await;
    assert!(matches!(s, 500 | 503), "anthropic dropped-channel status must be 500/503, got {s}: {b}");
    assert!(b.contains("inference stream closed unexpectedly"), "anthropic body: {b}");
    handle.abort();
}

#[test]
fn initial_req_id_is_non_legacy_and_monotonic_increments_are_distinct() {
    let seed = initial_req_id();
    assert!(seed >= 1_000_000, "initial_req_id() must be >= 1_000_000, got {seed}");
    assert!(initial_req_id() >= 1_000_000);

    // Mirror EngineSchedulerHandle::submit: fetch_add(1) + 1, seeded.
    let counter = AtomicU64::new(seed);
    let ids: Vec<u64> = (0..8).map(|_| counter.fetch_add(1, Ordering::Relaxed) + 1).collect();
    for w in ids.windows(2) {
        assert!(w[1] > w[0], "req ids must be strictly increasing: {ids:?}");
    }
    let mut distinct = ids.clone();
    distinct.sort_unstable(); distinct.dedup();
    assert_eq!(distinct.len(), ids.len(), "req ids must be distinct: {ids:?}");
    assert!(ids.iter().all(|id| *id > seed && *id >= 1_000_000));

    let call_ids: Vec<String> = ids.iter().map(|id| format!("call_{id}_1")).collect();
    let mut sorted = call_ids.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), call_ids.len());
    for id in &ids {
        let call_id = format!("call_{id}_1");
        let parsed: u64 = call_id.trim_start_matches("call_").split('_').next().and_then(|p| p.parse().ok()).unwrap_or(0);
        assert_eq!(parsed, *id);
        assert!(parsed >= 1_000_000, "call id {call_id} must not be a legacy low id");
    }
}
