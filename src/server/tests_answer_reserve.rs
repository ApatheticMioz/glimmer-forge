//! HTTP-level tests for answer-reserve planning, forced close streaming,
//! usage accounting, tool interactions, and clean error handling.

use super::*;
use super::tests::{http_req, make_test_state_with_control_ids, make_test_tokenizer, spawn_server};
use crate::answer_reserve::{ReservePolicy, MUSE_REASONING_CLOSE};
use crate::chat::{parse_assistant_tokens_ex, MuseControlIds};
use crate::scheduler::StreamEvent;
use serde_json::{json, Value};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;

const REASON_TOKEN: (u32, &str) = (0, "hello");
const ANSWER_TOKEN: (u32, &str) = (1, "world");

fn sse_events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.trim_end().strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect()
}

fn forced_tokens(tok: &Tokenizer) -> Vec<(u32, String)> {
    let ids = tok.encode(MUSE_REASONING_CLOSE, false);
    let mut out = vec![(REASON_TOKEN.0, REASON_TOKEN.1.to_string())];
    for id in ids {
        out.push((id, tok.decode_one(id).to_string()));
    }
    out.push((ANSWER_TOKEN.0, ANSWER_TOKEN.1.to_string()));
    out
}

fn make_state_for(
    ctrl: MuseControlIds,
) -> (Arc<AppState>, mpsc::Receiver<crate::scheduler::GenRequest>) {
    let (req_tx, req_rx) = mpsc::channel(64);
    let (base, _base_rx) = make_test_state_with_control_ids(ctrl);
    let state = Arc::new(AppState {
        sched: crate::scheduler::EngineSchedulerHandle {
            req_tx,
            metrics: base.sched.metrics.clone(),
            next_req_id: AtomicU64::new(crate::scheduler::initial_req_id()),
            thread: std::sync::Mutex::new(None),
            shutdown: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        },
        aliases: vec!["muse-test".to_string()],
        raw_turn_cache: RwLock::new(crate::chat::RawTurnCache::default()),
        control_ids: ctrl,
        diagnostics: None,
    });
    (state, req_rx)
}

fn spawn_forced_responder(
    mut req_rx: mpsc::Receiver<crate::scheduler::GenRequest>,
    tok: Arc<Tokenizer>,
    observed: mpsc::UnboundedSender<(ReservePolicy, usize, usize, Vec<u32>)>,
) {
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = observed.send((
                req.reserve_policy,
                req.max_tokens,
                req.reasoning_limit,
                req.reasoning_close_tokens.clone(),
            ));
            let tokens = forced_tokens(&tok);
            let completion = tokens.len() - 1; // leading <|eom|> is uncounted
            for (id, text) in tokens {
                let _ = req.tx.send(StreamEvent::Token { id, text, logprob: None });
            }
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 10,
                cached_tokens: 0,
                completion_tokens: completion,
                ttft_ms: 1.0,
                gen_ms: 2.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: Box::new(crate::scheduler::RequestTimings::default()),
            });
        }
    });
}

#[tokio::test]
async fn openai_forced_close_stream_and_nonstream_usage() {
    let tok = make_test_tokenizer();
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let (state, req_rx) = make_state_for(ctrl);
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
    spawn_forced_responder(req_rx, tok.clone(), obs_tx);
    let completion = forced_tokens(&tok).len() - 1;
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(tok.clone()),
            thinking_answer_reserve: ReservePolicy::Fixed(50),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(status, 200, "body={resp_body}");
    let resp: Value = serde_json::from_str(&resp_body).unwrap();
    let msg = &resp["choices"][0]["message"];
    assert_eq!(msg["reasoning_content"], "hello");
    assert_eq!(msg["content"], "world");
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    assert_eq!(resp["usage"]["completion_tokens"], completion);
    assert_eq!(resp["usage"]["completion_tokens_details"]["reasoning_tokens"], 1);
    assert!(!resp_body.contains("<|"), "control tokens leaked: {resp_body}");
    let (policy, cap, limit, close) = obs_rx.recv().await.unwrap();
    assert_eq!(policy, ReservePolicy::Fixed(50));
    assert_eq!(cap, 100);
    assert_eq!(limit, 100 - 50 - 3);
    assert_eq!(close.len(), 4);
    assert_eq!(close[0], ctrl_eom(&tok));

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100,"stream":true,"stream_options":{"include_usage":true}}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(status, 200, "body={resp_body}");
    let events = sse_events(&resp_body);
    let mut rc = String::new();
    let mut content = String::new();
    let mut saw_usage = false;
    for ev in &events {
        if let Some(s) = ev["choices"][0]["delta"]["reasoning_content"].as_str() {
            rc.push_str(s);
        }
        if let Some(s) = ev["choices"][0]["delta"]["content"].as_str() {
            content.push_str(s);
        }
        if let Some(usage) = ev.get("usage").and_then(|u| u.as_object()) {
            if !usage.is_empty() {
                saw_usage = true;
                assert_eq!(ev["usage"]["completion_tokens"], completion);
                assert_eq!(ev["usage"]["completion_tokens_details"]["reasoning_tokens"], 1);
            }
        }
    }
    assert_eq!(rc, "hello");
    assert_eq!(content, "world");
    assert!(saw_usage, "missing usage chunk: {resp_body}");
    assert!(!resp_body.contains("assistant to=user"), "forced header leaked: {resp_body}");
    let _ = obs_rx.recv().await.unwrap();
    handle.abort();
}

fn ctrl_eom(tok: &Tokenizer) -> u32 {
    MuseControlIds::from_tokenizer(tok).eom.unwrap()
}

#[tokio::test]
async fn anthropic_forced_close_stream_and_nonstream_parity() {
    let tok = make_test_tokenizer();
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let (state, req_rx) = make_state_for(ctrl);
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
    spawn_forced_responder(req_rx, tok.clone(), obs_tx);
    let completion = forced_tokens(&tok).len() - 1;
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(tok.clone()),
            thinking_answer_reserve: ReservePolicy::Fixed(50),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
    assert_eq!(status, 200, "body={resp_body}");
    let resp: Value = serde_json::from_str(&resp_body).unwrap();
    assert_eq!(resp["content"][0]["type"], "thinking");
    assert_eq!(resp["content"][0]["thinking"], "hello");
    assert_eq!(resp["content"][1]["type"], "text");
    assert_eq!(resp["content"][1]["text"], "world");
    assert_eq!(resp["stop_reason"], "end_turn");
    assert_eq!(resp["usage"]["output_tokens"], completion);
    assert!(!resp_body.contains("<|"), "control tokens leaked: {resp_body}");
    let (policy, _, limit, close) = obs_rx.recv().await.unwrap();
    assert_eq!(policy, ReservePolicy::Fixed(50));
    assert_eq!(limit, 100 - 50 - 3);
    assert_eq!(close.len(), 4);

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100,"stream":true}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
    assert_eq!(status, 200, "body={resp_body}");
    assert!(resp_body.contains("thinking_delta"));
    assert!(resp_body.contains("text_delta"));
    assert!(resp_body.contains("\"stop_reason\":\"end_turn\""));
    assert!(!resp_body.contains("assistant to=user"), "forced header leaked: {resp_body}");
    let _ = obs_rx.recv().await.unwrap();
    handle.abort();
}

#[tokio::test]
async fn reserve_is_not_disabled_for_logprobs_ignore_eos_or_tools() {
    let tok = make_test_tokenizer();
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let (req_tx, mut req_rx) = mpsc::channel(64);
    let (base, _base_rx) = make_test_state_with_control_ids(ctrl);
    let state = Arc::new(AppState {
        sched: crate::scheduler::EngineSchedulerHandle {
            req_tx,
            metrics: base.sched.metrics.clone(),
            next_req_id: AtomicU64::new(crate::scheduler::initial_req_id()),
            thread: std::sync::Mutex::new(None),
            shutdown: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        },
        aliases: vec!["muse-test".to_string()],
        raw_turn_cache: RwLock::new(crate::chat::RawTurnCache::default()),
        control_ids: ctrl,
        diagnostics: None,
    });
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = obs_tx.send((
                req.reserve_policy,
                req.max_tokens,
                req.reasoning_limit,
                req.reasoning_close_tokens.clone(),
            ));
            let _ = req.tx.send(StreamEvent::Token {
                id: 1,
                text: "world".to_string(),
                logprob: None,
            });
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 10,
                cached_tokens: 0,
                completion_tokens: 1,
                ttft_ms: 1.0,
                gen_ms: 2.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: Box::new(crate::scheduler::RequestTimings::default()),
            });
        }
    });
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(tok.clone()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"logprobs":true,"ignore_eos":true,"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(status, 200, "body={resp_body}");
    let (policy, cap, limit, close) = obs_rx.recv().await.unwrap();
    assert_eq!(policy, ReservePolicy::Auto);
    assert_eq!(cap, 8192);
    assert_eq!(limit, 8192 - 2048 - 3);
    assert_eq!(close.len(), 4);
    handle.abort();
}

#[tokio::test]
async fn fixed_reserve_too_large_and_missing_controls_return_clean_errors() {
    let tok = make_test_tokenizer();
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let (state, mut req_rx) = make_state_for(ctrl);
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(tok.clone()),
            thinking_answer_reserve: ReservePolicy::Fixed(200),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100}"#;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(status, 400, "body={resp_body}");
    assert!(resp_body.contains("thinking_answer_reserve 200"), "body={resp_body}");
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
    assert_eq!(status, 400, "body={resp_body}");
    assert!(resp_body.contains("thinking_answer_reserve 200"), "body={resp_body}");
    assert!(req_rx.try_recv().is_err(), "rejected request must not enqueue");
    handle.abort();

    let bare_tok = Arc::new(Tokenizer::from_test_pieces(&[("hello", false)]));
    let (state, _req_rx) = make_test_state_with_control_ids(MuseControlIds::fallback());
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(bare_tok),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(status, 500, "body={resp_body}");
    assert!(resp_body.contains("Muse control token"), "body={resp_body}");
    let (status, _, resp_body) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
    assert_eq!(status, 500, "body={resp_body}");
    assert!(resp_body.contains("Muse control token"), "body={resp_body}");
    handle.abort();
}

#[test]
fn forced_to_user_header_keeps_tool_calls_parseable() {
    let tok = make_test_tokenizer();
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": { "type": "object", "properties": { "command": { "type": "string" } } }
        }
    })];
    let mut tokens: Vec<(u32, String)> = vec![(0, "hello".to_string())];
    for id in tok.encode(MUSE_REASONING_CLOSE, false) {
        tokens.push((id, tok.decode_one(id).to_string()));
    }
    let body = "<atem:function_calls><atem:invoke name=\"bash\"><atem:parameter name=\"command\">pwd</atem:parameter></atem:invoke></atem:function_calls>";
    tokens.push((999, body.to_string()));
    let parsed = parse_assistant_tokens_ex(&tokens, ctrl, true, Some(&tools), 0);
    assert_eq!(parsed.reasoning.as_deref(), Some("hello"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "bash");
    assert!(parsed.tool_calls[0].arguments.contains("pwd"));
}
