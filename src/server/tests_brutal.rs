//! Adversarial non-kernel server tests: validation matrix, queue bounds,
//! SSE token integrity, and client-abort cancellation.
use super::tests::{http_req, make_test_state, make_test_tokenizer, spawn_server};
use super::*;
use crate::scheduler::{initial_req_id, EngineSchedulerHandle, GenRequest, StreamEvent};
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn spawn_done_responder(mut req_rx: tokio::sync::mpsc::Receiver<GenRequest>) {
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 3,
                cached_tokens: 0,
                completion_tokens: 0,
                ttft_ms: 1.0,
                gen_ms: 1.0,
                draft_n_accepted: 0,
                finish_reason: "length".to_string(),
                logprobs: None,
                timings: Box::new(crate::scheduler::RequestTimings::default()),
            });
        }
    });
}

#[tokio::test]
async fn brutal_sampling_stop_and_max_tokens_validation_matrix() {
    let (state, req_rx) = make_test_state();
    spawn_done_responder(req_rx);
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];

    // OpenAI: invalid sampling / stop / max_tokens values must be rejected
    // with 400 before enqueue (strict validation contract).
    let openai_bad = [
        ("temperature=-0.1", r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-0.1}"#),
        ("temperature=2.5", r#"{"messages":[{"role":"user","content":"hi"}],"temperature":2.5}"#),
        ("temperature=1e39", r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1e39}"#),
        ("top_p=0.0", r#"{"messages":[{"role":"user","content":"hi"}],"top_p":0.0}"#),
        ("top_p=1.5", r#"{"messages":[{"role":"user","content":"hi"}],"top_p":1.5}"#),
        ("min_p=-0.1", r#"{"messages":[{"role":"user","content":"hi"}],"min_p":-0.1}"#),
        ("min_p=1.5", r#"{"messages":[{"role":"user","content":"hi"}],"min_p":1.5}"#),
        ("top_k=0", r#"{"messages":[{"role":"user","content":"hi"}],"top_k":0}"#),
        ("max_tokens=0", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#),
        ("max_completion_tokens=0", r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#),
        ("stop=[123]", r#"{"messages":[{"role":"user","content":"hi"}],"stop":[123]}"#),
        ("stop=[null,'x']", r#"{"messages":[{"role":"user","content":"hi"}],"stop":[null,"x"]}"#),
        ("stop={}", r#"{"messages":[{"role":"user","content":"hi"}],"stop":{}}"#),
    ];
    for (label, body) in openai_bad {
        let (s, _, b) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
        assert_eq!(s, 400, "openai {label} must be 400, got {s}: {b}");
    }

    // Anthropic has the same strict contract.
    let anthropic_bad = [
        ("max_tokens=0", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#),
        ("temperature=-0.1", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":-0.1}"#),
        ("temperature=2.5", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":2.5}"#),
        ("top_p=0.0", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"top_p":0.0}"#),
        ("top_p=1.1", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"top_p":1.1}"#),
        ("top_k=0", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"top_k":0}"#),
        ("system=123", r#"{"system":123,"messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#),
    ];
    for (label, body) in anthropic_bad {
        let (s, _, b) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
        assert_eq!(s, 400, "anthropic {label} must be 400, got {s}: {b}");
    }
    handle.abort();
}

#[tokio::test]
async fn brutal_anthropic_omitted_max_tokens_clamps_to_small_max_ctx() {
    let (mut state, mut req_rx) = make_test_state();
    // `--max-ctx 1024`: the omitted 4096 default must clamp to 1024,
    // not 400 the request; explicit values above max_ctx still 400.
    // Sole owner of both Arcs before `spawn_server` takes the state.
    let app = Arc::get_mut(&mut state).expect("sole AppState owner");
    Arc::get_mut(&mut app.sched.metrics)
        .expect("sole ServerMetrics owner")
        .max_ctx = 1024;
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let drain = |req: GenRequest| {
        let _ = req.tx.send(StreamEvent::Done {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 0,
            ttft_ms: 1.0,
            gen_ms: 1.0,
            draft_n_accepted: 0,
            finish_reason: "length".to_string(),
            logprobs: None,
            timings: Box::new(crate::scheduler::RequestTimings::default()),
        });
    };
    let client = tokio::spawn(async move {
        http_req(addr, "POST", "/v1/messages", &[("Content-Type", "application/json")], Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#)).await
    });
    let req = tokio::time::timeout(std::time::Duration::from_secs(5), req_rx.recv())
        .await
        .expect("omitted max_tokens must reach scheduler")
        .expect("scheduler channel open");
    assert_eq!(req.max_tokens, 1024, "omitted default must clamp to max_ctx");
    drain(req);
    assert_eq!(client.await.unwrap().0, 200);
    for body in [
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4096}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1025}"#,
    ] {
        let (s, _, b) = http_req(addr, "POST", "/v1/messages", &headers, Some(body)).await;
        assert_eq!(s, 400, "explicit over-limit max_tokens must 400: {body}: {b}");
    }
    let client = tokio::spawn(async move {
        http_req(addr, "POST", "/v1/messages", &[("Content-Type", "application/json")], Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#)).await
    });
    let req = tokio::time::timeout(std::time::Duration::from_secs(5), req_rx.recv())
        .await
        .expect("explicit in-limit max_tokens must reach scheduler")
        .expect("scheduler channel open");
    assert_eq!(req.max_tokens, 8);
    drain(req);
    assert_eq!(client.await.unwrap().0, 200);
    handle.abort();
}

#[tokio::test]
async fn brutal_sampling_validation_streaming_and_valid_requests_preserved() {
    let (state, mut req_rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];

    // Invalid requests must be rejected with 400 JSON before SSE starts.
    let stream_bad = [
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":-0.1}"#,
            "temperature",
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"top_p":1.5}"#,
            "top_p",
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"top_k":0}"#,
            "top_k",
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":0}"#,
            "max_tokens",
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stop":[123]}"#,
            "stop",
        ),
        (
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":true,"top_k":0}"#,
            "top_k",
        ),
        (
            "/v1/messages",
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":true,"stop_sequences":[123]}"#,
            "stop_sequences",
        ),
    ];
    for (path, body, param) in stream_bad {
        let (s, _, b) = http_req(addr, "POST", path, &headers, Some(body)).await;
        assert_eq!(s, 400, "{path} {body} must be 400, got {s}: {b}");
        let err: Value = serde_json::from_str(&b).expect("JSON error body");
        let msg = err["error"]["message"].as_str().unwrap_or("");
        assert!(msg.contains(param), "error must name {param}: {b}");
        if path == "/v1/chat/completions" {
            assert_eq!(err["error"]["param"], param, "body: {b}");
        }
    }

    // Malformed serde types are rejected (never defaulted) with parameter names.
    let type_bad = [
        (r#"{"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#, "temperature"),
        (r#"{"messages":[{"role":"user","content":"hi"}],"top_p":"x"}"#, "top_p"),
        (r#"{"messages":[{"role":"user","content":"hi"}],"top_k":1.5}"#, "top_k"),
        (r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":"8"}"#, "max_tokens"),
        (r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":999999}"#, "max_tokens"),
    ];
    for (body, param) in type_bad {
        let (s, _, b) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
        assert_eq!(s, 400, "{body} must be 400, got {s}: {b}");
        let err: Value = serde_json::from_str(&b).expect("JSON error body");
        assert_eq!(err["error"]["param"], param, "body: {b}");
    }
    let (s, _, b) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &headers,
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":999999}"#),
    )
    .await;
    assert_eq!(s, 400, "anthropic over-limit max_tokens: {b}");
    let err: Value = serde_json::from_str(&b).expect("JSON error body");
    assert!(err["error"]["message"].as_str().unwrap_or("").contains("max_tokens"));

    // Valid OpenAI + Anthropic requests keep exact parameters on both paths.
    async fn roundtrip(
        addr: std::net::SocketAddr,
        req_rx: &mut tokio::sync::mpsc::Receiver<GenRequest>,
        path: &'static str,
        body: &'static str,
        check: impl FnOnce(&GenRequest),
    ) -> (u16, String) {
        let headers = [("Content-Type", "application/json")];
        let client = tokio::spawn(async move {
            http_req(addr, "POST", path, &headers, Some(body)).await
        });
        let req = tokio::time::timeout(std::time::Duration::from_secs(5), req_rx.recv())
            .await
            .expect("request must reach scheduler")
            .expect("scheduler channel open");
        check(&req);
        let _ = req.tx.send(StreamEvent::Token { id: 10, text: "ok".to_string(), logprob: None });
        let _ = req.tx.send(StreamEvent::Done {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 1,
            ttft_ms: 1.0,
            gen_ms: 1.0,
            draft_n_accepted: 0,
            finish_reason: "stop".to_string(),
            logprobs: None,
            timings: Box::new(crate::scheduler::RequestTimings::default()),
        });
        let (s, _, b) = client.await.unwrap();
        (s, b)
    }

    let (s, _) = roundtrip(
        addr,
        &mut req_rx,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0,"top_p":0.95,"top_k":64,"min_p":0,"stop":"END","max_tokens":16}"#,
        |req| {
            assert_eq!(req.params.temperature, 0.0);
            assert_eq!(req.params.top_p, 0.95);
            assert_eq!(req.params.top_k, 64);
            assert_eq!(req.params.min_p, 0.0);
            assert_eq!(req.max_tokens, 16);
            assert_eq!(req.stop_strings, vec!["END".to_string()]);
        },
    )
    .await;
    assert_eq!(s, 200, "valid OpenAI non-stream must succeed");

    let (s, b) = roundtrip(
        addr,
        &mut req_rx,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":1,"top_p":0.95,"top_k":64,"stop":["A","B"],"max_tokens":1}"#,
        |req| {
            assert_eq!(req.params.temperature, 1.0);
            assert_eq!(req.params.top_p, 0.95);
            assert_eq!(req.params.top_k, 64);
            assert_eq!(req.max_tokens, 1);
            assert_eq!(req.stop_strings, vec!["A".to_string(), "B".to_string()]);
        },
    )
    .await;
    assert_eq!(s, 200);
    assert!(b.contains("[DONE]"), "stream SSE must complete: {b}");

    let (s, _) = roundtrip(
        addr,
        &mut req_rx,
        "/v1/messages",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"top_p":0.95,"top_k":64,"stop_sequences":["STOP"]}"#,
        |req| {
            assert_eq!(req.params.temperature, 0.0);
            assert_eq!(req.params.top_p, 0.95);
            assert_eq!(req.params.top_k, 64);
            assert_eq!(req.max_tokens, 8);
            assert_eq!(req.stop_strings, vec!["STOP".to_string()]);
        },
    )
    .await;
    assert_eq!(s, 200, "valid Anthropic non-stream must succeed");

    // OpenAI temperature 2.0 is the accepted upper bound (shared
    // validation allows [0, 2]); 2.5 above must still be rejected.
    let (s, _) = roundtrip(
        addr,
        &mut req_rx,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":2.0,"max_tokens":16}"#,
        |req| assert_eq!(req.params.temperature, 2.0),
    )
    .await;
    assert_eq!(s, 200, "temperature=2.0 must be accepted");

    let (s, b) = roundtrip(
        addr,
        &mut req_rx,
        "/v1/messages",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"stream":true,"temperature":1,"top_p":0.95,"top_k":64,"stop_sequences":["x"]}"#,
        |req| {
            assert_eq!(req.params.temperature, 1.0);
            assert_eq!(req.max_tokens, 1);
            assert_eq!(req.stop_strings, vec!["x".to_string()]);
        },
    )
    .await;
    assert_eq!(s, 200);
    assert!(b.contains("event: message_stop"), "Anthropic stream must complete: {b}");
    handle.abort();
}

#[tokio::test]
async fn brutal_malformed_json_never_5xx_and_bounded_status() {
    let (state, req_rx) = make_test_state();
    spawn_done_responder(req_rx);
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let json_headers = [("Content-Type", "application/json")];
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    let bodies: Vec<String> = vec![
        "{".to_string(),
        "null".to_string(),
        "[]".to_string(),
        r#"{"messages":"not-an-array"}"#.to_string(),
        r#"{"messages":[{"role":"user","content":null}]}"#.to_string(),
        r#"{"messages":[{"role":"user","content":123}]}"#.to_string(),
        r#"{"messages":[{"role":"bogus","content":"hi"}]}"#.to_string(),
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}"#.to_string(),
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1.5}"#.to_string(),
        r#"{"messages":[{"role":"user","content":"hi"}],"seed":-1}"#.to_string(),
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":{}}"#.to_string(),
        format!(r#"{{"messages":{},"max_tokens":8}}"#, deep),
        r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":123}}"#.to_string(),
        r#"{"messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":"yes"}}"#.to_string(),
    ];
    for body in bodies {
        for path in ["/v1/chat/completions", "/v1/messages"] {
            let (s, _, b) = http_req(addr, "POST", path, &json_headers, Some(&body)).await;
            assert!(
                (200..500).contains(&s),
                "{path} body={body} must not 5xx, got {s}: {b}"
            );
            if s != 200 {
                assert!(s == 400 || s == 413 || s == 415, "{path} status={s} body={b}");
                let _: Value = serde_json::from_str(&b).unwrap_or_else(|e| panic!("non-JSON error body: {e}: {b}"));
            }
        }
    }
    // Wrong content type is rejected, never treated as JSON.
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "text/plain")],
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(s, 415);
    handle.abort();
}

#[tokio::test]
async fn brutal_sse_token_integrity_no_loss_no_duplication() {
    let (state, mut req_rx) = make_test_state();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let tokens: Vec<(u32, &str)> = vec![
                (10, "A\"B"),
                (11, "\n"),
                (12, "🌍"),
                (13, "tail"),
            ];
            for (id, text) in &tokens {
                let _ = req.tx.send(StreamEvent::Token {
                    id: *id,
                    text: (*text).to_string(),
                    logprob: None,
                });
            }
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 9,
                cached_tokens: 2,
                completion_tokens: tokens.len(),
                ttft_ms: 5.0,
                gen_ms: 10.0,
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
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none","stream":true,"stream_options":{"include_usage":true}}"#;
    let (s, _, resp) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(body),
    )
    .await;
    assert_eq!(s, 200, "body={resp}");
    let mut text = String::new();
    let mut done_count = 0usize;
    let mut last_data: Option<String> = None;
    let mut usage_completion = None;
    let mut finish_reasons = Vec::new();
    for line in resp.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        last_data = Some(data.to_string());
        if data == "[DONE]" {
            done_count += 1;
            continue;
        }
        let v: Value = serde_json::from_str(data).unwrap_or_else(|e| panic!("bad SSE JSON: {e}: {data}"));
        if let Some(delta) = v["choices"].get(0).and_then(|c| c.get("delta")) {
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                text.push_str(c);
            }
            if let Some(c) = delta.get("reasoning_content").and_then(Value::as_str) {
                text.push_str(c);
            }
        }
        if let Some(fr) = v["choices"].get(0).and_then(|c| c.get("finish_reason")).and_then(Value::as_str) {
            finish_reasons.push(fr.to_string());
        }
        if let Some(c) = v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_u64) {
            usage_completion = Some(c);
        }
    }
    assert_eq!(text, "A\"B\n🌍tail", "streamed content must equal token concatenation");
    assert_eq!(done_count, 1, "exactly one [DONE]");
    assert_eq!(last_data.as_deref(), Some("[DONE]"), "DONE must be the final SSE data line");
    assert_eq!(usage_completion, Some(4), "usage completion_tokens == emitted tokens");
    assert!(finish_reasons.iter().any(|r| r == "stop"), "finish_reason stop missing: {finish_reasons:?}");
    handle.abort();
}

#[tokio::test]
async fn brutal_queue_full_returns_503_and_burns_ids_without_reuse() {
    let (base_state, _base_rx) = make_test_state();
    let (tx, mut req_rx) = tokio::sync::mpsc::channel::<GenRequest>(1);
    let state = Arc::new(AppState {
        sched: EngineSchedulerHandle {
            req_tx: tx,
            metrics: base_state.sched.metrics.clone(),
            next_req_id: AtomicU64::new(initial_req_id()),
            thread: std::sync::Mutex::new(None),
            shutdown: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        },
        aliases: vec!["muse-test".to_string()],
        raw_turn_cache: RwLock::new(crate::chat::RawTurnCache::default()),
        control_ids: crate::chat::MuseControlIds::fallback(),
        diagnostics: None,
    });
    let (addr, handle) = spawn_server(
        state.clone(),
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let req = tokio::spawn(async move {
        http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await
    });
    // Wait for the single queue slot to be occupied.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while state.sched.req_tx.capacity() != 0 {
        assert!(tokio::time::Instant::now() < deadline, "first request never filled queue");
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    let next_after_first = state.sched.next_req_id.load(Ordering::Relaxed);
    let (s, _, b) = http_req(addr, "POST", "/v1/chat/completions", &headers, Some(body)).await;
    assert_eq!(s, 503, "second concurrent request must be 503: {b}");
    assert_eq!(state.sched.metrics.requests_total.load(Ordering::Relaxed), 1, "rejected request must not count success");
    let after_reject = state.sched.next_req_id.load(Ordering::Relaxed);
    assert_eq!(after_reject, next_after_first + 1, "rejected request must burn an id");
    let req1 = req_rx.recv().await.expect("first request queued");
    assert_eq!(req1.id, next_after_first, "accepted request id must be unique/monotonic");
    req1.tx
        .send(StreamEvent::Done {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 0,
            ttft_ms: 1.0,
            gen_ms: 1.0,
            draft_n_accepted: 0,
            finish_reason: "length".to_string(),
            logprobs: None,
            timings: Box::new(crate::scheduler::RequestTimings::default()),
        })
        .unwrap();
    let (s1, _, b1) = req.await.unwrap();
    assert_eq!(s1, 200, "first request should complete: {b1}");
    handle.abort();
}

async fn raw_sse_open_and_abort(addr: std::net::SocketAddr) -> Vec<u8> {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = vec![0u8; 2048];
    let n = tokio::time::timeout(std::time::Duration::from_secs(5), stream.read(&mut buf))
        .await
        .expect("server must emit SSE headers/token promptly")
        .unwrap();
    let got = buf[..n].to_vec();
    drop(stream); // abrupt client disconnect
    got
}

#[tokio::test]
async fn brutal_stream_client_abort_closes_request_channel_promptly() {
    let (state, mut req_rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        if let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::PromptInfo { total: 200_000, cache: 0 });
            let _ = req.tx.send(StreamEvent::Token { id: 10, text: "hello".to_string(), logprob: None });
            // Keep the request alive until the HTTP layer drops the receiver.
            let tx = closed_tx;
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(8);
            while !req.tx.is_closed() {
                if tokio::time::Instant::now() >= deadline {
                    let _ = tx.send(false);
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            let _ = tx.send(true);
        }
    });
    let bytes = raw_sse_open_and_abort(addr).await;
    assert!(!bytes.is_empty());
    let closed = tokio::time::timeout(std::time::Duration::from_secs(9), closed_rx)
        .await
        .expect("abort watcher timed out")
        .unwrap_or(false);
    assert!(closed, "client abort must close the scheduler request channel promptly");
    handle.abort();
}

#[tokio::test]
async fn brutal_nonstream_slow_client_abort_cancels_queued_request() {
    let (state, mut req_rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    // Client sends a non-streaming request, then disconnects before Done.
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    // Wait until scheduler sees the request, then drop the client socket.
    let req = tokio::time::timeout(std::time::Duration::from_secs(5), req_rx.recv())
        .await
        .expect("request must reach scheduler")
        .expect("channel open");
    drop(stream);
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(8);
    while !req.tx.is_closed() {
        assert!(tokio::time::Instant::now() < deadline, "non-stream abort must close scheduler tx");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    handle.abort();
}
