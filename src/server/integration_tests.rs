//! End-to-end Rust HTTP/Router integration tests exercising the real `axum`
//! router (`build_router_with_options`) over loopback TCP via `tests_http`.

use super::health::PROM_CONTENT_TYPE;
use super::tests::{http_req, make_test_state, spawn_server};
use super::ServerOptions;
use crate::scheduler::{RequestTimings, StreamEvent};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;

#[tokio::test]
async fn discovery_health_models_props_and_metrics_contract() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;

    let (status, _, body) = http_req(addr, "GET", "/health", &[], None).await;
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "ok");

    let (status, _, body) = http_req(addr, "GET", "/v1/models", &[], None).await;
    assert_eq!(status, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "muse-test");

    let (status, _, body) = http_req(addr, "GET", "/props", &[], None).await;
    assert_eq!(status, 200);
    let props: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(props["default_generation_settings"]["n_ctx"], 131072);

    let (status, ctype, text) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    assert_eq!(ctype, PROM_CONTENT_TYPE);
    assert!(text.contains("forge_kv_ram_bytes 8192"));
    assert!(text.contains("forge_swa_dflash_bytes 1024"));
    assert!(text.contains("forge_swa_dflash_budget_bytes 16384"));

    handle.abort();
}

#[tokio::test]
async fn validation_errors_401_400_415_413_on_openai_and_anthropic() {
    let (state, _rx) = make_test_state();
    let opts = ServerOptions {
        api_key: Some("secret-key".to_string()),
        ..Default::default()
    };
    let (addr, handle) = spawn_server(state, opts).await;

    // 401 without bearer / x-api-key on both endpoints.
    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({"model":"muse-test","messages":[{"role":"user","content":"hi"}]}),
        ),
        (
            "/v1/messages",
            json!({"model":"muse-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}),
        ),
    ] {
        let s = payload.to_string();
        let (status, _, _) =
            http_req(addr, "POST", uri, &[("Content-Type", "application/json")], Some(&s)).await;
        assert_eq!(status, 401, "{uri}");
    }

    // 415 wrong content-type.
    let (status, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer secret-key"),
            ("Content-Type", "text/plain"),
        ],
        Some("hello"),
    )
    .await;
    assert_eq!(status, 415);

    // 400 malformed JSON body.
    let (status, _, _) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[
            ("x-api-key", "secret-key"),
            ("Content-Type", "application/json"),
        ],
        Some("{not json"),
    )
    .await;
    assert_eq!(status, 400);

    // 413 oversized payload (> 64 MiB default limit).
    let (status, _, _) = tokio::task::spawn_blocking(move || {
        let len = 65 * 1024 * 1024usize;
        let hdr = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer secret-key\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n"
        );
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(hdr.as_bytes()).unwrap();
        let chunk = vec![b'a'; 1024 * 1024];
        let mut sent = 0usize;
        while sent < len {
            let n = chunk.len().min(len - sent);
            if s.write_all(&chunk[..n]).is_err() {
                break;
            }
            sent += n;
        }
        let _ = s.flush();
        let mut buf = Vec::new();
        let mut rbuf = [0u8; 4096];
        loop {
            match s.read(&mut rbuf) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&rbuf[..n]),
                Err(_) => break,
            }
        }
        let text = String::from_utf8_lossy(&buf);
        let code: u16 = text
            .lines()
            .next()
            .unwrap_or("")
            .split_whitespace()
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        (code, String::new(), text.into_owned())
    })
    .await
    .unwrap();
    assert_eq!(status, 413);

    handle.abort();
}

#[tokio::test]
async fn openai_and_anthropic_sse_streaming_error_drain_and_disconnect() {
    let (state, mut rx) = make_test_state();
    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;

    let worker = tokio::spawn(async move {
        // 1. OpenAI normal multi-token stream + flushed stop holdback + Done.
        let req = rx.recv().await.unwrap();
        let _ = req.tx.send(StreamEvent::PromptInfo { total: 12, cache: 4 });
        let _ = req.tx.send(StreamEvent::Token { id: 1, text: "Hello ".into(), logprob: None });
        let _ = req.tx.send(StreamEvent::Token { id: u32::MAX, text: "ST".into(), logprob: None });
        let _ = req.tx.send(StreamEvent::Done {
            prompt_tokens: 12,
            cached_tokens: 4,
            completion_tokens: 2,
            ttft_ms: 1.5,
            gen_ms: 3.0,
            draft_n_accepted: 0,
            finish_reason: "stop".into(),
            logprobs: None,
            timings: Box::new(RequestTimings::default()),
        });

        // 2. Anthropic stream ending with Error (shutdown drain).
        let req2 = rx.recv().await.unwrap();
        let _ = req2.tx.send(StreamEvent::Token { id: 2, text: "partial".into(), logprob: None });
        let _ = req2.tx.send(StreamEvent::Error("server shutting down".into()));

        // 3. Client disconnect check: wait briefly and verify channel closed.
        let req3 = rx.recv().await.unwrap();
        let mut closed = false;
        for _ in 0..40 {
            if req3.tx.is_closed() {
                closed = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            let _ = req3.tx.send(StreamEvent::Token { id: 3, text: "x".into(), logprob: None });
        }
        assert!(closed, "expected client disconnect to close stream channel");
    });

    // 1. OpenAI SSE.
    let body1 = json!({
        "model": "muse-test",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (status, ctype, sse1) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &[("Content-Type", "application/json")],
        Some(&body1),
    )
    .await;
    assert_eq!(status, 200);
    assert!(ctype.contains("text/event-stream"), "{ctype}");
    assert!(sse1.contains("Hello "), "{sse1}");
    assert!(sse1.contains("ST"), "{sse1}");
    assert!(sse1.contains("[DONE]"), "{sse1}");

    // 2. Anthropic SSE shutdown error drain.
    let body2 = json!({
        "model": "muse-test",
        "max_tokens": 32,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (status2, ctype2, sse2) = http_req(
        addr,
        "POST",
        "/v1/messages",
        &[("Content-Type", "application/json")],
        Some(&body2),
    )
    .await;
    assert_eq!(status2, 200);
    assert!(ctype2.contains("text/event-stream"), "{ctype2}");
    assert!(sse2.contains("partial"), "{sse2}");
    assert!(sse2.contains("server shutting down"), "{sse2}");

    // 3. Disconnect: open streaming request and drop TCP socket immediately.
    let body3 = json!({
        "model": "muse-test",
        "stream": true,
        "messages": [{"role": "user", "content": "bye"}]
    })
    .to_string();
    tokio::task::spawn_blocking(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body3.len(),
            body3
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut head = [0u8; 64];
        let _ = s.read(&mut head);
        drop(s);
    })
    .await
    .unwrap();

    worker.await.unwrap();
    handle.abort();
}
