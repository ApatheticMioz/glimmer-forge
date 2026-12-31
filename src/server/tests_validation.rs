//! Request validation, JSON rejection status, and queue histogram tests kept
//! outside `tests.rs` to preserve the 1000-line hygiene limit.
use crate::server::types::validate_tools;
use super::*;
use axum::extract::rejection::JsonRejection;
use axum::response::IntoResponse;
use axum::Json;

fn done_timings(queue_wait_ms: f64) -> crate::scheduler::RequestTimings {
    crate::scheduler::RequestTimings {
        queue_wait_ms: Some(queue_wait_ms),
        prefill_ms: Some(4.0),
        decode_ms: Some(2.0),
        total_ms: 10.0,
        ttft_ms: Some(6.0),
        ..crate::scheduler::RequestTimings::default()
    }
}

#[test]
fn validate_tools_accepts_supported_shapes_and_rejects_malformed() {
    assert!(validate_tools(None).is_ok());
    assert!(validate_tools(Some(&[])).is_ok());
    let valid = [
        json!({"type": "function", "function": {"name": "web"}}),
        json!({"name": "read", "description": "Read", "input_schema": {"type": "object"}}),
        json!({"type": "namespace", "name": "ns", "tools": [
            {"type": "function", "function": {"name": "a"}},
            {"name": "b"}
        ]}),
    ];
    for tool in valid {
        assert!(validate_tools(Some(std::slice::from_ref(&tool))).is_ok(), "tool={tool}");
    }
    let invalid = [
        json!("not-a-tool"),
        json!(42),
        json!(null),
        json!([]),
        json!({}),
        json!({"type": "function"}),
        json!({"type": "function", "function": "nope"}),
        json!({"type": "function", "function": {}}),
        json!({"type": "function", "function": {"name": ""}}),
        json!({"type": "function", "function": {"name": "   "}}),
        json!({"type": "function", "function": {"name": 42}}),
        json!({"name": ""}),
        json!({"name": null}),
        json!({"name": 7}),
        json!({"type": "namespace"}),
        json!({"type": "namespace", "name": "", "tools": []}),
        json!({"type": "namespace", "name": "ns"}),
        json!({"type": "namespace", "name": "ns", "tools": "bad"}),
        json!({"type": "namespace", "name": "ns", "tools": [{"name": ""}]}),
    ];
    for tool in invalid {
        let err = validate_tools(Some(std::slice::from_ref(&tool))).unwrap_err();
        assert!(err.contains("tools"), "tool={tool} err={err}");
    }
}

#[tokio::test]
async fn n_done_requests_yield_queue_histogram_count_n() {
    const N: usize = 3;
    let (state, mut req_rx) = make_test_state();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 4,
                cached_tokens: 0,
                completion_tokens: 1,
                ttft_ms: 6.0,
                gen_ms: 2.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: Box::new(done_timings(20.0)),
            });
        }
    });
    let telemetry = Arc::new(PromTelemetry::default());
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            telemetry: telemetry.clone(),
            tok: Some(make_test_tokenizer()),
            started_unix: 1770000500,
            ..ServerOptions::default()
        },
    )
    .await;
    let headers = [("Content-Type", "application/json")];
    for i in 0..N {
        let (path, body) = if i % 2 == 0 {
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            )
        } else {
            (
                "/v1/messages",
                r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#,
            )
        };
        let (s, _, b) = http_req(addr, "POST", path, &headers, Some(body)).await;
        assert_eq!(s, 200, "path={path} body={b}");
    }
    let (_buckets, sum, count) = telemetry.request_queue_time_seconds.snapshot();
    assert_eq!(count, N as u64, "one queue observation per Done request");
    assert!((sum - 0.060).abs() < 1e-6, "sum={sum}");
    handle.abort();
}

#[tokio::test]
async fn malformed_tools_rejected_for_both_apis_regardless_of_env() {
    let (state, _rx) = make_test_state();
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
    let bad_tools = [
        json!("not-a-tool"),
        json!({}),
        json!({"function": {"name": ""}}),
        json!({"function": {"name": 42}}),
        json!({"name": null}),
        json!({"type": "namespace", "name": "ns", "tools": [{"name": ""}]}),
    ];
    for tool in bad_tools {
        let tools = serde_json::to_string(&vec![tool.clone()]).unwrap();
        let cases = [
            (
                "/v1/chat/completions",
                format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{tools}}}"#),
            ),
            (
                "/v1/messages",
                format!(
                    r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":8,"tools":{tools}}}"#
                ),
            ),
            (
                "/v1/messages/count_tokens",
                format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":{tools}}}"#),
            ),
        ];
        for (path, body) in cases {
            let (s, _, b) = http_req(addr, "POST", path, &headers, Some(&body)).await;
            assert_eq!(s, 400, "path={path} tool={tool} body={b}");
            let err: Value = serde_json::from_str(&b).unwrap();
            if path == "/v1/chat/completions" {
                assert_eq!(err["error"]["type"], "invalid_request_error");
                assert_eq!(err["error"]["param"], "tools");
            } else {
                assert_eq!(err["type"], "error");
                assert_eq!(err["error"]["type"], "invalid_request_error");
            }
        }
    }
    handle.abort();
}

#[tokio::test]
async fn json_data_errors_map_to_400_and_other_rejections_are_preserved() {
    let (state, _rx) = make_test_state();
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

    // JsonDataError (previously 422) -> 400; tools param inferred for OpenAI.
    for (body, expect_tools_param) in [
        (r#"{"messages":[{"role":"user","content":"hi"}],"tools":"bad"}"#, true),
        (r#"{"messages":"bad"}"#, false),
    ] {
        let (s, _, b) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            &json_headers,
            Some(body),
        )
        .await;
        assert_eq!(s, 400, "body={b}");
        let err: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(err["error"]["type"], "invalid_request_error");
        if expect_tools_param {
            assert_eq!(err["error"]["param"], "tools");
        }
    }
    for body in [
        r#"{"messages":"bad"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":"bad"}"#,
    ] {
        let (s, _, b) = http_req(addr, "POST", "/v1/messages", &json_headers, Some(body)).await;
        assert_eq!(s, 400, "body={b}");
        let err: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(err["type"], "error");
        assert_eq!(err["error"]["type"], "invalid_request_error");
    }

    // Syntax errors remain 400.
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let (s, _, b) = http_req(addr, "POST", path, &json_headers, Some("{bad")).await;
        assert_eq!(s, 400, "path={path} body={b}");
    }
    // Missing / wrong media type remains 415.
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let (s, _, b) = http_req(addr, "POST", path, &[], Some(r#"{"messages":[]}"#)).await;
        assert_eq!(s, 415, "path={path} body={b}");
        let (s, _, b) = http_req(
            addr,
            "POST",
            path,
            &[("Content-Type", "text/plain")],
            Some(r#"{"messages":[]}"#),
        )
        .await;
        assert_eq!(s, 415, "path={path} body={b}");
    }
    handle.abort();

    // 413 Payload Too Large is preserved by both rejection mappers.
    async fn reject_openai(
        payload: Result<Json<crate::server::types::ChatCompletionReq>, JsonRejection>,
    ) -> axum::response::Response {
        match payload {
            Ok(_) => axum::http::StatusCode::OK.into_response(),
            Err(rej) => crate::server::types::openai_rejection_response(&rej, None),
        }
    }
    async fn reject_anthropic(
        payload: Result<Json<crate::server::types::AnthropicReq>, JsonRejection>,
    ) -> axum::response::Response {
        match payload {
            Ok(_) => axum::http::StatusCode::OK.into_response(),
            Err(rej) => crate::server::types::anthropic_rejection_response(&rej),
        }
    }
    let app = axum::Router::new()
        .route("/openai", axum::routing::post(reject_openai))
        .route("/anthropic", axum::routing::post(reject_anthropic))
        .layer(axum::extract::DefaultBodyLimit::max(16))
        .layer(axum::middleware::from_fn(super::drain_request_body));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let small_addr = listener.local_addr().unwrap();
    let small_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let body = r#"{"messages":[],"pad":"xxxxxxxxxxxxxxxx"}"#;
    for (path, anthropic) in [("/openai", false), ("/anthropic", true)] {
        let (s, _, b) =
            http_req(small_addr, "POST", path, &json_headers, Some(body)).await;
        assert_eq!(s, 413, "path={path} body={b}");
        let err: Value = serde_json::from_str(&b).unwrap();
        if anthropic {
            assert_eq!(err["type"], "error");
            assert_eq!(err["error"]["type"], "invalid_request_error");
        } else {
            assert_eq!(err["error"]["type"], "invalid_request_error");
        }
    }
    small_handle.abort();
}
