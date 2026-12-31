//! Focused default-visible request observability tests (CPU-only, mock router).

use super::telemetry::{
    correlation_id_for_rejection, record_request_summary, sanitize_correlation_id,
    sanitize_log_text, RequestLogMeta,
};
use super::tests::{http_req, make_test_state, spawn_server};
use super::ServerOptions;
use crate::scheduler::{RequestTimings, StreamEvent};
use crate::test_capture::capture_info;

fn timings() -> RequestTimings {
    RequestTimings {
        queue_wait_ms: Some(150.0),
        prep_ms: 20.0,
        restore_ms: 80.0,
        prefill_ms: Some(300.0),
        decode_ms: Some(500.0),
        total_ms: 1050.0,
        ttft_ms: Some(550.0),
        restore_tier: "vram",
        restore_reason: "ok",
        ..RequestTimings::default()
    }
}

#[test]
fn sanitizer_redacts_paths_secrets_and_controls() {
    let raw = "failed at C:\\Users\\Apath\\secret.gguf\nBearer sk-live-123 /home/user/key";
    let clean = sanitize_log_text(raw, 120);
    assert!(clean.contains("<path>"), "{clean}");
    assert!(clean.contains("<redacted>"), "{clean}");
    assert!(!clean.contains("Apath"), "{clean}");
    assert!(!clean.contains("sk-live-123"), "{clean}");
    assert!(!clean.contains('\n'), "{clean}");
    assert!(!clean.contains("\\"), "{clean}");
    assert!(sanitize_log_text("abcdef", 5).chars().count() <= 5);

    assert_eq!(
        sanitize_correlation_id("550e8400-e29b-41d4-a716-446655440000").as_deref(),
        Some("550e8400-e29b-41d4-a716-446655440000")
    );
    assert!(sanitize_correlation_id("C:\\Users\\x").is_none());
    assert!(sanitize_correlation_id("bad value").is_none());
    assert!(sanitize_correlation_id("").is_none());
    assert!(correlation_id_for_rejection(Some("bad value")).starts_with("req_reject_"));
    assert_eq!(
        correlation_id_for_rejection(Some("req-abc-1")),
        "req-abc-1"
    );
}

#[test]
fn summary_line_has_fields_sanitization_and_terminal_outcomes() {
    let (buf, _guard) = capture_info();
    // Diagnostics off: the INFO summary must still be emitted.
    let diag = None;
    record_request_summary(
        &diag,
        101,
        "openai_chat",
        false,
        "stop",
        128,
        64,
        16,
        Some(&timings()),
        RequestLogMeta {
            correlation_id: Some("corr-1"),
            model: "muse-glimmer-1.5-30b",
            finish_reason: Some("stop"),
            error: None,
            status: None,
        },
    );
    record_request_summary(
        &diag,
        102,
        "anthropic_messages",
        true,
        "cancelled",
        12,
        0,
        0,
        None,
        RequestLogMeta {
            correlation_id: Some("corr-2"),
            model: "muse-test",
            finish_reason: Some("cancel"),
            error: None,
            status: Some(200),
        },
    );
    record_request_summary(
        &diag,
        103,
        "openai_chat",
        false,
        "error",
        9,
        1,
        0,
        None,
        RequestLogMeta {
            correlation_id: Some("corr-3"),
            model: "muse-test",
            finish_reason: Some("error"),
            error: Some("failed at C:\\Users\\Apath\\model.gguf Bearer sk-secret"),
            status: Some(500),
        },
    );
    let text = buf.text();
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| {
            l.contains("correlation_id=corr-1 ")
                || l.contains("correlation_id=corr-2 ")
                || l.contains("correlation_id=corr-3 ")
        })
        .collect();
    assert_eq!(lines.len(), 3, "one summary per terminal request: {text}");
    let done = lines[0];
    for needle in [
        "INFO",
        "request_id=req_000101",
        "correlation_id=corr-1",
        "endpoint=openai_chat",
        "model=muse-glimmer-1.5-30b",
        "status=200",
        "outcome=stop",
        "finish_reason=stop",
        "prompt_tokens=128",
        "cached_tokens=64",
        "generated_tokens=16",
        "queue_ms=150.0",
        "restore_ms=80.0",
        "restore_tier=vram",
        "restore_outcome=hit",
        "restore_reason=ok",
        "prefill_ms=300.0",
        "decode_ms=500.0",
        "ttft_ms=550.0",
        "error=none",
    ] {
        assert!(done.contains(needle), "missing {needle}: {done}");
    }
    let cancelled = lines[1];
    assert!(cancelled.contains("outcome=cancelled"), "{cancelled}");
    assert!(cancelled.contains("finish_reason=cancel"), "{cancelled}");
    assert!(cancelled.contains("status=200"), "{cancelled}");
    let failed = lines[2];
    assert!(failed.contains("outcome=error"), "{failed}");
    assert!(failed.contains("finish_reason=error"), "{failed}");
    assert!(failed.contains("status=500"), "{failed}");
    assert!(failed.contains("error=failed at <path> <redacted> <redacted>"), "{failed}");
    assert!(!failed.contains("Apath"), "{failed}");
    assert!(!failed.contains("sk-secret"), "{failed}");
}

// multi_thread (not current_thread): handlers run on worker threads, so
// this is the regression test for the capture helper's globally active
// buffer — a thread-local capture silently went empty here in 3 of 4 runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_enqueue_rejections_log_once_with_bounded_reasons() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            api_key: Some("test-key".to_string()),
            ..ServerOptions::default()
        },
    )
    .await;
    let (buf, _guard) = capture_info();
    let json_401 = [
        ("Content-Type", "application/json"),
        ("x-request-id", "obs-rej-401"),
    ];
    let auth_json_tools = [
        ("Content-Type", "application/json"),
        ("Authorization", "Bearer test-key"),
        ("x-request-id", "obs-rej-400-tools"),
    ];
    let auth_json_bad = [
        ("Content-Type", "application/json"),
        ("Authorization", "Bearer test-key"),
        ("x-request-id", "obs-rej-400-json"),
    ];
    let not_found_hdr = [("x-request-id", "obs-rej-404")];

    // 401 auth rejection (no key supplied).
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &json_401,
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(s, 401);
    // 400 structured validation rejection: malformed tools, raw body must not leak.
    let body = r#"{"model":"muse-test","messages":[{"role":"user","content":"TOP_SECRET_PROMPT"}],"tools":[{"function":{"name":""}}]}"#;
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &auth_json_tools,
        Some(body),
    )
    .await;
    assert_eq!(s, 400);
    // 400 malformed JSON rejection.
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &auth_json_bad,
        Some("{bad RAW_BODY_SECRET"),
    )
    .await;
    assert_eq!(s, 400);
    // 404 route rejection.
    let (s, _, _) = http_req(addr, "GET", "/v1/not-a-route", &not_found_hdr, None).await;
    assert_eq!(s, 404);
    // 405 method rejection (authenticated so it reaches routing).
    let (s, _, _) = http_req(
        addr,
        "GET",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer test-key"),
            ("x-request-id", "obs-rej-405"),
        ],
        None,
    )
    .await;
    assert_eq!(s, 405);

    let text = buf.text();
    let rejected: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("request rejected") && l.contains("correlation_id=obs-rej-"))
        .collect();
    assert_eq!(rejected.len(), 5, "one log per rejection: {text}");
    assert!(rejected.iter().all(|l| l.contains("request_id=")), "{text}");
    assert!(rejected.iter().all(|l| l.contains("endpoint=")), "{text}");
    assert!(rejected.iter().all(|l| l.contains("outcome=rejected")), "{text}");
    assert!(
        rejected[0].contains("status=401")
            && rejected[0].contains("reason=invalid_api_key")
            && rejected[0].contains("endpoint=openai_chat"),
        "{}",
        rejected[0]
    );
    assert!(
        rejected[1].contains("status=400")
            && rejected[1].contains("reason=invalid_tools"),
        "{}",
        rejected[1]
    );
    assert!(
        rejected[2].contains("status=400")
            && rejected[2].contains("reason=invalid_json"),
        "{}",
        rejected[2]
    );
    assert!(
        rejected[3].contains("status=404") && rejected[3].contains("reason=route_not_found"),
        "{}",
        rejected[3]
    );
    assert!(
        rejected[4].contains("status=405") && rejected[4].contains("reason=method_not_allowed"),
        "{}",
        rejected[4]
    );
    for leaked in ["TOP_SECRET_PROMPT", "RAW_BODY_SECRET", "test-key", "tools[0]"] {
        assert!(!text.contains(leaked), "leaked {leaked}: {text}");
    }
    handle.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn streaming_tokens_emit_one_summary_not_per_token() {
    let (state, mut req_rx) = make_test_state();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::PromptInfo { total: 4, cache: 0 });
            for i in 0..5 {
                let _ = req.tx.send(StreamEvent::Token {
                    id: 1,
                    text: format!("t{i}"),
                    logprob: None,
                });
            }
            let _ = req.tx.send(StreamEvent::Done {
                prompt_tokens: 4,
                cached_tokens: 0,
                completion_tokens: 5,
                ttft_ms: 6.0,
                gen_ms: 10.0,
                draft_n_accepted: 0,
                finish_reason: "stop".to_string(),
                logprobs: None,
                timings: Box::new(timings()),
            });
        }
    });
    let (buf, _guard) = capture_info();
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(super::tests::make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;
    // Unique correlation id for this test's own request: the global
    // capture buffer can also contain INFO lines emitted by parallel
    // tests, so every assertion below is scoped to lines carrying this
    // id instead of counting all INFO / `endpoint=` lines.
    let headers = [
        ("Content-Type", "application/json"),
        ("x-request-id", "obs-stream-1"),
    ];
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"model":"muse-test","stream":true,"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(s, 200);
    let text = buf.text();
    let own: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("correlation_id=obs-stream-1"))
        .collect();
    let summaries: Vec<&str> = own
        .iter()
        .copied()
        .filter(|l| l.contains("endpoint=openai_chat"))
        .collect();
    assert_eq!(summaries.len(), 1, "expected one summary line: {text}");
    assert!(summaries[0].contains("outcome=stop"), "{text}");
    assert!(summaries[0].contains("generated_tokens=5"), "{text}");
    assert!(summaries[0].contains("queue_ms=150.0"), "{text}");
    assert_eq!(
        own.iter().filter(|l| l.contains("INFO")).count(),
        1,
        "no per-token INFO logs for this request: {text}"
    );
    handle.abort();
}

#[tokio::test(flavor = "current_thread")]
async fn http_error_request_emits_one_sanitized_summary_and_rejection_does_not_duplicate() {
    let (state, mut req_rx) = make_test_state();
    let bad_error =
        "failed to open C:\\Users\\Apath\\secret.gguf Bearer sk-live-xyz".to_string();
    tokio::spawn(async move {
        while let Some(req) = req_rx.recv().await {
            let _ = req.tx.send(StreamEvent::Error(bad_error.clone()));
        }
    });
    let (addr, handle) = spawn_server(
        state,
        ServerOptions {
            tok: Some(super::tests::make_test_tokenizer()),
            ..ServerOptions::default()
        },
    )
    .await;
    let (buf, _guard) = capture_info();
    let headers = [
        ("Content-Type", "application/json"),
        ("x-request-id", "obs-http-err-1"),
    ];
    let (s, _, _) = http_req(
        addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        Some(r#"{"model":"muse-test","messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(s, 500);
    let text = buf.text();
    let own: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("correlation_id=obs-http-err-1"))
        .collect();
    let infos: Vec<&str> = own.iter().copied().filter(|l| l.contains("INFO")).collect();
    assert_eq!(infos.len(), 1, "one INFO summary for failed request: {text}");
    assert!(infos[0].contains("outcome=error"), "{text}");
    assert!(infos[0].contains("finish_reason=error"), "{text}");
    assert!(infos[0].contains("status=500"), "{text}");
    assert!(infos[0].contains("<path>"), "{text}");
    assert!(infos[0].contains("<redacted>"), "{text}");
    assert!(!infos[0].contains("Apath"), "{text}");
    assert!(!infos[0].contains("sk-live-xyz"), "{text}");
    assert!(
        !own.iter().any(|l| l.contains("request rejected")),
        "post-enqueue error must not double-log: {text}"
    );
    handle.abort();
}

#[test]
fn adversarial_summary_does_not_fabricate_unreached_phase_timings() {
    // Timings with unreached phases (None) — the SseCancelGuard shape
    // (telemetry.rs:586-593 sets only ttft/decode/total, leaving
    // queue_wait/prefill/decode None). `record_request_summary`
    // unwraps None to 0.0 (telemetry.rs:295-305), so the INFO line
    // claims queue_ms=0.0 / prefill_ms=0.0 for phases that never
    // happened. Unreached must stay "none" (as ttft_ms already does
    // via OneDec), not a fabricated zero.
    let (buf, _guard) = capture_info();
    let diag = None;
    let t = RequestTimings {
        queue_wait_ms: None,
        prep_ms: 0.0,
        restore_ms: 0.0,
        prefill_ms: None,
        decode_ms: None,
        total_ms: 100.0,
        ttft_ms: None,
        ..RequestTimings::default()
    };
    record_request_summary(
        &diag,
        777,
        "openai_chat",
        true,
        "cancelled",
        4,
        0,
        1,
        Some(&t),
        RequestLogMeta {
            correlation_id: Some("adv-unreached-1"),
            model: "muse-test",
            finish_reason: Some("cancel"),
            error: None,
            status: Some(200),
        },
    );
    let text = buf.text();
    let line = text
        .lines()
        .find(|l| l.contains("correlation_id=adv-unreached-1"))
        .expect("summary line present")
        .to_owned();
    assert!(!line.contains("queue_ms=0.0"), "fabricated queue wait: {line}");
    assert!(!line.contains("prefill_ms=0.0"), "fabricated prefill time: {line}");
    assert!(!line.contains("decode_ms=0.0"), "fabricated decode time: {line}");
}

#[test]
fn adversarial_kv_active_frac_never_exceeds_kv_usage_frac() {
    // Active pages are a subset of occupied pages, so
    // forge_kv_cache_active_perc must never exceed
    // vllm:kv_cache_usage_perc. `sync_telemetry` (scheduler/mod.rs:210-211)
    // stores used/pool then active in two separate atomic stores, so a
    // concurrent /metrics scrape can observe the intermediate pair:
    // new used with a stale, larger active. The setters must not allow
    // that impossible pair to be published.
    let tel = super::telemetry::PromTelemetry::new();
    tel.set_kv_pages(10, 1024, 128);
    tel.set_kv_active_pages(512);
    assert!(
        tel.kv_cache_active_frac() <= tel.kv_cache_usage_frac(),
        "active {} > usage {}",
        tel.kv_cache_active_frac(),
        tel.kv_cache_usage_frac()
    );
}
