//! HTTP router tests kept outside `tests.rs` to preserve the 1000-line hygiene
//! limit: initial disk metrics published before the first request and small
//! endpoint body limits.
use super::*;
use crate::radix::DiskKvTier;
use crate::scheduler::publish_initial_disk_metrics;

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

#[tokio::test]
async fn disk_metrics_are_nonzero_before_first_request() {
    let dir = tempfile::tempdir().unwrap();
    let (tier, _blocks, _snaps) =
        DiskKvTier::open_with_reserve(dir.path(), 0x5151_5151, 1 << 30, Some(1024)).unwrap();
    tier.enqueue_page(0x77, 0, 0, 128, Arc::from([1u8; 8]));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tier.writes.load(Ordering::SeqCst) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for disk write");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let expected_used = tier.stats().used_bytes;
    assert!(expected_used > 0, "fixture must have indexed bytes");
    let (state, _rx) = make_test_state();
    publish_initial_disk_metrics(&state.sched.metrics, Some(&tier));
    assert_eq!(state.sched.metrics.kv_disk_bytes.load(Ordering::Relaxed), expected_used);
    assert!(state.sched.metrics.kv_disk_free_bytes.load(Ordering::Relaxed) > 0);
    assert_eq!(state.sched.metrics.kv_disk_reserve_bytes.load(Ordering::Relaxed), 1024);

    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;
    // No inference request is sent; /health then /metrics must already show
    // nonzero disk bytes, free bytes, and reserve bytes.
    let (health_status, _, _) = http_req(addr, "GET", "/health", &[], None).await;
    assert_eq!(health_status, 200);
    let (status, _, body) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    assert!(body.contains(&format!("forge_kv_disk_bytes {expected_used}")), "body: {body}");
    assert!(body.contains("forge_kv_disk_reserve_bytes 1024"), "body: {body}");
    let free_line = body
        .lines()
        .find(|line| line.starts_with("forge_kv_disk_free_bytes "))
        .expect("free bytes metric present");
    let free: u64 = free_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert!(free > 0, "forge_kv_disk_free_bytes must be nonzero: {body}");
    handle.abort();
}

#[tokio::test]
async fn graph_cache_metrics_are_exposed() {
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;
    let (status, _, body) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    for name in [
        "forge_graph_cache_captures_total",
        "forge_graph_cache_drops_total",
        "forge_graph_cache_cap",
        "forge_graph_cache_size",
        "forge_draft_graph_cache_captures_total",
        "forge_draft_graph_cache_drops_total",
        "forge_draft_graph_cache_cap",
        "forge_draft_graph_cache_size",
    ] {
        assert!(
            body.lines().any(|line| line.starts_with(&format!("{name} "))),
            "missing metric {name}: {body}"
        );
    }
    handle.abort();
}
