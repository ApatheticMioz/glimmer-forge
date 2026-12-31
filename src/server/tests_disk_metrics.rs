//! HTTP router tests kept outside `tests.rs` to preserve the 1000-line hygiene
//! limit: initial disk metrics published before the first request and small
//! endpoint body limits.
use super::*;
use crate::radix::{DiskKvTier, RadixKvManager};
use crate::scheduler::{publish_initial_cache_stats, publish_initial_disk_metrics};
use std::sync::LazyLock;
use tokio::sync::Mutex;

/// Serializes tests that open a `DiskKvTier` and then read the
/// process-global live disk-tier registry (`LIVE_DISK_KV`) through
/// `/health` / `/metrics`. Opening a tier overwrites that registry, so
/// two such tests running in parallel can overwrite each other's live
/// gauges; holding this lock from before the open until after the
/// assertions (and the tier's `Drop`) keeps the registry belonging to
/// the test that is currently scraping it.
static LIVE_DISK_TIER_TEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

async fn live_disk_tier_test_lock() -> tokio::sync::MutexGuard<'static, ()> {
    LIVE_DISK_TIER_TEST_LOCK.lock().await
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

#[tokio::test]
async fn disk_metrics_are_nonzero_before_first_request() {
    let _live_guard = live_disk_tier_test_lock().await;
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
async fn snap_budget_metrics_are_nonzero_before_first_request() {
    let (state, _rx) = make_test_state();
    // make_test_state presets nonzero budgets for the Prometheus shape
    // test; zero them so only the publish call can make them nonzero.
    state.sched.metrics.swa_dflash_budget_bytes.store(0, Ordering::Relaxed);
    state.sched.metrics.hidraft_snap_budget_bytes.store(0, Ordering::Relaxed);
    let rkv = RadixKvManager::new(64);
    publish_initial_cache_stats(&state.sched.metrics, &rkv);
    let expected_swa = rkv.swa_snaps.budget_bytes() as u64;
    let expected_hd = rkv.swa_snaps.hidraft_budget_bytes() as u64;
    assert_eq!(state.sched.metrics.swa_dflash_budget_bytes.load(Ordering::Relaxed), expected_swa);
    assert_eq!(state.sched.metrics.hidraft_snap_budget_bytes.load(Ordering::Relaxed), expected_hd);
    assert!(expected_swa > 0, "SWA/DFlash budget must be nonzero at startup");
    assert!(expected_hd > 0, "HiDraft budget must be nonzero at startup");
    assert_eq!(state.sched.metrics.swa_snaps_count.load(Ordering::Relaxed), 0);
    assert_eq!(state.sched.metrics.swa_dflash_bytes.load(Ordering::Relaxed), 0);

    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;
    // No inference request is sent; /metrics must already report the
    // configured budgets, as spawn_scheduler publishes them before
    // signaling ready.
    let (status, _, body) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    assert!(body.contains(&format!("forge_swa_dflash_budget_bytes {expected_swa}")), "body: {body}");
    assert!(body.contains(&format!("forge_hidraft_snap_budget_bytes {expected_hd}")), "body: {body}");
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

#[tokio::test]
async fn disk_kv_state_and_live_gauges_exposed_before_first_request() {
    let _live_guard = live_disk_tier_test_lock().await;
    let dir = tempfile::tempdir().unwrap();
    let (tier, blocks, snaps) = DiskKvTier::open_with_reserve_nonblocking(
        dir.path(), 0x5152_5152, 1 << 30, Some(1024),
    ).unwrap();
    assert!(blocks.is_empty() && snaps.is_empty(), "non-blocking open discovers nothing synchronously");
    assert!(tier.wait_ready(), "warm-up must complete for this test");
    assert_eq!(tier.disk_kv_state().as_str(), "ready");
    tier.enqueue_page(0x78, 0, 0, 128, Arc::from([1u8; 8]));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tier.writes.load(Ordering::SeqCst) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for disk write");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let (state, _rx) = make_test_state();
    let (addr, handle) = spawn_server(state, ServerOptions::default()).await;
    let (status, _, body) = http_req(addr, "GET", "/health", &[], None).await;
    assert_eq!(status, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["disk_kv_state"], "ready", "health body: {body}");
    assert!(health["disk_kv_scanned_files"].as_u64().unwrap_or(0) > 0, "health body: {body}");
    let (status, _, body) = http_req(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(status, 200);
    assert!(body.lines().any(|line| line.starts_with("forge_kv_disk_state_code 1")), "metrics: {body}");
    assert!(body.lines().any(|line| line.starts_with("forge_kv_disk_ready 1")), "metrics: {body}");
    assert!(body.lines().any(|line| line.starts_with("forge_kv_disk_scanned_files ")), "metrics: {body}");
    assert!(body.lines().any(|line| line.starts_with("forge_kv_disk_free_bytes_live ")), "metrics: {body}");
    assert!(body.lines().any(|line| line.starts_with("forge_kv_disk_reserve_bytes_live 1024")), "metrics: {body}");
    handle.abort();
    drop(tier);
}
