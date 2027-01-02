//! Issue #22 targeted restore-diagnostics regression:
//! deterministic long prompt A + interleaved fixed worker prompts, replayed
//! once below cap and once with cap-driven evictions. The below-cap path
//! restores the full A prefix; the cap-evict path reports exact first
//! unmatched page/token, deepest matching page, deepest usable snapshot,
//! eviction ID+reason, and never reports a silent `ok` while a deeper
//! rejected candidate exists.

use super::super::keys::PAGE_TOKENS;
use super::super::records::*;
use super::model_tests::{build_chain, chain_key, open_cache};

const A_PAGES: usize = 24;
const WORKER_PAGES: usize = 12;

fn build_prompt_a_with_hot_mid_checkpoint(c: &mut super::super::machine::CacheStateMachine) -> Vec<super::super::keys::BlockKey> {
    c.cfg.max_snaps_per_lineage = 8;
    let a = build_chain(c, A_PAGES, "A", 12, 2, 4, false);
    // Make the mid checkpoint (page 11) hot and the deepest checkpoint
    // (page 23) cold, with separate retention lineages so cap-pressure
    // recycling evicts the deepest checkpoint and its unreachable pages
    // while retaining the hot mid checkpoint.
    let mid = c.snaps.get_mut(&a[11]).expect("mid snap");
    mid.touch = 300;
    mid.lineage = "A_hot".to_string();
    let deep = c.snaps.get_mut(&a[23]).expect("deep snap");
    deep.touch = 1;
    deep.lineage = "A_cold".to_string();
    a
}

fn append_suffix(a: &[super::super::keys::BlockKey]) -> Vec<super::super::keys::BlockKey> {
    let mut prompt = a.to_vec();
    prompt.push(chain_key("A_suffix", 0));
    prompt.push(chain_key("A_suffix", 1));
    prompt
}

fn build_interleaved_workers(c: &mut super::super::machine::CacheStateMachine) {
    c.bump_tick();
    c.advance_tick(200);
    for w in 0..2 {
        let lineage = format!("worker{w}");
        let mut keys = Vec::new();
        let mut parent = None;
        for i in 0..WORKER_PAGES {
            let h = chain_key(&lineage, i);
            c.put_page(h, parent, i as u32, &lineage).unwrap();
            c.pin_page(h);
            let _ = c.spill_page(h, 2);
            keys.push(h);
            parent = Some(h);
        }
        let last = keys[WORKER_PAGES - 1];
        let _ = c.put_snap(
            last,
            last,
            (WORKER_PAGES - 1) as u32,
            &lineage,
            4,
            SnapTier::Reply,
        );
        for h in &keys {
            c.unpin_page(*h);
        }
        let _ = c.gc_orphans_now(DropReason::Explicit);
    }
}

#[test]
fn issue22_restore_diagnostics_below_cap_vs_cap_driven_eviction() {
    // 1. Below cap: no recycling; full A prefix restores from the deepest
    //    checkpoint and the appended suffix is the only structural stop.
    let dir_ok = tempfile::tempdir().unwrap();
    let mut ok = open_cache(dir_ok.path(), 5000);
    let a_ok = build_prompt_a_with_hot_mid_checkpoint(&mut ok);
    build_interleaved_workers(&mut ok);
    let prompt_ok = append_suffix(&a_ok);
    let rep_ok = ok.restore(&prompt_ok);
    assert_eq!(rep_ok.final_reason, "ok", "{rep_ok:?}");
    assert_eq!(rep_ok.selected, Some(a_ok[23]), "{rep_ok:?}");
    assert_eq!(rep_ok.effective_tokens, A_PAGES * PAGE_TOKENS, "{rep_ok:?}");
    assert_eq!(rep_ok.deepest_usable_page_idx, Some(23), "{rep_ok:?}");
    assert_eq!(rep_ok.deepest_usable_tokens, A_PAGES * PAGE_TOKENS, "{rep_ok:?}");
    assert_eq!(rep_ok.first_unmatched_page_idx, Some(A_PAGES), "{rep_ok:?}");
    assert_eq!(rep_ok.first_unmatched_token_pos, Some(A_PAGES * PAGE_TOKENS), "{rep_ok:?}");
    assert_eq!(rep_ok.deepest_matching_page_idx, Some(23), "{rep_ok:?}");
    assert_eq!(rep_ok.structural_stop_reason, Some(RestoreFailure::NeverCached), "{rep_ok:?}");
    assert!(!rep_ok.truncated && rep_ok.fallback_chain.is_empty(), "{rep_ok:?}");
    ok.check_invariants().unwrap();

    // 2. Cap-driven evictions: same A + fixed worker prompts with the cap
    //    lowered so shared-pool recycling must reclaim A's cold deep
    //    snapshot/pages on the next worker spill. Restore must stop at the
    //    exact first unmatched page, select the deepest surviving usable
    //    snapshot (page 11), and expose the eviction ID/reason for the miss.
    let dir_ev = tempfile::tempdir().unwrap();
    let mut ev = open_cache(dir_ev.path(), 5000);
    let a_ev = build_prompt_a_with_hot_mid_checkpoint(&mut ev);
    ev.cfg.cap_bytes = 30;
    build_interleaved_workers(&mut ev);
    let prompt_ev = append_suffix(&a_ev);
    let plan = ev.plan_restore(&prompt_ev);
    assert_eq!(plan.first_unmatched_page_idx, Some(12), "{plan:?}");
    assert_eq!(plan.deepest_matching_page_idx, Some(11), "{plan:?}");
    let rep = ev.restore(&prompt_ev);
    assert_eq!(rep.selected, Some(a_ev[11]), "{rep:?}");
    assert_eq!(rep.effective_tokens, 12 * PAGE_TOKENS, "{rep:?}");
    assert_eq!(rep.deepest_usable_page_idx, Some(11), "{rep:?}");
    assert_eq!(rep.deepest_usable_tokens, 12 * PAGE_TOKENS, "{rep:?}");
    assert_eq!(rep.first_unmatched_page_idx, Some(12), "{rep:?}");
    assert_eq!(rep.first_unmatched_token_pos, Some(12 * PAGE_TOKENS), "{rep:?}");
    assert_eq!(rep.deepest_matching_page_idx, Some(11), "{rep:?}");
    assert_eq!(rep.structural_stop_reason, Some(RestoreFailure::EvictedCap), "{rep:?}");
    assert_eq!(rep.structural_stop_drop_reason, Some(DropReason::EvictedCap), "{rep:?}");
    assert_eq!(rep.drop_reason, Some(DropReason::EvictedCap), "{rep:?}");
    assert!(rep.truncated, "cap-evict restore must be marked truncated: {rep:?}");
    assert_ne!(
        rep.final_reason, "ok",
        "silent ok must never hide a deeper rejected candidate: {rep:?}"
    );
    assert_eq!(rep.final_reason, "ok_after_fallback", "{rep:?}");
    assert!(rep.effective_tokens < rep.structural_tokens || rep.first_unmatched_page_idx.is_some());

    let deeper = rep
        .fallback_chain
        .iter()
        .find(|c| c.block_idx == 23)
        .unwrap_or_else(|| panic!("deeper rejected candidate missing: {rep:?}"));
    assert!(deeper.verdict == CandidateVerdict::Evicted(DropReason::EvictedCap), "{deeper:?}");
    assert_eq!(deeper.drop_reason, Some(DropReason::EvictedCap), "{deeper:?}");
    assert_eq!(deeper.failure, Some(RestoreFailure::EvictedCap), "{deeper:?}");
    let ev_id = deeper.eviction_id.expect("deeper candidate eviction_id");
    assert_eq!(rep.eviction_id, Some(ev_id), "{rep:?}");
    // Eviction ID joins the grave/drop event for the missing deeper snapshot.
    let deep_snap_key = a_ev[23];
    let grave = ev
        .graves
        .get(&RecordKey::snap(deep_snap_key))
        .expect("deep snapshot grave");
    assert_eq!(grave.eviction_id(), ev_id, "grave seq must match eviction_id");
    assert_eq!(grave.reason, DropReason::EvictedCap);
    assert!(
        ev.drop_ring.iter().any(|d| d.eviction_id() == ev_id && d.key == RecordKey::snap(deep_snap_key)),
        "drop ring must contain eviction event {ev_id}"
    );
    // Plan path reports the same exact trace fields without mutating state.
    assert_eq!(plan.selected, Some(a_ev[11]), "{plan:?}");
    assert_eq!(plan.structural_stop_reason, Some(RestoreFailure::EvictedCap), "{plan:?}");
    assert_eq!(plan.first_unmatched_token_pos, Some(12 * PAGE_TOKENS), "{plan:?}");

    let m = ev.metrics();
    assert!(
        m.restore_eviction_miss_by_reason
            .iter()
            .any(|(r, n)| r == "evicted_cap" && *n > 0),
        "eviction-miss metric missing: {m:?}"
    );
    assert!(
        m.restore_structural_stop_by_reason
            .iter()
            .any(|(r, n)| r == "evicted_cap" && *n > 0),
        "structural-stop metric missing: {m:?}"
    );
    ev.check_invariants().unwrap();
}

#[test]
fn issue22_absent_candidate_verdict_reports_never_cached_deeper_snapshot() {
    // Structural match deeper than the selected snapshot with no grave at
    // the boundary: the next deeper candidate verdict is explicitly `Absent`
    // (never cached), not silently omitted or reported as `ok`.
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 5000);
    c.cfg.max_snaps_per_lineage = 8;
    let a = build_chain(&mut c, 12, "A", 6, 2, 4, false);
    let deep = a[11];
    c.snaps.remove(&deep);
    let report = c.restore(&a);
    assert_eq!(report.selected, Some(a[5]), "{report:?}");
    assert_eq!(report.effective_tokens, 6 * PAGE_TOKENS, "{report:?}");
    assert_eq!(report.deepest_matching_page_idx, Some(11), "{report:?}");
    assert_eq!(report.first_unmatched_page_idx, None, "{report:?}");
    assert_eq!(report.structural_stop_reason, None, "{report:?}");
    assert_eq!(report.final_reason, "ok_after_fallback", "{report:?}");
    assert!(report.truncated, "{report:?}");
    let absent = report
        .fallback_chain
        .iter()
        .find(|c| c.block_idx == 11)
        .unwrap_or_else(|| panic!("absent deeper candidate missing: {report:?}"));
    assert_eq!(absent.verdict, CandidateVerdict::Absent, "{absent:?}");
    assert_eq!(absent.failure, Some(RestoreFailure::NeverCached), "{absent:?}");
}
