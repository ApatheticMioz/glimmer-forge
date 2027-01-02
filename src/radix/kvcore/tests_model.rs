//! Deterministic model/simulation tests ported from
//! `scripts/kv_rewrite_model.py` (deterministic core, scaled cap pressure,
//! randomized property/crash/recovery simulation).

use super::super::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::super::machine::CacheStateMachine;
use super::super::publish::PutStatus;
use super::super::records::*;
use std::path::Path;
use xxhash_rust::xxh3::xxh3_128;

pub(crate) fn test_ns() -> NamespaceKey {
    let mut ns = NamespaceKey::new(0xDEAD_BEEF_CAFE_BABE_u128, 1, 0, 1);
    ns.model_rev = 7;
    ns.tokenizer_rev = 3;
    ns.page_tokens = PAGE_TOKENS as u16;
    ns
}

pub(crate) fn open_cache(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, test_ns(), CoreConfig::new(cap)).expect("open cache")
}

pub(crate) fn chain_key(lineage: &str, idx: usize) -> BlockKey {
    let mut buf = Vec::new();
    buf.extend_from_slice(lineage.as_bytes());
    buf.extend_from_slice(&(idx as u64).to_le_bytes());
    BlockKey(xxh3_128(&buf))
}

pub(crate) fn build_chain(
    c: &mut CacheStateMachine,
    n_pages: usize,
    lineage: &str,
    stride: usize,
    page_size: u64,
    snap_size: u64,
    allow_reject: bool,
) -> Vec<BlockKey> {
    let mut hashes = Vec::new();
    let mut parent: Option<BlockKey> = None;
    for i in 0..n_pages {
        let h = chain_key(lineage, i);
        c.put_page(h, parent, i as u32, lineage).unwrap();
        c.pin_page(h);
        if !c.spill_page(h, page_size) && !allow_reject {
            panic!("spill rejected at {lineage}:{i}");
        }
        hashes.push(h);
        parent = Some(h);
        if (i + 1) % stride == 0 {
            let (status, err) =
                c.put_snap(h, h, i as u32, lineage, snap_size, SnapTier::Reply);
            if !matches!(status, PutStatus::Durable | PutStatus::Duplicate) && !allow_reject {
                panic!("put_snap rejected {lineage}:{i}: {status:?} {err:?}");
            }
            for old in &hashes[..hashes.len() - 1] {
                c.unpin_page(*old);
            }
        }
    }
    for h in &hashes {
        c.unpin_page(*h);
    }
    c.gc_orphans_now(DropReason::Explicit).unwrap();
    hashes
}

#[test]
fn rewrite_deep_restore_under_cap_pressure() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 9200);
    let pages = build_chain(&mut c, 3106, "A", 256, 2, 99, false);
    let _cold = build_chain(&mut c, 1200, "cold", 256, 2, 99, true);
    c.advance_tick(1000);
    let t = c.bump_tick();
    for h in pages.iter().take(16) {
        c.touch_page(*h, t);
    }
    let res = c.restore(&pages);
    assert_eq!(res.final_reason, "ok", "{res:?}");
    assert!(
        res.effective_tokens >= 393_216,
        "expected deepest retained checkpoint 393216, got {} report {res:?}",
        res.effective_tokens
    );
    assert_eq!(res.selected, Some(pages[3071]));
    c.check_invariants().unwrap();
    let used = c.used_bytes();

    // Extreme cap pressure: chain larger than cap; invariants hold and
    // restore never uses a dangling snapshot or reports ok with no source.
    let dir2 = tempfile::tempdir().unwrap();
    let mut c2 = open_cache(dir2.path(), 3000);
    let hot = build_chain(&mut c2, 3106, "hot", 256, 2, 99, true);
    c2.advance_tick(10_000);
    let res2 = c2.restore(&hot);
    assert!(res2.effective_tokens > 0, "{res2:?}");
    assert_eq!(res2.effective_tokens % PAGE_TOKENS, 0);
    c2.check_invariants().unwrap();
    for round in 0..3 {
        let _ = build_chain(&mut c2, 800, &format!("c{round}"), 256, 2, 99, true);
        let r = c2.restore(&hot);
        assert!(r.effective_tokens > 0, "{r:?}");
        c2.check_invariants().unwrap();
    }
    let final_r = c2.restore(&hot);
    assert_eq!(final_r.final_reason, "ok", "{final_r:?}");
    let _ = used;
}

#[test]
fn rewrite_snapshot_bound_and_lease_dependency() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 5000);
    let pages = build_chain(&mut c, 1000, "L", 64, 2, 99, false);
    let snaps: Vec<_> = c
        .snaps
        .values()
        .filter(|s| s.lineage == "L")
        .map(|s| s.key)
        .collect();
    assert!(
        snaps.len() <= c.config().max_snaps_per_lineage,
        "snapshot bound violated: {}",
        snaps.len()
    );
    c.check_invariants().unwrap();
    let res = c.restore(&pages);
    assert!(res.selected.is_some(), "{res:?}");
    let chosen = res.selected.unwrap();
    let snap = c.snapped(chosen).unwrap().clone();
    let chain = c.chain_of(snap.anchor_page).unwrap();
    let victim_page = *chain.last().unwrap();
    // Lease pins snapshot + every closure page across tiers.
    let lease_id = c.lease_snapshot(chosen).unwrap().expect("lease");
    assert!(!c
        .evict_asset(RecordKey::page(victim_page), DropReason::Explicit)
        .unwrap());
    // Concurrent write pressure cannot evict leased closure pages.
    let new_page = chain_key("new", 0);
    c.put_page(new_page, None, 0, "new").unwrap();
    c.pin_page(new_page);
    let ok = c.spill_page(new_page, 2);
    let _ = ok;
    assert!(c.has_disk_slot(RecordKey::page(victim_page)));
    assert!(c.release_lease(lease_id));
    c.unpin_page(new_page);
    let _ = c.gc_orphans_now(DropReason::Explicit);
    c.check_invariants().unwrap();
}

#[test]
fn rewrite_restore_reports_exact_missing_dependency_and_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 4000);
    let pages = build_chain(&mut c, 600, "X", 64, 2, 99, false);
    let res = c.restore(&pages);
    let chosen = res.selected.expect("selected");
    let chosen_idx = c.snapped(chosen).unwrap().block_idx;
    let chain = c.chain_of(c.snapped(chosen).unwrap().anchor_page).unwrap();
    let victim = chain[100];
    // Simulate external corruption/removal of one ancestor payload file.
    let path = c.payload_path(RecordKind::Page, victim);
    std::fs::remove_file(&path).unwrap();
    let bad = c.restore(&pages);
    assert!(bad.truncated, "{bad:?}");
    assert!(bad.selected.is_some(), "{bad:?}");
    assert_eq!(bad.missing_asset, Some(RecordKey::page(victim)), "{bad:?}");
    let bad_tokens = bad.effective_tokens;
    assert!(bad_tokens > 0);
    assert!(bad_tokens < (chosen_idx as usize + 1) * PAGE_TOKENS);
    assert!(bad
        .fallback_chain
        .iter()
        .any(|f| f.missing_asset == Some(RecordKey::page(victim)) && !f.accepted));
    c.check_invariants().unwrap();
}

#[test]
fn rewrite_delete_retry_accounting_is_derived() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 100);
    let p0 = chain_key("d", 0);
    c.put_page(p0, None, 0, "L").unwrap();
    c.pin_page(p0);
    assert!(c.spill_page(p0, 2));
    c.unpin_page(p0);
    // Evict: DB row deleted, pending jobs never double-counted.
    c.evict_asset(RecordKey::page(p0), DropReason::Explicit).unwrap();
    assert_eq!(c.pending_jobs(), 0);
    assert_eq!(c.used_bytes(), 0);
    // A reservation is exactly one pending job; failure clears it once.
    let p1 = chain_key("d", 1);
    c.put_page(p1, None, 0, "L").unwrap();
    let key = RecordKey::page(p1);
    let outcome = c.reserve_write(key, 2).unwrap();
    let gen = match outcome {
        ReserveOutcome::Reserved { generation } => generation,
        other => panic!("expected reserved: {other:?}"),
    };
    assert_eq!(c.pending_jobs(), 1);
    assert_eq!(c.reserved_bytes(), 2);
    assert_eq!(c.used_bytes(), 2);
    assert!(!c.complete_write(key, gen, false).unwrap());
    assert_eq!(c.pending_jobs(), 0);
    assert_eq!(c.used_bytes(), 0);
    assert_eq!(c.reserved_bytes(), 0);
    // Retry without reservation is rejected (no old-gen mutation).
    assert!(!c.complete_write(key, gen, true).unwrap());
    c.check_invariants().unwrap();
}

#[test]
fn rewrite_crash_recovery_rejects_orphan_snapshot_chain() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 100);
    let p0 = chain_key("o", 0);
    let p1 = chain_key("o", 1);
    c.put_page(p0, None, 0, "L").unwrap();
    c.put_page(p1, Some(p0), 1, "L").unwrap();
    c.pin_page(p0);
    c.pin_page(p1);
    assert!(c.spill_page(p0, 2));
    assert!(c.spill_page(p1, 2));
    let (st, err) = c.put_snap(p1, p1, 1, "L", 9, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "err={err:?}");
    c.unpin_page(p0);
    c.unpin_page(p1);
    // Drop the anchor page file to simulate a torn/lost file before restart.
    let p1_path = c.payload_path(RecordKind::Page, p1);
    std::fs::remove_file(p1_path).unwrap();
    drop(c);
    let c2 = open_cache(dir.path(), 100);
    let rep = c2.recovery_report();
    assert!(rep.orphan_snaps >= 1, "{rep:?}");
    assert!(c2.snaps.is_empty(), "orphan snapshot survived: {:?}", c2.snaps);
    c2.check_invariants().unwrap();
}

#[test]
fn rewrite_property_randomized_with_crash_restart() {
    // Deterministic LCG/xorshift-free small PRNG for reproducibility without
    // extra dependencies.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }
    let mut rng = Rng(0x00C0_FFEE_1234_5678);
    for trial in 0..12usize {
        let cap = [120u64, 240, 400, 800][trial % 4];
        let dir = tempfile::tempdir().unwrap();
        let mut c = open_cache(dir.path(), cap);
        let mut lineages: Vec<Vec<BlockKey>> = vec![Vec::new(); 4];
        for _step in 0..90usize {
            let lin_i = rng.range(4);
            let lin = format!("L{lin_i}");
            let op = rng.range(100);
            if op < 45 {
                let chain = &mut lineages[lin_i];
                // Retired/GC'd tail nodes are no longer in the tree; an active
                // sequence can only extend a live prefix. Trim dead suffix.
                let mut live_len = 0usize;
                for (i, h) in chain.iter().enumerate() {
                    let Some(n) = c.page(*h) else { break };
                    if n.block_idx as usize != i {
                        break;
                    }
                    live_len = i + 1;
                }
                chain.truncate(live_len);
                let idx = chain.len();
                let h = chain_key(&lin, idx);
                let parent = chain.last().copied();
                c.put_page(h, parent, idx as u32, &lin).unwrap();
                c.bump_tick();
                c.pin_page(h);
                chain.push(h);
                if rng.range(100) < 35 {
                    c.spill_page(h, 2);
                }
                if !chain.is_empty() && rng.range(100) < 25 && idx.is_multiple_of([2usize, 4][rng.range(2)]) {
                    let tier = [SnapTier::Reply, SnapTier::Turn, SnapTier::System][rng.range(3)];
                    let _ = c.put_snap(h, h, idx as u32, &lin, 6, tier);
                }
            } else if op < 65 {
                let chain = &lineages[lin_i];
                if !chain.is_empty() {
                    let h = chain[rng.range(chain.len())];
                    if c.page(h).is_some_and(|n| n.loc.gpu.is_some()) {
                        c.pin_page(h);
                        c.spill_page(h, 2);
                        if rng.range(100) < 30 {
                            c.unpin_page(h);
                            let _ = c.gc_orphans_now(DropReason::Explicit);
                        }
                    }
                }
            } else if op < 70 {
                let chain = &lineages[lin_i];
                for h in chain {
                    if c.page(*h).is_some() {
                        c.unpin_page(*h);
                    }
                }
                let _ = c.gc_orphans_now(DropReason::Explicit);
            } else if op < 85 {
                let chain = &lineages[lin_i];
                if !chain.is_empty() {
                    let res = c.restore(chain);
                    assert!(res.effective_tokens <= chain.len() * PAGE_TOKENS);
                    assert!(
                        matches!(
                            res.final_reason.as_str(),
                            "ok" | "ok_after_fallback"
                                | "no_snap_match"
                                | "snap_missing_dependency"
                        ),
                        "{res:?}"
                    );
                }
            } else if op < 92 {
                // Crash/recover from durable DB + files.
                drop(c);
                c = open_cache(dir.path(), cap);
                let mut by_line: Vec<Vec<BlockKey>> = vec![Vec::new(); 4];
                for node in c.tree.nodes() {
                    if let Some(rest) = node.lineage.strip_prefix('L') {
                        if let Ok(i) = rest.parse::<usize>() {
                            if i < 4 {
                                by_line[i].push(node.key);
                            }
                        }
                    }
                }
                // Rebuild contiguous prompt chain lists from surviving links.
                let mut rebuilt = vec![Vec::new(); 4];
                for (i, mut hashes) in by_line.into_iter().enumerate() {
                    hashes.sort_by_key(|h| c.page(*h).map_or(0, |n| n.block_idx));
                    let mut cont: Vec<BlockKey> = Vec::new();
                    for h in hashes {
                        let Some(n) = c.page(h) else { continue };
                        if n.block_idx as usize == cont.len()
                            && (n.parent.is_none()
                                || cont.last().copied() == n.parent)
                        {
                            cont.push(h);
                        } else {
                            break;
                        }
                    }
                    rebuilt[i] = cont;
                }
                lineages = rebuilt;
            }
            c.check_invariants().unwrap();
        }
        c.check_invariants().unwrap();
    }
}
