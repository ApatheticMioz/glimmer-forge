//! Counterexamples ported from the attack report / Python model:
//! the old writer eviction order truncates the 397k scaled chain to exactly
//! 131072 tokens, deletions corrupt pending_jobs, and the rewrite retains the
//! deepest complete checkpoint with exact restore attribution.

use super::super::keys::{BlockKey, PAGE_TOKENS};
use super::super::records::*;
use super::model_tests::{build_chain, chain_key, open_cache};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
struct OldRec {
    block_idx: u32,
    size: u64,
    mtime: u64,
    insert_seq: u64,
}

/// Faithful port of `CurrentDiskPolicy` (disk_tier.rs `evict_one` ordering:
/// block_idx DESC, snapshot before page at equal depth, mtime/seq ASC, no
/// dependency edges).
struct OldPolicy {
    cap: u64,
    entries: BTreeMap<(&'static str, BlockKey), OldRec>,
    used: u64,
    order: u64,
    evictions: [u64; 2],
}

impl OldPolicy {
    fn new(cap: u64) -> Self {
        Self {
            cap,
            entries: BTreeMap::new(),
            used: 0,
            order: 0,
            evictions: [0; 2],
        }
    }

    fn evict_one(&mut self, exclude: Option<(&'static str, BlockKey)>) -> bool {
        type EvictScore = (u32, u8, u64, u64, BlockKey);
        let mut best: Option<(EvictScore, (&'static str, BlockKey))> = None;
        for (k, v) in &self.entries {
            if Some(*k) == exclude {
                continue;
            }
            let kind_rank = if k.0 == "snap" { 0u8 } else { 1u8 };
            let score = (
                u32::MAX - v.block_idx,
                kind_rank,
                v.mtime,
                v.insert_seq,
                k.1,
            );
            if best.as_ref().is_none_or(|(b, _)| score < *b) {
                best = Some((score, *k));
            }
        }
        let Some((_, k)) = best else {
            return false;
        };
        if let Some(v) = self.entries.remove(&k) {
            self.used -= v.size;
            self.evictions[if k.0 == "snap" { 1 } else { 0 }] += 1;
            return true;
        }
        false
    }

    fn write(&mut self, kind: &'static str, h: BlockKey, block_idx: u32, size: u64) {
        let key = (kind, h);
        let old = self.entries.get(&key).map_or(0, |r| r.size);
        let net = size as i64 - old as i64;
        while (self.used as i64) + net > self.cap as i64 {
            if !self.evict_one(Some(key)) {
                break;
            }
        }
        if (self.used as i64) + net > self.cap as i64 {
            return;
        }
        self.order += 1;
        self.entries.insert(
            key,
            OldRec {
                block_idx,
                size,
                mtime: self.order,
                insert_seq: self.order,
            },
        );
        self.used = ((self.used as i64) + net) as u64;
    }

    fn restore(&self, chain: &[BlockKey]) -> (usize, Option<BlockKey>) {
        let present: BTreeSet<BlockKey> = self
            .entries
            .keys()
            .filter(|k| k.0 == "page")
            .map(|k| k.1)
            .collect();
        let mut best = (0usize, None);
        for (kind, h) in self.entries.keys() {
            if *kind != "snap" {
                continue;
            }
            let Some(idx) = chain.iter().position(|x| x == h) else {
                continue;
            };
            // Old scan walks from root and stops at first missing page.
            if chain[..=idx].iter().all(|p| present.contains(p)) {
                let matched = (idx + 1) * PAGE_TOKENS;
                if matched > best.0 {
                    best = (matched, Some(*h));
                }
            }
        }
        best
    }
}

#[test]
fn old_policy_truncates_scaled_397k_chain_to_exact_131072() {
    let mut c = OldPolicy::new(3000);
    let pages: Vec<BlockKey> = (0..3106).map(|i| chain_key("A", i)).collect();
    for (i, h) in pages.iter().enumerate() {
        c.write("page", *h, i as u32, 2);
        if (i + 1) % 256 == 0 {
            c.write("snap", *h, i as u32, 99);
        }
    }
    let (matched, snap) = c.restore(&pages);
    assert_eq!(matched, 131_072, "old depth frontier collapse");
    assert_eq!(snap, Some(pages[1023]));
    let mut surviving: Vec<u32> = c
        .entries
        .iter()
        .filter(|(k, _)| k.0 == "snap")
        .map(|(_, v)| v.block_idx)
        .collect();
    surviving.sort_unstable();
    assert_eq!(surviving, vec![255, 511, 767, 1023]);
    assert!(c.evictions[0] > 0 && c.evictions[1] > 0);
}

#[test]
fn rewrite_does_not_collapse_under_snapshot_heavy_cap_pressure() {
    // Same scaled units, new retention: under cap 9200 with cold decoy
    // pressure the deepest complete checkpoint (393,216 tokens) survives and
    // no truncation is reported as "ok" while losing the deep chain.
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 9200);
    let pages = build_chain(&mut c, 3106, "A", 256, 2, 99, false);
    let _cold = build_chain(&mut c, 1200, "cold", 256, 2, 99, true);
    c.advance_tick(1000);
    let t = c.bump_tick();
    for h in pages.iter().take(16) {
        c.touch_page(*h, t);
    }
    let report = c.restore(&pages);
    assert_eq!(report.final_reason, "ok", "{report:?}");
    assert_eq!(report.effective_tokens, 393_216, "{report:?}");
    assert_ne!(report.effective_tokens, 131_072);
    assert!(report.fallback_chain.iter().all(|f| f.accepted || f.failure.is_some()));
    c.check_invariants().unwrap();
}

#[test]
fn restore_attribution_never_cached_evicted_cap_in_flight() {
    // never_cached: no snapshot, no grave.
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 100);
    let p0 = chain_key("nc", 0);
    let report = c.restore(&[p0]);
    assert_eq!(report.final_reason, "no_snap_match");
    assert!(report.selected.is_none());
    assert!(report.fallback_chain.is_empty());

    // evicted_cap: snapshot existed and was evicted under cap reason.
    let dir2 = tempfile::tempdir().unwrap();
    let mut c2 = open_cache(dir2.path(), 100);
    let p = chain_key("ec", 0);
    let snap_key = c2.ns.snap_key(p, 128, SnapTier::Reply as u8);
    c2.put_page(p, None, 0, "L").unwrap();
    c2.pin_page(p);
    assert!(c2.spill_page(p, 2));
    let (st, err) = c2.put_snap(snap_key, p, 0, "L", 4, SnapTier::Reply);
    assert_eq!(st, super::super::publish::PutStatus::Durable, "{err:?}");
    c2.unpin_page(p);
    assert!(c2
        .evict_asset(RecordKey::snap(snap_key), DropReason::EvictedCap)
        .unwrap());
    let _ = c2.gc_orphans_now(DropReason::Explicit);
    // Snapshot key anchor page is in prompt; derived snapshot grave must be
    // attributed as evicted_cap (not generic miss).
    let report = c2.restore(&[p]);
    assert!(report.selected.is_none(), "{report:?}");
    assert!(report.truncated, "{report:?}");
    assert_eq!(report.final_reason, "snap_missing_dependency");
    assert!(report.fallback_chain.iter().any(|f| {
        f.failure == Some(RestoreFailure::EvictedCap)
            || f.drop_reason == Some(DropReason::EvictedCap)
    }), "{report:?}");
    c2.check_invariants().unwrap();

    // in_flight: planned ancestor still has a Writing reservation and no
    // readable GPU/RAM source.
    let dir3 = tempfile::tempdir().unwrap();
    let mut c3 = open_cache(dir3.path(), 100);
    let pi = chain_key("if", 0);
    c3.put_page(pi, None, 0, "L").unwrap();
    c3.pin_page(pi);
    c3.set_gpu_slot(pi, None);
    let gen = match c3.reserve_write(RecordKey::page(pi), 2).unwrap() {
        ReserveOutcome::Reserved { generation } => generation,
        other => panic!("{other:?}"),
    };
    let manual_snap = chain_key("if_snap", 0);
    c3.snaps.insert(
        manual_snap,
        SnapRecord {
            key: manual_snap,
            anchor_page: pi,
            block_idx: 0,
            token_end: 128,
            lineage: "L".into(),
            tier: SnapTier::Reply,
            bytes: 4,
            tail_deps: vec![],
            closure_mask: 0,
            loc: Loc {
                gpu: None,
                ram: true,
                disk: None,
            },
            pins: 0,
            lease: 0,
            touch: 1,
            drop: None,
        },
    );
    let report = c3.restore(&[pi]);
    assert!(report.selected.is_none(), "{report:?}");
    assert!(report
        .fallback_chain
        .iter()
        .any(|f| f.failure == Some(RestoreFailure::InFlight)), "{report:?}");
    // Clean up manual state and verify invariants.
    c3.complete_write(RecordKey::page(pi), gen, false).unwrap();
    c3.snaps.remove(&manual_snap);
    c3.check_invariants().unwrap();
}
