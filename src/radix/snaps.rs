//! Byte-budgeted LRU cache of SWA/DFlash/HiDraft tail snapshots.
//!
//! One snapshot is ~94 MiB of host RAM, so a count-only cap let 24 snaps
//! pin ~2.3 GiB. `SnapCache` instead evicts by `last_tick` (LRU) once the
//! summed snapshot bytes pass `SNAP_BUDGET_BYTES` (384 MiB, holding 4 full
//! SWA+DFlash turn checkpoints while keeping RSS growth inside the 512 MiB
//! production soak budget; `GLIMMER_SNAPSHOT_CACHE_MIB` changes it). HiDraft pages
//! go before any snapshot. Snapshots marked `keep` (turn checkpoints and ends of
//! system prompts) are evicted only after all others, so redundant full-prompt
//! snapshots never displace them.

use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Minimum aligned prefix length that earns an SWA/DFlash tail snapshot.
/// Single source of truth: prefill turn checkpoints, the shared-`< |eot|>`
/// boundary, packed-prefill finishes and `finish_seq` all key off this.
pub const SNAP_MIN_TOKENS: usize = 512;

/// Default host-RAM budget for all SWA/DFlash tail snapshots combined.
pub const SNAP_BUDGET_BYTES: usize = 384 * 1024 * 1024; // 384 MiB

/// Cap on cached HiDraft host snapshots. They also count towards the budget
/// above; either limit strips HiDraft pages LRU-first.
pub const MAX_HIDRAFT_SNAP_BYTES: usize = 2_500 * 1024 * 1024; // 2.5 GiB

pub struct SwaTailSnap {
    pub hash: u64,
    pub swa_bytes: Vec<u8>, // ~42.7 MiB host RAM (0 WDDM Shared GPU bloat!)
    pub dflash_k: Option<Vec<u8>>, // ~6.3 MiB host RAM per side
    pub dflash_v: Option<Vec<u8>>, // ~6.3 MiB host RAM per side
    pub hidraft_q8: Option<Arc<Vec<u8>>>, // Zero-copy Arc Q8_G32 HiDraft pages
    pub last_tick: u64,
    /// Saved at a pre-`< |eot|>` turn checkpoint or at the end of a system
    /// prompt rather than at a full prompt / generation header: evicted last.
    pub keep: bool,
}

impl SwaTailSnap {
    /// Host bytes charged against the budget.
    pub fn byte_len(&self) -> usize {
        self.swa_bytes.len()
            + self.dflash_k.as_ref().map_or(0, Vec::len)
            + self.dflash_v.as_ref().map_or(0, Vec::len)
            + self.hidraft_q8.as_ref().map_or(0, |v| v.len())
    }

    /// True when a drafter was not seeded for this snapshot, so a later
    /// pass with DFlash taps available can fill the missing ring halves.
    pub fn needs_dflash_upgrade(&self, has_drafter: bool) -> bool {
        has_drafter && (self.dflash_k.is_none() || self.dflash_v.is_none())
    }

    /// Fill only the missing DFlash halves, preserving any bytes already
    /// captured (first capture wins for a half that is already present).
    /// Returns true when at least one half was upgraded.
    pub fn upgrade_dflash(&mut self, k: Vec<u8>, v: Vec<u8>) -> bool {
        let mut changed = false;
        if self.dflash_k.is_none() {
            self.dflash_k = Some(k);
            changed = true;
        }
        if self.dflash_v.is_none() {
            self.dflash_v = Some(v);
            changed = true;
        }
        changed
    }
}

/// LRU-by-`last_tick`, byte-budgeted store of `SwaTailSnap`s.
pub struct SnapCache {
    entries: FxHashMap<u64, SwaTailSnap>,
    budget_bytes: usize,
}

impl SnapCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self { entries: FxHashMap::default(), budget_bytes }
    }

    /// Budget from `GLIMMER_SNAPSHOT_CACHE_MIB`, or `SNAP_BUDGET_BYTES` when it is unset.
    pub fn with_configured_budget() -> Self {
        let mib = std::env::var("GLIMMER_SNAPSHOT_CACHE_MIB").ok().and_then(|v| v.trim().parse::<usize>().ok());
        Self::new(mib.map_or(SNAP_BUDGET_BYTES, |m| m << 20))
    }

    pub fn contains_key(&self, hash: &u64) -> bool {
        self.entries.contains_key(hash)
    }

    pub fn get_mut(&mut self, hash: &u64) -> Option<&mut SwaTailSnap> {
        self.entries.get_mut(hash)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut SwaTailSnap> {
        self.entries.values_mut()
    }

    pub fn remove(&mut self, hash: &u64) -> Option<SwaTailSnap> {
        self.entries.remove(hash)
    }

    pub fn total_bytes(&self) -> usize {
        self.entries.values().map(SwaTailSnap::byte_len).sum()
    }

    fn hidraft_bytes(&self) -> usize {
        self.entries.values().filter_map(|s| s.hidraft_q8.as_ref().map(|v| v.len())).sum()
    }

    /// Insert a snapshot, then make room while over budget (see `evict_to_budget`).
    /// A lone oversized snapshot is kept: evicting it would leave nothing to restore.
    pub fn insert(&mut self, snap: SwaTailSnap) {
        self.entries.insert(snap.hash, snap);
        self.evict_to_budget();
    }

    /// Drop HiDraft pages first and whole snapshots only when none are left, both
    /// LRU-first and those without `keep` before the kept ones. HiDraft takes ~10.6 KiB
    /// per token, so at 32K tokens it is several times the rest of the snapshot, and
    /// without it the prefix is still restored: only the drafter loses its far pages.
    pub fn evict_to_budget(&mut self) {
        while self.entries.len() > 1 && self.total_bytes() > self.budget_bytes {
            if let Some(s) = self.entries.values_mut().filter(|s| s.hidraft_q8.is_some()).min_by_key(|s| (s.keep, s.last_tick)) {
                s.hidraft_q8 = None;
                continue;
            }
            match self.entries.values().min_by_key(|s| (s.keep, s.last_tick)).map(|s| s.hash) {
                Some(h) => {
                    self.entries.remove(&h);
                }
                None => break,
            }
        }
    }

    /// Upgrade an existing snapshot's missing DFlash halves in place,
    /// preserving SWA/HiDraft bytes and the `keep` flag.
    pub fn upgrade_dflash(&mut self, hash: u64, k: Vec<u8>, v: Vec<u8>) -> bool {
        match self.entries.get_mut(&hash) {
            Some(snap) => snap.upgrade_dflash(k, v),
            None => false,
        }
    }

    /// Strip `hidraft_q8` from the LRU snapshots (oldest `last_tick`
    /// first) until `hidraft_bytes() + incoming <= cap`, mirroring the
    /// previous per-snapshot HiDraft budget behaviour.
    pub fn make_room_for_hidraft(&mut self, incoming: usize, cap: usize) {
        while self.hidraft_bytes() + incoming > cap {
            let victim = self
                .entries
                .values()
                .filter(|s| s.hidraft_q8.is_some())
                .min_by_key(|s| s.last_tick)
                .map(|s| s.hash);
            match victim {
                Some(h) => {
                    if let Some(snap) = self.entries.get_mut(&h) {
                        snap.hidraft_q8 = None;
                    }
                }
                None => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(hash: u64, bytes: usize, tick: u64, keep: bool) -> SwaTailSnap {
        SwaTailSnap {
            hash,
            swa_bytes: vec![0u8; bytes],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: tick,
            keep,
        }
    }

    #[test]
    fn snap_cache_evicts_lru_by_bytes_not_count() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, false));
        cache.insert(snap(2, 40, 2, false));
        cache.insert(snap(3, 40, 3, false)); // 120 > 100 -> evict tick 1
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&2) && cache.contains_key(&3));
        assert_eq!(cache.total_bytes(), 80);
        assert!(cache.total_bytes() <= 100);
    }

    #[test]
    fn snap_cache_never_evicts_turn_ckpt_before_non_turn() {
        // Turn checkpoint is the oldest entry, yet must survive while any
        // non-turn snapshot is present, however fresh.
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, true)); // turn ckpt, oldest
        cache.insert(snap(2, 40, 2, false));
        cache.insert(snap(3, 40, 3, false)); // over budget: evict 2, keep 1
        assert!(cache.contains_key(&1), "turn ckpt evicted by full-prompt snaps");
        assert!(!cache.contains_key(&2));
        assert!(cache.contains_key(&3));
        // With only turn checkpoints left, LRU turn eviction resumes.
        let mut only_turns = SnapCache::new(100);
        only_turns.insert(snap(1, 60, 1, true));
        only_turns.insert(snap(2, 60, 2, true));
        assert!(!only_turns.contains_key(&1));
        assert!(only_turns.contains_key(&2));
    }

    /// A system prompt that every request restores outlives any number of one-off prompts.
    #[test]
    fn a_reused_kept_snapshot_survives_one_off_prompts() {
        let mut cache = SnapCache::new(200);
        cache.insert(snap(1, 40, 1, true)); // the shared system prompt
        for i in 1..50u64 {
            cache.insert(snap(100 + i, 40, i * 3, true)); // turn checkpoint of a one-off prompt
            cache.insert(snap(200 + i, 40, i * 3 + 1, false));
            assert!(cache.contains_key(&1), "round {i}");
            cache.get_mut(&1).unwrap().last_tick = i * 3 + 2; // restored by the next request
        }
        assert!(cache.total_bytes() <= 200);
    }

    fn with_hidraft(mut s: SwaTailSnap, bytes: usize) -> SwaTailSnap {
        s.hidraft_q8 = Some(Arc::new(vec![0u8; bytes]));
        s
    }

    /// 12 conversations of 32K tokens, each with the end of its system prompt and a turn
    /// checkpoint, in MiB: 24 x 76 fit into 2048, the 12 x 342 of HiDraft do not.
    #[test]
    fn hidraft_goes_before_any_snapshot() {
        let mut cache = SnapCache::new(2048);
        for i in 0..12u64 {
            cache.insert(snap(100 + i, 76, 2 * i, true));
            cache.insert(with_hidraft(snap(200 + i, 76, 2 * i + 1, true), 342));
            assert!(cache.total_bytes() <= 2048);
        }
        for i in 0..12u64 {
            assert!(cache.contains_key(&(100 + i)) && cache.contains_key(&(200 + i)), "conversation {i}");
        }
        assert!(cache.get_mut(&200).unwrap().hidraft_q8.is_none(), "oldest HiDraft pages go first");
    }

    /// A new long conversation does not push out the system prompt of another one.
    #[test]
    fn a_long_conversation_leaves_the_system_prompt_cached() {
        let mut cache = SnapCache::new(384);
        cache.insert(snap(1, 94, 1, true));
        cache.insert(with_hidraft(snap(2, 94, 2, true), 1360));
        assert!(cache.contains_key(&1) && cache.contains_key(&2));
        assert_eq!(cache.total_bytes(), 188);
    }

    #[test]
    fn hidraft_is_stripped_lru_first_and_from_kept_snapshots_last() {
        let mut cache = SnapCache::new(230);
        cache.insert(with_hidraft(snap(1, 10, 1, true), 50));
        cache.insert(with_hidraft(snap(2, 10, 2, false), 50));
        cache.insert(with_hidraft(snap(3, 10, 3, false), 50));
        cache.insert(with_hidraft(snap(4, 10, 4, true), 50)); // 240 > 230
        assert!(cache.get_mut(&2).unwrap().hidraft_q8.is_none());
        for h in [1, 3, 4] {
            assert!(cache.get_mut(&h).unwrap().hidraft_q8.is_some(), "snapshot {h}");
        }
    }

    #[test]
    fn a_lone_oversized_snapshot_keeps_its_hidraft() {
        let mut cache = SnapCache::new(100);
        cache.insert(with_hidraft(snap(1, 40, 1, true), 500));
        assert!(cache.get_mut(&1).unwrap().hidraft_q8.is_some());
    }

    #[test]
    fn snap_cache_default_budget_is_384_mib() {
        assert_eq!(SNAP_BUDGET_BYTES, 384 * 1024 * 1024);
        assert_eq!(SNAP_MIN_TOKENS, 512);
    }

    #[test]
    fn upgrade_dflash_fills_only_missing_halves() {
        let mut s = snap(7, 10, 1, true);
        s.dflash_k = Some(vec![1u8; 4]);
        assert!(s.needs_dflash_upgrade(true));
        assert!(!s.needs_dflash_upgrade(false));
        assert!(s.upgrade_dflash(vec![9u8; 3], vec![2u8; 5]));
        assert_eq!(s.dflash_k.as_ref().unwrap(), &[1u8; 4], "existing half overwritten");
        assert_eq!(s.dflash_v.as_ref().unwrap(), &[2u8; 5]);
        assert!(!s.needs_dflash_upgrade(true));
    }

    #[test]
    fn make_room_for_hidraft_strips_lru_first() {
        let mut cache = SnapCache::new(10_000);
        let mut a = snap(1, 0, 1, false);
        a.hidraft_q8 = Some(Arc::new(vec![0u8; 50]));
        let mut b = snap(2, 0, 2, false);
        b.hidraft_q8 = Some(Arc::new(vec![0u8; 50]));
        cache.insert(a);
        cache.insert(b);
        cache.make_room_for_hidraft(50, MAX_HIDRAFT_SNAP_BYTES.min(100));
        assert!(cache.get_mut(&1).unwrap().hidraft_q8.is_none());
        assert!(cache.get_mut(&2).unwrap().hidraft_q8.is_some());
    }
}
