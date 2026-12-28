//! Byte-budgeted LRU cache of SWA/DFlash/HiDraft tail snapshots.
//!
//! Each full Q8_0 SWA + DFlash-2 snapshot is ~93.4 MiB of host RAM:
//! - SWA ring (33 pages * 39 layers * 34,816 B Q8_0): ~42.7 MiB (or ~25.1 MiB Q4_1)
//! - DFlash-2 K ring (5 * 2,592 * 1,024 * 2 B FP16): ~25.3 MiB
//! - DFlash-2 V ring (5 * 2,592 * 1,024 * 2 B FP16): ~25.3 MiB (~50.6 MiB K+V)
//!
//! `SNAP_BUDGET_BYTES` (384 MiB) tracks ONLY `swa_bytes + dflash_k + dflash_v`
//! (holding 4 full Q8_0 SWA+DFlash snapshots inside the 512 MiB RSS soak budget).
//! `hidraft_q8` host Q8 pages are budgeted separately under
//! `MAX_HIDRAFT_SNAP_BYTES` (default 1,024 MiB, override via
//! `GLIMMER_HIDRAFT_SNAP_MIB`) and are evicted strictly by LRU-stripping
//! `hidraft_q8 = None`, never evicting the parent `SwaTailSnap`.
//!
//! Eviction fairness: non-turn snapshots are evicted LRU-first, except that
//! when multiple turn checkpoints exist and only one non-turn snapshot remains
//! (e.g., a shared system prompt or full assistant reply), a stale turn
//! checkpoint (`turn.last_tick < non_turn.last_tick`) is evicted first so it
//! cannot permanently starve fresher non-turn snapshots.

use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Minimum aligned prefix length that earns an SWA/DFlash tail snapshot.
/// Single source of truth: prefill turn checkpoints, the shared-`< |eot|>`
/// boundary, packed-prefill finishes and `finish_seq` all key off this.
pub const SNAP_MIN_TOKENS: usize = 512;

/// Host-RAM budget for all SWA/DFlash tail snapshots combined (excludes `hidraft_q8`).
pub const SNAP_BUDGET_BYTES: usize = 384 * 1024 * 1024; // 384 MiB

/// Default cap on cached HiDraft host snapshots (separate from `SNAP_BUDGET_BYTES`;
/// HiDraft pages are stripped LRU-first when this is exceeded). Overridable via
/// `GLIMMER_HIDRAFT_SNAP_MIB`.
pub const MAX_HIDRAFT_SNAP_BYTES: usize = 1024 * 1024 * 1024; // 1 GiB

/// Resolve the active HiDraft snapshot host-RAM budget in bytes, honoring
/// `GLIMMER_HIDRAFT_SNAP_MIB` when set to a valid positive integer.
pub fn hidraft_snap_budget_bytes() -> usize {
    match std::env::var("GLIMMER_HIDRAFT_SNAP_MIB") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(mib) if mib > 0 => mib.saturating_mul(1024 * 1024),
            _ => {
                tracing::warn!(
                    "ignoring invalid GLIMMER_HIDRAFT_SNAP_MIB={:?}; using default {} MiB",
                    raw,
                    MAX_HIDRAFT_SNAP_BYTES / (1024 * 1024)
                );
                MAX_HIDRAFT_SNAP_BYTES
            }
        },
        Err(_) => MAX_HIDRAFT_SNAP_BYTES,
    }
}

pub struct SwaTailSnap {
    pub hash: u64,
    pub swa_bytes: Vec<u8>, // ~42.7 MiB Q8_0 / ~25.1 MiB Q4_1 host RAM (0 WDDM Shared GPU bloat)
    pub dflash_k: Option<Vec<u8>>, // ~25.3 MiB host RAM (5 * 2592 * 1024 * 2 B FP16)
    pub dflash_v: Option<Vec<u8>>, // ~25.3 MiB host RAM (5 * 2592 * 1024 * 2 B FP16)
    pub hidraft_q8: Option<Arc<Vec<u8>>>, // Zero-copy Arc Q8_G32 HiDraft pages (separate budget)
    pub last_tick: u64,
    /// Saved at a pre-`< |eot|>` turn checkpoint rather than at a full
    /// prompt / generation header: prioritized over older/redundant non-turn snapshots.
    pub turn_ckpt: bool,
}

impl SwaTailSnap {
    /// Host bytes for SWA + DFlash K/V rings only (excludes `hidraft_q8`).
    pub fn swa_dflash_bytes(&self) -> usize {
        self.swa_bytes.len()
            + self.dflash_k.as_ref().map_or(0, Vec::len)
            + self.dflash_v.as_ref().map_or(0, Vec::len)
    }

    /// Host bytes for cached HiDraft Q8 pages only.
    pub fn hidraft_bytes(&self) -> usize {
        self.hidraft_q8.as_ref().map_or(0, |v| v.len())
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
    hidraft_budget_bytes: usize,
    pub snap_evictions: u64,
    pub hidraft_strips: u64,
}

impl SnapCache {
    #[cfg(test)]
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: FxHashMap::default(),
            budget_bytes,
            hidraft_budget_bytes: MAX_HIDRAFT_SNAP_BYTES,
            snap_evictions: 0,
            hidraft_strips: 0,
        }
    }

    pub fn with_default_budget() -> Self {
        Self {
            entries: FxHashMap::default(),
            budget_bytes: SNAP_BUDGET_BYTES,
            hidraft_budget_bytes: hidraft_snap_budget_bytes(),
            snap_evictions: 0,
            hidraft_strips: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn hidraft_budget_bytes(&self) -> usize {
        self.hidraft_budget_bytes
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

    pub fn swa_dflash_total_bytes(&self) -> usize {
        self.entries.values().map(SwaTailSnap::swa_dflash_bytes).sum()
    }

    pub fn hidraft_total_bytes(&self) -> usize {
        self.entries.values().map(SwaTailSnap::hidraft_bytes).sum()
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.swa_dflash_total_bytes()
    }

    /// Insert a snapshot, then evict while `swa_dflash_total_bytes()` exceeds
    /// `budget_bytes`. A lone oversized snapshot is kept: evicting it would
    /// leave nothing to restore.
    pub fn insert(&mut self, snap: SwaTailSnap) {
        self.entries.insert(snap.hash, snap);
        self.evict_to_budget();
    }

    pub fn evict_to_budget(&mut self) {
        while self.entries.len() > 1 && self.swa_dflash_total_bytes() > self.budget_bytes {
            let mut non_turn_count = 0usize;
            let mut turn_count = 0usize;
            let mut oldest_non_turn: Option<(u64, u64)> = None; // (last_tick, hash)
            let mut oldest_turn: Option<(u64, u64)> = None;
            for s in self.entries.values() {
                if s.turn_ckpt {
                    turn_count += 1;
                    if oldest_turn.is_none_or(|(t, _)| s.last_tick < t) {
                        oldest_turn = Some((s.last_tick, s.hash));
                    }
                } else {
                    non_turn_count += 1;
                    if oldest_non_turn.is_none_or(|(t, _)| s.last_tick < t) {
                        oldest_non_turn = Some((s.last_tick, s.hash));
                    }
                }
            }
            // Prefer evicting non-turn snapshots LRU-first while keeping up to 1
            // non-turn snapshot alive if it is fresher than the oldest of multiple
            // turn checkpoints (prevents stale turn_ckpt entries starving fresh
            // system-prompt / assistant-reply snapshots).
            let victim = if non_turn_count > 1 {
                oldest_non_turn.map(|(_, h)| h)
            } else if let (Some((nt_tick, _)), Some((t_tick, t_hash))) = (oldest_non_turn, oldest_turn) {
                if turn_count > 1 && nt_tick > t_tick {
                    Some(t_hash)
                } else {
                    oldest_non_turn.map(|(_, h)| h)
                }
            } else {
                oldest_non_turn.or(oldest_turn).map(|(_, h)| h)
            };
            match victim {
                Some(h) => {
                    if self.entries.remove(&h).is_some() {
                        self.snap_evictions += 1;
                    }
                }
                None => break,
            }
        }
    }

    /// Upgrade an existing snapshot's missing DFlash halves in place,
    /// preserving SWA/HiDraft bytes and the `turn_ckpt` protection flag,
    /// then enforce the SWA/DFlash byte budget if new DFlash bytes were added.
    pub fn upgrade_dflash(&mut self, hash: u64, k: Vec<u8>, v: Vec<u8>) -> bool {
        let changed = match self.entries.get_mut(&hash) {
            Some(snap) => snap.upgrade_dflash(k, v),
            None => false,
        };
        if changed {
            self.evict_to_budget();
        }
        changed
    }

    /// Strip `hidraft_q8` from the LRU snapshots (oldest `last_tick`
    /// first) until `hidraft_total_bytes() + incoming <= cap`, never
    /// evicting the parent `SwaTailSnap`.
    pub fn make_room_for_hidraft(&mut self, incoming: usize, cap: usize) {
        while self.hidraft_total_bytes().saturating_add(incoming) > cap {
            let victim = self
                .entries
                .values()
                .filter(|s| s.hidraft_q8.is_some())
                .min_by_key(|s| s.last_tick)
                .map(|s| s.hash);
            match victim {
                Some(h) => {
                    if let Some(snap) = self.entries.get_mut(&h) {
                        if snap.hidraft_q8.take().is_some() {
                            self.hidraft_strips += 1;
                        }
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

    fn snap(hash: u64, bytes: usize, tick: u64, turn_ckpt: bool) -> SwaTailSnap {
        SwaTailSnap {
            hash,
            swa_bytes: vec![0u8; bytes],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: tick,
            turn_ckpt,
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
        assert_eq!(cache.hidraft_strips, 1);
        assert_eq!(cache.snap_evictions, 0);
        // HiDraft bytes do not count toward SWA/DFlash budget.
        assert_eq!(cache.swa_dflash_total_bytes(), 0);
        assert_eq!(cache.hidraft_total_bytes(), 50);
    }

    #[test]
    fn hidraft_never_evicts_parent_swa_snap() {
        let mut cache = SnapCache::new(100);
        let mut s1 = snap(1, 50, 1, true);
        s1.hidraft_q8 = Some(Arc::new(vec![0u8; 500]));
        let mut s2 = snap(2, 50, 2, true);
        s2.hidraft_q8 = Some(Arc::new(vec![0u8; 500]));
        cache.insert(s1);
        cache.insert(s2);
        assert!(cache.contains_key(&1) && cache.contains_key(&2));
        assert_eq!(cache.swa_dflash_total_bytes(), 100);
        assert_eq!(cache.hidraft_total_bytes(), 1000);
        assert_eq!(cache.snap_evictions, 0);
    }

    #[test]
    fn stale_turn_ckpts_do_not_starve_fresh_non_turn() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, true));
        cache.insert(snap(2, 40, 2, true));
        cache.insert(snap(3, 40, 3, false)); // fresher non-turn evicts oldest turn ckpt
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&2) && cache.contains_key(&3));
        assert_eq!(cache.snap_evictions, 1);
    }
}
