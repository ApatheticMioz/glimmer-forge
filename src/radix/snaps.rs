//! Byte-budgeted LRU cache of SWA/DFlash/HiDraft tail snapshots.
//!
//! Host-RAM sizes are derived at runtime from tensor lengths (`swa_bytes`,
//! `dflash_k`/`dflash_v` via `restore::dflash_slot_bytes`, and `hidraft_q8`).
//! Do not duplicate derived MiB totals here; read the defining constants:
//! - `SNAP_BUDGET_BYTES` tracks ONLY `swa_bytes + dflash_k + dflash_v`.
//! - `MAX_HIDRAFT_SNAP_BYTES` (overridable via `GLIMMER_HIDRAFT_SNAP_MIB`)
//!   tracks ONLY `hidraft_q8` and evicts strictly by LRU-stripping
//!   `hidraft_q8 = None`, never evicting the parent `SwaTailSnap`.
//!
//! Eviction fairness: non-kept snapshots are evicted LRU-first, except that
//! when multiple kept snapshots (`keep = true`: pre-`<|eot|>` turn checkpoints
//! and ends of system prompts) exist and only one non-kept snapshot remains
//! (e.g., a full assistant reply), a stale kept snapshot
//! (`kept.last_tick < non_kept.last_tick`) is evicted first so it cannot
//! permanently starve fresher non-kept snapshots.

use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Minimum aligned prefix length that earns an SWA/DFlash tail snapshot.
/// Single source of truth: prefill turn checkpoints, the shared-`< |eot|>`
/// boundary, packed-prefill finishes and `finish_seq` all key off this.
pub const SNAP_MIN_TOKENS: usize = 512;

/// Default host-RAM budget for all SWA/DFlash tail snapshots combined (excludes `hidraft_q8`).
/// Overridable via `GLIMMER_SNAPSHOT_CACHE_MIB`.
pub const SNAP_BUDGET_BYTES: usize = 384 * 1024 * 1024; // 384 MiB

/// Parse a positive integer MiB value for `GLIMMER_SNAPSHOT_CACHE_MIB`.
pub fn parse_snap_budget_mib(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    match trimmed.parse::<usize>() {
        Ok(mib) if mib > 0 => Ok(mib.saturating_mul(1024 * 1024)),
        _ => Err(format!(
            "invalid GLIMMER_SNAPSHOT_CACHE_MIB={:?}: expected a positive integer (MiB)",
            raw
        )),
    }
}

/// Resolve the active SWA/DFlash snapshot host-RAM budget in bytes, honoring
/// `GLIMMER_SNAPSHOT_CACHE_MIB` when set and failing loudly on invalid values.
pub fn resolve_snap_budget_bytes() -> Result<usize, String> {
    match std::env::var("GLIMMER_SNAPSHOT_CACHE_MIB") {
        Ok(raw) => parse_snap_budget_mib(&raw),
        Err(std::env::VarError::NotPresent) => Ok(SNAP_BUDGET_BYTES),
        Err(e) => Err(format!("failed to read GLIMMER_SNAPSHOT_CACHE_MIB: {}", e)),
    }
}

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
    /// Saved at a pre-`<|eot|>` turn checkpoint or at the end of a system
    /// prompt rather than at a full prompt / generation header: prioritized
    /// over older/redundant non-kept snapshots.
    pub keep: bool,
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

    /// Budget from `GLIMMER_SNAPSHOT_CACHE_MIB` (default `SNAP_BUDGET_BYTES`),
    /// failing loudly on invalid values.
    pub fn with_configured_budget() -> Self {
        let budget_bytes = resolve_snap_budget_bytes()
            .unwrap_or_else(|msg| panic!("{}", msg));
        Self {
            entries: FxHashMap::default(),
            budget_bytes,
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
            let mut non_kept_count = 0usize;
            let mut kept_count = 0usize;
            let mut oldest_non_kept: Option<(u64, u64)> = None; // (last_tick, hash)
            let mut oldest_kept: Option<(u64, u64)> = None;
            for s in self.entries.values() {
                if s.keep {
                    kept_count += 1;
                    if oldest_kept.is_none_or(|(t, _)| s.last_tick < t) {
                        oldest_kept = Some((s.last_tick, s.hash));
                    }
                } else {
                    non_kept_count += 1;
                    if oldest_non_kept.is_none_or(|(t, _)| s.last_tick < t) {
                        oldest_non_kept = Some((s.last_tick, s.hash));
                    }
                }
            }
            // Prefer evicting non-kept snapshots LRU-first while keeping up to 1
            // non-kept snapshot alive if it is fresher than the oldest of multiple
            // kept snapshots (prevents stale kept entries starving fresh replies).
            let victim = if non_kept_count > 1 {
                oldest_non_kept.map(|(_, h)| h)
            } else if let (Some((nk_tick, _)), Some((k_tick, k_hash))) = (oldest_non_kept, oldest_kept) {
                if kept_count > 1 && nk_tick > k_tick {
                    Some(k_hash)
                } else {
                    oldest_non_kept.map(|(_, h)| h)
                }
            } else {
                oldest_non_kept.or(oldest_kept).map(|(_, h)| h)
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
    /// preserving SWA/HiDraft bytes and the `keep` protection flag,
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
    fn snap_cache_never_evicts_kept_before_non_kept() {
        // Kept snapshot is the oldest entry, yet must survive while any
        // non-kept snapshot is present, however fresh.
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, true)); // kept, oldest
        cache.insert(snap(2, 40, 2, false));
        cache.insert(snap(3, 40, 3, false)); // over budget: evict 2, keep 1
        assert!(cache.contains_key(&1), "kept snapshot evicted by full-prompt snaps");
        assert!(!cache.contains_key(&2));
        assert!(cache.contains_key(&3));
        // With only kept snapshots left, LRU eviction resumes.
        let mut only_kept = SnapCache::new(100);
        only_kept.insert(snap(1, 60, 1, true));
        only_kept.insert(snap(2, 60, 2, true));
        assert!(!only_kept.contains_key(&1));
        assert!(only_kept.contains_key(&2));
    }

    #[test]
    fn a_reused_kept_snapshot_survives_one_off_prompts() {
        let mut cache = SnapCache::new(200);
        cache.insert(snap(1, 40, 1, true)); // shared system prompt
        for i in 1..50u64 {
            cache.insert(snap(100 + i, 40, i * 3, true)); // turn checkpoint of a one-off prompt
            cache.insert(snap(200 + i, 40, i * 3 + 1, false));
            assert!(cache.contains_key(&1), "round {i}");
            cache.get_mut(&1).unwrap().last_tick = i * 3 + 2; // restored by next request
        }
        assert!(cache.total_bytes() <= 200);
    }

    #[test]
    fn parse_snap_budget_mib_validates_strictly() {
        assert_eq!(parse_snap_budget_mib("512"), Ok(512 * 1024 * 1024));
        assert_eq!(parse_snap_budget_mib(" 2048 "), Ok(2048 * 1024 * 1024));
        assert!(parse_snap_budget_mib("0").is_err());
        assert!(parse_snap_budget_mib("-16").is_err());
        assert!(parse_snap_budget_mib("abc").is_err());
        assert!(parse_snap_budget_mib("").is_err());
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
