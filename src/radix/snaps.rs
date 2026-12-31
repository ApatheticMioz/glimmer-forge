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
//! Eviction fairness: DFlash halves are stripped before any whole snapshot
//! is evicted, then whole snapshots go in tier order (Reply, TurnCkpt,
//! System last), except that a stale TurnCkpt cannot starve a fresher Reply.

use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Minimum aligned prefix length that earns an SWA/DFlash tail snapshot.
/// Single source of truth: prefill turn checkpoints, the shared-`< |eot|>`
/// boundary, packed-prefill finishes and `finish_seq` all key off this.
pub const SNAP_MIN_TOKENS: usize = 512;

/// Minimum aligned prefix length that earns an SWA/DFlash tail snapshot for
/// a system prompt. Lower than `SNAP_MIN_TOKENS` because system prompts are
/// reused across requests and are protected as `SnapTier::System`.
pub const SNAP_SYSTEM_MIN_TOKENS: usize = 128;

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

static SNAP_BUDGET_OVERRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Set an explicit process-wide SWA/DFlash snapshot budget in bytes (from `--snapshot-cache-mib`).
pub fn set_snap_budget_override_bytes(bytes: usize) {
    let _ = SNAP_BUDGET_OVERRIDE.set(bytes);
}

/// Resolve the active SWA/DFlash snapshot host-RAM budget in bytes, honoring
/// `--snapshot-cache-mib` override, then `GLIMMER_SNAPSHOT_CACHE_MIB`, failing loudly on invalid values.
pub fn resolve_snap_budget_bytes() -> Result<usize, String> {
    if let Some(&bytes) = SNAP_BUDGET_OVERRIDE.get() {
        return Ok(bytes);
    }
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

/// Eviction priority for a tail snapshot: lower tiers are evicted first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SnapTier {
    Reply = 0,
    TurnCkpt = 1,
    System = 2,
}

#[derive(Clone, Debug)]
pub struct SwaTailSnap {
    pub hash: u64,
    pub swa_bytes: Vec<u8>, // ~42.7 MiB Q8_0 / ~25.1 MiB Q4_1 host RAM (0 WDDM Shared GPU bloat)
    pub dflash_k: Option<Vec<u8>>, // ~25.3 MiB host RAM (5 * 2592 * 1024 * 2 B FP16)
    pub dflash_v: Option<Vec<u8>>, // ~25.3 MiB host RAM (5 * 2592 * 1024 * 2 B FP16)
    pub hidraft_q8: Option<Arc<Vec<u8>>>, // Zero-copy Arc Q8_G32 HiDraft pages (separate budget)
    pub last_tick: u64,
    /// Eviction priority: Reply first, then TurnCkpt, then System strictly last.
    pub tier: SnapTier,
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

/// Unwrap a cache `Arc`, cloning only when a warm hit still shares it.
fn unwrap_snap_arc(arc: Arc<SwaTailSnap>) -> SwaTailSnap {
    Arc::try_unwrap(arc).unwrap_or_else(|arc| (*arc).clone())
}

/// LRU-by-`last_tick`, byte-budgeted store of `SwaTailSnap`s. Entries are
/// held as `Arc`s so warm restore hits can share the cached payload with
/// a single refcount bump instead of copying ~93 MiB of SWA/DFlash bytes.
pub struct SnapCache {
    entries: FxHashMap<u64, Arc<SwaTailSnap>>,
    budget_bytes: usize,
    hidraft_budget_bytes: usize,
    pub snap_evictions: u64,
    pub hidraft_strips: u64,
    dflash_strips: u64,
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
            dflash_strips: 0,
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
            dflash_strips: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn hidraft_budget_bytes(&self) -> usize {
        self.hidraft_budget_bytes
    }

    /// Number of snapshots whose DFlash K/V halves were stripped to make
    /// room before any whole snapshot was evicted.
    pub fn dflash_strips(&self) -> u64 {
        self.dflash_strips
    }

    pub fn contains_key(&self, hash: &u64) -> bool {
        self.entries.contains_key(hash)
    }

    pub fn get_mut(&mut self, hash: &u64) -> Option<&mut SwaTailSnap> {
        // `Arc::make_mut` clones only when a warm hit is still holding a
        // shared `Arc`; the unshared cache-owns-it case mutates in place.
        self.entries.get_mut(hash).map(Arc::make_mut)
    }

    /// Shared `Arc` for a cached snapshot, or `None` when absent. Cloning
    /// the `Arc` is a refcount bump only: no payload bytes are copied.
    pub fn get_arc(&mut self, hash: u64) -> Option<Arc<SwaTailSnap>> {
        self.entries.get(&hash).cloned()
    }

    /// Length-checked SWA lookup: returns a clone of `swa_bytes` only
    /// when present and its length equals `expected_swa_len`. A length
    /// mismatch removes the stale entry (so callers do not restore
    /// from a truncated/corrupt payload); a missing key is untouched.
    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn get_checked(&mut self, hash: u64, expected_swa_len: usize) -> Option<Vec<u8>> {
        match self.entries.get(&hash) {
            Some(snap) if snap.swa_bytes.len() == expected_swa_len => {
                Some(snap.swa_bytes.clone())
            }
            Some(_) => {
                self.entries.remove(&hash);
                None
            }
            None => None,
        }
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut SwaTailSnap> {
        self.entries.values_mut().map(Arc::make_mut)
    }

    pub fn remove(&mut self, hash: &u64) -> Option<SwaTailSnap> {
        self.entries.remove(hash).map(unwrap_snap_arc)
    }

    pub fn swa_dflash_total_bytes(&self) -> usize {
        self.entries.values().map(|snap| snap.swa_dflash_bytes()).sum()
    }

    pub fn hidraft_total_bytes(&self) -> usize {
        self.entries.values().map(|snap| snap.hidraft_bytes()).sum()
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.swa_dflash_total_bytes()
    }

    /// Insert a snapshot, then evict while `swa_dflash_total_bytes()` exceeds
    /// `budget_bytes`. A lone oversized snapshot is kept: evicting it would
    /// leave nothing to restore. Returns every whole snapshot evicted by
    /// the budget pass (DFlash-stripped) so the caller — `RadixKvManager` —
    /// can spill their SWA payloads to the disk tier instead of dropping
    /// them silently.
    pub fn insert(&mut self, snap: SwaTailSnap) -> Vec<(u64, SwaTailSnap)> {
        let hash = snap.hash;
        self.entries.insert(hash, Arc::new(snap));
        self.evict_to_budget()
    }

    /// Evict while over budget. Returns the whole snapshots evicted in
    /// phase 2 (phase 1 only strips DFlash halves, entries survive);
    /// callers that can spill must forward these, never drop them.
    pub fn evict_to_budget(&mut self) -> Vec<(u64, SwaTailSnap)> {
        // Phase 1: DFlash-strip-before-evict (LRU): Reply first, then
        // stale TurnCkpt (when >1 TurnCkpt exists), then System older
        // than a sole TurnCkpt (so fresh TurnCkpt keeps DFlash instead of
        // starving on stale System snaps), else any remaining strippable.
        while self.swa_dflash_total_bytes() > self.budget_bytes {
            let strippable = |s: &SwaTailSnap| s.dflash_k.is_some() || s.dflash_v.is_some();
            let lru_in = |tier: SnapTier| {
                self.entries
                    .values()
                    .filter(|s| s.tier == tier && strippable(s))
                    .min_by(|a, b| (a.last_tick, a.hash).cmp(&(b.last_tick, b.hash)))
                    .map(|s| (s.last_tick, s.hash))
            };
            let turn_count = self.entries.values().filter(|s| s.tier == SnapTier::TurnCkpt).count();
            let oldest_turn_all = self
                .entries
                .values()
                .filter(|s| s.tier == SnapTier::TurnCkpt)
                .min_by(|a, b| (a.last_tick, a.hash).cmp(&(b.last_tick, b.hash)))
                .map(|s| (s.last_tick, s.hash));
            let oldest_reply = lru_in(SnapTier::Reply);
            let oldest_turn = lru_in(SnapTier::TurnCkpt);
            let oldest_sys = lru_in(SnapTier::System);
            let victim = if let Some((_, h)) = oldest_reply {
                Some(h)
            } else if turn_count > 1 {
                oldest_turn.or(oldest_sys).map(|(_, h)| h)
            } else if let (Some((turn_tick, _)), Some((sys_tick, sys_hash))) = (oldest_turn_all, oldest_sys) {
                if turn_tick > sys_tick { Some(sys_hash) } else { oldest_turn.map(|(_, h)| h).or(Some(sys_hash)) }
            } else {
                oldest_turn.or(oldest_sys).map(|(_, h)| h)
            };
            match victim {
                Some(h) => {
                    let Some(snap) = self.entries.get_mut(&h).map(Arc::make_mut) else { break; };
                    snap.dflash_k = None;
                    snap.dflash_v = None;
                    self.dflash_strips += 1;
                }
                None => break,
            }
        }
        // Phase 2: whole-entry eviction (still over budget, len > 1):
        // Reply LRU, then TurnCkpt LRU, then System strictly last.
        let mut evicted: Vec<(u64, SwaTailSnap)> = Vec::new();
        while self.entries.len() > 1 && self.swa_dflash_total_bytes() > self.budget_bytes {
            let mut reply_count = 0usize;
            let mut turn_ckpt_count = 0usize;
            let mut system_count = 0usize;
            let mut oldest_reply: Option<(u64, u64)> = None;
            let mut oldest_turn_ckpt: Option<(u64, u64)> = None;
            let mut oldest_system: Option<(u64, u64)> = None;
            for s in self.entries.values() {
                match s.tier {
                    SnapTier::Reply => {
                        reply_count += 1;
                        if oldest_reply.is_none_or(|(t, h)| (s.last_tick, s.hash) < (t, h)) {
                            oldest_reply = Some((s.last_tick, s.hash));
                        }
                    }
                    SnapTier::TurnCkpt => {
                        turn_ckpt_count += 1;
                        if oldest_turn_ckpt.is_none_or(|(t, h)| (s.last_tick, s.hash) < (t, h)) {
                            oldest_turn_ckpt = Some((s.last_tick, s.hash));
                        }
                    }
                    SnapTier::System => {
                        system_count += 1;
                        if oldest_system.is_none_or(|(t, h)| (s.last_tick, s.hash) < (t, h)) {
                            oldest_system = Some((s.last_tick, s.hash));
                        }
                    }
                }
            }
            // Freshness exceptions (symmetric): a sole fresher Reply
            // evicts a stale TurnCkpt (unless multiple older System snaps
            // are crowding the cache, in which case evict the oldest
            // System snap so the active turn keeps its TurnCkpt), and a
            // sole fresher TurnCkpt evicts a stale System snap instead of
            // being starved.
            let victim = if reply_count > 1 {
                oldest_reply.map(|(_, h)| h)
            } else if reply_count == 1 {
                match (oldest_reply, oldest_turn_ckpt, oldest_system) {
                    (Some((reply_tick, _)), Some((turn_tick, _)), Some((sys_tick, sys_hash)))
                        if turn_ckpt_count == 1 && system_count >= 2 && reply_tick > turn_tick && turn_tick > sys_tick =>
                    {
                        Some(sys_hash)
                    }
                    (Some((reply_tick, _)), Some((turn_tick, turn_hash)), _)
                        if reply_tick > turn_tick =>
                    {
                        Some(turn_hash)
                    }
                    _ => oldest_reply.map(|(_, h)| h),
                }
            } else if turn_ckpt_count > 1 {
                oldest_turn_ckpt.map(|(_, h)| h)
            } else if turn_ckpt_count == 1 {
                match (oldest_turn_ckpt, oldest_system) {
                    (Some((turn_tick, _)), Some((sys_tick, sys_hash)))
                        if turn_tick > sys_tick =>
                    {
                        Some(sys_hash)
                    }
                    _ => oldest_turn_ckpt.map(|(_, h)| h),
                }
            } else {
                oldest_system.map(|(_, h)| h)
            };
            match victim {
                Some(h) => {
                    if let Some(snap) = self.entries.remove(&h) {
                        self.snap_evictions += 1;
                        evicted.push((h, unwrap_snap_arc(snap)));
                    }
                }
                None => break,
            }
        }
        debug_assert!(self.swa_dflash_total_bytes() <= self.budget_bytes || self.entries.len() <= 1);
        evicted
    }

    /// Upgrade an existing snapshot's missing DFlash halves in place,
    /// preserving SWA/HiDraft bytes and the `tier` protection class,
    /// then enforce the SWA/DFlash byte budget if new DFlash bytes were added.
    pub fn upgrade_dflash(&mut self, hash: u64, k: Vec<u8>, v: Vec<u8>) -> (bool, Vec<(u64, SwaTailSnap)>) {
        let changed = match self.entries.get_mut(&hash).map(Arc::make_mut) {
            Some(snap) => snap.upgrade_dflash(k, v),
            None => false,
        };
        if changed {
            (true, self.evict_to_budget())
        } else {
            (false, Vec::new())
        }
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
                .min_by(|a, b| (a.last_tick, a.hash).cmp(&(b.last_tick, b.hash)))
                .map(|s| s.hash);
            match victim {
                Some(h) => {
                    if let Some(snap) = self.entries.get_mut(&h).map(Arc::make_mut) {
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

    fn snap(hash: u64, bytes: usize, tick: u64, tier: SnapTier) -> SwaTailSnap {
        SwaTailSnap {
            hash,
            swa_bytes: vec![0u8; bytes],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: tick,
            tier,
        }
    }

    #[test]
    fn snap_cache_evicts_lru_by_bytes_not_count() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, SnapTier::Reply));
        cache.insert(snap(2, 40, 2, SnapTier::Reply));
        cache.insert(snap(3, 40, 3, SnapTier::Reply)); // 120 > 100 -> evict tick 1
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&2) && cache.contains_key(&3));
        assert_eq!(cache.total_bytes(), 80);
        assert!(cache.total_bytes() <= 100);
    }

    #[test]
    fn insert_returns_evicted_snaps_for_disk_spill() {
        let mut cache = SnapCache::new(100);
        assert!(cache.insert(snap(1, 40, 1, SnapTier::Reply)).is_empty());
        assert!(cache.insert(snap(2, 40, 2, SnapTier::Reply)).is_empty());
        let evicted = cache.insert(snap(3, 40, 3, SnapTier::Reply)); // 120 > 100
        assert_eq!(evicted.len(), 1);
        assert_eq!((evicted[0].0, evicted[0].1.swa_bytes.len()), (1, 40));
        assert!(!cache.contains_key(&1) && cache.contains_key(&2) && cache.contains_key(&3));
        // A DFlash-bearing victim is returned after phase-1 stripping.
        let mut cache = SnapCache::new(100);
        cache.insert(snap_dflash(1, 40, 20, 1, SnapTier::Reply));
        cache.insert(snap_dflash(2, 40, 20, 2, SnapTier::Reply));
        let evicted = cache.insert(snap(3, 40, 3, SnapTier::Reply));
        assert_eq!(evicted.len(), 1);
        assert!(evicted[0].1.dflash_k.is_none() && evicted[0].1.dflash_v.is_none());
    }

    #[test]
    fn snap_cache_never_evicts_turn_ckpt_before_reply() {
        // TurnCkpt snapshot is the oldest entry, yet must survive while
        // any Reply snapshot is present, however fresh.
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 1, SnapTier::TurnCkpt)); // TurnCkpt, oldest
        cache.insert(snap(2, 40, 2, SnapTier::Reply));
        cache.insert(snap(3, 40, 3, SnapTier::Reply)); // over budget: evict 2, retain TurnCkpt 1
        assert!(cache.contains_key(&1), "TurnCkpt snapshot evicted by Reply snaps");
        assert!(!cache.contains_key(&2));
        assert!(cache.contains_key(&3));
        // With only TurnCkpt snapshots left, LRU eviction resumes.
        let mut only_turn = SnapCache::new(100);
        only_turn.insert(snap(1, 60, 1, SnapTier::TurnCkpt));
        only_turn.insert(snap(2, 60, 2, SnapTier::TurnCkpt));
        assert!(!only_turn.contains_key(&1));
        assert!(only_turn.contains_key(&2));
    }

    #[test]
    fn a_reused_kept_snapshot_survives_one_off_prompts() {
        let mut cache = SnapCache::new(200);
        cache.insert(snap(1, 40, 1, SnapTier::System)); // shared system prompt
        for i in 1..50u64 {
            cache.insert(snap(100 + i, 40, i * 3, SnapTier::TurnCkpt)); // turn checkpoint of a one-off prompt
            cache.insert(snap(200 + i, 40, i * 3 + 1, SnapTier::Reply));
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
        assert_eq!(SNAP_SYSTEM_MIN_TOKENS, 128);
        assert!(SnapTier::Reply < SnapTier::TurnCkpt && SnapTier::TurnCkpt < SnapTier::System);
        assert_eq!(snap(1, 0, 1, SnapTier::Reply).tier, SnapTier::Reply);
        assert_eq!(snap(1, 0, 1, SnapTier::TurnCkpt).tier, SnapTier::TurnCkpt);
        assert_eq!(snap(1, 0, 1, SnapTier::System).tier, SnapTier::System);
    }

    #[test]
    fn upgrade_dflash_fills_only_missing_halves() {
        let mut s = snap(7, 10, 1, SnapTier::TurnCkpt);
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
        let mut a = snap(1, 0, 1, SnapTier::Reply);
        a.hidraft_q8 = Some(Arc::new(vec![0u8; 50]));
        let mut b = snap(2, 0, 2, SnapTier::Reply);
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
        let mut s1 = snap(1, 50, 1, SnapTier::TurnCkpt);
        s1.hidraft_q8 = Some(Arc::new(vec![0u8; 500]));
        let mut s2 = snap(2, 50, 2, SnapTier::TurnCkpt);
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
        cache.insert(snap(1, 40, 1, SnapTier::TurnCkpt));
        cache.insert(snap(2, 40, 2, SnapTier::TurnCkpt));
        cache.insert(snap(3, 40, 3, SnapTier::Reply)); // fresher Reply evicts oldest turn ckpt
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&2) && cache.contains_key(&3));
        assert_eq!(cache.snap_evictions, 1);
    }

    fn snap_dflash(hash: u64, swa: usize, half: usize, tick: u64, tier: SnapTier) -> SwaTailSnap {
        let mut s = snap(hash, swa, tick, tier);
        s.dflash_k = Some(vec![0u8; half]);
        s.dflash_v = Some(vec![0u8; half]);
        s
    }

    #[test]
    fn dflash_strip_before_evict_expands_384_mib_capacity() {
        const MIB: usize = 1024 * 1024;
        // (snaps after stripping, SWA MiB): Q8_0 43 MiB + 2x25 MiB DFlash
        // fits 4 full (372) -> 8 stripped (344); Q4_1 25 MiB + 2x25 MiB
        // fits 5 full (375) -> 15 stripped (375).
        for (expected, swa_mib) in [(8usize, 43usize), (15, 25)] {
            let mut cache = SnapCache::new(SNAP_BUDGET_BYTES);
            for i in 1..=expected as u64 {
                cache.insert(snap_dflash(i, swa_mib * MIB, 25 * MIB, i, SnapTier::Reply));
            }
            assert_eq!(cache.len(), expected, "swa_mib={swa_mib}");
            assert_eq!(cache.snap_evictions, 0, "swa_mib={swa_mib}");
            assert!(cache.dflash_strips() > 0, "swa_mib={swa_mib}");
            assert!(cache.swa_dflash_total_bytes() <= SNAP_BUDGET_BYTES);
            for i in 1..=expected as u64 {
                assert_eq!(cache.get_mut(&i).unwrap().swa_bytes.len(), swa_mib * MIB, "SWA bytes lost for {i}");
            }
        }
    }

    #[test]
    fn system_tier_survives_reply_and_turn_ckpt_bursts() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 30, 1, SnapTier::System));
        for i in 1..20u64 {
            cache.insert(snap(100 + i, 30, i * 2, SnapTier::TurnCkpt));
            assert!(cache.contains_key(&1), "System evicted by TurnCkpt round {i}");
            cache.insert(snap(200 + i, 30, i * 2 + 1, SnapTier::Reply));
            assert!(cache.contains_key(&1), "System evicted by Reply round {i}");
        }
        assert!(cache.total_bytes() <= 100);
        assert_eq!(cache.get_mut(&1).unwrap().tier, SnapTier::System);
        // System is LRU-evictable only when no Reply/TurnCkpt remains.
        let mut only = SnapCache::new(100);
        only.insert(snap(1, 40, 1, SnapTier::System));
        only.insert(snap(2, 40, 2, SnapTier::System));
        only.insert(snap(3, 40, 3, SnapTier::System));
        assert!(!only.contains_key(&1) && only.contains_key(&2) && only.contains_key(&3));
        // With no Reply present, TurnCkpt is evicted before System.
        let mut turn_first = SnapCache::new(100);
        turn_first.insert(snap(1, 30, 1, SnapTier::System));
        turn_first.insert(snap(2, 30, 2, SnapTier::TurnCkpt));
        turn_first.insert(snap(3, 30, 3, SnapTier::TurnCkpt));
        turn_first.insert(snap(4, 30, 4, SnapTier::TurnCkpt));
        assert!(turn_first.contains_key(&1) && !turn_first.contains_key(&2));
    }

    #[test]
    fn dflash_strip_prefers_non_system_then_strips_system() {
        // Budget 110: stripping the Reply alone restores fit.
        let mut cache = SnapCache::new(110);
        cache.insert(snap_dflash(1, 30, 25, 1, SnapTier::System));
        cache.insert(snap_dflash(2, 30, 25, 2, SnapTier::Reply));
        assert_eq!(cache.dflash_strips(), 1);
        assert_eq!(cache.snap_evictions, 0);
        assert!(cache.get_mut(&1).unwrap().dflash_k.is_some(), "System stripped first");
        assert!(cache.get_mut(&2).unwrap().dflash_k.is_none());
        assert_eq!(cache.hidraft_budget_bytes(), MAX_HIDRAFT_SNAP_BYTES);
        // Budget 100: Reply stripped first, then System when no
        // non-System strippable entry remains.
        let mut tight = SnapCache::new(100);
        tight.insert(snap_dflash(1, 30, 25, 1, SnapTier::System));
        tight.insert(snap_dflash(2, 30, 25, 2, SnapTier::Reply));
        assert_eq!(tight.dflash_strips(), 2);
        assert_eq!(tight.snap_evictions, 0);
        assert!(tight.get_mut(&1).unwrap().dflash_k.is_none());
        assert!(tight.get_mut(&2).unwrap().dflash_k.is_none());
    }

    #[test]
    fn phase2_tie_breaks_by_hash_asc_on_equal_tick() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(30, 40, 5, SnapTier::Reply));
        cache.insert(snap(10, 40, 5, SnapTier::Reply));
        cache.insert(snap(20, 40, 5, SnapTier::Reply));
        assert!(!cache.contains_key(&10));
        assert!(cache.contains_key(&20) && cache.contains_key(&30));
    }

    #[test]
    fn single_stale_turn_ckpt_does_not_starve_fresher_reply() {
        // Exactly one TurnCkpt + one fresher Reply at eviction time:
        // the TurnCkpt is evicted, not the Reply, so the Reply is
        // not permanently churned out by the ancient checkpoint.
        let mut cache = SnapCache::new(70);
        cache.insert(snap(1, 40, 1, SnapTier::TurnCkpt));
        cache.insert(snap(2, 40, 9, SnapTier::Reply));
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&2));
    }

    #[test]
    fn stale_turn_ckpt_loses_only_to_fresher_reply() {
        let mut cache = SnapCache::new(100);
        cache.insert(snap(1, 40, 10, SnapTier::TurnCkpt));
        cache.insert(snap(2, 40, 2, SnapTier::Reply));
        cache.insert(snap(3, 40, 11, SnapTier::Reply));
        assert!(!cache.contains_key(&2));
        assert!(cache.contains_key(&1) && cache.contains_key(&3));
    }

    #[test]
    fn get_checked_validates_swa_length() {
        let mut cache = SnapCache::new(1000);
        cache.insert(snap(1, 16, 1, SnapTier::Reply));
        assert_eq!(cache.get_checked(1, 16).unwrap().len(), 16);
        assert!(cache.contains_key(&1));
        assert!(cache.get_checked(1, 8).is_none());
        assert!(!cache.contains_key(&1));
        assert!(cache.get_checked(99, 16).is_none());
    }

    #[test]
    fn stale_system_snaps_strip_then_evict_before_sole_new_turn_ckpt() {
        const MIB: usize = 1024 * 1024;
        // Exact default 384 MiB budget: two 187 MiB System snaps (43 SWA +
        // 2x72 DFlash = 374 MiB) + one new 187 MiB TurnCkpt. Stripping both
        // System snaps yields 43 + 43 + 187 = 273 MiB <= 384 MiB, preserving
        // both System SWA snaps AND the full TurnCkpt with DFlash intact.
        let mut cache = SnapCache::new(SNAP_BUDGET_BYTES);
        cache.insert(snap_dflash(1, 43 * MIB, 72 * MIB, 1, SnapTier::System));
        cache.insert(snap_dflash(2, 43 * MIB, 72 * MIB, 2, SnapTier::System));
        let evicted = cache.insert(snap_dflash(3, 43 * MIB, 72 * MIB, 3, SnapTier::TurnCkpt));
        assert!(evicted.is_empty());
        assert_eq!(cache.snap_evictions, 0);
        assert_eq!(cache.dflash_strips(), 2);
        assert!(cache.swa_dflash_total_bytes() <= SNAP_BUDGET_BYTES);
        assert!(cache.contains_key(&1) && cache.contains_key(&2) && cache.contains_key(&3));
        assert!(cache.get_mut(&1).unwrap().dflash_k.is_none());
        assert!(cache.get_mut(&2).unwrap().dflash_k.is_none());
        assert!(cache.get_mut(&3).unwrap().dflash_k.is_some());
        assert!(cache.get_mut(&3).unwrap().dflash_v.is_some());
        // Still over budget with nothing left to strip: evict oldest System
        // instead of the sole fresher TurnCkpt.
        let mut swa_only = SnapCache::new(SNAP_BUDGET_BYTES);
        swa_only.insert(snap(1, 187 * MIB, 1, SnapTier::System));
        swa_only.insert(snap(2, 187 * MIB, 2, SnapTier::System));
        let evicted = swa_only.insert(snap(3, 187 * MIB, 3, SnapTier::TurnCkpt));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, 1);
        assert!(!swa_only.contains_key(&1) && swa_only.contains_key(&2) && swa_only.contains_key(&3));
        assert!(swa_only.swa_dflash_total_bytes() <= SNAP_BUDGET_BYTES);
        // Conversely, a stale TurnCkpt still loses to fresher System snaps.
        let mut stale_turn = SnapCache::new(SNAP_BUDGET_BYTES);
        stale_turn.insert(snap(1, 187 * MIB, 1, SnapTier::TurnCkpt));
        stale_turn.insert(snap(2, 187 * MIB, 5, SnapTier::System));
        let evicted = stale_turn.insert(snap(3, 187 * MIB, 6, SnapTier::System));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, 1);
        assert!(!stale_turn.contains_key(&1) && stale_turn.contains_key(&2) && stale_turn.contains_key(&3));
    }

    #[test]
    fn seven_stale_system_snaps_do_not_evict_turn_ckpt_on_reply() {
        const MIB: usize = 1024 * 1024;
        // Real 384 MiB Q8_0 failure mode after soak/multiproj: 7 stale
        // 43 MiB System snaps (301 MiB) + new TurnCkpt (43 MiB) + new
        // Reply (43 MiB) = 387 MiB > 384 MiB. Evict oldest System (1),
        // keeping both the active turn's TurnCkpt (100) and Reply (101).
        let mut cache = SnapCache::new(SNAP_BUDGET_BYTES);
        for i in 1..=7u64 {
            cache.insert(snap(i, 43 * MIB, i, SnapTier::System));
        }
        cache.insert(snap(100, 43 * MIB, 100, SnapTier::TurnCkpt));
        let evicted = cache.insert(snap(101, 43 * MIB, 101, SnapTier::Reply));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, 1, "oldest stale System snap must be evicted first");
        assert!(!cache.contains_key(&1));
        assert!(cache.contains_key(&100), "active TurnCkpt must survive Reply insert");
        assert!(cache.contains_key(&101), "fresh Reply must survive");
        assert!(cache.swa_dflash_total_bytes() <= SNAP_BUDGET_BYTES);
    }

    #[test]
    fn snap_cache_stays_within_budgets_across_many_full_size_inserts() {
        const KIB: usize = 1024;
        // Real full-size snap: 43 MiB SWA + 2 x 25 MiB DFlash = 93 MiB,
        // under a 4096 MiB budget. Scale both by 1/1024 (43/25/93 KiB,
        // 4096 KiB budget) so the invariant is exercised without
        // allocating GiBs in CI; each insert still goes through the
        // full DFlash-strip then whole-entry eviction path.
        let mut cache = SnapCache::new(4096 * KIB);
        assert_eq!(cache.budget_bytes(), 4096 * KIB);
        for i in 1..=100u64 {
            cache.insert(snap_dflash(i, 43 * KIB, 25 * KIB, i, SnapTier::Reply));
            assert!(
                cache.swa_dflash_total_bytes() <= cache.budget_bytes(),
                "insert {i}: SWA/DFlash total {} exceeds budget {}",
                cache.swa_dflash_total_bytes(),
                cache.budget_bytes()
            );
        }
        // HiDraft is budgeted separately from SWA/DFlash. Enforce it
        // the way `snapshot_tail` does -- `make_room_for_hidraft`
        // against `hidraft_budget_bytes()` before inserting -- on a
        // second cache whose private HiDraft budget is scaled down
        // in-module (1 GiB default -> 4096 KiB) to match the scale
        // above, so the bound is asserted against a real cap.
        let mut hd = SnapCache::new(4096 * KIB);
        hd.hidraft_budget_bytes = 4096 * KIB;
        assert_eq!(hd.hidraft_budget_bytes(), 4096 * KIB);
        for i in 1..=100u64 {
            let mut s = snap(i, 0, i, SnapTier::Reply);
            s.hidraft_q8 = Some(Arc::new(vec![0u8; 93 * KIB]));
            hd.make_room_for_hidraft(93 * KIB, hd.hidraft_budget_bytes());
            hd.insert(s);
            assert!(
                hd.hidraft_total_bytes() <= hd.hidraft_budget_bytes(),
                "insert {i}: HiDraft total {} exceeds budget {}",
                hd.hidraft_total_bytes(),
                hd.hidraft_budget_bytes()
            );
            assert!(hd.swa_dflash_total_bytes() <= hd.budget_bytes(), "insert {i}: SWA/DFlash total exceeds budget");
        }
    }

    #[test]
    fn single_oversized_snap_survives_via_len_one_escape() {
        // A lone snap larger than the budget must be kept: phase 1 strips
        // its DFlash halves, phase 2 stops at len <= 1, and the
        // debug_assert! in evict_to_budget must not trip. The SWA payload
        // stays intact even though the total still exceeds the budget.
        let mut cache = SnapCache::new(100);
        let evicted = cache.insert(snap_dflash(1, 150, 50, 1, SnapTier::Reply));
        assert!(evicted.is_empty());
        assert_eq!(cache.len(), 1);
        assert!(cache.contains_key(&1));
        {
            let snap = cache.get_mut(&1).unwrap();
            assert!(snap.dflash_k.is_none() && snap.dflash_v.is_none(), "DFlash halves must be stripped first");
            assert_eq!(snap.swa_bytes.len(), 150, "oversized SWA payload must be preserved");
        }
        assert_eq!(cache.swa_dflash_total_bytes(), 150);
        assert!(cache.swa_dflash_total_bytes() > cache.budget_bytes(), "lone oversized snap exceeds budget by design");
        assert_eq!(cache.snap_evictions, 0);
        // The escape is len <= 1 only: a second insert resumes eviction.
        let evicted = cache.insert(snap(2, 40, 2, SnapTier::Reply));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, 1);
        assert!(!cache.contains_key(&1) && cache.contains_key(&2));
        assert!(cache.swa_dflash_total_bytes() <= cache.budget_bytes());
    }
}
