//! Pure-Rust, GPU-free host-RAM tier for radix KV pages and tail snaps.
//!
//! Two `lru::LruCache`s share one byte budget: `used_bytes()` sums
//! both, and every insert evicts LRU entries (own kind first, then
//! the other kind) until `used_bytes() <= budget_bytes()`. Inserted-
//! kind evictions are returned for the Disk tier; cross-kind evictions
//! are likewise returned in `RamEvictions` (never silently discarded).
//! `LruCache::unbounded()` is
//! deliberate — the cap is bytes, not count — so eviction is manual
//! via `pop_lru`, and a disabled tier (`budget_bytes == 0`) stores
//! nothing. Checksums are `xxh3_128`; `get_page`/`get_snap` promote
//! to MRU, verify, and drop (returning `None`) on mismatch.

use lru::LruCache;
use rustc_hash::FxHashMap;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_128;

#[derive(Debug, Clone)]
pub struct RamPageEntry {
    pub bytes: Box<[u8]>,
    pub parent_hash: u64,
    pub block_idx: u32,
    pub block_len: u16,
    pub checksum: u128,
}

pub struct RamSnapEntry {
    pub swa_bytes: Box<[u8]>,
    pub dflash_k: Option<Box<[u8]>>,
    pub dflash_v: Option<Box<[u8]>>,
    pub checksum: u128,
}

/// Evictions produced by one `insert_page` / `insert_snap` call. Both
/// kinds are always returned — own-kind first, then cross-kind — so
/// callers can forward every evicted entry (to disk or pruning) and
/// never silently discard a cross-kind eviction.
#[derive(Default)]
pub struct RamEvictions {
    pub pages: Vec<(u64, RamPageEntry)>,
    pub snaps: Vec<(u64, RamSnapEntry)>,
    pub admitted: bool,
}

impl RamEvictions {
    pub fn admitted(pages: Vec<(u64, RamPageEntry)>, snaps: Vec<(u64, RamSnapEntry)>) -> Self {
        Self { pages, snaps, admitted: true }
    }
    pub fn rejected(pages: Vec<(u64, RamPageEntry)>, snaps: Vec<(u64, RamSnapEntry)>) -> Self {
        Self { pages, snaps, admitted: false }
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty() && self.snaps.is_empty()
    }
}

fn snap_total_bytes(snap: &RamSnapEntry) -> usize {
    snap.swa_bytes.len()
        + snap.dflash_k.as_deref().map_or(0, |b| b.len())
        + snap.dflash_v.as_deref().map_or(0, |b| b.len())
}

/// Deterministic checksum over all three payload halves; presence of
/// a DFlash half is mixed in separately so `None` and `Some(&[])`
/// (or a missing half vs. an empty one) hash differently.
fn snap_checksum(snap: &RamSnapEntry) -> u128 {
    let mut acc = xxh3_128(&snap.swa_bytes);
    for part in [snap.dflash_k.as_deref(), snap.dflash_v.as_deref()] {
        match part {
            Some(p) => {
                acc ^= xxh3_128(p).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                acc = acc.rotate_left(23);
            }
            None => {
                acc ^= 0xA076_1D64_78BD_642F;
                acc = acc.rotate_left(11);
            }
        }
    }
    acc
}

pub struct RamKvTier {
    budget_bytes: usize,
    pages: LruCache<u64, RamPageEntry>,
    snaps: LruCache<u64, RamSnapEntry>,
    used_bytes: usize,
    pinned_pages: FxHashMap<u64, u32>,
    spills: u64,
    restores: u64,
    evictions: u64,
}

impl RamKvTier {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            pages: LruCache::unbounded(),
            snaps: LruCache::unbounded(),
            used_bytes: 0,
            pinned_pages: FxHashMap::default(),
            spills: 0,
            restores: 0,
            evictions: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.budget_bytes > 0
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[cfg(test)]
    fn recomputed_used_bytes(&self) -> usize {
        self.pages.iter().map(|(_, e)| e.bytes.len()).sum::<usize>()
            + self.snaps.iter().map(|(_, e)| snap_total_bytes(e)).sum::<usize>()
    }

    #[cfg(test)]
    fn assert_used_bytes_exact(&self) {
        assert_eq!(self.used_bytes, self.recomputed_used_bytes());
    }

    fn drop_page(&mut self, hash: &u64) -> Option<RamPageEntry> {
        self.pages
            .pop_entry(hash)
            .map(|(_, entry)| {
                self.used_bytes = self.used_bytes.saturating_sub(entry.bytes.len());
                entry
            })
    }

    fn drop_snap(&mut self, hash: &u64) -> Option<RamSnapEntry> {
        self.snaps
            .pop_entry(hash)
            .map(|(_, entry)| {
                self.used_bytes = self.used_bytes.saturating_sub(snap_total_bytes(&entry));
                entry
            })
    }

    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn pin_page(&mut self, hash: u64) {
        let count = self.pinned_pages.entry(hash).or_insert(0);
        *count = count.saturating_add(1);
    }

    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn unpin_page(&mut self, hash: u64) {
        if let Some(count) = self.pinned_pages.get_mut(&hash) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pinned_pages.remove(&hash);
            }
        }
    }

    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn clear_pins(&mut self) {
        self.pinned_pages.clear();
    }

    pub fn is_page_pinned(&self, hash: u64) -> bool {
        self.pinned_pages.get(&hash).is_some_and(|count| *count > 0)
    }

    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn pinned_count(&self) -> usize {
        self.pinned_pages.len()
    }

    fn evict_unpinned_pages(&mut self, protective_exempt: Option<u64>) -> Vec<(u64, RamPageEntry)> {
        let mut evicted = Vec::new();
        while self.used_bytes > self.budget_bytes {
            let mut victim = None;
            for (hash, _) in self.pages.iter().rev() {
                if Some(*hash) == protective_exempt || self.is_page_pinned(*hash) {
                    continue;
                }
                victim = Some(*hash);
                break;
            }
            let Some(hash) = victim else { break };
            if let Some(entry) = self.drop_page(&hash) {
                self.evictions += 1;
                evicted.push((hash, entry));
            } else {
                break;
            }
        }
        evicted
    }

    fn evict_unpinned_snaps(&mut self, protective_exempt: Option<u64>) -> Vec<(u64, RamSnapEntry)> {
        let mut evicted = Vec::new();
        while self.used_bytes > self.budget_bytes {
            let mut victim = None;
            for (hash, _) in self.snaps.iter().rev() {
                if Some(*hash) == protective_exempt || self.is_page_pinned(*hash) {
                    continue;
                }
                victim = Some(*hash);
                break;
            }
            let Some(hash) = victim else { break };
            if let Some(entry) = self.drop_snap(&hash) {
                self.evictions += 1;
                evicted.push((hash, entry));
            } else {
                break;
            }
        }
        evicted
    }

    pub fn spills(&self) -> u64 {
        self.spills
    }

    pub fn restores(&self) -> u64 {
        self.restores
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn record_restore(&mut self) {
        self.restores += 1;
    }

    pub fn insert_page(
        &mut self,
        hash: u64,
        bytes: &[u8],
        parent_hash: u64,
        block_idx: u32,
        block_len: u16,
    ) -> RamEvictions {
        if !self.is_enabled() {
            return RamEvictions::default();
        }
        if bytes.len() > self.budget_bytes {
            self.drop_page(&hash);
            self.drop_snap(&hash);
            return RamEvictions::rejected(Vec::new(), Vec::new());
        }
        if let Some(old) = self.pages.peek(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len());
        }
        let checksum = xxh3_128(bytes);
        self.pages.put(
            hash,
            RamPageEntry {
                bytes: Box::<[u8]>::from(bytes),
                parent_hash,
                block_idx,
                block_len,
                checksum,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(bytes.len());
        self.spills += 1;
        let pages = self.evict_unpinned_pages(Some(hash));
        let snaps = self.evict_unpinned_snaps(None);
        if self.used_bytes <= self.budget_bytes {
            RamEvictions::admitted(pages, snaps)
        } else {
            RamEvictions::rejected(pages, snaps)
        }
    }

    pub fn get_page(&mut self, hash: u64) -> Option<&RamPageEntry> {
        let entry = self.pages.get(&hash)?;
        let valid = xxh3_128(&entry.bytes) == entry.checksum;
        if !valid {
            self.drop_page(&hash);
            return None;
        }
        self.record_restore();
        self.pages.get(&hash)
    }

    /// Verified page payload as a shared `Arc<[u8]>`: one allocation
    /// (the `Box<[u8]>` in the cache) with no `to_vec()` copy, so the
    /// caller can hand the same `Arc` straight to an async H2D and drop
    /// it only after the copy is done.
    pub fn get_page_checked(&mut self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        let entry = self.pages.get(&hash)?;
        if entry.bytes.len() != expected_len || xxh3_128(&entry.bytes) != entry.checksum {
            self.drop_page(&hash);
            return None;
        }
        self.record_restore();
        self.pages.get(&hash).map(|e| Arc::from(e.bytes.as_ref()))
    }

    pub fn contains_page(&self, hash: u64) -> bool {
        self.pages.peek(&hash).is_some()
    }

    pub fn remove_page(&mut self, hash: u64) -> Option<RamPageEntry> {
        self.drop_page(&hash)
    }

    pub fn insert_snap(&mut self, hash: u64, mut snap: RamSnapEntry) -> RamEvictions {
        if !self.is_enabled() {
            return RamEvictions::default();
        }
        if snap_total_bytes(&snap) > self.budget_bytes {
            self.drop_snap(&hash);
            self.drop_page(&hash);
            return RamEvictions::rejected(Vec::new(), Vec::new());
        }
        if let Some(old) = self.snaps.peek(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(snap_total_bytes(old));
        }
        snap.checksum = snap_checksum(&snap);
        let new_bytes = snap_total_bytes(&snap);
        self.snaps.put(hash, snap);
        self.used_bytes = self.used_bytes.saturating_add(new_bytes);
        self.spills += 1;
        let snaps = self.evict_unpinned_snaps(Some(hash));
        let pages = self.evict_unpinned_pages(None);
        if self.used_bytes <= self.budget_bytes {
            RamEvictions::admitted(pages, snaps)
        } else {
            RamEvictions::rejected(pages, snaps)
        }
    }

    pub fn get_snap(&mut self, hash: u64) -> Option<&RamSnapEntry> {
        let entry = self.snaps.get(&hash)?;
        let valid = snap_checksum(entry) == entry.checksum;
        if !valid {
            self.drop_snap(&hash);
            return None;
        }
        self.record_restore();
        self.snaps.get(&hash)
    }

    pub fn contains_snap(&self, hash: u64) -> bool {
        self.snaps.peek(&hash).is_some()
    }

    pub fn remove_snap(&mut self, hash: u64) -> Option<RamSnapEntry> {
        self.drop_snap(&hash)
    }

    #[allow(dead_code)] // Wave 1B restore migration caller
    pub fn clear_dflash_bindings(&mut self) -> usize {
        let mut stripped = 0usize;
        for snap in self.snaps.iter_mut().map(|(_, s)| s) {
            if snap.dflash_k.is_some() || snap.dflash_v.is_some() {
                let freed = snap.dflash_k.as_deref().map_or(0, |b| b.len())
                    + snap.dflash_v.as_deref().map_or(0, |b| b.len());
                self.used_bytes = self.used_bytes.saturating_sub(freed);
                snap.dflash_k = None;
                snap.dflash_v = None;
                snap.checksum = snap_checksum(snap);
                stripped += 1;
            }
        }
        stripped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(hash: u64, len: usize) -> Vec<u8> {
        vec![hash as u8; len]
    }

    fn snap(swa_len: usize, dflash: Option<usize>) -> RamSnapEntry {
        RamSnapEntry {
            swa_bytes: vec![7u8; swa_len].into_boxed_slice(),
            dflash_k: dflash.map(|n| vec![9u8; n].into_boxed_slice()),
            dflash_v: dflash.map(|n| vec![11u8; n].into_boxed_slice()),
            checksum: 0, // recomputed by insert_snap
        }
    }

    #[test]
    fn disabled_budget_zero_is_noop() {
        let mut tier = RamKvTier::new(0);
        assert!(!tier.is_enabled() && tier.budget_bytes() == 0 && tier.used_bytes() == 0);
        assert!(tier.insert_page(1, &page(1, 4), 0, 0, 16).is_empty());
        assert!(tier.insert_snap(2, snap(4, None)).is_empty());
        assert!(!tier.contains_page(1) && !tier.contains_snap(2));
        assert!(tier.get_page(1).is_none() && tier.get_snap(2).is_none());
        assert!(tier.remove_page(1).is_none() && tier.remove_snap(2).is_none());
        assert_eq!(
            (tier.spills(), tier.restores(), tier.evictions()),
            (0, 0, 0)
        );
    }

    #[test]
    fn insert_and_get_page_verifies_checksum() {
        let mut tier = RamKvTier::new(1024);
        assert!(tier.is_enabled());
        assert!(tier.insert_page(42, &page(42, 16), 7, 3, 16).is_empty());
        assert_eq!((tier.used_bytes(), tier.spills()), (16, 1));
        let entry = tier.get_page(42).expect("stored page");
        assert_eq!(entry.checksum, xxh3_128(&entry.bytes));
        assert_eq!(
            (entry.parent_hash, entry.block_idx, entry.block_len),
            (7, 3, 16)
        );
        assert_eq!(tier.restores(), 1);
        assert!(tier.get_page(999).is_none());
        assert_eq!(tier.restores(), 1);
    }

    #[test]
    fn page_lru_eviction_returns_evicted_and_promotes_on_get() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 40), 0, 0, 40);
        tier.insert_page(2, &page(2, 40), 0, 1, 40);
        let evicted = tier.insert_page(3, &page(3, 40), 0, 2, 40);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        assert!(evicted.snaps.is_empty());
        assert_eq!(tier.used_bytes(), 80);
        assert_eq!(tier.evictions(), 1);
        // Promote 2 so the next insert evicts 3, not 2.
        assert!(tier.get_page(2).is_some());
        let evicted = tier.insert_page(4, &page(4, 40), 0, 3, 40);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![3]);
        assert!(tier.contains_page(2) && tier.contains_page(4));
        assert!(!tier.contains_page(3));
    }

    #[test]
    fn contains_is_non_mutating_peek() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 40), 0, 0, 40);
        tier.insert_page(2, &page(2, 40), 0, 1, 40);
        assert!(tier.contains_page(1)); // must not promote 1
        let evicted = tier.insert_page(3, &page(3, 40), 0, 2, 40);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
    }

    #[test]
    fn corrupt_page_byte_is_dropped_on_get() {
        let mut tier = RamKvTier::new(1024);
        tier.insert_page(9, &page(9, 8), 0, 0, 8);
        tier.pages.get_mut(&9).unwrap().bytes[0] ^= 0xFF;
        assert!(tier.get_page(9).is_none());
        assert!(!tier.contains_page(9));
        assert_eq!(tier.restores(), 0);
    }

    #[test]
    fn oversized_page_not_stored() {
        let mut tier = RamKvTier::new(10);
        assert!(tier.insert_page(1, &page(1, 11), 0, 0, 11).is_empty());
        assert!(!tier.contains_page(1));
        assert_eq!((tier.used_bytes(), tier.spills()), (0, 0));
    }

    #[test]
    fn replacement_recounts_bytes() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(5, &page(5, 40), 0, 0, 40);
        tier.insert_page(5, &page(5, 60), 0, 0, 60);
        assert_eq!((tier.used_bytes(), tier.evictions()), (60, 0));
        assert!(tier.get_page(5).is_some());
    }

    #[test]
    fn snap_get_recomputes_checksum_and_detects_corruption() {
        let mut tier = RamKvTier::new(1024);
        assert!(tier.insert_snap(20, snap(16, Some(8))).is_empty());
        assert_eq!(tier.used_bytes(), 32);
        let entry = tier.get_snap(20).expect("stored snap");
        assert_ne!(entry.checksum, 0);
        assert_eq!(tier.restores(), 1);
        tier.snaps.get_mut(&20).unwrap().swa_bytes[0] ^= 0xFF;
        assert!(tier.get_snap(20).is_none());
        assert!(!tier.contains_snap(20));
        assert_eq!(tier.restores(), 1);
    }

    #[test]
    fn snap_and_page_share_one_budget() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 60), 0, 0, 60);
        // Snap (60 B) cannot coexist with the page: the page is
        // evicted cross-kind and RETURNED in `.pages`, so the
        // shared budget is never exceeded and nothing is dropped.
        let evicted = tier.insert_snap(2, snap(60, None));
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        assert!(evicted.snaps.is_empty());
        assert_eq!(tier.used_bytes(), 60);
        assert!(tier.contains_snap(2));
        assert!(!tier.contains_page(1));
        assert_eq!(tier.evictions(), 1);
    }

    #[test]
    fn snap_lru_eviction_returns_evicted_and_remove_works() {
        let mut tier = RamKvTier::new(100);
        tier.insert_snap(1, snap(40, None));
        tier.insert_snap(2, snap(40, None));
        let evicted = tier.insert_snap(3, snap(40, None));
        assert_eq!(evicted.snaps.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        assert!(evicted.pages.is_empty());
        let removed = tier.remove_snap(2).expect("snap 2 present");
        assert_eq!(removed.swa_bytes.len(), 40);
        assert!(!tier.contains_snap(2));
        assert_eq!(tier.used_bytes(), 40);
    }

    #[test]
    fn insert_page_cross_kind_eviction_returns_snaps() {
        let mut tier = RamKvTier::new(100);
        tier.insert_snap(10, snap(60, None));
        // 60 B page cannot coexist with the 60 B snap: the snap is
        // evicted cross-kind and must be returned, not discarded.
        let evicted = tier.insert_page(1, &page(1, 60), 0, 0, 60);
        assert!(evicted.pages.is_empty());
        assert_eq!(evicted.snaps.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![10]);
        assert_eq!(tier.used_bytes(), 60);
        assert!(tier.contains_page(1) && !tier.contains_snap(10));
        assert_eq!(tier.evictions(), 1);
    }

    #[test]
    fn insert_page_returns_both_pages_and_snaps_when_over_budget() {
        let mut tier = RamKvTier::new(100);
        tier.insert_snap(10, snap(60, None));
        tier.insert_page(1, &page(1, 30), 0, 0, 30);
        // 60 B page: total 150 -> evict old page (120 left, still over,
        // only the new page remains) -> then evict the snap (60 left).
        let evicted = tier.insert_page(2, &page(2, 60), 0, 1, 60);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        assert_eq!(evicted.snaps.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![10]);
        assert_eq!(tier.used_bytes(), 60);
        assert!(tier.contains_page(2) && !tier.contains_page(1) && !tier.contains_snap(10));
        assert_eq!(tier.evictions(), 2);
    }

    #[test]
    fn insert_snap_returns_both_pages_and_snaps_when_over_budget() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 60), 0, 0, 60);
        tier.insert_snap(10, snap(30, None));
        // 60 B snap: total 150 -> evict old snap (120 left, only the new
        // snap remains, still over) -> then evict the page (60 left).
        let evicted = tier.insert_snap(11, snap(60, None));
        assert_eq!(evicted.snaps.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![10]);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![1]);
        assert_eq!(tier.used_bytes(), 60);
        assert!(tier.contains_snap(11) && !tier.contains_snap(10) && !tier.contains_page(1));
        assert_eq!(tier.evictions(), 2);
    }

    #[test]
    fn used_bytes_exact_across_insert_replace_evict_and_remove() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 40), 0, 0, 40);
        assert_eq!(tier.used_bytes(), 40);
        tier.assert_used_bytes_exact();
        tier.insert_snap(2, snap(30, Some(5)));
        assert_eq!(tier.used_bytes(), 80);
        tier.assert_used_bytes_exact();
        tier.insert_page(1, &page(1, 20), 0, 0, 20);
        assert_eq!(tier.used_bytes(), 60);
        tier.assert_used_bytes_exact();
        let evicted = tier.insert_page(3, &page(3, 60), 0, 0, 60);
        assert!(evicted.admitted);
        assert_eq!(tier.used_bytes(), 100);
        tier.assert_used_bytes_exact();
        tier.remove_page(3);
        assert_eq!(tier.used_bytes(), 40);
        tier.assert_used_bytes_exact();
        tier.remove_snap(2);
        assert_eq!(tier.used_bytes(), 0);
        tier.assert_used_bytes_exact();
    }

    #[test]
    fn pin_refcount_and_clear() {
        let mut tier = RamKvTier::new(1024);
        assert!(!tier.is_page_pinned(7) && tier.pinned_count() == 0);
        tier.pin_page(7);
        tier.pin_page(7);
        tier.pin_page(8);
        assert!(tier.is_page_pinned(7) && tier.pinned_count() == 2);
        tier.unpin_page(7);
        assert!(tier.is_page_pinned(7));
        tier.unpin_page(7);
        assert!(!tier.is_page_pinned(7) && tier.pinned_count() == 1);
        tier.unpin_page(99);
        assert_eq!(tier.pinned_count(), 1);
        tier.clear_pins();
        assert!(!tier.is_page_pinned(8) && tier.pinned_count() == 0);
    }

    #[test]
    fn pinned_page_is_skipped_during_eviction() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 40), 0, 0, 40);
        tier.insert_page(2, &page(2, 40), 0, 0, 40);
        tier.pin_page(1);
        let evicted = tier.insert_page(3, &page(3, 40), 0, 0, 40);
        assert_eq!(evicted.pages.iter().map(|(h, _)| *h).collect::<Vec<_>>(), vec![2]);
        assert!(evicted.admitted);
        assert!(tier.contains_page(1) && tier.contains_page(3) && !tier.contains_page(2));
    }

    #[test]
    fn all_pinned_rejects_without_spinning_and_keeps_new_entry() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 60), 0, 0, 60);
        tier.pin_page(1);
        let evicted = tier.insert_page(2, &page(2, 60), 0, 0, 60);
        assert!(!evicted.admitted);
        assert!(evicted.pages.is_empty());
        assert_eq!(tier.used_bytes(), 120);
        assert!(tier.contains_page(1) && tier.contains_page(2));
        tier.assert_used_bytes_exact();
    }

    #[test]
    fn oversized_insert_removes_stale_entry_keeps_peers() {
        let mut tier = RamKvTier::new(100);
        tier.insert_page(1, &page(1, 40), 0, 0, 40);
        tier.insert_page(2, &page(2, 40), 0, 0, 40);
        let evicted = tier.insert_page(1, &page(1, 101), 0, 0, 101);
        assert!(!evicted.admitted && evicted.is_empty());
        assert!(!tier.contains_page(1) && tier.contains_page(2));
        assert_eq!(tier.used_bytes(), 40);
        tier.assert_used_bytes_exact();
        tier.insert_snap(3, snap(30, None));
        let evicted = tier.insert_snap(3, snap(101, None));
        assert!(!evicted.admitted);
        assert!(!tier.contains_snap(3) && tier.contains_page(2));
        assert_eq!(tier.used_bytes(), 40);
    }

    #[test]
    fn replacement_snap_recounts_bytes() {
        let mut tier = RamKvTier::new(100);
        tier.insert_snap(5, snap(40, None));
        tier.insert_snap(5, snap(20, Some(5)));
        assert_eq!(tier.used_bytes(), 30);
        tier.assert_used_bytes_exact();
    }

    #[test]
    fn get_page_checked_length_and_checksum() {
        let mut tier = RamKvTier::new(1024);
        tier.insert_page(9, &page(9, 8), 0, 0, 8);
        assert_eq!(tier.get_page_checked(9, 8).as_deref(), Some(&page(9, 8)[..]));
        assert_eq!(tier.used_bytes(), 8);
        tier.insert_page(10, &page(10, 8), 0, 0, 8);
        assert!(tier.get_page_checked(10, 9).is_none());
        assert!(!tier.contains_page(10));
        assert_eq!(tier.used_bytes(), 8);
        tier.pages.get_mut(&9).unwrap().bytes[0] ^= 0xFF;
        assert!(tier.get_page_checked(9, 8).is_none());
        assert_eq!(tier.used_bytes(), 0);
        tier.assert_used_bytes_exact();
    }

    #[test]
    fn clear_dflash_bindings_accounts_bytes() {
        let mut tier = RamKvTier::new(1024);
        tier.insert_snap(1, snap(10, Some(8)));
        tier.insert_snap(2, snap(10, None));
        assert_eq!(tier.used_bytes(), 36);
        assert_eq!(tier.clear_dflash_bindings(), 1);
        assert_eq!(tier.used_bytes(), 20);
        tier.assert_used_bytes_exact();
        assert!(tier.get_snap(1).is_some());
        assert_eq!(tier.clear_dflash_bindings(), 0);
    }

    #[test]
    fn corrupt_pop_decrements_used_bytes() {
        let mut tier = RamKvTier::new(1024);
        tier.insert_page(9, &page(9, 8), 0, 0, 8);
        tier.pages.get_mut(&9).unwrap().bytes[0] ^= 0xFF;
        assert!(tier.get_page(9).is_none());
        assert_eq!(tier.used_bytes(), 0);
        tier.assert_used_bytes_exact();
    }
}
