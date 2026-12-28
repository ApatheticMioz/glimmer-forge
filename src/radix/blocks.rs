//! Refcounted global KV pages and 16-token sub-page radix blocks.

use super::snaps::SnapCache;
use crate::engine::{PagedKvPool, KV_GLOBAL_PAGE};
use anyhow::{bail, Result};
use rustc_hash::FxHashMap;

pub const RADIX_SUB_ALIGN: usize = 16;

#[inline]
pub fn hash_span(prev_hash: u64, tokens: &[u32]) -> u64 {
    let mut h = prev_hash ^ 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

#[derive(Clone)]
pub struct RadixBlock {
    pub hash: u64,
    pub parent_hash: u64,
    pub block_idx: usize,
    pub block_len: usize, // 128 for full page, or 16..112 for tail sub-page
    pub phys_page: i32,
    pub pin_children: u32,
    pub last_tick: u64,
}

#[derive(Clone)]
pub struct InFlightPrefix {
    pub req_id: u64,
    pub prefix_hashes: Vec<(usize, u64)>, // (aligned_len, hash) checkpoints
}

pub struct RadixKvManager {
    pub active_refs: Vec<u32>, // active sequences currently using phys page
    pub block_refs: Vec<u32>,  // RadixBlock entries pointing to phys page
    pub blocks: FxHashMap<u64, RadixBlock>,
    pub swa_snaps: SnapCache,
    pub in_flight: Vec<InFlightPrefix>,
    pub tick: u64,
    pub hits_tokens: u64,
    pub hits_count: u64,
    pub evictions: u64,
    pub miss_no_snap: u64,
}

impl RadixKvManager {
    pub fn new(max_global_pages: usize) -> Self {
        Self {
            active_refs: vec![0u32; max_global_pages],
            block_refs: vec![0u32; max_global_pages],
            blocks: FxHashMap::default(),
            swa_snaps: SnapCache::with_configured_budget(),
            in_flight: Vec::new(),
            tick: 0,
            hits_tokens: 0,
            hits_count: 0,
            evictions: 0,
            miss_no_snap: 0,
        }
    }

    pub fn alloc_pages(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        while kv.free_pages.len() < n {
            if !self.evict_one_leaf(kv) {
                bail!("KV OOM even after radix eviction: need {}, free {}", n, kv.free_pages.len());
            }
        }
        let pages = kv.alloc_pages(n)?;
        for &p in &pages {
            self.active_refs[p as usize] = 1;
        }
        Ok(pages)
    }

    pub fn release_pages(&mut self, kv: &mut PagedKvPool, pages: &[i32]) {
        for &p in pages {
            let idx = p as usize;
            if self.active_refs[idx] > 0 {
                self.active_refs[idx] -= 1;
                if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 {
                    kv.free_pages.push(p);
                }
            }
        }
    }

    fn evict_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        // Any leaf block whose physical page has no active sequence
        // (`active_refs == 0`) is evictable, even if partial + full Radix
        // blocks share the same physical page (`block_refs >= 2`).
        let victim_hash = self
            .blocks
            .values()
            .filter(|b| b.pin_children == 0 && self.active_refs[b.phys_page as usize] == 0)
            .min_by_key(|b| b.last_tick)
            .map(|b| b.hash);
        if let Some(h) = victim_hash {
            if let Some(blk) = self.blocks.remove(&h) {
                self.swa_snaps.remove(&h);
                if blk.parent_hash != 0 {
                    if let Some(par) = self.blocks.get_mut(&blk.parent_hash) {
                        par.pin_children = par.pin_children.saturating_sub(1);
                    }
                }
                let p = blk.phys_page;
                let idx = p as usize;
                self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
                if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 {
                    kv.free_pages.push(p);
                }
                self.evictions += 1;
                return true;
            }
        }
        false
    }

    /// Count how many physical KV pages could actually be freed by repeated
    /// `evict_one_leaf()` calls without mutating `blocks` (peels only leaves
    /// whose `active_refs == 0`, so interior pages pinned by active descendants
    /// are never overcounted).
    pub fn count_evictable_pages(&self) -> usize {
        let mut sim_children: FxHashMap<u64, u32> =
            FxHashMap::with_capacity_and_hasher(self.blocks.len(), Default::default());
        let mut sim_block_refs = self.block_refs.clone();
        let mut queue: Vec<u64> = Vec::new();
        for b in self.blocks.values() {
            sim_children.insert(b.hash, b.pin_children);
            if b.pin_children == 0 && self.active_refs[b.phys_page as usize] == 0 {
                queue.push(b.hash);
            }
        }
        let mut evictable = 0usize;
        while let Some(h) = queue.pop() {
            let Some(blk) = self.blocks.get(&h) else {
                continue;
            };
            let idx = blk.phys_page as usize;
            if sim_block_refs[idx] > 0 {
                sim_block_refs[idx] -= 1;
                if sim_block_refs[idx] == 0 && self.active_refs[idx] == 0 {
                    evictable += 1;
                }
            }
            if blk.parent_hash != 0 {
                if let Some(c) = sim_children.get_mut(&blk.parent_hash) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        if let Some(par) = self.blocks.get(&blk.parent_hash) {
                            if self.active_refs[par.phys_page as usize] == 0 {
                                queue.push(blk.parent_hash);
                            }
                        }
                    }
                }
            }
        }
        evictable
    }

    /// Clear any cached DFlash-2 ring tap slot bindings on radix
    /// snapshots while leaving all LLM KV pages, SWA snapshot bytes,
    /// and host Q8 HiDraft snapshots 100% intact (used around DFlash VRAM swap).
    pub fn clear_dflash_bindings(&mut self) {
        for snap in self.swa_snaps.values_mut() {
            snap.dflash_k = None;
            snap.dflash_v = None;
        }
    }

    /// Check if an in-flight request is already computing a longer shared
    /// prefix (> have + 64).
    pub fn should_defer_for_inflight(&self, tokens: &[u32], have_matched: usize) -> bool {
        if tokens.len() <= have_matched + 64 {
            return false;
        }
        for inf in &self.in_flight {
            for &(len, h) in &inf.prefix_hashes {
                if len > have_matched + 64 && len < tokens.len() {
                    // Verify chain hash up to `len`
                    let mut cur = 0u64;
                    let mut off = 0usize;
                    while off + KV_GLOBAL_PAGE <= len {
                        cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
                        off += KV_GLOBAL_PAGE;
                    }
                    if off < len {
                        cur = hash_span(cur, &tokens[off..len]);
                    }
                    if cur == h {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_span_deterministic() {
        let a = hash_span(0, &[1, 2, 3, 4]);
        let b = hash_span(0, &[1, 2, 3, 4]);
        let c = hash_span(0, &[1, 2, 3, 5]);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn rebind_releases_stale_duplicate_pages() {
        // Simulates the exact 875K cold -> miss -> 875K warm overlap on a
        // 100-page pool.
        let mut rkv = RadixKvManager::new(100);
        let mut free_pages: Vec<i32> = (0..100).rev().collect();
        let alloc_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, n: usize| -> Vec<i32> {
            while fp.len() < n {
                let vh = rkv.blocks.values()
                    .filter(|b| b.pin_children == 0 && rkv.active_refs[b.phys_page as usize] == 0)
                    .min_by_key(|b| b.last_tick)
                    .map(|b| b.hash)
                    .expect("must find evictable leaf");
                let blk = rkv.blocks.remove(&vh).unwrap();
                if blk.parent_hash != 0 {
                    if let Some(par) = rkv.blocks.get_mut(&blk.parent_hash) {
                        par.pin_children = par.pin_children.saturating_sub(1);
                    }
                }
                let p = blk.phys_page;
                rkv.block_refs[p as usize] -= 1;
                if rkv.active_refs[p as usize] == 0 && rkv.block_refs[p as usize] == 0 {
                    fp.push(p);
                }
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let p = fp.pop().unwrap();
                rkv.active_refs[p as usize] = 1;
                out.push(p);
            }
            out
        };
        let insert_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, toks: &[u32], ptbl: &[i32]| {
            rkv.tick += 1;
            let tick = rkv.tick;
            let mut cur = 0u64;
            for (bidx, chunk) in toks.as_chunks::<KV_GLOBAL_PAGE>().0.iter().enumerate() {
                let h = hash_span(cur, chunk);
                let p_new = ptbl[bidx];
                if let Some(ex) = rkv.blocks.get_mut(&h) {
                    ex.last_tick = tick;
                    let p_old = ex.phys_page;
                    if p_old != p_new && rkv.active_refs[p_old as usize] == 0 {
                        rkv.block_refs[p_old as usize] -= 1;
                        if rkv.active_refs[p_old as usize] == 0 && rkv.block_refs[p_old as usize] == 0 {
                            fp.push(p_old);
                        }
                        ex.phys_page = p_new;
                        rkv.block_refs[p_new as usize] += 1;
                    }
                } else {
                    rkv.block_refs[p_new as usize] += 1;
                    if cur != 0 {
                        if let Some(par) = rkv.blocks.get_mut(&cur) { par.pin_children += 1; }
                    }
                    rkv.blocks.insert(h, RadixBlock {
                        hash: h, parent_hash: cur, block_idx: bidx, block_len: KV_GLOBAL_PAGE,
                        phys_page: p_new, pin_children: 0, last_tick: tick,
                    });
                }
                cur = h;
            }
        };

        let toks: Vec<u32> = (0..(85 * KV_GLOBAL_PAGE) as u32).collect();
        let p1 = alloc_sim(&mut rkv, &mut free_pages, 85);
        insert_sim(&mut rkv, &mut free_pages, &toks, &p1);
        for &p in &p1 { rkv.active_refs[p as usize] = 0; }

        // Second 85-page request with cold miss leaves 15 root pages of p1
        let p2 = alloc_sim(&mut rkv, &mut free_pages, 85);
        assert_eq!(free_pages.len(), 0);
        // Inserting p2 rebinds the 15 root pages and immediately frees all
        // 15 stale p1 pages.
        insert_sim(&mut rkv, &mut free_pages, &toks, &p2);
        assert_eq!(free_pages.len(), 15);
    }

    #[test]
    fn count_evictable_pages_ignores_interior_pinned_by_active_child() {
        let mut rkv = RadixKvManager::new(8);
        // Root (page 0, inactive) -> Mid (page 1, inactive) -> Active leaf (page 2, active)
        //                                                    \-> Inactive leaf (page 3, inactive)
        rkv.blocks.insert(1, RadixBlock {
            hash: 1, parent_hash: 0, block_idx: 0, block_len: 128, phys_page: 0, pin_children: 1, last_tick: 1,
        });
        rkv.blocks.insert(2, RadixBlock {
            hash: 2, parent_hash: 1, block_idx: 1, block_len: 128, phys_page: 1, pin_children: 2, last_tick: 2,
        });
        rkv.blocks.insert(3, RadixBlock {
            hash: 3, parent_hash: 2, block_idx: 2, block_len: 128, phys_page: 2, pin_children: 0, last_tick: 3,
        });
        rkv.blocks.insert(4, RadixBlock {
            hash: 4, parent_hash: 2, block_idx: 2, block_len: 128, phys_page: 3, pin_children: 0, last_tick: 4,
        });
        rkv.block_refs[0] = 1;
        rkv.block_refs[1] = 1;
        rkv.block_refs[2] = 1;
        rkv.block_refs[3] = 1;
        rkv.active_refs[2] = 1; // pins pages 0, 1, and 2

        // Only page 3 is evictable (pages 0 & 1 are inactive interior pinned by active child 3).
        assert_eq!(rkv.count_evictable_pages(), 1);

        // Once child 3 finishes, peeling unblocks pages 2, 1, and 0 -> all 4 evictable.
        rkv.active_refs[2] = 0;
        assert_eq!(rkv.count_evictable_pages(), 4);
    }
}
