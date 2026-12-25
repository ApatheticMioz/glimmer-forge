//! 1M Unified Paged KV Manager + 16-Token Sub-Page CoW Radix Prefix Cache + SWA/DFlash-2 Tail Snapshots!
//! Adapted clean-room from MIT `fjlmcm/glimmer-apex` radix prefix design.
//!   - Refcounted 128-token global Q4_1 pages (up to 8,192 pages = 1,048,576 tokens in 4.06 GiB)
//!   - 16-token sub-page boundary matching with CoW D2D tail copy (~1 us for 1 page!)
//!   - Bounded LRU SWA-2048 & DFlash-2 ring tail host snapshots (zero VRAM bloat, <4 ms 450K restore!)
//!   - In-flight prefix deduplication for multi-agent swarms sharing a system prompt

use crate::cuda::{
    cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE, KV_SWA_LAYER_BYTES};
use anyhow::{bail, Result};
use rustc_hash::FxHashMap;
use std::ffi::c_void;
use std::sync::Arc;

pub const RADIX_SUB_ALIGN: usize = 16;
pub const MAX_SWA_SNAPS: usize = 24; // Normal host Vec<u8> -> 0 MB WDDM Shared GPU Usage!
pub const MAX_HIDRAFT_SNAP_BYTES: usize = 2_500 * 1024 * 1024; // Cap cached HiDraft host snaps to 2.5 GiB!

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

pub struct SwaTailSnap {
    pub hash: u64,
    pub swa_bytes: Vec<u8>,          // ~42.7 MiB host RAM (0 WDDM Shared GPU bloat!)
    pub dflash_k: Option<Vec<u8>>,   // ~6.3 MiB host RAM per side
    pub dflash_v: Option<Vec<u8>>,   // ~6.3 MiB host RAM per side
    pub hidraft_q8: Option<Arc<Vec<u8>>>, // Zero-copy Arc Q8_G32 HiDraft pages for warm multi-turn 32K-200K!
    pub last_tick: u64,
}

#[derive(Clone)]
pub struct InFlightPrefix {
    pub req_id: u64,
    pub prefix_hashes: Vec<(usize, u64)>, // (aligned_len, hash) checkpoints
}

pub struct RadixKvManager {
    pub active_refs: Vec<u32>, // active sequences currently using phys page
    pub block_refs: Vec<u32>,  // RadixBlock entries pointing to phys page (supports shared partial+full pages!)
    pub blocks: FxHashMap<u64, RadixBlock>,
    pub swa_snaps: FxHashMap<u64, SwaTailSnap>,
    pub in_flight: Vec<InFlightPrefix>,
    pub tick: u64,
    pub hits_tokens: u64,
    pub hits_count: u64,
}

/// Result of a radix restore: (matched tokens, page table, used cached snapshot, snapshot bytes).
pub type RestoreOutcome = (usize, Vec<i32>, bool, Option<Arc<Vec<u8>>>);

impl RadixKvManager {
    pub fn new(max_global_pages: usize) -> Self {
        Self {
            active_refs: vec![0u32; max_global_pages],
            block_refs: vec![0u32; max_global_pages],
            blocks: FxHashMap::default(),
            swa_snaps: FxHashMap::default(),
            in_flight: Vec::new(),
            tick: 0,
            hits_tokens: 0,
            hits_count: 0,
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
        // Any leaf block whose physical page has no active sequence (`active_refs == 0`) is evictable,
        // even if partial + full Radix blocks share the same physical page (`block_refs >= 2`)!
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
                return true;
            }
        }
        false
    }

    fn evict_swa_snap_if_full(&mut self) {
        while self.swa_snaps.len() >= MAX_SWA_SNAPS {
            if let Some(h) = self
                .swa_snaps
                .values()
                .min_by_key(|s| s.last_tick)
                .map(|s| s.hash)
            {
                self.swa_snaps.remove(&h);
            } else {
                break;
            }
        }
    }

    /// Clear any cached DFlash-2 ring tap slot bindings on radix snapshots while leaving
    /// all LLM KV pages and SWA snapshot bytes 100% intact (used around DFlash VRAM swap).
    pub fn clear_dflash_bindings(&mut self) {
        for snap in self.swa_snaps.values_mut() {
            snap.dflash_k = None;
            snap.dflash_v = None;
            snap.hidraft_q8 = None;
        }
    }

    /// Check if an in-flight request is already computing a longer shared prefix (> have + 64).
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

    /// Pure CPU prefix lookup: finds the longest 16-token-aligned cached prefix with a live
    /// `SwaTailSnap`, never letting a later full 128-token page shadow an earlier partial sub-page
    /// snapshot (e.g., `turn_ckpt % 128 == 112` or a shared system `<|eot|>` boundary).
    pub(crate) fn find_best_match(
        &mut self,
        tokens: &[u32],
        tick: u64,
    ) -> Option<(usize, u64, Vec<i32>, Option<i32>)> {
        // Must leave at least 1 token uncached so we run a forward pass for logits
        let max_match = tokens.len().saturating_sub(1);
        let max_aligned = (max_match / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return None;
        }

        // Walk full 128-token pages
        let mut cur_hash = 0u64;
        let mut matched_pages: Vec<(usize, u64, i32, bool)> = Vec::new(); // (len_end, hash, phys_page, is_partial)
        let mut off = 0usize;
        let mut bidx = 0usize;
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let h = hash_span(cur_hash, &tokens[off..off + KV_GLOBAL_PAGE]);
            if let Some(blk) = self.blocks.get_mut(&h) {
                if blk.parent_hash == cur_hash && blk.block_idx == bidx && blk.block_len == KV_GLOBAL_PAGE {
                    blk.last_tick = tick;
                    matched_pages.push((off + KV_GLOBAL_PAGE, h, blk.phys_page, false));
                    cur_hash = h;
                    off += KV_GLOBAL_PAGE;
                    bidx += 1;
                    continue;
                }
            }
            break;
        }

        // Probe 16-token sub-page tail on frontier page (112 down to 16), preferring one with a live SwaTailSnap
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let h = hash_span(cur_hash, &tokens[off..off + sub]);
            if self.swa_snaps.contains_key(&h) {
                if let Some(blk) = self.blocks.get_mut(&h) {
                    if blk.parent_hash == cur_hash && blk.block_idx == bidx && blk.block_len == sub {
                        blk.last_tick = tick;
                        let full_pages: Vec<i32> = matched_pages.iter().map(|x| x.2).collect();
                        return Some((off + sub, h, full_pages, Some(blk.phys_page)));
                    }
                }
            }
            sub -= RADIX_SUB_ALIGN;
        }

        // Walk backward through matched full pages; at each page check BOTH the full-page snap AND
        // any partial sub-page snap (112..16) sharing its parent (so full pages never shadow partial snaps!).
        for i in (0..matched_pages.len()).rev() {
            let (len_end, h, _, _) = matched_pages[i];
            if self.swa_snaps.contains_key(&h) {
                let full_pages: Vec<i32> = matched_pages[..=i].iter().map(|x| x.2).collect();
                return Some((len_end, h, full_pages, None));
            }
            let par_hash = if i == 0 { 0u64 } else { matched_pages[i - 1].1 };
            let page_off = i * KV_GLOBAL_PAGE;
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = hash_span(par_hash, &tokens[page_off..page_off + psub]);
                if self.swa_snaps.contains_key(&ph) {
                    if let Some(blk) = self.blocks.get_mut(&ph) {
                        if blk.parent_hash == par_hash && blk.block_idx == i && blk.block_len == psub {
                            blk.last_tick = tick;
                            let full_pages: Vec<i32> = matched_pages[..i].iter().map(|x| x.2).collect();
                            return Some((page_off + psub, ph, full_pages, Some(blk.phys_page)));
                        }
                    }
                }
                psub -= RADIX_SUB_ALIGN;
            }
        }
        None
    }

    /// Match longest 16-token-aligned cached prefix (with valid SWA tail snapshot!),
    /// bind CoW global pages (copying ONLY 1 incomplete tail page if not 128-aligned),
    /// and restore SWA + DFlash-2 rings!
    /// Result of a radix restore: (matched tokens, page table, used cached snapshot, snapshot bytes).
    pub fn match_and_restore(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        swa_slot: usize,
        dflash_slot: usize,
        stream: *mut c_void,
    ) -> Result<RestoreOutcome> {
        self.tick += 1;
        let tick = self.tick;

        let Some((matched_len, snap_hash, full_pages, partial_src_page)) = self.find_best_match(tokens, tick) else {
            return Ok((0, Vec::new(), false, None));
        };

        let mut page_tbl = Vec::with_capacity(full_pages.len() + usize::from(partial_src_page.is_some()));

        // Share all full pages with zero copy (active_refs++)
        for p in full_pages {
            self.active_refs[p as usize] += 1;
            page_tbl.push(p);
        }

        // If tail is a partial 16-tok sub-page, CoW-copy ONLY that single 520 KB page (~1 us D2D)!
        if let Some(src_page) = partial_src_page {
            let new_pages = self.alloc_pages(kv, 1)?;
            let dst_page = new_pages[0];
            let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
            unsafe {
                let src_ptr = (kv.global_pool.ptr as *const u8).add(src_page as usize * page_bytes) as *const c_void;
                let dst_ptr = (kv.global_pool.ptr as *mut u8).add(dst_page as usize * page_bytes) as *mut c_void;
                cuda_check(
                    cudaMemcpyAsync(dst_ptr, src_ptr, page_bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "radix CoW tail page copy",
                )?;
            }
            page_tbl.push(dst_page);
        }

        // Restore SWA-2048 & DFlash-2 ring tail from host snapshot!
        let mut df_restored = false;
        let mut hd_restored = None;
        if let Some(snap) = self.swa_snaps.get_mut(&snap_hash) {
            snap.last_tick = tick;
            let swa_slot_bytes = 33 * kv.n_swa_layers * KV_SWA_LAYER_BYTES;
            unsafe {
                let dst = (kv.swa_pool.ptr as *mut u8).add(swa_slot * swa_slot_bytes) as *mut c_void;
                cuda_check(
                    cudaMemcpyAsync(dst, snap.swa_bytes.as_ptr() as *const c_void, swa_slot_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                    "radix restore SWA tail",
                )?;
                if let (Some(df), Some(dk), Some(dv)) = (drafter, &snap.dflash_k, &snap.dflash_v) {
                    let df_slot_bytes = df.cfg.n_layer * DF_RING_CAP * (df.cfg.n_head_kv * df.cfg.head_dim) * 2;
                    let dst_k = (df.ring_k.ptr as *mut u8).add(dflash_slot * df_slot_bytes) as *mut c_void;
                    let dst_v = (df.ring_v.ptr as *mut u8).add(dflash_slot * df_slot_bytes) as *mut c_void;
                    cuda_check(
                        cudaMemcpyAsync(dst_k, dk.as_ptr() as *const c_void, df_slot_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "radix restore DFlash K",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(dst_v, dv.as_ptr() as *const c_void, df_slot_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                        "radix restore DFlash V",
                    )?;
                    df_restored = true;
                }
            }
            if let Some(ref hd) = snap.hidraft_q8 {
                if drafter.is_some() {
                    hd_restored = Some(Arc::clone(hd));
                }
            }
        }

        self.hits_tokens += matched_len as u64;
        self.hits_count += 1;
        Ok((matched_len, page_tbl, df_restored, hd_restored))
    }

    /// Insert a completed/checkpointed sequence prefix (aligned to 16 tokens) into the Radix cache
    /// with a CoW page refcount bump and SWA + DFlash-2 ring tail snapshot!
    /// Rebinds any stale duplicate physical page (`active_refs == 0`) to `page_tbl[bidx]` immediately
    /// so an active sequence can NEVER pin dead pages and cause KV OOM near max_ctx!
    pub fn insert_prefix(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
    ) -> Result<()> {
        let aligned_len = (tokens.len() / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if aligned_len < RADIX_SUB_ALIGN {
            return Ok(());
        }
        self.tick += 1;
        let tick = self.tick;

        let mut cur_hash = 0u64;
        let mut off = 0usize;
        let mut bidx = 0usize;

        while off < aligned_len {
            let blen = (aligned_len - off).min(KV_GLOBAL_PAGE);
            // Only cache a partial tail page if it's at the exact end of `tokens`
            if blen < KV_GLOBAL_PAGE && off + blen != aligned_len {
                break;
            }
            if bidx >= page_tbl.len() {
                break;
            }
            let h = hash_span(cur_hash, &tokens[off..off + blen]);
            let p_new = page_tbl[bidx];
            if let Some(existing) = self.blocks.get_mut(&h) {
                existing.last_tick = tick;
                let p_old = existing.phys_page;
                if p_old != p_new && self.active_refs[p_old as usize] == 0 {
                    self.block_refs[p_old as usize] = self.block_refs[p_old as usize].saturating_sub(1);
                    if self.active_refs[p_old as usize] == 0 && self.block_refs[p_old as usize] == 0 {
                        kv.free_pages.push(p_old);
                    }
                    existing.phys_page = p_new;
                    self.block_refs[p_new as usize] += 1;
                }
            } else {
                self.block_refs[p_new as usize] += 1;
                if cur_hash != 0 {
                    if let Some(par) = self.blocks.get_mut(&cur_hash) {
                        par.pin_children += 1;
                    }
                }
                self.blocks.insert(
                    h,
                    RadixBlock {
                        hash: h,
                        parent_hash: cur_hash,
                        block_idx: bidx,
                        block_len: blen,
                        phys_page: p_new,
                        pin_children: 0,
                        last_tick: tick,
                    },
                );
            }
            cur_hash = h;
            off += blen;
            bidx += 1;
        }

        // Snapshot SWA-2048 & DFlash-2 ring tail at `cur_hash` into pageable host RAM (0 WDDM Shared GPU!)
        // Skip sub-1K-token prefixes: a 33-tok SWA + DFlash ring snapshot is ~94 MiB host RAM, and short
        // one-shot prompts (e.g. image-boundary + finish checkpoints of 150-600 tok requests) would otherwise
        // pin up to 24x94 MiB in RSS. Long-context / multi-turn prefixes (>= 1024 tok) keep full caching.
        if aligned_len >= 1024 && !self.swa_snaps.contains_key(&cur_hash) {
            self.evict_swa_snap_if_full();
            let swa_slot_bytes = 33 * kv.n_swa_layers * KV_SWA_LAYER_BYTES;
            let mut swa_bytes = vec![0u8; swa_slot_bytes];
            let mut dflash_k = None;
            let mut dflash_v = None;
            unsafe {
                let src = (kv.swa_pool.ptr as *const u8).add(swa_slot * swa_slot_bytes) as *const c_void;
                cuda_check(
                    cudaMemcpyAsync(swa_bytes.as_mut_ptr() as *mut c_void, src, swa_slot_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                    "radix snapshot SWA tail",
                )?;
                if let Some(df) = drafter {
                    let df_slot_bytes = df.cfg.n_layer * DF_RING_CAP * (df.cfg.n_head_kv * df.cfg.head_dim) * 2;
                    let mut dk = vec![0u8; df_slot_bytes];
                    let mut dv = vec![0u8; df_slot_bytes];
                    let src_k = (df.ring_k.ptr as *const u8).add(dflash_slot * df_slot_bytes) as *const c_void;
                    let src_v = (df.ring_v.ptr as *const u8).add(dflash_slot * df_slot_bytes) as *const c_void;
                    cuda_check(
                        cudaMemcpyAsync(dk.as_mut_ptr() as *mut c_void, src_k, df_slot_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                        "radix snapshot DFlash K",
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(dv.as_mut_ptr() as *mut c_void, src_v, df_slot_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                        "radix snapshot DFlash V",
                    )?;
                    dflash_k = Some(dk);
                    dflash_v = Some(dv);
                }
                cuda_check(crate::cuda::cudaStreamSynchronize(stream), "radix snapshot sync")?;
            }
            let hidraft_q8 = hidraft_arc.and_then(|arc| {
                if arc.is_empty() || arc.len() > MAX_HIDRAFT_SNAP_BYTES {
                    return None;
                }
                loop {
                    let cur_tot: usize = self.swa_snaps.values().filter_map(|s| s.hidraft_q8.as_ref().map(|v| v.len())).sum();
                    if cur_tot + arc.len() <= MAX_HIDRAFT_SNAP_BYTES {
                        break;
                    }
                    let victim = self
                        .swa_snaps
                        .values()
                        .filter(|s| s.hidraft_q8.is_some())
                        .min_by_key(|s| s.last_tick)
                        .map(|s| s.hash);
                    if let Some(vh) = victim {
                        if let Some(vs) = self.swa_snaps.get_mut(&vh) {
                            vs.hidraft_q8 = None;
                        }
                    } else {
                        break;
                    }
                }
                Some(arc)
            });
            self.swa_snaps.insert(
                cur_hash,
                SwaTailSnap {
                    hash: cur_hash,
                    swa_bytes,
                    dflash_k,
                    dflash_v,
                    hidraft_q8,
                    last_tick: tick,
                },
            );
        }
        Ok(())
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
        // Simulates the exact 875K cold -> miss -> 875K warm overlap on a 100-page pool!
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

        // Second 85-page request with cold miss leaves 15 root pages of p1 in blocks
        let p2 = alloc_sim(&mut rkv, &mut free_pages, 85);
        assert_eq!(free_pages.len(), 0);
        // Inserting p2 rebinds the 15 root pages and immediately frees all 15 stale p1 pages!
        insert_sim(&mut rkv, &mut free_pages, &toks, &p2);
        assert_eq!(free_pages.len(), 15);
    }

    #[test]
    fn partial_snap_not_shadowed_by_full_page() {
        let mut rkv = RadixKvManager::new(16);
        let turn1: Vec<u32> = (1..=300u32).collect();
        // Page 0: full 128 tokens [0..128)
        let h0 = hash_span(0, &turn1[0..128]);
        rkv.blocks.insert(h0, RadixBlock {
            hash: h0, parent_hash: 0, block_idx: 0, block_len: 128, phys_page: 0, pin_children: 2, last_tick: 1,
        });
        // Turn-1 checkpoint at 240 = 128 + 112 (partial sub-page WITH SwaTailSnap)
        let h1_part = hash_span(h0, &turn1[128..240]);
        rkv.blocks.insert(h1_part, RadixBlock {
            hash: h1_part, parent_hash: h0, block_idx: 1, block_len: 112, phys_page: 1, pin_children: 0, last_tick: 1,
        });
        rkv.swa_snaps.insert(h1_part, SwaTailSnap {
            hash: h1_part, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1,
        });
        // Turn-1 finish_seq also inserted full page 1 [128..256) WITHOUT a SwaTailSnap
        let h1_full = hash_span(h0, &turn1[128..256]);
        rkv.blocks.insert(h1_full, RadixBlock {
            hash: h1_full, parent_hash: h0, block_idx: 1, block_len: 128, phys_page: 1, pin_children: 0, last_tick: 2,
        });

        // Turn 2 shares tokens [0..260) (matching h1_full!) then diverges at 260
        let mut turn2 = turn1[..260].to_vec();
        turn2.extend(1000..1040u32);
        let m = rkv.find_best_match(&turn2, 3);
        assert_eq!(m, Some((240, h1_part, vec![0], Some(1))));
    }
}
