//! Prefix lookup, CoW restore, and snapshot insertion. `find_best_match`
//! only returns prefixes backed by a live `SwaTailSnap`, so the unified
//! `SNAP_MIN_TOKENS` gate decides whether a 512..=1023-token turn
//! checkpoint can hit on the next turn.

use super::blocks::{hash_span, RadixBlock, RadixKvManager, RADIX_SUB_ALIGN};
use super::snaps::{SwaTailSnap, SNAP_MIN_TOKENS};
use crate::cuda::{
    cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::ffi::c_void;
use std::sync::Arc;

/// Result of a radix restore: (matched tokens, page table, used cached
/// snapshot, snapshot bytes).
pub type RestoreOutcome = (usize, Vec<i32>, bool, Option<Arc<Vec<u8>>>);

fn dflash_slot_bytes(df: &DFlash2Drafter) -> usize {
    df.cfg.n_layer * DF_RING_CAP * (df.cfg.n_head_kv * df.cfg.head_dim) * 2
}
fn capture_dflash_bytes(
    df: &DFlash2Drafter,
    dflash_slot: usize,
    stream: *mut c_void,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let bytes = dflash_slot_bytes(df);
    let mut dk = vec![0u8; bytes];
    let mut dv = vec![0u8; bytes];
    unsafe {
        let src_k = (df.ring_k.ptr as *const u8).add(dflash_slot * bytes) as *const c_void;
        let src_v = (df.ring_v.ptr as *const u8).add(dflash_slot * bytes) as *const c_void;
        cuda_check(
            cudaMemcpyAsync(dk.as_mut_ptr() as *mut c_void, src_k, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
            "radix snapshot DFlash K",
        )?;
        cuda_check(
            cudaMemcpyAsync(dv.as_mut_ptr() as *mut c_void, src_v, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
            "radix snapshot DFlash V",
        )?;
    }
    Ok((dk, dv))
}

impl RadixKvManager {
    /// Pure CPU prefix lookup: finds the longest 16-token-aligned cached
    /// prefix with a live `SwaTailSnap`, never letting a later full
    /// 128-token page shadow an earlier partial sub-page snapshot.
    pub(crate) fn find_best_match(
        &mut self,
        tokens: &[u32],
        tick: u64,
    ) -> Option<(usize, u64, Vec<i32>, Option<i32>)> {
        // Must leave at least 1 token uncached so we run a forward pass
        // for logits.
        let max_match = tokens.len().saturating_sub(1);
        let max_aligned = (max_match / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return None;
        }

        // Walk full 128-token pages.
        let mut cur_hash = 0u64;
        let mut matched_pages: Vec<(usize, u64, i32, bool)> = Vec::new();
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

        // Probe 16-token sub-page tail on frontier page, preferring one
        // with a live SwaTailSnap.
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

        // Walk backward through matched full pages; at each page check
        // BOTH the full-page snap AND any partial sub-page snap sharing
        // its parent.
        let mut saw_no_snap = false;
        for i in (0..matched_pages.len()).rev() {
            let (len_end, h, _, _) = matched_pages[i];
            if self.swa_snaps.contains_key(&h) {
                if saw_no_snap {
                    self.miss_no_snap += 1;
                }
                let full_pages: Vec<i32> = matched_pages[..=i].iter().map(|x| x.2).collect();
                return Some((len_end, h, full_pages, None));
            }
            saw_no_snap = true;
            let par_hash = if i == 0 { 0u64 } else { matched_pages[i - 1].1 };
            let page_off = i * KV_GLOBAL_PAGE;
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = hash_span(par_hash, &tokens[page_off..page_off + psub]);
                if self.swa_snaps.contains_key(&ph) {
                    if let Some(blk) = self.blocks.get_mut(&ph) {
                        if blk.parent_hash == par_hash && blk.block_idx == i && blk.block_len == psub {
                            blk.last_tick = tick;
                            self.miss_no_snap += 1;
                            let full_pages: Vec<i32> = matched_pages[..i].iter().map(|x| x.2).collect();
                            return Some((page_off + psub, ph, full_pages, Some(blk.phys_page)));
                        }
                    }
                }
                psub -= RADIX_SUB_ALIGN;
            }
        }
        if saw_no_snap {
            self.miss_no_snap += 1;
        }
        None
    }

    /// Match the longest cached prefix (with SWA tail snapshot), bind CoW
    /// global pages, and restore SWA + DFlash rings.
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

        let Some((matched_len, snap_hash, full_pages, partial_src_page)) =
            self.find_best_match(tokens, tick)
        else {
            return Ok((0, Vec::new(), false, None));
        };

        let mut page_tbl = Vec::with_capacity(full_pages.len() + usize::from(partial_src_page.is_some()));
        for p in full_pages {
            self.active_refs[p as usize] += 1;
            page_tbl.push(p);
        }
        if let Some(src_page) = partial_src_page {
            // Pin src_page before alloc_pages so evict_one_leaf cannot evict
            // snap_hash or recycle src_page as dst_page for a D2D self-copy.
            self.active_refs[src_page as usize] += 1;
            let dst_page = match self.alloc_pages(kv, 1) {
                Ok(new_pages) => new_pages[0],
                Err(e) => {
                    self.release_pages(kv, &[src_page]);
                    self.release_pages(kv, &page_tbl);
                    return Err(e);
                }
            };
            let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
            let copy_res = unsafe {
                let src_ptr = (kv.global_pool.ptr as *const u8)
                    .add(src_page as usize * page_bytes) as *const c_void;
                let dst_ptr = (kv.global_pool.ptr as *mut u8)
                    .add(dst_page as usize * page_bytes) as *mut c_void;
                cuda_check(
                    cudaMemcpyAsync(dst_ptr, src_ptr, page_bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "radix CoW tail page copy",
                )
            };
            self.release_pages(kv, &[src_page]);
            if let Err(e) = copy_res {
                self.release_pages(kv, &[dst_page]);
                self.release_pages(kv, &page_tbl);
                return Err(e);
            }
            page_tbl.push(dst_page);
        }

        let Some(snap) = self.swa_snaps.get_mut(&snap_hash) else {
            tracing::warn!(
                "radix match_and_restore: missing SwaTailSnap for hash {:#x}; returning clean miss",
                snap_hash
            );
            self.miss_no_snap += 1;
            self.release_pages(kv, &page_tbl);
            return Ok((0, Vec::new(), false, None));
        };
        let mut df_restored = false;
        let mut hd_restored = None;
        snap.last_tick = tick;
        let swa_slot_bytes = 33 * kv.n_swa_layers * kv.swa_layer_bytes;
        let restore_res: Result<()> = unsafe {
            let dst = (kv.swa_pool.ptr as *mut u8).add(swa_slot * swa_slot_bytes) as *mut c_void;
            cuda_check(
                cudaMemcpyAsync(dst, snap.swa_bytes.as_ptr() as *const c_void, swa_slot_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "radix restore SWA tail",
            )?;
            if let (Some(df), Some(dk), Some(dv)) = (drafter, &snap.dflash_k, &snap.dflash_v) {
                let df_slot_bytes = dflash_slot_bytes(df);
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
            Ok(())
        };
        if let Err(e) = restore_res {
            self.release_pages(kv, &page_tbl);
            return Err(e);
        }
        if let Some(ref hd) = snap.hidraft_q8 {
            if drafter.is_some() {
                hd_restored = Some(Arc::clone(hd));
            }
        }

        self.hits_tokens += matched_len as u64;
        self.hits_count += 1;
        Ok((matched_len, page_tbl, df_restored, hd_restored))
    }

    /// Insert a prefix as a non-turn snapshot (full-prompt/boundary/history).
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
        self.insert_prefix_impl(kv, drafter, tokens, page_tbl, swa_slot, dflash_slot, hidraft_arc, stream, false)
    }

    /// Insert a pre-`< |eot|>` turn checkpoint: the resulting snapshot is
    /// marked `turn_ckpt` so `SnapCache` evicts it last.
    pub fn insert_prefix_turn_ckpt(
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
        self.insert_prefix_impl(kv, drafter, tokens, page_tbl, swa_slot, dflash_slot, hidraft_arc, stream, true)
    }

    fn insert_prefix_impl(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
        is_turn_ckpt: bool,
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

        if aligned_len >= SNAP_MIN_TOKENS {
            if let Some(existing) = self.swa_snaps.get_mut(&cur_hash) {
                // First-wins upgrade: a snapshot taken before any DFlash
                // taps were seeded keeps its SWA/HiDraft bytes, but a
                // later pass with taps available fills the ring halves.
                let upgrade = existing.needs_dflash_upgrade(drafter.is_some());
                if is_turn_ckpt {
                    existing.turn_ckpt = true;
                }
                existing.last_tick = tick;
                if upgrade {
                    if let Some(df) = drafter {
                        let (dk, dv) = capture_dflash_bytes(df, dflash_slot, stream)?;
                        unsafe {
                            cuda_check(crate::cuda::cudaStreamSynchronize(stream), "radix dflash upgrade sync")?;
                        }
                        self.swa_snaps.upgrade_dflash(cur_hash, dk, dv);
                    }
                }
                return Ok(());
            }
            self.snapshot_tail(kv, drafter, cur_hash, swa_slot, dflash_slot, hidraft_arc, stream, tick, is_turn_ckpt)?;
        }
        Ok(())
    }

    fn snapshot_tail(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        cur_hash: u64,
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
        tick: u64,
        is_turn_ckpt: bool,
    ) -> Result<()> {
        let swa_slot_bytes = 33 * kv.n_swa_layers * kv.swa_layer_bytes;
        let mut swa_bytes = vec![0u8; swa_slot_bytes];
        let (dflash_k, dflash_v) = match drafter {
            Some(df) => {
                let (dk, dv) = capture_dflash_bytes(df, dflash_slot, stream)?;
                (Some(dk), Some(dv))
            }
            None => (None, None),
        };
        unsafe {
            let src = (kv.swa_pool.ptr as *const u8).add(swa_slot * swa_slot_bytes) as *const c_void;
            cuda_check(
                cudaMemcpyAsync(swa_bytes.as_mut_ptr() as *mut c_void, src, swa_slot_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                "radix snapshot SWA tail",
            )?;
            cuda_check(crate::cuda::cudaStreamSynchronize(stream), "radix snapshot sync")?;
        }
        let hd_cap = self.swa_snaps.hidraft_budget_bytes();
        let hidraft_q8 = hidraft_arc.and_then(|arc| {
            if arc.is_empty() || arc.len() > hd_cap {
                return None;
            }
            self.swa_snaps.make_room_for_hidraft(arc.len(), hd_cap);
            Some(arc)
        });
        self.swa_snaps.insert(SwaTailSnap {
            hash: cur_hash,
            swa_bytes,
            dflash_k,
            dflash_v,
            hidraft_q8,
            last_tick: tick,
            turn_ckpt: is_turn_ckpt,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::KV_GLOBAL_PAGE;

    fn snap_for(hash: u64) -> SwaTailSnap {
        SwaTailSnap {
            hash,
            swa_bytes: Vec::new(),
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: 1,
            turn_ckpt: false,
        }
    }

    #[test]
    fn partial_snap_not_shadowed_by_full_page() {
        let mut rkv = RadixKvManager::new(16);
        let turn1: Vec<u32> = (1..=300u32).collect();
        let h0 = hash_span(0, &turn1[0..128]);
        rkv.blocks.insert(h0, RadixBlock {
            hash: h0, parent_hash: 0, block_idx: 0, block_len: 128, phys_page: 0, pin_children: 2, last_tick: 1,
        });
        let h1_part = hash_span(h0, &turn1[128..240]);
        rkv.blocks.insert(h1_part, RadixBlock {
            hash: h1_part, parent_hash: h0, block_idx: 1, block_len: 112, phys_page: 1, pin_children: 0, last_tick: 1,
        });
        rkv.swa_snaps.insert(snap_for(h1_part));
        let h1_full = hash_span(h0, &turn1[128..256]);
        rkv.blocks.insert(h1_full, RadixBlock {
            hash: h1_full, parent_hash: h0, block_idx: 1, block_len: 128, phys_page: 1, pin_children: 0, last_tick: 2,
        });

        let mut turn2 = turn1[..260].to_vec();
        turn2.extend(1000..1040u32);
        let m = rkv.find_best_match(&turn2, 3);
        assert_eq!(m, Some((240, h1_part, vec![0], Some(1))));
    }

    #[test]
    fn swa_snap_hit_for_512_to_1023_token_turn_checkpoint() {
        // Regression for the 512-vs-1024 mismatch: a 600-token checkpoint
        // (below the old 1024 snap gate) must be findable via find_best_match.
        let mut rkv = RadixKvManager::new(16);
        let prompt: Vec<u32> = (1..=600u32).collect();
        let ckpt = 592usize; // (600 - 1) / 16 * 16
        let mut cur = 0u64;
        for bidx in 0..4usize {
            let start = bidx * KV_GLOBAL_PAGE;
            let h = hash_span(cur, &prompt[start..start + KV_GLOBAL_PAGE]);
            rkv.blocks.insert(h, RadixBlock {
                hash: h, parent_hash: cur, block_idx: bidx, block_len: KV_GLOBAL_PAGE,
                phys_page: bidx as i32, pin_children: 1, last_tick: 1,
            });
            cur = h;
        }
        let h_tail = hash_span(cur, &prompt[512..ckpt]);
        rkv.blocks.insert(h_tail, RadixBlock {
            hash: h_tail, parent_hash: cur, block_idx: 4, block_len: ckpt - 512,
            phys_page: 4, pin_children: 0, last_tick: 1,
        });
        let mut s = snap_for(h_tail);
        s.turn_ckpt = true;
        rkv.swa_snaps.insert(s);

        let mut next = prompt[..ckpt].to_vec();
        next.extend(9000..9030u32);
        assert_eq!(
            rkv.find_best_match(&next, 2),
            Some((ckpt, h_tail, vec![0, 1, 2, 3], Some(4))),
            "512..=1023 turn checkpoint must snapshot SWA and hit"
        );
    }
}
