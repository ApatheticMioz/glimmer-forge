//! Batch allocation and spilling for `RadixKvManager`.
//!
//! `alloc_pages_batch` reconciles disk acks once, then allocates
//! `n` pages without a per-page reconcile. Spilling inside a batch
//! builds the eligible-leaf frontier once and promotes parents as
//! their resident children leave, instead of rescanning `blocks`
//! (`O(|blocks|)`) for every spilled leaf.

use super::super::disk_tier::EnqueueSkip;
use super::{hash_span, BlockLoc, RadixKvManager, DISK_BACKPRESSURE_MAX_WAIT, DISK_BACKPRESSURE_SLICE};
use crate::cuda::{cudaStreamSynchronize, cuda_check};
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::{bail, Result};
use std::sync::Arc;

impl RadixKvManager {
    pub fn alloc_pages(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        self.reconcile_disk_acks();
        self.alloc_pages_no_reconcile(kv, n)
    }

    /// Allocate `n` pages with exactly one `reconcile_disk_acks` for
    /// the whole batch (warm restore pre-allocates `n_spilled` pages
    /// here instead of reconciling per page).
    pub(in crate::radix) fn alloc_pages_batch(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        self.reconcile_disk_acks();
        self.alloc_pages_no_reconcile(kv, n)
    }

    /// Allocate without reconciling; the caller must have reconciled
    /// (or deliberately skipped reconciling) already.
    pub(in crate::radix) fn alloc_pages_no_reconcile(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        while kv.free_pages.len() < n {
            let progressed = if self.ram_tier.is_enabled() || self.disk_tier.is_some() {
                self.spill_batch(kv, n - kv.free_pages.len()) || self.evict_one_leaf(kv)
            } else {
                self.evict_one_leaf(kv)
            };
            if !progressed {
                bail!("KV OOM even after radix eviction: need {}, free {}", n, kv.free_pages.len());
            }
        }
        let pages = kv.alloc_pages(n)?;
        for &p in &pages {
            self.active_refs[p as usize] = 1;
        }
        Ok(pages)
    }

    /// Spill up to `need` leaves, one `blocks` scan for the initial
    /// frontier. Spilling a leaf decrements its parent's
    /// `resident_children`; a parent reaching zero joins the frontier
    /// (in tick order), so a chain of `need` leaves is peeled with
    /// no rescans of `blocks`. Returns true if any leaf spilled.
    fn spill_batch(&mut self, kv: &mut PagedKvPool, need: usize) -> bool {
        if need == 0 || self.spill_ring.is_none() || self.spill_stream.is_none() {
            return false;
        }
        let mut frontier: Vec<(u64, u64, u64)> = self
            .blocks
            .values()
            .filter(|b| b.resident_children == 0 && b.loc.resident_page().is_some_and(|pg| self.active_refs[pg as usize] == 0))
            .map(|b| (b.last_tick, b.hash, b.parent_hash))
            .collect();
        let mut spilled_any = false;
        let mut spilled = 0usize;
        while spilled < need && !frontier.is_empty() {
            let pos = frontier
                .iter()
                .enumerate()
                .min_by_key(|(_, (t, hh, _))| (*t, *hh))
                .map(|(i, _)| i)
                .expect("frontier non-empty");
            let (_tick, h, parent_hash) = frontier.swap_remove(pos);
            let Some((p, block_idx, block_len)) = self.blocks.get(&h).and_then(|b| {
                (b.resident_children == 0 && b.loc.resident_page().is_some_and(|pg| self.active_refs[pg as usize] == 0))
                    .then(|| (b.loc.resident_page().unwrap(), b.block_idx, b.block_len))
            }) else {
                continue;
            };
            if self.spill_selected_leaf(kv, h, p, parent_hash, block_idx, block_len) {
                spilled_any = true;
                spilled += 1;
                if parent_hash != 0 {
                    if let Some(par) = self.blocks.get(&parent_hash) {
                        if par.resident_children == 0
                            && par.loc.resident_page().is_some_and(|pg| self.active_refs[pg as usize] == 0)
                            && !frontier.iter().any(|(_, fh, _)| *fh == parent_hash)
                        {
                            frontier.push((par.last_tick, par.hash, par.parent_hash));
                        }
                    }
                }
            }
        }
        spilled_any
    }

    /// Spill one pre-selected leaf. Re-validates eligibility so a
    /// frontier entry invalidated since the scan is a no-op, not a
    /// wrong-tier write.
    fn spill_selected_leaf(&mut self, kv: &mut PagedKvPool, h: u64, p: i32, parent_hash: u64, block_idx: usize, block_len: usize) -> bool {
        let still_eligible = self.blocks.get(&h).is_some_and(|b| {
            b.resident_children == 0 && b.loc == BlockLoc::Resident(p) && self.active_refs[p as usize] == 0
        });
        if !still_eligible || self.spill_ring.is_none() || self.spill_stream.is_none() {
            return false;
        }
        let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        let bytes: Vec<u8> = {
            let (Some(stream), Some(ring)) = (self.spill_stream, self.spill_ring.as_mut()) else { return false };
            let src = unsafe { (kv.global_pool.ptr as *const u8).add(p as usize * page_bytes) } as *const std::ffi::c_void;
            let slot = ring.next_slot();
            if slot.copy_to_pinned_async(src, page_bytes, stream).is_err() || cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix spill D2H sync").is_err() { return false; }
            slot.as_slice()[..page_bytes].to_vec()
        };

        let mut to_ram = false;
        let mut spilled = false;
        if self.ram_tier.is_enabled() && page_bytes <= self.ram_tier.budget_bytes() {
            let evicted = self.ram_tier.insert_page(h, &bytes, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16);
            if evicted.admitted && self.ram_tier.contains_page(h) {
                // Flip to `Ram` BEFORE forwarding so `ensure_ancestors_on_disk`
                // reads the Ram copy and never double-enqueues `h` as Resident.
                if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Ram(h); }
                self.forward_page_evictions(Some(kv), evicted);
                to_ram = true;
                spilled = true;
            } else {
                // `admitted == false` (all-pinned / over budget) or the entry
                // is gone: forward what was evicted, then fall back to disk.
                self.forward_page_evictions(Some(kv), evicted);
                if let Some(gen) = self.pending_disk_pages.get(&h).copied() { if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } spilled = true; }
                self.ram_tier.remove_page(h);
            }
        }
        if !spilled {
            let res = self.disk_tier.as_ref().map(|disk| {
                disk.wait_for_write_room(bytes.len(), DISK_BACKPRESSURE_SLICE, DISK_BACKPRESSURE_MAX_WAIT);
                disk.enqueue_page_tracked_ex(h, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16, Arc::from(bytes.as_slice()))
            });
            match res {
                Some(Ok(gen)) => { self.pending_disk_pages.insert(h, gen); if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } self.ensure_ancestors_on_disk(Some(kv), &[parent_hash]); }
                Some(Err(EnqueueSkip::Duplicate)) => { self.disk_persisted.insert(h); if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Disk(h); } }
                // Transient queue-full: park the payload and free the page
                // instead of returning false and spuriously OOM-ing `alloc_pages`.
                Some(Err(EnqueueSkip::Transient(_)))
                    if self.defer_disk_page(h, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16, bytes) =>
                {
                    if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::DeferredDisk(h); }
                }
                _ => return false, // no disk tier or unrecoverable: stay Resident
            }
        }

        // Snapshot companion: move an SWA snap out of `swa_snaps` so the
        // SnapCache does not evict it independently of the spilled page.
        if to_ram {
            if let Some(snap) = self.swa_snaps.remove(&h) {
                self.spill_snap_to_ram_tier(Some(kv), h, snap);
            }
        } else if self.swa_snaps.contains_key(&h) {
            // Disk-only: peek first; only drop the cache snap on `Some(gen)`
            // (or when a durable/pending snap already exists) so a failed
            // enqueue never discards it.
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) {
                self.swa_snaps.remove(&h);
            } else if let Some(swa) = self.swa_snaps.get_mut(&h).map(|s| Arc::<[u8]>::from(s.swa_bytes.as_slice())) {
                if let Some(disk) = self.disk_tier.as_ref() {
                    disk.wait_for_write_room(swa.len(), DISK_BACKPRESSURE_SLICE, DISK_BACKPRESSURE_MAX_WAIT);
                    if let Some(gen) = disk.enqueue_snap_tracked_at(h, block_idx as u32, swa) { self.pending_disk_snaps.insert(h, gen); self.swa_snaps.remove(&h); }
                }
            }
        }

        if parent_hash != 0 { if let Some(par) = self.blocks.get_mut(&parent_hash) { par.resident_children = par.resident_children.saturating_sub(1); } }
        let idx = p as usize;
        self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
        if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(p); }
        true

    }

    /// Check if an in-flight request is already computing a longer shared
    /// prefix (> have + 64). Single pass over `tokens` in 128-token
    /// chunks: all checkpoints are sorted once, then each chunk is
    /// hashed once while every checkpoint ending in that chunk is
    /// checked against the incremental chain hash. A mid-chunk
    /// checkpoint is verified from the pre-chunk hash without
    /// re-walking tokens, so the whole check is O(P) for any number
    /// of checkpoints (was O(P) per checkpoint).
    pub fn should_defer_for_inflight(&self, tokens: &[u32], have_matched: usize) -> bool {
        let threshold = have_matched.saturating_add(64);
        if tokens.len() <= threshold {
            return false;
        }
        let mut wanted: Vec<(usize, u64)> = self
            .in_flight
            .iter()
            .flat_map(|inf| inf.prefix_hashes.iter().copied())
            .filter(|&(len, _)| len > threshold && len <= tokens.len())
            .collect();
        if wanted.is_empty() {
            return false;
        }
        wanted.sort_unstable_by_key(|&(len, _)| len);
        let mut cur = 0u64;
        let mut off = 0usize;
        let mut idx = 0usize;
        while off < tokens.len() {
            while idx < wanted.len() && wanted[idx].0 == off {
                if wanted[idx].1 == cur {
                    return true;
                }
                idx += 1;
            }
            let chunk_end = (off + KV_GLOBAL_PAGE).min(tokens.len());
            while idx < wanted.len() && wanted[idx].0 <= chunk_end {
                let len = wanted[idx].0;
                if hash_span(cur, &tokens[off..len]) == wanted[idx].1 {
                    return true;
                }
                idx += 1;
            }
            cur = hash_span(cur, &tokens[off..chunk_end]);
            off = chunk_end;
        }
        false
    }
}

#[cfg(test)]
#[path = "blocks_alloc_tests.rs"]
mod tests;
