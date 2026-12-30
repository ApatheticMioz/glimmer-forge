//! Prefix lookup, CoW restore, and snapshot insertion. `find_best_match`
//! only returns prefixes backed by a snapshot in any tier (`swa_snaps`,
//! RAM tier, or a disk SWA-only snap), so the `SNAP_MIN_TOKENS` gate
//! (lower for `SnapTier::System`) decides whether a checkpoint hits.

use super::blocks::{hash_span, BlockLoc, RadixBlock, RadixKvManager, RADIX_SUB_ALIGN};
use super::disk_tier::DiskRead;
use super::snaps::{SnapTier, SwaTailSnap, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS};
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::Result;
use rustc_hash::FxHashSet;
use std::ffi::c_void;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_64;

/// Result of a radix restore: (matched tokens, page table, used cached
/// snapshot, snapshot bytes).
pub type RestoreOutcome = (usize, Vec<i32>, bool, Option<Arc<Vec<u8>>>);

/// Bounded `match_and_restore` checkpoint retries after a dead spilled page.
const MAX_RESTORE_RETRIES: usize = 8;

/// `find_best_match` result: (matched tokens, snap hash, full 128-token
/// pages, partial sub-page snap), or `None` when no snapshot backs a prefix.
type BestMatch = Option<(usize, u64, Vec<(u64, BlockLoc)>, Option<(u64, BlockLoc)>)>;

fn dflash_slot_bytes(df: &DFlash2Drafter) -> usize {
    df.cfg.n_layer * crate::dflash::DF_RING_CAP * (df.cfg.n_head_kv * df.cfg.head_dim) * 2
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
        cuda_check(cudaMemcpyAsync(dk.as_mut_ptr() as *mut c_void, src_k, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "radix snapshot DFlash K")?;
        cuda_check(cudaMemcpyAsync(dv.as_mut_ptr() as *mut c_void, src_v, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream), "radix snapshot DFlash V")?;
    }
    Ok((dk, dv))
}

/// Owned snapshot payload resolved from whichever tier holds it.
pub(super) struct ResolvedSnap {
    pub(super) swa_bytes: Vec<u8>,
    pub(super) dflash_k: Option<Vec<u8>>,
    pub(super) dflash_v: Option<Vec<u8>>,
    pub(super) hidraft_q8: Option<Arc<Vec<u8>>>,
    pub(super) from_disk: bool,
}

enum SnapResolution {
    Found((ResolvedSnap, &'static str)),
    Missing,
    Transient,
}

/// A `find_best_match` hit whose snapshot actually loaded.
pub(super) struct ResolvedMatch {
    pub(super) matched_len: usize,
    pub(super) full_pages: Vec<(u64, BlockLoc)>,
    pub(super) partial: Option<(u64, BlockLoc)>,
    pub(super) resolved: ResolvedSnap,
    pub(super) snap_tier: &'static str, // snap_cache | ram | disk
}

fn prefix_1k_hash(tokens: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(tokens.len().min(1024) * 4);
    for &t in &tokens[..tokens.len().min(1024)] { bytes.extend_from_slice(&t.to_le_bytes()); }
    xxh3_64(&bytes)
}

/// `warn!` whenever a restore failed, or when the structural KV-page
/// chain runs at least 4096 tokens past what was actually restored —
/// partial snap loss (29K -> 6.8K, 246K -> 32K) is a cache bug, not a
/// client prompt change, and must not hide at `debug!` level.
pub(super) fn restore_diag_is_warn(restore_failed: bool, longest_structural_tokens: usize, restored_tokens: usize) -> bool {
    restore_failed || longest_structural_tokens >= restored_tokens.saturating_add(4096)
}

/// Single-line per-request restore diagnostics; see
/// `restore_diag_is_warn` for the warn/debug decision.
fn emit_restore_diag(prompt_len: usize, longest_structural_tokens: usize, selected_ckpt_pos: usize, snap_tier: &str, restored_tokens: usize, reject_reason: &str, prefix_1k_hash: u64, restore_failed: bool) {
    let fields = (prompt_len, longest_structural_tokens, selected_ckpt_pos, snap_tier, restored_tokens, reject_reason);
    if restore_diag_is_warn(restore_failed, longest_structural_tokens, restored_tokens) {
        tracing::warn!(prompt_len = fields.0, longest_structural_tokens = fields.1, selected_ckpt_pos = fields.2, snap_tier = fields.3, restored_tokens = fields.4, reject_reason = fields.5, prefix_1k_hash = format!("{prefix_1k_hash:016x}"), "radix prefix restore");
    } else {
        tracing::debug!(prompt_len = fields.0, longest_structural_tokens = fields.1, selected_ckpt_pos = fields.2, snap_tier = fields.3, restored_tokens = fields.4, reject_reason = fields.5, prefix_1k_hash = format!("{prefix_1k_hash:016x}"), "radix prefix restore");
    }
}

impl RadixKvManager {
    /// True when a snapshot for `h` exists in any tier.
    pub(crate) fn has_any_snap(&self, h: u64) -> bool { self.swa_snaps.contains_key(&h) || self.ram_tier.contains_snap(h) || self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) }

    /// Pure CPU prefix lookup: finds the longest 16-token-aligned cached
    /// prefix with a snapshot in any tier, never letting a later full
    /// 128-token page shadow an earlier partial sub-page snapshot.
    /// Deepest 16-token-aligned prefix whose radix KV-page chain is
    /// intact (`Resident`, `Ram`, or `Disk` — the block is present in
    /// `blocks`), with no snapshot requirement. This is the diagnostic
    /// ground truth for `find_and_resolve_snap`: a value far above the
    /// snap-backed match means snaps were lost, not that the prompt
    /// changed.
    pub(super) fn structural_prefix_len(&mut self, tokens: &[u32]) -> usize {
        self.reconcile_disk_acks();
        let max_match = tokens.len().saturating_sub(1);
        let max_aligned = (max_match / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return 0;
        }
        let mut cur_hash = 0u64;
        let mut off = 0usize;
        let mut bidx = 0usize;
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let h = hash_span(cur_hash, &tokens[off..off + KV_GLOBAL_PAGE]);
            if !self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == KV_GLOBAL_PAGE) {
                break;
            }
            cur_hash = h;
            off += KV_GLOBAL_PAGE;
            bidx += 1;
        }
        // Sub-page tail on the frontier page, deepest first — mirrors
        // the `find_best_match` probe minus the `has_any_snap` gate.
        let mut longest = off;
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let h = hash_span(cur_hash, &tokens[off..off + sub]);
            if self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == sub) {
                longest = off + sub;
                break;
            }
            sub -= RADIX_SUB_ALIGN;
        }
        longest
    }

    pub(crate) fn find_best_match(&mut self, tokens: &[u32], tick: u64, max_match_tokens: Option<usize>) -> BestMatch {
        self.reconcile_disk_acks();
        // Leave at least 1 token uncached for a forward pass; an explicit
        // cap (restore retry) lands on the deepest checkpoint at or below it.
        let mut max_match = tokens.len().saturating_sub(1);
        if let Some(cap) = max_match_tokens { max_match = max_match.min(cap); }
        let max_aligned = (max_match / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return None;
        }

        // Walk full 128-token pages across Resident | Ram | Disk.
        let mut cur_hash = 0u64;
        let mut matched_pages: Vec<(usize, u64, BlockLoc)> = Vec::new();
        let mut off = 0usize;
        let mut bidx = 0usize;
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let h = hash_span(cur_hash, &tokens[off..off + KV_GLOBAL_PAGE]);
            let loc = self.blocks.get(&h).and_then(|b| {
                (b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == KV_GLOBAL_PAGE).then_some(b.loc)
            });
            if let Some(loc) = loc {
                if let Some(blk) = self.blocks.get_mut(&h) {
                    blk.last_tick = tick;
                }
                matched_pages.push((off + KV_GLOBAL_PAGE, h, loc));
                cur_hash = h;
                off += KV_GLOBAL_PAGE;
                bidx += 1;
                continue;
            }
            break;
        }

        // Probe 16-token sub-page tail on the frontier page.
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let h = hash_span(cur_hash, &tokens[off..off + sub]);
            if self.has_any_snap(h) {
                let loc = self.blocks.get(&h).and_then(|b| {
                    (b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == sub).then_some(b.loc)
                });
                if let Some(loc) = loc {
                    if let Some(blk) = self.blocks.get_mut(&h) {
                        blk.last_tick = tick;
                    }
                    let full_pages: Vec<(u64, BlockLoc)> =
                        matched_pages.iter().map(|x| (x.1, x.2)).collect();
                    return Some((off + sub, h, full_pages, Some((h, loc))));
                }
            }
            sub -= RADIX_SUB_ALIGN;
        }

        // Walk backward: full-page snap, else partial snap sharing parent.
        let mut saw_no_snap = false;
        for i in (0..matched_pages.len()).rev() {
            let (len_end, h, _) = matched_pages[i];
            if self.has_any_snap(h) {
                if saw_no_snap {
                    self.miss_no_snap += 1;
                }
                let full_pages: Vec<(u64, BlockLoc)> =
                    matched_pages[..=i].iter().map(|x| (x.1, x.2)).collect();
                return Some((len_end, h, full_pages, None));
            }
            saw_no_snap = true;
            let par_hash = if i == 0 { 0u64 } else { matched_pages[i - 1].1 };
            let page_off = i * KV_GLOBAL_PAGE;
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = hash_span(par_hash, &tokens[page_off..page_off + psub]);
                if self.has_any_snap(ph) {
                    let loc = self.blocks.get(&ph).and_then(|b| {
                        (b.parent_hash == par_hash && b.block_idx == i && b.block_len == psub).then_some(b.loc)
                    });
                    if let Some(loc) = loc {
                        if let Some(blk) = self.blocks.get_mut(&ph) {
                            blk.last_tick = tick;
                        }
                        self.miss_no_snap += 1;
                        let full_pages: Vec<(u64, BlockLoc)> =
                            matched_pages[..i].iter().map(|x| (x.1, x.2)).collect();
                        return Some((page_off + psub, ph, full_pages, Some((ph, loc))));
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

    /// Release pins / allocated pages when a restore fails midway.
    /// `remaining` holds pre-pinned Resident pages beyond the failure
    /// index (not yet in `page_tbl`) so their `active_refs` never leak.
    fn rollback_restore(&mut self, kv: &mut PagedKvPool, page_tbl: &[i32], pinned: Option<i32>, extra: Option<i32>, remaining: &[i32], pending_staging: &mut Vec<Vec<u8>>, stream: *mut c_void) -> Result<()> {
        // Coalesced sync: finish every staged spilled-page H2D before any
        // page is released, so no host staging is dropped mid-DMA. Empty
        // pending (all-Resident warm path) pays no sync at all.
        let sync_res = if pending_staging.is_empty() { Ok(()) } else { let res = cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore spilled page sync"); pending_staging.clear(); res };
        self.release_pages(kv, page_tbl);
        if let Some(p) = pinned { self.release_pages(kv, &[p]); }
        if let Some(p) = extra { self.release_pages(kv, &[p]); }
        self.release_pages(kv, remaining);
        sync_res
    }

    /// H2D one spilled (Ram/Disk) page into a fresh page and rebind it.
    fn restore_spilled_page(&mut self, kv: &mut PagedKvPool, h: u64, page_bytes: usize, stream: *mut c_void, pending_staging: &mut Vec<Vec<u8>>) -> Result<Option<i32>> {
        // `read_page_ex` serves in-flight payloads first, before commit.
        let bytes = match self.blocks.get(&h).map(|b| b.loc) {
            Some(BlockLoc::Ram(rh)) => match self.ram_tier.get_page_checked(rh, page_bytes) {
                Some(bytes) if bytes.len() == page_bytes => Some(bytes),
                _ => { self.prune_spilled_block(h); None }
            },
            Some(BlockLoc::Disk(dh)) | Some(BlockLoc::PendingDisk { hash: dh, .. }) => match self
                .disk_tier.as_ref().map(|d| d.read_page_ex(dh, page_bytes))
            {
                Some(DiskRead::Hit(bytes)) if bytes.len() == page_bytes => Some(bytes),
                // Transient lock: return `None` without pruning, discarding
                // disk state, or enqueueing a delete — the file may still
                // be valid once the lock clears.
                Some(DiskRead::Transient) => None,
                _ => {
                    self.disk_persisted.remove(&h);
                    self.disk_snaps.remove(&h);
                    self.prune_spilled_block(h);
                    None
                }
            },
            _ => None,
        };
        let Some(bytes) = bytes else { return Ok(None) }; if bytes.len() != page_bytes { return Ok(None); }
        let dst = self.alloc_pages(kv, 1)?[0];
        let copy_res = unsafe {
            let dst_ptr = (kv.global_pool.ptr as *mut u8).add(dst as usize * page_bytes) as *mut c_void;
            cuda_check(
                cudaMemcpyAsync(dst_ptr, bytes.as_ptr() as *const c_void, page_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "radix restore spilled page",
            )
        };
        if let Err(e) = copy_res {
            // `dst` was never added to the caller's page_tbl: release it here.
            self.release_pages(kv, &[dst]);
            return Err(e);
        }
        let parent_hash = self.blocks.get(&h).map(|b| b.parent_hash);
        // `block_refs` increments only inside the `get_mut` arm: if the
        // block vanished during `alloc_pages`, sync `stream` before
        // releasing `dst` and dropping `bytes` so VRAM is never reused
        // while the spilled-page H2D is still in flight.
        if let Some(blk) = self.blocks.get_mut(&h) {
            // `bytes` is a local pageable copy: hand it to the caller, which
            // keeps it alive until its single coalesced sync. Do not sync
            // per page — a 1K-4K restore would pay one sync per spilled page.
            pending_staging.push(bytes);
            blk.loc = BlockLoc::Resident(dst);
            self.block_refs[dst as usize] += 1;
        } else {
            let sync_res = cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore vanished block sync");
            drop(bytes);
            self.release_pages(kv, &[dst]);
            sync_res?;
            return Ok(None);
        }
        if let Some(ph) = parent_hash.filter(|&ph| ph != 0) {
            if let Some(par) = self.blocks.get_mut(&ph) { par.resident_children += 1; }
        }
        Ok(Some(dst))
    }

    /// Resolve `snap_hash` from whichever tier holds it. Missing/Corrupt
    /// drops ghost entries; a `Transient` disk read drops nothing.
    fn resolve_snap(&mut self, snap_hash: u64, tick: u64, swa_slot_bytes: usize) -> SnapResolution {
        if let Some(snap) = self.swa_snaps.get_mut(&snap_hash) {
            snap.last_tick = tick;
            return SnapResolution::Found((ResolvedSnap { swa_bytes: snap.swa_bytes.clone(), dflash_k: snap.dflash_k.clone(), dflash_v: snap.dflash_v.clone(), hidraft_q8: snap.hidraft_q8.clone(), from_disk: false }, "snap_cache"));
        }
        if self.ram_tier.contains_snap(snap_hash) {
            return match self.ram_tier.get_snap(snap_hash) {
                Some(e) => SnapResolution::Found((ResolvedSnap { swa_bytes: e.swa_bytes.to_vec(), dflash_k: e.dflash_k.as_deref().map(<[u8]>::to_vec), dflash_v: e.dflash_v.as_deref().map(<[u8]>::to_vec), hidraft_q8: None, from_disk: false }, "ram")),
                None => { self.ram_tier.remove_snap(snap_hash); SnapResolution::Missing }
            };
        }
        if self.disk_snaps.contains(&snap_hash) || self.pending_disk_snaps.contains_key(&snap_hash) {
            // `read_snap_ex` serves in-flight payloads first, so a pending
            // snap is readable before its writer commit lands.
            return match self.disk_tier.as_ref().map(|disk| disk.read_snap_ex(snap_hash, swa_slot_bytes)) {
                Some(DiskRead::Hit(bytes)) => SnapResolution::Found((ResolvedSnap { swa_bytes: bytes, dflash_k: None, dflash_v: None, hidraft_q8: None, from_disk: true }, "disk")),
                Some(DiskRead::Transient) => SnapResolution::Transient,
                _ => { self.disk_snaps.remove(&snap_hash); self.pending_disk_snaps.remove(&snap_hash); SnapResolution::Missing }
            };
        }
        SnapResolution::Missing
    }
    /// `find_best_match` + `resolve_snap`, retrying at the next earlier
    /// surviving checkpoint when a later snap is a ghost. Returns the
    /// match (or `None`), the longest *structural* prefix (snap-
    /// independent, from `structural_prefix_len`, never the snap-
    /// filtered match length), and the reject reason for the final
    /// attempt.
    pub(super) fn find_and_resolve_snap(&mut self, tokens: &[u32], tick: u64, swa_slot_bytes: usize, max_match_tokens: Option<usize>) -> (Option<ResolvedMatch>, usize, &'static str) {
        let mut rejected: FxHashSet<u64> = FxHashSet::default();
        let mut longest = self.structural_prefix_len(tokens);
        loop {
            let Some((matched_len, snap_hash, full_pages, partial)) = self.find_best_match(tokens, tick, max_match_tokens) else {
                return (None, longest, if longest == 0 { "no_snap_match" } else { "snap_missing" });
            };
            if rejected.contains(&snap_hash) { return (None, longest, "snap_missing"); }
            longest = longest.max(matched_len);
            match self.resolve_snap(snap_hash, tick, swa_slot_bytes) {
                SnapResolution::Found((resolved, snap_tier)) => return (Some(ResolvedMatch { matched_len, full_pages, partial, resolved, snap_tier }), longest, "ok"),
                SnapResolution::Transient => return (None, longest, "transient"),
                SnapResolution::Missing => { rejected.insert(snap_hash); self.miss_no_snap += 1; self.disk_snaps.remove(&snap_hash); }
            }
        }
    }

    /// Pin every planned page before any `alloc_pages` call: `Resident`
    /// via `active_refs`, `Ram` via `ram_tier.pin_page`. Returns the Ram
    /// hashes to unpin on every exit path plus the partial Resident pin.
    fn pin_restore_pages(&mut self, full_pages: &[(u64, BlockLoc)], partial: Option<(u64, BlockLoc)>) -> (Vec<u64>, Option<i32>) {
        let mut ram_pins: Vec<u64> = Vec::new();
        for (h, loc) in full_pages.iter().chain(partial.iter()) {
            match *loc {
                BlockLoc::Resident(p) => self.active_refs[p as usize] += 1,
                BlockLoc::Ram(h) => { self.ram_tier.pin_page(h); ram_pins.push(h); }
                _ => {}
            }
            let _ = h;
        }
        let pinned_partial = partial.and_then(|(_, loc)| if let BlockLoc::Resident(p) = loc { Some(p) } else { None });
        (ram_pins, pinned_partial)
    }

    fn unpin_ram_pins(&mut self, hashes: &[u64]) {
        for &h in hashes { self.ram_tier.unpin_page(h); }
    }

    /// Match the longest cached prefix (with SWA tail snapshot), bind CoW
    /// global pages, and restore SWA + DFlash rings. A dead spilled page
    /// retries from the deepest surviving earlier checkpoint, bounded by
    /// `MAX_RESTORE_RETRIES`; every pin is released on exit.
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
        let prompt_len = tokens.len();
        let p1k = prefix_1k_hash(tokens);
        let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        let swa_slot_bytes = 33 * kv.n_swa_layers * kv.swa_layer_bytes;
        let mut max_match_tokens: Option<usize> = None;
        let mut retry_attempt = 0usize;
        'restore_retry: loop {
        // Snap resolution is verified before pinning/allocating; a ghost
        // snap falls back to an earlier checkpoint inside this helper.
        let (found, longest_structural_tokens, reject_reason) = self.find_and_resolve_snap(tokens, tick, swa_slot_bytes, max_match_tokens);
        let Some(found) = found else {
            emit_restore_diag(prompt_len, longest_structural_tokens, 0, "none", 0, reject_reason, p1k, reject_reason != "no_snap_match");
            return Ok((0, Vec::new(), false, None));
        };
        let matched_len = found.matched_len;
        let full_pages = found.full_pages;
        let partial = found.partial;
        let resolved = found.resolved;
        let snap_tier = found.snap_tier;
        let selected_ckpt_pos = matched_len;
        let diag = |restored: usize, reason: &str, failed: bool| emit_restore_diag(prompt_len, longest_structural_tokens, selected_ckpt_pos, snap_tier, restored, reason, p1k, failed);
        let (ram_pins, pinned_partial_init) = self.pin_restore_pages(&full_pages, partial);
        let mut pinned_partial = pinned_partial_init;
        // Host staging for every spilled-page H2D in this attempt, kept
        // alive until the single coalesced sync (success or rollback).
        let mut pending_staging: Vec<Vec<u8>> = Vec::new();

        // Full pages in order: resident go straight in, spilled restored.
        let mut page_tbl: Vec<i32> = Vec::with_capacity(full_pages.len() + usize::from(partial.is_some()));
        for (i, (_, loc)) in full_pages.iter().enumerate() {
            match *loc {
                BlockLoc::Resident(p) => page_tbl.push(p),
                BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } => {
                    let h = match *loc {
                        BlockLoc::Ram(h) | BlockLoc::Disk(h) => h,
                        BlockLoc::PendingDisk { hash, .. } => hash,
                        _ => unreachable!(),
                    };
                    match self.restore_spilled_page(kv, h, page_bytes, stream, &mut pending_staging) {
                        Ok(Some(dst)) => page_tbl.push(dst),
                        Ok(None) => {
                            let planned_loc = *loc;
                            let current_loc = self.blocks.get(&h).map(|b| b.loc);
                            let last_drop_reason = self.disk_tier.as_ref().and_then(|d| d.last_drop_reason());
                            let terminal = i == 0 || retry_attempt >= MAX_RESTORE_RETRIES;
                            if terminal {
                                tracing::warn!(missing_page_idx = i, ?planned_loc, ?current_loc, ?last_drop_reason, retry_attempt, "radix restore spilled page missing");
                            } else {
                                tracing::debug!(missing_page_idx = i, ?planned_loc, ?current_loc, ?last_drop_reason, retry_attempt, "radix restore spilled page missing; retrying at earlier checkpoint");
                            }
                            let remaining: Vec<i32> = full_pages[i + 1..].iter().filter_map(|(_, loc)| loc.resident_page()).collect();
                            let rollback_res = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &remaining, &mut pending_staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            if let Err(e) = rollback_res { diag(0, "restore_error", true); return Err(e); }
                            self.miss_no_snap += 1;
                            if terminal { diag(0, "spilled_page_missing", true); return Ok((0, Vec::new(), false, None)); }
                            retry_attempt += 1;
                            max_match_tokens = Some(i * KV_GLOBAL_PAGE);
                            continue 'restore_retry;
                        }
                        Err(e) => {
                            let remaining: Vec<i32> = full_pages[i + 1..].iter().filter_map(|(_, loc)| loc.resident_page()).collect();
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &remaining, &mut pending_staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    }
                }
            }
        }

        // 4. Partial tail.
        if let Some((ph, loc)) = partial {
            match loc {
                BlockLoc::Resident(src_page) => {
                    let dst_page = match self.alloc_pages(kv, 1) {
                        Ok(v) => v[0],
                        Err(e) => {
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    };
                    let copy_res = unsafe {
                        let src_ptr = (kv.global_pool.ptr as *const u8).add(src_page as usize * page_bytes) as *const c_void;
                        let dst_ptr = (kv.global_pool.ptr as *mut u8).add(dst_page as usize * page_bytes) as *mut c_void;
                        cuda_check(
                            cudaMemcpyAsync(dst_ptr, src_ptr, page_bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                            "radix CoW tail page copy",
                        )
                    };
                    if let Some(p) = pinned_partial.take() {
                        self.release_pages(kv, &[p]);
                    }
                    if let Err(e) = copy_res {
                        let _ = self.rollback_restore(kv, &page_tbl, None, Some(dst_page), &[], &mut pending_staging, stream);
                        self.unpin_ram_pins(&ram_pins);
                        diag(0, "restore_error", true);
                        return Err(e);
                    }
                    page_tbl.push(dst_page);
                }
                BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } => {
                    match self.restore_spilled_page(kv, ph, page_bytes, stream, &mut pending_staging) {
                        Ok(Some(dst)) => page_tbl.push(dst),
                        Ok(None) => {
                            tracing::debug!(missing_page_idx = full_pages.len(), planned_loc = ?loc, current_loc = ?self.blocks.get(&ph).map(|b| b.loc), last_drop_reason = ?self.disk_tier.as_ref().and_then(|d| d.last_drop_reason()), retry_attempt, "radix restore partial spilled page missing; retrying at full-page checkpoint");
                            let rollback_res = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            if let Err(e) = rollback_res { diag(0, "restore_error", true); return Err(e); }
                            self.miss_no_snap += 1;
                            if retry_attempt >= MAX_RESTORE_RETRIES { diag(0, "spilled_page_missing", true); return Ok((0, Vec::new(), false, None)); }
                            retry_attempt += 1;
                            max_match_tokens = Some(full_pages.len() * KV_GLOBAL_PAGE);
                            continue 'restore_retry;
                        }
                        Err(e) => {
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    }
                }
            }
        }

        // Validate every payload length before any H2D copy; a short
        // snap is corruption, not a retryable checkpoint gap.
        let df_bad = if let Some(df) = drafter {
            let n = dflash_slot_bytes(df);
            resolved.dflash_k.as_ref().is_some_and(|dk| dk.len() != n)
                || resolved.dflash_v.as_ref().is_some_and(|dv| dv.len() != n)
        } else { false };
        if resolved.swa_bytes.len() != swa_slot_bytes || df_bad {
            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
            self.unpin_ram_pins(&ram_pins);
            diag(0, "snap_length_mismatch", true);
            return Ok((0, Vec::new(), false, None));
        }
        // SWA tail (+ DFlash if present; disk snaps are SWA-only).
        let mut df_restored = false;
        let restore_res: Result<()> = unsafe {
            if swa_slot_bytes > 0 {
                let dst = (kv.swa_pool.ptr as *mut u8).add(swa_slot * swa_slot_bytes) as *mut c_void;
                cuda_check(
                    cudaMemcpyAsync(dst, resolved.swa_bytes.as_ptr() as *const c_void, swa_slot_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                    "radix restore SWA tail",
                )?;
            }
            if let (Some(df), Some(dk), Some(dv)) = (drafter, &resolved.dflash_k, &resolved.dflash_v) {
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
            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
            self.unpin_ram_pins(&ram_pins);
            diag(0, "restore_error", true);
            return Err(e);
        }
        // One final sync covers all spilled-page + SWA/DFlash H2Ds; it
        // frees `pending_staging` (and `resolved`) only once DMA is done.
        // Empty pending: skip — the all-Resident path needs no sync.
        if !pending_staging.is_empty() {
            if let Err(e) = cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore spilled page sync") {
                pending_staging.clear();
                let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &mut pending_staging, stream);
                self.unpin_ram_pins(&ram_pins);
                diag(0, "restore_error", true);
                return Err(e);
            }
            pending_staging.clear();
        }
        self.unpin_ram_pins(&ram_pins);
        let hd_restored = if !resolved.from_disk && drafter.is_some() { resolved.hidraft_q8 } else { None };
        self.hits_tokens += matched_len as u64;
        self.hits_count += 1;
        diag(matched_len, "ok", false);
        return Ok((matched_len, page_tbl, df_restored, hd_restored));
        } // end 'restore_retry loop (retries only via `continue 'restore_retry`)
    }

    /// Insert with an explicit tier via the engine's KV pool/stream.
    pub fn insert_prefix_with_tier(&mut self, eng: &mut GlimmerEngine, drafter: Option<&DFlash2Drafter>, tokens: &[u32], page_tbl: &[i32], swa_slot: usize, df_slot: Option<usize>, hidraft_arc: Option<Arc<Vec<u8>>>, tier: SnapTier) -> Result<()> {
        self.insert_prefix_impl(&mut eng.kv, drafter, tokens, page_tbl, swa_slot, df_slot.unwrap_or(0), hidraft_arc, eng.stream.raw, tier)
    }

    /// Insert a prefix as a snapshot without `keep` (full-prompt/boundary/history).
    pub fn insert_prefix(&mut self, kv: &mut PagedKvPool, drafter: Option<&DFlash2Drafter>, tokens: &[u32], page_tbl: &[i32], swa_slot: usize, dflash_slot: usize, hidraft_arc: Option<Arc<Vec<u8>>>, stream: *mut c_void) -> Result<()> {
        self.insert_prefix_impl(kv, drafter, tokens, page_tbl, swa_slot, dflash_slot, hidraft_arc, stream, SnapTier::Reply)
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
        tier: SnapTier,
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
            if blen < KV_GLOBAL_PAGE && off + blen != aligned_len || bidx >= page_tbl.len() { break; }
            let h = hash_span(cur_hash, &tokens[off..off + blen]);
            let p_new = page_tbl[bidx];
            // Classify first, so no borrow is held while touching tiers.
            enum Rebind {
                None,
                ResidentOld(i32),
                Spilled(u64),
            }
            let rebind = match self.blocks.get(&h) {
                Some(ex) => match ex.loc {
                    BlockLoc::Resident(p_old) if p_old != p_new && self.active_refs[p_old as usize] == 0 => {
                        Rebind::ResidentOld(p_old)
                    }
                    BlockLoc::Ram(rh) | BlockLoc::Disk(rh) => Rebind::Spilled(rh),
                    BlockLoc::PendingDisk { hash, .. } => Rebind::Spilled(hash),
                    _ => Rebind::None,
                },
                None => Rebind::None,
            };
            if let Some(existing) = self.blocks.get_mut(&h) { existing.last_tick = tick; }
            match rebind {
                Rebind::ResidentOld(p_old) => {
                    if let Some(existing) = self.blocks.get_mut(&h) { existing.loc = BlockLoc::Resident(p_new); }
                    self.block_refs[p_old as usize] = self.block_refs[p_old as usize].saturating_sub(1);
                    if self.active_refs[p_old as usize] == 0 && self.block_refs[p_old as usize] == 0 {
                        kv.free_pages.push(p_old);
                    }
                    self.block_refs[p_new as usize] += 1;
                }
                Rebind::Spilled(rh) => {
                    // Only the Ram copy is superseded. Disk state is NOT
                    // blindly wiped: a valid interior `disk_snaps` entry
                    // and a durable `disk_persisted` page both stay true
                    // after this block becomes Resident again.
                    self.ram_tier.remove_page(rh);
                    self.ram_tier.remove_snap(rh);
                    let parent_hash = self.blocks.get(&h).map(|b| b.parent_hash);
                    if let Some(existing) = self.blocks.get_mut(&h) { existing.loc = BlockLoc::Resident(p_new); }
                    self.block_refs[p_new as usize] += 1;
                    if let Some(par) = parent_hash.filter(|&ph| ph != 0).and_then(|ph| self.blocks.get_mut(&ph)) { par.resident_children += 1; }
                }
                Rebind::None => {}
            }
            if !self.blocks.contains_key(&h) {
                self.block_refs[p_new as usize] += 1;
                if cur_hash != 0 {
                    if let Some(par) = self.blocks.get_mut(&cur_hash) {
                        par.pin_children += 1;
                        par.resident_children += 1;
                    }
                }
                self.blocks.insert(
                    h,
                    RadixBlock {
                        hash: h,
                        parent_hash: cur_hash,
                        block_idx: bidx,
                        block_len: blen,
                        loc: BlockLoc::Resident(p_new),
                        pin_children: 0,
                        resident_children: 0,
                        last_tick: tick,
                    },
                );
            }
            cur_hash = h;
            off += blen;
            bidx += 1;
        }

        let min_tok = if tier == SnapTier::System { SNAP_SYSTEM_MIN_TOKENS } else { SNAP_MIN_TOKENS };
        // Guard outside both arms: a short `page_tbl` must not bump an
        // existing shorter-prefix snap or snapshot a mismatched SWA tail.
        if aligned_len >= min_tok && off == aligned_len && cur_hash != 0 {
            if let Some(existing) = self.swa_snaps.get_mut(&cur_hash) {
                let upgrade = existing.needs_dflash_upgrade(drafter.is_some());
                if tier > existing.tier { existing.tier = tier; }
                existing.last_tick = tick;
                if upgrade {
                    if let Some(df) = drafter {
                        let (dk, dv) = capture_dflash_bytes(df, dflash_slot, stream)?;
                        unsafe { cuda_check(cudaStreamSynchronize(stream), "radix dflash upgrade sync")?; }
                        let (_, evicted) = self.swa_snaps.upgrade_dflash(cur_hash, dk, dv);
                        self.spill_evicted_snaps(evicted);
                    }
                }
                return Ok(());
            }
            self.snapshot_tail(kv, drafter, cur_hash, swa_slot, dflash_slot, hidraft_arc, stream, tick, tier)?;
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
        tier: SnapTier,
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
            cuda_check(cudaStreamSynchronize(stream), "radix snapshot sync")?;
        }
        let hd_cap = self.swa_snaps.hidraft_budget_bytes();
        let hidraft_q8 = hidraft_arc.and_then(|arc| {
            if arc.is_empty() || arc.len() > hd_cap {
                return None;
            }
            self.swa_snaps.make_room_for_hidraft(arc.len(), hd_cap);
            Some(arc)
        });
        self.insert_snap_with_disk_spill(SwaTailSnap {
            hash: cur_hash,
            swa_bytes,
            dflash_k,
            dflash_v,
            hidraft_q8,
            last_tick: tick,
            tier,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::disk_tier::{DiskKvTier, FreeSpaceProvider};
    use super::super::ram_tier::{RamKvTier, RamSnapEntry};
    use crate::engine::KV_GLOBAL_PAGE;
    use std::time::{Duration, Instant};
    struct GenerousSpace;
    impl FreeSpaceProvider for GenerousSpace { fn volume_space(&self, _path: &std::path::Path) -> Option<(u64, u64)> { Some((u64::MAX / 2, 1u64 << 40)) } }
    fn make_disk_tier(root: &std::path::Path) -> DiskKvTier { DiskKvTier::open_with_provider(root, 0x77, 1 << 30, Arc::new(GenerousSpace)).unwrap().0 }
    fn wait_disk_writes(tier: &DiskKvTier, n: u64) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while tier.writes.load(std::sync::atomic::Ordering::SeqCst) < n { assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(2)); }
    }

    fn blk(hash: u64, parent: u64, loc: BlockLoc, pin: u32, res: u32, idx: usize, len: usize) -> RadixBlock {
        RadixBlock { hash, parent_hash: parent, block_idx: idx, block_len: len, loc, pin_children: pin, resident_children: res, last_tick: 1 }
    }
    fn snap_for(hash: u64) -> SwaTailSnap {
        SwaTailSnap { hash, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply }
    }

    #[test]
    fn partial_snap_not_shadowed_by_full_page() {
        let mut rkv = RadixKvManager::new(16);
        let turn1: Vec<u32> = (1..=300u32).collect();
        let h0 = hash_span(0, &turn1[0..128]);
        rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 2, 2, 0, 128));
        let h1_part = hash_span(h0, &turn1[128..240]);
        rkv.blocks.insert(h1_part, blk(h1_part, h0, BlockLoc::Resident(1), 0, 0, 1, 112));
        rkv.swa_snaps.insert(snap_for(h1_part));
        let h1_full = hash_span(h0, &turn1[128..256]);
        rkv.blocks.insert(h1_full, blk(h1_full, h0, BlockLoc::Resident(1), 0, 0, 1, 128));
        let mut turn2 = turn1[..260].to_vec();
        turn2.extend(1000..1040u32);
        assert_eq!(rkv.find_best_match(&turn2, 3, None),
            Some((240, h1_part, vec![(h0, BlockLoc::Resident(0))], Some((h1_part, BlockLoc::Resident(1))))));
    }

    #[test]
    fn swa_snap_hit_for_512_to_1023_token_turn_checkpoint() {
        let mut rkv = RadixKvManager::new(16);
        let prompt: Vec<u32> = (1..=600u32).collect();
        let ckpt = 592usize;
        let (mut cur, mut hashes) = (0u64, Vec::new());
        for bidx in 0..4usize {
            let h = hash_span(cur, &prompt[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
            rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, 128));
            hashes.push(h);
            cur = h;
        }
        let h_tail = hash_span(cur, &prompt[512..ckpt]);
        rkv.blocks.insert(h_tail, blk(h_tail, cur, BlockLoc::Resident(4), 0, 0, 4, ckpt - 512));
        let mut s = snap_for(h_tail);
        s.tier = SnapTier::TurnCkpt;
        rkv.swa_snaps.insert(s);
        let mut next = prompt[..ckpt].to_vec();
        next.extend(9000..9030u32);
        let expected: Vec<(u64, BlockLoc)> = hashes.iter().enumerate().map(|(i, &h)| (h, BlockLoc::Resident(i as i32))).collect();
        assert_eq!(rkv.find_best_match(&next, 2, None), Some((ckpt, h_tail, expected, Some((h_tail, BlockLoc::Resident(4))))));
    }

    #[test]
    fn has_any_snap_across_tiers() {
        let mut rkv = RadixKvManager::new(4);
        rkv.ram_tier = RamKvTier::new(1024);
        rkv.swa_snaps.insert(snap_for(1));
        rkv.ram_tier.insert_snap(2, RamSnapEntry { swa_bytes: vec![1u8; 8].into_boxed_slice(), dflash_k: None, dflash_v: None, checksum: 0 });
        rkv.disk_snaps.insert(3);
        assert!(rkv.has_any_snap(1) && rkv.has_any_snap(2) && rkv.has_any_snap(3) && !rkv.has_any_snap(99));
    }

    #[test]
    fn find_best_match_walks_ram_and_disk_blocks() {
        let mut rkv = RadixKvManager::new(8);
        let toks: Vec<u32> = (1..=200u32).collect();
        let h0 = hash_span(0, &toks[0..128]);
        rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Ram(h0), 1, 0, 0, 128));
        let h_tail = hash_span(h0, &toks[128..160]);
        rkv.blocks.insert(h_tail, blk(h_tail, h0, BlockLoc::Disk(h_tail), 0, 0, 1, 32));
        rkv.disk_snaps.insert(h_tail);
        let mut next = toks[..160].to_vec();
        next.extend(9000..9010u32);
        assert_eq!(rkv.find_best_match(&next, 2, None),
            Some((160, h_tail, vec![(h0, BlockLoc::Ram(h0))], Some((h_tail, BlockLoc::Disk(h_tail))))));
    }

    fn dummy_kv() -> PagedKvPool {
        use crate::cuda::DevBuf;
        use crate::engine::SwaKvType;
        let null = || DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
        PagedKvPool {
            n_global_layers: 1,
            n_swa_layers: 1,
            swa_kv_type: SwaKvType::Q8_0,
            swa_layer_bytes: 34816,
            max_global_pages: 4,
            max_swa_slots: 1,
            global_pool: null(),
            swa_pool: null(),
            hidraft_q_ring: null(),
            hidraft_q_pos: null(),
            hidraft_q_tmp: null(),
            free_pages: Vec::new(),
            layer_to_pool_idx: Vec::new(),
        }
    }

    #[test]
    fn match_and_restore_rollback_releases_pre_pinned_resident_beyond_failure() {
        let mut rkv = RadixKvManager::new(4);
        let tokens: Vec<u32> = (0..385u32).collect();
        let h0 = hash_span(0, &tokens[0..128]);
        let h1 = hash_span(h0, &tokens[128..256]);
        let h2 = hash_span(h1, &tokens[256..384]);
        rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 0, 0, 128));
        // Middle page spilled to RAM but its tier entry is gone.
        rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Ram(h1), 1, 1, 1, 128));
        rkv.blocks.insert(h2, blk(h2, h1, BlockLoc::Resident(2), 0, 0, 2, 128));
        rkv.swa_snaps.insert(snap_for(h2));
        rkv.block_refs[..3].fill(1);
        let mut kv = dummy_kv();
        let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
        assert_eq!(out, (0, Vec::new(), false, None));
        // Both pre-pinned Resident pages (index 0 in page_tbl, index 2
        // beyond the failed index 1) are released: zero active_refs leak.
        assert_eq!(&rkv.active_refs[..3], &[0, 0, 0]);
        assert!(kv.free_pages.is_empty());
        // The dead Ram block self-healed; the Resident leaf is kept.
        assert!(!rkv.blocks.contains_key(&h1));
        assert!(rkv.blocks.contains_key(&h2));
    }

    #[test]
    fn ghost_disk_snap_falls_back_to_earlier_checkpoint() {
        let mut rkv = RadixKvManager::new(8);
        let prompt: Vec<u32> = (1..=288u32).collect();
        let h0 = hash_span(0, &prompt[0..128]);
        let h1_full = hash_span(h0, &prompt[128..256]);
        let h_tail = hash_span(h1_full, &prompt[256..288]);
        let h_earlier = hash_span(h0, &prompt[128..240]);
        rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
        rkv.blocks.insert(h1_full, blk(h1_full, h0, BlockLoc::Resident(1), 0, 0, 1, 128));
        rkv.blocks.insert(h_tail, blk(h_tail, h1_full, BlockLoc::Resident(2), 0, 0, 2, 32));
        rkv.blocks.insert(h_earlier, blk(h_earlier, h0, BlockLoc::Resident(1), 0, 0, 1, 112));
        rkv.disk_snaps.insert(h_tail); // ghost: no disk tier / file behind it
        rkv.swa_snaps.insert(snap_for(h_earlier));
        let mut next = prompt; next.extend(9000..9010u32);
        let (found, longest, reason) = rkv.find_and_resolve_snap(&next, 2, 33 * 34816, None);
        assert_eq!(reason, "ok");
        let found = found.expect("earlier checkpoint must survive");
        assert_eq!((found.matched_len, found.snap_tier, longest), (240, "snap_cache", 288));
        assert_eq!(h_earlier, hash_span(h0, &next[128..240]));
        assert!(!rkv.disk_snaps.contains(&h_tail) && rkv.miss_no_snap >= 1);
    }

    #[test]
    fn restore_spilled_disk_page_missing_clears_disk_sets() {
        let mut rkv = RadixKvManager::new(4);
        rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
        rkv.disk_persisted.insert(42); rkv.disk_snaps.insert(42);
        let mut kv = dummy_kv();
        let mut pending: Vec<Vec<u8>> = Vec::new();
        assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut(), &mut pending).unwrap(), None); assert!(pending.is_empty());
        assert!(!rkv.blocks.contains_key(&42) && !rkv.disk_persisted.contains(&42) && !rkv.disk_snaps.contains(&42));
    }

    #[test]
    fn transient_disk_page_does_not_prune_live_block() {
        // Replacing the record with a directory makes `File::open` fail
        // with `PermissionDenied` (transient), never corruption.
        let dir = tempfile::tempdir().unwrap();
        let tier = make_disk_tier(dir.path());
        tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
        wait_disk_writes(&tier, 1);
        let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let mut rkv = RadixKvManager::new(4);
        rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
        rkv.disk_persisted.insert(42); rkv.disk_snaps.insert(42); rkv.disk_tier = Some(tier);
        let mut kv = dummy_kv();
        let mut pending: Vec<Vec<u8>> = Vec::new();
        assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut(), &mut pending).unwrap(), None); assert!(pending.is_empty());
        assert!(rkv.blocks.contains_key(&42) && rkv.disk_persisted.contains(&42) && rkv.disk_snaps.contains(&42) && path.is_dir());
        assert_eq!(rkv.disk_errors(), 0, "transient read must not count as an error");
    }

    #[test]
    fn transient_disk_snap_does_not_drop_disk_snaps() {
        let dir = tempfile::tempdir().unwrap();
        let tier = make_disk_tier(dir.path());
        tier.enqueue_snap(43, Arc::from([6u8; 16]));
        wait_disk_writes(&tier, 1);
        let path = tier.namespace_dir.join(format!("snp_{:016x}.fgsnp", 43u64));
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let mut rkv = RadixKvManager::new(4);
        rkv.disk_tier = Some(tier); rkv.disk_snaps.insert(43); rkv.pending_disk_snaps.insert(43, 999);
        assert!(matches!(rkv.resolve_snap(43, 1, 16), SnapResolution::Transient));
        assert!(rkv.disk_snaps.contains(&43) && rkv.pending_disk_snaps.contains_key(&43));
        assert_eq!(rkv.disk_errors(), 0);
    }

    #[test]
    fn rollback_restore_empty_pending_needs_no_sync() {
        // All-Resident warm path: no staged H2D, so rollback must return
        // Ok without touching `stream` (null here proves no sync call).
        let mut rkv = RadixKvManager::new(4);
        let mut kv = dummy_kv();
        let mut pending: Vec<Vec<u8>> = Vec::new();
        assert!(rkv.rollback_restore(&mut kv, &[], None, None, &[], &mut pending, std::ptr::null_mut()).is_ok());
        assert!(pending.is_empty());
    }
}
