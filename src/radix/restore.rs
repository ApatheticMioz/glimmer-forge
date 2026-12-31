//! Prefix lookup, CoW restore, and snapshot insertion. `find_best_match`
//! only returns prefixes backed by a snapshot in any tier (`swa_snaps`,
//! RAM tier, or a disk SWA-only snap), so the `SNAP_MIN_TOKENS` gate
//! (lower for `SnapTier::System`) decides whether a checkpoint hits.

use super::blocks::{hash_span, BlockLoc, RadixBlock, RadixKvManager, RADIX_SUB_ALIGN};
use super::disk_tier::{DiskKvTier, DiskRead};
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
use std::time::{Duration, Instant};
use xxhash_rust::xxh3::xxh3_64;

/// Diagnostics truth for one `match_and_restore` call (Issue #22).
/// `initial_structural_tokens` is captured from the first (uncapped)
/// hash pass and never overwritten by capped retries, so a `240K -> 32K`
/// collapse stays visible in the final report.
#[derive(Debug, Clone, Default)]
pub struct RestoreReport {
    pub tier: &'static str,
    pub initial_structural_tokens: usize,
    pub effective_tokens: usize,
    pub retries: u32,
    pub missing_page_idx: Option<usize>,
    pub reason: &'static str,
    // Per-tier / timing diagnostics (Issue #30). All default to
    // zero; `match_and_restore` folds the attempt's `RestoreStats`
    // into them on every exit path.
    pub pages_resident: u32,
    pub pages_ram: u32,
    pub pages_disk: u32,
    pub pages_pending_disk: u32,
    pub pages_deferred: u32,
    pub pages_dead: u32,
    pub bytes_spilled: u64,
    pub pages_attempted: u32,
    pub scan_ms: f64,
    pub snap_resolve_ms: f64,
    pub alloc_ms: f64,
    pub ram_ms: f64,
    pub disk_ms: f64,
    pub h2d_ms: f64,
}

/// Result of a radix restore: matched tokens, page table, DFlash
/// restored, HiDraft snapshot bytes, and the `RestoreReport`.
#[derive(Debug, Clone)]
pub struct RestoreOutcome {
    pub matched_tokens: usize,
    pub page_tbl: Vec<i32>,
    pub df_restored: bool,
    pub hd_restored: Option<Arc<Vec<u8>>>,
    pub report: RestoreReport,
}

fn restore_report(tier: &'static str, initial_structural_tokens: usize, effective_tokens: usize, retries: u32, missing_page_idx: Option<usize>, reason: &'static str) -> RestoreReport {
    RestoreReport { tier, initial_structural_tokens, effective_tokens, retries, missing_page_idx, reason, ..Default::default() }
}

/// Report tier for a `resolve_snap` tier: the hot in-memory `SnapCache`
/// is reported as `"vram"`, spilled tiers keep their names.
fn report_tier_for(snap_tier: &'static str) -> &'static str {
    match snap_tier { "ram" => "ram", "disk" => "disk", _ => "vram" }
}

fn finish_restore_outcome(matched_tokens: usize, page_tbl: Vec<i32>, df_restored: bool, hd_restored: Option<Arc<Vec<u8>>>, report: RestoreReport) -> RestoreOutcome {
    // Pure constructor: every call site already emitted the
    // per-request warn/debug decision via `emit_restore_diag` /
    // `restore_diag_is_warn`, so logging here too would double-warn
    // failures and warn again for cached repeats. The cached-miss
    // early return logs debug-only at its own site.
    RestoreOutcome { matched_tokens, page_tbl, df_restored, hd_restored, report }
}

/// Bounded `match_and_restore` checkpoint retries after a dead spilled page.
const MAX_RESTORE_RETRIES: usize = 8;
/// Cap for the negative restore-miss cache; cleared on every snapshot insert.
const RESTORE_MISS_CACHE_MAX: usize = 1024;

/// `find_best_match` result: (matched tokens, snap hash, full 128-token
/// pages, partial sub-page snap), or `None` when no snapshot backs a prefix.
type BestMatch = Option<(usize, u64, Vec<(u64, BlockLoc)>, Option<(u64, BlockLoc)>)>;

/// One hash pass over the prefix: the snap-backed best match plus the
/// deepest structural (snap-independent) prefix length seen en route.
pub(super) struct BestMatchScan {
    pub(super) best: BestMatch,
    pub(super) structural_tokens: usize,
}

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

enum SnapResolution {
    Found((Arc<SwaTailSnap>, &'static str)),
    Missing,
    Transient,
}

/// A `find_best_match` hit whose snapshot actually loaded. `resolved`
/// is the shared cache `Arc` for `SnapCache` hits (zero byte copy);
/// RAM/disk hits materialize a one-off `Arc` at the tier boundary.
pub(super) struct ResolvedMatch {
    pub(super) matched_len: usize,
    pub(super) full_pages: Vec<(u64, BlockLoc)>,
    pub(super) partial: Option<(u64, BlockLoc)>,
    pub(super) resolved: Arc<SwaTailSnap>,
    pub(super) snap_tier: &'static str, // snap_cache | ram | disk
    pub(super) from_disk: bool,
}

fn prefix_1k_hash(tokens: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(tokens.len().min(1024) * 4);
    for &t in &tokens[..tokens.len().min(1024)] { bytes.extend_from_slice(&t.to_le_bytes()); }
    xxh3_64(&bytes)
}

/// `warn!` only when the restore failed, the reason is not the
/// healthy `"ok"`, or it needed a retry. A healthy `ok` restore is
/// DEBUG even when the structural chain runs past the restored
/// length -- that gap is already visible in `RestoreReport`. A true
/// cold miss (`no_snap_match` with no structural prefix, no retry,
/// and no failure) is DEBUG too: nothing was ever cached, so there
/// is nothing lost. Any structural prefix on a `no_snap_match`, or
/// any other non-`ok` reason, still warns.
pub(super) fn restore_diag_is_warn(reason: &str, longest_structural_tokens: usize, retries: u32, restore_failed: bool) -> bool {
    if reason == "no_snap_match" && longest_structural_tokens == 0 && retries == 0 && !restore_failed {
        return false;
    }
    restore_failed || reason != "ok" || retries > 0
}

/// Single-line per-request restore diagnostics; see
/// `restore_diag_is_warn` for the warn/debug decision.
fn emit_restore_diag(prompt_len: usize, longest_structural_tokens: usize, selected_ckpt_pos: usize, snap_tier: &str, restored_tokens: usize, reject_reason: &str, prefix_1k_hash: u64, retries: u32, restore_failed: bool) {
    let fields = (prompt_len, longest_structural_tokens, selected_ckpt_pos, snap_tier, restored_tokens, reject_reason);
    if restore_diag_is_warn(reject_reason, longest_structural_tokens, retries, restore_failed) {
        tracing::warn!(prompt_len = fields.0, longest_structural_tokens = fields.1, selected_ckpt_pos = fields.2, snap_tier = fields.3, restored_tokens = fields.4, reject_reason = fields.5, prefix_1k_hash = format!("{prefix_1k_hash:016x}"), "radix prefix restore");
    } else {
        tracing::debug!(prompt_len = fields.0, longest_structural_tokens = fields.1, selected_ckpt_pos = fields.2, snap_tier = fields.3, restored_tokens = fields.4, reject_reason = fields.5, prefix_1k_hash = format!("{prefix_1k_hash:016x}"), "radix prefix restore");
    }
}

impl RadixKvManager {
    /// True when a snapshot for `h` exists in any tier.
    pub(crate) fn has_any_snap(&self, h: u64) -> bool { self.swa_snaps.contains_key(&h) || self.ram_tier.contains_snap(h) || self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) }

    fn remember_restore_miss(&mut self, prompt_hash: u64, reason: &'static str, structural_tokens: usize) {
        if self.restore_miss_cache.len() >= RESTORE_MISS_CACHE_MAX { self.restore_miss_cache.clear(); }
        self.restore_miss_cache.insert(prompt_hash, (reason, structural_tokens));
    }

    /// Pure CPU prefix lookup: finds the longest 16-token-aligned cached
    /// prefix with a snapshot in any tier, never letting a later full
    /// 128-token page shadow an earlier partial sub-page snapshot.
    /// Deepest 16-token-aligned prefix whose radix KV-page chain is
    /// intact (`Resident`, `Ram`, or `Disk` — the block is present in
    /// `blocks`), with no snapshot requirement. This is the diagnostic
    /// ground truth for `find_and_resolve_snap`: a value far above the
    /// snap-backed match means snaps were lost, not that the prompt
    /// changed.
    /// Side-effect-free prefix-match probe: `(matched_tokens, matched_pages)`
    /// a `match_and_restore` would return, from structural radix presence plus
    /// `has_any_snap` only. No `reconcile_disk_acks`, tick/`last_tick`, miss
    /// counters, `restore_miss_cache`, pool, or eviction side effects;
    /// `Dead`/`DeferredDisk` blocks are excluded (unrestorable payloads).
    pub fn estimate_matched_prefix(&self, tokens: &[u32]) -> (usize, usize) {
        let max_aligned = (tokens.len().saturating_sub(1) / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 { return (0, 0); }
        let restorable = |b: &RadixBlock| !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_));
        let (mut cur, mut off, mut bidx, mut full_hashes) = (0u64, 0usize, 0usize, Vec::new());
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let h = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
            if !self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur && b.block_idx == bidx && b.block_len == KV_GLOBAL_PAGE && restorable(b)) { break; }
            full_hashes.push(h); cur = h; off += KV_GLOBAL_PAGE; bidx += 1;
        }
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let h = hash_span(cur, &tokens[off..off + sub]);
            if self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur && b.block_idx == bidx && b.block_len == sub && restorable(b)) && self.has_any_snap(h) { return (off + sub, full_hashes.len() + 1); }
            sub -= RADIX_SUB_ALIGN;
        }
        for i in (0..full_hashes.len()).rev() {
            if self.has_any_snap(full_hashes[i]) { return ((i + 1) * KV_GLOBAL_PAGE, i + 1); }
            let (par, page_off) = (if i == 0 { 0 } else { full_hashes[i - 1] }, i * KV_GLOBAL_PAGE);
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = hash_span(par, &tokens[page_off..page_off + psub]);
                if self.has_any_snap(ph) && self.blocks.get(&ph).is_some_and(|b| b.parent_hash == par && b.block_idx == i && b.block_len == psub && restorable(b)) { return (page_off + psub, i + 1); }
                psub -= RADIX_SUB_ALIGN;
            }
        }
        (0, 0)
    }

    #[allow(dead_code)]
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
            if !self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == KV_GLOBAL_PAGE && !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_))) {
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
            if self.blocks.get(&h).is_some_and(|b| b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == sub && !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_))) {
                longest = off + sub;
                break;
            }
            sub -= RADIX_SUB_ALIGN;
        }
        longest
    }

    #[allow(dead_code)]
    pub(crate) fn find_best_match(&mut self, tokens: &[u32], tick: u64, max_match_tokens: Option<usize>) -> BestMatch {
        self.find_best_match_scan(tokens, tick, max_match_tokens).best
    }

    /// Single hash pass: walks the full-page chain once, recording both
    /// the deepest structural prefix (block present, no snap gate) and
    /// the deepest snap-backed match. The frontier sub-page probe hashes
    /// each sub length exactly once, tracking both frontiers in the same
    /// descending loop, so a warm hit pays one `hash_span` per token
    /// instead of the old `structural_prefix_len` + `find_best_match` two.
    fn find_best_match_scan(&mut self, tokens: &[u32], tick: u64, max_match_tokens: Option<usize>) -> BestMatchScan {
        self.reconcile_disk_acks();
        // Leave at least 1 token uncached for a forward pass; an explicit
        // cap (restore retry) lands on the deepest checkpoint at or below it.
        let mut max_match = tokens.len().saturating_sub(1);
        if let Some(cap) = max_match_tokens { max_match = max_match.min(cap); }
        let max_aligned = (max_match / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return BestMatchScan { best: None, structural_tokens: 0 };
        }

        // Walk full 128-token pages across Resident | Ram | Disk.
        let mut cur_hash = 0u64;
        let mut matched_pages: Vec<(usize, u64, BlockLoc)> = Vec::new();
        let mut off = 0usize;
        let mut bidx = 0usize;
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let h = hash_span(cur_hash, &tokens[off..off + KV_GLOBAL_PAGE]);
            let loc = self.blocks.get(&h).and_then(|b| {
                (b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == KV_GLOBAL_PAGE && !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_))).then_some(b.loc)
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

        // Probe 16-token sub-page tail on the frontier page, deepest
        // first, in ONE hash per sub length: the first block-present hit
        // is the structural frontier; a snap-backed hit on top of it is
        // the frontier match. Keep probing shallower only when the
        // structural hit was not snap-backed.
        let mut structural_tokens = off;
        let mut structural_found = false;
        let mut frontier: Option<(usize, u64, BlockLoc)> = None;
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let h = hash_span(cur_hash, &tokens[off..off + sub]);
            let loc = self.blocks.get(&h).and_then(|b| {
                (b.parent_hash == cur_hash && b.block_idx == bidx && b.block_len == sub && !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_))).then_some(b.loc)
            });
            if let Some(loc) = loc {
                if !structural_found {
                    structural_tokens = off + sub;
                    structural_found = true;
                }
                if self.has_any_snap(h) {
                    frontier = Some((off + sub, h, loc));
                    break;
                }
            }
            sub -= RADIX_SUB_ALIGN;
        }
        if let Some((len_end, h, loc)) = frontier {
            if let Some(blk) = self.blocks.get_mut(&h) {
                blk.last_tick = tick;
            }
            let full_pages: Vec<(u64, BlockLoc)> =
                matched_pages.iter().map(|x| (x.1, x.2)).collect();
            return BestMatchScan { best: Some((len_end, h, full_pages, Some((h, loc)))), structural_tokens };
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
                return BestMatchScan { best: Some((len_end, h, full_pages, None)), structural_tokens };
            }
            saw_no_snap = true;
            let par_hash = if i == 0 { 0u64 } else { matched_pages[i - 1].1 };
            let page_off = i * KV_GLOBAL_PAGE;
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = hash_span(par_hash, &tokens[page_off..page_off + psub]);
                if self.has_any_snap(ph) {
                    let loc = self.blocks.get(&ph).and_then(|b| {
                        (b.parent_hash == par_hash && b.block_idx == i && b.block_len == psub && !matches!(b.loc, BlockLoc::Dead | BlockLoc::DeferredDisk(_))).then_some(b.loc)
                    });
                    if let Some(loc) = loc {
                        if let Some(blk) = self.blocks.get_mut(&ph) {
                            blk.last_tick = tick;
                        }
                        self.miss_no_snap += 1;
                        let full_pages: Vec<(u64, BlockLoc)> =
                            matched_pages[..i].iter().map(|x| (x.1, x.2)).collect();
                        return BestMatchScan { best: Some((page_off + psub, ph, full_pages, Some((ph, loc)))), structural_tokens };
                    }
                }
                psub -= RADIX_SUB_ALIGN;
            }
        }
        if saw_no_snap {
            self.miss_no_snap += 1;
        }
        BestMatchScan { best: None, structural_tokens }
    }

    /// Release pins / allocated pages when a restore fails midway.
    /// `remaining` holds pre-pinned Resident pages beyond the failure
    /// index (not yet in `page_tbl`); `unbound` holds pre-allocated
    /// spilled-page destinations that were never bound. Staging
    /// events AND the stream are synchronized before any page is
    /// released: the stream sync covers copies enqueued after the
    /// last staging event (partial-Resident CoW D2D, SWA/DFlash
    /// H2Ds), whose host buffers / source pages must stay alive
    /// until the DMA completes. A null stream has nothing to drain.
    fn rollback_restore(
        &mut self,
        kv: &mut PagedKvPool,
        page_tbl: &[i32],
        pinned: Option<i32>,
        extra: Option<i32>,
        remaining: &[i32],
        unbound: &[i32],
        staging: &mut restore_batch::RestoreStaging,
        stream: *mut c_void,
    ) -> Result<()> {
        let sync_res = staging.sync_all().and(if stream.is_null() { Ok(()) } else { cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore rollback sync") });
        self.release_pages(kv, page_tbl);
        if let Some(p) = pinned { self.release_pages(kv, &[p]); }
        if let Some(p) = extra { self.release_pages(kv, &[p]); }
        self.release_pages(kv, remaining);
        self.release_pages(kv, unbound);
        sync_res
    }

    /// Disk read with bounded transient retry (initial read + 3 retries
    /// after 2/5/10 ms) before a `Transient` (Windows OS err 32/33 lock)
    /// is treated as unrestorable; a single lock must not collapse a
    /// large restore to 0. `touch == false` defers the LRU touch to a
    /// batched `touch_many` flush by the caller.
    fn read_disk_with_retry(&self, is_snap: bool, h: u64, expected_len: usize, touch: bool) -> DiskRead {
        let read = |d: &DiskKvTier| match (is_snap, touch) { (true, true) => d.read_snap_ex(h, expected_len), (true, false) => d.read_snap_ex_no_touch(h, expected_len), (false, true) => d.read_page_ex(h, expected_len), (false, false) => d.read_page_ex_no_touch(h, expected_len) };
        let mut result = self.disk_tier.as_ref().map(read).unwrap_or(DiskRead::Miss);
        for delay in restore_batch::TRANSIENT_DELAYS_MS {
            if !matches!(result, DiskRead::Transient) {
                break;
            }
            std::thread::sleep(Duration::from_millis(delay));
            result = self.disk_tier.as_ref().map(read).unwrap_or(DiskRead::Miss);
        }
        result
    }


    /// Resolve `snap_hash` from whichever tier holds it, yielding the
    /// shared `Arc<SwaTailSnap>`: a `SnapCache` hit bumps the refcount
    /// only (tick bump first, before sharing), never copying the ~93 MiB
    /// SWA/DFlash payload. RAM returns `&RamSnapEntry` and disk returns
    /// owned bytes (both APIs live outside this file), so those hits
    /// materialize a one-off `Arc` at the tier boundary. Missing/Corrupt
    /// drops ghost entries; a `Transient` disk read drops nothing.
    fn resolve_snap(&mut self, snap_hash: u64, tick: u64, swa_slot_bytes: usize) -> SnapResolution {
        if self.swa_snaps.contains_key(&snap_hash) {
            if let Some(snap) = self.swa_snaps.get_mut(&snap_hash) { snap.last_tick = tick; }
            return match self.swa_snaps.get_arc(snap_hash) {
                Some(arc) => SnapResolution::Found((arc, "snap_cache")),
                None => SnapResolution::Missing,
            };
        }
        if self.ram_tier.contains_snap(snap_hash) {
            return match self.ram_tier.get_snap(snap_hash) {
                Some(e) => SnapResolution::Found((Arc::new(SwaTailSnap { hash: snap_hash, swa_bytes: e.swa_bytes.to_vec(), dflash_k: e.dflash_k.as_deref().map(<[u8]>::to_vec), dflash_v: e.dflash_v.as_deref().map(<[u8]>::to_vec), hidraft_q8: None, last_tick: tick, tier: SnapTier::Reply }), "ram")),
                None => { self.ram_tier.remove_snap(snap_hash); SnapResolution::Missing }
            };
        }
        if self.disk_snaps.contains(&snap_hash) || self.pending_disk_snaps.contains_key(&snap_hash) {
            // `read_snap_ex` serves in-flight payloads first, so a pending
            // snap is readable before its writer commit lands.
            return match self.read_disk_with_retry(true, snap_hash, swa_slot_bytes, true) {
                DiskRead::Hit(bytes) => SnapResolution::Found((Arc::new(SwaTailSnap { hash: snap_hash, swa_bytes: bytes.to_vec(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: tick, tier: SnapTier::Reply }), "disk")),
                DiskRead::Transient => SnapResolution::Transient,
                _ => { self.disk_snaps.remove(&snap_hash); self.pending_disk_snaps.remove(&snap_hash); SnapResolution::Missing }
            };
        }
        SnapResolution::Missing
    }
    /// `find_best_match_scan` + `resolve_snap`, retrying at the next
    /// earlier surviving checkpoint when a later snap is a ghost. The
    /// structural prefix comes from the same single hash pass as the
    /// snap-backed match (never a second `structural_prefix_len` walk);
    /// only the first scan in a call sets it, so capped ghost rescans
    /// cannot shrink it. Returns the match (or `None`), that structural
    /// prefix, the reject reason for the final attempt, and the
    /// separately measured `scan_ms` (prefix scan) and
    /// `snap_resolve_ms` (`resolve_snap`), accumulated across
    /// internal ghost retries. Callers accumulate these across
    /// checkpoint retries; they are never conflated into one value.
    pub(super) fn find_and_resolve_snap(&mut self, tokens: &[u32], tick: u64, swa_slot_bytes: usize, max_match_tokens: Option<usize>) -> (Option<ResolvedMatch>, usize, &'static str, f64, f64) {
        let mut rejected: FxHashSet<u64> = FxHashSet::default();
        let mut structural: Option<usize> = None;
        let (mut scan_ms, mut snap_resolve_ms) = (0.0, 0.0);
        loop {
            let t = Instant::now();
            let scan = self.find_best_match_scan(tokens, tick, max_match_tokens);
            scan_ms += t.elapsed().as_secs_f64() * 1_000.0;
            let mut longest = *structural.get_or_insert(scan.structural_tokens);
            let Some((matched_len, snap_hash, full_pages, partial)) = scan.best else {
                return (None, longest, if longest == 0 { "no_snap_match" } else { "snap_missing" }, scan_ms, snap_resolve_ms);
            };
            if rejected.contains(&snap_hash) { return (None, longest, "snap_missing", scan_ms, snap_resolve_ms); }
            longest = longest.max(matched_len);
            let t = Instant::now();
            let resolution = self.resolve_snap(snap_hash, tick, swa_slot_bytes);
            snap_resolve_ms += t.elapsed().as_secs_f64() * 1_000.0;
            match resolution {
                SnapResolution::Found((resolved, snap_tier)) => return (Some(ResolvedMatch { matched_len, full_pages, partial, resolved, snap_tier, from_disk: snap_tier == "disk" }), longest, "ok", scan_ms, snap_resolve_ms),
                SnapResolution::Transient => return (None, longest, "transient", scan_ms, snap_resolve_ms),
                SnapResolution::Missing => { rejected.insert(snap_hash); self.miss_no_snap += 1; self.disk_snaps.remove(&snap_hash); }
            }
        }
    }

    /// Pin every planned page before any `alloc_pages` call: `Resident`
    /// via `active_refs`, `Ram` via `ram_tier.pin_page`. Returns the Ram
    /// hashes to unpin on every exit path plus the partial Resident pin.
    fn pin_restore_pages(&mut self, full_pages: &[(u64, BlockLoc)], partial: Option<(u64, BlockLoc)>) -> (Vec<u64>, Option<i32>) {
        let mut ram_pins: Vec<u64> = Vec::new();
        for (_, loc) in full_pages.iter().chain(partial.iter()) {
            match *loc {
                BlockLoc::Resident(p) => self.active_refs[p as usize] += 1,
                BlockLoc::Ram(rh) => { self.ram_tier.pin_page(rh); ram_pins.push(rh); }
                _ => {}
            }
        }
        let pinned_partial = partial.and_then(|(_, loc)| if let BlockLoc::Resident(p) = loc { Some(p) } else { None });
        (ram_pins, pinned_partial)
    }

    fn unpin_ram_pins(&mut self, hashes: &[u64]) { for &h in hashes { self.ram_tier.unpin_page(h); } }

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
        // Reconcile pending disk acks *before* consulting the negative
        // cache: a snap whose Committed ack is already queued must be
        // promoted (and the cache cleared) instead of returning a stale miss.
        if self.disk_tier.is_some() { self.reconcile_disk_acks(); }
        // A repeated attempt for the exact same prompt while no snapshot was
        // created cannot change the answer: skip the scan, WARN, and metric
        // bump. Snapshot insertion clears this cache immediately.
        let prompt_hash = hash_span(0, tokens);
        if let Some(&(reason, structural_tokens)) = self.restore_miss_cache.get(&prompt_hash) {
            let report_reason = if structural_tokens == 0 { "cold" } else { reason };
            // Cached repeat of an already-warned decision: debug only,
            // never a second WARN per attempt.
            tracing::debug!(tier = "cold", initial_structural_tokens = structural_tokens, effective_tokens = 0, retries = 0, missing_page_idx = None::<usize>, reason = report_reason, "radix restore report (cached miss)");
            return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_report("cold", structural_tokens, 0, 0, None, report_reason)));
        }
        let prompt_len = tokens.len();
        let p1k = prefix_1k_hash(tokens);
        let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        let swa_slot_bytes = 33 * kv.n_swa_layers * kv.swa_layer_bytes;
        let mut max_match_tokens: Option<usize> = None;
        let mut retry_attempt = 0usize;
        // Captured once, before any capped retry, so retries can never
        // overwrite or mask an initial structural value (e.g. 240K -> 32K).
        let mut initial_structural_tokens: Option<usize> = None;
        let mut last_missing_page_idx: Option<usize> = None;
        // Scan / snap-resolve / H2D time accumulates across checkpoint
        // retries; per-attempt page counts do not (see
        // `RestoreTimingTotals`).
        let mut totals = restore_batch::RestoreTimingTotals::default();
        'restore_retry: loop {
        // Snap resolution is verified before pinning/allocating; a ghost
        // snap falls back to an earlier checkpoint inside this helper.
        let (found, raw_longest, reject_reason, scan_ms, snap_resolve_ms) = self.find_and_resolve_snap(tokens, tick, swa_slot_bytes, max_match_tokens);
        totals.note_lookup(scan_ms, snap_resolve_ms);
        let mut attempt_stats = totals.seed_stats();
        let longest_structural_tokens = *initial_structural_tokens.get_or_insert(raw_longest);
        let Some(found) = found else {
            emit_restore_diag(prompt_len, longest_structural_tokens, 0, "none", 0, reject_reason, p1k, retry_attempt as u32, reject_reason != "no_snap_match");
            let reason = if longest_structural_tokens == 0 { "cold" } else { reject_reason };
            if reject_reason == "no_snap_match" || reject_reason == "snap_missing" {
                self.remember_restore_miss(prompt_hash, reject_reason, longest_structural_tokens);
            }
            return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_batch::enrich_report(restore_report("cold", longest_structural_tokens, 0, retry_attempt as u32, last_missing_page_idx, reason), &attempt_stats)));
        };
        let matched_len = found.matched_len;
        let full_pages = found.full_pages;
        let partial = found.partial;
        let resolved = found.resolved;
        let snap_tier = found.snap_tier;
        let from_disk = found.from_disk;
        let selected_ckpt_pos = matched_len;
        let diag = move |restored: usize, reason: &str, failed: bool| {
            emit_restore_diag(prompt_len, longest_structural_tokens, selected_ckpt_pos, snap_tier, restored, reason, p1k, retry_attempt as u32, failed)
        };
        let (ram_pins, pinned_partial_init) = self.pin_restore_pages(&full_pages, partial);
        let mut pinned_partial = pinned_partial_init;
        // Batched restore: pre-allocate every spilled destination
        // once (one reconcile, one spill/evict sweep), then load
        // first per page so missing/transient pages consume no
        // destination. Staging goes through the PinnedRing.
        let plan = restore_batch::tier_plan_counts(&full_pages, partial);
        let n_spilled = (plan.1 + plan.2 + plan.3) as usize;
        let mut dst_queue: std::collections::VecDeque<i32> = self.preallocate_spilled(kv, n_spilled, &mut attempt_stats);
        let mut disk_hits: Vec<(bool, u64)> = Vec::new();
        let mut staging = restore_batch::RestoreStaging::default();
        let mut transient_holes: Vec<usize> = Vec::new();
        let mut page_tbl: Vec<i32> = Vec::with_capacity(full_pages.len() + usize::from(partial.is_some()));
        for (i, (h, loc)) in full_pages.iter().enumerate() {
            match *loc {
                BlockLoc::Resident(p) => {
                    page_tbl.push(p);
                    attempt_stats.pages_resident += 1;
                }
                BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } | BlockLoc::DeferredDisk(_) | BlockLoc::Dead => {
                    match self.restore_spilled_into(kv, *h, *loc, page_bytes, stream, &mut dst_queue, &mut attempt_stats, &mut staging, &mut disk_hits) {
                        Ok(restore_batch::SpilledInto::Restored(dst)) => page_tbl.push(dst),
                        Ok(restore_batch::SpilledInto::Transient) => {
                            // Retry was per-page only; already-restored
                            // pages stay bound. Record the hole and
                            // finish the attempt as transient below.
                            transient_holes.push(i);
                        }
                        Ok(restore_batch::SpilledInto::Missing) => {
                            self.flush_disk_touches(&mut disk_hits);
                            let planned_loc = *loc;
                            let current_loc = self.blocks.get(h).map(|b| b.loc);
                            let last_drop_reason = self.disk_tier.as_ref().and_then(|d| d.last_drop_reason());
                            let terminal = i == 0 || retry_attempt >= MAX_RESTORE_RETRIES;
                            if terminal {
                                tracing::warn!(missing_page_idx = i, ?planned_loc, ?current_loc, ?last_drop_reason, retry_attempt, "radix restore spilled page missing");
                            } else {
                                tracing::debug!(missing_page_idx = i, ?planned_loc, ?current_loc, ?last_drop_reason, retry_attempt, "radix restore spilled page missing; retrying at earlier checkpoint");
                            }
                            let remaining: Vec<i32> = full_pages[i + 1..].iter().filter_map(|(_, loc)| loc.resident_page()).collect();
                            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                            let rollback_res = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &remaining, &unbound, &mut staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            if let Err(e) = rollback_res { diag(0, "restore_error", true); return Err(e); }
                            self.miss_no_snap += 1;
                            last_missing_page_idx = Some(i);
                            if terminal { diag(0, "spilled_page_missing", true); return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_batch::enrich_report_with_staging(restore_report(report_tier_for(snap_tier), longest_structural_tokens, 0, retry_attempt as u32, last_missing_page_idx, "spilled_page_missing"), &mut attempt_stats, &staging))); }
                            retry_attempt += 1;
                            max_match_tokens = Some(i * KV_GLOBAL_PAGE);
                            totals.note_staging(&staging);
                            continue 'restore_retry;
                        }
                        Err(e) => {
                            staging.fold_h2d_ms(&mut attempt_stats);
                            self.flush_disk_touches(&mut disk_hits);
                            let remaining: Vec<i32> = full_pages[i + 1..].iter().filter_map(|(_, loc)| loc.resident_page()).collect();
                            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &remaining, &unbound, &mut staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    }
                }
            }
        }

        // Partial tail.
        if let Some((ph, loc)) = partial {
            match loc {
                BlockLoc::Resident(src_page) => {
                    let t = Instant::now();
                    let alloc_res = if n_spilled > 0 { self.alloc_pages_no_reconcile(kv, 1) } else { self.alloc_pages(kv, 1) };
                    attempt_stats.alloc_ms += t.elapsed().as_secs_f64() * 1_000.0;
                    let dst_page = match alloc_res {
                        Ok(v) => v[0],
                        Err(e) => {
                            staging.fold_h2d_ms(&mut attempt_stats);
                            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    };
                    let copy_res = unsafe {
                        let src_ptr = (kv.global_pool.ptr as *const u8).add(src_page as usize * page_bytes) as *const c_void;
                        let dst_ptr = (kv.global_pool.ptr as *mut u8).add(dst_page as usize * page_bytes) as *mut c_void;
                        cuda_check(cudaMemcpyAsync(dst_ptr, src_ptr, page_bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "radix CoW tail page copy")
                    };
                    if let Err(e) = copy_res {
                        // Hold the source pin until the D2D outcome
                        // is known; `rollback_restore` syncs the
                        // stream before releasing it and `dst_page`.
                        staging.fold_h2d_ms(&mut attempt_stats);
                        let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                        let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, Some(dst_page), &[], &unbound, &mut staging, stream);
                        self.unpin_ram_pins(&ram_pins);
                        diag(0, "restore_error", true);
                        return Err(e);
                    }
                    if let Some(p) = pinned_partial.take() { self.release_pages(kv, &[p]); }
                    attempt_stats.pages_resident += 1;
                    page_tbl.push(dst_page);
                }
                BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } | BlockLoc::DeferredDisk(_) | BlockLoc::Dead => {
                    match self.restore_spilled_into(kv, ph, loc, page_bytes, stream, &mut dst_queue, &mut attempt_stats, &mut staging, &mut disk_hits) {
                        Ok(restore_batch::SpilledInto::Restored(dst)) => page_tbl.push(dst),
                        Ok(restore_batch::SpilledInto::Transient) => {
                            transient_holes.push(full_pages.len());
                        }
                        Ok(restore_batch::SpilledInto::Missing) => {
                            self.flush_disk_touches(&mut disk_hits);
                            // `full_pages.is_empty()` makes the retry cap
                            // `Some(0)`, which `find_best_match_scan`
                            // answers with `None` on a wasted extra pass:
                            // terminate immediately instead.
                            let terminal = full_pages.is_empty() || retry_attempt >= MAX_RESTORE_RETRIES;
                            if terminal {
                                tracing::warn!(missing_page_idx = full_pages.len(), planned_loc = ?loc, current_loc = ?self.blocks.get(&ph).map(|b| b.loc), last_drop_reason = ?self.disk_tier.as_ref().and_then(|d| d.last_drop_reason()), retry_attempt, "radix restore partial spilled page missing");
                            } else {
                                tracing::debug!(missing_page_idx = full_pages.len(), planned_loc = ?loc, current_loc = ?self.blocks.get(&ph).map(|b| b.loc), last_drop_reason = ?self.disk_tier.as_ref().and_then(|d| d.last_drop_reason()), retry_attempt, "radix restore partial spilled page missing; retrying at full-page checkpoint");
                            }
                            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                            let rollback_res = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            if let Err(e) = rollback_res { diag(0, "restore_error", true); return Err(e); }
                            self.miss_no_snap += 1;
                            last_missing_page_idx = Some(full_pages.len());
                            if terminal { diag(0, "partial_missing", true); return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_batch::enrich_report_with_staging(restore_report(report_tier_for(snap_tier), longest_structural_tokens, 0, retry_attempt as u32, last_missing_page_idx, "partial_missing"), &mut attempt_stats, &staging))); }
                            retry_attempt += 1;
                            max_match_tokens = Some(full_pages.len() * KV_GLOBAL_PAGE);
                            totals.note_staging(&staging);
                            continue 'restore_retry;
                        }
                        Err(e) => {
                            staging.fold_h2d_ms(&mut attempt_stats);
                            self.flush_disk_touches(&mut disk_hits);
                            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
                            self.unpin_ram_pins(&ram_pins);
                            diag(0, "restore_error", true);
                            return Err(e);
                        }
                    }
                }
            }
        }

        // Transient holes: per-page retries exhausted. Restored
        // pages stay Resident; release only this attempt's active
        // refs (no checkpoint rescan, no tombstone, no retry count).
        if !transient_holes.is_empty() {
            self.flush_disk_touches(&mut disk_hits);
            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
            self.unpin_ram_pins(&ram_pins);
            diag(0, "transient", true);
            return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_batch::enrich_report_with_staging(restore_report(report_tier_for(snap_tier), longest_structural_tokens, 0, retry_attempt as u32, transient_holes.first().copied(), "transient"), &mut attempt_stats, &staging)));
        }

        // Validate every payload length before any H2D copy; a short
        // snap is corruption, not a retryable checkpoint gap.
        let df_bad = if let Some(df) = drafter {
            let n = dflash_slot_bytes(df);
            resolved.dflash_k.as_ref().is_some_and(|dk| dk.len() != n)
                || resolved.dflash_v.as_ref().is_some_and(|dv| dv.len() != n)
        } else { false };
        if resolved.swa_bytes.len() != swa_slot_bytes || df_bad {
            self.flush_disk_touches(&mut disk_hits);
            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
            self.unpin_ram_pins(&ram_pins);
            diag(0, "snap_length_mismatch", true);
            return Ok(finish_restore_outcome(0, Vec::new(), false, None, restore_batch::enrich_report_with_staging(restore_report(report_tier_for(snap_tier), longest_structural_tokens, 0, retry_attempt as u32, last_missing_page_idx, "snap_length_mismatch"), &mut attempt_stats, &staging)));
        }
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
            staging.fold_h2d_ms(&mut attempt_stats);
            self.flush_disk_touches(&mut disk_hits);
            let unbound: Vec<i32> = dst_queue.iter().copied().collect();
            let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
            self.unpin_ram_pins(&ram_pins);
            diag(0, "restore_error", true);
            return Err(e);
        }
        // One final sync covers spilled-page (staging events) and
        // SWA/DFlash H2Ds. No spilled H2D issued: no sync, as before.
        if staging.h2d_issued {
            if let Err(e) = staging.sync_all().and_then(|()| {
                cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore spilled page sync")
            }) {
                staging.fold_h2d_ms(&mut attempt_stats);
                let unbound: Vec<i32> = dst_queue.iter().copied().collect();
                let _ = self.rollback_restore(kv, &page_tbl, pinned_partial, None, &[], &unbound, &mut staging, stream);
                self.unpin_ram_pins(&ram_pins);
                diag(0, "restore_error", true);
                return Err(e);
            }
        }
        self.flush_disk_touches(&mut disk_hits);
        self.unpin_ram_pins(&ram_pins);
        let hd_restored = if !from_disk && drafter.is_some() { resolved.hidraft_q8.clone() } else { None };
        self.hits_tokens += matched_len as u64;
        self.hits_count += 1;
        diag(matched_len, "ok", false);
        return Ok(finish_restore_outcome(matched_len, page_tbl, df_restored, hd_restored, restore_batch::enrich_report_with_staging(restore_report(report_tier_for(snap_tier), longest_structural_tokens, matched_len, retry_attempt as u32, last_missing_page_idx, "ok"), &mut attempt_stats, &staging)));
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
                    BlockLoc::Ram(rh) | BlockLoc::Disk(rh) | BlockLoc::DeferredDisk(rh) => Rebind::Spilled(rh),
                    BlockLoc::PendingDisk { hash, .. } => Rebind::Spilled(hash),
                    BlockLoc::Dead => Rebind::Spilled(h),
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
                self.insert_block(RadixBlock {
                    hash: h,
                    parent_hash: cur_hash,
                    block_idx: bidx,
                    block_len: blen,
                    loc: BlockLoc::Resident(p_new),
                    pin_children: 0,
                    resident_children: 0,
                    last_tick: tick,
                });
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
                self.restore_miss_cache.clear();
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

#[path = "restore_batch.rs"]
mod restore_batch;
#[cfg(test)]
#[path = "restore_tests.rs"]
mod tests;
