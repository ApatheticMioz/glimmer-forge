//! Batched spilled-page restore pipeline (Issue #30).
//!
//! `match_and_restore` pre-allocates the spilled pages once via
//! `alloc_pages_batch`, loads each payload through the `Arc`-returning
//! RAM/disk reads (no `Vec<Vec<u8>>` staging), and stages H2D copies
//! through the manager's `PinnedRing` with an `Event` per slot that
//! is synchronized only when the slot is about to be reused. Disk
//! hits are collected and LRU-touched once via `touch_many`.
//!
//! A `DiskRead::Transient` retries only that page (bounded backoff
//! inside `read_disk_with_retry`, plus one batch-level retry); it
//! never tombstones and never consumes a checkpoint retry. Only a
//! confirmed miss tombstones and drives the `MAX_RESTORE_RETRIES`
//! checkpoint loop in `match_and_restore`.

use super::super::disk_tier::DiskRead;
use super::{BlockLoc, RadixKvManager, RestoreReport};
use crate::cuda::{
    cudaMemcpyAsync, cuda_check, Event, PinnedRing, PINNED_RING_SLOTS, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::engine::PagedKvPool;
use anyhow::Result;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// Per-attempt restore accounting, folded into `RestoreReport`.
#[derive(Clone, Copy, Default)]
pub(super) struct RestoreStats {
    pub(super) pages_resident: u32,
    pub(super) pages_ram: u32,
    pub(super) pages_disk: u32,
    pub(super) pages_pending_disk: u32,
    pub(super) pages_deferred: u32,
    pub(super) pages_dead: u32,
    pub(super) bytes_spilled: u64,
    pub(super) pages_attempted: u32,
    pub(super) scan_ms: f64,
    pub(super) snap_resolve_ms: f64,
    pub(super) alloc_ms: f64,
    pub(super) ram_ms: f64,
    pub(super) disk_ms: f64,
    pub(super) h2d_ms: f64,
}

/// Timing totals accumulated across `match_and_restore` checkpoint
/// retries. Per-attempt `RestoreStats` are reset for page counts,
/// but scan / snap-resolve / H2D time from rolled-back attempts is
/// real work and must survive into the final report.
#[derive(Clone, Copy, Default)]
pub(super) struct RestoreTimingTotals {
    pub(super) scan_ms: f64,
    pub(super) snap_resolve_ms: f64,
    pub(super) h2d_ms: f64,
}

impl RestoreTimingTotals {
    pub(super) fn note_lookup(&mut self, scan_ms: f64, snap_resolve_ms: f64) {
        self.scan_ms += scan_ms;
        self.snap_resolve_ms += snap_resolve_ms;
    }

    pub(super) fn note_staging(&mut self, staging: &RestoreStaging) {
        self.h2d_ms += staging.h2d_ms();
    }

    pub(super) fn seed_stats(&self) -> RestoreStats {
        RestoreStats {
            scan_ms: self.scan_ms,
            snap_resolve_ms: self.snap_resolve_ms,
            h2d_ms: self.h2d_ms,
            ..Default::default()
        }
    }
}

pub(super) fn enrich_report(mut report: RestoreReport, stats: &RestoreStats) -> RestoreReport {
    report.pages_resident = stats.pages_resident;
    report.pages_ram = stats.pages_ram;
    report.pages_disk = stats.pages_disk;
    report.pages_pending_disk = stats.pages_pending_disk;
    report.pages_deferred = stats.pages_deferred;
    report.pages_dead = stats.pages_dead;
    report.bytes_spilled = stats.bytes_spilled;
    report.pages_attempted = stats.pages_attempted;
    report.scan_ms = stats.scan_ms;
    report.snap_resolve_ms = stats.snap_resolve_ms;
    report.alloc_ms = stats.alloc_ms;
    report.ram_ms = stats.ram_ms;
    report.disk_ms = stats.disk_ms;
    report.h2d_ms = stats.h2d_ms;
    report
}

/// Enrich `report` from `stats`, first folding this attempt's
/// staged-H2D time into `stats.h2d_ms`. Call exactly once per
/// attempt, on every report-producing exit (success and every
/// rollback/failure return), so `h2d_ms` is never dropped with
/// `staging` when the attempt is rolled back. `stats.h2d_ms` is
/// seeded from the cross-retry totals, so this adds only the
/// current attempt's staging time.
pub(super) fn enrich_report_with_staging(
    report: RestoreReport,
    stats: &mut RestoreStats,
    staging: &RestoreStaging,
) -> RestoreReport {
    staging.fold_h2d_ms(stats);
    enrich_report(report, stats)
}

/// Planned-tier counts for a match, before any I/O: resident /
/// ram / disk / pending-disk / deferred / dead. Pure, so the
/// per-tier accounting is testable without a GPU.
pub(super) fn tier_plan_counts(
    full_pages: &[(u64, BlockLoc)],
    partial: Option<(u64, BlockLoc)>,
) -> (u32, u32, u32, u32, u32, u32) {
    let mut counts = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    for (_, loc) in full_pages.iter().chain(partial.iter()) {
        counts = match loc {
            BlockLoc::Resident(_) => (counts.0 + 1, counts.1, counts.2, counts.3, counts.4, counts.5),
            BlockLoc::Ram(_) => (counts.0, counts.1 + 1, counts.2, counts.3, counts.4, counts.5),
            BlockLoc::Disk(_) => (counts.0, counts.1, counts.2 + 1, counts.3, counts.4, counts.5),
            BlockLoc::PendingDisk { .. } => (counts.0, counts.1, counts.2, counts.3 + 1, counts.4, counts.5),
            BlockLoc::DeferredDisk(_) => (counts.0, counts.1, counts.2, counts.3, counts.4 + 1, counts.5),
            BlockLoc::Dead => (counts.0, counts.1, counts.2, counts.3, counts.4, counts.5 + 1),
        };
    }
    counts
}

/// Spilled payload load outcome. `Transient` must never tombstone;
/// `Missing` is a confirmed miss (tier entry gone / file corrupt).
pub(super) enum SpilledLoad {
    Hit(Arc<[u8]>),
    Transient,
    Missing,
}

/// Outcome of `restore_spilled_into`: bound destination, transient
/// (retryable per page, no tombstone), or confirmed missing.
pub(super) enum SpilledInto {
    Restored(i32),
    Transient,
    Missing,
}

impl RadixKvManager {
    /// Load one spilled page's payload. RAM via `get_page_checked`
    /// (`Arc`, no copy), disk via `read_disk_with_retry` (`Arc`, no
    /// copy). With `touch == false` disk hits are recorded in
    /// `disk_hits` for a single batched `touch_many` flush instead
    /// of touching under a lock per page.
    pub(super) fn load_spilled_page(
        &mut self,
        h: u64,
        page_bytes: usize,
        stats: &mut RestoreStats,
        touch: bool,
        disk_hits: &mut Vec<(bool, u64)>,
    ) -> SpilledLoad {
        match self.blocks.get(&h).map(|b| b.loc) {
            Some(BlockLoc::Ram(rh)) => {
                let t = Instant::now();
                let hit = self.ram_tier.get_page_checked(rh, page_bytes);
                stats.ram_ms += t.elapsed().as_secs_f64() * 1_000.0;
                match hit {
                    Some(bytes) if bytes.len() == page_bytes => SpilledLoad::Hit(bytes),
                    _ => {
                        // Confirmed-missing Ram payload: counted here,
                        // so `restore_spilled_into` must not count it
                        // again from `planned_loc`.
                        stats.pages_dead += 1;
                        self.tombstone_dead_spilled_block(h);
                        SpilledLoad::Missing
                    }
                }
            }
            Some(BlockLoc::Disk(dh)) | Some(BlockLoc::PendingDisk { hash: dh, .. }) => {
                let t = Instant::now();
                let read = self.read_disk_with_retry(false, dh, page_bytes, touch);
                stats.disk_ms += t.elapsed().as_secs_f64() * 1_000.0;
                match read {
                    DiskRead::Hit(bytes) if bytes.len() == page_bytes => {
                        if !touch {
                            disk_hits.push((false, dh));
                        }
                        SpilledLoad::Hit(bytes)
                    }
                    DiskRead::Transient => SpilledLoad::Transient,
                    _ => {
                        // Confirmed-missing Disk/PendingDisk payload
                        // (never a Transient): counted here, once.
                        stats.pages_dead += 1;
                        self.tombstone_dead_spilled_block(h);
                        SpilledLoad::Missing
                    }
                }
            }
            // Parked or confirmed-dead payloads: no disk I/O, no prune.
            Some(BlockLoc::DeferredDisk(_)) | Some(BlockLoc::Dead) => SpilledLoad::Missing,
            _ => SpilledLoad::Missing,
        }
    }

    /// Flush collected disk hits under one index lock, then clear.
    pub(super) fn flush_disk_touches(&self, disk_hits: &mut Vec<(bool, u64)>) {
        if !disk_hits.is_empty() {
            if let Some(t) = self.disk_tier.as_ref() {
                t.touch_many(disk_hits);
            }
            disk_hits.clear();
        }
    }

    /// Bind a freshly H2D-copied page: flip the block to `Resident`,
    /// charge `block_refs` and the parent's `resident_children`.
    /// Returns false if the block vanished (caller syncs, then frees).
    pub(super) fn bind_restored_page(&mut self, h: u64, dst: i32) -> bool {
        let parent_hash = self.blocks.get(&h).map(|b| b.parent_hash);
        if let Some(blk) = self.blocks.get_mut(&h) {
            blk.loc = BlockLoc::Resident(dst);
            self.block_refs[dst as usize] += 1;
            if let Some(ph) = parent_hash.filter(|&ph| ph != 0) {
                if let Some(par) = self.blocks.get_mut(&ph) {
                    par.resident_children += 1;
                }
            }
            true
        } else {
            false
        }
    }

    /// Restore one spilled page into the pre-allocated queue (or a
    /// lazy allocation on a hit). Load-first: missing/transient
    /// pages consume no destination. A `Transient` load is retried
    /// once more (bounded backoff each pass) before reporting
    /// `Transient`; restored pages are bound, never rolled back.
    pub(super) fn restore_spilled_into(
        &mut self,
        kv: &mut PagedKvPool,
        h: u64,
        planned_loc: BlockLoc,
        page_bytes: usize,
        stream: *mut c_void,
        dst_queue: &mut VecDeque<i32>,
        stats: &mut RestoreStats,
        staging: &mut RestoreStaging,
        disk_hits: &mut Vec<(bool, u64)>,
    ) -> Result<SpilledInto> {
        stats.pages_attempted += 1;
        let mut load = self.load_spilled_page(h, page_bytes, stats, false, disk_hits);
        if matches!(load, SpilledLoad::Transient) {
            // Retry only this page, with the same bounded backoff.
            load = self.load_spilled_page(h, page_bytes, stats, false, disk_hits);
        }
        let SpilledLoad::Hit(bytes) = load else {
            match load {
                SpilledLoad::Transient => return Ok(SpilledInto::Transient),
                SpilledLoad::Missing => {
                    if matches!(planned_loc, BlockLoc::DeferredDisk(_)) {
                        stats.pages_deferred += 1;
                    } else if matches!(planned_loc, BlockLoc::Dead) {
                        stats.pages_dead += 1;
                    }
                    return Ok(SpilledInto::Missing);
                }
                SpilledLoad::Hit(_) => unreachable!(),
            }
        };
        if bytes.len() != page_bytes {
            return Ok(SpilledInto::Missing);
        }
        let dst = self.take_dst(kv, dst_queue, stats)?;
        // Borrow the ring for this one copy when present;
        // `next_slot_indexed` advances the cursor and
        // `RestoreStaging` syncs the slot's event before it is reused.
        let stage_res = if let Some(ring) = self.spill_ring.as_mut() {
            staging.stage(kv, dst, &bytes, page_bytes, stream, Some(ring))
        } else {
            staging.stage(kv, dst, &bytes, page_bytes, stream, None)
        };
        if let Err(e) = stage_res {
            // `stage` may have issued an H2D whose completion event
            // was never recorded (record failure) or whose sync
            // failed: drain every tracked event and the stream
            // before freeing `dst`, so it is never reused under DMA.
            let _ = staging.sync_all();
            let _ = cuda_check(unsafe { crate::cuda::cudaStreamSynchronize(stream) }, "radix restore spilled page stage-error sync");
            self.release_pages(kv, &[dst]);
            return Err(e);
        }
        if self.bind_restored_page(h, dst) {
            stats.note_restored(planned_loc, page_bytes);
            Ok(SpilledInto::Restored(dst))
        } else {
            // Block vanished while the copy was in flight: sync
            // before freeing so the destination is never reused
            // under DMA, then report a miss (checkpoint retry).
            let _ = staging.sync_all();
            self.release_pages(kv, &[dst]);
            Ok(SpilledInto::Missing)
        }
    }

    /// Single-page convenience over the batched pipeline: load, then
    /// allocate one page and H2D it directly (no staging ring).
    /// Missing/transient return `None` before any allocation.
    #[cfg(test)]
    pub(super) fn restore_spilled_page(
        &mut self,
        kv: &mut PagedKvPool,
        h: u64,
        page_bytes: usize,
        stream: *mut c_void,
    ) -> Result<Option<i32>> {
        let mut stats = RestoreStats::default();
        let mut disk_hits = Vec::new();
        let bytes = match self.load_spilled_page(h, page_bytes, &mut stats, true, &mut disk_hits) {
            SpilledLoad::Hit(b) => b,
            SpilledLoad::Transient | SpilledLoad::Missing => return Ok(None),
        };
        let dst = self.alloc_pages_batch(kv, 1)?[0];
        let dst_ptr = unsafe { (kv.global_pool.ptr as *mut u8).add(dst as usize * page_bytes) } as *mut c_void;
        let copy_res = unsafe {
            cuda_check(
                cudaMemcpyAsync(dst_ptr, bytes.as_ptr() as *const c_void, page_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "radix restore spilled page",
            )
        };
        if let Err(e) = copy_res {
            // Drain the stream before freeing `dst` (same rule as
            // `restore_spilled_into`): an error from the copy call
            // must not be assumed to mean nothing was enqueued.
            let _ = cuda_check(unsafe { crate::cuda::cudaStreamSynchronize(stream) }, "radix restore spilled page copy-error sync");
            self.release_pages(kv, &[dst]);
            return Err(e);
        }
        if self.bind_restored_page(h, dst) {
            Ok(Some(dst))
        } else {
            cuda_check(unsafe { crate::cuda::cudaStreamSynchronize(stream) }, "radix restore vanished block sync")?;
            self.release_pages(kv, &[dst]);
            Ok(None)
        }
    }
}

/// H2D staging through a `PinnedRing`: one `Event` per slot,
/// synchronized only when that slot is about to be reused (or at
/// `sync_all`). Without a ring, copies go directly from the `Arc`
/// and the stream is synced before the `Arc` drops.
pub(super) struct RestoreStaging {
    events: Vec<Option<Event>>,
    pub(super) h2d_issued: bool,
    h2d_ms: f64,
}

impl Default for RestoreStaging {
    fn default() -> Self {
        Self { events: Vec::new(), h2d_issued: false, h2d_ms: 0.0 }
    }
}

impl RestoreStaging {
    fn ensure_events(&mut self) {
        if self.events.is_empty() {
            self.events = (0..PINNED_RING_SLOTS).map(|_| None).collect();
        }
    }

    /// Stage `bytes` into `dst` (`page_bytes` each). Returns false
    /// only on a vanished-block guard handled by the caller.
    pub(super) fn stage(
        &mut self,
        kv: &PagedKvPool,
        dst: i32,
        bytes: &Arc<[u8]>,
        page_bytes: usize,
        stream: *mut c_void,
        ring: Option<&mut PinnedRing>,
    ) -> Result<()> {
        let t = Instant::now();
        let res = self.stage_inner(kv, dst, bytes, page_bytes, stream, ring);
        self.h2d_ms += t.elapsed().as_secs_f64() * 1_000.0;
        res
    }

    fn stage_inner(
        &mut self,
        kv: &PagedKvPool,
        dst: i32,
        bytes: &Arc<[u8]>,
        page_bytes: usize,
        stream: *mut c_void,
        ring: Option<&mut PinnedRing>,
    ) -> Result<()> {
        let dst_ptr = unsafe { (kv.global_pool.ptr as *mut u8).add(dst as usize * page_bytes) } as *mut c_void;
        if let Some(ring) = ring {
            self.ensure_events();
            let (idx, slot) = ring.next_slot_indexed();
            if let Some(ev) = self.events[idx].take() {
                ev.synchronize()?;
            }
            if bytes.len() > slot.bytes || page_bytes > slot.bytes {
                return Err(anyhow::anyhow!("restore staging slot too small: page {page_bytes} > slot {}", slot.bytes));
            }
            // Allocate the completion event BEFORE issuing the H2D:
            // a copy enqueued without a tracked event must never be
            // orphaned by a later allocation failure. Allocation
            // failure here means no copy was issued, so `?` is safe.
            let ev = Event::new(false)?;
            slot.as_mut_slice()[..page_bytes].copy_from_slice(&bytes[..page_bytes]);
            cuda_check(
                unsafe { cudaMemcpyAsync(dst_ptr, slot.ptr as *const c_void, page_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream) },
                "radix restore spilled page (pinned)",
            )?;
            if let Err(e) = ev.record(stream) {
                // The H2D is already enqueued but has no event to
                // track it: drain the stream unconditionally before
                // propagating, so no caller can free `dst` or reuse
                // the slot while the copy is in flight.
                let _ = cuda_check(unsafe { crate::cuda::cudaStreamSynchronize(stream) }, "radix restore spilled page (pinned) record-failure sync");
                return Err(e);
            }
            self.events[idx] = Some(ev);
            self.h2d_issued = true;
            Ok(())
        } else {
            cuda_check(
                unsafe { cudaMemcpyAsync(dst_ptr, bytes.as_ptr() as *const c_void, page_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream) },
                "radix restore spilled page",
            )?;
            self.h2d_issued = true;
            // No pinned buffer to overlap: sync before the Arc drops.
            cuda_check(unsafe { crate::cuda::cudaStreamSynchronize(stream) }, "radix restore spilled page sync")
        }
    }

    /// This attempt's staged-H2D CPU issue time.
    pub(super) fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }

    /// Add this attempt's staged-H2D time into `stats` (exactly
    /// once per attempt; see `enrich_report_with_staging`).
    pub(super) fn fold_h2d_ms(&self, stats: &mut RestoreStats) {
        stats.h2d_ms += self.h2d_ms;
    }

    /// Synchronize every pending slot event (once). Safe to call
    /// when nothing is pending.
    pub(super) fn sync_all(&mut self) -> Result<()> {
        for ev in self.events.iter_mut() {
            if let Some(ev) = ev.take() {
                ev.synchronize()?;
            }
        }
        Ok(())
    }
}

impl RestoreStats {
    /// Record one restored spilled page by its planned loc.
    pub(super) fn note_restored(&mut self, loc: BlockLoc, page_bytes: usize) {
        match loc {
            BlockLoc::Ram(_) => self.pages_ram += 1,
            BlockLoc::Disk(_) => self.pages_disk += 1,
            BlockLoc::PendingDisk { .. } => self.pages_pending_disk += 1,
            _ => {}
        }
        self.bytes_spilled += page_bytes as u64;
    }
}

impl RadixKvManager {
    /// Pre-allocate `n` spilled-page destinations once (one
    /// reconcile). On failure the queue is empty and callers fall
    /// back to a lazy per-hit allocation, so a missing/transient
    /// page never forces an allocation it does not need.
    pub(super) fn preallocate_spilled(
        &mut self,
        kv: &mut PagedKvPool,
        n: usize,
        stats: &mut RestoreStats,
    ) -> VecDeque<i32> {
        if n == 0 {
            return VecDeque::new();
        }
        let t = Instant::now();
        let pages = self.alloc_pages_batch(kv, n).unwrap_or_default();
        stats.alloc_ms += t.elapsed().as_secs_f64() * 1_000.0;
        pages.into()
    }

    /// Next destination: the pre-allocated queue, else one lazy
    /// allocation (reconcile already happened in the batch).
    pub(super) fn take_dst(
        &mut self,
        kv: &mut PagedKvPool,
        queue: &mut VecDeque<i32>,
        stats: &mut RestoreStats,
    ) -> Result<i32> {
        if let Some(dst) = queue.pop_front() {
            return Ok(dst);
        }
        let t = Instant::now();
        let dst = self.alloc_pages_no_reconcile(kv, 1)?[0];
        stats.alloc_ms += t.elapsed().as_secs_f64() * 1_000.0;
        Ok(dst)
    }
}

/// Bounded backoff for transient disk reads (initial + 3 retries).
pub(super) const TRANSIENT_DELAYS_MS: [u64; 3] = [2, 5, 10];

#[cfg(test)]
#[path = "restore_batch_tests.rs"]
mod tests;
