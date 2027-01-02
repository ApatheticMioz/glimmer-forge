//! Engine-facing restore/insert adapter over the single-owner KV state
//! machine: GPU page binding, SWA/DFlash tail block transfer and snapshot
//! insertion. All cache policy, capacity checks, leases, attribution and
//! durability live in `kvcore`.

use super::blocks::{
    capture_gpu_page_public, RadixKvManager, SnapTier,
    RADIX_SUB_ALIGN, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS,
};
use super::kvcore::components::ComponentKind;
use super::kvcore::keys::BlockKey;
use super::kvcore::records::{RecordKey, RecordKind};
use super::tail_blocks::{
    dflash_geom, restore_dflash_block, SWA_RING_PAGES,
};
use crate::cuda::{
    cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize, cuda_check,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;
use super::restore_types::{RestoreOutcome, RestoreReport};
#[cfg(test)]
use super::adapter_capture::synthetic_payload;

impl RadixKvManager {

    pub fn match_and_restore(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        swa_slot: usize,
        dflash_slot: usize,
        stream: *mut c_void,
    ) -> Result<RestoreOutcome> {
        let test_capture = self.test_capture_mode();
        self.tick += 1;
        let free_pages_before = kv.free_pages.len() as u32;
        let evict_base = (
            self.evict_select_ms,
            self.evict_select_count,
            self.evict_d2h_ms,
            self.evict_spill_ms,
            self.evict_spill_pages,
            self.evict_spill_bytes,
            self.evictions,
            self.ram_spills,
        );
        let mut peak_pending_jobs = self.core.machine().pending_jobs_snapshot();
        let mut peak_pending_bytes = self.core.machine().reserved_bytes();
        let t_scan = Instant::now();
        let prompt = self.prompt_chain_for_restore(tokens);
        let t_core = Instant::now();
        let core_report = self.core_machine_restore(&prompt);
        let snap_resolve_ms = t_core.elapsed().as_secs_f64() * 1_000.0;
        let pk = self.core.machine().pending_jobs_snapshot();
        let pb = self.core.machine().reserved_bytes();
        peak_pending_jobs = peak_pending_jobs.max(pk);
        peak_pending_bytes = peak_pending_bytes.max(pb);
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1_000.0;
        self.report_restore_diag(&core_report);
        let Some(selected) = core_report.selected else {
            let tier = "cold";
            let mut rep = self.restore_failure_report(&core_report, scan_ms / 1_000.0);
            rep.tier = tier;
            rep.scan_ms = scan_ms;
            rep.snap_resolve_ms = snap_resolve_ms;
            rep.free_pages_before = free_pages_before;
            rep.free_pages_after = kv.free_pages.len() as u32;
            rep.peak_pending_jobs = peak_pending_jobs;
            rep.peak_pending_bytes = peak_pending_bytes;
            tracing::debug!(
                tier = rep.tier,
                initial_structural_tokens = rep.initial_structural_tokens,
                effective_tokens = rep.effective_tokens,
                retries = rep.retries,
                missing_page_idx = ?rep.missing_page_idx,
                first_unmatched_page_idx = ?rep.first_unmatched_page_idx,
                first_unmatched_token_pos = ?rep.first_unmatched_token_pos,
                deepest_matching_page_idx = ?rep.deepest_matching_page_idx,
                structural_stop_reason = ?rep.structural_stop_reason,
                structural_stop_drop_reason = ?rep.structural_stop_drop_reason,
                deepest_usable_page_idx = ?rep.deepest_usable_page_idx,
                deepest_usable_tokens = rep.deepest_usable_tokens,
                eviction_id = ?rep.eviction_id,
                reason = rep.reason,
                "radix restore report"
            );
            if matches!(
                rep.reason,
                "snap_missing_dependency" | "transient" | "not_ready"
            ) {
                tracing::warn!(
                    tier = rep.tier,
                    initial_structural_tokens = rep.initial_structural_tokens,
                    effective_tokens = rep.effective_tokens,
                    retries = rep.retries,
                    missing_page_idx = ?rep.missing_page_idx,
                    first_unmatched_page_idx = ?rep.first_unmatched_page_idx,
                    first_unmatched_token_pos = ?rep.first_unmatched_token_pos,
                    deepest_matching_page_idx = ?rep.deepest_matching_page_idx,
                    structural_stop_reason = ?rep.structural_stop_reason,
                    structural_stop_drop_reason = ?rep.structural_stop_drop_reason,
                    deepest_usable_page_idx = ?rep.deepest_usable_page_idx,
                    deepest_usable_tokens = rep.deepest_usable_tokens,
                    eviction_id = ?rep.eviction_id,
                    reason = rep.reason,
                    "radix restore miss"
                );
            }
            return Ok(RestoreOutcome {
                matched_tokens: 0,
                page_tbl: Vec::new(),
                df_restored: false,
                hd_restored: None,
                report: rep,
            });
        };
        let Some(snap) = self.core.machine().snapped(selected).cloned() else {
            anyhow::bail!("restored snapshot vanished");
        };
        let Some(chain) = self.core.machine().chain_of(snap.anchor_page) else {
            anyhow::bail!("restored snapshot chain invalid");
        };
        let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        let mut page_tbl: Vec<i32> = Vec::with_capacity(chain.len());
        let mut report = self.restore_failure_report(&core_report, scan_ms / 1_000.0);
        report.tier = "vram";
        report.reason = if core_report.final_reason == "ok_after_fallback" {
            "ok_after_fallback"
        } else {
            "ok"
        };
        report.scan_ms = scan_ms;
        report.snap_resolve_ms = snap_resolve_ms;
        report.free_pages_before = free_pages_before;
        report.destination_pages_requested = chain.len() as u32;
        let t_ack = Instant::now();
        let ack_count = chain
            .iter()
            .filter(|k| {
                self.core
                    .machine()
                    .page(**k)
                    .is_some_and(|n| n.loc.gpu.is_some())
            })
            .count() as u32;
        report.ack_reconcile_ms = t_ack.elapsed().as_secs_f64() * 1_000.0;
        report.ack_reconcile_count = ack_count;
        let mut pages_resident = 0u32;
        let mut pages_ram = 0u32;
        let mut pages_disk = 0u32;
        let mut alloc_ms = 0.0f64;
        let mut lazy_alloc_ms = 0.0f64;
        let mut lazy_alloc_pages = 0u32;
        let mut disk_ms = 0.0f64;
        let t_copy = Instant::now();
        // Bulk-reserve destination pages once; on refusal fall back to lazy
        // per-page allocation with exact counts/timing.
        let need_alloc = chain
            .iter()
            .filter(|k| {
                self.core
                    .machine()
                    .page(**k)
                    .is_none_or(|n| n.loc.gpu.is_none())
            })
            .count();
        let mut bulk_left: Vec<i32> = Vec::new();
        let mut bulk_reserve_ok = false;
        let mut bulk_reserve_ms = 0.0f64;
        let mut bulk_reserved_pages = 0u32;
        if need_alloc > 0 {
            let t_bulk = Instant::now();
            match self.alloc_pages(kv, need_alloc) {
                Ok(pages) => {
                    bulk_reserved_pages = pages.len() as u32;
                    bulk_reserve_ok = true;
                    bulk_left = pages;
                }
                Err(_) => {
                    bulk_left.clear();
                }
            }
            bulk_reserve_ms = t_bulk.elapsed().as_secs_f64() * 1_000.0;
            alloc_ms += bulk_reserve_ms;
        }
        report.bulk_reserve_ok = bulk_reserve_ok;
        report.bulk_reserve_ms = bulk_reserve_ms;
        report.bulk_reserved_pages = bulk_reserved_pages;
        let pk = self.core.machine().pending_jobs_snapshot();
        let pb = self.core.machine().reserved_bytes();
        peak_pending_jobs = peak_pending_jobs.max(pk);
        peak_pending_bytes = peak_pending_bytes.max(pb);

        let fail = |mgr: &mut RadixKvManager,
                    kv: &mut PagedKvPool,
                    page_tbl: &mut Vec<i32>,
                    bulk_left: &mut Vec<i32>,
                    reason: &'static str,
                    report: RestoreReport|
         -> RestoreOutcome {
            mgr.release_pages(kv, bulk_left);
            bulk_left.clear();
            mgr.release_pages(kv, page_tbl);
            page_tbl.clear();
            let mut rep = report;
            rep.reason = reason;
            rep.effective_tokens = 0;
            rep.free_pages_after = kv.free_pages.len() as u32;
            RestoreOutcome {
                matched_tokens: 0,
                page_tbl: Vec::new(),
                df_restored: false,
                hd_restored: None,
                report: rep,
            }
        };

        for key in &chain {
            let Some(node) = self.core.machine().page(*key).cloned() else {
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "spilled_page_missing", report));
            };
            if let Some(slot) = node.loc.gpu {
                let dst = slot as i32;
                if (dst as usize) >= self.active_refs.len() {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                self.active_refs[dst as usize] += 1;
                page_tbl.push(dst);
                pages_resident += 1;
                report.pages_attempted += 1;
                continue;
            }
            let dst = if let Some(p) = bulk_left.pop() {
                p
            } else {
                let t = Instant::now();
                lazy_alloc_pages += 1;
                let res = match self.alloc_pages(kv, 1) {
                    Ok(v) => v[0],
                    Err(_) => {
                        return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                    }
                };
                let ms = t.elapsed().as_secs_f64() * 1_000.0;
                lazy_alloc_ms += ms;
                alloc_ms += ms;
                res
            };
            let t = Instant::now();
            let Some(payload) = self
                .core
                .machine()
                .read_record_payload(RecordKey::page(*key))
            else {
                self.release_pages(kv, &[dst]);
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "spilled_page_missing", report));
            };
            disk_ms += t.elapsed().as_secs_f64() * 1_000.0;
            if payload.len() != page_bytes {
                self.release_pages(kv, &[dst]);
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "snap_length_mismatch", report));
            }
            let skip_test_copy = test_capture && stream.is_null();
            if page_bytes > 0 && !skip_test_copy {
                if stream.is_null()
                    || kv.global_pool.ptr.is_null()
                    || kv.global_pool.bytes < (dst as usize + 1) * page_bytes
                {
                    self.release_pages(kv, &[dst]);
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                let dst_ptr =
                    unsafe { (kv.global_pool.ptr as *mut u8).add(dst as usize * page_bytes) } as *mut c_void;
                let res = unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            dst_ptr,
                            payload.as_ptr() as *const c_void,
                            page_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "radix restore page H2D",
                    )
                    .and_then(|()| {
                        cuda_check(
                            cudaStreamSynchronize(stream),
                            "radix restore page sync",
                        )
                    })
                };
                if res.is_err() {
                    self.release_pages(kv, &[dst]);
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
            }
            self.bind_gpu_slot(Some(kv), *key, Some(dst as u32));
            if node.loc.ram {
                pages_ram += 1;
                self.ram_restores += 1;
            } else {
                pages_disk += 1;
            }
            report.pages_attempted += 1;
            page_tbl.push(dst);
        }

        // Restore paged component tail blocks (SWA per-64-token page and
        // DFlash per-128-token page blocks); no whole-ring snapshot blob.
        let swa_page_bytes = kv.n_swa_layers * kv.swa_layer_bytes;
        let swa_slot_bytes = SWA_RING_PAGES * swa_page_bytes;
        let mut swa_blocks: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut draft_blocks: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut menu_state: Option<Vec<u8>> = None;
        for td in &snap.tail_deps {
            let Some(rec) = self.core.machine().tail(*td).cloned() else {
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "snap_missing_dependency", report));
            };
            let Some(payload) = self
                .core
                .machine()
                .read_record_payload(RecordKey::new(rec.kind, *td))
            else {
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "snap_length_mismatch", report));
            };
            match rec.kind {
                RecordKind::SwaTail => {
                    if payload.len() != swa_page_bytes {
                        return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "snap_length_mismatch", report));
                    }
                    swa_blocks.push((rec.range_start, payload));
                }
                RecordKind::DraftTail => {
                    draft_blocks.push((rec.range_start, payload));
                }
                RecordKind::StateCheckpoint => menu_state = Some(payload),
                _ => {}
            }
        }
        if swa_slot_bytes > 0 {
            if swa_blocks.is_empty() || swa_page_bytes == 0 {
                return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "snap_length_mismatch", report));
            }
            // Every logical SWA page must map to a distinct physical ring slot;
            // emitting two logical pages into one slot would silently alias.
            let mut seen_slots = BTreeSet::new();
            for (logical_page, _) in &swa_blocks {
                let ring_slot = (*logical_page as usize) % SWA_RING_PAGES;
                if !seen_slots.insert(ring_slot) {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
            }
            let skip_test_copy = test_capture && stream.is_null();
            if !skip_test_copy {
                if stream.is_null() {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                if kv.swa_pool.ptr.is_null()
                    || kv.swa_pool.bytes < (swa_slot + 1) * swa_slot_bytes
                {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                let slot_ptr = unsafe {
                    (kv.swa_pool.ptr as *mut u8).add(swa_slot * swa_slot_bytes)
                } as *mut c_void;
                if cuda_check(
                    unsafe { cudaMemsetAsync(slot_ptr, 0, swa_slot_bytes, stream) },
                    "radix restore SWA ring clear",
                )
                .is_err()
                {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                for (logical_page, payload) in &swa_blocks {
                    let ring_slot = (*logical_page as usize) % SWA_RING_PAGES;
                    let dst = unsafe {
                        (kv.swa_pool.ptr as *mut u8)
                            .add((swa_slot * SWA_RING_PAGES + ring_slot) * swa_page_bytes)
                    } as *mut c_void;
                    if cuda_check(
                        unsafe {
                            cudaMemcpyAsync(
                                dst,
                                payload.as_ptr() as *const c_void,
                                swa_page_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                stream,
                            )
                        },
                        "radix restore SWA tail H2D",
                    )
                    .is_err()
                    {
                        return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                    }
                }
            }
        }
        let mut df_restored = false;
        if let Some(df) = drafter {
            if !draft_blocks.is_empty() {
                let geom = dflash_geom(df);
                let skip_test_copy = test_capture && stream.is_null();
                if skip_test_copy {
                    df_restored = true;
                } else if stream.is_null()
                    || df.ring_k.ptr.is_null()
                    || df.ring_v.ptr.is_null()
                    || df.ring_k.bytes < (dflash_slot + 1) * geom.slot_bytes
                    || df.ring_v.bytes < (dflash_slot + 1) * geom.slot_bytes
                {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                } else {
                    let slot_off = dflash_slot * geom.slot_bytes;
                    let slot_k = unsafe {
                        (df.ring_k.ptr as *mut u8).add(slot_off)
                    } as *mut c_void;
                    let slot_v = unsafe {
                        (df.ring_v.ptr as *mut u8).add(slot_off)
                    } as *mut c_void;
                    if cuda_check(
                        unsafe { cudaMemsetAsync(slot_k, 0, geom.slot_bytes, stream) },
                        "radix restore draft ring K clear",
                    )
                    .is_err()
                        || cuda_check(
                            unsafe { cudaMemsetAsync(slot_v, 0, geom.slot_bytes, stream) },
                            "radix restore draft ring V clear",
                        )
                        .is_err()
                    {
                        return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                    }
                    for (page_idx, payload) in &draft_blocks {
                        if let Err(e) = restore_dflash_block(df, dflash_slot, *page_idx as usize, payload, stream) {
                            let msg = format!("{e:#}");
                            let reason = if msg.contains("payload") || msg.contains("block length") {
                                "snap_length_mismatch"
                            } else {
                                "restore_error"
                            };
                            return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, reason, report));
                        }
                    }
                    df_restored = true;
                }
            }
        }
        if !stream.is_null()
            && (swa_slot_bytes > 0 || df_restored)
            && cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix restore tail sync").is_err()
        {
            return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
        }
        let hd_restored = menu_state.map(Arc::new);
        let matched_tokens = snap.token_end.min(tokens.len().max(1));
        self.hits_tokens += matched_tokens as u64;
        self.hits_count += 1;
        report.tier = if pages_ram > 0 && pages_resident == 0 {
            "ram"
        } else if pages_disk > 0 && pages_resident == 0 && pages_ram == 0 {
            "disk"
        } else {
            "vram"
        };
        report.effective_tokens = matched_tokens;
        report.deepest_usable_tokens = matched_tokens;
        report.pages_resident = pages_resident;
        report.pages_ram = pages_ram;
        report.pages_disk = pages_disk;
        report.bytes_spilled = self.evict_spill_bytes.saturating_sub(evict_base.5);
        report.alloc_ms = alloc_ms;
        report.lazy_alloc_pages = lazy_alloc_pages;
        report.lazy_alloc_ms = lazy_alloc_ms;
        report.disk_ms = disk_ms;
        report.h2d_ms = t_copy.elapsed().as_secs_f64() * 1_000.0;
        report.free_pages_after = kv.free_pages.len() as u32;
        report.evict_select_ms = (self.evict_select_ms - evict_base.0).max(0.0);
        report.evict_select_count = self.evict_select_count.saturating_sub(evict_base.1) as u32;
        report.d2h_ms = (self.evict_d2h_ms - evict_base.2).max(0.0);
        report.backpressure_ms = (self.evict_spill_ms - evict_base.3).max(0.0);
        report.pages_spilled = self.evict_spill_pages.saturating_sub(evict_base.4) as u32;
        report.pages_freed = self.evictions.saturating_sub(evict_base.6).saturating_add(0) as u32;
        let _ = evict_base.7;
        peak_pending_jobs = peak_pending_jobs.max(self.core.machine().pending_jobs_snapshot());
        peak_pending_bytes = peak_pending_bytes.max(self.core.machine().reserved_bytes());
        report.peak_pending_jobs = peak_pending_jobs;
        report.peak_pending_bytes = peak_pending_bytes;
        tracing::debug!(
            tier = report.tier,
            initial_structural_tokens = report.initial_structural_tokens,
            effective_tokens = report.effective_tokens,
            retries = report.retries,
            missing_page_idx = ?report.missing_page_idx,
            first_unmatched_page_idx = ?report.first_unmatched_page_idx,
            first_unmatched_token_pos = ?report.first_unmatched_token_pos,
            deepest_matching_page_idx = ?report.deepest_matching_page_idx,
            structural_stop_reason = ?report.structural_stop_reason,
            structural_stop_drop_reason = ?report.structural_stop_drop_reason,
            deepest_usable_page_idx = ?report.deepest_usable_page_idx,
            deepest_usable_tokens = report.deepest_usable_tokens,
            eviction_id = ?report.eviction_id,
            reason = report.reason,
            "radix restore report"
        );
        if report.reason == "ok" && report.retries > 0 {
            tracing::warn!(
                tier = report.tier,
                initial_structural_tokens = report.initial_structural_tokens,
                effective_tokens = report.effective_tokens,
                retries = report.retries,
                first_unmatched_page_idx = ?report.first_unmatched_page_idx,
                first_unmatched_token_pos = ?report.first_unmatched_token_pos,
                deepest_matching_page_idx = ?report.deepest_matching_page_idx,
                structural_stop_reason = ?report.structural_stop_reason,
                structural_stop_drop_reason = ?report.structural_stop_drop_reason,
                deepest_usable_page_idx = ?report.deepest_usable_page_idx,
                deepest_usable_tokens = report.deepest_usable_tokens,
                eviction_id = ?report.eviction_id,
                reason = report.reason,
                "radix restore fallback reported ok"
            );
        }
        tracing::debug!(tier=report.tier, ack_ms=report.ack_reconcile_ms, ack_n=report.ack_reconcile_count, free_before=report.free_pages_before, free_after=report.free_pages_after, dest_req=report.destination_pages_requested, bulk_ok=report.bulk_reserve_ok, bulk_ms=report.bulk_reserve_ms, bulk_pages=report.bulk_reserved_pages, lazy_pages=report.lazy_alloc_pages, lazy_ms=report.lazy_alloc_ms, evict_sel_ms=report.evict_select_ms, evict_sel_n=report.evict_select_count, pages_freed=report.pages_freed, pages_spilled=report.pages_spilled, d2h_ms=report.d2h_ms, backpressure_ms=report.backpressure_ms, peak_pending_jobs=report.peak_pending_jobs, peak_pending_bytes=report.peak_pending_bytes, first_failed_idx=?report.first_failed_page_idx, first_failed_planned=report.first_failed_page_planned_tier, first_failed_current=report.first_failed_page_current_tier, first_failed_evict=?report.first_failed_page_eviction_id, "radix restore diagnostics");
        Ok(RestoreOutcome {
            matched_tokens,
            page_tbl,
            df_restored,
            hd_restored,
            report,
        })
    }

    fn core_machine_restore(
        &mut self,
        prompt: &[BlockKey],
    ) -> super::kvcore::records::RestoreReport {
        self.core.machine_mut().restore(prompt)
    }

    pub fn insert_prefix_with_tier(
        &mut self,
        eng: &mut GlimmerEngine,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        df_slot: Option<usize>,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        tier: SnapTier,
    ) -> Result<()> {
        self.insert_prefix_impl(
            &mut eng.kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            df_slot.unwrap_or(0),
            hidraft_arc,
            eng.stream.raw,
            tier,
        )
    }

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
        self.insert_prefix_impl(
            kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            dflash_slot,
            hidraft_arc,
            stream,
            SnapTier::Reply,
        )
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
        let page_bytes = kv.n_global_layers * crate::engine::KV_GLOBAL_LAYER_BYTES;
        self.validate_insert_capture(kv, drafter, stream, page_bytes)?;
        let mut parent: Option<BlockKey> = None;
        let mut off = 0usize;
        let mut bidx = 0usize;
        let mut resident_pages: Vec<(BlockKey, i32)> = Vec::new();
        let mut chain_keys: Vec<BlockKey> = Vec::new();
        while off < aligned_len {
            let blen = (aligned_len - off).min(KV_GLOBAL_PAGE);
            if blen < KV_GLOBAL_PAGE && off + blen != aligned_len {
                break;
            }
            if bidx >= page_tbl.len() {
                break;
            }
            let key = self.page_key_for(parent, bidx as u32, &tokens[off..off + blen]);
            let p_new = page_tbl[bidx];
            let prev_gpu = self.core.machine().page(key).and_then(|n| n.loc.gpu);
            let existed = self.core.machine().page(key).is_some();
            if existed {
                let _ = self.core.machine_mut().put_page_with_slot(
                    key,
                    parent,
                    bidx as u32,
                    blen as u16,
                    "",
                    Some(p_new as u32),
                );
                if let Some(node) = self.core.machine_mut().page_mut(key) {
                    node.touch = tick;
                    let c = node.comp_mut(ComponentKind::Full);
                    c.present = true;
                    c.last_use = tick;
                }
            } else {
                self.core.machine_mut().put_page_with_slot(
                    key,
                    parent,
                    bidx as u32,
                    blen as u16,
                    "",
                    Some(p_new as u32),
                )?;
            }
            if prev_gpu != Some(p_new as u32) {
                if let Some(old_slot) = prev_gpu {
                    let oi = old_slot as usize;
                    if oi < self.block_refs.len() {
                        self.block_refs[oi] = self.block_refs[oi].saturating_sub(1);
                        if oi < self.active_refs.len()
                            && self.active_refs[oi] == 0
                            && self.block_refs[oi] == 0
                        {
                            kv.free_pages.push(old_slot as i32);
                        }
                    }
                }
                if (p_new as usize) < self.block_refs.len() {
                    self.block_refs[p_new as usize] += 1;
                }
            }
            let payload = if page_bytes == 0 {
                Vec::new()
            } else {
                #[cfg(test)]
                {
                    if self.test_capture_mode() {
                        synthetic_payload(key, page_bytes)
                    } else {
                        capture_gpu_page_public(kv, p_new, page_bytes, stream)?
                    }
                }
                #[cfg(not(test))]
                {
                    capture_gpu_page_public(kv, p_new, page_bytes, stream)?
                }
            };
            if !payload.is_empty() {
                self.core
                    .machine_mut()
                    .store_mem_payload(RecordKey::page(key), Arc::from(payload));
            }
            resident_pages.push((key, p_new));
            chain_keys.push(key);
            parent = Some(key);
            off += blen;
            bidx += 1;
        }
        let min_tok = if tier == SnapTier::System {
            SNAP_SYSTEM_MIN_TOKENS
        } else {
            SNAP_MIN_TOKENS
        };
        if aligned_len >= min_tok && off == aligned_len && !chain_keys.is_empty() {
            // Anchor snapshots on a full 128-token page boundary so any
            // longer prompt sharing this prefix matches the chained anchor
            // page (partial-page anchors only match the exact same length).
            let tick_end = aligned_len;
            let last_anchor = *chain_keys.last().expect("non-empty");
            let bidx_u32 = (bidx - 1) as u32;
            let full_pages = tick_end / KV_GLOBAL_PAGE;
            let (snap_anchor, snap_chain, snap_bidx, snap_tick_end) = if full_pages >= 1 {
                (
                    chain_keys[full_pages - 1],
                    chain_keys[..full_pages].to_vec(),
                    (full_pages - 1) as u32,
                    full_pages * KV_GLOBAL_PAGE,
                )
            } else {
                (last_anchor, chain_keys.clone(), bidx_u32, tick_end)
            };
            // Single authority: this insert alone decides snap token_end,
            // tail capture horizon and required_mask. If capturing at
            // `aligned_len` would clamp away a page required at
            // `snap_tick_end`, publish nothing (structural pages stay).
            let has_swa = kv.n_swa_layers * kv.swa_layer_bytes > 0;
            let has_draft = drafter.is_some();
            let mut snap_anchor = snap_anchor;
            let mut snap_chain = snap_chain;
            let mut snap_bidx = snap_bidx;
            let mut snap_tick_end = snap_tick_end;
            let mut clamps = super::kvcore::window::capture_clamps_required(
                snap_tick_end,
                aligned_len,
                has_swa,
                has_draft,
            );
            if clamps {
                // A full-page anchor whose SWA window was overwritten by the
                // current capture horizon cannot be captured safely. Fall back
                // to the last (partial) page anchor at the current aligned
                // length, whose wrapped tail closure is still resident; this
                // keeps completed conversations cacheable instead of dropping
                // them entirely (e.g. 2160 tokens -> partial 2160 anchor rather
                // than a clamped 2048 full-page anchor).
                if tick_end > full_pages * KV_GLOBAL_PAGE {
                    let partial_clamps = super::kvcore::window::capture_clamps_required(
                        tick_end,
                        aligned_len,
                        has_swa,
                        has_draft,
                    );
                    if !partial_clamps {
                        snap_anchor = last_anchor;
                        snap_chain = chain_keys.clone();
                        snap_bidx = bidx_u32;
                        snap_tick_end = tick_end;
                        clamps = false;
                    }
                }
            }
            let existing = self
                .core
                .machine()
                .snaps
                .values()
                .find(|s| s.anchor_page == snap_anchor && s.token_end == snap_tick_end)
                .map(|s| s.key);
            let existing_durable = existing.is_some_and(|key| {
                self.core
                    .machine()
                    .snapped(key)
                    .is_some_and(|s| s.loc.has_durable_disk())
            });
            if let Some(existing_key) = existing.filter(|_| existing_durable) {
                // Committed snapshots are immutable: tier/priority is part of
                // the snapshot key binding and DB row, so a later insert at a
                // different tier must never rewrite the existing record. Only
                // recency changes; a different-tier snapshot is not fabricated
                // under the committed key.
                if let Some(s) = self.core.machine_mut().snaps.get_mut(&existing_key) {
                    s.touch = tick;
                }
                let needs_upgrade = !clamps
                    && self.existing_tail_missing(existing_key, RecordKind::DraftTail);
                if needs_upgrade {
                    if let Some(df) = drafter {
                        let mut pending = Vec::new();
                        let mut deps = Vec::new();
                        let snap_rec = self.core.machine().snapped(existing_key).cloned();
                        let (chain, snap_te) = match snap_rec
                            .as_ref()
                            .and_then(|s| self.core.machine().chain_of(s.anchor_page).map(|c| (c, s.token_end)))
                        {
                            Some((c, te)) => (c, te),
                            None => (chain_keys.clone(), tick_end),
                        };
                        let preexisting: BTreeSet<BlockKey> =
                            self.core.machine().tails.keys().copied().collect();
                        if let Err(e) = self.build_draft_tail_blocks(
                            df,
                            &chain,
                            snap_te,
                            snap_te,
                            dflash_slot,
                            stream,
                            &mut pending,
                            &mut deps,
                        ) {
                            let rks: Vec<RecordKey> = pending.iter().map(|(rk, _)| *rk).collect();
                            self.cleanup_tails(&rks, &preexisting);
                            return Err(e);
                        }
                        if !pending.is_empty() && self.spill_pending_tails(&pending) {
                            let _ = self
                                .core
                                .machine_mut()
                                .attach_tails_to_snap(existing_key, &deps);
                        } else if !pending.is_empty() {
                            let rks: Vec<RecordKey> = pending.iter().map(|(rk, _)| *rk).collect();
                            self.cleanup_tails(&rks, &preexisting);
                        }
                    }
                }
                self.core.machine_mut().bump_version();
                self.restore_gpu_slots(&resident_pages);
                return Ok(());
            }
            if let Some(stale_key) = existing.filter(|_| !existing_durable) {
                // A previously rejected snapshot is retained in memory only
                // (loc.disk=None); it must not shadow a later retry once
                // capacity/closure conditions allow durable admission.
                self.core.machine_mut().snaps.remove(&stale_key);
                self.core.machine_mut().snap_closure_expected.remove(&stale_key);
            }
            if clamps {
                return Ok(());
            }
            let snap_key = self.snap_key_for(snap_anchor, snap_tick_end, tier);
            let lineage = format!("{}:{}", chain_keys[0].hex(), snap_anchor.hex());
            let mut tail_deps: Vec<BlockKey> = Vec::new();
            let mut pending_tails: Vec<(RecordKey, Arc<[u8]>)> = Vec::new();
            let preexisting_tails: BTreeSet<BlockKey> =
                self.core.machine().tails.keys().copied().collect();
            if let Err(e) = self.build_swa_tail_blocks(
                kv,
                &snap_chain,
                snap_tick_end,
                snap_tick_end,
                swa_slot,
                stream,
                &mut pending_tails,
                &mut tail_deps,
            ) {
                let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                self.cleanup_tails(&rks, &preexisting_tails);
                return Err(e);
            }
            if let Some(df) = drafter {
                if let Err(e) = self.build_draft_tail_blocks(
                    df,
                    &snap_chain,
                    snap_tick_end,
                    snap_tick_end,
                    dflash_slot,
                    stream,
                    &mut pending_tails,
                    &mut tail_deps,
                ) {
                    let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                    self.cleanup_tails(&rks, &preexisting_tails);
                    return Err(e);
                }
            }
            if let Some(hd_arc) = hidraft_arc {
                if !hd_arc.is_empty() && hd_arc.len() <= self.hidraft_budget {
                    let payload: Arc<[u8]> = Arc::from(hd_arc.as_slice());
                    let key = self.insert_tail_payload_block(
                        ComponentKind::State,
                        snap_anchor,
                        snap_tick_end as u32,
                        snap_tick_end as u32 + 1,
                        snap_tick_end,
                        payload.clone(),
                    );
                    pending_tails.push((RecordKey::new(RecordKind::StateCheckpoint, key), payload));
                    tail_deps.push(key);
                }
            }
            // Derivation failure skips publication (structural pages stay).
            let required_mask = match self.derived_required_mask(
                snap_anchor, snap_tick_end, &snap_chain, &tail_deps, has_swa, has_draft,
            ) {
                Ok(mask) => mask,
                Err(_) => {
                    let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                    self.cleanup_tails(&rks, &preexisting_tails);
                    return Ok(());
                }
            };
            let spilled = self.spill_pending_tails(&pending_tails);
            let admitted = spilled
                && self.persist_snapshot(
                    snap_key,
                    snap_anchor,
                    snap_bidx,
                    &lineage,
                    tier,
                    tail_deps,
                    required_mask,
                );
            if !admitted {
                let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                self.cleanup_tails(&rks, &preexisting_tails);
            } else {
                self.prune_tails_for(snap_anchor, snap_tick_end);
                self.restore_gpu_slots(&resident_pages);
            }
        }
        Ok(())
    }

    fn restore_gpu_slots(&mut self, resident_pages: &[(BlockKey, i32)]) {
        for (key, page) in resident_pages {
            self.bind_gpu_slot(None, *key, Some(*page as u32));
        }
    }

    fn existing_tail_missing(&self, snap_key: BlockKey, kind: RecordKind) -> bool {
        let Some(snap) = self.core.machine().snapped(snap_key) else {
            return true;
        };
        !snap.tail_deps.iter().any(|t| {
            self.core
                .machine()
                .tail(*t)
                .is_some_and(|r| r.kind == kind)
        })
    }
}
