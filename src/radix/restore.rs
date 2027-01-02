//! Engine-facing restore/insert adapter over the single-owner KV state
//! machine: GPU page binding, SWA/DFlash tail block transfer and snapshot
//! insertion. All cache policy, capacity checks, leases, attribution and
//! durability live in `kvcore`.

use super::blocks::RadixKvManager;
use super::blocks_capture::copy_gpu_page_d2d;
use super::kvcore::records::{RecordKey, RecordKind};
use super::tail_blocks::{
    dflash_geom, restore_dflash_block, SWA_RING_PAGES,
};
use crate::cuda::{
    cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize, cuda_check,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::DFlash2Drafter;
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;
use super::restore_types::{RestoreOutcome, RestoreReport};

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
        let peak_pending_jobs = self.core.machine().pending_jobs_snapshot();
        let peak_pending_bytes = self.core.machine().reserved_bytes();
        let t_scan = Instant::now();
        let prompt = self.prompt_chain_for_restore(tokens);
        let t_core = Instant::now();
        let core_report = self.core.machine_mut().restore_holding_lease(&prompt);
        let lease_id = core_report.lease;
        let result = self.match_and_restore_leased(
            kv,
            drafter,
            tokens,
            swa_slot,
            dflash_slot,
            stream,
            test_capture,
            free_pages_before,
            evict_base,
            peak_pending_jobs,
            peak_pending_bytes,
            t_scan,
            t_core,
            &core_report,
        );
        if let Some(id) = lease_id {
            self.core.machine_mut().release_lease(id);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn match_and_restore_leased(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        swa_slot: usize,
        dflash_slot: usize,
        stream: *mut c_void,
        test_capture: bool,
        free_pages_before: u32,
        evict_base: (f64, u64, f64, f64, u64, u64, u64, u64),
        peak_pending_jobs: u64,
        peak_pending_bytes: u64,
        t_scan: Instant,
        t_core: Instant,
        core_report: &super::kvcore::records::RestoreReport,
    ) -> Result<RestoreOutcome> {
        let snap_resolve_ms = t_core.elapsed().as_secs_f64() * 1_000.0;
        let pk = self.core.machine().pending_jobs_snapshot();
        let pb = self.core.machine().reserved_bytes();
        let mut peak_pending_jobs = peak_pending_jobs.max(pk);
        let mut peak_pending_bytes = peak_pending_bytes.max(pb);
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1_000.0;
        self.report_restore_diag(core_report);
        let Some(selected) = core_report.selected else {
            let tier = "cold";
            let mut rep = self.restore_failure_report(core_report, scan_ms / 1_000.0);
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
        let mut report = self.restore_failure_report(core_report, scan_ms / 1_000.0);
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
        // per-page allocation with exact counts/timing. Partial GPU-resident
        // tail pages also need a private CoW destination page.
        let need_alloc = chain
            .iter()
            .filter(|k| {
                self.core
                    .machine()
                    .page(**k)
                    .is_none_or(|n| n.loc.gpu.is_none() || (n.block_len as usize) < KV_GLOBAL_PAGE)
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
                let src = slot as i32;
                if (src as usize) >= self.active_refs.len() {
                    return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                }
                let is_partial = (node.block_len as usize) < KV_GLOBAL_PAGE;
                if is_partial {
                    // CoW-clone partial resident tail into a private GPU page
                    // so concurrent or continuing prefill never overwrites a
                    // cached/shared page in place.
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
                    let skip_test_copy = test_capture && stream.is_null();
                    if page_bytes > 0
                        && !skip_test_copy
                        && copy_gpu_page_d2d(kv, src, dst, page_bytes, stream).is_err()
                    {
                        self.release_pages(kv, &[dst]);
                        return Ok(fail(self, kv, &mut page_tbl, &mut bulk_left, "restore_error", report));
                    }
                    page_tbl.push(dst);
                    pages_resident += 1;
                    report.pages_attempted += 1;
                    continue;
                }
                self.active_refs[src as usize] += 1;
                page_tbl.push(src);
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
            // Partial spilled pages are private writable destinations for this
            // request; never bind them into the radix cache as shared pages.
            if (node.block_len as usize) >= KV_GLOBAL_PAGE {
                self.bind_gpu_slot(Some(kv), *key, Some(dst as u32));
            }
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
        if !bulk_left.is_empty() {
            self.release_pages(kv, &bulk_left);
            bulk_left.clear();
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
}
