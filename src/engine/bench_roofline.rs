//! True all-52-layer per-op profiler and RTX 3090 roofline accounting.
//!
//! Replaces the old `Layer 0 * 52` extrapolation: every bucket below loops
//! over `0..cfg.n_layer` (52 layers) and sums real CUDA event timings, and
//! `lm_head` / `topk` are timed once per rep. The active execution paths are
//! exercised, not fallbacks: MixedIq at `M >= IQ_W8A8_MIN_M` (384) with W8A8 scratch uses
//! `w8a8_quant_act` + `w8a8_iq_qkvg_matmul` / `w8a8_iq_matmul` (never
//! `launch_iq`), and Q4Tc + LoRA uses the LoRA activation prep plus
//! `apply_lora_group` under `lora`.
//!
//! Roofline floors use loaded `DevBuf.bytes` (GEMM weight matrices, `lm_head`,
//! active LoRA weights) plus KV bytes at `kv_len` (SWA capped at
//! `print_mixed_iq_weight_inventory` prints that exact loaded inventory per
//! quant kind before any timing, so a mixed-quant model is never reported
//! as if it were all-IQ3_XXS.
//! `cfg.swa_window`; every query reads the full window, an upper bound) and
//! exact GEMM FLOPs `2 * M * sum(rows * cols)` (LoRA A/B included; attention
//! QK/AV and norms excluded). RTX 3090: practical HBM 843.6 GB/s, nominal
//! HBM 936.2 GB/s, FP16 TC 142 TFLOP/s, INT8 TC 284 TFLOP/s.

use crate::cuda::Event;
use crate::ffi::*;
use crate::iq::{BlockKind, MixedMatrix};
use crate::weights::WeightMat;
use anyhow::{bail, Result};
use half::f16;
use std::collections::HashMap;

type KindInventoryEntry = (BlockKind, usize, usize, Vec<(usize, usize)>);
type KindInventoryMap = HashMap<BlockKind, (usize, usize, Vec<(usize, usize)>)>;

use super::{GlimmerEngine, IQ_W8A8_MIN_M, ModelBackend, SwaKvType};

pub const HBM_PRACTICAL_BPS: f64 = 843.6e9;
pub const HBM_NOMINAL_BPS: f64 = 936.2e9;
pub const FP16_TC_FLOPS: f64 = 142e12;
pub const INT8_TC_FLOPS: f64 = 284e12;
/// Q8_0 SWA: 34_816 B per 64-token SWA page (544 B/layer/token).
pub const KV_SWA_BYTES_PER_TOKEN: usize = 34_816 / 64;
/// Q4_1 SWA: 20_480 B per 64-token SWA page (320 B/layer/token).
pub const KV_SWA_Q4_1_BYTES_PER_TOKEN: usize = 20_480 / 64;
/// 40_960 B per 128-token global page.
pub const KV_GLOBAL_BYTES_PER_TOKEN: usize = 40_960 / 128;

#[derive(Debug, Clone, Copy)]
pub struct Roofline {
    pub weight_bytes: usize,
    pub kv_bytes: usize,
    pub lora_bytes: usize,
    pub total_bytes: usize,
    pub flops: u64,
    pub practical_ms: f64,
    pub nominal_ms: f64,
    pub tc_ms: f64,
    pub roof_ms: f64,
    pub nominal_floor_ms: f64,
    pub tc_tflops: f64,
    /// Whether the INT8 (284 TFLOP/s) TC ceiling applies (Q4TC/Q4TC_QE
    /// and W8A8 paths); `false` keeps the FP16 (142 TFLOP/s) ceiling.
    pub use_int8_tc: bool,
}

/// `use_int8_tc` selects the tensor-core ceiling: `true` for the
/// `mma.sync.aligned.m16n8k32` INT8 paths (Q4TC/Q4TC_QE and W8A8),
/// `false` for FP16 paths only.
pub fn roofline_from_bytes_flops(
    weight_bytes: usize,
    kv_bytes: usize,
    lora_bytes: usize,
    flops: u64,
    use_int8_tc: bool,
) -> Roofline {
    let total_bytes = weight_bytes + kv_bytes + lora_bytes;
    let tc_tflops = if use_int8_tc { INT8_TC_FLOPS } else { FP16_TC_FLOPS };
    let practical_ms = total_bytes as f64 / HBM_PRACTICAL_BPS * 1e3;
    let nominal_ms = total_bytes as f64 / HBM_NOMINAL_BPS * 1e3;
    let tc_ms = flops as f64 / tc_tflops * 1e3;
    let roof_ms = practical_ms.max(tc_ms);
    let nominal_floor_ms = nominal_ms.max(tc_ms);
    Roofline {
        weight_bytes,
        kv_bytes,
        lora_bytes,
        total_bytes,
        flops,
        practical_ms,
        nominal_ms,
        tc_ms,
        roof_ms,
        nominal_floor_ms,
        tc_tflops,
        use_int8_tc,
    }
}

pub fn kv_bytes_for(
    m: usize, kv_len: usize, n_swa: usize, n_global: usize, swa_window: usize, swa_kv_type: SwaKvType,
) -> usize {
    let swa_bpt = swa_kv_type.bytes_per_token();
    debug_assert_eq!(SwaKvType::Q8_0.bytes_per_token(), KV_SWA_BYTES_PER_TOKEN);
    debug_assert_eq!(SwaKvType::Q4_1.bytes_per_token(), KV_SWA_Q4_1_BYTES_PER_TOKEN);
    m * (n_swa * kv_len.min(swa_window) * swa_bpt + n_global * kv_len * KV_GLOBAL_BYTES_PER_TOKEN)
}

impl GlimmerEngine {
    pub fn w8a8_active(&self, m: usize) -> bool {
        self.scratch.w8a8_w_i8.is_some()
            && match &self.backend {
                ModelBackend::MixedIq(_) => m >= IQ_W8A8_MIN_M,
                ModelBackend::Q4Tc(_) => m >= 768,
            }
    }

    fn weight_mat_shape_bytes(&self, mat: &WeightMat) -> (usize, usize, usize) {
        match mat {
            WeightMat::Qe(q) => (q.rows, q.cols, q.w.bytes + q.os.bytes + q.grid.bytes),
            WeightMat::Legacy(t) => (t.rows, t.cols, t.w.bytes + t.s.bytes + t.z.bytes),
        }
    }

    /// (GEMM FLOPs, loaded weight bytes) for every layer GEMM plus `lm_head`.
    fn weight_and_flops(&self, m: usize) -> (u64, usize) {
        let mut flops: u64 = 0;
        let mut bytes: usize = 0;
        let add = |flops: &mut u64, bytes: &mut usize, rows: usize, cols: usize, b: usize| {
            *flops += 2 * m as u64 * rows as u64 * cols as u64;
            *bytes += b;
        };
        match &self.backend {
            ModelBackend::Q4Tc(w) => {
                for layer in &w.layers {
                    for mat in [&layer.qkvg, &layer.wo, &layer.ffn_gu, &layer.ffn_down] {
                        let (r, c, b) = self.weight_mat_shape_bytes(mat);
                        add(&mut flops, &mut bytes, r, c, b);
                    }
                }
                let (r, c, b) = self.weight_mat_shape_bytes(&w.output);
                add(&mut flops, &mut bytes, r, c, b);
            }
            ModelBackend::MixedIq(w) => {
                for layer in &w.layers {
                    for mat in [
                        &layer.attn_q, &layer.attn_k, &layer.attn_v, &layer.attn_gate,
                        &layer.wo, &layer.ffn_gate, &layer.ffn_up, &layer.ffn_down,
                    ] {
                        add(&mut flops, &mut bytes, mat.rows, mat.cols, mat.data.bytes);
                    }
                }
                add(&mut flops, &mut bytes, w.output.rows, w.output.cols, w.output.data.bytes);
            }
        }
        (flops, bytes)
    }

    /// Exact loaded-weight inventory for MixedIq (P2), grouped by quant
    /// kind: `(kind, matrix count, sum of loaded `MixedMatrix::data.bytes`,
    /// distinct `(rows, cols)` shapes)`, sorted by loaded bytes descending
    /// (name tie-break) so the heaviest kinds print first. This reads
    /// `DevBuf.bytes` from the buffers actually uploaded, not a
    /// `block_size_and_bytes` estimate for a single assumed kind (e.g.
    /// all-IQ3_XXS), so mixed-quant rooflines use the true byte total.
    /// Returns `None` for Q4Tc, which has no `BlockKind` matrices.
    fn mixed_iq_weight_inventory(
        &self,
    ) -> Option<Vec<KindInventoryEntry>> {
        let ModelBackend::MixedIq(w) = &self.backend else {
            return None;
        };
        let mut by_kind: KindInventoryMap = HashMap::new();
        let push = |by_kind: &mut KindInventoryMap,
                        mat: &MixedMatrix| {
            let entry = by_kind.entry(mat.kind).or_default();
            entry.0 += 1;
            entry.1 += mat.data.bytes;
            let shape = (mat.rows, mat.cols);
            if !entry.2.contains(&shape) {
                entry.2.push(shape);
            }
        };
        for layer in &w.layers {
            for mat in [
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &layer.attn_gate,
                &layer.wo,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
            ] {
                push(&mut by_kind, mat);
            }
        }
        push(&mut by_kind, &w.output);
        let mut inventory: Vec<KindInventoryEntry> =
            by_kind.into_iter().map(|(kind, (count, bytes, shapes))| (kind, count, bytes, shapes)).collect();
        inventory.sort_by(|a, b| {
            b.2.cmp(&a.2).then_with(|| a.0.name().cmp(b.0.name()))
        });
        Some(inventory)
    }

    /// Print the exact loaded `DevBuf.bytes` inventory per quant kind
    /// (MixedIq only), with a cross-check against the byte total that
    /// `weight_and_flops` feeds into every roofline floor. Called before
    /// timing in `run_per_op_roofline` so the inventory is visible even
    /// if a later bucket bails; a mismatch prints a warning instead of
    /// silently using a stale or estimated total.
    fn print_mixed_iq_weight_inventory(&self) {
        let Some(inventory) = self.mixed_iq_weight_inventory() else {
            return;
        };
        let total: usize = inventory.iter().map(|(_, _, bytes, _)| *bytes).sum();
        let (_, roofline_bytes) = self.weight_and_flops(0);
        println!(
            "\n--- WEIGHT INVENTORY (exact loaded DevBuf.bytes per quant kind, MixedIq) ---"
        );
        for (kind, count, bytes, shapes) in &inventory {
            let shapes = shapes
                .iter()
                .map(|(r, c)| format!("{r}x{c}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "  WEIGHT {:9} x{:3} {:6.2} GB ({:5.1}% of loaded) shapes: {shapes}",
                kind.name(),
                count,
                *bytes as f64 / 1e9,
                100.0 * *bytes as f64 / total.max(1) as f64,
            );
        }
        println!(
            "  WEIGHT TOTAL: {:.3} GB ({} matrices; weight_and_flops cross-check: {:.3} GB{})",
            total as f64 / 1e9,
            inventory.iter().map(|(_, count, _, _)| *count).sum::<usize>(),
            roofline_bytes as f64 / 1e9,
            if total == roofline_bytes { "" } else { " -- MISMATCH vs inventory total" }
        );
    }

    fn lora_and_flops(&self, m: usize) -> (u64, usize) {
        let Some(lora) = &self.lora else { return (0, 0) };
        let mut flops: u64 = 0;
        let mut bytes: usize = 0;
        for layer in &lora.layers {
            for group in [&layer.qkvg, &layer.wo, &layer.ffn_gu, &layer.ffn_down].into_iter().flatten() {
                // Stacked A bytes counted once per group, not per slice.
                bytes += group.a_stacked.bytes;
                for s in &group.slices {
                    flops += 2 * m as u64 * (s.rank * s.in_dim + s.out_dim * s.rank) as u64;
                    bytes += s.b.bytes;
                }
            }
        }
        (flops, bytes)
    }

    pub fn roofline_for(&self, m: usize, kv_len: usize) -> Roofline {
        let (mut flops, weight_bytes) = self.weight_and_flops(m);
        let (lora_flops, lora_bytes) = self.lora_and_flops(m);
        flops += lora_flops;
        let cfg = self.cfg();
        let kv_bytes = kv_bytes_for(
            m, kv_len, self.kv.n_swa_layers, self.kv.n_global_layers, cfg.swa_window, self.kv.swa_kv_type,
        );
        // Q4TC / Q4TC_QE GEMMs use `mma.sync.aligned.m16n8k32` INT8 tensor
        // cores at every M (not FP16), and W8A8 prefill is INT8 too; only
        // the remaining FP16 paths keep the 142 TFLOP/s ceiling.
        let use_int8_tc = matches!(self.backend, ModelBackend::Q4Tc(_)) || self.w8a8_active(m);
        roofline_from_bytes_flops(weight_bytes, kv_bytes, lora_bytes, flops, use_int8_tc)
    }

    pub fn print_roofline(&self, label: &str, measured_ms: f64, m: usize, kv_len: usize) {
        let r = self.roofline_for(m, kv_len);
        let gb = |b: usize| b as f64 / 1e9;
        let (practical_ms, nominal_ms, tc_ms, roof_ms, nominal_floor_ms) =
            (r.practical_ms, r.nominal_ms, r.tc_ms, r.roof_ms, r.nominal_floor_ms);
        let (pct, npct) = (measured_ms / roof_ms * 100.0, measured_ms / nominal_floor_ms * 100.0);
        let (gbps, tfps) = (
            r.total_bytes as f64 / (measured_ms * 1e-3) / 1e9,
            r.flops as f64 / (measured_ms * 1e-3) / 1e12,
        );
        println!(
            "    ROOFLINE {label} M={m} kv={kv_len}: {measured_ms:.2} ms | bytes {:.3} GB \
             (weights {:.3} + KV {:.3} + LoRA {:.3}) \
             | {:.3} TFLOP | HBM practical {practical_ms:.3} ms / nominal {nominal_ms:.3} ms \
             | TC {tc_ms:.3} ms ({tc_rate:.0} TFLOP/s{tc_kind}) | roofline floor {roof_ms:.3} ms \
             | {pct:.1}% of practical roofline | {npct:.1}% of nominal floor (max(nominal HBM, TC) {nominal_floor_ms:.3} ms) \
             | {gbps:.1} GB/s eff | {tfps:.1} TFLOP/s eff",
            gb(r.total_bytes), gb(r.weight_bytes), gb(r.kv_bytes), gb(r.lora_bytes),
            r.flops as f64 / 1e12,
            tc_rate = r.tc_tflops / 1e12,
            tc_kind = if r.use_int8_tc { " INT8" } else { " FP16" },
        );
    }

    fn time_bucket(&self, ev0: &Event, ev1: &Event, reps: usize, mut f: impl FnMut()) -> Result<f32> {
        f();
        self.stream.sync()?;
        ev0.record(self.stream.raw)?;
        for _ in 0..reps {
            f();
        }
        ev1.record(self.stream.raw)?;
        self.stream.sync()?;
        Ok(ev0.elapsed_ms(ev1)? / reps as f32)
    }

    fn time_all_layers(
        &self, ev0: &Event, ev1: &Event, reps: usize, mut f: impl FnMut(usize),
    ) -> Result<f32> {
        let n = self.cfg().n_layer;
        self.time_bucket(ev0, ev1, reps, || {
            for il in 0..n {
                f(il);
            }
        })
    }

    // ---- top-level per-op profiler ----

    pub fn run_per_op_roofline(&self) -> Result<()> {
        // Exact loaded-byte inventory first (MixedIq only): every roofline
        // floor below is only as good as the weight bytes fed to it, so
        // print them before timing instead of assuming a single quant kind.
        self.print_mixed_iq_weight_inventory();
        println!(
            "\n--- PER-OP GPU BREAKDOWN (TRUE all-{}-layer sum, 0..n_layer-1 + lm_head; kv=256 decode / kv=M prefill) ---",
            self.cfg().n_layer
        );
        println!(
            "  buckets: qkvg/wo/gu/dn = per-layer GEMMs, attn = paged attention, \
             norm_quant, lora (0.00 when no LoRA), lm_head + topk once per rep; \
             SUM = sum of buckets. GLIMMER_PROFILE_DRAFT_OPS is separate: \
             draft-block `PROF_DOP` lines go to stderr from `dflash/graph.rs` \
             and are not part of this stdout breakdown or its SUM."
        );
        if std::env::var_os("GLIMMER_PROFILE_DRAFT_OPS").is_some() {
            println!(
                "  (GLIMMER_PROFILE_DRAFT_OPS is set: expect PROF_DOP draft-block \
                 timings on stderr while this target-model breakdown runs on stdout.)"
            );
        }
        let ev0 = Event::new(true)?;
        let ev1 = Event::new(true)?;
        let mut ms_list: Vec<usize> = vec![1, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
        if self.scratch.max_batch >= 2048 {
            ms_list.push(2048);
        }
        for &m in &ms_list {
            if m > self.scratch.max_batch {
                continue;
            }
            let kv_len = m.max(256);
            // `page_off == 0` below indexes `page_tbl[0 .. kv_len/128]`
            // (128-token global pages) in every attention / KV-store
            // launch; a `kv_len` past the allocated global pool would
            // read past the pool, so skip rather than fault.
            if kv_len > self.kv.max_global_pages * 128 {
                println!(
                    "  M={m:4} kv={kv_len:4}: SKIP (kv_len exceeds {} global pages = {} tokens)",
                    self.kv.max_global_pages,
                    self.kv.max_global_pages * 128
                );
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let base = kv_len.saturating_sub(m);
            let tokens = vec![100i32; m];
            let meta: Vec<TokenMeta> = (0..m)
                .map(|i| TokenMeta {
                    pos: (base + i) as i32, kv_pos: (base + i) as i32, kv_len: kv_len as i32,
                    page_off: 0, swa_slot: (i % self.kv.max_swa_slots) as i32,
                    tree_base_kv: -1, tree_mask: 0,
                })
                .collect();
            // `page_tbl_dev` is otherwise never written on this path
            // (production fills it via `stage_inputs_async`): leave it
            // uninitialized and the attention kernels index garbage
            // physical pages -> illegal memory access. Fill an identity
            // table for the pages this `kv_len` touches, in both slots
            // (`bench_norm_quant` reads `cur_page_tbl_ptr()`).
            let needed_pages = kv_len.div_ceil(128);
            if needed_pages * 4 > self.scratch.page_tbl_dev.bytes {
                bail!(
                    "page_tbl capacity {} entries < {} pages needed for kv={kv_len}",
                    self.scratch.page_tbl_dev.bytes / 4,
                    needed_pages
                );
            }
            let page_tbl: Vec<i32> = (0..needed_pages as i32).collect();
            self.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&page_tbl))?;
            self.scratch.page_tbl_dev_b.copy_from_host(bytemuck::cast_slice(&page_tbl))?;
            self.scratch.tokens_dev.copy_from_host(bytemuck::cast_slice(&tokens))?;
            self.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&meta))?;
            let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
            let w8a8 = self.w8a8_active(m);
            let reps = if m <= 64 { 20 } else if m <= 256 { 10 } else { 5 };
            let t_qkvg = self.time_all_layers(&ev0, &ev1, reps, |il| self.bench_qkvg(il, m, m_pad, w8a8))?;
            let t_wo = self.time_all_layers(&ev0, &ev1, reps, |il| self.bench_wo(il, m, m_pad, w8a8))?;
            let t_gu = self.time_all_layers(&ev0, &ev1, reps, |il| self.bench_gu(il, m, m_pad, w8a8))?;
            let t_dn = self.time_all_layers(&ev0, &ev1, reps, |il| self.bench_dn(il, m, m_pad, w8a8))?;
            let t_lora = if self.lora.is_some() {
                self.time_all_layers(&ev0, &ev1, reps, |il| self.bench_lora(il, m))?
            } else {
                0.0
            };
            let mut t_norm = self.time_all_layers(&ev0, &ev1, reps, |il| {
                self.bench_norm_quant(il, m, m_pad, w8a8)
            })?;
            if !w8a8 {
                t_norm += self.time_bucket(&ev0, &ev1, reps, || self.bench_initial_norm(m, m_pad))?;
            }
            let t_attn = self.time_all_layers(&ev0, &ev1, reps, |il| {
                self.bench_attn(il, m, m_pad, kv_len, max_splits_now, w8a8)
            })?;
            let t_lm = self.time_bucket(&ev0, &ev1, 10, || self.bench_lm_head(m, m_pad, w8a8))?;
            let t_topk = self.time_bucket(&ev0, &ev1, 10, || self.bench_topk(m))?;
            let sum = t_qkvg + t_wo + t_gu + t_dn + t_lora + t_norm + t_attn + t_lm + t_topk;
            println!(
                "  M={m:4} kv={kv_len:4}{}: qkvg={t_qkvg:6.2} wo={t_wo:6.2} gu={t_gu:6.2} dn={t_dn:6.2} \
                 lora={t_lora:6.2} norm_quant={t_norm:6.2} attn={t_attn:6.2} lm_head={t_lm:6.2} topk={t_topk:5.2} | SUM={sum:.2} ms",
                if w8a8 { " W8A8" } else { "" }
            );
            self.print_roofline("PER-OP", sum as f64, m, kv_len);
        }
        if matches!(self.backend, ModelBackend::MixedIq(_)) {
            self.run_quant_kind_table(&ev0, &ev1)?;
        }
        Ok(())
    }

    /// Bench-only IQ-QE activation quant: `x_f16` -> `act_xq` (xq),
    /// `iq_xsum16` (xs8, exact `[624][max_m_pad]` short4 layout) and
    /// `act_scales` slab 0 (sx). Deliberately direct FFI, not the
    /// `mod.rs` `launch_iq_qe` helper, so this table keeps working
    /// if that helper changes or is removed.
    fn bench_quantize_iq_qe(&self, x_ptr: *const std::ffi::c_void, k: usize, m: usize, m_pad: usize) {
        unsafe {
            glimmer_iq_qe_quant_half(
                x_ptr,
                self.scratch.act_xq.ptr,
                self.scratch.iq_xsum16.as_ref().expect("iq_xsum16 allocated for MixedIq").ptr,
                self.scratch.act_scales.as_mut_ptr(),
                m as i32,
                k as i32,
                m_pad as i32,
                self.stream.raw,
            );
        }
    }

    /// Bench-only IQ-QE GEMM: direct `glimmer_iq_qe_matmul` on the
    /// `bench_quantize_iq_qe` activation (`act_xq`, `iq_xsum16` as
    /// xs8, `act_scales` as sx), for every `BlockKind` -- never the
    /// legacy `glimmer_iq_matmul` or the `w8a8_x_i8` buffer.
    fn bench_launch_iq_qe_direct(
        &self,
        mat: &MixedMatrix,
        y_ptr: *mut std::ffi::c_void,
        y_stride: usize,
        m: usize,
        m_pad: usize,
    ) {
        unsafe {
            glimmer_iq_qe_matmul(
                mat.data.ptr,
                mat.kind as i32,
                self.scratch.act_xq.ptr,
                self.scratch.iq_xsum16.as_ref().expect("iq_xsum16 allocated for MixedIq").ptr,
                self.scratch.act_scales.as_ptr(),
                y_ptr,
                mat.rows as i32,
                mat.cols as i32,
                m as i32,
                m_pad as i32,
                y_stride as i32,
                self.stream.raw,
            );
        }
    }

    /// Whether `k` / `m_pad` fit the QE scratch: `act_xq` holds one
    /// byte per element and `iq_xsum16` holds 8 short4 per
    /// (256-group, token), i.e. `K <= 78 * 256` and
    /// `(K / 256) * m_pad * 64` bytes of xs8.
    fn iq_qe_fits(&self, k: usize, m_pad: usize) -> bool {
        k <= 78 * 256
            && m_pad * k <= self.scratch.act_xq.bytes
            && self
                .scratch
                .iq_xsum16
                .as_ref()
                .is_some_and(|b| (k / 256) * m_pad * 64 <= b.bytes)
    }

    fn run_quant_kind_table(&self, ev0: &Event, ev1: &Event) -> Result<()> {
        let ModelBackend::MixedIq(w) = &self.backend else { return Ok(()) };
        let cfg = &w.cfg;
        let qkvg_stride = cfg.n_head * cfg.head_dim * 2 + cfg.n_head_kv * cfg.head_dim * 2;
        let mut kinds: HashMap<BlockKind, Vec<(*const MixedMatrix, usize)>> = HashMap::new();
        let push = |kinds: &mut HashMap<BlockKind, Vec<(*const MixedMatrix, usize)>>, mat: &MixedMatrix, stride: usize| {
            kinds.entry(mat.kind).or_default().push((mat as *const MixedMatrix, stride));
        };
        for layer in &w.layers {
            push(&mut kinds, &layer.attn_q, qkvg_stride);
            push(&mut kinds, &layer.attn_k, qkvg_stride);
            push(&mut kinds, &layer.attn_v, qkvg_stride);
            push(&mut kinds, &layer.attn_gate, qkvg_stride);
            push(&mut kinds, &layer.wo, cfg.n_embd);
            push(&mut kinds, &layer.ffn_gate, cfg.n_ff * 2);
            push(&mut kinds, &layer.ffn_up, cfg.n_ff * 2);
            push(&mut kinds, &layer.ffn_down, cfg.n_embd);
        }
        push(&mut kinds, &w.output, w.output.rows);
        // One deterministic f16 activation for every QE quant below
        // (hoisted: shared by the per-kind loop and the all-kinds QE
        // table, capped at 1024 rows -- every QE M timed is <= 256).
        // Quantising at a kind's max K is valid for smaller-K entries:
        // sx is a per-token global scale and xq / xs8 are group-major,
        // so a smaller-K entry reads a prefix of the same activation.
        let qe_max_k: usize = kinds
            .values()
            .flat_map(|entries| entries.iter())
            .map(|(p, _)| unsafe { (*(*p)).cols })
            .max()
            .unwrap_or(0);
        let qe_x_dev: Option<crate::cuda::DevBuf> = if self.scratch.iq_xsum16.is_some() && qe_max_k > 0 {
            let x_host: Vec<u16> = (0..1024.min(self.scratch.max_batch) * qe_max_k)
                .map(|i| f16::from_f32(((i % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            Some(crate::cuda::DevBuf::from_slice(&x_host)?)
        } else {
            None
        };
        let mut rows: Vec<(BlockKind, usize, usize, [f64; 5])> = Vec::new();
        for (kind, entries) in &kinds {
            // Exact loaded bytes: sum of the uploaded `DevBuf.bytes` for
            // this kind, identical to `print_mixed_iq_weight_inventory`
            // above (not a per-kind `block_size_and_bytes` estimate).
            let bytes: usize = entries
                .iter()
                .map(|(p, _)| unsafe { (*(*p)).data.bytes })
                .sum();
            let mut ms = [0.0f64; 5];
            for (idx, &m) in [1usize, 16, 32, 64].iter().enumerate() {
                if m > self.scratch.max_batch {
                    continue; // dst scratch (ffn_gu/proj_out/qkvg) holds max_batch rows only
                }
                let m_pad = m.div_ceil(8) * 8;
                // M = 1..4 stays on legacy `glimmer_iq_matmul`
                // (`launch_iq`); M >= 5 and below the W8A8 crossover
                // uses IQ-QE for every kind. Quantise once per
                // (kind, M) outside the timed bucket.
                let max_k = entries.iter().map(|(p, _)| unsafe { (*(*p)).cols }).max().unwrap_or(0);
                let use_qe = (5..IQ_W8A8_MIN_M).contains(&m)
                    && max_k > 0
                    && self.iq_qe_fits(max_k, m_pad)
                    && qe_x_dev.is_some();
                if !use_qe && m >= 5 { continue; }
                if use_qe {
                    self.bench_quantize_iq_qe(qe_x_dev.as_ref().unwrap().ptr, max_k, m, m_pad);
                }
                let reps = if m == 1 { 5 } else { 3 };
                ms[idx] = self.time_bucket(ev0, ev1, reps, || {
                    for &(ptr, stride) in entries {
                        let mat = unsafe { &*ptr };
                        let dst = if mat.rows == w.output.rows {
                            self.scratch.logits_raw.ptr
                        } else if mat.rows == cfg.n_ff {
                            self.scratch.ffn_gu.ptr
                        } else if mat.rows == cfg.n_embd {
                            self.scratch.proj_out.ptr
                        } else {
                            self.scratch.qkvg.ptr
                        };
                        if use_qe {
                            self.bench_launch_iq_qe_direct(mat, dst, stride, m, m_pad);
                        } else {
                            self.launch_iq(mat, dst, stride, m, m_pad);
                        }
                    }
                })? as f64;
            }
            // M=1024 W8A8 writes 1024 rows of `ffn_gu`/`proj_out`/`qkvg`
            // and reads `w8a8_x_i8`, all sized for `max_batch` rows only.
            if self.scratch.w8a8_w_i8.is_some() && self.scratch.max_batch >= 1024 {
                ms[4] = self.time_bucket(ev0, ev1, 2, || {
                    for &(ptr, stride) in entries {
                        let mat = unsafe { &*ptr };
                        if mat.rows == w.output.rows {
                            continue; // lm_head excluded: logits scratch holds 64 rows only
                        }
                        let dst = if mat.rows == cfg.n_ff {
                            self.scratch.ffn_gu.ptr
                        } else if mat.rows == cfg.n_embd {
                            self.scratch.proj_out.ptr
                        } else {
                            self.scratch.qkvg.ptr
                        };
                        self.launch_w8a8_iq(mat, dst, stride, 0, 1024);
                    }
                })? as f64;
            }
            rows.push((*kind, entries.len(), bytes, ms));
        }
        rows.sort_by(|a, b| b.3[0].partial_cmp(&a.3[0]).unwrap_or(std::cmp::Ordering::Equal));
        println!(
            "\n--- PER-QUANT-KIND (MixedIq, all {} layers + lm_head; GB = exact loaded DevBuf.bytes per kind; M=1 launch_iq (legacy), M=16/32/64 glimmer_iq_qe_matmul via act_xq/iq_xsum16/act_scales, M=1024 W8A8 dequant layer matrices only) ---",
            w.layers.len()
        );
        for (kind, cnt, bytes, ms) in &rows {
            let gb = |ms: f64| if ms > 0.0 { *bytes as f64 / (ms * 1e-3) / 1e9 } else { 0.0 };
            let w8a8_seg = if ms[4] > 0.0 {
                format!("M1024-W8A8 {:6.2}ms ({:5.1} GB/s)", ms[4], gb(ms[4]))
            } else {
                "M1024-W8A8 n/a (no W8A8 scratch)".to_string()
            };
            println!(
                "  KIND {:9} x{:3} {:6.2} GB | M1 {:6.2}ms ({:5.1} GB/s) | M16 {:6.2}ms ({:5.1} GB/s) | M32 {:6.2}ms ({:5.1} GB/s) | M64 {:6.2}ms ({:5.1} GB/s) | {}",
                kind.name(), cnt, *bytes as f64 / 1e9,
                ms[0], gb(ms[0]), ms[1], gb(ms[1]), ms[2], gb(ms[2]), ms[3], gb(ms[3]), w8a8_seg
            );
        }
        let totals: Vec<f64> = (0..5).map(|i| rows.iter().map(|r| r.3[i]).sum()).collect();
        println!(
            "  KIND TOTAL: M1={:.2}ms M16={:.2}ms M32={:.2}ms M64={:.2}ms M1024-W8A8={:.2}ms (layer matrices only)",
            totals[0], totals[1], totals[2], totals[3], totals[4]
        );
        // Dedicated IQ-QE table: ALL 13 BlockKinds, M in
        // [8, 16, 32, 64, 128, 256] -- every one >= 5 and below
        // IQ_W8A8_MIN_M (384), so none of these uses W8A8 or the
        // legacy IQ8 path. Activation comes from the hoisted
        // `qe_x_dev` via `bench_quantize_iq_qe` into
        // `act_xq` / `iq_xsum16` / `act_scales` (not `w8a8_x_i8`),
        // and the GEMM is the direct `bench_launch_iq_qe_direct`.
        // This section is gated on `iq_xsum16`, which is allocated
        // for every MixedIq engine regardless of GLIMMER_IQ_W8A8.
        if self.scratch.iq_xsum16.is_none() {
            println!("  IQ-QE: n/a (no iq_xsum16 scratch; not a MixedIq engine)");
        } else if let Some(qe_x_dev) = qe_x_dev.as_ref() {
            println!(
                "\n--- PER-QUANT-KIND QE (ALL 13 BlockKinds present, glimmer_iq_qe_quant_half once per kind/M before timing, direct glimmer_iq_qe_matmul via act_xq/iq_xsum16/act_scales; M = 8..256 < IQ_W8A8_MIN_M; GB = exact loaded DevBuf.bytes per kind) ---"
            );
            for &qe_kind in &BlockKind::ALL {
                let Some(entries_qe) = kinds.get(&qe_kind) else {
                    println!("  KIND {}-QE: n/a (no matrices of this kind)", qe_kind.name());
                    continue;
                };
                // Exclude w.output: the timing loop below skips it
                // (mat_qe.rows == w.output.rows), so counting its
                // bytes would inflate the GB/s denominator. Mirror
                // that skip in both bytes and count.
                let timed_qe: Vec<&(*const MixedMatrix, usize)> = entries_qe
                    .iter()
                    .filter(|(p, _)| unsafe { (*(*p)).rows != w.output.rows })
                    .collect();
                let bytes_qe: usize = timed_qe
                    .iter()
                    .map(|(p, _)| unsafe { (*(*p)).data.bytes })
                    .sum();
                let max_k_qe_kind = timed_qe
                    .iter()
                    .map(|(p, _)| unsafe { (*(*p)).cols })
                    .max()
                    .unwrap_or(0);
                if bytes_qe == 0 || max_k_qe_kind == 0 {
                    println!("  KIND {}-QE x{:3} {:6.2} GB | n/a (no timed layer matrices)", qe_kind.name(), timed_qe.len(), bytes_qe as f64 / 1e9);
                    continue;
                }
                let mut ms_qe = [0.0f64; 6];
                for (idx_qe, &m_qe) in [8usize, 16, 32, 64, 128, 256].iter().enumerate() {
                    if m_qe > self.scratch.max_batch || !self.iq_qe_fits(max_k_qe_kind, m_qe.div_ceil(8) * 8) {
                        continue;
                    }
                    let m_pad_qe = m_qe.div_ceil(8) * 8;
                    self.bench_quantize_iq_qe(qe_x_dev.ptr, max_k_qe_kind, m_qe, m_pad_qe);
                    ms_qe[idx_qe] = self.time_bucket(ev0, ev1, 3, || {
                        for &(ptr_qe, stride_qe) in entries_qe {
                            let mat_qe = unsafe { &*ptr_qe };
                            if mat_qe.rows == w.output.rows {
                                continue;
                            }
                            let dst_qe = if mat_qe.rows == cfg.n_ff {
                                self.scratch.ffn_gu.ptr
                            } else if mat_qe.rows == cfg.n_embd {
                                self.scratch.proj_out.ptr
                            } else {
                                self.scratch.qkvg.ptr
                            };
                            self.bench_launch_iq_qe_direct(mat_qe, dst_qe, stride_qe, m_qe, m_pad_qe);
                        }
                    })? as f64;
                }
                let gb_qe = |ms: f64| {
                    if ms > 0.0 { bytes_qe as f64 / (ms * 1e-3) / 1e9 } else { 0.0 }
                };
                println!(
                    "  KIND {}-QE x{:3} {:6.2} GB | M8 {:6.2}ms ({:5.1} GB/s) | M16 {:6.2}ms ({:5.1} GB/s) | M32 {:6.2}ms ({:5.1} GB/s) | M64 {:6.2}ms ({:5.1} GB/s) | M128 {:6.2}ms ({:5.1} GB/s) | M256 {:6.2}ms ({:5.1} GB/s)",
                    qe_kind.name(),
                    timed_qe.len(),
                    bytes_qe as f64 / 1e9,
                    ms_qe[0], gb_qe(ms_qe[0]),
                    ms_qe[1], gb_qe(ms_qe[1]),
                    ms_qe[2], gb_qe(ms_qe[2]),
                    ms_qe[3], gb_qe(ms_qe[3]),
                    ms_qe[4], gb_qe(ms_qe[4]),
                    ms_qe[5], gb_qe(ms_qe[5]),
                );
            }
        } else {
            println!("  IQ-QE: n/a (no QE activation buffer; not a MixedIq engine)");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roofline_floor_is_max_of_hbm_and_tc() {
        let r = roofline_from_bytes_flops(843_600_000_000, 0, 0, 142_000_000_000_000, false);
        assert_eq!(r.practical_ms, 1000.0);
        assert_eq!(r.tc_ms, 1000.0);
        assert_eq!(r.roof_ms, 1000.0);
        let r8 = roofline_from_bytes_flops(0, 0, 0, 284_000_000_000_000, true);
        assert_eq!(r8.tc_ms, 1000.0);
        assert_eq!(r8.tc_tflops, INT8_TC_FLOPS);
        assert!(r8.use_int8_tc);
        assert!(!r.use_int8_tc);
    }

    #[test]
    fn kv_bytes_cap_swa_window() {
        assert_eq!(
            kv_bytes_for(1, 256, 39, 13, 2048, SwaKvType::Q8_0),
            39 * 256 * 544 + 13 * 256 * 320
        );
        assert_eq!(
            kv_bytes_for(1, 4096, 39, 13, 2048, SwaKvType::Q8_0),
            39 * 2048 * 544 + 13 * 4096 * 320
        );
        // Q4_1 SWA: same 320 B/layer/token rate as the global Q4_1 pool.
        assert_eq!(
            kv_bytes_for(1, 256, 39, 13, 2048, SwaKvType::Q4_1),
            39 * 256 * 320 + 13 * 256 * 320
        );
    }
}
