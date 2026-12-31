//! Multi-sequence attention isolation matrix (PR #29 hardening).
//!
//! Every case stores `hist` tokens for each of `B` sequences into
//! *distinct* KV caches (distinct `swa_slot` rings for SWA, distinct
//! `page_off` page-table ranges for global), then queries only the last
//! `G` rows of each sequence in ONE batched `glimmer_paged_attn` call with
//! `kv_group_size == G` and checks **every row** against an independent
//! per-slot CPU attention reference built from that slot's own `qkvg`.
//! Any query block / warp group that reads a neighbouring sequence's KV
//! cache shows up as a per-row `rel_l2` failure on that row.
//!
//! Matrix: `B` in {2, 3} x `G` in {1, 2, 4, 8, 12, 16} x format in
//! {Q8_0 (`swa_q4=0`), Q4_1 (`swa_q4=1`)} for SWA (`is_swa=1`) and for
//! global (`is_swa=0`) at `HIST = 320`. Global KV is always stored
//! Q4_1-packed, so the global `swa_q4` flag is only required to be
//! accepted (it is checked against the same Q4_1 CPU reference for both
//! flag values). A second global matrix (`HIST_SHORT = 128`, `B = 2`,
//! `G` in {4, 8, 12, 16}, both `swa_q4` values) runs the same check at a
//! history length at or below the global-i8 gates.
//!
//! Dispatch branches actually exercised, traced through
//! `launch_paged_attn_core` in `cuda/attn/dispatch.cu` (every call uses
//! `is_causal_prefill = 0`, a non-negative `kv_group_size`, and
//! `max_kv_len == hist`):
//!   - SWA, `HIST = 320`: the per-row tc kernel for `M < 16` (except
//!     `B=3, G=4`, `M=12`, which the SWA long-context exception routes
//!     to 3A), and the 3A shared-KV kernel for `M >= 16` plus that
//!     `M=12` case. The 3A cases with `G=12` use `eff_grp = 4` (the PR
//!     #29 shape, e.g. SWA `B=2, G=12`, `M=24`).
//!   - Global, `HIST = 320`: the global-i8 48k kernel for every case
//!     (`1 <= M <= 48` and `max_kv_len > 256`). fast12 is not reached
//!     (`M == 1 || kv_group_size == M` never holds for `B >= 2`), and
//!     the persistent kernel is not reached (`M < 65`).
//!   - Global, `HIST_SHORT = 128`: the per-row tc kernel for `G=4, 8`
//!     (`M=8, 16`; the `M < 16` / `M == 16`-short gate runs before 3A),
//!     and the global 3A shared-KV kernel for `G=12, 16` (`M=24, 32`,
//!     past that gate with `eff_kv >= 64`). This is the only Global 3A
//!     coverage in this file; fast12, 48k, and persistent are skipped
//!     because `max_kv_len <= 256`.
//!     No other dispatch branch is claimed: ref, FA8/prefill_v2, fast12,
//!     persistent, 3A-var, and 3B are not reached by any case here.

use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend, KV_GLOBAL_PAGE, KV_SWA_LAYER_BYTES, KV_SWA_Q4_1_LAYER_BYTES};
use crate::ffi::*;
use anyhow::{ensure, Result};
use half::f16;

const HIST: usize = 320;
const HIST_SHORT: usize = 128;
const BATCHES: [usize; 2] = [2, 3];
const GROUP_SIZES: [i32; 6] = [1, 2, 4, 8, 12, 16];
const GLOBAL_SHORT_BATCHES: [usize; 1] = [2];
const GLOBAL_SHORT_GROUP_SIZES: [i32; 4] = [4, 8, 12, 16];

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuantMode {
    SwaQ8,
    SwaQ4,
    GlobalQ4,
}

fn layer_bytes(swa_q4: i32) -> usize {
    if swa_q4 == 1 {
        KV_SWA_Q4_1_LAYER_BYTES
    } else {
        KV_SWA_LAYER_BYTES
    }
}

fn make_qkvg(next_u32: &mut dyn FnMut() -> u32, m: usize) -> Vec<u16> {
    let mut h = vec![0u16; m * 8704];
    for v in h.iter_mut() {
        *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
    }
    h
}

fn read_half(buf: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0u16; n];
    buf.copy_to_host(bytemuck::cast_slice_mut(&mut h))?;
    Ok(h.iter().map(|&b| f16::from_bits(b).to_f32()).collect())
}

// ============================================================================
// CPU reference: exact mirror of the GPU store + attention math used by
// swa_q4.rs (same RMS norm, RoPE for SWA modes only -- GlobalQ4 is
// norm-only / NoPE, same softmax / half-rounding), with a per-format K/V
// quantizer. Only the last `g` queries of a `hist`-row history are
// evaluated; all keys `0..=t` are visible (hist < 2048 SWA window,
// causal global).
// ============================================================================

fn h32(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn round_rn(x: f32) -> i32 {
    x.round_ties_even() as i32
}

fn rope_sincos(pos: i32, pair: usize) -> (f32, f32) {
    let ang = (pos as f64) * 500_000f64.powf(-(pair as f64) / 64.0);
    (ang.sin() as f32, ang.cos() as f32)
}

fn norm_rope(raw: &[f32; 128], w: &[f32; 128], pos: i32, apply_rope: bool) -> Vec<f32> {
    let ss: f32 = raw.iter().map(|x| x * x).sum();
    let inv = 1.0f32 / (ss * (1.0f32 / 128.0f32) + 1e-5f32).sqrt();
    let mut out = vec![0.0f32; 128];
    for pair in 0..64 {
        let x0 = raw[2 * pair] * inv * w[2 * pair];
        let x1 = raw[2 * pair + 1] * inv * w[2 * pair + 1];
        if apply_rope {
            let (s, c) = rope_sincos(pos, pair);
            out[2 * pair] = x0 * c - x1 * s;
            out[2 * pair + 1] = x0 * s + x1 * c;
        } else {
            // Norm-only (NoPE): global (`is_swa=0`) Q/K in
            // `cuda/kernels/rope_kv.cu` skip RoPE entirely.
            out[2 * pair] = x0;
            out[2 * pair + 1] = x1;
        }
    }
    out
}

fn quantize_q4_1(vec: &[f32; 128]) -> Vec<f32> {
    let mut out = vec![0.0f32; 128];
    for g in 0..4 {
        let grp = &vec[g * 32..g * 32 + 32];
        let vmax = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let vmin = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let d = (vmax - vmin) * (1.0f32 / 15.0f32);
        let d_h = h32(d);
        let m_h = h32(vmin);
        for (i, &v) in grp.iter().enumerate() {
            let q = round_rn((v - vmin) * (if d > 0.0 { 1.0 / d } else { 0.0 })).clamp(0, 15);
            out[g * 32 + i] = h32(d_h * q as f32 + m_h);
        }
    }
    out
}

fn quantize_q8_0(vec: &[f32; 128]) -> Vec<f32> {
    let mut out = vec![0.0f32; 128];
    for g in 0..4 {
        let grp = &vec[g * 32..g * 32 + 32];
        let am = grp.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let d_h = h32(am * (1.0f32 / 127.0f32));
        let inv = if am > 0.0 { 127.0 / am } else { 0.0 };
        for (i, &v) in grp.iter().enumerate() {
            let q = round_rn(v * inv).clamp(-127, 127);
            out[g * 32 + i] = h32(q as f32 * d_h);
        }
    }
    out
}

/// Mirror of the global Q4_1 store quantizer (`cuda/kernels/rope_kv.cu`
/// global branch) and its dequantizer (`global_kv_decode_dm` in
/// `cuda/glimmer_common.cuh`): per-32 groups, one `up5` scale
/// `S = up5(max(big / 127.0, S_min))` per vector (`S_min` is `2^-14`
/// for V, `1e-30` for K), integer `m`/`c` words, then
/// `h32(d_eff * q + vmin_eff)`.
fn quantize_global_q4_1(vec: &[f32; 128], is_v: bool) -> Vec<f32> {
    let mut d_arr = [0.0f32; 4];
    let mut vmin_arr = [0.0f32; 4];
    let mut q_arr = [[0i32; 32]; 4];
    let mut big = 0.0f32;
    for g in 0..4 {
        let grp = &vec[g * 32..g * 32 + 32];
        let vmax = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let vmin = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let d = ((vmax - vmin) * (1.0f32 / 15.0f32)).max(0.0);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (i, &v) in grp.iter().enumerate() {
            q_arr[g][i] = round_rn((v - vmin) * inv).clamp(0, 15);
        }
        d_arr[g] = d;
        vmin_arr[g] = vmin;
        big = big.max(vmin.abs()).max((15.0f32 * d + vmin).abs());
    }
    let s_min = if is_v { 2f32.powi(-14) } else { 1e-30f32 };
    let s = f32::from_bits(((big / 127.0f32).max(s_min).to_bits() + 0x0007_ffff) & 0xfff8_0000);
    let z = 256.0f32 / s;
    let mut out = vec![0.0f32; 128];
    for g in 0..4 {
        let m = round_rn(d_arr[g] * z).clamp(0, 8191) as f32;
        let c = round_rn(vmin_arr[g] * z).clamp(i32::MIN + 1, i32::MAX - 1) + 32896;
        let c = c.clamp(384, 65408) as f32;
        let d_eff = m * (s / 256.0f32);
        let vmin_eff = (c - 32896.0f32) * (s / 256.0f32);
        for (i, slot) in out.iter_mut().enumerate().skip(g * 32).take(32) {
            *slot = h32(d_eff * q_arr[g][i - g * 32] as f32 + vmin_eff);
        }
    }
    out
}

fn quantize(vec: &[f32; 128], mode: QuantMode, is_v: bool) -> Vec<f32> {
    match mode {
        QuantMode::SwaQ4 => quantize_q4_1(vec),
        QuantMode::SwaQ8 => quantize_q8_0(vec),
        QuantMode::GlobalQ4 => quantize_global_q4_1(vec, is_v),
    }
}

/// Per-slot CPU attention: `hist` history rows in `qkvg`, output for the
/// last `g` queries (`g * 4096` f32 values), GQA 16:1, scale `1/sqrt(128)`.
fn cpu_attention_tail(
    qkvg: &[u16],
    qn: &[f32; 128],
    kn: &[f32; 128],
    hist: usize,
    g: usize,
    mode: QuantMode,
) -> Vec<f32> {
    // RoPE is SWA-only on the GPU: the Q/K norm kernels in
    // `cuda/kernels/rope_kv.cu` gate RoPE on `is_swa`, so `GlobalQ4`
    // (`is_swa = 0`) stores norm-only (NoPE) Q/K; only SWA modes rotate.
    let apply_rope = !matches!(mode, QuantMode::GlobalQ4);
    let mut q_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(hist);
    let mut k_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(hist);
    let mut v_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(hist);
    for t in 0..hist {
        let row = &qkvg[t * 8704..(t + 1) * 8704];
        let to_f32 = |a: &[u16]| -> [f32; 128] {
            let mut v = [0.0f32; 128];
            for i in 0..128 {
                v[i] = f16::from_bits(a[i]).to_f32();
            }
            v
        };
        let mut qs = Vec::with_capacity(32);
        for h in 0..32 {
            let raw = to_f32(&row[h * 128..(h + 1) * 128]);
            let n = norm_rope(&raw, qn, t as i32, apply_rope);
            qs.push(n.iter().map(|&x| h32(x)).collect());
        }
        let mut ks = Vec::with_capacity(2);
        let mut vs = Vec::with_capacity(2);
        for hkv in 0..2 {
            let kraw = to_f32(&row[4096 + hkv * 128..4096 + (hkv + 1) * 128]);
            let knorm = norm_rope(&kraw, kn, t as i32, apply_rope);
            let mut karr = [0.0f32; 128];
            karr.copy_from_slice(&knorm);
            ks.push(quantize(&karr, mode, false));
            let varr = to_f32(&row[4352 + hkv * 128..4352 + (hkv + 1) * 128]);
            vs.push(quantize(&varr, mode, true));
        }
        q_all.push(qs);
        k_all.push(ks);
        v_all.push(vs);
    }
    let scale = 1.0f32 / 128.0f32.sqrt();
    let mut out = vec![0.0f32; g * 4096];
    for (gi, t) in (hist - g..hist).enumerate() {
        for h in 0..32 {
            let hkv = h / 16;
            let mut logits = vec![0.0f32; t + 1];
            for (k, lg) in logits.iter_mut().enumerate() {
                let dot: f32 = q_all[t][h].iter().zip(k_all[k][hkv].iter()).map(|(a, b)| a * b).sum();
                *lg = dot * scale;
            }
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p = vec![0.0f32; t + 1];
            let mut l = 0.0f32;
            for (i, &x) in logits.iter().enumerate() {
                p[i] = (x - mx).exp();
                l += p[i];
            }
            for d in 0..128 {
                let mut acc = 0.0f32;
                for k in 0..=t {
                    acc += h32(p[k]) * v_all[k][hkv][d];
                }
                out[gi * 4096 + h * 128 + d] = h32(acc / l);
            }
        }
    }
    out
}

fn check_rows(
    label: &str,
    got: &[f32],
    reference: &[f32],
    m: usize,
    g: usize,
    max_rel_l2: f64,
    max_abs_tol: f32,
) -> Result<()> {
    ensure!(got.len() == m * 4096 && reference.len() == m * 4096, "{label}: length mismatch");
    let mut worst: Option<(usize, f32, f64)> = None;
    for r in 0..m {
        let (row_got, row_ref) = (&got[r * 4096..(r + 1) * 4096], &reference[r * 4096..(r + 1) * 4096]);
        ensure!(row_got.iter().all(|v| v.is_finite()), "{label} row {r}: non-finite output");
        let mut max_err = 0.0f32;
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for (&gv, &rv) in row_got.iter().zip(row_ref) {
            let e = (gv - rv).abs();
            max_err = max_err.max(e);
            err2 += (e as f64) * (e as f64);
            ref2 += (rv as f64) * (rv as f64);
        }
        let rel_l2 = (err2 / ref2.max(1e-12)).sqrt();
        if worst.is_none_or(|w| rel_l2 > w.2) {
            worst = Some((r, max_err, rel_l2));
        }
        ensure!(
            rel_l2 <= max_rel_l2 && max_err <= max_abs_tol,
            "{label} row {r} (slot {}, local {}) failed: rel_l2={rel_l2:.5} max_err={max_err:.4} (tol {max_rel_l2} / {max_abs_tol})",
            r / g,
            r % g
        );
    }
    let (r, max_err, rel_l2) = worst.unwrap_or((0, 0.0, 0.0));
    println!("  {label}: worst row {r} (slot {}, local {}) max_err={max_err:.5} rel_l2={rel_l2:.6} [PASS]", r / g, r % g);
    Ok(())
}

// ============================================================================
// Store / launch helpers
// ============================================================================

/// Store `count` history rows starting at `start` into `pool`, chunked by
/// `max_batch`. `meta_for(t)` builds the TokenMeta for global position `t`.
#[allow(clippy::too_many_arguments)]
fn store_history(
    eng: &GlimmerEngine,
    qn: *const f32,
    kn: *const f32,
    qkvg: &[u16],
    start: usize,
    count: usize,
    is_swa: i32,
    layer_idx: i32,
    n_layers: i32,
    meta_for: impl Fn(usize) -> TokenMeta,
    pool: *mut std::ffi::c_void,
    swa_q4: i32,
) -> Result<()> {
    let mut off = 0usize;
    while off < count {
        let cnt = count - off;
        let cnt = cnt.min(eng.scratch.max_batch);
        let chunk = &qkvg[(start + off) * 8704..(start + off + cnt) * 8704];
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(chunk))?;
        let metas: Vec<TokenMeta> = (start + off..start + off + cnt).map(&meta_for).collect();
        eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
        unsafe {
            glimmer_qk_norm_rope_kv_store(
                eng.scratch.qkvg.ptr,
                qn,
                kn,
                eng.scratch.meta_dev.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.q_buf.ptr,
                pool,
                cnt as i32,
                is_swa,
                layer_idx,
                n_layers,
                500000.0,
                1e-5,
                swa_q4,
                eng.stream.raw,
            );
        }
        off += cnt;
    }
    Ok(())
}

/// Re-store the last `g` rows (leaving exactly their Q vectors in
/// `q_buf`) and read them back as host halves.
fn capture_tail_q(
    eng: &GlimmerEngine,
    qn: *const f32,
    kn: *const f32,
    qkvg: &[u16],
    is_swa: i32,
    layer_idx: i32,
    n_layers: i32,
    meta_for: impl Fn(usize) -> TokenMeta,
    pool: *mut std::ffi::c_void,
    hist: usize,
    g: usize,
    swa_q4: i32,
) -> Result<Vec<u16>> {
    store_history(eng, qn, kn, qkvg, hist - g, g, is_swa, layer_idx, n_layers, meta_for, pool, swa_q4)?;
    eng.stream.sync()?;
    let mut h = vec![0u16; g * 4096];
    eng.scratch.q_buf.copy_to_host(bytemuck::cast_slice_mut(&mut h))?;
    Ok(h)
}

fn run_batched_attn(
    eng: &GlimmerEngine,
    q_h: &[u16],
    metas: &[TokenMeta],
    pool: *const std::ffi::c_void,
    kv_group_size: i32,
    is_swa: i32,
    layer_idx: i32,
    n_layers: i32,
    hist: usize,
    swa_q4: i32,
) -> Result<Vec<f32>> {
    let m = metas.len();
    let q_dev = DevBuf::from_slice(q_h)?;
    let meta_dev = DevBuf::from_slice(metas)?;
    let out = DevBuf::alloc(m * 4096 * 2)?;
    unsafe {
        glimmer_paged_attn(
            q_dev.ptr,
            pool,
            eng.scratch.page_tbl_dev.as_ptr(),
            meta_dev.ptr,
            eng.scratch.part_o.as_mut_ptr(),
            eng.scratch.part_l.as_mut_ptr(),
            eng.scratch.fa8_scratch.ptr,
            0,
            0,
            kv_group_size,
            out.ptr,
            m as i32,
            hist as i32,
            64,
            is_swa,
            layer_idx,
            n_layers,
            1.0f32 / 128.0f32.sqrt(),
            swa_q4,
            eng.stream.raw,
        );
    }
    eng.stream.sync()?;
    read_half(&out, m * 4096)
}

#[allow(clippy::too_many_arguments)]
fn run_global_case(
    eng: &mut GlimmerEngine,
    qn: *const f32,
    kn: *const f32,
    qn_arr: &[f32; 128],
    kn_arr: &[f32; 128],
    next_u32: &mut dyn FnMut() -> u32,
    b: usize,
    g_i32: i32,
    swa_q4: i32,
    hist: usize,
    glb_lidx: i32,
    glb_nlayers: i32,
) -> Result<()> {
    let g = g_i32 as usize;
    let qkvg_hist: Vec<Vec<u16>> = (0..b).map(|_| make_qkvg(next_u32, hist)).collect();
    let n_pages = hist.div_ceil(KV_GLOBAL_PAGE);
    let mut pages: Vec<Vec<i32>> = Vec::with_capacity(b);
    let mut ptbl: Vec<i32> = Vec::with_capacity(b * n_pages);
    for _ in 0..b {
        let p = eng.kv.alloc_pages(n_pages)?;
        ptbl.extend_from_slice(&p);
        pages.push(p);
    }
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&ptbl))?;
    let page_off_of = |slot: usize| (slot * n_pages) as i32;
    for (slot, qkvg) in qkvg_hist.iter().enumerate() {
        let meta_for = |t: usize| TokenMeta {
            pos: t as i32,
            kv_pos: t as i32,
            kv_len: (t + 1) as i32,
            page_off: page_off_of(slot),
            swa_slot: slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        };
        store_history(eng, qn, kn, qkvg, 0, hist, 0, glb_lidx, glb_nlayers, meta_for, eng.kv.global_pool.ptr, swa_q4)?;
    }
    eng.stream.sync()?;
    let mut q_h: Vec<u16> = Vec::with_capacity(b * g * 4096);
    let mut metas: Vec<TokenMeta> = Vec::with_capacity(b * g);
    for (slot, qkvg) in qkvg_hist.iter().enumerate() {
        let meta_for = |t: usize| TokenMeta {
            pos: t as i32,
            kv_pos: t as i32,
            kv_len: (t + 1) as i32,
            page_off: page_off_of(slot),
            swa_slot: slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        };
        q_h.extend_from_slice(&capture_tail_q(eng, qn, kn, qkvg, 0, glb_lidx, glb_nlayers, meta_for, eng.kv.global_pool.ptr, hist, g, swa_q4)?);
        for t in hist - g..hist {
            metas.push(meta_for(t));
        }
    }
    let mut reference: Vec<f32> = Vec::with_capacity(b * g * 4096);
    for qkvg in &qkvg_hist {
        reference.extend_from_slice(&cpu_attention_tail(qkvg, qn_arr, kn_arr, hist, g, QuantMode::GlobalQ4));
    }
    let got = run_batched_attn(eng, &q_h, &metas, eng.kv.global_pool.ptr, g_i32, 0, glb_lidx, glb_nlayers, hist, swa_q4)?;
    check_rows(
        &format!("ATTN_ISOLATION_GLOBAL B={b} G={g_i32} swa_q4={swa_q4} hist={hist} (M={}, kv={g_i32})", b * g),
        &got,
        &reference,
        b * g,
        g,
        0.04,
        0.10,
    )?;
    for p in &pages {
        eng.kv.free_page_list(p);
    }
    Ok(())
}

pub(crate) fn run_attn_isolation_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let (qn, kn) = match &eng.backend {
        ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
    };
    let (mut qn_host, mut kn_host) = (vec![0.0f32; 128], vec![0.0f32; 128]);
    match &eng.backend {
        ModelBackend::Q4Tc(w) => {
            w.layers[0].q_norm.copy_to_host(bytemuck::cast_slice_mut(&mut qn_host))?;
            w.layers[0].k_norm.copy_to_host(bytemuck::cast_slice_mut(&mut kn_host))?;
        }
        ModelBackend::MixedIq(w) => {
            w.layers[0].q_norm.copy_to_host(bytemuck::cast_slice_mut(&mut qn_host))?;
            w.layers[0].k_norm.copy_to_host(bytemuck::cast_slice_mut(&mut kn_host))?;
        }
    }
    let qn_arr: [f32; 128] = qn_host.as_slice().try_into().unwrap();
    let kn_arr: [f32; 128] = kn_host.as_slice().try_into().unwrap();

    println!("=== ATTN ISOLATION: SWA (distinct swa_slot rings) ===");
    for &b in &BATCHES {
        for &g_i32 in &GROUP_SIZES {
            let g = g_i32 as usize;
            for &swa_q4 in &[0i32, 1] {
                let mode = if swa_q4 == 1 { QuantMode::SwaQ4 } else { QuantMode::SwaQ8 };
                let qkvg_hist: Vec<Vec<u16>> = (0..b).map(|_| make_qkvg(next_u32, HIST)).collect();
                let pool = DevBuf::alloc(b * 33 * layer_bytes(swa_q4))?;
                for (slot, qkvg) in qkvg_hist.iter().enumerate() {
                    let meta_for = |t: usize| TokenMeta {
                        pos: t as i32,
                        kv_pos: t as i32,
                        kv_len: (t + 1) as i32,
                        page_off: 0,
                        swa_slot: slot as i32,
                        tree_base_kv: -1,
                        tree_mask: 0,
                    };
                    store_history(eng, qn, kn, qkvg, 0, HIST, 1, 0, 1, meta_for, pool.ptr, swa_q4)?;
                }
                eng.stream.sync()?;
                let mut q_h: Vec<u16> = Vec::with_capacity(b * g * 4096);
                let mut metas: Vec<TokenMeta> = Vec::with_capacity(b * g);
                for (slot, qkvg) in qkvg_hist.iter().enumerate() {
                    let meta_for = |t: usize| TokenMeta {
                        pos: t as i32,
                        kv_pos: t as i32,
                        kv_len: (t + 1) as i32,
                        page_off: 0,
                        swa_slot: slot as i32,
                        tree_base_kv: -1,
                        tree_mask: 0,
                    };
                    q_h.extend_from_slice(&capture_tail_q(eng, qn, kn, qkvg, 1, 0, 1, meta_for, pool.ptr, HIST, g, swa_q4)?);
                    for t in HIST - g..HIST {
                        metas.push(meta_for(t));
                    }
                }
                let mut reference: Vec<f32> = Vec::with_capacity(b * g * 4096);
                for qkvg in &qkvg_hist {
                    reference.extend_from_slice(&cpu_attention_tail(qkvg, &qn_arr, &kn_arr, HIST, g, mode));
                }
                let got = run_batched_attn(eng, &q_h, &metas, pool.ptr, g_i32, 1, 0, 1, HIST, swa_q4)?;
                check_rows(
                    &format!("ATTN_ISOLATION_SWA B={b} G={g_i32} swa_q4={swa_q4} (M={}, kv={g_i32})", b * g),
                    &got,
                    &reference,
                    b * g,
                    g,
                    0.03,
                    0.25,
                )?;
            }
        }
    }

    println!("=== ATTN ISOLATION: GLOBAL (distinct page_off ranges) ===");
    let glb_lidx = 0i32;
    let glb_nlayers = eng.kv.n_global_layers as i32;
    for &b in &BATCHES {
        for &g_i32 in &GROUP_SIZES {
            for &swa_q4 in &[0i32, 1] {
                run_global_case(eng, qn, kn, &qn_arr, &kn_arr, next_u32, b, g_i32, swa_q4, HIST, glb_lidx, glb_nlayers)?;
            }
        }
    }
    // Short-history global cases: HIST_SHORT <= 256 keeps the global-i8
    // gates (fast12 / 48k / persistent, all `max_kv_len > 256`) closed, so
    // G=12, 16 reach the global 3A shared-KV branch (see header).
    println!("=== ATTN ISOLATION: GLOBAL SHORT (hist={HIST_SHORT}) ===");
    for &b in &GLOBAL_SHORT_BATCHES {
        for &g_i32 in &GLOBAL_SHORT_GROUP_SIZES {
            for &swa_q4 in &[0i32, 1] {
                run_global_case(eng, qn, kn, &qn_arr, &kn_arr, next_u32, b, g_i32, swa_q4, HIST_SHORT, glb_lidx, glb_nlayers)?;
            }
        }
    }
    Ok(())
}
