//! SWA Q4_1 vs Q8_0 parity: direct store + decode attention, and staged
//! prefill + commit, on single-layer scratch pools (independent of the
//! engine's configured `swa_kv_type`, so it runs under either setting).
//!
//! Q4_1 and Q8_0 are different quantizers, so a GPU-vs-GPU comparison on
//! un-normalized random `qkvg` inputs is *not* an exactness test: the
//! exact CPU reference below (same RMS-norm/RoPE, same per-32-group
//! min/max -> `half2(d, m)` / `half(d)` quantization, same softmax)
//! already differs from the Q8_0 reference by rel_l2 ~0.07 with
//! identity norm weights (more with the real layer-0 weights), i.e.
//! well above any 0.03 gate. The exactness gate is therefore
//! GPU-vs-CPU *for the same format* (tight, catches any nibble/scale/
//! offset bug), and the GPU-vs-GPU Q4_1-vs-Q8_0 difference is only
//! required to stay within the CPU-predicted quantization floor.

use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend, KV_SWA_LAYER_BYTES, KV_SWA_Q4_1_LAYER_BYTES};
use crate::ffi::*;
use half::f16;
use anyhow::{ensure, Result};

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

fn store(
    eng: &GlimmerEngine,
    qn: *const f32,
    kn: *const f32,
    pool: *mut std::ffi::c_void,
    mode: i32,
    m: i32,
    swa_q4: i32,
) -> Result<()> {
    let stream = eng.stream.raw;
    unsafe {
        glimmer_qk_norm_rope_kv_store(
            eng.scratch.qkvg.ptr,
            qn,
            kn,
            eng.scratch.meta_dev.ptr,
            eng.scratch.page_tbl_dev.as_ptr(),
            eng.scratch.q_buf.ptr,
            pool,
            m,
            mode,
            0,
            1,
            500000.0,
            1e-5,
            swa_q4,
            stream,
        );
    }
    Ok(())
}

fn attn(
    eng: &GlimmerEngine,
    pool: *const std::ffi::c_void,
    out: *mut std::ffi::c_void,
    m: i32,
    kv_len: i32,
    is_causal: i32,
    stage_pos0: i32,
    swa_q4: i32,
) -> Result<()> {
    attn_with_stage(eng, pool, out, m, kv_len, is_causal, stage_pos0, swa_q4, eng.scratch.fa8_scratch.ptr)
}

fn attn_with_stage(
    eng: &GlimmerEngine,
    pool: *const std::ffi::c_void,
    out: *mut std::ffi::c_void,
    m: i32,
    kv_len: i32,
    is_causal: i32,
    stage_pos0: i32,
    swa_q4: i32,
    fa8_scratch: *mut std::ffi::c_void,
) -> Result<()> {
    let stream = eng.stream.raw;
    unsafe {
        glimmer_paged_attn(
            eng.scratch.q_buf.ptr,
            pool,
            eng.scratch.page_tbl_dev.as_ptr(),
            eng.scratch.meta_dev.ptr,
            eng.scratch.part_o.as_mut_ptr(),
            eng.scratch.part_l.as_mut_ptr(),
            fa8_scratch,
            stage_pos0,
            is_causal,
            1,
            out,
            m,
            kv_len,
            64,
            1,
            0,
            1,
            1.0f32 / 128.0f32.sqrt(),
            swa_q4,
            stream,
        );
    }
    Ok(())
}

fn read_half(buf: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut h = vec![0u16; n];
    buf.copy_to_host(bytemuck::cast_slice_mut(&mut h))?;
    Ok(h.iter().map(|&b| f16::from_bits(b).to_f32()).collect())
}

// ============================================================================
// CPU reference: exact mirror of the GPU store + attention math.
// Q is stored as half (qk_norm_rope_q_fast_kernel); K is quantized from
// the *float* RMS-norm/RoPE vector and V from the raw f16 values
// (qk_norm_rope_kv_store_kernel). Quantizers use round-to-nearest-even
// (__float2int_rn), half-rounded (d, m) / d, and half-rounded dequant
// (fmaf(d, q, m) -> __float2half), exactly as the kernels do. RoPE pair
// `p` uses angle `pos * 500000^(-p/64)` (glimmer_rope_sincos with the
// precomputed 500k table; the rint reduction is a multiple of 2*pi).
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

fn norm_rope(raw: &[f32; 128], w: &[f32; 128], pos: i32) -> Vec<f32> {
    let ss: f32 = raw.iter().map(|x| x * x).sum();
    let inv = 1.0f32 / (ss * (1.0f32 / 128.0f32) + 1e-5f32).sqrt();
    let mut out = vec![0.0f32; 128];
    for pair in 0..64 {
        let (s, c) = rope_sincos(pos, pair);
        let x0 = raw[2 * pair] * inv * w[2 * pair];
        let x1 = raw[2 * pair + 1] * inv * w[2 * pair + 1];
        out[2 * pair] = x0 * c - x1 * s;
        out[2 * pair + 1] = x0 * s + x1 * c;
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
            let q = round_rn((v - vmin) * (if d > 0.0 { 1.0 / d } else { 0.0 }))
                .clamp(0, 15);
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

/// Pack one 128-dim vector exactly as `quant_store_q4_1_token` does:
/// 64 qs bytes, byte `g*16 + l` holds dim `g*32 + l` in the low nibble
/// and dim `g*32 + l + 16` in the high nibble; `dm[g]` is `(d, m)`.
#[cfg_attr(not(test), allow(dead_code))]
fn pack_q4_1(vec: &[f32; 128]) -> ([u8; 64], [(f16, f16); 4]) {
    let mut qs = [0u8; 64];
    let mut dm = [(f16::from_f32(0.0), f16::from_f32(0.0)); 4];
    for g in 0..4 {
        let grp = &vec[g * 32..g * 32 + 32];
        let vmax = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let vmin = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let d = (vmax - vmin) * (1.0f32 / 15.0f32);
        dm[g] = (f16::from_f32(d), f16::from_f32(vmin));
        let mut q = [0i32; 32];
        for (i, &v) in grp.iter().enumerate() {
            q[i] = round_rn((v - vmin) * (if d > 0.0 { 1.0 / d } else { 0.0 }))
                .clamp(0, 15);
        }
        for l in 0..16 {
            qs[g * 16 + l] = (q[l] as u8) | ((q[l + 16] as u8) << 4);
        }
    }
    (qs, dm)
}

/// Inverse of `pack_q4_1`, mirroring every Q4_1 reader: byte
/// `g*16 + (sub & 15)`, low nibble for `sub < 16`, high nibble else,
/// dequant `d * q + m`.
#[cfg_attr(not(test), allow(dead_code))]
fn unpack_q4_1(qs: &[u8; 64], dm: &[(f16, f16); 4]) -> Vec<f32> {
    let mut out = vec![0.0f32; 128];
    for (d, slot) in out.iter_mut().enumerate() {
        let g = d >> 5;
        let sub = d & 31;
        let byte = qs[g * 16 + (sub & 15)];
        let q = if sub < 16 { byte & 0x0F } else { byte >> 4 };
        *slot = h32(dm[g].0.to_f32() * q as f32 + dm[g].1.to_f32());
    }
    out
}

/// CPU attention for the selftest geometry: query `t` attends to
/// keys `0..=t` (kv_len = kv_pos + 1), GQA 16:1, scale `1/sqrt(128)`.
fn cpu_attention(qkvg: &[u16], qn: &[f32; 128], kn: &[f32; 128], m: usize, swa_q4: i32) -> Vec<f32> {
    let quant = |v: &[f32; 128]| -> Vec<f32> {
        if swa_q4 == 1 {
            quantize_q4_1(v)
        } else {
            quantize_q8_0(v)
        }
    };
    let mut q_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(m);
    let mut k_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(m);
    let mut v_all: Vec<Vec<Vec<f32>>> = Vec::with_capacity(m);
    for t in 0..m {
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
            let n = norm_rope(&raw, qn, t as i32);
            qs.push(n.iter().map(|&x| h32(x)).collect());
        }
        let mut ks = Vec::with_capacity(2);
        let mut vs = Vec::with_capacity(2);
        for hkv in 0..2 {
            let kraw = to_f32(&row[4096 + hkv * 128..4096 + (hkv + 1) * 128]);
            let knorm = norm_rope(&kraw, kn, t as i32);
            let mut karr = [0.0f32; 128];
            karr.copy_from_slice(&knorm);
            ks.push(quant(&karr));
            let varr = to_f32(&row[4352 + hkv * 128..4352 + (hkv + 1) * 128]);
            vs.push(quant(&varr));
        }
        q_all.push(qs);
        k_all.push(ks);
        v_all.push(vs);
    }
    let scale = 1.0f32 / 128.0f32.sqrt();
    let mut out = vec![0.0f32; m * 4096];
    for t in 0..m {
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
                    // PV uses half-rounded probabilities, like the kernels.
                    acc += h32(p[k]) * v_all[k][hkv][d];
                }
                out[t * 4096 + h * 128 + d] = h32(acc / l);
            }
        }
    }
    out
}

fn rel_l2_of(got: &[f32], reference: &[f32]) -> (f32, f64) {
    let mut max_err = 0.0f32;
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        let e = (g - r).abs();
        if e > max_err {
            max_err = e;
        }
        err2 += (e as f64) * (e as f64);
        ref2 += (r as f64) * (r as f64);
    }
    (max_err, (err2 / ref2.max(1e-12)).sqrt())
}

/// Check GPU Q4_1-vs-Q8_0 against the CPU-predicted quantization floor:
/// the GPU difference must be of the same order as the exact CPU
/// Q4_1-vs-Q8_0 difference (a layout bug makes it far larger).
fn check_q4_vs_q8_floor(label: &str, gpu_q4: &[f32], gpu_q8: &[f32], cpu_q4: &[f32], cpu_q8: &[f32]) -> Result<()> {
    let (gpu_err, gpu_rel) = rel_l2_of(gpu_q4, gpu_q8);
    let (_, cpu_rel) = rel_l2_of(cpu_q4, cpu_q8);
    ensure!(
        gpu_rel <= cpu_rel * 1.5 + 0.02,
        "{} GPU Q4_1-vs-Q8_0 rel_l2 {:.5} (max_err {:.4}) exceeds CPU-predicted quantization floor {:.5}",
        label,
        gpu_rel,
        gpu_err,
        cpu_rel
    );
    println!(
        "  {} (Q4_1-vs-Q8_0): gpu rel_l2={:.6} max_err={:.5} cpu_floor={:.6} [PASS]",
        label, gpu_rel, gpu_err, cpu_rel
    );
    Ok(())
}

pub(crate) fn run_swa_q4_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let (qn, kn) = match &eng.backend {
        ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
    };
    // Host copies of the layer-0 norm weights for the CPU reference.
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
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&[0i32; 32]))?;

    // Phase A: direct SWA store (mode 1) + decode attention, M=32.
    {
        let m = 32usize;
        let qkvg = make_qkvg(next_u32, m);
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg))?;
        let metas: Vec<TokenMeta> = (0..m)
            .map(|i| TokenMeta {
                pos: i as i32,
                kv_pos: i as i32,
                kv_len: (i + 1) as i32,
                page_off: 0,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect();
        eng.scratch.meta_dev.copy_from_host(bytemux_slice(&metas))?;
        let cpu_refs: Vec<Vec<f32>> = [0i32, 1].iter().map(|&q4| cpu_attention(&qkvg, &qn_arr, &kn_arr, m, q4)).collect();
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for swa_q4 in [0i32, 1] {
            let pool = DevBuf::alloc(33 * layer_bytes(swa_q4))?;
            store(eng, qn, kn, pool.ptr, 1, m as i32, swa_q4)?;
            let out = DevBuf::alloc(m * 4096 * 2)?;
            attn(eng, pool.ptr, out.ptr, m as i32, m as i32, 0, 0, swa_q4)?;
            eng.stream.sync()?;
            outs.push(read_half(&out, m * 4096)?);
        }
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q4_1_VS_CPU_Q4_1_DIRECT", &outs[1], &cpu_refs[1], 0.03, 0.25)?;
        println!("  SWA_Q4_1_VS_CPU_Q4_1_DIRECT (M=32): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q8_0_VS_CPU_Q8_0_DIRECT", &outs[0], &cpu_refs[0], 0.03, 0.25)?;
        println!("  SWA_Q8_0_VS_CPU_Q8_0_DIRECT (M=32): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        check_q4_vs_q8_floor("SWA_Q4_1_VS_Q8_0_DIRECT", &outs[1], &outs[0], &cpu_refs[1], &cpu_refs[0])?;
    }

    // Phase B: staged prefill (mode 2, M=100 -> prefill_v2 with stage, not
    // the M>=128 FA8-SWA path) + commit, then decode from the committed ring.
    {
        let m = 100usize;
        let qkvg = make_qkvg(next_u32, m);
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg))?;
        let metas: Vec<TokenMeta> = (0..m)
            .map(|i| TokenMeta {
                pos: i as i32,
                kv_pos: i as i32,
                kv_len: (i + 1) as i32,
                page_off: 0,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect();
        eng.scratch.meta_dev.copy_from_host(bytemux_slice(&metas))?;
        let cpu_refs: Vec<Vec<f32>> = [0i32, 1].iter().map(|&q4| cpu_attention(&qkvg, &qn_arr, &kn_arr, m, q4)).collect();
        let mut prefill_outs: Vec<Vec<f32>> = Vec::new();
        let mut committed_outs: Vec<Vec<f32>> = Vec::new();
        for swa_q4 in [0i32, 1] {
            let stage = DevBuf::alloc(m.div_ceil(64) * layer_bytes(swa_q4))?;
            // Store into a fresh stage buffer (fa8_scratch is the production
            // stage; use the local buffer so the two runs cannot alias).
            unsafe {
                glimmer_qk_norm_rope_kv_store(
                    eng.scratch.qkvg.ptr,
                    qn,
                    kn,
                    eng.scratch.meta_dev.ptr,
                    eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.q_buf.ptr,
                    stage.ptr,
                    m as i32,
                    2,
                    0,
                    1,
                    500000.0,
                    1e-5,
                    swa_q4,
                    eng.stream.raw,
                );
            }
            let prefill_out = DevBuf::alloc(m * 4096 * 2)?;
            // Dispatch uses the fa8_scratch argument as `swa_stage` when
            // M > 64; every key here is in the stage (stage_pos0 = 0).
            attn_with_stage(eng, stage.ptr, prefill_out.ptr, m as i32, m as i32, 1, 0, swa_q4, stage.ptr)?;
            eng.stream.sync()?;
            prefill_outs.push(read_half(&prefill_out, m * 4096)?);
            let pool = DevBuf::alloc(33 * layer_bytes(swa_q4))?;
            unsafe {
                glimmer_swa_commit_stage(
                    stage.ptr,
                    pool.ptr,
                    eng.scratch.meta_dev.ptr,
                    m as i32,
                    0,
                    1,
                    swa_q4,
                    eng.stream.raw,
                );
            }
            let decode_out = DevBuf::alloc(m * 4096 * 2)?;
            attn(eng, pool.ptr, decode_out.ptr, m as i32, m as i32, 0, 0, swa_q4)?;
            eng.stream.sync()?;
            committed_outs.push(read_half(&decode_out, m * 4096)?);
        }
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q4_1_VS_CPU_Q4_1_PREFILL_STAGE", &prefill_outs[1], &cpu_refs[1], 0.03, 0.25)?;
        println!("  SWA_Q4_1_VS_CPU_Q4_1_PREFILL_STAGE (M=100): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q8_0_VS_CPU_Q8_0_PREFILL_STAGE", &prefill_outs[0], &cpu_refs[0], 0.03, 0.25)?;
        println!("  SWA_Q8_0_VS_CPU_Q8_0_PREFILL_STAGE (M=100): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        check_q4_vs_q8_floor("SWA_Q4_1_VS_Q8_0_PREFILL_STAGE", &prefill_outs[1], &prefill_outs[0], &cpu_refs[1], &cpu_refs[0])?;
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q4_1_VS_CPU_Q4_1_COMMIT_DECODE", &committed_outs[1], &cpu_refs[1], 0.03, 0.25)?;
        println!("  SWA_Q4_1_VS_CPU_Q4_1_COMMIT_DECODE (M=100): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        let (max_err, rel_l2) = check_finite_and_acc("SWA_Q8_0_VS_CPU_Q8_0_COMMIT_DECODE", &committed_outs[0], &cpu_refs[0], 0.03, 0.25)?;
        println!("  SWA_Q8_0_VS_CPU_Q8_0_COMMIT_DECODE (M=100): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        check_q4_vs_q8_floor("SWA_Q4_1_VS_Q8_0_COMMIT_DECODE", &committed_outs[1], &committed_outs[0], &cpu_refs[1], &cpu_refs[0])?;
    }
    check_two_trees_of_12(eng, qn, kn, &qn_arr, &kn_arr, next_u32)
}

/// Phase C: two 12-row trees on two KV caches in one batch (M=24, `kv_group_size` 12).
/// Every row must attend to its own cache, so no query block may span both trees.
fn check_two_trees_of_12(
    eng: &mut GlimmerEngine,
    qn: *const f32,
    kn: *const f32,
    qn_arr: &[f32; 128],
    kn_arr: &[f32; 128],
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    const KV: usize = 100;
    const TREE: usize = 12;
    const BASE: usize = KV - TREE;
    let m = 2 * TREE;
    let inputs = [make_qkvg(next_u32, KV), make_qkvg(next_u32, KV)];
    let meta = |slot: usize, i: usize| TokenMeta {
        pos: i as i32,
        kv_pos: i as i32,
        kv_len: KV as i32,
        page_off: 0,
        swa_slot: slot as i32,
        tree_base_kv: BASE as i32,
        // A tree without branches: row `i` sees the history and the rows up to itself.
        tree_mask: if i < BASE { 0 } else { (1u64 << (i - BASE + 1)) - 1 },
    };
    for swa_q4 in [0i32, 1] {
        let pool = DevBuf::alloc(2 * 33 * layer_bytes(swa_q4))?;
        let mut q_rows: Vec<u16> = Vec::with_capacity(m * 4096);
        let mut want: Vec<f32> = Vec::with_capacity(m * 4096);
        for (slot, qkvg) in inputs.iter().enumerate() {
            let metas: Vec<TokenMeta> = (0..KV).map(|i| meta(slot, i)).collect();
            eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(qkvg))?;
            eng.scratch.meta_dev.copy_from_host(bytemux_slice(&metas))?;
            store(eng, qn, kn, pool.ptr, 1, KV as i32, swa_q4)?;
            eng.stream.sync()?;
            let mut q = vec![0u16; KV * 4096];
            eng.scratch.q_buf.copy_to_host(bytemuck::cast_slice_mut(&mut q))?;
            q_rows.extend_from_slice(&q[BASE * 4096..]);
            want.extend_from_slice(&cpu_attention(qkvg, qn_arr, kn_arr, KV, swa_q4)[BASE * 4096..]);
        }
        let metas: Vec<TokenMeta> = (0..m).map(|r| meta(r / TREE, BASE + r % TREE)).collect();
        eng.scratch.meta_dev.copy_from_host(bytemux_slice(&metas))?;
        let q_dev = DevBuf::from_slice(&q_rows)?;
        let out = DevBuf::alloc(m * 4096 * 2)?;
        unsafe {
            glimmer_paged_attn(
                q_dev.ptr,
                pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0,
                0,
                TREE as i32,
                out.ptr,
                m as i32,
                KV as i32,
                64,
                1,
                0,
                1,
                1.0f32 / 128.0f32.sqrt(),
                swa_q4,
                eng.stream.raw,
            );
        }
        eng.stream.sync()?;
        let got = read_half(&out, m * 4096)?;
        let row_err: Vec<f64> = got.chunks(4096).zip(want.chunks(4096)).map(|(g, w)| rel_l2_of(g, w).1).collect();
        let bad: Vec<(usize, f64)> = row_err.iter().copied().enumerate().filter(|&(_, e)| e.is_nan() || e > 0.03).collect();
        let worst = row_err.iter().copied().fold(0.0f64, f64::max);
        ensure!(bad.is_empty(), "SWA_TWO_TREES_OF_12 (swa_q4={swa_q4}): rows with a wrong result (row, rel_l2): {bad:.4?}");
        println!("  SWA_TWO_TREES_OF_12 (M=24, swa_q4={swa_q4}): worst row rel_l2={worst:.6} [PASS]");
    }
    Ok(())
}

fn bytemux_slice<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn q4_1_pack_unpack_matches_direct_quantize() {
        let mut state = 0x123456789abcdef0u64;
        let mut vec = [0.0f32; 128];
        for v in vec.iter_mut() {
            *v = f16::from_f32(((lcg_next(&mut state) % 1000) as f32 / 500.0) - 1.0).to_f32();
        }
        let (qs, dm) = pack_q4_1(&vec);
        let unpacked = unpack_q4_1(&qs, &dm);
        let direct = quantize_q4_1(&vec);
        assert_eq!(unpacked, direct);
    }

    #[test]
    fn q4_1_dequant_within_half_step() {
        let mut state = 0xabcdef0123456789u64;
        for _ in 0..16 {
            let mut vec = [0.0f32; 128];
            for v in vec.iter_mut() {
                *v = ((lcg_next(&mut state) % 2000) as f32 / 1000.0) - 1.0;
            }
            let deq = quantize_q4_1(&vec);
            for g in 0..4 {
                let grp = &vec[g * 32..g * 32 + 32];
                let d = (grp.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    - grp.iter().copied().fold(f32::INFINITY, f32::min))
                    / 15.0;
                for i in 0..32 {
                    assert!(
                        (deq[g * 32 + i] - vec[g * 32 + i]).abs() <= 0.5 * d + 0.002,
                        "dequant error exceeds half step in group {g}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_q4_1_vs_q8_0_floor_exceeds_fixed_0_03_gate() {
        // Identity norm weights, same random-input distribution as
        // make_qkvg: the exact CPU Q4_1-vs-Q8_0 difference is already
        // above the old fixed 0.03 rel_l2 gate, proving that gate
        // measured quantization noise, not kernel correctness.
        let mut state = 0x123456789abcdef0u64;
        let mut qkvg = vec![0u16; 32 * 8704];
        for v in qkvg.iter_mut() {
            *v = f16::from_f32(((lcg_next(&mut state) % 1000) as f32 / 500.0) - 1.0).to_bits();
        }
        let ones = [1.0f32; 128];
        let cpu_q4 = cpu_attention(&qkvg, &ones, &ones, 32, 1);
        let cpu_q8 = cpu_attention(&qkvg, &ones, &ones, 32, 0);
        let (_, rel) = rel_l2_of(&cpu_q4, &cpu_q8);
        assert!(rel > 0.03, "expected CPU Q4_1-vs-Q8_0 floor > 0.03, got {rel}");
        assert!(rel < 0.20, "CPU Q4_1-vs-Q8_0 floor unexpectedly large: {rel}");
    }
}
