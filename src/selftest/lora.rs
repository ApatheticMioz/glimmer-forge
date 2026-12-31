//! Activation->matmul parity (2-3) and runtime LoRA F16 epilogue kernels (4).
use super::{check_finite_and_acc, make_synth_q4k};
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::weights::pack_q4k_stacked_to_tc;
use anyhow::{ensure, Result};
use half::f16;

pub(crate) fn run_activation_lora_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let stream = &eng.stream;
    // 2. Test rmsnorm_to_q8 -> matmul vs CPU FP32 (M=1, M=6)
    {
        let cols = 6656usize;
        let rows = 64usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
        let nw_dev = DevBuf::from_slice(&norm_w)?;
        for &m in &[1usize, 6] {
            let m_pad = m.div_ceil(8) * 8;
            let x_host: Vec<u16> = (0..m * cols)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_rmsnorm_to_q8(
                    x_dev.ptr,
                    nw_dev.as_ptr(),
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    m_pad as i32,
                    1e-5,
                    stream.raw,
                );
                glimmer_q4tc_matmul(
                    mat.w.ptr,
                    mat.s.ptr,
                    mat.z.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(),
                    eng.scratch.act_scales.as_ptr(),
                    eng.scratch.act_sums.ptr,
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let mut ref_f32 = vec![0.0f32; m * rows];
            for t in 0..m {
                let mut ss = 0.0f32;
                let mut xf = vec![0.0f32; cols];
                for k in 0..cols {
                    xf[k] = f16::from_bits(x_host[t * cols + k]).to_f32();
                    ss += xf[k] * xf[k];
                }
                let inv = 1.0f32 / (ss / cols as f32 + 1e-5).sqrt();
                for k in 0..cols {
                    xf[k] = xf[k] * inv * norm_w[k];
                }
                for r in 0..rows {
                    ref_f32[t * rows + r] = (0..cols).map(|k| w_ref[r * cols + k] * xf[k]).sum();
                }
            }
            let label = format!("RMSNORM->Q8->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.05, 3.0)?;
            println!("  RMSNORM->Q8->MM M={}: max_err={:.4} rel_l2={:.5} [PASS]", m, max_err, rel_l2);
        }
    }

    // 3. Test SwiGLU->Q8->MM (K=19968, 3 slabs!) for M=1 and M=6!
    {
        let cols = 19968usize;
        let rows = 32usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        for &m in &[1usize, 6] {
            let m_pad = m.div_ceil(8) * 8;
            let gu_host: Vec<u16> = (0..m * 39936)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let gu_dev = DevBuf::from_slice(&gu_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_swiglu_to_q8(
                    gu_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_q4tc_matmul(
                    mat.w.ptr,
                    mat.s.ptr,
                    mat.z.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(),
                    eng.scratch.act_scales.as_ptr(),
                    eng.scratch.act_sums.ptr,
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let mut ref_f32 = vec![0.0f32; m * rows];
            for t in 0..m {
                let mut xf = vec![0.0f32; cols];
                for k in 0..cols {
                    let g = f16::from_bits(gu_host[t * 39936 + k]).to_f32();
                    let u = f16::from_bits(gu_host[t * 39936 + cols + k]).to_f32();
                    xf[k] = (g / (1.0 + (-g).exp())) * u;
                }
                for r in 0..rows {
                    ref_f32[t * rows + r] = (0..cols).map(|k| w_ref[r * cols + k] * xf[k]).sum();
                }
            }
            let label = format!("SWIGLU->Q8->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.05, 3.0)?;
            println!("  SWIGLU->Q8->MM M={}: max_err={:.4} rel_l2={:.5} [PASS]", m, max_err, rel_l2);
        }
    }

    // 4. Slice 2.2b: WRITE_LORA_X=true fused writes vs the standalone
    //    rmsnorm_f16 / attn_gate_f16 epilogues (max_diff <= 2.5e-3). The QE
    //    kernels take f16 weights, so the reference epilogues receive the
    //    f32 dequantization of those exact f16 bits: both sides then compute
    //    from identical weight values and differ only in accumulation order.
    check_lora_x_fused_parity(eng, next_u32)?;

    // 5. Test stacked-group LoRA: one A projection over the stacked A,
    //    then one B add per slice (rank_offset / out_offset), against a
    //    CPU FP64 reference. Small-M tiled regime (M=1, 4, 8, incl. a
    //    non-multiple-of-8 in_dim/rank shape) and tensor-core regime
    //    (M=16, 32, 64, all dims multiples of 8).
    ensure!(unsafe { glimmer_lora_init() } == 0, "glimmer_lora_init() failed in selftest");
    check_stacked_lora_group(
        stream,
        next_u32,
        &[1usize, 4, 8],
        128,
        &[5, 3],
        &[20, 12],
        0.75,
        0.01,
        0.05,
    )?;
    check_stacked_lora_group(
        stream,
        next_u32,
        &[1usize, 4, 8],
        37,
        &[3, 2],
        &[10, 6],
        0.5,
        0.01,
        0.05,
    )?;
    check_stacked_lora_group(
        stream,
        next_u32,
        &[16usize, 32, 64, 80],
        512,
        &[16, 32],
        &[256, 128],
        0.75,
        0.02,
        0.05,
    )?;
    // Non-multiples of 16 (M = 72 is the `M > 64` prefill shape that
    // diverged from M = 64): LoraGroup::use_tensor_core gates them to
    // the tiled path; verify that path against the FP64 reference too.
    check_stacked_lora_group(
        stream,
        next_u32,
        &[72usize, 40],
        512,
        &[16, 32],
        &[256, 128],
        0.75,
        0.02,
        0.05,
    )?;
    // Overlapping stacked lm_head LoRA: two output.weight adapters both
    // at out_offset 0 (ranks [2, 2]), applied sequentially — the
    // apply_lora_group_seq shape — so the shared columns accumulate
    // instead of racing in the fused fast kernel. M=1..72 spans the
    // decode and chunked-prefill slice sizes.
    check_overlapping_lora_group(
        stream,
        next_u32,
        &[1usize, 4, 32, 72],
        64,
        &[2, 2],
        &[16, 16],
        &[0, 0],
        &[0.75, 1.25],
        0.01,
        0.05,
    )?;

    // 6. Direct oracle for the fused fast path (`lora_group_fused_ab_kernel`
    //    via `glimmer_lora_apply_group_fast`): M <= 32 across TM = 1/4/8/16,
    //    gy = 1/2, multiple tiles and partial 64-row output tiles. Override the
    //    M ceiling to 32 during the test so TM=16 is always exercised even if
    //    GLIMMER_LORA_FAST_MAX_M is set below 16, then restore it. Ranks run
    //    up to 64 so the `r += 32` B sub-loop (ranks 32 and 64 take a second
    //    uint4 chunk) and the TM=16 `max_rank` SMEM sizing
    //    (`TM * max_rank * sizeof(float)` = 4096 bytes at rank 64) are both
    //    exercised, as is k_in = 1536 (one full LORA_K_CHUNK=1024 plus a
    //    partial 512 final chunk). Tolerances are tight (0.002/0.002) because
    //    `check_lora_fast_ab` now models the kernel's FP16-rounded H and
    //    FP16-rounded final Y instead of covering that rounding with slack.
    let prev_fast_max_m = unsafe { glimmer_lora_fast_max_m() };
    unsafe { glimmer_lora_set_fast_max_m(prev_fast_max_m.max(32)) };
    let fast_ab = (|| -> Result<()> {
        // All four ranks at once: total_rank 120, max_rank 64, 4 slices.
        check_lora_fast_ab(
            stream,
            next_u32,
            &[1usize, 3, 5, 8, 12, 16, 24, 32],
            64,
            &[8, 16, 32, 64],
            &[40, 64, 80, 96],
            &[0.75, -0.5, 1.25, 0.5],
            0.002,
            0.002,
        )?;
        // Single rank-64 slice over a wider K: the `r += 32` loop alone,
        // with TM=16 at M=24/32.
        check_lora_fast_ab(
            stream,
            next_u32,
            &[1usize, 4, 9, 16, 24, 32],
            128,
            &[64],
            &[128],
            &[0.75],
            0.002,
            0.002,
        )?;
        // Rank-32 + rank-64 pair: second-iteration B chunks in both slices.
        check_lora_fast_ab(
            stream,
            next_u32,
            &[1usize, 2, 8, 16, 24, 32],
            64,
            &[32, 64],
            &[96, 80],
            &[-0.5, 1.25],
            0.002,
            0.002,
        )?;
        // k_in = 1536 = LORA_K_CHUNK (1024) + 512: the Phase-1 SMEM
        // staging must run a full chunk plus a partial final chunk
        // (k_end = 1536, not 2048) instead of a single-chunk K.
        check_lora_fast_ab(
            stream,
            next_u32,
            &[1usize, 4, 9, 16, 24, 32],
            1536,
            &[32, 64],
            &[96, 80],
            &[-0.5, 1.25],
            0.002,
            0.002,
        )?;
        Ok(())
    })();
    unsafe { glimmer_lora_set_fast_max_m(prev_fast_max_m) };
    fast_ab?;

    Ok(())
}

/// Direct oracle for the fused LoRA fast path (`glimmer_lora_apply_group_fast`
/// -> `lora_group_fused_ab_kernel<TM>`): `M <= 32` across TM = 1/4/8/16 and
/// gy = ceil(M/TM) = 1/2, multi-slice and partial 64-row output tiles, ranks
/// up to 64. Compares Y against a CPU FP32 reference that models the
/// kernel's actual intermediates exactly: H is accumulated in FP32 and then
/// rounded through `f16` (the kernel's `__float2half(v)` into `H_f16`, which
/// the B phase re-reads via `__half2float`), and the final Y update
/// (`__float2half(__half2float(*yp) + eff_scale * dot)`) is likewise
/// FP16-rounded. An FP64 H reference would instead need slack for the
/// systematic H rounding, masking a real H-rounding bug; with the rounding
/// modelled, callers can use tight tolerances. Untouched trailing columns
/// must stay bit-exact.
#[allow(clippy::too_many_arguments)]
fn check_lora_fast_ab(
    stream: &crate::cuda::Stream,
    next_u32: &mut dyn FnMut() -> u32,
    m_list: &[usize],
    k_in: usize,
    ranks: &[usize],
    out_dims: &[usize],
    eff_scales: &[f32],
    rel_tol: f64,
    abs_tol: f32,
) -> Result<()> {
    assert_eq!(ranks.len(), out_dims.len());
    assert_eq!(ranks.len(), eff_scales.len());
    assert!(!ranks.is_empty() && ranks.len() <= 4);
    let total_rank: usize = ranks.iter().sum();
    let out_total: usize = out_dims.iter().sum();
    let y_stride = out_total + 8; // trailing columns must stay untouched
    let a_stacked_host: Vec<u16> = (0..total_rank * k_in)
        .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
        .collect();
    let b_hosts: Vec<Vec<u16>> = out_dims
        .iter()
        .zip(ranks)
        .map(|(out_dim, rank)| {
            (0..out_dim * rank)
                .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
                .collect()
        })
        .collect();
    let a_dev = DevBuf::from_slice(&a_stacked_host)?;
    let b_devs: Vec<DevBuf> = b_hosts
        .iter()
        .map(|b| DevBuf::from_slice(b))
        .collect::<Result<_>>()?;
    let mut rank_offsets = Vec::with_capacity(ranks.len());
    let mut out_offsets = Vec::with_capacity(ranks.len());
    let mut rank_offset = 0usize;
    let mut out_offset = 0usize;
    for (&rank, &out_dim) in ranks.iter().zip(out_dims) {
        rank_offsets.push(rank_offset);
        out_offsets.push(out_offset);
        rank_offset += rank;
        out_offset += out_dim;
    }

    for &m in m_list {
        ensure!((1..=32).contains(&m), "LORA-FAST oracle expects M <= 32, got {}", m);
        let x_host: Vec<u16> = (0..m * k_in)
            .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 1000.0) - 0.5).to_bits())
            .collect();
        let y_init: Vec<u16> = (0..m * y_stride)
            .map(|_| f16::from_f32(((next_u32() % 500) as f32 / 500.0) - 0.5).to_bits())
            .collect();
        let x_dev = DevBuf::from_slice(&x_host)?;
        let h_f16_dev = DevBuf::alloc(m * total_rank * 2)?;
        let y_dev = DevBuf::from_slice(&y_init)?;
        let empty = LoraSliceDesc {
            b: std::ptr::null(),
            out_dim: 0,
            rank: 0,
            rank_offset: 0,
            out_offset: 0,
            eff_scale: 0.0,
        };
        let mut slices = [empty; 4];
        let mut total_n_tiles = 0i32;
        for i in 0..ranks.len() {
            slices[i] = LoraSliceDesc {
                b: b_devs[i].ptr,
                out_dim: out_dims[i] as i32,
                rank: ranks[i] as i32,
                rank_offset: rank_offsets[i] as i32,
                out_offset: out_offsets[i] as i32,
                eff_scale: eff_scales[i],
            };
            total_n_tiles += out_dims[i].div_ceil(64) as i32;
        }
        let desc = LoraGroupDesc {
            n_slices: ranks.len() as i32,
            total_n_tiles,
            slices,
        };
        let rc = unsafe {
            glimmer_lora_apply_group_fast(
                a_dev.ptr,
                x_dev.ptr,
                h_f16_dev.as_mut_ptr(),
                y_dev.ptr,
                m as i32,
                total_rank as i32,
                k_in as i32,
                y_stride as i32,
                &desc,
                stream.raw,
            )
        };
        ensure!(
            rc != 0,
            "LORA-FAST oracle: glimmer_lora_apply_group_fast declined M={} (ranks={:?}, out_dims={:?})",
            m,
            ranks,
            out_dims
        );
        stream.sync()?;
        let mut y_gpu = vec![0u16; m * y_stride];
        y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

        let mut got = Vec::with_capacity(m * out_total);
        let mut refr = Vec::with_capacity(m * out_total);
        for t in 0..m {
            for c in out_total..y_stride {
                ensure!(
                    y_gpu[t * y_stride + c] == y_init[t * y_stride + c],
                    "LORA-FAST corrupted untouched column {} (M={})",
                    c,
                    m
                );
            }
            // FP32 H accumulation, then FP16 rounding exactly as the
            // kernel stores H_f16 (see check_lora_fast_ab doc).
            let mut h_ref = vec![0.0f32; total_rank];
            for r in 0..total_rank {
                let mut acc = 0.0f32;
                for k in 0..k_in {
                    acc += f16::from_bits(a_stacked_host[r * k_in + k]).to_f32()
                        * f16::from_bits(x_host[t * k_in + k]).to_f32();
                }
                h_ref[r] = f16::from_f32(acc).to_f32();
            }
            for (si, &out_dim) in out_dims.iter().enumerate() {
                for n in 0..out_dim {
                    let mut dot = 0.0f32;
                    for r in 0..ranks[si] {
                        dot += f16::from_bits(b_hosts[si][n * ranks[si] + r]).to_f32()
                            * h_ref[rank_offsets[si] + r];
                    }
                    let base =
                        f16::from_bits(y_init[t * y_stride + out_offsets[si] + n]).to_f32();
                    // Kernel final update is also FP16-rounded.
                    refr.push(f16::from_f32(base + eff_scales[si] * dot).to_f32());
                    got.push(
                        f16::from_bits(y_gpu[t * y_stride + out_offsets[si] + n]).to_f32(),
                    );
                }
            }
        }
        let tm = if m == 1 {
            1
        } else if m <= 4 {
            4
        } else if m <= 16 {
            8
        } else {
            16
        };
        let gy = m.div_ceil(tm);
        let label = format!(
            "LORA-FAST (K={}, ranks={:?}, out_dims={:?}, M={}, gy={})",
            k_in, ranks, out_dims, m, gy
        );
        let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &refr, rel_tol, abs_tol)?;
        println!("  {} max_err={:.4} rel_l2={:.5} [PASS]", label, max_err, rel_l2);
    }
    Ok(())
}

/// Overlapping stacked-group LoRA check (the `lm_head` / `apply_lora_group_seq`
/// shape): multiple adapters may target identical `out_offset` columns, so
/// `glimmer_lora_b_add_slice` runs sequentially per slice on the same stream
/// rather than via `glimmer_lora_apply_group_fast`. Verified against a CPU
/// FP64 reference summing every slice's contribution into the shared output
/// columns, plus bit-exact untouched trailing columns.
#[allow(clippy::too_many_arguments)]
fn check_overlapping_lora_group(
    stream: &crate::cuda::Stream,
    next_u32: &mut dyn FnMut() -> u32,
    m_list: &[usize],
    k_in: usize,
    ranks: &[usize],
    out_dims: &[usize],
    out_offsets: &[usize],
    eff_scales: &[f32],
    rel_tol: f64,
    abs_tol: f32,
) -> Result<()> {
    assert_eq!(ranks.len(), out_dims.len());
    assert_eq!(ranks.len(), out_offsets.len());
    assert_eq!(ranks.len(), eff_scales.len());
    let total_rank: usize = ranks.iter().sum();
    let out_total = out_offsets
        .iter()
        .zip(out_dims)
        .map(|(o, d)| o + d)
        .max()
        .unwrap_or(0);
    let y_stride = out_total + 8; // trailing columns must stay untouched
    let a_stacked_host: Vec<u16> = (0..total_rank * k_in)
        .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
        .collect();
    let b_hosts: Vec<Vec<u16>> = out_dims
        .iter()
        .zip(ranks)
        .map(|(out_dim, rank)| {
            (0..out_dim * rank)
                .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
                .collect()
        })
        .collect();
    let a_dev = DevBuf::from_slice(&a_stacked_host)?;
    let b_devs: Vec<DevBuf> = b_hosts
        .iter()
        .map(|b| DevBuf::from_slice(b))
        .collect::<Result<_>>()?;
    let mut rank_offset = 0usize;
    let slice_offsets: Vec<(usize, usize)> = ranks
        .iter()
        .zip(out_offsets)
        .map(|(rank, &out_off)| {
            let pair = (rank_offset, out_off);
            rank_offset += rank;
            pair
        })
        .collect();

    for &m in m_list {
        let x_host: Vec<u16> = (0..m * k_in)
            .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 1000.0) - 0.5).to_bits())
            .collect();
        let y_init: Vec<u16> = (0..m * y_stride)
            .map(|_| f16::from_f32(((next_u32() % 500) as f32 / 500.0) - 0.5).to_bits())
            .collect();
        let x_dev = DevBuf::from_slice(&x_host)?;
        let h_f16_dev = DevBuf::alloc(m * total_rank * 2)?;
        let h_f32_dev = DevBuf::alloc(m * total_rank * 4)?;
        let y_dev = DevBuf::from_slice(&y_init)?;
        // Mirror LoraGroup::use_tensor_core exactly (batch gate included).
        let use_tc = (m >= 32
            && m.is_multiple_of(16)
            && total_rank.is_multiple_of(8)
            && k_in.is_multiple_of(8)
            && ranks.iter().all(|r| r.is_multiple_of(8))
            && out_dims.iter().all(|o| o.is_multiple_of(8))) as i32;
        unsafe {
            glimmer_lora_a_stacked(
                a_dev.ptr,
                x_dev.ptr,
                h_f16_dev.as_mut_ptr(),
                h_f32_dev.as_mut_ptr(),
                m as i32,
                total_rank as i32,
                k_in as i32,
                use_tc,
                stream.raw,
            );
            for (si, b_dev) in b_devs.iter().enumerate() {
                let (rank_off, out_off) = slice_offsets[si];
                glimmer_lora_b_add_slice(
                    b_dev.ptr,
                    h_f16_dev.as_ptr(),
                    h_f32_dev.as_ptr(),
                    y_dev.ptr,
                    m as i32,
                    out_dims[si] as i32,
                    ranks[si] as i32,
                    rank_off as i32,
                    total_rank as i32,
                    y_stride as i32,
                    out_off as i32,
                    eff_scales[si],
                    use_tc,
                    stream.raw,
                );
            }
        }
        stream.sync()?;
        let mut y_gpu = vec![0u16; m * y_stride];
        y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

        let mut got = Vec::with_capacity(m * out_total);
        let mut refr = Vec::with_capacity(m * out_total);
        for t in 0..m {
            for c in out_total..y_stride {
                ensure!(
                    y_gpu[t * y_stride + c] == y_init[t * y_stride + c],
                    "overlapping LoRA corrupted untouched column {} (M={})",
                    c,
                    m
                );
            }
            let mut h_ref = vec![0.0f64; total_rank];
            for r in 0..total_rank {
                h_ref[r] = (0..k_in)
                    .map(|k| {
                        f16::from_bits(a_stacked_host[r * k_in + k]).to_f32() as f64
                            * f16::from_bits(x_host[t * k_in + k]).to_f32() as f64
                    })
                    .sum();
            }
            let mut row_ref: Vec<f64> = (0..out_total)
                .map(|c| f16::from_bits(y_init[t * y_stride + c]).to_f32() as f64)
                .collect();
            for (si, &(rank_off, out_off)) in slice_offsets.iter().enumerate() {
                for n in 0..out_dims[si] {
                    let dot: f64 = (0..ranks[si])
                        .map(|r| {
                            f16::from_bits(b_hosts[si][n * ranks[si] + r]).to_f32() as f64
                                * h_ref[rank_off + r]
                        })
                        .sum();
                    row_ref[out_off + n] += eff_scales[si] as f64 * dot;
                }
            }
            for c in 0..out_total {
                refr.push(row_ref[c] as f32);
                got.push(f16::from_bits(y_gpu[t * y_stride + c]).to_f32());
            }
        }
        let label = format!(
            "LORA-OVERLAP (K={}, ranks={:?}, offsets={:?}, M={}, use_tc={})",
            k_in, ranks, out_offsets, m, use_tc
        );
        let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &refr, rel_tol, abs_tol)?;
        println!("  {} max_err={:.4} rel_l2={:.5} [PASS]", label, max_err, rel_l2);
    }
    Ok(())
}

/// One stacked-group LoRA check: `A_stacked` is the ranks' A rows
/// concatenated in `ranks` order; each slice `s` has its own `B_s`
/// `[out_dim, rank]`, `out_offset` cumulative over `out_dims`, and
/// `rank_offset` cumulative over `ranks`. Verified against a CPU FP64
/// reference, including bit-exact untouched columns past the last slice.
#[allow(clippy::too_many_arguments)]
fn check_stacked_lora_group(
    stream: &crate::cuda::Stream,
    next_u32: &mut dyn FnMut() -> u32,
    m_list: &[usize],
    k_in: usize,
    ranks: &[usize],
    out_dims: &[usize],
    eff_scale: f32,
    rel_tol: f64,
    abs_tol: f32,
) -> Result<()> {
    assert_eq!(ranks.len(), out_dims.len());
    let total_rank: usize = ranks.iter().sum();
    let out_total: usize = out_dims.iter().sum();
    let y_stride = out_total + 8; // trailing columns must stay untouched
    let a_stacked_host: Vec<u16> = (0..total_rank * k_in)
        .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
        .collect();
    let b_hosts: Vec<Vec<u16>> = out_dims
        .iter()
        .zip(ranks)
        .map(|(out_dim, rank)| {
            (0..out_dim * rank)
                .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
                .collect()
        })
        .collect();
    let a_dev = DevBuf::from_slice(&a_stacked_host)?;
    let b_devs: Vec<DevBuf> = b_hosts.iter().map(|b| DevBuf::from_slice(b)).collect::<Result<_>>()?;
    let mut rank_offset = 0usize;
    let mut out_offset = 0usize;
    let slice_offsets: Vec<(usize, usize)> = ranks
        .iter()
        .zip(out_dims)
        .map(|(rank, out_dim)| {
            let pair = (rank_offset, out_offset);
            rank_offset += rank;
            out_offset += out_dim;
            pair
        })
        .collect();

    for &m in m_list {
        let x_host: Vec<u16> = (0..m * k_in)
            .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 1000.0) - 0.5).to_bits())
            .collect();
        let y_init: Vec<u16> = (0..m * y_stride)
            .map(|_| f16::from_f32(((next_u32() % 500) as f32 / 500.0) - 0.5).to_bits())
            .collect();
        let x_dev = DevBuf::from_slice(&x_host)?;
        let h_f16_dev = DevBuf::alloc(m * total_rank * 2)?;
        let h_f32_dev = DevBuf::alloc(m * total_rank * 4)?;
        let y_dev = DevBuf::from_slice(&y_init)?;
        // Mirror LoraGroup::use_tensor_core exactly (batch gate included).
        let use_tc = (m >= 32
            && m.is_multiple_of(16)
            && total_rank.is_multiple_of(8)
            && k_in.is_multiple_of(8)
            && ranks.iter().all(|r| r.is_multiple_of(8))
            && out_dims.iter().all(|o| o.is_multiple_of(8))) as i32;
        unsafe {
            glimmer_lora_a_stacked(
                a_dev.ptr,
                x_dev.ptr,
                h_f16_dev.as_mut_ptr(),
                h_f32_dev.as_mut_ptr(),
                m as i32,
                total_rank as i32,
                k_in as i32,
                use_tc,
                stream.raw,
            );
            for ((b_dev, (rank, out_dim)), (rank_off, out_off)) in
                b_devs.iter().zip(ranks.iter().zip(out_dims)).zip(&slice_offsets)
            {
                glimmer_lora_b_add_slice(
                    b_dev.ptr,
                    h_f16_dev.as_ptr(),
                    h_f32_dev.as_ptr(),
                    y_dev.ptr,
                    m as i32,
                    *out_dim as i32,
                    *rank as i32,
                    *rank_off as i32,
                    total_rank as i32,
                    y_stride as i32,
                    *out_off as i32,
                    eff_scale,
                    use_tc,
                    stream.raw,
                );
            }
        }
        stream.sync()?;
        let mut y_gpu = vec![0u16; m * y_stride];
        y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

        let mut got = Vec::with_capacity(m * out_total);
        let mut refr = Vec::with_capacity(m * out_total);
        for t in 0..m {
            for c in out_total..y_stride {
                ensure!(
                    y_gpu[t * y_stride + c] == y_init[t * y_stride + c],
                    "stacked LoRA corrupted untouched column {} (M={})",
                    c,
                    m
                );
            }
            // FP64 reference H over the full stacked rank.
            let mut h_ref = vec![0.0f64; total_rank];
            for r in 0..total_rank {
                h_ref[r] = (0..k_in)
                    .map(|k| {
                        f16::from_bits(a_stacked_host[r * k_in + k]).to_f32() as f64
                            * f16::from_bits(x_host[t * k_in + k]).to_f32() as f64
                    })
                    .sum();
            }
            for (si, (rank_off, out_off)) in slice_offsets.iter().enumerate() {
                for n in 0..out_dims[si] {
                    let dot: f64 = (0..ranks[si])
                        .map(|r| {
                            f16::from_bits(b_hosts[si][n * ranks[si] + r]).to_f32() as f64
                                * h_ref[rank_off + r]
                        })
                        .sum();
                    let base = f16::from_bits(y_init[t * y_stride + out_off + n]).to_f32();
                    refr.push(base + eff_scale * dot as f32);
                    got.push(f16::from_bits(y_gpu[t * y_stride + out_off + n]).to_f32());
                }
            }
        }
        let label = format!(
            "LORA-STACKED (K={}, ranks={:?}, M={}, use_tc={})",
            k_in, ranks, m, use_tc
        );
        let (max_err, rel_l2) =
            check_finite_and_acc(&label, &got, &refr, rel_tol, abs_tol)?;
        println!("  {} max_err={:.4} rel_l2={:.5} [PASS]", label, max_err, rel_l2);
    }
    Ok(())
}

fn lora_x_max_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs())
        .fold(0.0f32, f32::max)
}

fn f16_to_f32_deq(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect()
}

/// Slice 2.2b GPU parity: `<true>` fused `lora_x_out` writes (rmsnorm_to_qe,
/// post_norm_add_rmsnorm_to_qe, attn_gate_to_qe) vs the standalone
/// `glimmer_rmsnorm_f16` / `glimmer_attn_gate_f16` epilogues, plus a
/// `null_mut()` (`<false>`) launch of each producer to prove the Profile 1
/// dispatch still runs.
fn check_lora_x_fused_parity(
    eng: &GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let stream = &eng.stream;
    // Tolerance: <= 1 FP16 ULP for |x| in [2, 4] is 2^-9 = 0.001953125 — observed 0.001953 on the expanded M=72 sample.
    // M = 72 (not 4): the `M > 64` prefill shape whose fused `lora_x_out`
    // writes diverged from the standalone epilogues; per-row kernels must
    // agree at every row, not just the first few.
    let m = 72usize;
    let m_pad = 72usize;
    let cols = 6656usize;
    let rnd_f16 = |rng: &mut dyn FnMut() -> u32| -> u16 {
        f16::from_f32(((rng() % 2000) as f32 / 1000.0) - 1.0).to_bits()
    };
    let weight_f16_from_f32 = |v: &Vec<f32>| -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let deq = f16_to_f32_deq(&bits);
        (bits, deq)
    };

    // rmsnorm_to_qe<true> vs rmsnorm_f16.
    {
        let x_host: Vec<u16> = (0..m * cols).map(|_| rnd_f16(next_u32)).collect();
        let norm_f32: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
        let (norm_f16_bits, norm_deq) = weight_f16_from_f32(&norm_f32);
        let x_dev = DevBuf::from_slice(&x_host)?;
        let nw_f16_dev = DevBuf::from_slice(&norm_f16_bits)?;
        let nw_deq_dev = DevBuf::from_slice(&norm_deq)?;
        let fused = DevBuf::alloc(m * cols * 2)?;
        let reference = DevBuf::alloc(m * cols * 2)?;
        unsafe {
            glimmer_rmsnorm_to_qe(
                x_dev.ptr, nw_f16_dev.ptr, eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, 1e-5,
                fused.ptr, stream.raw,
            );
            glimmer_rmsnorm_to_qe(
                x_dev.ptr, nw_f16_dev.ptr, eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, 1e-5,
                std::ptr::null_mut(), stream.raw,
            );
            glimmer_rmsnorm_f16(
                x_dev.ptr, nw_deq_dev.as_ptr(), reference.ptr,
                m as i32, cols as i32, 1e-5, stream.raw,
            );
        }
        stream.sync()?;
        let mut a = vec![0u16; m * cols];
        let mut b = vec![0u16; m * cols];
        fused.copy_to_host(bytemuck::cast_slice_mut(&mut a))?;
        reference.copy_to_host(bytemuck::cast_slice_mut(&mut b))?;
        let max_diff = lora_x_max_diff(&a, &b);
        ensure!(max_diff <= 2.5e-3, "rmsnorm_to_qe<true> lora_x_out vs rmsnorm_f16 max_diff={:.6} > 2.5e-3", max_diff);
        println!("  LORA_X rmsnorm_to_qe<true> vs rmsnorm_f16: max_diff={:.6} [PASS]", max_diff);
    }

    // post_norm_add_rmsnorm_to_qe<true> vs post_norm_add + rmsnorm_f16.
    {
        let delta_host: Vec<u16> = (0..m * cols).map(|_| rnd_f16(next_u32)).collect();
        let resid_host: Vec<u16> = (0..m * cols).map(|_| rnd_f16(next_u32)).collect();
        let post_f32: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 5) as f32 * 0.12).collect();
        let next_f32: Vec<f32> = (0..cols).map(|i| 0.4 + (i % 7) as f32 * 0.15).collect();
        let (post_f16_bits, post_deq) = weight_f16_from_f32(&post_f32);
        let (next_f16_bits, next_deq) = weight_f16_from_f32(&next_f32);
        let delta_dev = DevBuf::from_slice(&delta_host)?;
        let post_f16_dev = DevBuf::from_slice(&post_f16_bits)?;
        let next_f16_dev = DevBuf::from_slice(&next_f16_bits)?;
        let post_deq_dev = DevBuf::from_slice(&post_deq)?;
        let next_deq_dev = DevBuf::from_slice(&next_deq)?;
        let resid_fused = DevBuf::from_slice(&resid_host)?;
        let resid_ref = DevBuf::from_slice(&resid_host)?;
        // The <false> launch below also mutates its residual in place, so it
        // needs its own copy: reusing `resid_ref` would apply the post-norm
        // a second time before the standalone reference composition below.
        let resid_false = DevBuf::from_slice(&resid_host)?;
        let fused = DevBuf::alloc(m * cols * 2)?;
        let reference = DevBuf::alloc(m * cols * 2)?;
        unsafe {
            glimmer_post_norm_add_rmsnorm_to_qe(
                delta_dev.ptr, post_f16_dev.ptr, next_f16_dev.ptr, resid_fused.ptr,
                std::ptr::null_mut(), eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, 1e-8, 1e-5, 0,
                fused.ptr, stream.raw,
            );
            glimmer_post_norm_add_rmsnorm_to_qe(
                delta_dev.ptr, post_f16_dev.ptr, next_f16_dev.ptr, resid_false.ptr,
                std::ptr::null_mut(), eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, 1e-8, 1e-5, 0,
                std::ptr::null_mut(), stream.raw,
            );
            glimmer_post_norm_add(delta_dev.ptr, post_deq_dev.as_ptr(), resid_ref.ptr, m as i32, 1e-8, stream.raw);
            glimmer_rmsnorm_f16(
                resid_ref.ptr, next_deq_dev.as_ptr(), reference.ptr,
                m as i32, cols as i32, 1e-5, stream.raw,
            );
        }
        stream.sync()?;
        let mut a = vec![0u16; m * cols];
        let mut b = vec![0u16; m * cols];
        fused.copy_to_host(bytemuck::cast_slice_mut(&mut a))?;
        reference.copy_to_host(bytemuck::cast_slice_mut(&mut b))?;
        let max_diff = lora_x_max_diff(&a, &b);
        ensure!(max_diff <= 2.5e-3, "post_norm_add_rmsnorm_to_qe<true> lora_x_out vs post_norm_add+rmsnorm_f16 max_diff={:.6} > 2.5e-3", max_diff);
        println!("  LORA_X post_norm_add_rmsnorm_to_qe<true> vs post_norm_add+rmsnorm_f16: max_diff={:.6} [PASS]", max_diff);
    }

    // attn_gate_to_qe<true> (single-split epilogue of paged_attn_gate_qe)
    // vs attn_gate_f16.
    {
        let q_dim = 4096usize;
        let qkvg_dim = 8704usize;
        let attn_host: Vec<u16> = (0..m * q_dim).map(|_| rnd_f16(next_u32)).collect();
        let qkvg_host: Vec<u16> = (0..m * qkvg_dim).map(|_| rnd_f16(next_u32)).collect();
        let attn_dev = DevBuf::from_slice(&attn_host)?;
        let qkvg_dev = DevBuf::from_slice(&qkvg_host)?;
        let fused = DevBuf::alloc(m * q_dim * 2)?;
        let reference = DevBuf::alloc(m * q_dim * 2)?;
        unsafe {
            glimmer_attn_gate_to_qe(
                attn_dev.ptr, qkvg_dev.ptr, eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, fused.ptr, stream.raw,
            );
            glimmer_attn_gate_to_qe(
                attn_dev.ptr, qkvg_dev.ptr, eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, std::ptr::null_mut(),
                stream.raw,
            );
            glimmer_attn_gate_f16(attn_dev.ptr, qkvg_dev.ptr, reference.ptr, m as i32, stream.raw);
        }
        stream.sync()?;
        let mut a = vec![0u16; m * q_dim];
        let mut b = vec![0u16; m * q_dim];
        fused.copy_to_host(bytemuck::cast_slice_mut(&mut a))?;
        reference.copy_to_host(bytemuck::cast_slice_mut(&mut b))?;
        let max_diff = lora_x_max_diff(&a, &b);
        ensure!(max_diff <= 2.5e-3, "attn_gate_to_qe<true> lora_x_out vs attn_gate_f16 max_diff={:.6} > 2.5e-3", max_diff);
        println!("  LORA_X attn_gate_to_qe<true> vs attn_gate_f16: max_diff={:.6} [PASS]", max_diff);
    }
    Ok(())
}

