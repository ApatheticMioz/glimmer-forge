//! Q4TC GEMM parity (1A-1D): dispatch regimes, large-tile, multi-slab, Q4TC_QE.
use super::{check_finite_and_acc, make_synth_q4k};
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::weights::{
    f32_to_f16_devbuf, pack_q4k_glu_to_qe, pack_q4k_stacked_to_qe, pack_q4k_stacked_to_tc,
    Q4TcMatrix, Q4TcQeMatrix,
};
use anyhow::{ensure, Result};
use half::f16;
use rayon::prelude::*;

pub(crate) fn run_q4tc_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let stream = &eng.stream;
    // 1A. Test Q4TC matmul across all dispatch regimes:
    //     - K=6656 (1 slab, 26 groups) & K=19968 (3 slabs, 78 groups)
    //     - M in 1..64 PLUS M >= 97 (128, 512, 768, 1024) covering gemm_q4g256_tc_fast_kernel!
    let all_m = [1usize, 2, 4, 6, 7, 8, 9, 12, 16, 24, 32, 64, 128, 512, 768, 1024];
    for &(rows, cols) in &[(64usize, 6656usize), (64usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        for &m in &all_m {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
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
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();

            let label = format!("Q4TC ({}x{}) M={}", rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.0 } else { 2.0 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.025, max_abs_tol)?;
            println!("  Q4TC ({}x{}) M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", rows, cols, m, max_err, rel_l2);
        }
    }

    // 1B. Test n_tiles > 600 (rows=10240 -> 640 tiles, cols=6656) for M=64, 128, 512, 768, 1024!
    {
        let rows = 10240usize;
        let cols = 6656usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        // Check both row0 and row8 of every 16-row tile (1,280 rows = all 640 tiles!)
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 7) == 0).collect();
        for &m in &[64usize, 128, 512, 768, 1024] {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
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

            let non_finite = y_gpu.par_iter().filter(|&&b| !f16::from_bits(b).is_finite()).count();
            ensure!(non_finite == 0, "Q4TC ({}x{}) M={} had {} NaN/Inf outputs", rows, cols, m, non_finite);

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    f16::from_bits(y_gpu[t * rows + r]).to_f32()
                })
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let label = format!("Q4TC ({}x{}, n_tiles=640) M={}", rows, cols, m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, 2.0)?;
            println!("  Q4TC ({}x{}, n_tiles=640) M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", rows, cols, m, max_err, rel_l2);
        }
    }

    // 1C. Test MULTI_SLAB A4 Chunk Kernel (rows=128, cols=19968 + rows=256, cols=19968 USE_WS=true) & A5 Warpsplit
    for &(rows, cols) in &[(128usize, 19968usize), (256usize, 6656usize), (256usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 7) == 0).collect();
        for &m in &[1usize, 4, 16, 32, 128, 512, 1024] {
            if m > eng.scratch.max_batch {
                continue;
            }
            if rows == 256 && cols == 19968 && !(128..=512).contains(&m) {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
                if rows == 256 && cols == 19968 {
                    glimmer_q4tc_matmul_chunk_ws(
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
                } else {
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
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    f16::from_bits(y_gpu[t * rows + r]).to_f32()
                })
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let tag = if rows == 256 && cols == 19968 { "CHUNK_WS" } else { "Q4TC" };
            let label = format!("{} ({}x{}) M={}", tag, rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.0 } else { 2.0 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, max_abs_tol)?;
            println!("  {} M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }

    // 1D. Test QEngine-repacked Q4TcQeMatrix + *_to_qe quantizers + K-split tail (ffn_down / wo)
    unsafe { glimmer_q4tcqe_init(stream.raw); glimmer_attn_init(stream.raw); }
    for &(rows, cols) in &[(64usize, 6656usize), (64usize, 19968usize), (10240usize, 6656usize), (6656usize, 4096usize), (6656usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcQeMatrix = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 15) == 0 || (r & 15) == 8).step_by(if rows > 1024 { 4 } else { 1 }).collect();
        // Cover M=24/32/40 (total_nt=3/4/5: persistent 256x32 / 256x40 shapes)
        // and M=48/64/96/112 on large-weight shapes for persistent Q4TC_QE
        // cross-M parity.
        let ms: &[usize] = if rows >= 6656 { &[1, 16, 24, 32, 40, 48, 64, 96, 112, 128, 512, 1024] } else { &[1, 2, 4, 8, 12, 16, 24, 32, 40, 64, 128, 512, 1024] };
        for &m in ms {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_qe(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    cols as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr,
                    mat.os.ptr,
                    mat.grid.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| f16::from_bits(y_gpu[(idx / n_s) * rows + sampled_rows[idx % n_s]]).to_f32())
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let label = format!("Q4TC_QE ({}x{}) M={}", rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.5 } else { 2.5 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, max_abs_tol)?;
            println!("  {} M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }
    // Verify rmsnorm_to_qe (f16 norm weight) & swiglu_to_qe -> q4tcqe_matmul
    {
        let cols = 6656usize;
        let rows = 64usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
        let nw_f16_dev = f32_to_f16_devbuf(&norm_w)?;
        for &m in &[1usize, 6, 128] {
            if m > eng.scratch.max_batch { continue; }
            let m_pad = m.div_ceil(8) * 8;
            let x_host: Vec<u16> = (0..m * cols)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_rmsnorm_to_qe(
                    x_dev.ptr,
                    nw_f16_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    m_pad as i32,
                    1e-5,
                    std::ptr::null_mut(),
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                    eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let xr: Vec<f32> = (0..cols).map(|k| f16::from_bits(x_host[t * cols + k]).to_f32()).collect();
                    let ss: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / cols as f32 + 1e-5;
                    let inv = 1.0 / ss.sqrt();
                    (0..cols).map(|k| w_ref[r * cols + k] * (xr[k] * inv * f16::from_f32(norm_w[k]).to_f32())).sum()
                })
                .collect();
            let label = format!("RMSNORM_QE->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.025, 2.5)?;
            println!("  {} M={}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }
    {
        let cols = 19968usize;
        let rows = 64usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        for &m in &[1usize, 6, 128] {
            if m > eng.scratch.max_batch { continue; }
            let m_pad = m.div_ceil(8) * 8;
            let gu_host: Vec<u16> = (0..m * 39936)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let gu_dev = DevBuf::from_slice(&gu_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_swiglu_to_qe(
                    gu_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    m_pad as i32,
                    std::ptr::null_mut(),
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                    eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        let g = f16::from_bits(gu_host[t * 39936 + k]).to_f32();
                        let u = f16::from_bits(gu_host[t * 39936 + cols + k]).to_f32();
                        let sv = (g / (1.0 + (-g).exp())) * u;
                        acc += w_ref[r * cols + k] * sv;
                    }
                    acc
                })
                .collect();
            let label = format!("SWIGLU_QE->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.05, 3.5)?;
            println!("  {} M={}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }

    Ok(())
}

/// Restored `qe_glu_split_lora_parity` (deleted from `src/cli/qe_tests.rs`
/// in `7a91996`): the `glu == 2` split-GLU epilogue in
/// `cuda/gemm/q4tc_qe_persistent.cuh` (`qe_glu_split_store`) writes the
/// deinterleaved `[M, 2*n_ff]` gate/up layout directly, so a stacked
/// two-slice LoRA group (gate at rank_offset 0 / out_offset 0, up at
/// rank_offset `rank` / out_offset `n_ff`, over one `glimmer_lora_a_stacked`
/// projection) applies to `glimmer_q4tcqe_matmul_glu_split` output exactly
/// as it does to a plain `glimmer_q4tcqe_matmul` output over the
/// non-interleaved pack. Two asserted checks per M:
///
/// 1. The pre-LoRA split output against a CPU dequantized-weight reference
///    (same tolerances as the Q4TC_QE section), so a gate/up swap or bad
///    split store fails even if both GPU paths shared a bug.
/// 2. The post-LoRA split output against the post-LoRA plain output:
///    `max_err <= 0.125` (the original bound) and `rel_l2 <= 0.02`. Both
///    sides see the same quantized activation and the same LoRA slices, so
///    only the `glu == 2` epilogue / GLU packing can move them apart.
///
/// rank 4 is not a multiple of 8, so the LoRA slices take the tiled
/// (FP32-H) path, as in the original test. Uses its own seeded RNG stream
/// from `run_selftest` (see `SEED_QE_GLU_SPLIT_LORA`).
pub(crate) fn run_qe_glu_split_lora_section(
    eng: &GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let stream = &eng.stream;
    unsafe {
        glimmer_q4tcqe_init(stream.raw);
        ensure!(glimmer_lora_init() == 0, "glimmer_lora_init() failed in QE-GLU-SPLIT-LORA selftest");
    }
    let cols = 512usize;
    let n_ff = 160usize; // total_rows = 320, divisible by 16 (n_tiles = 20)
    let rank = 4usize;
    let (raw_g, w_g) = make_synth_q4k(n_ff, cols, next_u32);
    let (raw_u, w_u) = make_synth_q4k(n_ff, cols, next_u32);
    let mat_split = pack_q4k_glu_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols)?;
    let mat_std = pack_q4k_stacked_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols)?;
    let xm = 8usize;
    let x_pool: Vec<u16> = (0..xm * cols)
        .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
        .collect();
    let a_g: Vec<u16> = (0..rank * cols)
        .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 4000.0) - 0.125).to_bits())
        .collect();
    let a_u: Vec<u16> = (0..rank * cols)
        .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 4000.0) - 0.125).to_bits())
        .collect();
    let b_g: Vec<u16> = (0..n_ff * rank)
        .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 2000.0) - 0.25).to_bits())
        .collect();
    let b_u: Vec<u16> = (0..n_ff * rank)
        .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 2000.0) - 0.25).to_bits())
        .collect();
    let mut a_stacked_host = a_g;
    a_stacked_host.extend_from_slice(&a_u);
    let a_stacked_d = DevBuf::from_slice(&a_stacked_host)?;
    let b_g_d = DevBuf::from_slice(&b_g)?;
    let b_u_d = DevBuf::from_slice(&b_u)?;
    let mut tested = 0usize;
    for &m in &[1usize, 2, 16, 128] {
        if m > eng.scratch.max_batch {
            continue;
        }
        tested += 1;
        let m_pad = m.div_ceil(8) * 8;
        let mut x_host = vec![0u16; m * cols];
        for t in 0..m {
            let src = t.min(xm - 1);
            x_host[t * cols..(t + 1) * cols]
                .copy_from_slice(&x_pool[src * cols..(src + 1) * cols]);
        }
        let x_dev = DevBuf::from_slice(&x_host)?;
        let h_f16 = DevBuf::alloc(m * 2 * rank * 2)?;
        let h_f32 = DevBuf::alloc(m * 2 * rank * 4)?;
        let y_split = DevBuf::alloc(m * 2 * n_ff * 2)?;
        let y_std = DevBuf::alloc(m * 2 * n_ff * 2)?;
        unsafe {
            glimmer_quant_half_to_qe(
                x_dev.ptr,
                eng.scratch.act_xq.ptr,
                eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(),
                m as i32,
                cols as i32,
                m_pad as i32,
                stream.raw,
            );
            glimmer_q4tcqe_matmul_glu_split(
                mat_split.w.ptr,
                mat_split.os.ptr,
                mat_split.grid.ptr,
                eng.scratch.act_xq.ptr,
                eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_ptr(),
                y_split.ptr,
                m as i32,
                (2 * n_ff) as i32,
                cols as i32,
                m_pad as i32,
                stream.raw,
            );
            glimmer_q4tcqe_matmul(
                mat_std.w.ptr,
                mat_std.os.ptr,
                mat_std.grid.ptr,
                eng.scratch.act_xq.ptr,
                eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_ptr(),
                y_std.ptr,
                m as i32,
                (2 * n_ff) as i32,
                cols as i32,
                m_pad as i32,
                stream.raw,
            );
        }
        stream.sync()?;
        // Pre-LoRA: split output vs CPU dequantized reference. Row r is a
        // gate row (r < n_ff) or an up row (r - n_ff) of the same packed
        // gate/up weights, in the deinterleaved layout qe_glu_split_store
        // writes.
        let mut split_pre = vec![0u16; m * 2 * n_ff];
        y_split.copy_to_host(bytemuck::cast_slice_mut(&mut split_pre))?;
        let got_pre: Vec<f32> = split_pre
            .iter()
            .map(|&b| f16::from_bits(b).to_f32())
            .collect();
        let ref_pre: Vec<f32> = (0..m * 2 * n_ff)
            .map(|idx| {
                let t = idx / (2 * n_ff);
                let r = idx % (2 * n_ff);
                let (w, wr) = if r < n_ff { (&w_g, r) } else { (&w_u, r - n_ff) };
                (0..cols)
                    .map(|k| w[wr * cols + k] * f16::from_bits(x_host[t * cols + k]).to_f32())
                    .sum()
            })
            .collect();
        let (pre_err, pre_rel) = check_finite_and_acc(
            &format!("QE-GLU-SPLIT pre-LoRA M={}", m),
            &got_pre,
            &ref_pre,
            0.025,
            2.5,
        )?;
        println!(
            "  QE-GLU-SPLIT pre-LoRA M={}: max_err={:.4} rel_l2={:.5} [PASS]",
            m, pre_err, pre_rel
        );
        // Post-LoRA: identical stacked gate+up LoRA group on both outputs.
        unsafe {
            for y in [y_split.ptr, y_std.ptr] {
                glimmer_lora_a_stacked(
                    a_stacked_d.ptr,
                    x_dev.ptr,
                    h_f16.as_mut_ptr(),
                    h_f32.as_mut_ptr(),
                    m as i32,
                    (2 * rank) as i32,
                    cols as i32,
                    0,
                    stream.raw,
                );
                glimmer_lora_b_add_slice(
                    b_g_d.ptr,
                    h_f16.as_ptr(),
                    h_f32.as_ptr(),
                    y,
                    m as i32,
                    n_ff as i32,
                    rank as i32,
                    0,
                    (2 * rank) as i32,
                    (2 * n_ff) as i32,
                    0,
                    1.0,
                    0,
                    stream.raw,
                );
                glimmer_lora_b_add_slice(
                    b_u_d.ptr,
                    h_f16.as_ptr(),
                    h_f32.as_ptr(),
                    y,
                    m as i32,
                    n_ff as i32,
                    rank as i32,
                    rank as i32,
                    (2 * rank) as i32,
                    (2 * n_ff) as i32,
                    n_ff as i32,
                    1.0,
                    0,
                    stream.raw,
                );
            }
        }
        stream.sync()?;
        let mut split_post = vec![0u16; m * 2 * n_ff];
        let mut std_post = vec![0u16; m * 2 * n_ff];
        y_split.copy_to_host(bytemuck::cast_slice_mut(&mut split_post))?;
        y_std.copy_to_host(bytemuck::cast_slice_mut(&mut std_post))?;
        let mut max_err = 0.0f32;
        let mut diffs = 0usize;
        let mut l2_err = 0.0f64;
        let mut l2_ref = 0.0f64;
        for (&a, &b) in split_post.iter().zip(std_post.iter()) {
            let av = f16::from_bits(a).to_f32();
            let bv = f16::from_bits(b).to_f32();
            ensure!(
                av.is_finite() && bv.is_finite(),
                "QE-GLU-SPLIT-LORA M={}: non-finite output (split={} std={})",
                m,
                av,
                bv
            );
            if a != b {
                diffs += 1;
            }
            let err = (av - bv).abs();
            if err > max_err {
                max_err = err;
            }
            l2_err += (err as f64) * (err as f64);
            l2_ref += (bv as f64) * (bv as f64);
        }
        let rel_l2 = (l2_err / l2_ref.max(1e-12)).sqrt();
        ensure!(
            max_err <= 0.125,
            "QE-GLU-SPLIT-LORA M={}: split vs plain max_err={:.5} > 0.125 (diffs={})",
            m,
            max_err,
            diffs
        );
        ensure!(
            rel_l2 <= 0.02,
            "QE-GLU-SPLIT-LORA M={}: split vs plain rel_l2={:.5} > 0.02 (max_err={:.5}, diffs={})",
            m,
            rel_l2,
            max_err,
            diffs
        );
        println!(
            "  QE-GLU-SPLIT-LORA M={}: max_err={:.5} rel_l2={:.5} half_diffs={} [PASS]",
            m, max_err, rel_l2, diffs
        );
    }
    ensure!(tested > 0, "QE-GLU-SPLIT-LORA: no M tested (max_batch={})", eng.scratch.max_batch);
    Ok(())
}
