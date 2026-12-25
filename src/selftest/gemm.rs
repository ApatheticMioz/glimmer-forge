//! Profile 1/2 GEMM, quantizer, embedding, LoRA, and norm/SwiGLU exactness sections (1A-4).

use super::{check_finite_and_acc, make_synth_q4k};
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::iq::{dequantize_row_ref, BlockKind, MappedPinnedBuf, MixedMatrix};
use crate::weights::{
    f32_to_f16_devbuf, pack_q4k_stacked_to_qe, pack_q4k_stacked_to_tc, Q4TcMatrix, Q4TcQeMatrix,
};
use anyhow::{ensure, Result};
use half::{bf16, f16};
use rayon::prelude::*;

pub(crate) fn run_gemm_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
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
        let ms: &[usize] = if rows >= 6656 { &[1, 16, 128, 512, 1024] } else { &[1, 2, 4, 8, 12, 16, 32, 64, 128, 512, 1024] };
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

    // 1E. Profile 2 (MixedIq) glimmer_iq_quant_half + glimmer_iq_matmul + glimmer_iq_embd_rmsnorm
    {
        let make_iq_synth = |kind: BlockKind, rows: usize, cols: usize, rng: &mut dyn FnMut() -> u32| -> Result<(Vec<u8>, Vec<f32>)> {
            ensure!(cols.is_multiple_of(256), "cols {} not multiple of 256", cols);
            let n256 = cols / 256;
            let b256 = kind.native_bytes_per_256();
            let row_bytes = n256 * b256;
            let mut raw = vec![0u8; rows * row_bytes];
            let mut ref_w = vec![0.0f32; rows * cols];
            let d_pos = f16::from_f32(0.0625).to_le_bytes();
            let d_neg = f16::from_f32(-0.03125).to_le_bytes();
            let dmin_pos = f16::from_f32(0.015625).to_le_bytes();
            for r in 0..rows {
                let row_slice = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                for chunk in row_slice.chunks_mut(4) {
                    let v = rng().to_le_bytes();
                    let n = chunk.len();
                    chunk.copy_from_slice(&v[..n]);
                }
                let d_bytes = if r % 2 == 0 { d_pos } else { d_neg };
                for blk in row_slice.chunks_exact_mut(b256) {
                    match kind {
                        BlockKind::Q8_0 => {
                            for ib in 0..8 {
                                blk[ib * 34..ib * 34 + 2].copy_from_slice(&d_bytes);
                            }
                        }
                        BlockKind::Q2_0 => {
                            for ib in 0..4 {
                                blk[ib * 18..ib * 18 + 2].copy_from_slice(&d_bytes);
                            }
                        }
                        BlockKind::Q2K => {
                            blk[80..82].copy_from_slice(&d_bytes);
                            blk[82..84].copy_from_slice(&dmin_pos);
                        }
                        BlockKind::Q3K => {
                            blk[108..110].copy_from_slice(&d_bytes);
                        }
                        BlockKind::Q4K => {
                            blk[0..2].copy_from_slice(&d_bytes);
                            blk[2..4].copy_from_slice(&dmin_pos);
                            blk[4..16].copy_from_slice(&[
                                3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E,
                            ]);
                        }
                        BlockKind::Iq4Xs
                        | BlockKind::Iq2Xxs
                        | BlockKind::Iq2Xs
                        | BlockKind::Iq2S
                        | BlockKind::Iq3Xxs
                        | BlockKind::Iq3S
                        | BlockKind::Iq1S => {
                            blk[0..2].copy_from_slice(&d_bytes);
                        }
                        BlockKind::Iq1M => {
                            let bits = f16::from_f32(0.05).to_bits();
                            for i in 0..4 {
                                let nib = (bits >> (4 * i)) & 0xF;
                                let mut v = u16::from_le_bytes([blk[48 + i * 2], blk[49 + i * 2]]) & 0x0FFF;
                                v |= nib << 12;
                                blk[48 + i * 2..50 + i * 2].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                }
                dequantize_row_ref(kind, row_slice, &mut ref_w[r * cols..(r + 1) * cols])?;
            }
            Ok((raw, ref_w))
        };

        let cols = 512usize;
        let rows = 64usize;
        let max_m = 256usize;
        let max_m_pad = max_m.div_ceil(8) * 8;
        let iq_xq_dev = DevBuf::alloc(max_m * cols)?;
        let iq_sx32_dev = DevBuf::alloc(max_m_pad * (cols / 32) * 4)?;
        let iq_xsum16_dev = DevBuf::alloc(max_m_pad * (cols / 32) * 8)?;

        for &kind in &BlockKind::ALL {
            let (raw, ref_w) = make_iq_synth(kind, rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, kind)?;
            for &m in &[1usize, 2, 6, 12, 24, 32, 128, 158, 192] {
                let m_pad = m.div_ceil(8) * 8;
                let x_host: Vec<u16> = (0..m * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let x_dev = DevBuf::from_slice(&x_host)?;
                let y_dev = DevBuf::alloc(m * rows * 2)?;
                unsafe {
                    glimmer_iq_quant_half(
                        x_dev.ptr,
                        iq_xq_dev.ptr,
                        iq_sx32_dev.as_mut_ptr(),
                        iq_xsum16_dev.ptr,
                        m as i32,
                        cols as i32,
                        m_pad as i32,
                        stream.raw,
                    );
                    glimmer_iq_matmul(
                        mat.data.ptr,
                        mat.rows as i32,
                        mat.cols as i32,
                        mat.kind as i32,
                        iq_xq_dev.ptr,
                        iq_sx32_dev.as_ptr(),
                        iq_xsum16_dev.ptr,
                        y_dev.ptr,
                        rows as i32,
                        m as i32,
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
                        let mut acc = 0.0f32;
                        for k in 0..cols {
                            acc += ref_w[r * cols + k] * f16::from_bits(x_host[t * cols + k]).to_f32();
                        }
                        acc
                    })
                    .collect();
                let label = format!("IQ_MATMUL_{} M={}", kind.name(), m);
                let ref_peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_abs_tol = (ref_peak * 0.025).max(1.5);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.008, max_abs_tol)?;
                println!(
                    "  {} M={}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]",
                    label, m, max_err, max_abs_tol, rel_l2
                );
            }
        }

        // Mapped pinned BF16 embedding lookup + RMSNorm -> IQ8 -> IQ3_XXS matmul (M=2, K=6656)
        {
            let m = 2usize;
            let m_pad = 8usize;
            let cols_emb = 6656usize;
            let rows_emb = 32usize;
            let n_toks = 4usize;
            let mut emb_bytes = vec![0u8; n_toks * cols_emb * 2];
            let mut emb_f32 = vec![0.0f32; n_toks * cols_emb];
            for i in 0..n_toks * cols_emb {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let b = bf16::from_f32(v);
                emb_f32[i] = b.to_f32();
                emb_bytes[i * 2..i * 2 + 2].copy_from_slice(&b.to_bits().to_le_bytes());
            }
            let emb_pinned = MappedPinnedBuf::from_bytes(&emb_bytes)?;
            let norm_w: Vec<f32> = (0..cols_emb).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
            let nw_dev = DevBuf::from_slice(&norm_w)?;
            let toks = [3i32, 1i32];
            let tok_dev = DevBuf::from_slice(&toks)?;
            let (raw, ref_w) = make_iq_synth(BlockKind::Iq3Xxs, rows_emb, cols_emb, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows_emb, cols_emb, BlockKind::Iq3Xxs)?;
            let res_dev = DevBuf::alloc(m * cols_emb * 2)?;
            let emb_xq_dev = DevBuf::alloc(m_pad * cols_emb)?;
            let emb_sx32_dev = DevBuf::alloc(m_pad * (cols_emb / 32) * 4)?;
            let emb_xsum16_dev = DevBuf::alloc(m_pad * (cols_emb / 32) * 8)?;
            let y_dev = DevBuf::alloc(m * rows_emb * 2)?;
            unsafe {
                glimmer_iq_embd_rmsnorm(
                    emb_pinned.dev_ptr,
                    tok_dev.as_ptr(),
                    std::ptr::null(),
                    nw_dev.as_ptr(),
                    res_dev.ptr,
                    emb_xq_dev.ptr,
                    emb_sx32_dev.as_mut_ptr(),
                    emb_xsum16_dev.ptr,
                    m as i32,
                    m_pad as i32,
                    1e-5,
                    stream.raw,
                );
                glimmer_iq_matmul(
                    mat.data.ptr,
                    mat.rows as i32,
                    mat.cols as i32,
                    mat.kind as i32,
                    emb_xq_dev.ptr,
                    emb_sx32_dev.as_ptr(),
                    emb_xsum16_dev.ptr,
                    y_dev.ptr,
                    rows_emb as i32,
                    m as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows_emb];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows_emb)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows_emb;
                    let r = idx % rows_emb;
                    let tok = toks[t] as usize;
                    let x_row = &emb_f32[tok * cols_emb..(tok + 1) * cols_emb];
                    let ss: f32 = x_row.iter().map(|&v| v * v).sum::<f32>() / cols_emb as f32;
                    let inv = 1.0 / (ss + 1e-5).sqrt();
                    let mut acc = 0.0f32;
                    for k in 0..cols_emb {
                        acc += ref_w[r * cols_emb + k] * (x_row[k] * inv * norm_w[k]);
                    }
                    acc
                })
                .collect();
            let ref_peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_abs_tol = (ref_peak * 0.025).max(2.5);
            let (max_err, rel_l2) =
                check_finite_and_acc("IQ_EMBD_BF16->IQ3_XXS", &got_f32, &ref_f32, 0.008, max_abs_tol)?;
            println!(
                "  IQ_EMBD_BF16->IQ3_XXS (M=2, K=6656): max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]",
                max_err, max_abs_tol, rel_l2
            );
            // Residual stream must start as unit-RMSNormed embedding (matches Profile 1 embd_lookup_rmsnorm).
            let mut res_gpu = vec![0u16; m * cols_emb];
            res_dev.copy_to_host(bytemuck::cast_slice_mut(&mut res_gpu))?;
            let mut res_ref = vec![0.0f32; m * cols_emb];
            for t in 0..m {
                let tok = toks[t] as usize;
                let x_row = &emb_f32[tok * cols_emb..(tok + 1) * cols_emb];
                let ss: f32 = x_row.iter().map(|&v| v * v).sum::<f32>() / cols_emb as f32;
                let inv = 1.0 / (ss + 1e-5).sqrt();
                for k in 0..cols_emb {
                    res_ref[t * cols_emb + k] = x_row[k] * inv;
                }
            }
            let res_got: Vec<f32> = res_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let (r_max, r_rel) = check_finite_and_acc("IQ_EMBD_RESIDUAL_NORM", &res_got, &res_ref, 0.002, 0.01)?;
            println!("  IQ_EMBD_RESIDUAL_NORM (M=2, K=6656): max_err={:.5} rel_l2={:.6} [PASS]", r_max, r_rel);
        }
    }

    // 1F. Profile 2 (MixedIq) fused activation kernels -> Q8_0 matmul end-to-end parity:
    //     embd/rmsnorm, swiglu, attn_gate, post_norm_add, rmsnorm_only.
    {
        let make_synth_q8 = |rows: usize, cols: usize, rng: &mut dyn FnMut() -> u32| -> Result<(Vec<u8>, Vec<f32>)> {
            ensure!(cols.is_multiple_of(256), "cols {} not multiple of 256", cols);
            let n256 = cols / 256;
            let row_bytes = n256 * 8 * 34;
            let mut raw = vec![0u8; rows * row_bytes];
            let mut ref_w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row_slice = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                for chunk in row_slice.chunks_mut(4) {
                    let v = rng().to_le_bytes();
                    let n = chunk.len();
                    chunk.copy_from_slice(&v[..n]);
                }
                let d = if r % 2 == 0 { f16::from_f32(0.0625) } else { f16::from_f32(-0.03125) };
                for blk in row_slice.chunks_mut(34) {
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                }
                dequantize_row_ref(BlockKind::Q8_0, row_slice, &mut ref_w[r * cols..(r + 1) * cols])?;
            }
            Ok((raw, ref_w))
        };
        let rows = 32usize;
        let cases_m = [1usize, 6usize];

        // (a) swiglu_to_iq8 -> matmul, K=19968
        {
            let cols = 19968usize;
            let (raw, ref_w) = make_synth_q8(rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, BlockKind::Q8_0)?;
            for &m in &cases_m {
                let m_pad = m.div_ceil(8) * 8;
                let groups = cols / 32;
                let gu_host: Vec<u16> = (0..m * 2 * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let gu_dev = DevBuf::from_slice(&gu_host)?;
                let xq = DevBuf::alloc(m_pad * cols)?;
                let sx = DevBuf::alloc(groups * m_pad * 4)?;
                let xsum = DevBuf::alloc(groups * m_pad * 8)?;
                let y_dev = DevBuf::alloc(m * rows * 2)?;
                unsafe {
                    glimmer_iq_swiglu(gu_dev.ptr, xq.ptr, sx.as_mut_ptr(), xsum.ptr, m as i32, m_pad as i32, eng.stream.raw);
                    glimmer_iq_matmul(mat.data.ptr, rows as i32, cols as i32, mat.kind as i32, xq.ptr, sx.as_ptr(), xsum.ptr,
                        y_dev.ptr, rows as i32, m as i32, m_pad as i32, eng.stream.raw);
                }
                eng.stream.sync()?;
                let mut y_gpu = vec![0u16; m * rows];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
                let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let ref_f32: Vec<f32> = (0..m * rows).into_par_iter().map(|idx| {
                    let t = idx / rows; let r = idx % rows;
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        let g = f16::from_bits(gu_host[t * 2 * cols + k]).to_f32();
                        let u = f16::from_bits(gu_host[t * 2 * cols + cols + k]).to_f32();
                        acc += ref_w[r * cols + k] * (g / (1.0 + (-g).exp())) * u;
                    }
                    acc
                }).collect();
                let peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.03).max(2.0);
                let label = format!("IQ_SWIGLU->MM M={}", m);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &ref_f32, 0.01, tol)?;
                println!("  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]", label, max_err, tol, rel_l2);
            }
        }

        // (b) attn_gate_to_iq8 -> matmul, K=4096
        {
            let cols = 4096usize;
            let qkvg_stride = 8704usize;
            let gate_off = 4608usize;
            let (raw, ref_w) = make_synth_q8(rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, BlockKind::Q8_0)?;
            for &m in &cases_m {
                let m_pad = m.div_ceil(8) * 8;
                let groups = cols / 32;
                let attn_host: Vec<u16> = (0..m * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let qkvg_host: Vec<u16> = (0..m * qkvg_stride)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let attn_dev = DevBuf::from_slice(&attn_host)?;
                let qkvg_dev = DevBuf::from_slice(&qkvg_host)?;
                let xq = DevBuf::alloc(m_pad * cols)?;
                let sx = DevBuf::alloc(groups * m_pad * 4)?;
                let xsum = DevBuf::alloc(groups * m_pad * 8)?;
                let y_dev = DevBuf::alloc(m * rows * 2)?;
                unsafe {
                    glimmer_iq_attn_gate(attn_dev.ptr, qkvg_dev.ptr, xq.ptr, sx.as_mut_ptr(), xsum.ptr, m as i32, m_pad as i32, eng.stream.raw);
                    glimmer_iq_matmul(mat.data.ptr, rows as i32, cols as i32, mat.kind as i32, xq.ptr, sx.as_ptr(), xsum.ptr,
                        y_dev.ptr, rows as i32, m as i32, m_pad as i32, eng.stream.raw);
                }
                eng.stream.sync()?;
                let mut y_gpu = vec![0u16; m * rows];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
                let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let ref_f32: Vec<f32> = (0..m * rows).into_par_iter().map(|idx| {
                    let t = idx / rows; let r = idx % rows;
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        let a = f16::from_bits(attn_host[t * cols + k]).to_f32();
                        let z = f16::from_bits(qkvg_host[t * qkvg_stride + gate_off + k]).to_f32();
                        acc += ref_w[r * cols + k] * (a / (1.0 + (-z).exp()));
                    }
                    acc
                }).collect();
                let peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.03).max(2.0);
                let label = format!("IQ_ATTN_GATE->MM M={}", m);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &ref_f32, 0.01, tol)?;
                println!("  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]", label, max_err, tol, rel_l2);
            }
        }

        // (c) rmsnorm_only_to_iq8 -> matmul, K=6656
        {
            let cols = 6656usize;
            let (raw, ref_w) = make_synth_q8(rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, BlockKind::Q8_0)?;
            let norm_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
            let nw_dev = DevBuf::from_slice(&norm_w)?;
            for &m in &cases_m {
                let m_pad = m.div_ceil(8) * 8;
                let groups = cols / 32;
                let x_host: Vec<u16> = (0..m * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let x_dev = DevBuf::from_slice(&x_host)?;
                let xq = DevBuf::alloc(m_pad * cols)?;
                let sx = DevBuf::alloc(groups * m_pad * 4)?;
                let xsum = DevBuf::alloc(groups * m_pad * 8)?;
                let y_dev = DevBuf::alloc(m * rows * 2)?;
                unsafe {
                    glimmer_iq_rmsnorm_only(x_dev.ptr, nw_dev.as_ptr(), xq.ptr, sx.as_mut_ptr(), xsum.ptr, m as i32, cols as i32, m_pad as i32, 1e-5, eng.stream.raw);
                    glimmer_iq_matmul(mat.data.ptr, rows as i32, cols as i32, mat.kind as i32, xq.ptr, sx.as_ptr(), xsum.ptr,
                        y_dev.ptr, rows as i32, m as i32, m_pad as i32, eng.stream.raw);
                }
                eng.stream.sync()?;
                let mut y_gpu = vec![0u16; m * rows];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
                let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let ref_f32: Vec<f32> = (0..m * rows).into_par_iter().map(|idx| {
                    let t = idx / rows; let r = idx % rows;
                    let mut xf = vec![0.0f32; cols];
                    let mut ss = 0.0f32;
                    for k in 0..cols { xf[k] = f16::from_bits(x_host[t * cols + k]).to_f32(); ss += xf[k] * xf[k]; }
                    let inv = 1.0 / (ss / cols as f32 + 1e-5).sqrt();
                    let mut acc = 0.0f32;
                    for k in 0..cols { acc += ref_w[r * cols + k] * (xf[k] * inv * norm_w[k]); }
                    acc
                }).collect();
                let peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.03).max(2.0);
                let label = format!("IQ_RMSNORM_ONLY->MM M={}", m);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &ref_f32, 0.01, tol)?;
                println!("  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]", label, max_err, tol, rel_l2);
            }
        }

        // (d) post_norm_add_to_iq8 -> matmul, K=6656
        {
            let cols = 6656usize;
            let (raw, ref_w) = make_synth_q8(rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, BlockKind::Q8_0)?;
            let post_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 5) as f32 * 0.2).collect();
            let next_pre_w: Vec<f32> = (0..cols).map(|i| 0.4 + (i % 7) as f32 * 0.15).collect();
            let pw_dev = DevBuf::from_slice(&post_w)?;
            let npw_dev = DevBuf::from_slice(&next_pre_w)?;
            for &m in &cases_m {
                let m_pad = m.div_ceil(8) * 8;
                let groups = cols / 32;
                let delta_host: Vec<u16> = (0..m * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let res_host: Vec<u16> = (0..m * cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let delta_dev = DevBuf::from_slice(&delta_host)?;
                let res_dev = DevBuf::from_slice(&res_host)?;
                let xq = DevBuf::alloc(m_pad * cols)?;
                let sx = DevBuf::alloc(groups * m_pad * 4)?;
                let xsum = DevBuf::alloc(groups * m_pad * 8)?;
                let y_dev = DevBuf::alloc(m * rows * 2)?;
                unsafe {
                    glimmer_iq_post_norm_add(delta_dev.ptr, pw_dev.as_ptr(), npw_dev.as_ptr(), res_dev.ptr, std::ptr::null_mut(),
                        xq.ptr, sx.as_mut_ptr(), xsum.ptr, m as i32, m_pad as i32, 1e-8, 1e-5, 0, eng.stream.raw);
                    glimmer_iq_matmul(mat.data.ptr, rows as i32, cols as i32, mat.kind as i32, xq.ptr, sx.as_ptr(), xsum.ptr,
                        y_dev.ptr, rows as i32, m as i32, m_pad as i32, eng.stream.raw);
                }
                eng.stream.sync()?;
                let mut y_gpu = vec![0u16; m * rows];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
                let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let ref_f32: Vec<f32> = (0..m * rows).into_par_iter().map(|idx| {
                    let t = idx / rows; let r = idx % rows;
                    let mut nvec = vec![0.0f32; cols];
                    let mut ssd = 0.0f32;
                    for k in 0..cols {
                        let d = f16::from_bits(delta_host[t * cols + k]).to_f32();
                        ssd += d * d;
                    }
                    let inv_post = 1.0 / (ssd / cols as f32 + 1e-8).sqrt();
                    let mut ssr = 0.0f32;
                    for k in 0..cols {
                        let d = f16::from_bits(delta_host[t * cols + k]).to_f32();
                        let rv = f16::from_bits(res_host[t * cols + k]).to_f32();
                        nvec[k] = rv + d * inv_post * post_w[k];
                        ssr += nvec[k] * nvec[k];
                    }
                    let inv_pre = 1.0 / (ssr / cols as f32 + 1e-5).sqrt();
                    let mut acc = 0.0f32;
                    for k in 0..cols { acc += ref_w[r * cols + k] * (nvec[k] * inv_pre * next_pre_w[k]); }
                    acc
                }).collect();
                let peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.03).max(2.0);
                let label = format!("IQ_POST_NORM_ADD->MM M={}", m);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &ref_f32, 0.01, tol)?;
                println!("  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]", label, max_err, tol, rel_l2);
            }
        }
    }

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

    // 4. Test Runtime LoRA F16 Epilogue Kernels (sliced write into fused qkvg/ffn_gu layout!)
    {
        let k_in = 6656usize;
        let y_stride = 8704usize;
        let out_offset = 4352usize; // attn_v slice inside qkvg!
        let n_slice = 256usize;
        let eff_scale = 0.75f32;
        for &rank in &[1usize, 16, 32] {
            let a_host: Vec<u16> = (0..rank * k_in)
                .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
                .collect();
            let b_host: Vec<u16> = (0..n_slice * rank)
                .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
                .collect();
            let a_dev = DevBuf::from_slice(&a_host)?;
            let b_dev = DevBuf::from_slice(&b_host)?;
            for &m in &[1usize, 6, 16, 64] {
                let x_host: Vec<u16> = (0..m * k_in)
                    .map(|_| f16::from_f32(((next_u32() % 1000) as f32 / 1000.0) - 0.5).to_bits())
                    .collect();
                let y_init: Vec<u16> = (0..m * y_stride)
                    .map(|_| f16::from_f32(((next_u32() % 500) as f32 / 500.0) - 0.5).to_bits())
                    .collect();
                let x_dev = DevBuf::from_slice(&x_host)?;
                let h_dev = DevBuf::alloc(m * rank * 4)?;
                let y_dev = DevBuf::from_slice(&y_init)?;
                unsafe {
                    glimmer_lora_a_proj(a_dev.ptr, x_dev.ptr, h_dev.as_mut_ptr(), m as i32, rank as i32, k_in as i32, stream.raw);
                    glimmer_lora_b_add(
                        b_dev.ptr,
                        h_dev.as_ptr(),
                        y_dev.ptr,
                        m as i32,
                        n_slice as i32,
                        rank as i32,
                        y_stride as i32,
                        out_offset as i32,
                        eff_scale,
                        stream.raw,
                    );
                }
                stream.sync()?;
                let mut y_gpu = vec![0u16; m * y_stride];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

                let mut got_slice = Vec::with_capacity(m * n_slice);
                let mut ref_slice = Vec::with_capacity(m * n_slice);
                for t in 0..m {
                    // Verify untargeted columns of y_stride are bit-exact untouched!
                    for c in 0..y_stride {
                        if c < out_offset || c >= out_offset + n_slice {
                            ensure!(
                                y_gpu[t * y_stride + c] == y_init[t * y_stride + c],
                                "LoRA kernel corrupted out-of-slice column {} (out_offset={}, n_slice={})",
                                c, out_offset, n_slice
                            );
                        }
                    }
                    let mut h_ref = vec![0.0f32; rank];
                    for r in 0..rank {
                        let mut acc = 0.0f32;
                        for k in 0..k_in {
                            acc += f16::from_bits(a_host[r * k_in + k]).to_f32()
                                * f16::from_bits(x_host[t * k_in + k]).to_f32();
                        }
                        h_ref[r] = acc;
                    }
                    for n in 0..n_slice {
                        let mut dot = 0.0f32;
                        for r in 0..rank {
                            dot += f16::from_bits(b_host[n * rank + r]).to_f32() * h_ref[r];
                        }
                        let base = f16::from_bits(y_init[t * y_stride + out_offset + n]).to_f32();
                        ref_slice.push(base + eff_scale * dot);
                        got_slice.push(f16::from_bits(y_gpu[t * y_stride + out_offset + n]).to_f32());
                    }
                }
                let label = format!("LORA (r={}, M={})", rank, m);
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got_slice, &ref_slice, 0.005, 0.05)?;
                if m == 1 || m == 64 {
                    println!("  {} max_err={:.4} rel_l2={:.5} [PASS]", label, max_err, rel_l2);
                }
            }
        }
    }

    Ok(())
}
