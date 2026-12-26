//! MixedIq GEMM parity (1E-1F): IQ quant/matmul, embd rmsnorm, fused activation kernels.
use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::iq::{dequantize_row_ref, BlockKind, MappedPinnedBuf, MixedMatrix};
use anyhow::{ensure, Result};
use half::{bf16, f16};
use rayon::prelude::*;

pub(crate) fn run_iq_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let stream = &eng.stream;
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

        // Slice 2.4a: GPU parity for every IS_FULL_K32 kind at
        // M = 2, 3, 4, 8, 16, 32, 64. Narrow (rows = 64, n_tiles = 4)
        // exercises gemv_iq_full_k32 TOK_MAX = 1..4, iq_4ws_full_mma
        // TN = 1, 2, 4 (split-M at M = 64); wide (rows = 10560,
        // n_tiles = 660 >= 656) additionally exercises iq_1wt_ldg_mma
        // TN = 1, 2 and iq_chunk_full_mma at M = 32, 64.
        let mut check_full_k32 = |kind: BlockKind, rows: usize, m: usize| -> Result<()> {
            let m_pad = m.div_ceil(8) * 8;
            let (raw, ref_w) = make_iq_synth(kind, rows, cols, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, rows, cols, kind)?;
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
            let label = format!("IQ_FULL_K32_MATMUL_{} M={} rows={}", kind.name(), m, rows);
            let ref_peak = ref_f32.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_abs_tol = (ref_peak * 0.025).max(1.5);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.008, max_abs_tol)?;
            println!(
                "  {} M={} rows={}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]",
                label, m, rows, max_err, max_abs_tol, rel_l2
            );
            Ok(())
        };
        const FULL_K32_KINDS: [BlockKind; 10] = [
            BlockKind::Q2_0, BlockKind::Iq2Xxs, BlockKind::Iq3Xxs, BlockKind::Iq3S,
            BlockKind::Iq2S, BlockKind::Q2K, BlockKind::Q3K, BlockKind::Iq2Xs,
            BlockKind::Iq1S, BlockKind::Iq1M,
        ];
        for &kind in &FULL_K32_KINDS {
            for &m in &[2usize, 3, 4, 8, 16, 32, 64] {
                check_full_k32(kind, rows, m)?;
            }
        }
        for &kind in &FULL_K32_KINDS {
            for &m in &[8usize, 16, 32, 64] {
                check_full_k32(kind, 10560, m)?;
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

    Ok(())
}

