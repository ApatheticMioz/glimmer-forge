//! MixedIq GEMM parity (1E-1F): IQ quant/matmul, embd rmsnorm, fused activation kernels.
use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend};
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
            for &m in &[1usize, 2, 3, 4] {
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
                // Expected Q4_K error: the GPU quantizes activations to signed
                // IQ8 per 32-element group (sx = amax / 127) and rounds the
                // output to f16; the reference uses exact f32 products. The
                // synthetic Q4_K weights have RMS ~12, so IQ8 activation
                // quantization alone gives rel_l2 ~0.002-0.010 depending on the
                // random fixture draw. The 0.008 bound therefore depends on a
                // frozen IQ fixture stream (selftest::SEED_IQ); do not widen it
                // or share RNG state with other sections.
                let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.008, max_abs_tol)?;
                println!(
                    "  {} M={}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]",
                    label, m, max_err, max_abs_tol, rel_l2
                );
            }
        }

        // Slice 2.4a: GPU parity for every IS_FULL_K32 kind at
        // M = 2, 3, 4 (legacy GEMV only; M >= 5 runs on IQ-QE and is
        // covered by the IQ_QE section below). Rows = 64 (n_tiles = 4)
        // exercises gemv_iq_full_k32 TOK_MAX = 1..4.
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
            for &m in &[2usize, 3, 4] {
                check_full_k32(kind, rows, m)?;
            }
        }

        // IQ_QE: glimmer_iq_qe_quant_half + glimmer_iq_qe_matmul for
        // EVERY BlockKind present in the loaded MixedIq model. The first
        // loaded matrix of each kind supplies the real `cols` (rows are
        // reduced to 64, or 32 for cols > 8192, so the fp16-dequant CPU
        // reference stays under the <3 s budget); kinds absent from a
        // Q4Tc / non-ISTA backend fall back to the same synthetic shape
        // used before (cols = 6656). All 13 kinds are therefore always
        // exercised: IQ3_XXS, IQ3_S, IQ2_S, Q3_K, IQ2_XS, IQ4_XS,
        // Q2_K, IQ2_XXS, IQ1_S, IQ1_M, Q2_0, Q8_0, Q4_K.
        // M in [8, 16, 24, 32, 64, 128] covers warpsplit TN = 1, 2, 3, 4
        // (M = 8, 16, 24, 32) and the persistent 128x64 / 128x128 paths
        // (M = 64, 128); the 256x64 probes below cover the remaining
        // persistent shape. Q8_0 / Q4_K small-row shapes use split-K for
        // M = 2..64; Q4_K M = 128 falls back to the warpsplit mb loop, so
        // both paths are exercised.
        // Quantisation mirrors the production scratch layout:
        // `qe_xq_dev` is the `act_xq` layout (one int8 per element,
        // m_pad * K bytes), `qe_xs8_dev` is the `iq_xsum16` layout
        // ((K / 256) groups x m_pad x 8 short4 = 64 B per (group, token)),
        // and `qe_sx_dev` is slab 0 of `act_scales` (one f32 per token).
        // Unlike the old IQ3-only test, xs8 is always written: IQ3
        // kernels ignore it, Q2_K / IQ1_S / IQ1_M / Q4_K require it.
        let mut exemplars: Vec<(BlockKind, usize, usize, &'static str)> = Vec::new();
        let push_ex = |exemplars: &mut Vec<(BlockKind, usize, usize, &'static str)>, mat: &MixedMatrix, role: &'static str| {
            if !exemplars.iter().any(|e| e.0 == mat.kind) {
                exemplars.push((mat.kind, mat.rows, mat.cols, role));
            }
        };
        if let ModelBackend::MixedIq(w) = &eng.backend {
            for layer in &w.layers {
                push_ex(&mut exemplars, &layer.attn_q, "attn_q");
                push_ex(&mut exemplars, &layer.attn_k, "attn_k");
                push_ex(&mut exemplars, &layer.attn_v, "attn_v");
                push_ex(&mut exemplars, &layer.attn_gate, "attn_gate");
                push_ex(&mut exemplars, &layer.wo, "wo");
                push_ex(&mut exemplars, &layer.ffn_gate, "ffn_gate");
                push_ex(&mut exemplars, &layer.ffn_up, "ffn_up");
                push_ex(&mut exemplars, &layer.ffn_down, "ffn_down");
            }
            push_ex(&mut exemplars, &w.output, "output");
        }
        for &kind in &BlockKind::ALL {
            if !exemplars.iter().any(|e| e.0 == kind) {
                exemplars.push((kind, 256, 6656, "synthetic fallback"));
            }
        }
        println!(
            "  IQ_QE exemplars: {}",
            exemplars
                .iter()
                .map(|(k, r, c, role)| format!("{} {}x{} ({})", k.name(), r, c, role))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let max_test_cols = exemplars.iter().map(|e| e.2).max().unwrap_or(6656);
        let qe_xq_dev = DevBuf::alloc(max_m_pad * max_test_cols)?;
        let qe_xs8_dev = DevBuf::alloc((max_test_cols / 256) * max_m_pad * 64)?;
        let qe_sx_dev = DevBuf::alloc(max_m_pad * 4)?;
        // One synthetic matrix is generated per kind and reused across
        // all M values (only the activation is regenerated).
        let check_qe = |mat: &MixedMatrix, ref_w: &[f32], m: usize, y_stride: usize,
                        rng: &mut dyn FnMut() -> u32| -> Result<()> {
            let rows_qe = mat.rows;
            let cols_qe = mat.cols;
            let m_pad_qe = m.div_ceil(8) * 8;
            let x_host_qe: Vec<u16> = (0..m * cols_qe)
                .map(|_| f16::from_f32(((rng() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            // Pre-convert once: the inner dot loop then reuses f32
            // values instead of converting f16 per (row, k) pair.
            let x_f32_qe: Vec<f32> = x_host_qe.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let x_dev_qe = DevBuf::from_slice(&x_host_qe)?;
            let y_dev_qe = DevBuf::alloc(m * y_stride * 2)?;
            if y_stride > rows_qe {
                y_dev_qe.copy_from_host(&vec![0xA5u8; m * y_stride * 2])?;
            }
            unsafe {
                glimmer_iq_qe_quant_half(
                    x_dev_qe.ptr,
                    qe_xq_dev.ptr,
                    qe_xs8_dev.ptr,
                    qe_sx_dev.as_mut_ptr(),
                    m as i32,
                    cols_qe as i32,
                    m_pad_qe as i32,
                    stream.raw,
                );
                glimmer_iq_qe_matmul(
                    mat.data.ptr,
                    mat.kind as i32,
                    qe_xq_dev.ptr,
                    qe_xs8_dev.ptr,
                    qe_sx_dev.as_ptr(),
                    y_dev_qe.ptr,
                    rows_qe as i32,
                    cols_qe as i32,
                    m as i32,
                    m_pad_qe as i32,
                    y_stride as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu_qe = vec![0u16; m * y_stride];
            y_dev_qe.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu_qe))?;
            if y_stride > rows_qe {
                let y_bytes_qe = bytemuck::cast_slice::<u16, u8>(&y_gpu_qe);
                for t in 0..m {
                    let pad_start = t * y_stride * 2 + rows_qe * 2;
                    let pad_end = (t + 1) * y_stride * 2;
                    ensure!(
                        y_bytes_qe[pad_start..pad_end].iter().all(|&b| b == 0xA5),
                        "IQ_QE M={} y_stride={}: padding byte in columns {}..{} row {} overwritten (not 0xA5)",
                        m, y_stride, rows_qe, y_stride, t
                    );
                }
            }
            let got_qe: Vec<f32> = (0..m * rows_qe)
                .map(|idx| f16::from_bits(y_gpu_qe[(idx / rows_qe) * y_stride + (idx % rows_qe)]).to_f32())
                .collect();
            let ref_qe: Vec<f32> = (0..m * rows_qe)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows_qe;
                    let r = idx % rows_qe;
                    let mut acc = 0.0f32;
                    for k in 0..cols_qe {
                        acc += ref_w[r * cols_qe + k] * x_f32_qe[t * cols_qe + k];
                    }
                    acc
                })
                .collect();
            let label_qe = format!("IQ_QE_MATMUL_{} M={} rows={} cols={} y_stride={}", mat.kind.name(), m, rows_qe, cols_qe, y_stride);
            let peak_qe = ref_qe.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol_qe = (peak_qe * 0.025).max(1.5);
            let (max_err_qe, rel_qe) = check_finite_and_acc(&label_qe, &got_qe, &ref_qe, 0.02, tol_qe)?;
            let (dot, ng, nr) = got_qe
                .iter()
                .zip(&ref_qe)
                .fold((0.0f64, 0.0f64, 0.0f64), |(d, g, r), (&a, &b)| {
                    (d + a as f64 * b as f64, g + a as f64 * a as f64, r + b as f64 * b as f64)
                });
            let cos_qe = dot / (ng.sqrt() * nr.sqrt()).max(1e-12);
            ensure!(cos_qe >= 0.999, "{} failed cosine check: {:.6} < 0.999 (max_err={:.4})", label_qe, cos_qe, max_err_qe);
            println!(
                "  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} cos={:.6} [PASS]",
                label_qe, max_err_qe, tol_qe, rel_qe, cos_qe
            );
            Ok(())
        };
        for (kind, _real_rows, real_cols, _role) in &exemplars {
            let rows_qe = if *real_cols > 8192 { 32 } else { 64 };
            let (raw_qe, ref_w_qe) = make_iq_synth(*kind, rows_qe, *real_cols, next_u32)?;
            let mat_qe = MixedMatrix::from_raw(&raw_qe, rows_qe, *real_cols, *kind)?;
            for &m in &[8usize, 16, 24, 32, 64, 128] {
                // Sentinel y_stride on one warpsplit (M = 16) and one
                // persistent (M = 64) shape for every kind.
                let y_stride = if m == 16 || m == 64 { rows_qe + 64 } else { rows_qe };
                check_qe(&mat_qe, &ref_w_qe, m, y_stride, next_u32)?;
            }
        }
        // Persistent IQ4_XS / IQ2_XXS M=48 and M=64 (total_nt 6 and 8):
        // both route to the ticket-claimed persistent kernel in
        // iq_qe_other.cuh (RM4 declines M > 32). M=64 also appears in
        // the exemplar loop above; this dedicated 64x512 shape pins
        // both Ms for exactly these two kinds.
        for &kind in &[BlockKind::Iq4Xs, BlockKind::Iq2Xxs] {
            let (raw, ref_w) = make_iq_synth(kind, 64, 512, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, 64, 512, kind)?;
            for &m in &[48usize, 64] {
                check_qe(&mat, &ref_w, m, 64, next_u32)?;
            }
        }
        // Persistent 256x64 probes: IQ3 dispatch selects it when
        // rows % 256 == 0; the other / split dispatches require
        // rows % 256 == 0 and rows > 8704 (8960 is the smallest such).
        for &kind in &[BlockKind::Iq3Xxs, BlockKind::Iq3S] {
            let (raw, ref_w) = make_iq_synth(kind, 256, 256, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, 256, 256, kind)?;
            check_qe(&mat, &ref_w, 64, 256, next_u32)?;
        }
        for &kind in &[BlockKind::Iq4Xs, BlockKind::Iq2S] {
            let (raw, ref_w) = make_iq_synth(kind, 8960, 256, next_u32)?;
            let mat = MixedMatrix::from_raw(&raw, 8960, 256, kind)?;
            check_qe(&mat, &ref_w, 64, 8960, next_u32)?;
        }
        // k_q > 1 persistent tail-split probes on real production shapes:
        // (4096x6656, M=64 -> 256x64) and (6656x19968, M=72 -> 128x128).
        // Samples rows 0 & 127 per 128-row unit across all M tokens using the
        // same check_finite_and_acc tolerance as check_qe.
        for &kind in &[BlockKind::Iq3Xxs, BlockKind::Iq3S, BlockKind::Iq2S, BlockKind::Q3K, BlockKind::Iq2Xs] {
            for &(ks_rows, ks_cols, ks_m) in &[(4096usize, 6656usize, 64usize), (6656usize, 19968usize, 72usize)] {
                let (bs, bb) = kind.block_size_and_bytes();
                let row_bytes = (ks_cols / bs) * bb;
                let mut raw_seed = vec![0u8; 128 * row_bytes];
                for r in 0..128usize {
                    let (one_raw, _) = make_iq_synth(kind, 1, ks_cols, next_u32)?;
                    raw_seed[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&one_raw);
                }
                let mut raw_full = vec![0u8; ks_rows * row_bytes];
                for (r, dst) in raw_full.chunks_mut(row_bytes).enumerate() {
                    let src_r = r % 128;
                    dst.copy_from_slice(&raw_seed[src_r * row_bytes..(src_r + 1) * row_bytes]);
                }
                let mat = MixedMatrix::from_raw(&raw_full, ks_rows, ks_cols, kind)?;
                let m_pad = ks_m.div_ceil(8) * 8;
                let x_host: Vec<u16> = (0..ks_m * ks_cols)
                    .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                    .collect();
                let x_f32: Vec<f32> = x_host.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let x_dev = DevBuf::from_slice(&x_host)?;
                let y_dev = DevBuf::alloc(ks_m * ks_rows * 2)?;
                unsafe {
                    glimmer_iq_qe_quant_half(x_dev.ptr, qe_xq_dev.ptr, qe_xs8_dev.ptr, qe_sx_dev.as_mut_ptr(),
                        ks_m as i32, ks_cols as i32, m_pad as i32, stream.raw);
                    glimmer_iq_qe_matmul(mat.data.ptr, kind as i32, qe_xq_dev.ptr, qe_xs8_dev.ptr, qe_sx_dev.as_ptr(),
                        y_dev.ptr, ks_rows as i32, ks_cols as i32, ks_m as i32, m_pad as i32, ks_rows as i32, stream.raw);
                }
                stream.sync()?;
                let mut y_gpu = vec![0u16; ks_m * ks_rows];
                y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
                let mut ref_row0 = vec![0.0f32; ks_cols];
                let mut ref_row127 = vec![0.0f32; ks_cols];
                dequantize_row_ref(kind, &raw_seed[0..row_bytes], &mut ref_row0)?;
                dequantize_row_ref(kind, &raw_seed[127 * row_bytes..128 * row_bytes], &mut ref_row127)?;
                let n_units_r = ks_rows / 128;
                let mut got_s = Vec::with_capacity(ks_m * n_units_r * 2);
                let mut ref_s = Vec::with_capacity(ks_m * n_units_r * 2);
                for t in 0..ks_m {
                    let xt = &x_f32[t * ks_cols..(t + 1) * ks_cols];
                    let r0_ref: f32 = ref_row0.iter().zip(xt).map(|(&w, &x)| w * x).sum();
                    let r127_ref: f32 = ref_row127.iter().zip(xt).map(|(&w, &x)| w * x).sum();
                    for u in 0..n_units_r {
                        got_s.push(f16::from_bits(y_gpu[t * ks_rows + u * 128]).to_f32());
                        ref_s.push(r0_ref);
                        got_s.push(f16::from_bits(y_gpu[t * ks_rows + u * 128 + 127]).to_f32());
                        ref_s.push(r127_ref);
                    }
                }
                let peak = ref_s.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.025).max(1.5);
                let label = format!("IQ_QE_KSPLIT_{} ({}x{}, M={})", kind.name(), ks_rows, ks_cols, ks_m);
                let (max_err, rel) = check_finite_and_acc(&label, &got_s, &ref_s, 0.02, tol)?;
                println!("  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} [PASS]", label, max_err, tol, rel);
            }
        }
        // Dedicated Q8_0 KV-pair parity: a real attn_k / attn_v pair
        // (Q8_0, cols = n_embd; rows reduced to 64 for the CPU
        // reference). M = 8 and 64 take the direct kernel; M = 16
        // and 32 take the split-K path (M in 9..=48).
        let mut kv_cols = 6656usize;
        if let ModelBackend::MixedIq(w) = &eng.backend {
            if let Some(layer) = w.layers.first() {
                if layer.attn_k.kind == BlockKind::Q8_0 && layer.attn_v.kind == BlockKind::Q8_0 {
                    kv_cols = layer.attn_k.cols;
                }
            }
        }
        let kv_rows = 64usize;
        let (raw_k, ref_w_k) = make_iq_synth(BlockKind::Q8_0, kv_rows, kv_cols, next_u32)?;
        let (raw_v, ref_w_v) = make_iq_synth(BlockKind::Q8_0, kv_rows, kv_cols, next_u32)?;
        let mat_k = MixedMatrix::from_raw(&raw_k, kv_rows, kv_cols, BlockKind::Q8_0)?;
        let mat_v = MixedMatrix::from_raw(&raw_v, kv_rows, kv_cols, BlockKind::Q8_0)?;
        for &m in &[8usize, 16, 32, 64] {
            let m_pad = m.div_ceil(8) * 8;
            let x_host: Vec<u16> = (0..m * kv_cols)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let x_f32: Vec<f32> = x_host.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let x_dev = DevBuf::from_slice(&x_host)?;
            let yk_dev = DevBuf::alloc(m * kv_rows * 2)?;
            let yv_dev = DevBuf::alloc(m * kv_rows * 2)?;
            unsafe {
                glimmer_iq_qe_quant_half(
                    x_dev.ptr,
                    qe_xq_dev.ptr,
                    qe_xs8_dev.ptr,
                    qe_sx_dev.as_mut_ptr(),
                    m as i32,
                    kv_cols as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_iq_qe_q8_kv_pair_mma(
                    mat_k.data.ptr,
                    mat_v.data.ptr,
                    qe_xq_dev.ptr,
                    qe_sx_dev.as_ptr(),
                    yk_dev.ptr,
                    yv_dev.ptr,
                    kv_rows as i32,
                    kv_cols as i32,
                    m as i32,
                    m_pad as i32,
                    kv_rows as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut yk_gpu = vec![0u16; m * kv_rows];
            let mut yv_gpu = vec![0u16; m * kv_rows];
            yk_dev.copy_to_host(bytemuck::cast_slice_mut(&mut yk_gpu))?;
            yv_dev.copy_to_host(bytemuck::cast_slice_mut(&mut yv_gpu))?;
            for (name, y_gpu, ref_w) in [
                ("K", &yk_gpu, &ref_w_k),
                ("V", &yv_gpu, &ref_w_v),
            ] {
                let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let ref_v: Vec<f32> = (0..m * kv_rows)
                    .into_par_iter()
                    .map(|idx| {
                        let t = idx / kv_rows;
                        let r = idx % kv_rows;
                        let mut acc = 0.0f32;
                        for k in 0..kv_cols {
                            acc += ref_w[r * kv_cols + k] * x_f32[t * kv_cols + k];
                        }
                        acc
                    })
                    .collect();
                let label = format!("IQ_QE_Q8_KV_PAIR_{} M={} kv_rows={} cols={}", name, m, kv_rows, kv_cols);
                let peak = ref_v.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let tol = (peak * 0.025).max(1.5);
                let (max_err, rel) = check_finite_and_acc(&label, &got, &ref_v, 0.02, tol)?;
                let (dot, ng, nr) = got
                    .iter()
                    .zip(&ref_v)
                    .fold((0.0f64, 0.0f64, 0.0f64), |(d, g, r), (&a, &b)| {
                        (d + a as f64 * b as f64, g + a as f64 * a as f64, r + b as f64 * b as f64)
                    });
                let cos = dot / (ng.sqrt() * nr.sqrt()).max(1e-12);
                ensure!(cos >= 0.999, "{} failed cosine check: {:.6} < 0.999 (max_err={:.4})", label, cos, max_err);
                println!(
                    "  {}: max_err={:.4} (tol={:.4}) rel_l2={:.5} cos={:.6} [PASS]",
                    label, max_err, tol, rel, cos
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
        // Legacy GEMV only (M = 1..4); M >= 5 fused-activation parity
        // runs through the IQ-QE producers, not glimmer_iq_matmul.
        let cases_m = [1usize, 2, 3, 4];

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

