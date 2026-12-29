//! GPU parity for the fused `glimmer_dflash_conv_side0_to_q4kqe[_h]`
//! kernels against an exact FP32 CPU reference mirroring
//! `df_eval_conv_side0_group` + `warp_quant_store_group_q4kqe`.
//! Valid `xq` bytes are checked to `±1` with at most 0.1% differing
//! (the `127.0f / amax` division is lowered by `nvcc --use_fast_math`
//! to `div.approx.ftz.f32`, whose 1-ULP error flips values on a `.5`
//! rounding tie), valid `sx` to `1e-5` relative, and valid `xs32`
//! exactly against the sum of the GPU's own `xq` bytes; tail bytes
//! (`t in M..m_pad`) remain bit-exact sentinel checks.
//!
//! The unfused `glimmer_dflash_conv_side1_add[_h]` +
//! `glimmer_quant_half_to_q4kqe` sequence is deliberately *not* the
//! reference: `conv_side1_add` rounds its FP32 result to `__half`
//! (`__floats2half2_rn`) before `quant_half_to_q4kqe` takes the global
//! amax and quantizes, while the fused kernel quantizes the FP32
//! `df_eval_conv_side0_group` result directly. That FP16 round-trip
//! (and the amax it shifts) legitimately flips `±1` `__float2int_rn`
//! ties and the low bits of `sx`, so GPU-vs-GPU parity fails spuriously
//! (e.g. `xq` byte 65 at M=1) even though the fused kernel is exact.
//! Also covers the Q4K_QE GEMM (`glimmer_q4kqe_matmul`) against a CPU
//! dequant reference.

use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::iq::{dequantize_row_ref, BlockKind};
use crate::weights::pack_q4k_qe_stacked;
use anyhow::{ensure, Result};
use half::f16;

const N_EMBD: usize = 6656;
const NGRP: usize = 416;

fn fetch_bytes(dev: &DevBuf, nbytes: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; nbytes];
    dev.copy_to_host(&mut out)?;
    Ok(out)
}

/// QE-family `xq` size: `n_groups * 256` bytes for M == 1 (uint2 per
/// group), otherwise `n_groups * (m_pad / 8) * 2048` bytes (uint4 tile).
fn xq_bytes_for(m: usize, m_pad: usize, n_groups: usize) -> usize {
    if m == 1 {
        n_groups * 256
    } else {
        n_groups * (m_pad / 8) * 2048
    }
}

/// `xs32` size: int16 sub-block sums, `[n_groups][m_pad][8]`.
fn xs32_bytes_for(m_pad: usize, n_groups: usize) -> usize {
    n_groups * m_pad * 8 * 2
}
/// Exact FP32 mirror of `df_eval_conv_side0_group` (`cuda/dflash/conv.cu`):
/// `(base[k] + dyn[k >> 4]) * h[k]`, plus the previous-token term
/// `(base[N_EMBD + k] + dyn[NGRP + (k >> 4)]) * h_prev[k]` as a single-
/// rounding `fmaf` when `blk_pos >= 1`. No FP16 round-trip: the fused
/// kernel quantizes these FP32 values directly.
fn conv_side0_eval(
    h: &[f32],
    dyn_vals: &[f32],
    base: &[f32],
    t: usize,
    g: usize,
    kc: usize,
    c: usize,
    block_len: usize,
) -> [f32; 8] {
    const DF_CONV_DYN: usize = 1664;
    let k0 = g * 256 + kc * 32 + c * 4;
    let k1 = k0 + 16;
    let cg0 = k0 >> 4;
    let cg1 = k1 >> 4;
    let d0 = t * DF_CONV_DYN;
    let mut v = [0.0f32; 8];
    for j in 0..4 {
        v[j] = (base[k0 + j] + dyn_vals[d0 + cg0]) * h[t * N_EMBD + k0 + j];
        v[4 + j] = (base[k1 + j] + dyn_vals[d0 + cg1]) * h[t * N_EMBD + k1 + j];
    }
    if t % block_len >= 1 {
        for j in 0..4 {
            v[j] = (base[N_EMBD + k0 + j] + dyn_vals[d0 + NGRP + cg0])
                .mul_add(h[(t - 1) * N_EMBD + k0 + j], v[j]);
            v[4 + j] = (base[N_EMBD + k1 + j] + dyn_vals[d0 + NGRP + cg1])
                .mul_add(h[(t - 1) * N_EMBD + k1 + j], v[4 + j]);
        }
    }
    v
}

/// `clamp_s8(__float2int_rn(v * inv))`: round-to-nearest-even, then
/// clamp to `[-127, 127]`.
fn q4kqe_quantize(v: f32, inv: f32) -> i32 {
    ((v * inv).round_ties_even() as i32).clamp(-127, 127)
}

fn pack_q8(q: &[i32; 8]) -> [u8; 8] {
    std::array::from_fn(|i| q[i] as u8)
}

/// Exact FP32 CPU reference for `dflash_conv_side0_to_q4kqe_kernel`:
/// global amax over all FP32 `conv_side0_eval` values per token,
/// `sx = amax * (1/127)`, `inv = 127 / amax`, then
/// `warp_quant_store_group_q4kqe` packing. `dyn_vals` are taken as
/// stored on device (FP16-rounded when `dyn_is_half`), and `h` as the
/// stored FP16 values widened exactly to FP32. Expected buffers start
/// from the same `0xA5` sentinel the device buffers use, so a missing
/// tail zeroing for `M >= 2` (`zero_tail_token_q4kqe`, launched as
/// blocks `M..m_pad`) fails; for `M == 1` the wrapper launches a
/// single block, so `xs32`/`sx` tail entries are untouched in the
/// kernel too and the sentinel is preserved here.
fn cpu_conv_side0_to_q4kqe_ref(
    h_host: &[u16],
    dyn_host: &[f32],
    base_host: &[f32],
    m: usize,
    m_pad: usize,
    dyn_is_half: bool,
    block_len: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let n_groups = N_EMBD / 256;
    let mut xq = vec![0xA5u8; xq_bytes_for(m, m_pad, n_groups)];
    let mut xs32 = vec![0xA5u8; xs32_bytes_for(m_pad, n_groups)];
    let mut sx = vec![f32::from_bits(0xA5A5_A5A5); m_pad];
    let dyn_vals: Vec<f32> = if dyn_is_half {
        dyn_host.iter().map(|&v| f16::from_f32(v).to_f32()).collect()
    } else {
        dyn_host.to_vec()
    };
    let h: Vec<f32> = h_host.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    for t in 0..m {
        let mut vals = Vec::with_capacity(n_groups * 32);
        for g in 0..n_groups {
            for kc in 0..8 {
                for c in 0..4 {
                    vals.push(conv_side0_eval(&h, &dyn_vals, base_host, t, g, kc, c, block_len));
                }
            }
        }
        let amax = vals
            .iter()
            .flat_map(|v| v.iter())
            .map(|&x| x.abs())
            .fold(0.0f32, f32::max);
        *sx.get_mut(t).expect("t < m <= m_pad") = amax * (1.0f32 / 127.0f32);
        let inv = if amax > 0.0 { 127.0f32 / amax } else { 0.0f32 };
        let qs: Vec<[i32; 8]> = vals
            .iter()
            .map(|v| std::array::from_fn(|i| q4kqe_quantize(v[i], inv)))
            .collect();
        let qs_at = |g: usize, kc: usize, c: usize| &qs[(g * 8 + kc) * 4 + c];
        if m == 1 {
            for g in 0..n_groups {
                for kc in 0..8 {
                    for c in 0..4 {
                        let off = (g * 32 + c * 8 + kc) * 8;
                        xq[off..off + 8].copy_from_slice(&pack_q8(qs_at(g, kc, c)));
                    }
                }
            }
        } else {
            let total_nt = m_pad >> 3;
            let nt = t >> 3;
            let r = t & 7;
            for g in 0..n_groups {
                for kc in (0..8).step_by(2) {
                    for c in 0..4 {
                        let off = (((g * total_nt + nt) * 4 + (kc >> 1)) * 32 + ((r << 2) | c)) * 16;
                        xq[off..off + 8].copy_from_slice(&pack_q8(qs_at(g, kc, c)));
                        xq[off + 8..off + 16].copy_from_slice(&pack_q8(qs_at(g, kc + 1, c)));
                    }
                }
            }
        }
        for g in 0..n_groups {
            for kc in 0..8 {
                let mut sum: i32 = 0;
                for c in 0..4 {
                    sum += qs_at(g, kc, c).iter().sum::<i32>();
                }
                let off = ((g * m_pad + t) * 8 + kc) * 2;
                xs32[off..off + 2].copy_from_slice(&(sum as i16).to_le_bytes());
            }
        }
    }
    if m >= 2 {
        let total_nt = m_pad >> 3;
        for t in m..m_pad {
            sx[t] = 0.0;
            let nt = t >> 3;
            let r = t & 7;
            for g in 0..n_groups {
                xs32[(g * m_pad + t) * 16..(g * m_pad + t) * 16 + 16].fill(0);
                for k4 in 0..4 {
                    for c in 0..4 {
                        let off = (((g * total_nt + nt) * 4 + k4) * 32 + ((r << 2) | c)) * 16;
                        xq[off..off + 16].fill(0);
                    }
                }
            }
        }
    }
    (xq, xs32, sx)
}

/// Physical byte offset of logical `xq` element `(t, g, kc, c, i)`,
/// mirroring the packing in `cpu_conv_side0_to_q4kqe_ref`: `M == 1`
/// uses the `uint2` layout `[g][c][kc][i]`, `M >= 2` the `uint4`
/// layout `[g][nt][k4][mma_lane][kc & 1][i]`.
fn xq_byte_offset(m: usize, m_pad: usize, t: usize, g: usize, kc: usize, c: usize, i: usize) -> usize {
    if m == 1 {
        debug_assert_eq!(t, 0);
        (g * 32 + c * 8 + kc) * 8 + i
    } else {
        let chunk = (((g * (m_pad >> 3) + (t >> 3)) * 4 + (kc >> 1)) * 32 + ((t & 7) << 2 | c)) * 16;
        chunk + (kc & 1) * 8 + i
    }
}

fn run_one_conv_case(eng: &GlimmerEngine, m: usize, dyn_is_half: bool, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    const BLOCK_LEN: usize = 16;
    let stream = &eng.stream;
    let m_pad = m.div_ceil(8) * 8;
    let n_groups = N_EMBD / 256;
    let h_host: Vec<u16> = (0..m * N_EMBD)
        .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
        .collect();
    let dyn_host: Vec<f32> = (0..m * 1664)
        .map(|_| (((next_u32() % 2000) as f32 / 1000.0) - 1.0) * 0.05)
        .collect();
    let base_host: Vec<f32> = (0..4 * N_EMBD)
        .map(|_| (((next_u32() % 2000) as f32 / 1000.0) - 1.0) * 0.05)
        .collect();
    let h_dev = DevBuf::from_slice(&h_host)?;
    let base_dev = DevBuf::from_slice(&base_host)?;
    let dyn_dev = if dyn_is_half {
        let dyn_h: Vec<u16> = dyn_host.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        DevBuf::from_slice(&dyn_h)?
    } else {
        DevBuf::from_slice(&dyn_host)?
    };
    let xq_bytes = xq_bytes_for(m, m_pad, n_groups);
    let xs32_bytes = xs32_bytes_for(m_pad, n_groups);
    // `_want_xs32` is intentionally not compared directly: valid `xs32`
    // is checked exactly against the sum of the GPU's own `xq` bytes
    // (see below), which tolerates `±1` `.5`-tie flips in `xq` while
    // still catching any reduction bug with zero tolerance.
    let (want_xq, _want_xs32, want_sx) =
        cpu_conv_side0_to_q4kqe_ref(&h_host, &dyn_host, &base_host, m, m_pad, dyn_is_half, BLOCK_LEN);
    // Non-zero 0xA5 sentinel for every fused output (the CPU reference
    // starts from the same sentinel): a missing `zero_tail_token_q4kqe`
    // write for tail tokens M..m_pad would leave sentinel bytes instead
    // of zeros and fail the parity check below, where zero-initialised
    // buffers would hide it.
    let fused_xq = DevBuf::from_slice(&vec![0xA5u8; xq_bytes])?;
    let fused_xs32 = DevBuf::from_slice(&vec![0xA5u8; xs32_bytes])?;
    let fused_sx = DevBuf::from_slice(&vec![f32::from_bits(0xA5A5_A5A5); m_pad])?;
    unsafe {
        if dyn_is_half {
            glimmer_dflash_conv_side0_to_q4kqe_h(
                h_dev.ptr, dyn_dev.ptr, base_dev.ptr as *const f32,
                fused_xq.ptr, fused_xs32.ptr, fused_sx.as_mut_ptr(),
                m as i32, m_pad as i32, BLOCK_LEN as i32, stream.raw,
            );
        } else {
            glimmer_dflash_conv_side0_to_q4kqe(
                h_dev.ptr, dyn_dev.ptr as *const f32, base_dev.ptr as *const f32,
                fused_xq.ptr, fused_xs32.ptr, fused_sx.as_mut_ptr(),
                m as i32, m_pad as i32, BLOCK_LEN as i32, stream.raw,
            );
        }
    }
    stream.sync()?;
    let got_xq = fetch_bytes(&fused_xq, xq_bytes)?;
    let got_xs32 = fetch_bytes(&fused_xs32, xs32_bytes)?;
    let got_sx = fetch_bytes(&fused_sx, m_pad * 4)?;

    // `xq` valid tokens: `nvcc --use_fast_math` lowers the
    // `127.0f / amax` division to `div.approx.ftz.f32`, so a 1-ULP
    // error in `inv` flips values on a `.5` rounding tie by `±1`.
    // Allow that per byte, but only for at most 0.1% of valid bytes.
    let valid_bytes = n_groups * m * 256;
    let mut differing = 0usize;
    for t in 0..m {
        for g in 0..n_groups {
            for kc in 0..8 {
                for c in 0..4 {
                    for i in 0..8 {
                        let off = xq_byte_offset(m, m_pad, t, g, kc, c, i);
                        let gpu = got_xq[off] as i8;
                        let want = want_xq[off] as i8;
                        ensure!(
                            (gpu as i32 - want as i32).abs() <= 1,
                            "conv_side0_to_q4kqe xq parity failed at M={m} dyn_is_half={dyn_is_half}: t={t} g={g} kc={kc} c={c} i={i} off={off} gpu={gpu} want={want}"
                        );
                        if gpu != want {
                            differing += 1;
                        }
                    }
                }
            }
        }
    }
    ensure!(
        differing <= 8.max(valid_bytes / 1000),
        "conv_side0_to_q4kqe xq parity failed at M={m} dyn_is_half={dyn_is_half}: differing={differing} > 0.1% of valid_bytes={valid_bytes}"
    );
    // `xq` tails: bit-exact `0x00`. `M == 1` has no `t` dimension in
    // `xq` (all bytes are token 0) and launches only block 0, so
    // there is no tail to check.
    if m >= 2 {
        for t in m..m_pad {
            for g in 0..n_groups {
                for k4 in 0..4 {
                    for c in 0..4 {
                        let off = (((g * (m_pad >> 3) + (t >> 3)) * 4 + k4) * 32 + ((t & 7) << 2 | c)) * 16;
                        ensure!(
                            got_xq[off..off + 16].iter().all(|&b| b == 0),
                            "conv_side0_to_q4kqe xq tail failed at M={m} dyn_is_half={dyn_is_half}: t={t} g={g} k4={k4} c={c} off={off}"
                        );
                    }
                }
            }
        }
    }

    // `sx` valid tokens: relative tolerance. Tail: bit-exact `0.0f`
    // for `M >= 2`, untouched `0xA5A5_A5A5` sentinel for `M == 1`.
    for t in 0..m {
        let got = f32::from_le_bytes(
            got_sx[t * 4..t * 4 + 4].try_into().expect("sx entry is 4 bytes"),
        );
        let want = want_sx[t];
        let ok = if want.to_bits() == 0 {
            got.to_bits() == 0
        } else {
            (got - want).abs() <= 1e-5 * want.abs()
        };
        ensure!(
            ok,
            "conv_side0_to_q4kqe sx parity failed at M={m} dyn_is_half={dyn_is_half}: t={t} got={got} want={want}"
        );
    }
    for t in m..m_pad {
        let got_bits = u32::from_le_bytes(
            got_sx[t * 4..t * 4 + 4].try_into().expect("sx entry is 4 bytes"),
        );
        let want_bits = if m == 1 { 0xA5A5_A5A5 } else { 0 };
        ensure!(
            got_bits == want_bits,
            "conv_side0_to_q4kqe sx tail failed at M={m} dyn_is_half={dyn_is_half}: t={t} got_bits=0x{got_bits:08X} want_bits=0x{want_bits:08X}"
        );
    }

    // `xs32` valid tokens: exact `int16` sum of the GPU's own `xq`
    // bytes over the 32 elements of each `(g, t, kc)` sub-block.
    // Deriving the expectation from `got_xq` (not the CPU reference)
    // makes `±1` `.5`-tie flips in `xq` cancel out, while any
    // reduction error is caught with zero tolerance. Tail: bit-exact
    // `0` for `M >= 2`, untouched `0xA5A5` sentinel for `M == 1`.
    for t in 0..m {
        for g in 0..n_groups {
            for kc in 0..8 {
                let mut sum: i32 = 0;
                for c in 0..4 {
                    for i in 0..8 {
                        sum += got_xq[xq_byte_offset(m, m_pad, t, g, kc, c, i)] as i8 as i32;
                    }
                }
                let off = ((g * m_pad + t) * 8 + kc) * 2;
                let got = i16::from_le_bytes(
                    got_xs32[off..off + 2].try_into().expect("xs32 entry is 2 bytes"),
                );
                ensure!(
                    got == sum as i16,
                    "conv_side0_to_q4kqe xs32 parity failed at M={m} dyn_is_half={dyn_is_half}: t={t} g={g} kc={kc} got={got} sum_of_gpu_xq={sum}"
                );
            }
        }
    }
    let tail_byte = if m == 1 { 0xA5 } else { 0 };
    for t in m..m_pad {
        for g in 0..n_groups {
            let off = (g * m_pad + t) * 16;
            ensure!(
                got_xs32[off..off + 16].iter().all(|&b| b == tail_byte),
                "conv_side0_to_q4kqe xs32 tail failed at M={m} dyn_is_half={dyn_is_half}: t={t} g={g} off={off}"
            );
        }
    }
    println!(
        "  DF_CONV_SIDE0_TO_Q4KQE M={m} m_pad={m_pad} dyn={}: xq ±1 (≤0.1% differing), sx ≤1e-5 rel, xs32 exact vs GPU xq; tails bit-exact [PASS]",
        if dyn_is_half { "half" } else { "float" }
    );
    Ok(())
}
fn write_scales(scales: &mut [u8; 12], sc: &[u8; 8], mn: &[u8; 8]) {
    for j in 0..4 {
        scales[j] = sc[j] & 63;
        scales[j + 4] = mn[j] & 63;
    }
    for j in 0..4 {
        scales[j] |= (sc[j + 4] >> 4) << 6;
        scales[j + 4] |= (mn[j + 4] >> 4) << 6;
        scales[8 + j] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
    }
}

fn make_nonuniform_q4k(rows: usize, cols: usize, next_u32: &mut dyn FnMut() -> u32) -> Result<(Vec<u8>, Vec<f32>)> {
    let n_groups = cols / 256;
    let mut raw = vec![0u8; rows * n_groups * 144];
    for r in 0..rows {
        for g in 0..n_groups {
            let off = (r * n_groups + g) * 144;
            let blk = &mut raw[off..off + 144];
            let d = f16::from_f32(0.005 + 0.002 * ((r + g) % 5) as f32);
            let dmin = f16::from_f32(0.01 + 0.002 * ((r * 3 + g) % 4) as f32);
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = ((r * 5 + g * 11 + j * 7 + 3) % 63 + 1) as u8;
                mn[j] = ((r * 7 + g * 3 + j * 11 + 5) % 63 + 1) as u8;
            }
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            write_scales((&mut blk[4..16]).try_into().unwrap(), &sc, &mn);
            for c in 0..4 {
                for i in 0..32 {
                    let qlo = (next_u32() & 15) as u8;
                    let qhi = (next_u32() & 15) as u8;
                    blk[16 + c * 32 + i] = qlo | (qhi << 4);
                }
            }
        }
    }
    let mut w_ref = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row_ref(BlockKind::Q4K, &raw[r * n_groups * 144..(r + 1) * n_groups * 144], &mut w_ref[r * cols..(r + 1) * cols])?;
    }
    Ok((raw, w_ref))
}

fn run_q4kqe_gemm_parity(eng: &GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let stream = &eng.stream;
    unsafe { glimmer_q4kqe_init(stream.raw); }
    // The 256x6656 shape at M=64 (total_nt=8) exercises the persistent
    // `q4k_qe_persistent` tier; M=32 covers the same shape at total_nt=4
    // (see cuda/gemm/q4k_qe.cu dispatch).
    for &(rows, cols, ms) in &[
        (64usize, 6656usize, &[1usize, 2, 8, 16][..]),
        (32usize, 4096usize, &[1usize, 2, 8, 16][..]),
        (256usize, 6656usize, &[32usize, 64][..]),
    ] {
        let (raw, w_ref) = make_nonuniform_q4k(rows, cols, next_u32)?;
        let mat = pack_q4k_qe_stacked(&[(&raw, rows)], cols)?;
        let n_groups = cols / 256;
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
            let xq = DevBuf::from_slice(&vec![0u8; xq_bytes_for(m, m_pad, n_groups)])?;
            let xs32 = DevBuf::from_slice(&vec![0u8; xs32_bytes_for(m_pad, n_groups)])?;
            let sx = DevBuf::from_slice(&vec![0f32; m_pad])?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q4kqe(
                    x_dev.ptr, xq.ptr, xs32.ptr, sx.as_mut_ptr(),
                    m as i32, cols as i32, m_pad as i32, stream.raw,
                );
                glimmer_q4kqe_matmul(
                    mat.w.ptr, mat.h.ptr, xq.ptr, xs32.ptr, sx.as_ptr(), y_dev.ptr,
                    rows as i32, cols as i32, m as i32, m_pad as i32, rows as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_vals: Vec<f32> = (0..m * rows)
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += w_ref[r * cols + k] * x_f32[t * cols + k];
                    }
                    acc
                })
                .collect();
            let label = format!("Q4K_QE ({rows}x{cols}) M={m}");
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got, &ref_vals, 0.025, 3.5)?;
            println!("  {label}: max_err={max_err:.4} rel_l2={rel_l2:.5} [PASS]");
        }
    }
    Ok(())
}

pub(crate) fn run_dflash_conv_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    for &m in &[1usize, 2, 4, 8, 16, 32] {
        run_one_conv_case(eng, m, false, next_u32)?;
        run_one_conv_case(eng, m, true, next_u32)?;
    }
    run_q4kqe_gemm_parity(eng, next_u32)?;
    Ok(())
}
