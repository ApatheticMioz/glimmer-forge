//! Residual projection parity (5): the fused `<PROJECT>` post-norm kernel and
//! the standalone kernel vs an FP16-exact CPU reference.
//!
//! The CPU reference mirrors the kernel's FP16 semantics, not unrounded
//! floats: the post-norm residual is rounded to FP16 (half2,
//! round-to-nearest-even) *before* the projection dot product, the projected
//! result is rounded to FP16 again, and the next-norm / ss2 path is computed
//! from that rounded value -- exactly as the kernel stores it and re-reads
//! it from registers. The standalone path starts from stored FP16 values
//! and rounds its result back to FP16, matching `store_half4`.
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use anyhow::{ensure, Result};
use half::f16;

fn to_f64(bits: &[u16]) -> Vec<f64> {
    bits.iter().map(|&b| f16::from_bits(b).to_f64()).collect()
}

/// FP16 round-trip through F32, as `__floats2half2_rn` does in the kernel.
fn round_f16(v: f64) -> f64 {
    f16::from_f32(v as f32).to_f64()
}

fn round_f16_row(row: &mut [f64]) {
    for v in row.iter_mut() {
        *v = round_f16(*v);
    }
}

fn read_f16(buf: &DevBuf, n: usize) -> Result<Vec<f64>> {
    let mut bits = vec![0u16; n];
    buf.copy_to_host(bytemuck::cast_slice_mut(&mut bits))?;
    Ok(to_f64(&bits))
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

pub(crate) fn run_projection_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    const COLS: usize = 6656;
    const TAP_STRIDE: usize = 5 * COLS;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n).map(|_| f16::from_f32((next_u32() % 2000) as f32 / 1000.0 - 0.95).to_bits()).collect()
    };
    let raw_dir = to_f64(&rnd(COLS));
    let norm = raw_dir.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dir: Vec<f32> = raw_dir.iter().map(|x| (x / norm) as f32).collect();
    let post: Vec<u16> = (0..COLS).map(|i| f16::from_f32(0.5 + (i % 5) as f32 * 0.12).to_bits()).collect();
    let next: Vec<u16> = (0..COLS).map(|i| f16::from_f32(0.4 + (i % 7) as f32 * 0.15).to_bits()).collect();
    let (dir_dev, post_dev, next_dev) = (DevBuf::from_slice(&dir)?, DevBuf::from_slice(&post)?, DevBuf::from_slice(&next)?);
    let (post, next) = (to_f64(&post), to_f64(&next));
    let raw = eng.stream.raw;

    // M = 5 pads to 8 rows; M = 72 is a prefill shape. dose 0.0 must be a
    // clean no-op through the same fused path (not a special case).
    for (m, dose) in [(1usize, 1.0f32), (5, 1.0), (16, 0.5), (72, 1.0), (5, 0.0)] {
        let m_pad = m.div_ceil(8) * 8;
        let (delta, resid) = (rnd(m * COLS), rnd(m * COLS));
        let project = |row: &mut [f64]| {
            let dot: f64 = row.iter().zip(&dir).map(|(x, &d)| x * d as f64).sum();
            row.iter_mut().zip(&dir).for_each(|(x, &d)| *x -= dose as f64 * dot * d as f64);
        };
        let mut want_x = to_f64(&resid);
        let mut want_alone = want_x.clone();
        let mut want_norm = vec![0.0f64; m * COLS];
        let delta_f = to_f64(&delta);
        for t in 0..m {
            let r = t * COLS..(t + 1) * COLS;
            let d = &delta_f[r.clone()];
            let inv = 1.0 / (d.iter().map(|x| x * x).sum::<f64>() / COLS as f64 + 1e-8).sqrt();
            let x = &mut want_x[r.clone()];
            x.iter_mut().enumerate().for_each(|(k, v)| *v += d[k] * inv * post[k]);
            // The kernel rounds the post-norm residual to half2 before
            // taking the projection dot product; mirror that here.
            round_f16_row(x);
            project(x);
            // The kernel stores the projected residual as half2 and runs
            // ss2 / the next norm from that rounded value.
            round_f16_row(x);
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / COLS as f64 + 1e-5).sqrt();
            want_norm[r.clone()].iter_mut().enumerate().for_each(|(k, v)| *v = x[k] * inv * next[k]);
            // Standalone kernel: input is already stored FP16, result is
            // rounded back to FP16 by store_half4.
            let alone = &mut want_alone[r];
            project(alone);
            round_f16_row(alone);
        }

        let delta_dev = DevBuf::from_slice(&delta)?;
        let (fused_x, alone_x) = (DevBuf::from_slice(&resid)?, DevBuf::from_slice(&resid)?);
        let (lora_x, tap) = (DevBuf::alloc(m * COLS * 2)?, DevBuf::alloc(m * TAP_STRIDE * 2)?);
        unsafe {
            glimmer_post_norm_add_project_rmsnorm_to_qe(
                delta_dev.ptr, post_dev.ptr, next_dev.ptr, fused_x.ptr, tap.ptr,
                eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_mut_ptr(),
                m as i32, m_pad as i32, 1e-8, 1e-5, 0, lora_x.ptr, dir_dev.as_ptr(), dose, raw,
            );
            glimmer_residual_project(alone_x.ptr, dir_dev.as_ptr(), m as i32, dose, raw);
        }
        eng.stream.sync()?;
        let got_x = read_f16(&fused_x, m * COLS)?;
        let taps = read_f16(&tap, m * TAP_STRIDE)?;
        for t in 0..m {
            ensure!(
                taps[t * TAP_STRIDE..t * TAP_STRIDE + COLS] == got_x[t * COLS..(t + 1) * COLS],
                "projection tap differs from the stored residual (M={m}, row {t})"
            );
        }
        for (label, got, want) in [
            ("fused residual", got_x, &want_x),
            ("fused next norm", read_f16(&lora_x, m * COLS)?, &want_norm),
            ("standalone residual", read_f16(&alone_x, m * COLS)?, &want_alone),
        ] {
            let diff = max_diff(&got, want);
            ensure!(diff <= 3e-3, "projection {label} vs CPU: max_diff={diff:.6} > 3e-3 (M={m}, dose={dose})");
            println!("  PROJECT {label} M={m} dose={dose}: max_diff={diff:.6} [PASS]");
        }
    }

    // Null-dir wrapper safety: a null direction must run the plain kernel
    // (bit-identical to `glimmer_post_norm_add_rmsnorm_to_qe`) even with a
    // non-zero dose passed, and the standalone wrapper must leave the
    // residual untouched. This is the path unprojected layers take.
    {
        const M: usize = 5;
        let (delta, resid) = (rnd(M * COLS), rnd(M * COLS));
        let delta_dev = DevBuf::from_slice(&delta)?;
        let (plain_x, null_x, null_alone) = (
            DevBuf::from_slice(&resid)?,
            DevBuf::from_slice(&resid)?,
            DevBuf::from_slice(&resid)?,
        );
        let (plain_lora, null_lora) = (DevBuf::alloc(M * COLS * 2)?, DevBuf::alloc(M * COLS * 2)?);
        unsafe {
            glimmer_post_norm_add_rmsnorm_to_qe(
                delta_dev.ptr, post_dev.ptr, next_dev.ptr, plain_x.ptr, std::ptr::null_mut(),
                eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_mut_ptr(),
                M as i32, 8, 1e-8, 1e-5, 0, plain_lora.ptr, raw,
            );
            glimmer_post_norm_add_project_rmsnorm_to_qe(
                delta_dev.ptr, post_dev.ptr, next_dev.ptr, null_x.ptr, std::ptr::null_mut(),
                eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_mut_ptr(),
                M as i32, 8, 1e-8, 1e-5, 0, null_lora.ptr, std::ptr::null(), 0.7, raw,
            );
            glimmer_residual_project(null_alone.ptr, std::ptr::null(), M as i32, 1.0, raw);
        }
        eng.stream.sync()?;
        assert_eq!(
            read_f16(&null_x, M * COLS)?,
            read_f16(&plain_x, M * COLS)?,
            "null-dir fused kernel must be bit-identical to the plain kernel"
        );
        assert_eq!(
            read_f16(&null_lora, M * COLS)?,
            read_f16(&plain_lora, M * COLS)?,
            "null-dir fused next-norm output must be bit-identical to the plain kernel"
        );
        assert_eq!(
            read_f16(&null_alone, M * COLS)?,
            to_f64(&resid),
            "null-dir standalone projection must leave the residual untouched"
        );
        println!("  PROJECT null-dir wrapper: fused + standalone identical to plain [PASS]");
    }
    Ok(())
}
