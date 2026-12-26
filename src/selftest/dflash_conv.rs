//! GPU parity for the fused `glimmer_dflash_conv_side0_to_iq8` kernel:
//! bit-exact against the unfused memset + `glimmer_dflash_conv_side1_add`
//! (side-0 offsets via padded dyn/base) + `glimmer_iq_quant_half` sequence.

use crate::cuda::{cuda_check, cudaMemsetAsync, DevBuf};
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use anyhow::{ensure, Result};
use half::f16;

const N_EMBD: usize = 6656;
const NGRP: usize = 416;

fn fetch_bytes(dev: &DevBuf, nbytes: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; nbytes];
    dev.copy_to_host(&mut out)?;
    Ok(out)
}

pub(crate) fn run_dflash_conv_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let stream = &eng.stream;
    for &m in &[1usize, 2, 8, 16, 32] {
        const BLOCK_LEN: usize = 16;
        let m_pad = m.div_ceil(8) * 8;

        // Synthetic h_in / dyn / base. dyn/base use scales far below the
        // conv magnitudes so f16 rounding stays discriminating (the fused
        // kernel must round through f16 exactly like the unfused path).
        let h_host: Vec<u16> = (0..m * N_EMBD)
            .map(|_| {
                f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits()
            })
            .collect();
        let dyn_host: Vec<f32> = (0..m * 1664)
            .map(|_| (((next_u32() % 2000) as f32 / 1000.0) - 1.0) * 0.05)
            .collect();
        let base_host: Vec<f32> = (0..4 * N_EMBD)
            .map(|_| (((next_u32() % 2000) as f32 / 1000.0) - 1.0) * 0.05)
            .collect();
        let h_dev = DevBuf::from_slice(&h_host)?;
        let dyn_dev = DevBuf::from_slice(&dyn_host)?;
        let base_dev = DevBuf::from_slice(&base_host)?;

        // IQ8 output buffers for the fused kernel (pre-zeroed so the full
        // m_pad-sized buffers are comparable: the unfused quant leaves pad
        // rows untouched and the fused kernel zeroes them when grid > M).
        let xq_bytes = m_pad * N_EMBD;
        let sx32_n = m_pad * (N_EMBD / 32);
        let fused_xq = DevBuf::from_slice(&vec![0u8; xq_bytes])?;
        let fused_sx32 = DevBuf::from_slice(&vec![0f32; sx32_n])?;
        let fused_xsum16 = DevBuf::from_slice(&vec![0u8; sx32_n * 8])?;

        // Unfused reference buffers, pre-zeroed for the same reason.
        let ref_xq = DevBuf::from_slice(&vec![0u8; xq_bytes])?;
        let ref_sx32 = DevBuf::from_slice(&vec![0f32; sx32_n])?;
        let ref_xsum16 = DevBuf::from_slice(&vec![0u8; sx32_n * 8])?;
        let conv_tmp = DevBuf::from_slice(&vec![0u16; m * N_EMBD])?;

        // Padded dyn/base reproduce the old StdQ4K trick: `conv_side1_add`
        // reads +2*NGRP / +2*N_EMBD, landing on side 0 when a 2-group /
        // 2-row zero prefix is prepended.
        let mut dyn_pad_host = vec![0.0f32; 2 * NGRP];
        dyn_pad_host.extend_from_slice(&dyn_host);
        let mut base_pad_host = vec![0.0f32; 2 * N_EMBD];
        base_pad_host.extend_from_slice(&base_host);
        let dyn_pad_dev = DevBuf::from_slice(&dyn_pad_host)?;
        let base_pad_dev = DevBuf::from_slice(&base_pad_host)?;

        unsafe {
            glimmer_dflash_conv_side0_to_iq8(
                h_dev.ptr,
                dyn_dev.ptr as *const f32,
                base_dev.ptr as *const f32,
                fused_xq.ptr,
                fused_sx32.as_mut_ptr(),
                fused_xsum16.ptr,
                m as i32,
                m_pad as i32,
                BLOCK_LEN as i32,
                stream.raw,
            );

            cuda_check(
                cudaMemsetAsync(conv_tmp.ptr, 0, m * N_EMBD * 2, stream.raw),
                "dflash conv parity memset",
            )?;
            glimmer_dflash_conv_side1_add(
                h_dev.ptr,
                dyn_pad_dev.ptr as *const f32,
                base_pad_dev.ptr as *const f32,
                conv_tmp.ptr,
                m as i32,
                BLOCK_LEN as i32,
                stream.raw,
            );
            glimmer_iq_quant_half(
                conv_tmp.ptr,
                ref_xq.ptr,
                ref_sx32.as_mut_ptr(),
                ref_xsum16.ptr,
                m as i32,
                N_EMBD as i32,
                m_pad as i32,
                stream.raw,
            );
        }
        stream.sync()?;

        for (label, fused, reference, nbytes) in [
            ("xq", &fused_xq, &ref_xq, xq_bytes),
            ("sx32", &fused_sx32, &ref_sx32, sx32_n * 4),
            ("xsum16", &fused_xsum16, &ref_xsum16, sx32_n * 8),
        ] {
            let got = fetch_bytes(fused, nbytes)?;
            let want = fetch_bytes(reference, nbytes)?;
            let first_diff = got.iter().zip(&want).position(|(a, b)| a != b);
            ensure!(
                got == want,
                "conv_side0_to_iq8 {label} parity failed at M={m}: first_diff={first_diff:?} (got {} bytes, want {} bytes)",
                got.len(),
                want.len()
            );
        }
        println!(
            "  DF_CONV_SIDE0_TO_IQ8 M={m} m_pad={m_pad}: xq/sx32/xsum16 bit-exact vs unfused [PASS]"
        );
    }
    Ok(())
}
