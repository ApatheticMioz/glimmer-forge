//! QE (Q4TC_QE) parity tests: GLU-split LoRA and cross-M bitwise checks.

#[test]
fn qe_glu_split_lora_parity() {
    let _gpu = crate::cuda::gpu_test_lock();
    use crate::cuda::{DevBuf, Stream};
    use crate::ffi::*;
    use crate::weights::{pack_q4k_glu_to_qe, pack_q4k_stacked_to_qe};
    use half::f16;
    crate::cuda::init_blocking_sync();
    let stream = Stream::new().unwrap();
    let mut s = 0x2468_ACE1u32;
    let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    fn make_q4k(rows: usize, cols: usize, nxt: &mut impl FnMut() -> u32) -> Vec<u8> {
        let ng = cols / 256;
        let mut raw = vec![0u8; rows * ng * 144];
        for r in 0..rows {
            for g in 0..ng {
                let off = (r * ng + g) * 144;
                let d = f16::from_f32(0.005 + 0.002 * ((r + g) % 5) as f32);
                let dmin = f16::from_f32(0.01 + 0.002 * ((r * 3 + g) % 4) as f32);
                let sc0: u8 = 5 + ((r + g * 2) % 10) as u8;
                let m0: u8 = 3 + ((r * 2 + g) % 9) as u8;
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for i in 0..4 {
                    raw[off + 4 + i] = sc0 & 63;
                    raw[off + 8 + i] = m0 & 63;
                    raw[off + 12 + i] = (sc0 & 15) | ((m0 & 15) << 4);
                }
                for c in 0..4 {
                    for i in 0..32 {
                        let qlo = (nxt() & 15) as u8;
                        let qhi = (nxt() & 15) as u8;
                        raw[off + 16 + c * 32 + i] = qlo | (qhi << 4);
                    }
                }
            }
        }
        raw
    }
    let cols = 512usize;
    let n_ff = 160usize; // total_rows=320 divisible by 16, n_tiles=20
    let raw_g = make_q4k(n_ff, cols, &mut nxt);
    let raw_u = make_q4k(n_ff, cols, &mut nxt);
    let mat_split = pack_q4k_glu_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols).unwrap();
    let mat_std = pack_q4k_stacked_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols).unwrap();
    let xm = 8usize;
    let x_h: Vec<u16> = (0..xm * cols)
        .map(|i| f16::from_f32((((i * 17 + 3) % 1000) as f32 / 500.0) - 1.0).to_bits())
        .collect();
    let rank = 4usize;
    let a_g: Vec<u16> = (0..rank * cols).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 4000.0) - 0.125).to_bits()).collect();
    let a_u: Vec<u16> = (0..rank * cols).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 4000.0) - 0.125).to_bits()).collect();
    let b_g: Vec<u16> = (0..n_ff * rank).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 2000.0) - 0.25).to_bits()).collect();
    let b_u: Vec<u16> = (0..n_ff * rank).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 2000.0) - 0.25).to_bits()).collect();
    // Stacked group: gate slice (rank_offset 0, out_offset 0) + up slice
    // (rank_offset `rank`, out_offset n_ff) over one A projection.
    let mut a_stacked_host = a_g;
    a_stacked_host.extend_from_slice(&a_u);
    let a_stacked_d = DevBuf::from_slice(&a_stacked_host).unwrap();
    let b_g_d = DevBuf::from_slice(&b_g).unwrap();
    let b_u_d = DevBuf::from_slice(&b_u).unwrap();
    assert_eq!(unsafe { glimmer_lora_init() }, 0, "glimmer_lora_init() failed");
    let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
    let xs = DevBuf::alloc(2 * 1024 * 1024).unwrap();
    let sx = DevBuf::alloc(1024 * 4).unwrap();
    for &m in &[1usize, 2, 16, 128] {
        let m_pad = m.div_ceil(8) * 8;
        let mut tmp = vec![0u16; m * cols];
        for t in 0..m {
            let src = t.min(xm - 1);
            tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_h[src * cols..(src + 1) * cols]);
        }
        let xd = DevBuf::from_slice(&tmp).unwrap();
        let h_f16 = DevBuf::alloc(m * 2 * rank * 2).unwrap();
        let h_f32 = DevBuf::alloc(m * 2 * rank * 4).unwrap();
        let y_split = DevBuf::alloc(m * 2 * n_ff * 2).unwrap();
        let y_std = DevBuf::alloc(m * 2 * n_ff * 2).unwrap();
        unsafe {
            glimmer_quant_half_to_qe(xd.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, cols as i32, m_pad as i32, stream.raw);
            glimmer_q4tcqe_matmul_glu_split(
                mat_split.w.ptr, mat_split.os.ptr, mat_split.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(),
                y_split.ptr, m as i32, (2 * n_ff) as i32, cols as i32, m_pad as i32, stream.raw,
            );
            glimmer_q4tcqe_matmul(
                mat_std.w.ptr, mat_std.os.ptr, mat_std.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(),
                y_std.ptr, m as i32, (2 * n_ff) as i32, cols as i32, m_pad as i32, stream.raw,
            );
            for y in [y_split.ptr, y_std.ptr] {
                // rank 4 is not a multiple of 8, so this takes the tiled path.
                glimmer_lora_a_stacked(a_stacked_d.ptr, xd.ptr, h_f16.as_mut_ptr(), h_f32.as_mut_ptr(), m as i32, (2 * rank) as i32, cols as i32, 0, stream.raw);
                glimmer_lora_b_add_slice(b_g_d.ptr, h_f16.as_ptr(), h_f32.as_ptr(), y, m as i32, n_ff as i32, rank as i32, 0, (2 * rank) as i32, (2 * n_ff) as i32, 0, 1.0, 0, stream.raw);
                glimmer_lora_b_add_slice(b_u_d.ptr, h_f16.as_ptr(), h_f32.as_ptr(), y, m as i32, n_ff as i32, rank as i32, rank as i32, (2 * rank) as i32, (2 * n_ff) as i32, n_ff as i32, 1.0, 0, stream.raw);
            }
        }
        stream.sync().unwrap();
        let mut a = vec![0u16; m * 2 * n_ff];
        let mut b = vec![0u16; m * 2 * n_ff];
        y_split.copy_to_host(bytemuck::cast_slice_mut(&mut a)).unwrap();
        y_std.copy_to_host(bytemuck::cast_slice_mut(&mut b)).unwrap();
        let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        let max_err = a.iter().zip(b.iter()).map(|(&x, &y)| {
            (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()
        }).fold(0.0f32, f32::max);
        assert!(
            max_err <= 0.125,
            "split vs non-interleaved QE+LoRA parity mismatch at M={}: max_err={} diffs={}",
            m, max_err, diffs
        );
        println!("QE_GLU_SPLIT_LORA_PARITY M={}: max_err={:.5} half_diffs={} [PASS]", m, max_err, diffs);
    }
}
