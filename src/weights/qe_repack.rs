//! QEngine (Q4TC_QE) repacking of uniform Q4_K tensors.

use super::{GROUP, TILE, TILE_W_BYTES, Q4TcQeMatrix, WeightMat};
use super::q4tc::{decode_q4k_block, pack_q4k_stacked_to_tc};
use crate::cuda::DevBuf;
use anyhow::{bail, Result};
use half::f16;
use rayon::prelude::*;
pub fn qe_enabled() -> Result<bool> {
    match std::env::var("GLIMMER_QE") {
        Ok(v) => match v.trim() {
            "1" | "true" | "TRUE" => Ok(true),
            "0" | "false" | "FALSE" => Ok(false),
            other => bail!("invalid GLIMMER_QE='{}' (expected 0 or 1)", other),
        },
        Err(std::env::VarError::NotPresent) => Ok(true),
        Err(e) => bail!("failed to read GLIMMER_QE: {}", e),
    }
}

pub fn pack_q4k_stacked_to_qe_host(
    parts: &[(&[u8], usize)],
    cols: usize,
) -> Result<(Vec<u8>, Vec<u16>, Vec<f32>)> {
    pack_q4k_stacked_to_qe_host_mode(parts, cols, false)
}

fn pack_q4k_stacked_to_qe_host_mode(
    parts: &[(&[u8], usize)],
    cols: usize,
    interleave_glu: bool,
) -> Result<(Vec<u8>, Vec<u16>, Vec<f32>)> {
    if !cols.is_multiple_of(GROUP) {
        bail!("cols {} not divisible by {}", cols, GROUP);
    }
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if !total_rows.is_multiple_of(TILE) {
        bail!("total_rows {} not divisible by {}", total_rows, TILE);
    }
    let n_groups = cols / GROUP;
    let n_tiles = total_rows / TILE;
    let row_bytes = n_groups * 144;

    let mut row_map = Vec::with_capacity(total_rows);
    if interleave_glu {
        if parts.len() != 2 || parts[0].1 != parts[1].1 || !parts[0].1.is_multiple_of(8) {
            bail!("interleaved GLU pack requires two equal row counts divisible by 8");
        }
        for tile in 0..(total_rows / TILE) {
            for r in 0..8 {
                row_map.push((0, tile * 8 + r));
            }
            for r in 0..8 {
                row_map.push((1, tile * 8 + r));
            }
        }
        if row_map.len() != total_rows {
            bail!("interleaved GLU row map size mismatch");
        }
    } else {
        for (pi, &(_, nrows)) in parts.iter().enumerate() {
            for r in 0..nrows {
                row_map.push((pi, r));
            }
        }
    }

    let mut w_host = vec![0u8; n_tiles * n_groups * TILE_W_BYTES];
    let mut os_host = vec![0u16; n_tiles * n_groups * 32]; // 8 r8 x 4 u16 = 64 B/(tile,group)
    let mut grid_host = vec![0.0f32; total_rows];

    w_host
        .par_chunks_mut(n_groups * TILE_W_BYTES)
        .zip(os_host.par_chunks_mut(n_groups * 32))
        .zip(grid_host.par_chunks_mut(TILE))
        .enumerate()
        .try_for_each(|(tile, ((w_tile, os_tile), grid_tile))| -> Result<()> {
            let mut q_buf = vec![0u8; TILE * n_groups * 256];
            let mut s_arr = vec![0.0f32; TILE * n_groups];
            let mut m_arr = vec![0.0f32; TILE * n_groups];

            for r in 0..TILE {
                let (pi, lr) = row_map[tile * TILE + r];
                let mut top_row = 0.0f64;
                for g in 0..n_groups {
                    let off = lr * row_bytes + g * 144;
                    let blk = &parts[pi].0[off..off + 144];
                    let q_slice: &mut [u8; 256] = (&mut q_buf[(r * n_groups + g) * 256..(r * n_groups + g + 1) * 256])
                        .try_into()
                        .unwrap();
                    let (s, m) = decode_q4k_block(blk, q_slice)?;
                    if s == 0.0 {
                        if m != 0.0 {
                            bail!(
                                "Q4_K block at row {} group {} has s == 0 with non-zero m={}",
                                tile * TILE + r,
                                g,
                                m
                            );
                        }
                        s_arr[r * n_groups + g] = 0.0;
                        m_arr[r * n_groups + g] = 0.0;
                    } else {
                        s_arr[r * n_groups + g] = s;
                        m_arr[r * n_groups + g] = m;
                        let o = -(m as f64) / (s as f64);
                        let mut sum_abs = 0.0f64;
                        for &qv in q_slice.iter() {
                            sum_abs += (qv as f64 + o).abs();
                        }
                        let mut group_top = 127.0 * (s as f64).abs() * sum_abs;
                        group_top = group_top.max(127.0 * (s as f64).abs());
                        if group_top > top_row {
                            top_row = group_top;
                        }
                    }
                }
                let g_val = if top_row > 0.0 {
                    let exp = (top_row * 1.0001).log2().ceil() as i32 - 22;
                    2.0f64.powi(exp) as f32
                } else {
                    1.0f32
                };
                if !g_val.is_finite() || g_val <= 0.0 {
                    bail!("non-finite/non-positive grid {} at row {}", g_val, tile * TILE + r);
                }
                grid_tile[r] = g_val;
            }

            for g in 0..n_groups {
                let os_dst = &mut os_tile[g * 32..(g + 1) * 32];
                for r8 in 0..8 {
                    let s_lo = s_arr[r8 * n_groups + g];
                    let m_lo = m_arr[r8 * n_groups + g];
                    let (o_lo_f, s_lo_f) = if s_lo == 0.0 {
                        (0.0f32, 0.0f32)
                    } else {
                        (
                            (-(m_lo as f64) / (s_lo as f64)) as f32,
                            ((s_lo as f64) / (grid_tile[r8] as f64)) as f32,
                        )
                    };

                    let s_hi = s_arr[(r8 + 8) * n_groups + g];
                    let m_hi = m_arr[(r8 + 8) * n_groups + g];
                    let (o_hi_f, s_hi_f) = if s_hi == 0.0 {
                        (0.0f32, 0.0f32)
                    } else {
                        let o_base = -(m_hi as f64) / (s_hi as f64);
                        (
                            (16.0 * o_base + 128.0) as f32,
                            (((s_hi as f64) * 0.0625) / (grid_tile[r8 + 8] as f64)) as f32,
                        )
                    };

                    let o_lo_h = f16::from_f32(o_lo_f);
                    let s_lo_h = f16::from_f32(s_lo_f);
                    let o_hi_h = f16::from_f32(o_hi_f);
                    let s_hi_h = f16::from_f32(s_hi_f);
                    if !o_lo_h.is_finite() || !s_lo_h.is_finite() || !o_hi_h.is_finite() || !s_hi_h.is_finite() {
                        bail!(
                            "non-finite fp16 os value at tile {} row {} group {}: o=({},{}), s'=({},{})",
                            tile, r8, g, o_lo_f, o_hi_f, s_lo_f, s_hi_f
                        );
                    }
                    os_dst[r8 * 4] = o_lo_h.to_bits();
                    os_dst[r8 * 4 + 1] = s_lo_h.to_bits();
                    os_dst[r8 * 4 + 2] = o_hi_h.to_bits();
                    os_dst[r8 * 4 + 3] = s_hi_h.to_bits();
                }

                let w_dst = &mut w_tile[g * TILE_W_BYTES..(g + 1) * TILE_W_BYTES];
                for lane in 0..32 {
                    let r = lane >> 2;
                    let c = lane & 3;
                    let q_lo_row = &q_buf[(r * n_groups + g) * 256..(r * n_groups + g + 1) * 256];
                    let q_hi_row = &q_buf[((r + 8) * n_groups + g) * 256..((r + 8) * n_groups + g + 1) * 256];
                    for half_chunk in 0..16 {
                        let k0 = half_chunk * 16 + c * 4;
                        let u4_idx = half_chunk >> 2;
                        let w_in_u4 = half_chunk & 3;
                        let w_off = u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                        for j in 0..4 {
                            let lo = q_lo_row[k0 + j] & 0x0F;
                            let hi = (q_hi_row[k0 + j] ^ 8) & 0x0F;
                            w_dst[w_off + j] = (hi << 4) | lo;
                        }
                    }
                }
            }
            Ok(())
        })?;

    Ok((w_host, os_host, grid_host))
}

pub fn pack_q4k_stacked_to_qe(parts: &[(&[u8], usize)], cols: usize) -> Result<Q4TcQeMatrix> {
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    let (w_host, os_host, grid_host) = pack_q4k_stacked_to_qe_host(parts, cols)?;
    Ok(Q4TcQeMatrix {
        rows: total_rows,
        cols,
        w: DevBuf::from_slice(&w_host)?,
        os: DevBuf::from_slice(&os_host)?,
        grid: DevBuf::from_slice(&grid_host)?,
    })
}

pub fn pack_q4k_glu_to_qe(parts: &[(&[u8], usize)], cols: usize) -> Result<Q4TcQeMatrix> {
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    let (w_host, os_host, grid_host) = pack_q4k_stacked_to_qe_host_mode(parts, cols, true)?;
    Ok(Q4TcQeMatrix {
        rows: total_rows,
        cols,
        w: DevBuf::from_slice(&w_host)?,
        os: DevBuf::from_slice(&os_host)?,
        grid: DevBuf::from_slice(&grid_host)?,
    })
}

pub fn pack_q4k_stacked_to_mat(parts: &[(&[u8], usize)], cols: usize, use_qe: bool) -> Result<WeightMat> {
    if use_qe {
        Ok(WeightMat::Qe(pack_q4k_stacked_to_qe(parts, cols)?))
    } else {
        Ok(WeightMat::Legacy(pack_q4k_stacked_to_tc(parts, cols)?))
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::GROUP;
    use half::f16;

    #[test]

    fn qe_repack_matches_fp64_dequant() {
        // Construct a 16-row x 512-col (1 tile x 2 groups) matrix including:
        // - normal positive/negative blocks with varied scales & mins
        // - an all-zero (s=0, m=0) block on row 15 group 1
        let rows = 16usize;
        let cols = 512usize;
        let n_groups = cols / GROUP;
        let mut raw = vec![0u8; rows * n_groups * 144];
        let mut ref_w = vec![0.0f64; rows * cols];

        for r in 0..rows {
            for g in 0..n_groups {
                let off = (r * n_groups + g) * 144;
                let blk = &mut raw[off..off + 144];
                if r == 15 && g == 1 {
                    // Explicit zero block (s=0, m=0)
                    continue;
                }
                let d = f16::from_f32(0.008 + 0.002 * ((r + g * 3) as f32));
                let dmin = f16::from_f32(0.015 + 0.003 * (((r * 5 + g) % 11) as f32));
                let sc0: u8 = ((r * 7 + g * 13) % 59 + 1) as u8;
                let m0: u8 = ((r * 11 + g * 5) % 47 + 1) as u8;
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                for j in 0..4 {
                    blk[4 + j] = sc0;
                    blk[8 + j] = m0;
                }
                for j in 0..4 {
                    blk[12 + j] = (sc0 & 0x0F) | ((m0 & 0x0F) << 4);
                    blk[4 + j] |= (sc0 >> 4) << 6;
                    blk[8 + j] |= (m0 >> 4) << 6;
                }
                for i in 0..128 {
                    let ql = ((r * 17 + g * 31 + i * 7) % 16) as u8;
                    let qh = ((r * 23 + g * 19 + i * 11) % 16) as u8;
                    blk[16 + i] = ql | (qh << 4);
                }
                let mut q_dec = [0u8; 256];
                let (s, m) = decode_q4k_block(blk, &mut q_dec).unwrap();
                for k in 0..256 {
                    ref_w[r * cols + g * 256 + k] = (s as f64) * (q_dec[k] as f64) - (m as f64);
                }
            }
        }

        let (w_host, os_host, grid_host) = pack_q4k_stacked_to_qe_host(&[(&raw, rows)], cols).unwrap();

        // 1) Verify per-weight reconstruction accuracy against exact fp64 decode_q4k_block (< 1e-3 relative to block scale)
        let mut max_w_rel = 0.0f64;
        for r8 in 0..8 {
            for is_hi in [false, true] {
                let row = if is_hi { r8 + 8 } else { r8 };
                let row_max_w = ref_w[row * cols..(row + 1) * cols]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f64, f64::max)
                    .max(1.0);
                for g in 0..n_groups {
                    let os_idx = g * 32 + r8 * 4 + if is_hi { 2 } else { 0 };
                    let o = f16::from_bits(os_host[os_idx]).to_f32() as f64;
                    let s_over_g = f16::from_bits(os_host[os_idx + 1]).to_f32() as f64;
                    let gr = grid_host[row] as f64;
                    for c in 0..4 {
                        let lane = (r8 << 2) | c;
                        for half_chunk in 0..16 {
                            let k0 = half_chunk * 16 + c * 4;
                            let u4_idx = half_chunk >> 2;
                            let w_in_u4 = half_chunk & 3;
                            let w_off = g * TILE_W_BYTES + u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                            for j in 0..4 {
                                let b = w_host[w_off + j];
                                let w_i8 = if !is_hi {
                                    (b & 0x0F) as i8 as f64
                                } else {
                                    ((b & 0xF0) as i8) as f64
                                };
                                let got_w = (w_i8 + o) * s_over_g * gr;
                                let exact_w = ref_w[row * cols + g * 256 + k0 + j];
                                let rel = (got_w - exact_w).abs() / row_max_w;
                                if rel > max_w_rel {
                                    max_w_rel = rel;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(max_w_rel < 1e-3, "QE weight reconstruction max_w_rel={} >= 1e-3", max_w_rel);

        // 2) Simulate kernel int8 activation dot product + MAGIC_F term accumulation against exact fp64
        //    Test both random x_q (rel_l2 < 1e-3) and non-canceling x_q (max_rel_err < 1e-3).
        let sx = 0.03125f64;
        for non_canceling in [false, true] {
            let mut l2_err = 0.0f64;
            let mut l2_ref = 0.0f64;
            let mut max_rel_err = 0.0f64;
            for r8 in 0..8 {
                for is_hi in [false, true] {
                    let row = if is_hi { r8 + 8 } else { r8 };
                    let mut x_q = vec![0i8; cols];
                    for k in 0..cols {
                        x_q[k] = if non_canceling {
                            if ref_w[row * cols + k] >= 0.0 { 100 } else { -100 }
                        } else {
                            (((k as i32 * 37 + 13) % 255) - 127) as i8
                        };
                    }
                    let mut f_int: u32 = (-(n_groups as i64) * 0x4B40_0000i64) as i32 as u32;
                    for g in 0..n_groups {
                        let mut mma_dot: i32 = 0;
                        let mut xs_g: i32 = 0;
                        for j in 0..256 {
                            xs_g += x_q[g * 256 + j] as i32;
                        }
                        for c in 0..4 {
                            let lane = (r8 << 2) | c;
                            for half_chunk in 0..16 {
                                let k0 = half_chunk * 16 + c * 4;
                                let u4_idx = half_chunk >> 2;
                                let w_in_u4 = half_chunk & 3;
                                let w_off = g * TILE_W_BYTES + u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                                for j in 0..4 {
                                    let b = w_host[w_off + j];
                                    let w_i8 = if !is_hi {
                                        (b & 0x0F) as i8 as i32
                                    } else {
                                        ((b & 0xF0) as i8) as i32
                                    };
                                    mma_dot += w_i8 * (x_q[g * 256 + k0 + j] as i32);
                                }
                            }
                        }
                        let os_idx = g * 32 + r8 * 4 + if is_hi { 2 } else { 0 };
                        let o = f16::from_bits(os_host[os_idx]).to_f32();
                        let s_over_g = f16::from_bits(os_host[os_idx + 1]).to_f32();
                        let term_f = ((xs_g as f32) * o + (mma_dot as f32)) * s_over_g + 12_582_912.0f32;
                        f_int = f_int.wrapping_add(term_f.to_bits());
                    }
                    let got = (f_int as i32 as f64) * (grid_host[row] as f64) * sx;
                    let mut exact = 0.0f64;
                    for k in 0..cols {
                        exact += ref_w[row * cols + k] * (x_q[k] as f64) * sx;
                    }
                    let diff = got - exact;
                    l2_err += diff * diff;
                    l2_ref += exact * exact;
                    if non_canceling {
                        let rel = diff.abs() / exact.abs().max(1.0);
                        if rel > max_rel_err {
                            max_rel_err = rel;
                        }
                    }
                }
            }
            let rel_l2 = (l2_err / l2_ref.max(1e-12)).sqrt();
            assert!(rel_l2 < 1e-3, "QE dot rel_l2={} >= 1e-3 (non_canceling={})", rel_l2, non_canceling);
            if non_canceling {
                assert!(max_rel_err < 1e-3, "QE aligned dot max_rel_err={} >= 1e-3", max_rel_err);
            }
        }

        // Verify fail-loud on s==0 with m!=0
        let mut bad = vec![0u8; 16 * 256 / 256 * 144 * 2];
        bad[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        bad[8] = 5;
        assert!(pack_q4k_stacked_to_qe_host(&[(&bad, 16)], 512).is_err());
    }
}
