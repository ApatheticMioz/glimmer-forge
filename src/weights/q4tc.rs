//! Q4_K tensor decoding and Q4TC / row-major packing.

use super::{num_slabs, GROUP, TILE, TILE_W_BYTES, Q4RowMatrix, Q4TcMatrix};
use crate::cuda::DevBuf;
use anyhow::{bail, Result};
use half::f16;
use rayon::prelude::*;
/// Extract uniform (s, m) and 256 raw 4-bit nibbles q[0..256] from one 144-byte Q4_K block.
/// Rejects non-uniform Q4_K blocks (different sub-block scales/mins across the 8x32 sub-blocks).
#[inline]
pub(super) fn decode_q4k_block(blk: &[u8], q_out: &mut [u8; 256]) -> Result<(f32, f32)> {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    if !d.is_finite() || !dmin.is_finite() {
        bail!("non-finite Q4_K block header: d={}, dmin={}", d, dmin);
    }
    let sc = &blk[4..16];
    let sc0 = sc[0] & 63;
    let m0 = sc[4] & 63;
    for j in 0..8 {
        let (scj, mj) = if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            (
                (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
            )
        };
        if (d != 0.0 && scj != sc0) || (dmin != 0.0 && mj != m0) {
            bail!(
                "non-uniform Q4_K block detected (sub-block {}: scale {} != {} or min {} != {}, d={}, dmin={}); \
                 glimmer-forge Q4TC requires uniform 256-weight Q4_K blocks (use glimmer-turbo-win for standard imatrix Q4_K_M/Q4_K_S)",
                j, scj, sc0, mj, m0, d, dmin
            );
        }
    }
    let s = d * (sc0 as f32);
    let m = dmin * (m0 as f32);

    // Q4_K qs[128] layout: 4 chunks of 64 values (32 bytes each):
    //   first 32 values = low nibbles of bytes [32*c .. 32*c+32]
    //   next  32 values = high nibbles of bytes [32*c .. 32*c+32]
    let qs = &blk[16..144];
    for c in 0..4 {
        let base_q = c * 64;
        let base_b = c * 32;
        for i in 0..32 {
            let byte = qs[base_b + i];
            q_out[base_q + i] = byte & 0x0F;
            q_out[base_q + 32 + i] = byte >> 4;
        }
    }
    Ok((s, m))
}

/// Repack one or more vertically stacked Q4_K tensors (same K cols, rows multiple of 16)
/// into Q4TcMatrix directly on host in parallel, then upload to GPU.
pub fn pack_q4k_stacked_to_tc(parts: &[(&[u8], usize)], cols: usize) -> Result<Q4TcMatrix> {
    if !cols.is_multiple_of(GROUP) {
        bail!("cols {} not divisible by {}", cols, GROUP);
    }
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if !total_rows.is_multiple_of(TILE) {
        bail!("total_rows {} not divisible by {}", total_rows, TILE);
    }

    let n_groups = cols / GROUP;
    let slabs = num_slabs(cols);
    if !n_groups.is_multiple_of(slabs) {
        bail!("n_groups {} not divisible by slabs {}", n_groups, slabs);
    }
    let gps = n_groups / slabs;
    assert!(gps <= 32);

    let n_tiles = total_rows / TILE;
    let row_bytes = n_groups * 144;

    // Build flat row index -> (part_idx, local_row)
    let mut row_map = Vec::with_capacity(total_rows);
    for (pi, &(_, nrows)) in parts.iter().enumerate() {
        for r in 0..nrows {
            row_map.push((pi, r));
        }
    }

    let mut w_host = vec![0u8; n_tiles * n_groups * TILE_W_BYTES];
    let mut s_host = vec![0u16; n_tiles * n_groups * 16];
    let mut z_host = vec![0u16; n_tiles * slabs * 512]; // 512 fp16 = 1024 bytes per (tile, slab)

    w_host
        .par_chunks_mut(n_groups * TILE_W_BYTES)
        .zip(s_host.par_chunks_mut(n_groups * 16))
        .zip(z_host.par_chunks_mut(slabs * 512))
        .enumerate()
        .try_for_each(|(tile, ((w_tile, s_tile), z_tile))| -> Result<()> {
            let mut q_rows = [[0u8; 256]; 16];
            let mut s_rows = [[0.0f32; 32]; 16];
            let mut z_rows = [[0.0f32; 32]; 16];

            for slab in 0..slabs {
                // Zero z_rows for this slab
                for row in z_rows.iter_mut() {
                    row.fill(0.0);
                }
                for lg in 0..gps {
                    let g = slab * gps + lg;
                    for r in 0..16 {
                        let (pi, lr) = row_map[tile * 16 + r];
                        let off = lr * row_bytes + g * 144;
                        let blk = &parts[pi].0[off..off + 144];
                        let (s, m) = decode_q4k_block(blk, &mut q_rows[r])?;
                        s_rows[r][lg] = s;
                        z_rows[r][lg] = m - 8.0 * s;
                    }

                    // Pack scales s_eff = s / 16.0 ordered [r%8][r/8] so lane reads v2.b16 at r*4 bytes
                    let s_dst = &mut s_tile[g * 16..(g + 1) * 16];
                    for r8 in 0..8 {
                        s_dst[r8 * 2] = f16::from_f32(s_rows[r8][lg] * 0.0625).to_bits();
                        s_dst[r8 * 2 + 1] = f16::from_f32(s_rows[r8 + 8][lg] * 0.0625).to_bits();
                    }

                    // Pack 4-bit weights in COALESCED [4 uint4_idx][32 lanes][16 bytes] mma.m16n8k32 A-fragment order!
                    // Each warp uint4 load reads 32 * 16B = 512 contiguous bytes (4 cache lines, 100% coalesced!).
                    //   half_chunk = 0..15 -> u4_idx = half_chunk >> 2 (0..3), word_in_u4 = half_chunk & 3 (0..3)
                    //   each byte: low nibble = (q[r] - 8)&0xF, high nibble = (q[r+8] - 8)&0xF
                    let w_dst = &mut w_tile[g * TILE_W_BYTES..(g + 1) * TILE_W_BYTES];
                    for lane in 0..32 {
                        let r = lane >> 2;
                        let c = lane & 3;
                        for half_chunk in 0..16 {
                            let k0 = half_chunk * 16 + c * 4;
                            let u4_idx = half_chunk >> 2;
                            let w_in_u4 = half_chunk & 3;
                            let w_off = u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                            for j in 0..4 {
                                let lo = q_rows[r][k0 + j].wrapping_sub(8) & 0x0F;
                                let hi = q_rows[r + 8][k0 + j].wrapping_sub(8) & 0x0F;
                                w_dst[w_off + j] = (hi << 4) | lo;
                            }
                        }
                    }
                }

                // Pack Z[16][32] in COALESCED [2 kh][32 lanes][8 u16 = 16 bytes] mma.m16n8k16 A-fragment layout!
                // Each warp uint4 load for kh reads 512 contiguous bytes (100% coalesced!).
                let z_dst = &mut z_tile[slab * 512..(slab + 1) * 512];
                for kh in 0..2 {
                    let g0 = kh * 16;
                    for lane in 0..32 {
                        let r = lane >> 2;
                        let c = lane & 3;
                        let o = kh * 256 + lane * 8;
                        z_dst[o] = f16::from_f32(z_rows[r][g0 + 2 * c]).to_bits();
                        z_dst[o + 1] = f16::from_f32(z_rows[r][g0 + 2 * c + 1]).to_bits();
                        z_dst[o + 2] = f16::from_f32(z_rows[r + 8][g0 + 2 * c]).to_bits();
                        z_dst[o + 3] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 1]).to_bits();
                        z_dst[o + 4] = f16::from_f32(z_rows[r][g0 + 2 * c + 8]).to_bits();
                        z_dst[o + 5] = f16::from_f32(z_rows[r][g0 + 2 * c + 9]).to_bits();
                        z_dst[o + 6] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 8]).to_bits();
                        z_dst[o + 7] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 9]).to_bits();
                    }
                }
            }
            Ok(())
        })?;

    Ok(Q4TcMatrix {
        rows: total_rows,
        cols,
        slabs,
        groups_per_slab: gps,
        w: DevBuf::from_slice(&w_host)?,
        s: DevBuf::from_slice(&s_host)?,
        z: DevBuf::from_slice(&z_host)?,
    })
}

/// Pack row-major Q4_K tensor (token_embd) into compact 132 B/256 row-major Q4RowMatrix.
pub fn pack_q4k_to_row(src: &[u8], rows: usize, cols: usize) -> Result<Q4RowMatrix> {
    let n_groups = cols / GROUP;
    let row_bytes = n_groups * 144;
    let mut qs_host = vec![0u8; rows * (cols / 2)];
    let mut sm_host = vec![0u16; rows * n_groups * 2];

    qs_host
        .par_chunks_mut(cols / 2)
        .zip(sm_host.par_chunks_mut(n_groups * 2))
        .enumerate()
        .try_for_each(|(r, (qs_r, sm_r))| -> Result<()> {
            let mut q = [0u8; 256];
            for g in 0..n_groups {
                let off = r * row_bytes + g * 144;
                let (s, m) = decode_q4k_block(&src[off..off + 144], &mut q)?;
                sm_r[g * 2] = f16::from_f32(s).to_bits();
                sm_r[g * 2 + 1] = f16::from_f32(m).to_bits();
                let dst = &mut qs_r[g * 128..(g + 1) * 128];
                for i in 0..128 {
                    dst[i] = q[2 * i] | (q[2 * i + 1] << 4);
                }
            }
            Ok(())
        })?;

    Ok(Q4RowMatrix {
        qs: DevBuf::from_slice(&qs_host)?,
        sm: DevBuf::from_slice(&sm_host)?,
    })
}


#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]

    fn decode_q4k_accepts_uniform_and_rejects_nonuniform() {
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
        blk[2..4].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
        // Uniform sc0=21 (>15 to test high 2 bits!), m0=19
        let sc0: u8 = 21;
        let m0: u8 = 19;
        for i in 0..4 {
            blk[4 + i] = (sc0 & 63) | (((sc0 >> 4) & 3) << 6);
            blk[8 + i] = (m0 & 63) | (((m0 >> 4) & 3) << 6);
            blk[12 + i] = (sc0 & 15) | ((m0 & 15) << 4);
        }
        let mut q = [0u8; 256];
        let (s, m) = decode_q4k_block(&blk, &mut q).unwrap();
        assert!((s - f16::from_f32(0.01).to_f32() * 21.0).abs() < 1e-6);
        assert!((m - f16::from_f32(0.02).to_f32() * 19.0).abs() < 1e-6);

        // Mutate sub-block 2 scale -> must fail cleanly
        let mut bad_lo = blk;
        bad_lo[4 + 2] = (bad_lo[4 + 2] & !63) | 7;
        assert!(decode_q4k_block(&bad_lo, &mut q).is_err());

        // Mutate sub-block 6 min (high bits in blk[4+6] / nibble in blk[4+10]) -> must fail cleanly
        let mut bad_hi = blk;
        bad_hi[4 + 10] ^= 0x10;
        assert!(decode_q4k_block(&bad_hi, &mut q).is_err());
    }
}
