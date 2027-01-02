//! Lossless Option 1+ fragment-major repack helpers for Profile 2 mixed quant slabs.

use super::tables::{IQ_GROUP, IQ_TILE};
use super::BlockKind;
use anyhow::{bail, Result};
use rayon::prelude::*;

// ============================================================================
// Option 1+ Fragment-Major Lossless Repack (Zero VRAM Growth)
// ============================================================================

#[inline]
pub(super) fn get_scale_min_k4(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

#[inline]
pub(super) fn write_u16_le(dst: &mut [u8], off: usize, v: u16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn write_u32_le(dst: &mut [u8], off: usize, v: u32) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn read_u16_le(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
pub(super) fn read_u32_le(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// Repack one or more vertically stacked tensors of `kind` into `[n_tiles][n_groups][slab_bytes]`.
/// Lossless permutation of native bytes: `out.len() == total_rows * (cols / 256) * native_bytes_per_256`.
pub fn pack_mixed_stacked(parts: &[(&[u8], usize)], cols: usize, kind: BlockKind) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(IQ_GROUP) {
        bail!("cols {} not divisible by {}", cols, IQ_GROUP);
    }
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if !total_rows.is_multiple_of(IQ_TILE) {
        bail!("total_rows {} not divisible by {}", total_rows, IQ_TILE);
    }

    let n_groups = cols / IQ_GROUP;
    let n_tiles = total_rows / IQ_TILE;
    let blk256_bytes = kind.native_bytes_per_256();
    let row_bytes = n_groups * blk256_bytes;
    let slab_bytes = kind.slab_bytes();

    for (pi, &(buf, nrows)) in parts.iter().enumerate() {
        if buf.len() != nrows * row_bytes {
            bail!(
                "part {} buffer length {} != expected {} (rows={}, cols={}, kind={})",
                pi,
                buf.len(),
                nrows * row_bytes,
                nrows,
                cols,
                kind.name()
            );
        }
    }

    let mut row_map = Vec::with_capacity(total_rows);
    for (pi, &(_, nrows)) in parts.iter().enumerate() {
        for r in 0..nrows {
            row_map.push((pi, r));
        }
    }

    let mut out = vec![0u8; n_tiles * n_groups * slab_bytes];
    out.par_chunks_mut(n_groups * slab_bytes)
        .enumerate()
        .for_each(|(tile, tile_dst)| {
            let mut row_ptrs = [0usize; IQ_TILE];
            let mut part_idxs = [0usize; IQ_TILE];
            for r in 0..IQ_TILE {
                let (pi, lr) = row_map[tile * IQ_TILE + r];
                part_idxs[r] = pi;
                row_ptrs[r] = lr * row_bytes;
            }
            for g in 0..n_groups {
                let slab = &mut tile_dst[g * slab_bytes..(g + 1) * slab_bytes];
                let mut rows_src: [&[u8]; IQ_TILE] = [&[]; IQ_TILE];
                for r in 0..IQ_TILE {
                    let off = row_ptrs[r] + g * blk256_bytes;
                    rows_src[r] = &parts[part_idxs[r]].0[off..off + blk256_bytes];
                }
                pack_slab_256(kind, &rows_src, slab);
            }
        });

    Ok(out)
}

#[inline]
fn pack_4bit_tc_nibble_layout(q_rows: &[[u8; 256]; 16], dst: &mut [u8]) {
    // [4 k4][32 lanes][16 B]: lo nibble = row r, hi nibble = row r+8
    for lane in 0..32 {
        let r = lane >> 2;
        let c = lane & 3;
        for half_chunk in 0..16 {
            let k0 = half_chunk * 16 + c * 4;
            let u4_idx = half_chunk >> 2;
            let w_in_u4 = half_chunk & 3;
            let w_off = u4_idx * 512 + lane * 16 + w_in_u4 * 4;
            for j in 0..4 {
                let lo = q_rows[r][k0 + j] & 0x0F;
                let hi = q_rows[r + 8][k0 + j] & 0x0F;
                dst[w_off + j] = (hi << 4) | lo;
            }
        }
    }
}

fn pack_slab_256(kind: BlockKind, rows: &[&[u8]; 16], slab: &mut [u8]) {
    match kind {
        BlockKind::Q8_0 => {
            // [0..4096]: uint2 qs[8 k32][2 h][32 lanes] (.x=row r, .y=row r+8)
            // [4096..4352]: u32 d[8 k32][8 r] (half2(d_r, d_{r+8}))
            for k32 in 0..8 {
                let blk_off = k32 * 34;
                for r in 0..8 {
                    let d_r = read_u16_le(rows[r], blk_off);
                    let d_hi = read_u16_le(rows[r + 8], blk_off);
                    write_u32_le(slab, 4096 + (k32 * 8 + r) * 4, (d_r as u32) | ((d_hi as u32) << 16));
                    for c in 0..4 {
                        let lane = r * 4 + c;
                        for h in 0..2 {
                            let col = h * 16 + c * 4;
                            let dst_off = (k32 * 2 + h) * 256 + lane * 8;
                            slab[dst_off..dst_off + 4]
                                .copy_from_slice(&rows[r][blk_off + 2 + col..blk_off + 2 + col + 4]);
                            slab[dst_off + 4..dst_off + 8]
                                .copy_from_slice(&rows[r + 8][blk_off + 2 + col..blk_off + 2 + col + 4]);
                        }
                    }
                }
            }
        }
        BlockKind::Q2_0 => {
            // [0..1024]: uint4 qs[8 k32][8 r] (8B row r, 8B row r+8)
            // [1024..1152]: u32 d[4 b64][8 r] (half2(d_r, d_{r+8}))
            for b64 in 0..4 {
                let blk_off = b64 * 18;
                for r in 0..8 {
                    let d_r = read_u16_le(rows[r], blk_off);
                    let d_hi = read_u16_le(rows[r + 8], blk_off);
                    write_u32_le(slab, 1024 + (b64 * 8 + r) * 4, (d_r as u32) | ((d_hi as u32) << 16));
                    for sub in 0..2 {
                        let k32 = b64 * 2 + sub;
                        let qs_off = blk_off + 2 + sub * 8;
                        let dst_off = (k32 * 8 + r) * 16;
                        slab[dst_off..dst_off + 8].copy_from_slice(&rows[r][qs_off..qs_off + 8]);
                        slab[dst_off + 8..dst_off + 16]
                            .copy_from_slice(&rows[r + 8][qs_off..qs_off + 8]);
                    }
                }
            }
        }
        BlockKind::Q4K => {
            // [0..2048]: 4-bit tc nibble layout (unsigned 0..15)
            // [2048..2304]: [8 r][2 pair] * 16B header (d, dmin, scales[12])
            let mut q_rows = [[0u8; 256]; 16];
            for row in 0..16 {
                let src = rows[row];
                for c in 0..4 {
                    let base_q = c * 64;
                    let base_b = 16 + c * 32;
                    for i in 0..32 {
                        let b = src[base_b + i];
                        q_rows[row][base_q + i] = b & 0x0F;
                        q_rows[row][base_q + 32 + i] = b >> 4;
                    }
                }
            }
            pack_4bit_tc_nibble_layout(&q_rows, &mut slab[0..2048]);
            for r in 0..8 {
                let dst_off = 2048 + r * 32;
                slab[dst_off..dst_off + 16].copy_from_slice(&rows[r][0..16]);
                slab[dst_off + 16..dst_off + 32].copy_from_slice(&rows[r + 8][0..16]);
            }
        }
        BlockKind::Iq4Xs => {
            // [0..2048]: 4-bit tc nibble layout (LUT idx 0..15)
            // [2048..2176]: [8 r] * 16B (8B hdr row r, 8B hdr row r+8)
            let mut q_rows = [[0u8; 256]; 16];
            for row in 0..16 {
                let src = rows[row];
                for ib in 0..8 {
                    let base_q = ib * 32;
                    let base_b = 8 + ib * 16;
                    for j in 0..16 {
                        let b = src[base_b + j];
                        q_rows[row][base_q + j] = b & 0x0F;
                        q_rows[row][base_q + 16 + j] = b >> 4;
                    }
                }
            }
            pack_4bit_tc_nibble_layout(&q_rows, &mut slab[0..2048]);
            for r in 0..8 {
                let dst_off = 2048 + r * 16;
                slab[dst_off..dst_off + 8].copy_from_slice(&rows[r][0..8]);
                slab[dst_off + 8..dst_off + 16].copy_from_slice(&rows[r + 8][0..8]);
            }
        }
        BlockKind::Q2K => {
            // [0..64]: uint2 dm[8 r] (.x=half2(d,dmin)[r], .y=half2(d,dmin)[r+8])
            // [64..320]: u32 scales[8 k32][8 r] (b0=sc_lo_r, b1=sc_hi_r, b2=sc_lo_hi, b3=sc_hi_hi)
            // [320..1344]: uint4 qs[8 k32][8 r] (8B linear 2-bit codes for row r, 8B for row r+8)
            for r in 0..8 {
                slab[r * 8..r * 8 + 4].copy_from_slice(&rows[r][80..84]);
                slab[r * 8 + 4..r * 8 + 8].copy_from_slice(&rows[r + 8][80..84]);
            }
            let mut lin_q = [[0u8; 64]; 16];
            for row in 0..16 {
                let src_qs = &rows[row][16..80];
                let mut out_q = [0u8; 256];
                let mut idx = 0usize;
                for n in 0..2 {
                    let q = &src_qs[n * 32..n * 32 + 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        for &b in &q[..16] {
                            out_q[idx] = (b >> shift) & 3;
                            idx += 1;
                        }
                        for &b in &q[16..] {
                            out_q[idx] = (b >> shift) & 3;
                            idx += 1;
                        }
                    }
                }
                for b in 0..64 {
                    lin_q[row][b] = out_q[b * 4]
                        | (out_q[b * 4 + 1] << 2)
                        | (out_q[b * 4 + 2] << 4)
                        | (out_q[b * 4 + 3] << 6);
                }
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let sc_off = 64 + (k32 * 8 + r) * 4;
                    slab[sc_off] = rows[r][k32 * 2];
                    slab[sc_off + 1] = rows[r][k32 * 2 + 1];
                    slab[sc_off + 2] = rows[r + 8][k32 * 2];
                    slab[sc_off + 3] = rows[r + 8][k32 * 2 + 1];

                    let qs_off = 320 + (k32 * 8 + r) * 16;
                    slab[qs_off..qs_off + 8].copy_from_slice(&lin_q[r][k32 * 8..k32 * 8 + 8]);
                    slab[qs_off + 8..qs_off + 16]
                        .copy_from_slice(&lin_q[r + 8][k32 * 8..k32 * 8 + 8]);
                }
            }
        }
        BlockKind::Q3K => {
            // Lane-major k4-tiled layout (1824 B):
            // [0..32): u32 d[8 r] (half2(d_r, d_{r+8}))
            // for k4=0..3, block at 32 + k4*448:
            //   +0..256:   u32 qs[2 sub][32 lane] bytes = code bytes a0,a2,a1,a3
            //   +256..384: u16 hm[2 sub][32 lane] nibbles = high-bit nibbles a0,a2,a1,a3
            //   +384..448: u32 sc[2 sub][8 r] bytes = sc_lo0,sc_lo1,sc_hi0,sc_hi1
            //              (signed 6-bit scale + 32, one byte per 16-value half)
            let mut old = [0u8; 1760];
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 108);
                let d_hi = read_u16_le(rows[r + 8], 108);
                write_u32_le(&mut old, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
                for w in 0..3 {
                    write_u32_le(&mut old, 32 + (w * 8 + r) * 4, read_u32_le(rows[r], 96 + w * 4));
                    write_u32_le(
                        &mut old,
                        32 + ((w + 3) * 8 + r) * 4,
                        read_u32_le(rows[r + 8], 96 + w * 4),
                    );
                }
            }
            let mut lin_q = [[0u8; 64]; 16];
            let mut lin_h = [[0u32; 8]; 16];
            for row in 0..16 {
                let hm = &rows[row][0..32];
                let qs = &rows[row][32..96];
                let mut out_q = [0u8; 256];
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for j in 0..4 {
                        let k32 = n * 4 + j;
                        let shift = j * 2;
                        let m = 1u8 << k32;
                        let mut hbits = 0u32;
                        for l in 0..16 {
                            out_q[k32 * 32 + l] = (q[l] >> shift) & 3;
                            if (hm[l] & m) != 0 {
                                hbits |= 1u32 << l;
                            }
                        }
                        for l in 0..16 {
                            out_q[k32 * 32 + 16 + l] = (q[l + 16] >> shift) & 3;
                            if (hm[l + 16] & m) != 0 {
                                hbits |= 1u32 << (l + 16);
                            }
                        }
                        lin_h[row][k32] = hbits;
                    }
                }
                for b in 0..64 {
                    lin_q[row][b] = out_q[b * 4]
                        | (out_q[b * 4 + 1] << 2)
                        | (out_q[b * 4 + 2] << 4)
                        | (out_q[b * 4 + 3] << 6);
                }
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let h_off = 224 + (k32 * 8 + r) * 8;
                    write_u32_le(&mut old, h_off, lin_h[r][k32]);
                    write_u32_le(&mut old, h_off + 4, lin_h[r + 8][k32]);

                    let q_off = 736 + (k32 * 8 + r) * 16;
                    old[q_off..q_off + 8].copy_from_slice(&lin_q[r][k32 * 8..k32 * 8 + 8]);
                    old[q_off + 8..q_off + 16]
                        .copy_from_slice(&lin_q[r + 8][k32 * 8..k32 * 8 + 8]);
                }
            }
            slab[0..32].copy_from_slice(&old[0..32]);
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let blk = 32 + k4 * 448;
                let w_idx = if (k32 & 2) != 0 { 1usize } else { 0 };
                let shift4 = if k32 >= 4 { 4u32 } else { 0 };
                let shift2 = ((k32 >> 1) * 2) as u32;
                let bsh = sub * 16;
                for r in 0..8 {
                    let wr = read_u32_le(&old, 32 + (w_idx * 8 + r) * 4);
                    let w2r = read_u32_le(&old, 32 + (2 * 8 + r) * 4);
                    let aux_r = ((wr >> shift4) & 0x0F0F_0F0F)
                        | (((w2r >> shift2) & 0x0303_0303) << 4);
                    let wh = read_u32_le(&old, 32 + ((3 + w_idx) * 8 + r) * 4);
                    let w2h = read_u32_le(&old, 32 + (5 * 8 + r) * 4);
                    let aux_hi = ((wh >> shift4) & 0x0F0F_0F0F)
                        | (((w2h >> shift2) & 0x0303_0303) << 4);
                    let so = blk + 384 + sub * 32 + r * 4;
                    slab[so] = ((aux_r >> bsh) & 0xFF) as u8;
                    slab[so + 1] = ((aux_r >> (bsh + 8)) & 0xFF) as u8;
                    slab[so + 2] = ((aux_hi >> bsh) & 0xFF) as u8;
                    slab[so + 3] = ((aux_hi >> (bsh + 8)) & 0xFF) as u8;
                }
                for r in 0..8 {
                    let h_off = 224 + (k32 * 8 + r) * 8;
                    let hmx = read_u32_le(&old, h_off);
                    let hmy = read_u32_le(&old, h_off + 4);
                    let q_off = 736 + (k32 * 8 + r) * 16;
                    let qx = read_u32_le(&old, q_off);
                    let qy = read_u32_le(&old, q_off + 4);
                    let qz = read_u32_le(&old, q_off + 8);
                    let qw = read_u32_le(&old, q_off + 12);
                    for c in 0..4 {
                        let lane = r * 4 + c;
                        let n0 = (hmx >> (4 * c)) & 0xF;
                        let n2 = (hmx >> (16 + 4 * c)) & 0xF;
                        let n1 = (hmy >> (4 * c)) & 0xF;
                        let n3 = (hmy >> (16 + 4 * c)) & 0xF;
                        let hw = (n0 | (n2 << 4) | (n1 << 8) | (n3 << 12)) as u16;
                        write_u16_le(slab, blk + 256 + sub * 64 + lane * 2, hw);
                        let byte = |w: u32| (w >> (8 * c)) & 0xFF;
                        let word =
                            byte(qx) | (byte(qy) << 8) | (byte(qz) << 16) | (byte(qw) << 24);
                        write_u32_le(slab, blk + sub * 128 + lane * 4, word);
                    }
                }
            }
        }
        BlockKind::Iq2Xxs => {
            // [0..32]: u32 d[8 r]
            // [32..1056]: uint4 aux[8 k32][8 r] (8B row r, 8B row r+8)
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(slab, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
            }
            for k32 in 0..8 {
                let src_off = 2 + k32 * 8;
                for r in 0..8 {
                    let dst_off = 32 + (k32 * 8 + r) * 16;
                    slab[dst_off..dst_off + 8].copy_from_slice(&rows[r][src_off..src_off + 8]);
                    slab[dst_off + 8..dst_off + 16]
                        .copy_from_slice(&rows[r + 8][src_off..src_off + 8]);
                }
            }
        }
        BlockKind::Iq2Xs => {
            // [0..32]: u32 d[8 r]
            // [32..160]: u16 scales[8 k32][8 r] (lo byte = row r, hi byte = row r+8)
            // [160..1184]: uint4 qs[8 k32][8 r] (8B row r, 8B row r+8)
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(slab, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
            }
            for k32 in 0..8 {
                let q_src = 2 + k32 * 8;
                for r in 0..8 {
                    let sc_val = (rows[r][66 + k32] as u16) | ((rows[r + 8][66 + k32] as u16) << 8);
                    write_u16_le(slab, 32 + (k32 * 8 + r) * 2, sc_val);

                    let q_dst = 160 + (k32 * 8 + r) * 16;
                    slab[q_dst..q_dst + 8].copy_from_slice(&rows[r][q_src..q_src + 8]);
                    slab[q_dst + 8..q_dst + 16].copy_from_slice(&rows[r + 8][q_src..q_src + 8]);
                }
            }
        }
        BlockKind::Iq2S => {
            // Lane-major k4-tiled layout (1312 B, zero growth):
            // [0..32): u32 d[8 r]
            // for k4=0..3, block at 32 + k4*320:
            //   +0..128:   u32 idxw[2 sub][8 r][2 g] bytes [A[g],A[g+2],C[g],C[g+2]]
            //              A=qs bytes row r (groups 0..3), C=qs bytes row r+8
            //   +128..256: u16 sgn[2 sub][32 lane] nibbles [a0,a2,a1,a3]
            //              = nib(B[l0],half), nib(B[l0+2],half), nib(D[l0],half), nib(D[l0+2],half)
            //   +256..320: u32 hdr[2 sub][8 r] bytes QH0,QH1,scr,schi
            //              QH_g = h_a0 | h_a2<<2 | h_a1<<4 | h_a3<<6 from qhr/qhhi
            let mut old = [0u8; 1312];
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(&mut old, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let hs_off = 32 + (k32 * 8 + r) * 4;
                    old[hs_off] = rows[r][66 + k32];
                    old[hs_off + 1] = rows[r][74 + k32];
                    old[hs_off + 2] = rows[r + 8][66 + k32];
                    old[hs_off + 3] = rows[r + 8][74 + k32];

                    let q_off = 288 + (k32 * 8 + r) * 16;
                    old[q_off..q_off + 4]
                        .copy_from_slice(&rows[r][2 + k32 * 4..2 + k32 * 4 + 4]);
                    old[q_off + 4..q_off + 8]
                        .copy_from_slice(&rows[r][34 + k32 * 4..34 + k32 * 4 + 4]);
                    old[q_off + 8..q_off + 12]
                        .copy_from_slice(&rows[r + 8][2 + k32 * 4..2 + k32 * 4 + 4]);
                    old[q_off + 12..q_off + 16]
                        .copy_from_slice(&rows[r + 8][34 + k32 * 4..34 + k32 * 4 + 4]);
                }
            }
            slab[0..32].copy_from_slice(&old[0..32]);
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let base = 32 + k4 * 320;
                for r in 0..8 {
                    let hs_off = 32 + (k32 * 8 + r) * 4;
                    let qhr = old[hs_off] as u32;
                    let scr = old[hs_off + 1] as u32;
                    let qhhi = old[hs_off + 2] as u32;
                    let schi = old[hs_off + 3] as u32;

                    let q_off = 288 + (k32 * 8 + r) * 16;
                    let a = &old[q_off..q_off + 4];
                    let b = &old[q_off + 4..q_off + 8];
                    let c = &old[q_off + 8..q_off + 12];
                    let d = &old[q_off + 12..q_off + 16];

                    for g in 0..2 {
                        let dst = base + sub * 64 + (r * 2 + g) * 4;
                        slab[dst] = a[g];
                        slab[dst + 1] = a[g + 2];
                        slab[dst + 2] = c[g];
                        slab[dst + 3] = c[g + 2];
                    }
                    for cc in 0..4usize {
                        let l0 = cc >> 1;
                        let l1 = 2 + l0;
                        let half = cc & 1;
                        let nib = |byte: u8| -> u16 { ((byte >> (4 * half)) & 0x0F) as u16 };
                        let s16 = nib(b[l0])
                            | (nib(b[l1]) << 4)
                            | (nib(d[l0]) << 8)
                            | (nib(d[l1]) << 12);
                        write_u16_le(slab, base + 128 + sub * 64 + (r * 4 + cc) * 2, s16);
                    }
                    let mut qh = [0u32; 2];
                    for (g, qh_g) in qh.iter_mut().enumerate() {
                        let h_a0 = (qhr >> (2 * g)) & 3;
                        let h_a2 = (qhr >> (4 + 2 * g)) & 3;
                        let h_a1 = (qhhi >> (2 * g)) & 3;
                        let h_a3 = (qhhi >> (4 + 2 * g)) & 3;
                        *qh_g = h_a0 | (h_a2 << 2) | (h_a1 << 4) | (h_a3 << 6);
                    }
                    let hdr = qh[0] | (qh[1] << 8) | (scr << 16) | (schi << 24);
                    write_u32_le(slab, base + 256 + sub * 32 + r * 4, hdr);
                }
            }
        }
        BlockKind::Iq3Xxs => {
            // Lane-major k4-tiled layout (1632 B):
            // [0..32): u32 d[8 r]
            // for k4=0..3, block at 32 + k4*400:
            //   +0..256:   grid indices [lane][2 k32 x u32] (bytes a0,a2,a1,a3)
            //   +256..384: sign4s [lane][2 k32 x u16] (nibbles a0,a2,a1,a3)
            //   +384..400: usc [r][2 k32 bytes] (lo nib=row r, hi nib=row r+8)
            let mut old = [0u8; 1568];
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(&mut old, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let aux_off = 32 + (k32 * 8 + r) * 8;
                    old[aux_off..aux_off + 4]
                        .copy_from_slice(&rows[r][66 + k32 * 4..66 + k32 * 4 + 4]);
                    old[aux_off + 4..aux_off + 8]
                        .copy_from_slice(&rows[r + 8][66 + k32 * 4..66 + k32 * 4 + 4]);

                    let q_off = 544 + (k32 * 8 + r) * 16;
                    old[q_off..q_off + 8]
                        .copy_from_slice(&rows[r][2 + k32 * 8..2 + k32 * 8 + 8]);
                    old[q_off + 8..q_off + 16]
                        .copy_from_slice(&rows[r + 8][2 + k32 * 8..2 + k32 * 8 + 8]);
                }
            }
            slab[0..32].copy_from_slice(&old[0..32]);
            for r in 0..8 {
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let l0 = c >> 1;
                    let l1 = 2 + l0;
                    let half = c & 1;
                    for k32 in 0..8 {
                        let aux_off = 32 + (k32 * 8 + r) * 8;
                        let ax = read_u32_le(&old, aux_off);
                        let ay = read_u32_le(&old, aux_off + 4);
                        let s4 = |word: u32, l: usize| -> u8 {
                            let field = (word >> (7 * l)) & 127;
                            let p = field.count_ones() & 1;
                            let sw = field ^ (p << 7);
                            ((sw >> (half * 4)) & 0xF) as u8
                        };
                        let s16 = s4(ax, l0) as u16
                            | ((s4(ax, l1) as u16) << 4)
                            | ((s4(ay, l0) as u16) << 8)
                            | ((s4(ay, l1) as u16) << 12);
                        let q_off = 544 + (k32 * 8 + r) * 16;
                        let qx = read_u32_le(&old, q_off);
                        let qy = read_u32_le(&old, q_off + 4);
                        let qz = read_u32_le(&old, q_off + 8);
                        let qw = read_u32_le(&old, q_off + 12);
                        let byte = |w: u32| (w >> (8 * c)) & 0xFF;
                        let idxs = byte(qx) | (byte(qy) << 8) | (byte(qz) << 16) | (byte(qw) << 24);
                        let ubyte = ((ax >> 28) & 0xF) as u8 | ((((ay >> 28) & 0xF) as u8) << 4);
                        let k4 = k32 >> 1;
                        let sub = k32 & 1;
                        let blk = 32 + k4 * 400;
                        write_u32_le(slab, blk + lane * 8 + sub * 4, idxs);
                        write_u16_le(slab, blk + 256 + lane * 4 + sub * 2, s16);
                        slab[blk + 384 + r * 2 + sub] = ubyte;
                    }
                }
            }
        }
        BlockKind::Iq3S => {
            // Lane-major k4-tiled layout (1760 B):
            // [0..32): u32 d[8 r]
            // [32..96): uint2 scales[8 r] (unchanged)
            // for k4=0..3, block at 96 + k4*416:
            //   +0..256:   grid low bytes [lane][2 k32 x u32] (a0,a2,a1,a3)
            //   +256..384: sign4s [lane][2 k32 x u16] (nibbles a0,a2,a1,a3)
            //   +384..416: highbits [lane][1B: sub0 h4 low nibble, sub1 h4 high nibble]
            let mut old = [0u8; 1760];
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(&mut old, r * 4, (d_r as u32) | ((d_hi as u32) << 16));

                let sc_off = 32 + r * 8;
                old[sc_off..sc_off + 4].copy_from_slice(&rows[r][106..110]);
                old[sc_off + 4..sc_off + 8].copy_from_slice(&rows[r + 8][106..110]);

                for k64 in 0..4 {
                    let qh_off = 96 + (k64 * 8 + r) * 4;
                    old[qh_off] = rows[r][66 + k64 * 2];
                    old[qh_off + 1] = rows[r][66 + k64 * 2 + 1];
                    old[qh_off + 2] = rows[r + 8][66 + k64 * 2];
                    old[qh_off + 3] = rows[r + 8][66 + k64 * 2 + 1];
                }
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let q_off = 224 + (k32 * 8 + r) * 16;
                    old[q_off..q_off + 8]
                        .copy_from_slice(&rows[r][2 + k32 * 8..2 + k32 * 8 + 8]);
                    old[q_off + 8..q_off + 16]
                        .copy_from_slice(&rows[r + 8][2 + k32 * 8..2 + k32 * 8 + 8]);

                    let s_off = 1248 + (k32 * 8 + r) * 8;
                    old[s_off..s_off + 4]
                        .copy_from_slice(&rows[r][74 + k32 * 4..74 + k32 * 4 + 4]);
                    old[s_off + 4..s_off + 8]
                        .copy_from_slice(&rows[r + 8][74 + k32 * 4..74 + k32 * 4 + 4]);
                }
            }
            slab[0..96].copy_from_slice(&old[0..96]);
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let blk = 96 + k4 * 416;
                for r in 0..8 {
                    let qh_w = read_u32_le(&old, 96 + ((k32 >> 1) * 8 + r) * 4);
                    let qhr = (qh_w >> ((k32 & 1) * 8)) & 0xFF;
                    let qhhi = (qh_w >> (16 + (k32 & 1) * 8)) & 0xFF;
                    let q_off = 224 + (k32 * 8 + r) * 16;
                    let qx = read_u32_le(&old, q_off);
                    let qy = read_u32_le(&old, q_off + 4);
                    let qz = read_u32_le(&old, q_off + 8);
                    let qw = read_u32_le(&old, q_off + 12);
                    let s_off = 1248 + (k32 * 8 + r) * 8;
                    let sx = read_u32_le(&old, s_off);
                    let sy = read_u32_le(&old, s_off + 4);
                    for c in 0..4 {
                        let lane = r * 4 + c;
                        let h4 = ((qhr >> c) & 1)
                            | (((qhr >> (4 + c)) & 1) << 1)
                            | (((qhhi >> c) & 1) << 2)
                            | (((qhhi >> (4 + c)) & 1) << 3);
                        let byte = |w: u32| (w >> (8 * c)) & 0xFF;
                        let lows = byte(qx) | (byte(qy) << 8) | (byte(qz) << 16) | (byte(qw) << 24);
                        let s16 = ((sx >> (c * 4)) & 0xF) as u16
                            | (((sx >> (16 + c * 4)) & 0xF) as u16) << 4
                            | (((sy >> (c * 4)) & 0xF) as u16) << 8
                            | (((sy >> (16 + c * 4)) & 0xF) as u16) << 12;
                        write_u32_le(slab, blk + lane * 8 + sub * 4, lows);
                        write_u16_le(slab, blk + 256 + lane * 4 + sub * 2, s16);
                        let hb = &mut slab[blk + 384 + lane];
                        if sub == 0 {
                            *hb = (*hb & 0xF0) | h4 as u8;
                        } else {
                            *hb = (*hb & 0x0F) | ((h4 as u8) << 4);
                        }
                    }
                }
            }
        }
        BlockKind::Iq1S => {
            // [0..32]: u32 d[8 r]
            // [32..544]: uint2 qs[8 k32][8 r] (4B row r, 4B row r+8)
            // [544..800]: u32 qh[8 k32][8 r] (lo16=qh_r, hi16=qh_hi)
            for r in 0..8 {
                let d_r = read_u16_le(rows[r], 0);
                let d_hi = read_u16_le(rows[r + 8], 0);
                write_u32_le(slab, r * 4, (d_r as u32) | ((d_hi as u32) << 16));
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let q_off = 32 + (k32 * 8 + r) * 8;
                    slab[q_off..q_off + 4]
                        .copy_from_slice(&rows[r][2 + k32 * 4..2 + k32 * 4 + 4]);
                    slab[q_off + 4..q_off + 8]
                        .copy_from_slice(&rows[r + 8][2 + k32 * 4..2 + k32 * 4 + 4]);

                    let h_r = read_u16_le(rows[r], 34 + k32 * 2);
                    let h_hi = read_u16_le(rows[r + 8], 34 + k32 * 2);
                    write_u32_le(slab, 544 + (k32 * 8 + r) * 4, (h_r as u32) | ((h_hi as u32) << 16));
                }
            }
        }
        BlockKind::Iq1M => {
            // [0..128]: uint4 scales[8 r] (8B scales row r, 8B scales row r+8)
            // [128..640]: uint2 qs[8 k32][8 r] (4B row r, 4B row r+8)
            // [640..896]: u32 qh[8 k32][8 r] (lo16=qh2_r, hi16=qh2_hi)
            for r in 0..8 {
                let sc_off = r * 16;
                slab[sc_off..sc_off + 8].copy_from_slice(&rows[r][48..56]);
                slab[sc_off + 8..sc_off + 16].copy_from_slice(&rows[r + 8][48..56]);
            }
            for k32 in 0..8 {
                for r in 0..8 {
                    let q_off = 128 + (k32 * 8 + r) * 8;
                    slab[q_off..q_off + 4].copy_from_slice(&rows[r][k32 * 4..k32 * 4 + 4]);
                    slab[q_off + 4..q_off + 8].copy_from_slice(&rows[r + 8][k32 * 4..k32 * 4 + 4]);

                    let h_r = read_u16_le(rows[r], 32 + k32 * 2);
                    let h_hi = read_u16_le(rows[r + 8], 32 + k32 * 2);
                    write_u32_le(slab, 640 + (k32 * 8 + r) * 4, (h_r as u32) | ((h_hi as u32) << 16));
                }
            }
        }
    }
}
