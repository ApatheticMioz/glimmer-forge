use crate::config::ModelConfig;
use crate::cuda::{vram_info, DevBuf};
use crate::gguf::{ggml_type_name, validate_uniform_q4k_bytes, GgmlType, GgufFile};
use anyhow::{anyhow, bail, Result};
use half::f16;
use rayon::prelude::*;
use std::path::PathBuf;

pub const GROUP: usize = 256;
pub const TILE: usize = 16;
pub const TILE_W_BYTES: usize = 2048; // 16 rows x 256 cols x 4 bits

/// Number of K-slabs (each slab has <= 32 groups of 256 cols so zero-point mma is <= 2 ops).
#[inline]
pub fn num_slabs(k: usize) -> usize {
    match k {
        33280 => 5, // 130 groups -> 5 x 26
        19968 => 3, // 78 groups  -> 3 x 26
        6656 => 1,  // 26 groups  -> 1 x 26
        4096 => 1,  // 16 groups  -> 1 x 16
        _ => {
            let groups = k / GROUP;
            groups.div_ceil(32)
        }
    }
}

/// GPU-resident packed Q4G256_TC matrix ready for sm_86 mma.m16n8k32 + mma.m16n8k16 zero-point fold.
pub struct Q4TcMatrix {
    pub rows: usize,
    pub cols: usize,
    pub slabs: usize,
    pub groups_per_slab: usize,
    pub w: DevBuf,  // [n_tiles][n_groups][32 lanes][64 bytes]
    pub s: DevBuf,  // [n_tiles][n_groups][8 r%8][2 r/8] fp16 (s_eff = s / 16.0)
    pub z: DevBuf,  // [n_tiles][slabs][32 lanes][16 u16 (8 pairs)] fp16 (z = m - 8*s)
}

/// Row-major Q4G256 matrix (for fast token_embd lookup on GPU).
pub struct Q4RowMatrix {
    pub qs: DevBuf, // [rows][cols/2] packed u8 (low=even, high=odd)
    pub sm: DevBuf, // [rows][cols/256] (fp16 s, fp16 m) = 4 bytes/group
}

/// Extract uniform (s, m) and 256 raw 4-bit nibbles q[0..256] from one 144-byte Q4_K block.
/// Rejects non-uniform Q4_K blocks (different sub-block scales/mins across the 8x32 sub-blocks).
#[inline]
fn decode_q4k_block(blk: &[u8], q_out: &mut [u8; 256]) -> Result<(f32, f32)> {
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

/// GPU-resident QEngine-repacked Q4G256_TC matrix (`lo=q`, `hi=q^8`, packed `half2` `{o, s/grid}` + per-row `grid`).
pub struct Q4TcQeMatrix {
    pub rows: usize,
    pub cols: usize,
    pub w: DevBuf,    // [n_tiles][n_groups][4 k4][32 lanes][16 B]
    pub os: DevBuf,   // [n_tiles][n_groups][8 r8][2 x half2] = 64 B/(tile,group)
    pub grid: DevBuf, // [rows] f32 per-row power-of-2 grid
}

pub enum WeightMat {
    Qe(Q4TcQeMatrix),
    Legacy(Q4TcMatrix),
}

pub fn f32_to_f16_devbuf(vals: &[f32]) -> Result<DevBuf> {
    let h: Vec<u16> = vals.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    DevBuf::from_slice(&h)
}

/// Host-side QEngine-format repack of vertically stacked uniform Q4_K tensors.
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

pub struct LayerWeights {
    pub is_swa: bool,
    pub attn_norm: DevBuf,         // [6656] f32
    pub attn_norm_f16: DevBuf,     // [6656] fp16
    pub qkvg: WeightMat,           // [8704, 6656] = Q(4096) | K(256) | V(256) | Gate(4096)
    pub q_norm: DevBuf,            // [128] f32
    pub k_norm: DevBuf,            // [128] f32
    pub wo: WeightMat,             // [6656, 4096]
    pub post_attn_norm: DevBuf,    // [6656] f32
    pub post_attn_norm_f16: DevBuf,// [6656] fp16
    pub ffn_norm: DevBuf,          // [6656] f32
    pub ffn_norm_f16: DevBuf,      // [6656] fp16
    pub ffn_gu: WeightMat,         // [39936, 6656] = Gate(19968) | Up(19968)
    pub ffn_down: WeightMat,       // [6656, 19968]
    pub post_ffn_norm: DevBuf,     // [6656] f32
    pub post_ffn_norm_f16: DevBuf, // [6656] fp16
}

pub struct TargetWeights {
    pub cfg: ModelConfig,
    pub tok_embd: Q4RowMatrix, // [202048, 6656]
    pub layers: Vec<LayerWeights>,
    pub output_norm: DevBuf,   // [6656] f32
    pub output: Q4TcMatrix,    // [202048, 6656]
}

fn check_q4k_tensor_header(g: &GgufFile, name: &str) -> Result<()> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.ggml_type != GgmlType::Q4K {
        bail!(
            "unsupported tensor '{}' type {} (raw_type={}): glimmer-forge Q4TC requires uniform Q4_K weights; \
             mixed-IQ or non-Q4_K GGUFs (e.g. GSQ-RCO IQ3_XXS, AtomicChat IQ4_XS) are supported by glimmer-turbo-win",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
    Ok(())
}

fn read_q4k_uniform(g: &GgufFile, name: &str) -> Result<Vec<u8>> {
    let (_, bytes) = g.tensor_bytes(name)?;
    validate_uniform_q4k_bytes(name, &bytes)?;
    Ok(bytes)
}

impl TargetWeights {
    pub fn load(g: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();
        // Upfront header/type validation before reading bytes or allocating VRAM (rejects wrong GGUFs cleanly)
        check_q4k_tensor_header(g, "token_embd.weight")?;
        check_q4k_tensor_header(g, "output.weight")?;
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                check_q4k_tensor_header(g, &format!("{}.{}", p, suffix))?;
            }
        }

        // Single-pass read + uniform-Q4_K validation (avoids reading the 15+ GiB GGUF twice, which
        // exceeded 120s on WSL /mnt/d 9p storage).
        let emb_bytes = read_q4k_uniform(g, "token_embd.weight")?;
        let tok_embd = pack_q4k_to_row(&emb_bytes, cfg.n_vocab, cfg.n_embd)?;
        drop(emb_bytes);

        let out_bytes = read_q4k_uniform(g, "output.weight")?;
        let output = pack_q4k_stacked_to_tc(&[(&out_bytes, cfg.n_vocab)], cfg.n_embd)?;
        drop(out_bytes);
        let output_norm = DevBuf::from_slice(&g.tensor_f32("output_norm.weight")?)?;

        let use_qe = qe_enabled()?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            let wq = read_q4k_uniform(g, &format!("{}.attn_q.weight", p))?;
            let wk = read_q4k_uniform(g, &format!("{}.attn_k.weight", p))?;
            let wv = read_q4k_uniform(g, &format!("{}.attn_v.weight", p))?;
            let wg = read_q4k_uniform(g, &format!("{}.attn_gate.weight", p))?;
            let qkvg = pack_q4k_stacked_to_mat(
                &[(&wq, q_dim), (&wk, kv_dim), (&wv, kv_dim), (&wg, q_dim)],
                cfg.n_embd,
                use_qe,
            )?;
            drop((wq, wk, wv, wg));

            let wo_b = read_q4k_uniform(g, &format!("{}.attn_output.weight", p))?;
            let wo = pack_q4k_stacked_to_mat(&[(&wo_b, cfg.n_embd)], q_dim, use_qe)?;
            drop(wo_b);

            let fgate = read_q4k_uniform(g, &format!("{}.ffn_gate.weight", p))?;
            let fup = read_q4k_uniform(g, &format!("{}.ffn_up.weight", p))?;
            let ffn_gu = if use_qe {
                WeightMat::Qe(pack_q4k_glu_to_qe(
                    &[(&fgate, cfg.n_ff), (&fup, cfg.n_ff)],
                    cfg.n_embd,
                )?)
            } else {
                pack_q4k_stacked_to_mat(
                    &[(&fgate, cfg.n_ff), (&fup, cfg.n_ff)],
                    cfg.n_embd,
                    false,
                )?
            };
            drop((fgate, fup));

            let fdn = read_q4k_uniform(g, &format!("{}.ffn_down.weight", p))?;
            let ffn_down = pack_q4k_stacked_to_mat(&[(&fdn, cfg.n_embd)], cfg.n_ff, use_qe)?;
            drop(fdn);

            let attn_norm_v = g.tensor_f32(&format!("{}.attn_norm.weight", p))?;
            let post_attn_norm_v = g.tensor_f32(&format!("{}.post_attention_norm.weight", p))?;
            let ffn_norm_v = g.tensor_f32(&format!("{}.ffn_norm.weight", p))?;
            let post_ffn_norm_v = g.tensor_f32(&format!("{}.post_ffw_norm.weight", p))?;

            layers.push(LayerWeights {
                is_swa: cfg.is_swa(il),
                attn_norm: DevBuf::from_slice(&attn_norm_v)?,
                attn_norm_f16: f32_to_f16_devbuf(&attn_norm_v)?,
                qkvg,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?)?,
                wo,
                post_attn_norm: DevBuf::from_slice(&post_attn_norm_v)?,
                post_attn_norm_f16: f32_to_f16_devbuf(&post_attn_norm_v)?,
                ffn_norm: DevBuf::from_slice(&ffn_norm_v)?,
                ffn_norm_f16: f32_to_f16_devbuf(&ffn_norm_v)?,
                ffn_gu,
                ffn_down,
                post_ffn_norm: DevBuf::from_slice(&post_ffn_norm_v)?,
                post_ffn_norm_f16: f32_to_f16_devbuf(&post_ffn_norm_v)?,
            });
        }

        let (free, total) = crate::cuda::vram_info()?;
        tracing::info!(
            "Loaded TargetWeights ({} layers) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            cfg.n_layer,
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            cfg: cfg.clone(),
            tok_embd,
            layers,
            output_norm,
            output,
        })
    }
}

#[derive(Debug, Clone)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraTarget {
    Qkvg,
    Wo,
    FfnGu,
    FfnDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraModuleMapping {
    pub layer: usize,
    pub target: LoraTarget,
    pub out_offset: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

pub fn map_lora_module_name(tensor_base: &str, cfg: &ModelConfig) -> Result<LoraModuleMapping> {
    // Expected format: blk.<layer>.<module>.weight
    let Some(rest) = tensor_base.strip_prefix("blk.") else {
        bail!(
            "unsupported non-block LoRA adapter tensor '{}' (only blk.<layer>.* modules are supported; no silent skip)",
            tensor_base
        );
    };
    let Some((l_str, mod_part)) = rest.split_once('.') else {
        bail!("malformed LoRA tensor name: {}", tensor_base);
    };
    let layer: usize = l_str
        .parse()
        .map_err(|_| anyhow!("invalid layer index in LoRA tensor name: {}", tensor_base))?;
    if layer >= cfg.n_layer {
        bail!("LoRA tensor {} references layer {} >= n_layer {}", tensor_base, layer, cfg.n_layer);
    }
    let module = mod_part.strip_suffix(".weight").unwrap_or(mod_part);
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let mapping = match module {
        "attn_q" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: 0,
            in_dim: cfg.n_embd,
            out_dim: q_dim,
        },
        "attn_k" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim,
            in_dim: cfg.n_embd,
            out_dim: kv_dim,
        },
        "attn_v" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim + kv_dim,
            in_dim: cfg.n_embd,
            out_dim: kv_dim,
        },
        "attn_gate" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim + 2 * kv_dim,
            in_dim: cfg.n_embd,
            out_dim: q_dim,
        },
        "attn_output" => LoraModuleMapping {
            layer,
            target: LoraTarget::Wo,
            out_offset: 0,
            in_dim: q_dim,
            out_dim: cfg.n_embd,
        },
        "ffn_gate" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnGu,
            out_offset: 0,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_ff,
        },
        "ffn_up" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnGu,
            out_offset: cfg.n_ff,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_ff,
        },
        "ffn_down" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnDown,
            out_offset: 0,
            in_dim: cfg.n_ff,
            out_dim: cfg.n_embd,
        },
        other => bail!("unsupported LoRA module '{}' in {}", other, tensor_base),
    };
    Ok(mapping)
}

#[inline]
pub fn compute_lora_eff_scale(alpha: Option<f32>, rank: usize, user_scale: f32) -> Result<f32> {
    if rank == 0 {
        bail!("invalid LoRA rank 0");
    }
    if !user_scale.is_finite() {
        bail!("non-finite user LoRA scale {}", user_scale);
    }
    let a = alpha.ok_or_else(|| anyhow!("missing required adapter.lora.alpha metadata in LoRA GGUF"))?;
    if !a.is_finite() || a <= 0.0 {
        bail!("invalid adapter.lora.alpha={} (must be finite and > 0)", a);
    }
    Ok(user_scale * (a / (rank as f32)))
}

pub struct LoraSlice {
    pub a: DevBuf,       // [rank, in_dim] F16
    pub b: DevBuf,       // [out_dim, rank] F16
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub out_offset: usize,
    pub eff_scale: f32,
}

pub struct LayerLora {
    pub qkvg: Vec<LoraSlice>,
    pub wo: Vec<LoraSlice>,
    pub ffn_gu: Vec<LoraSlice>,
    pub ffn_down: Vec<LoraSlice>,
}

impl LayerLora {
    fn empty() -> Self {
        Self {
            qkvg: Vec::new(),
            wo: Vec::new(),
            ffn_gu: Vec::new(),
            ffn_down: Vec::new(),
        }
    }
}

pub struct TargetLora {
    pub layers: Vec<LayerLora>,
    pub x_buf: DevBuf, // [max_batch, n_ff] F16
    pub h_buf: DevBuf, // [max_batch, max_rank] F32
    pub summary: String,
}

impl TargetLora {
    pub fn load(specs: &[LoraSpec], cfg: &ModelConfig, max_batch: usize) -> Result<Option<Self>> {
        if specs.is_empty() {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let mut layers: Vec<LayerLora> = (0..cfg.n_layer).map(|_| LayerLora::empty()).collect();
        let mut max_rank = 1usize;
        let mut total_weight_bytes = 0usize;
        let mut adapter_descs = Vec::with_capacity(specs.len());

        // Pre-estimate total host->device size before allocating so VRAM OOM fails cleanly upfront
        let mut est_weight_bytes = 0usize;
        let mut opened = Vec::with_capacity(specs.len());
        for spec in specs {
            let g = GgufFile::open(&spec.path, false)?;
            for (name, info) in &g.tensors {
                if name.ends_with(".lora_a") || name.ends_with(".lora_b") {
                    let elems: usize = info.dims.iter().product();
                    est_weight_bytes += elems * 2;
                }
            }
            opened.push((spec, g));
        }
        let scratch_est = max_batch * cfg.n_ff * 2 + max_batch * 64 * 4;
        let (free_now, _) = vram_info()?;
        if est_weight_bytes + scratch_est > free_now {
            bail!(
                "insufficient VRAM for LoRA adapters: need {:.1} MiB ({:.1} MiB weights + {:.1} MiB scratch), only {:.1} MiB free",
                (est_weight_bytes + scratch_est) as f64 / (1024.0 * 1024.0),
                est_weight_bytes as f64 / (1024.0 * 1024.0),
                scratch_est as f64 / (1024.0 * 1024.0),
                free_now as f64 / (1024.0 * 1024.0),
            );
        }

        for (spec, g) in opened {
            let alpha = g
                .metadata
                .get("adapter.lora.alpha")
                .or_else(|| g.metadata.get("adapter.lora_alpha"))
                .and_then(|v| v.as_f32());

            let mut a_names: Vec<String> = g
                .tensors
                .keys()
                .filter(|k| k.ends_with(".lora_a"))
                .cloned()
                .collect();
            a_names.sort();
            if a_names.is_empty() {
                bail!("LoRA GGUF '{}' contains no *.lora_a tensors", spec.path.display());
            }

            let mut n_loaded = 0usize;
            let mut adapter_rank = 0usize;

            for a_name in a_names {
                let base = a_name.strip_suffix(".lora_a").unwrap();
                let b_name = format!("{}.lora_b", base);
                if !g.tensors.contains_key(&b_name) {
                    bail!("LoRA GGUF '{}' missing pair tensor '{}'", spec.path.display(), b_name);
                }
                let mapping = map_lora_module_name(base, cfg)?;

                let (a_dims, a_f16) = g.tensor_f16_converted(&a_name)?;
                let (b_dims, b_f16) = g.tensor_f16_converted(&b_name)?;
                if a_dims.len() != 2 || b_dims.len() != 2 {
                    bail!("LoRA tensors {} / {} must be 2D, got {:?} / {:?}", a_name, b_name, a_dims, b_dims);
                }
                let (a_in, rank) = (a_dims[0], a_dims[1]);
                let (b_rank, b_out) = (b_dims[0], b_dims[1]);
                if a_in != mapping.in_dim || b_out != mapping.out_dim || rank != b_rank || rank == 0 {
                    bail!(
                        "LoRA shape mismatch for {}: A={:?}, B={:?}, expected in={} out={}",
                        base, a_dims, b_dims, mapping.in_dim, mapping.out_dim
                    );
                }
                if a_f16.len() != rank * mapping.in_dim || b_f16.len() != mapping.out_dim * rank {
                    bail!("LoRA element count mismatch for {}", base);
                }

                max_rank = max_rank.max(rank);
                adapter_rank = adapter_rank.max(rank);
                let eff_scale = compute_lora_eff_scale(alpha, rank, spec.scale)?;
                let a_buf = DevBuf::from_slice(&a_f16)?;
                let b_buf = DevBuf::from_slice(&b_f16)?;
                total_weight_bytes += a_buf.bytes + b_buf.bytes;

                let slice = LoraSlice {
                    a: a_buf,
                    b: b_buf,
                    rank,
                    in_dim: mapping.in_dim,
                    out_dim: mapping.out_dim,
                    out_offset: mapping.out_offset,
                    eff_scale,
                };
                match mapping.target {
                    LoraTarget::Qkvg => layers[mapping.layer].qkvg.push(slice),
                    LoraTarget::Wo => layers[mapping.layer].wo.push(slice),
                    LoraTarget::FfnGu => layers[mapping.layer].ffn_gu.push(slice),
                    LoraTarget::FfnDown => layers[mapping.layer].ffn_down.push(slice),
                }
                n_loaded += 1;
            }

            if n_loaded == 0 {
                bail!("LoRA GGUF '{}' had 0 supported block adapter pairs", spec.path.display());
            }
            adapter_descs.push(format!(
                "{}(r={}, alpha={:?}, scale={:.2}, pairs={})",
                spec.path.file_name().and_then(|s| s.to_str()).unwrap_or("lora"),
                adapter_rank,
                alpha,
                spec.scale,
                n_loaded
            ));
        }

        let x_buf = DevBuf::alloc(max_batch * cfg.n_ff * 2)?;
        let h_buf = DevBuf::alloc(max_batch * max_rank * 4)?;
        let total_vram_bytes = total_weight_bytes + x_buf.bytes + h_buf.bytes;
        let summary = adapter_descs.join(" + ");

        let (free, total) = vram_info()?;
        tracing::info!(
            "Loaded LoRA [{}] in {:.2}s | LoRA VRAM {:.1} MiB ({:.1} MiB weights + {:.1} MiB scratch) | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            summary,
            t0.elapsed().as_secs_f64(),
            total_vram_bytes as f64 / (1024.0 * 1024.0),
            total_weight_bytes as f64 / (1024.0 * 1024.0),
            (x_buf.bytes + h_buf.bytes) as f64 / (1024.0 * 1024.0),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Some(Self {
            layers,
            x_buf,
            h_buf,
            summary,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> ModelConfig {
        ModelConfig {
            n_layer: 52,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_head_kv: 2,
            head_dim: 128,
            n_vocab: 202048,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_freq_base: 500000.0,
            logit_scale: 0.196,
            final_logit_softcap: 20.0,
            swa_window: 2048,
            swa_pattern: vec![true; 52],
            bos_token_id: 200000,
            eos_token_id: 200001,
            eot_token_id: 200008,
            pad_token_id: 200018,
            default_temp: 1.0,
            default_top_p: 0.95,
            default_top_k: 64,
        }
    }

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

    #[test]
    fn lora_module_mapping_matches_fused_slices() {
        let cfg = test_cfg();
        let q = map_lora_module_name("blk.0.attn_q.weight", &cfg).unwrap();
        assert_eq!((q.target, q.out_offset, q.in_dim, q.out_dim), (LoraTarget::Qkvg, 0, 6656, 4096));
        let k = map_lora_module_name("blk.51.attn_k.weight", &cfg).unwrap();
        assert_eq!((k.target, k.out_offset, k.in_dim, k.out_dim), (LoraTarget::Qkvg, 4096, 6656, 256));
        let v = map_lora_module_name("blk.12.attn_v.weight", &cfg).unwrap();
        assert_eq!((v.target, v.out_offset, v.in_dim, v.out_dim), (LoraTarget::Qkvg, 4352, 6656, 256));
        let g = map_lora_module_name("blk.3.attn_gate.weight", &cfg).unwrap();
        assert_eq!((g.target, g.out_offset, g.in_dim, g.out_dim), (LoraTarget::Qkvg, 4608, 6656, 4096));
        let o = map_lora_module_name("blk.7.attn_output.weight", &cfg).unwrap();
        assert_eq!((o.target, o.out_offset, o.in_dim, o.out_dim), (LoraTarget::Wo, 0, 4096, 6656));
        let fg = map_lora_module_name("blk.9.ffn_gate.weight", &cfg).unwrap();
        assert_eq!((fg.target, fg.out_offset, fg.in_dim, fg.out_dim), (LoraTarget::FfnGu, 0, 6656, 19968));
        let fu = map_lora_module_name("blk.9.ffn_up.weight", &cfg).unwrap();
        assert_eq!((fu.target, fu.out_offset, fu.in_dim, fu.out_dim), (LoraTarget::FfnGu, 19968, 6656, 19968));
        let fd = map_lora_module_name("blk.9.ffn_down.weight", &cfg).unwrap();
        assert_eq!((fd.target, fd.out_offset, fd.in_dim, fd.out_dim), (LoraTarget::FfnDown, 0, 19968, 6656));
        assert!(map_lora_module_name("token_embd.weight", &cfg).is_err());
        assert!(map_lora_module_name("output.weight", &cfg).is_err());
        assert!(map_lora_module_name("blk.52.attn_output.weight", &cfg).is_err());
    }

    #[test]
    fn lora_alpha_scale_rejects_invalid_and_computes_positive() {
        assert!((compute_lora_eff_scale(Some(32.0), 32, 1.0).unwrap() - 1.0).abs() < 1e-6);
        assert!((compute_lora_eff_scale(Some(16.0), 32, 0.8).unwrap() - 0.4).abs() < 1e-6);
        assert!(compute_lora_eff_scale(Some(0.0), 2, 1.5).is_err());
        assert!(compute_lora_eff_scale(Some(-4.0), 16, 1.0).is_err());
        assert!(compute_lora_eff_scale(Some(f32::NAN), 16, 1.0).is_err());
        assert!(compute_lora_eff_scale(None, 16, 0.75).is_err());
    }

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
