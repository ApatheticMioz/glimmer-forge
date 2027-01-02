#include "dflash/common.cuh"
#include "../iq/iq_decode.cuh" // c_iq3s_grid, apply_sign4, half2_to_floats
#include <cstdio>
#include <cstdlib>

// Two-stage 1-bit bmma (xor.popc) vocabulary screen head for DFlash-2
// drafting: pack W_sign [n_vtiles][26][32][16 B] once, 3-bitplane quant of
// (h * col_abs), Stage 1 bmma streams W_sign once keeping top-C_w per
// warp/row, Stage 2 exact FP32 dots on V_cand candidates only, Stage 3
// fused top-16. Stage 1 keeps only C_w tokens per warp/row, so the caller
// scores ids < 16 * first_tile exactly (dense GEMM + top-k) and Stage 3
// merges that top-16 with the screened tail.

static constexpr int SC_NG = 26; // 6656 / 256
static constexpr int SC_K = 6656;
static constexpr int SC_N_CTA = 128;
static constexpr int SC_WARPS = 8;
static constexpr int SC_N_WARPS_TOT = SC_N_CTA * SC_WARPS; // 1024
static constexpr int SC_MAX_ROWS = 128; // Supports up to B=8, block_len=16 (120 rows)

__device__ __forceinline__ uint32_t sc_float_to_ordered(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t sc_make_key(float v, int id) {
    return ((uint64_t)sc_float_to_ordered(v) << 32) | (uint64_t)((uint32_t)(~id));
}

__device__ __forceinline__ uint4 sc_ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint64_t sc_warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

// 0. GPU Packer: Q4TcQeMatrix -> W_sign, row_scale, col_abs. Grid (n_vtiles, 26), Block 32.
__global__ void __launch_bounds__(32)
dflash_screen_pack_q4tcqe_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    uint4* __restrict__ w_sign,
    float* __restrict__ row_scale,
    float* __restrict__ col_abs,
    int n_vocab
) {
    const int tile = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const int r = lane >> 2; // 0..7
    const int c = lane & 3;  // 0..3

    const int v_lo = tile * 16 + r;
    const int v_hi = v_lo + 8;
    const bool ok_lo = (v_lo < n_vocab);
    const bool ok_hi = (v_hi < n_vocab);

    const uint2 osv = OS[((size_t)tile * SC_NG + g) * 8 + r];
    const float2 os_lo = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
    const float2 os_hi = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
    const float o_lo = os_lo.x;
    const float s_lo = os_lo.y;
    const float o_hi_base = (os_hi.x - 128.0f) * 0.0625f;
    const float s_hi_eff = os_hi.y * 16.0f;
    const float gr_lo = ok_lo ? GRID[v_lo] : 0.0f;
    const float gr_hi = ok_hi ? GRID[v_hi] : 0.0f;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float sum_abs_lo = 0.0f;
    float sum_abs_hi = 0.0f;

    #pragma unroll
    for (int u4_idx = 0; u4_idx < 4; ++u4_idx) {
        const uint4 qv = W[(((size_t)tile * SC_NG + g) * 4 + u4_idx) * 32 + lane];
        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};

        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int dest_k32 = u4_idx * 2 + pair; // 0..7
            uint32_t bits_lo = 0u;
            uint32_t bits_hi = 0u;

            #pragma unroll
            for (int half_p = 0; half_p < 2; ++half_p) {
                const int w_in_u4 = pair * 2 + half_p;
                const uint32_t wv = words[w_in_u4];
                const int bit_base = (half_p << 4) | (c << 2);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = (wv >> (j * 8)) & 0xFFu;
                    const int q_lo = (int)(b & 0x0Fu);
                    const int q_hi = (int)((b >> 4) ^ 8u);
                    const float val_lo = s_lo * ((float)q_lo + o_lo);
                    const float val_hi = s_hi_eff * ((float)q_hi + o_hi_base);
                    if (val_lo >= 0.0f) bits_lo |= (1u << (bit_base + j));
                    if (val_hi >= 0.0f) bits_hi |= (1u << (bit_base + j));
                    const float abs_lo = fabsf(val_lo) * gr_lo;
                    const float abs_hi = fabsf(val_hi) * gr_hi;
                    sum_abs_lo += abs_lo;
                    sum_abs_hi += abs_hi;
                    if (col_abs && ((tile & 127) == 0)) {
                        const int k_col = g * 256 + (u4_idx * 4 + w_in_u4) * 16 + c * 4 + j;
                        atomicAdd(&col_abs[k_col], abs_lo + abs_hi);
                    }
                }
            }

            // Combine the 4 c-lanes into one complete 32-bit word for dest_k32.
            bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 1);
            bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 2);
            bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 1);
            bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 2);

            if (dest_k32 == c) {
                a0 = bits_lo;
                a1 = bits_hi;
            } else if (dest_k32 == c + 4) {
                a2 = bits_lo;
                a3 = bits_hi;
            }
        }
    }

    w_sign[((size_t)tile * SC_NG + g) * 32 + lane] = make_uint4(a0, a1, a2, a3);

    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 2);
    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 1);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 2);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 1);
    if (c == 0) {
        if (ok_lo) atomicAdd(&row_scale[v_lo], sum_abs_lo * (1.0f / (float)SC_K));
        if (ok_hi) atomicAdd(&row_scale[v_hi], sum_abs_hi * (1.0f / (float)SC_K));
    }
}

// 1. Pre-kernel: 3-bitplane greedy residual binary coding of (h * col_abs).
//    Grid (out_rows), Block 256; writes h_bits[p][bt][g][lane] in bmma layout.
__global__ void __launch_bounds__(256)
dflash_screen_quant_b1_kernel(
    const half* __restrict__ h_in,       // [out_rows, 6656]
    const float* __restrict__ col_abs,   // [6656]
    uint2* __restrict__ h_bits,          // [3][n_bt][26][32] uint2
    float* __restrict__ h_alpha,         // [3][SC_MAX_ROWS]
    int out_rows, int n_bt
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int bt = row >> 3;      // 0..n_bt-1
    const int r_in_bt = row & 7;  // 0..7
    const half* src = h_in + (size_t)row * SC_K;

    // Each thread holds 26 values (tid + g*256).
    float res[SC_NG];
    #pragma unroll
    for (int g = 0; g < SC_NG; ++g) {
        const int k = g * 256 + tid;
        res[g] = __half2float(src[k]) * col_abs[k];
    }

    __shared__ float s_sum[8];

    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        float sa = 0.0f;
        #pragma unroll
        for (int g = 0; g < SC_NG; ++g) sa += fabsf(res[g]);
        sa = warp_reduce_sum(sa);
        if (lane == 0) s_sum[warp] = sa;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? s_sum[tid] : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0) {
                const float alpha = v * (1.0f / (float)SC_K);
                s_sum[0] = alpha;
                h_alpha[p * SC_MAX_ROWS + row] = alpha;
            }
        }
        __syncthreads();
        const float alpha = s_sum[0];

        const int half_k = tid >> 7;       // 0 (k=0..127) or 1 (k=128..255)
        const int dest_c = (tid >> 5) & 3; // 0..3
        const int bit_j = tid & 31;
        const int dst_lane = (r_in_bt << 2) | dest_c;

        #pragma unroll
        for (int g = 0; g < SC_NG; ++g) {
            const uint32_t sgn = (res[g] >= 0.0f) ? 1u : 0u;
            const uint32_t mask = __ballot_sync(0xffffffffu, sgn != 0u);
            if (bit_j == 0) {
                uint32_t* slot = reinterpret_cast<uint32_t*>(
                    &h_bits[(((size_t)p * n_bt + bt) * SC_NG + g) * 32 + dst_lane]
                );
                slot[half_k] = mask;
            }
            res[g] -= (sgn ? alpha : -alpha);
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 2. Stage 1: bmma.m16n8k256.b1 xor.popc stream over W_sign + fused per-warp top-C_w
//    (unified for B=1..8, out_rows <= 128 via grid.y = ceil(out_rows / 16))
// ----------------------------------------------------------------------------
template <int C_W>
__global__ void __launch_bounds__(256)
dflash_screen_b1_bmma_rt_kernel(
    const uint4* __restrict__ w_sign,    // [n_vtiles][26][32] uint4
    const float* __restrict__ row_scale, // [n_vocab]
    const uint2* __restrict__ h_bits,    // [3][n_bt][26][32] uint2
    const float* __restrict__ h_alpha,   // [3][SC_MAX_ROWS]
    int32_t* __restrict__ cand_ids,      // [out_rows, SC_N_WARPS_TOT * C_W]
    int first_tile, int n_vtiles, int n_vocab, int out_rows, int n_bt
) {
    const int rt = blockIdx.y;
    const int r0 = rt * 16;
    const int rows_in_rt = min(16, out_rows - r0);
    if (rows_in_rt <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int gwarp = blockIdx.x * SC_WARPS + warp;
    const int v_cand = SC_N_WARPS_TOT * C_W;
    const int bt0 = rt * 2;
    const int bt1 = bt0 + 1;
    const bool has_bt1 = (bt1 < n_bt);

    __shared__ uint2 s_hb[3][2][SC_NG][32];
    __shared__ float s_ha[3][16];
    __shared__ float s_hc[16];
    __shared__ uint64_t s_best[SC_WARPS][16][C_W];

    // Same linear decomposition as before (i = ((p * 2 + b_loc) * 832 + off)),
    // tracked incrementally instead of two divisions per iteration.
    {
        int p = 0, b_loc = 0, off = tid;
        for (int i = tid; i < 3 * 2 * SC_NG * 32; i += 256) {
            const int b_glb = bt0 + b_loc;
            reinterpret_cast<uint2*>(s_hb)[i] = (b_glb < n_bt)
                ? h_bits[((size_t)p * n_bt + b_glb) * SC_NG * 32 + off]
                : make_uint2(0u, 0u);
            off += 256;
            if (off >= SC_NG * 32) {
                off -= SC_NG * 32;
                if (++b_loc == 2) { b_loc = 0; ++p; }
            }
        }
    }
    if (tid < 48) {
        const int p = tid >> 4;
        const int ri = tid & 15;
        s_ha[p][ri] = (r0 + ri < out_rows) ? h_alpha[p * SC_MAX_ROWS + r0 + ri] : 0.0f;
    }
    if (tid < 16) {
        s_hc[tid] = (tid < rows_in_rt)
            ? (h_alpha[r0 + tid] + h_alpha[SC_MAX_ROWS + r0 + tid] + h_alpha[2 * SC_MAX_ROWS + r0 + tid]) * (float)SC_K
            : 0.0f;
    }
    for (int i = tid; i < SC_WARPS * 16 * C_W; i += 256) {
        reinterpret_cast<uint64_t*>(s_best)[i] = 0ull;
    }
    __syncthreads();

    const float a0_lo  = s_ha[0][2 * c],     a0_hi  = s_ha[0][2 * c + 1];
    const float a1_lo  = s_ha[1][2 * c],     a1_hi  = s_ha[1][2 * c + 1];
    const float a2_lo  = s_ha[2][2 * c],     a2_hi  = s_ha[2][2 * c + 1];
    const float c_lo   = s_hc[2 * c],        c_hi   = s_hc[2 * c + 1];
    const float a0_lo2 = s_ha[0][8 + 2 * c], a0_hi2 = s_ha[0][8 + 2 * c + 1];
    const float a1_lo2 = s_ha[1][8 + 2 * c], a1_hi2 = s_ha[1][8 + 2 * c + 1];
    const float a2_lo2 = s_ha[2][8 + 2 * c], a2_hi2 = s_ha[2][8 + 2 * c + 1];
    const float c_lo2  = s_hc[8 + 2 * c],    c_hi2  = s_hc[8 + 2 * c + 1];

    for (int tile = first_tile + gwarp; tile < n_vtiles; tile += SC_N_WARPS_TOT) {
        const size_t tile_base = (size_t)tile * SC_NG * 32 + lane;
        const int v_lo = tile * 16 + r;
        const int v_hi = v_lo + 8;
        const float rs_lo = (v_lo < n_vocab) ? row_scale[v_lo] : 0.0f;
        const float rs_hi = (v_hi < n_vocab) ? row_scale[v_hi] : 0.0f;

        int d0[2][4] = {{0,0,0,0},{0,0,0,0}};
        int d1[2][4] = {{0,0,0,0},{0,0,0,0}};
        int d2[2][4] = {{0,0,0,0},{0,0,0,0}};

        uint4 next_aw = __ldg(&w_sign[tile_base]);
        #pragma unroll 1
        for (int g = 0; g < SC_NG; ++g) {
            const uint4 aw = next_aw;
            if (g + 1 < SC_NG) {
                next_aw = __ldg(&w_sign[tile_base + (size_t)(g + 1) * 32]);
            }
            const int n_b = has_bt1 ? 2 : 1;
            #pragma unroll
            for (int bt = 0; bt < 2; ++bt) {
                if (bt >= n_b) break;
                const uint2 b0 = s_hb[0][bt][g][lane];
                const uint2 b1 = s_hb[1][bt][g][lane];
                const uint2 b2 = s_hb[2][bt][g][lane];
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d0[bt][0]), "+r"(d0[bt][1]), "+r"(d0[bt][2]), "+r"(d0[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b0.x), "r"(b0.y)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d1[bt][0]), "+r"(d1[bt][1]), "+r"(d1[bt][2]), "+r"(d1[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b1.x), "r"(b1.y)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(d2[bt][0]), "+r"(d2[bt][1]), "+r"(d2[bt][2]), "+r"(d2[bt][3])
                    : "r"(aw.x), "r"(aw.y), "r"(aw.z), "r"(aw.w), "r"(b2.x), "r"(b2.y)
                );
            }
        }

        const float s00_l = (v_lo < n_vocab) ? rs_lo * (c_lo  - 2.0f * (a0_lo  * d0[0][0] + a1_lo  * d1[0][0] + a2_lo  * d2[0][0])) : -1e30f;
        const float s00_h = (v_hi < n_vocab) ? rs_hi * (c_lo  - 2.0f * (a0_lo  * d0[0][2] + a1_lo  * d1[0][2] + a2_lo  * d2[0][2])) : -1e30f;
        const float s01_l = (v_lo < n_vocab) ? rs_lo * (c_hi  - 2.0f * (a0_hi  * d0[0][1] + a1_hi  * d1[0][1] + a2_hi  * d2[0][1])) : -1e30f;
        const float s01_h = (v_hi < n_vocab) ? rs_hi * (c_hi  - 2.0f * (a0_hi  * d0[0][3] + a1_hi  * d1[0][3] + a2_hi  * d2[0][3])) : -1e30f;
        const float s10_l = (v_lo < n_vocab) ? rs_lo * (c_lo2 - 2.0f * (a0_lo2 * d0[1][0] + a1_lo2 * d1[1][0] + a2_lo2 * d2[1][0])) : -1e30f;
        const float s10_h = (v_hi < n_vocab) ? rs_hi * (c_lo2 - 2.0f * (a0_lo2 * d0[1][2] + a1_lo2 * d1[1][2] + a2_lo2 * d2[1][2])) : -1e30f;
        const float s11_l = (v_lo < n_vocab) ? rs_lo * (c_hi2 - 2.0f * (a0_hi2 * d0[1][1] + a1_hi2 * d1[1][1] + a2_hi2 * d2[1][1])) : -1e30f;
        const float s11_h = (v_hi < n_vocab) ? rs_hi * (c_hi2 - 2.0f * (a0_hi2 * d0[1][3] + a1_hi2 * d1[1][3] + a2_hi2 * d2[1][3])) : -1e30f;

        #pragma unroll
        for (int dr = 0; dr < 16; ++dr) {
            if (dr >= rows_in_rt) break;
            const int target_c = (dr & 7) >> 1;
            const int sel = ((dr >> 3) << 1) | (dr & 1);
            uint64_t kl = 0ull, kh = 0ull;
            if (c == target_c) {
                float vl = (sel == 0) ? s00_l : (sel == 1) ? s01_l : (sel == 2) ? s10_l : s11_l;
                float vh = (sel == 0) ? s00_h : (sel == 1) ? s01_h : (sel == 2) ? s10_h : s11_h;
                kl = sc_make_key(vl, v_lo);
                kh = sc_make_key(vh, v_hi);
            }
            uint64_t thresh = s_best[warp][dr][C_W - 1];
            uint64_t cand_max = (kl > kh) ? kl : kh;
            if (__any_sync(0xffffffffu, cand_max > thresh)) {
                #pragma unroll
                for (int round = 0; round < C_W; ++round) {
                    const uint64_t best = sc_warp_max_u64((kl > kh) ? kl : kh);
                    if (best <= s_best[warp][dr][C_W - 1]) break;
                    if (lane == 0) {
                        int pos = C_W - 1;
                        while (pos > 0 && best > s_best[warp][dr][pos - 1]) {
                            s_best[warp][dr][pos] = s_best[warp][dr][pos - 1];
                            --pos;
                        }
                        s_best[warp][dr][pos] = best;
                    }
                    __syncwarp();
                    if (kl == best) kl = 0ull;
                    else if (kh == best) kh = 0ull;
                }
            }
        }
    }

    for (int dr = 0; dr < rows_in_rt; ++dr) {
        if (lane < C_W) {
            const uint64_t k = s_best[warp][dr][lane];
            const int vid = (k > 0ull) ? (int)(~(uint32_t)(k & 0xffffffffull)) : 0;
            cand_ids[(size_t)(r0 + dr) * v_cand + gwarp * C_W + lane] = vid;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Stage 2: Exact Q4TcQeMatrix row dot product ONLY on V_cand candidates!
//    Grid: (V_cand / 8, out_rows), Block: 256 (8 warps = 1 warp/candidate).
//    Better reuse: Grid: (V_cand / 32, out_rows), Block: 256 (8 warps x 4 cands).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
dflash_screen_rescore_q4tcqe_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const half* __restrict__ h_in,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int out_rows, int v_cand
) {
    const int row = blockIdx.y;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ half s_x[SC_K]; // 13.3 KB
    const half* x_src = h_in + (size_t)row * SC_K;
    for (int i = tid * 8; i < SC_K; i += 256 * 8) {
        *reinterpret_cast<uint4*>(&s_x[i]) = *reinterpret_cast<const uint4*>(x_src + i);
    }
    __syncthreads();

    const int ci_base = blockIdx.x * 32 + warp * 4;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        const int ci = ci_base + cc;
        if (ci >= v_cand) break;
        const int vid = cand_ids[(size_t)row * v_cand + ci];
        const int tile = vid >> 4;
        const int r8 = vid & 7;
        const bool is_hi = (vid & 8) != 0;
        const float gr = GRID[vid];

        float acc = 0.0f;
        // 26 groups x 4 k4 x 4 c = 416 uint4 loads -> 13 iters of 32 lanes (64B coalesced!).
        #pragma unroll 1
        for (int idx = lane; idx < SC_NG * 16; idx += 32) {
            const int g = idx >> 4;
            const int k4 = (idx >> 2) & 3;
            const int c = idx & 3;
            const uint4 qv = W[(((size_t)tile * SC_NG + g) * 4 + k4) * 32 + r8 * 4 + c];
            const uint2 osv = OS[((size_t)tile * SC_NG + g) * 8 + r8];
            const float2 osp = __half22float2(*reinterpret_cast<const half2*>(is_hi ? &osv.y : &osv.x));
            const float o = is_hi ? ((osp.x - 128.0f) * 0.0625f) : osp.x;
            const float s_eff = (is_hi ? (osp.y * 16.0f) : osp.y) * gr;

            const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
            float sum_qx = 0.0f;
            float sum_x = 0.0f;
            #pragma unroll
            for (int w_in = 0; w_in < 4; ++w_in) {
                const int k0 = g * 256 + (k4 * 4 + w_in) * 16 + c * 4;
                const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[k0]);
                const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                const uint32_t wv = words[w_in];
                const int q0 = is_hi ? (int)(((wv      ) >> 4 & 0xFu) ^ 8u) : (int)((wv      ) & 0xFu);
                const int q1 = is_hi ? (int)(((wv >>  8) >> 4 & 0xFu) ^ 8u) : (int)((wv >>  8) & 0xFu);
                const int q2 = is_hi ? (int)(((wv >> 16) >> 4 & 0xFu) ^ 8u) : (int)((wv >> 16) & 0xFu);
                const int q3 = is_hi ? (int)(((wv >> 24) >> 4 & 0xFu) ^ 8u) : (int)((wv >> 24) & 0xFu);
                sum_qx = fmaf((float)q0, xf0.x, fmaf((float)q1, xf0.y, fmaf((float)q2, xf1.x, fmaf((float)q3, xf1.y, sum_qx))));
                sum_x += xf0.x + xf0.y + xf1.x + xf1.y;
            }
            acc = fmaf(s_eff, fmaf(o, sum_x, sum_qx), acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            cand_vals[(size_t)row * v_cand + ci] = acc;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Stage 3: Fused Top-16 over V_cand exact logits per row
//    Grid: (out_rows), Block: 256 (8 warps)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
dflash_screen_topk16_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ dense_ids,  // [out_rows, 16] or null
    const float* __restrict__ dense_vals,   // [out_rows, 16] or null
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_vals,
    int out_rows, int v_cand
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint64_t s_top[16];
    __shared__ uint64_t s_wmax[8];
    __shared__ uint64_t s_picked;
    __shared__ uint64_t s_keys[4096 + 16]; // 32 KB SMEM -> 0 bytes local stack frame!

    const int32_t* r_ids = cand_ids + (size_t)row * v_cand;
    const float* r_vals = cand_vals + (size_t)row * v_cand;
    const int n_screen = (v_cand <= 4096) ? v_cand : 4096;
    const int n_cand = n_screen + (dense_ids ? 16 : 0);

    for (int i = tid; i < n_cand; i += 256) {
        const size_t d = (size_t)row * 16 + (i - n_screen);
        const float v = (i < n_screen) ? r_vals[i] : dense_vals[d];
        const int id = (i < n_screen) ? r_ids[i] : dense_ids[d];
        s_keys[i] = isfinite(v) ? sc_make_key(v, id) : 0ull;
    }
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        uint64_t best = 0ull;
        for (int i = tid; i < n_cand; i += 256) {
            const uint64_t kv = s_keys[i];
            if (kv > best) best = kv;
        }
        best = sc_warp_max_u64(best);
        if (lane == 0) s_wmax[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t b = (lane < 8) ? s_wmax[lane] : 0ull;
            b = sc_warp_max_u64(b);
            if (lane == 0) {
                s_picked = b;
                s_top[k] = b;
            }
        }
        __syncthreads();
        const uint64_t picked = s_picked;
        for (int i = tid; i < n_cand; i += 256) {
            if (s_keys[i] == picked) {
                s_keys[i] = 0ull;
            }
        }
        __syncthreads();
    }

    if (tid < 16) {
        const uint64_t k = s_top[tid];
        const int id = (int)(~(uint32_t)(k & 0xffffffffull));
        const uint32_t ord = (uint32_t)(k >> 32);
        const uint32_t raw = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : (~ord);
        topk_ids[(size_t)row * 16 + tid] = id;
        topk_vals[(size_t)row * 16 + tid] = __uint_as_float(raw);
    }
}

// ----------------------------------------------------------------------------
// 0B. GPU Packer for Profile 2 (MixedIq IQ4_XS output.weight) -> W_sign, row_scale, col_abs
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sc_iq4nl_map4(uint32_t nib4) {
    // 16-entry IQ4_NL LUT via PRMT.B32 (register-only, zero local memory).
    const uint32_t sel = (nib4 & 0xFu) | ((nib4 >> 4) & 0xF0u) |
                         ((nib4 >> 8) & 0xF00u) | ((nib4 >> 12) & 0xF000u);
    constexpr uint32_t t0 = 0xBFAD9881u; // -127, -104,  -83,  -65
    constexpr uint32_t t1 = 0xF6EADDCFu; //  -49,  -35,  -22,  -10
    constexpr uint32_t t2 = 0x26190D01u; //    1,   13,   25,   38
    constexpr uint32_t t3 = 0x71594535u; //   53,   69,   89,  113
    const uint32_t lo = __byte_perm(t0, t1, sel);
    const uint32_t hi = __byte_perm(t2, t3, sel);
    const uint32_t mask = 0x3210u | ((sel & 0x8888u) >> 1);
    return __byte_perm(lo, hi, mask);
}

__device__ __forceinline__ float sc_iq4nl_val(uint32_t idx) {
    const uint32_t m = sc_iq4nl_map4(idx & 15u);
    return (float)(int8_t)(m & 0xFFu);
}

__global__ void __launch_bounds__(32)
dflash_screen_pack_iq4xs_kernel(
    const uint8_t* __restrict__ W,
    uint4* __restrict__ w_sign,
    float* __restrict__ row_scale,
    float* __restrict__ col_abs,
    int n_vocab
) {
    const int tile = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const int r = lane >> 2;
    const int c = lane & 3;

    const int v_lo = tile * 16 + r;
    const int v_hi = v_lo + 8;
    const bool ok_lo = (v_lo < n_vocab);
    const bool ok_hi = (v_hi < n_vocab);

    const uint8_t* slab = W + ((size_t)tile * SC_NG + g) * 2176;
    const uint4 hdr = reinterpret_cast<const uint4*>(slab + 2048)[r];
    const float dr = __half2float(*reinterpret_cast<const half*>(&hdr.x));
    const float dhi = __half2float(*reinterpret_cast<const half*>(&hdr.z));
    const uint32_t sh_r = hdr.x >> 16;
    const uint32_t sh_hi = hdr.z >> 16;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float sum_abs_lo = 0.0f;
    float sum_abs_hi = 0.0f;

    #pragma unroll
    for (int u4_idx = 0; u4_idx < 4; ++u4_idx) {
        const uint4 qv = reinterpret_cast<const uint4*>(slab)[u4_idx * 32 + lane];
        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};

        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int dest_k32 = u4_idx * 2 + pair;
            const int ls_lo = (int)(((hdr.y >> (4 * dest_k32)) & 0xFu) | (((sh_r >> (2 * dest_k32)) & 3u) << 4)) - 32;
            const int ls_hi = (int)(((hdr.w >> (4 * dest_k32)) & 0xFu) | (((sh_hi >> (2 * dest_k32)) & 3u) << 4)) - 32;
            const float s_lo = dr * (float)ls_lo;
            const float s_hi = dhi * (float)ls_hi;
            uint32_t bits_lo = 0u;
            uint32_t bits_hi = 0u;

            #pragma unroll
            for (int half_p = 0; half_p < 2; ++half_p) {
                const int w_in_u4 = pair * 2 + half_p;
                const uint32_t wv = words[w_in_u4];
                const int bit_base = (half_p << 4) | (c << 2);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b = (wv >> (j * 8)) & 0xFFu;
                    const float val_lo = s_lo * sc_iq4nl_val(b & 0x0Fu);
                    const float val_hi = s_hi * sc_iq4nl_val(b >> 4);
                    if (val_lo >= 0.0f) bits_lo |= (1u << (bit_base + j));
                    if (val_hi >= 0.0f) bits_hi |= (1u << (bit_base + j));
                    const float abs_lo = fabsf(val_lo);
                    const float abs_hi = fabsf(val_hi);
                    sum_abs_lo += abs_lo;
                    sum_abs_hi += abs_hi;
                    if (col_abs && ((tile & 127) == 0)) {
                        const int k_col = g * 256 + (u4_idx * 4 + w_in_u4) * 16 + c * 4 + j;
                        atomicAdd(&col_abs[k_col], abs_lo + abs_hi);
                    }
                }
            }

            bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 1);
            bits_lo |= __shfl_xor_sync(0xffffffffu, bits_lo, 2);
            bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 1);
            bits_hi |= __shfl_xor_sync(0xffffffffu, bits_hi, 2);

            if (dest_k32 == c) {
                a0 = bits_lo;
                a1 = bits_hi;
            } else if (dest_k32 == c + 4) {
                a2 = bits_lo;
                a3 = bits_hi;
            }
        }
    }

    w_sign[((size_t)tile * SC_NG + g) * 32 + lane] = make_uint4(a0, a1, a2, a3);

    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 2);
    sum_abs_lo += __shfl_xor_sync(0xffffffffu, sum_abs_lo, 1);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 2);
    sum_abs_hi += __shfl_xor_sync(0xffffffffu, sum_abs_hi, 1);
    if (c == 0) {
        if (ok_lo) atomicAdd(&row_scale[v_lo], sum_abs_lo * (1.0f / (float)SC_K));
        if (ok_hi) atomicAdd(&row_scale[v_hi], sum_abs_hi * (1.0f / (float)SC_K));
    }
}

// Stage 2B: Exact IQ4_XS row dot product ONLY on V_cand candidates.
__global__ void __launch_bounds__(256)
dflash_screen_rescore_iq4xs_kernel(
    const uint8_t* __restrict__ W,
    const half* __restrict__ h_in,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int out_rows, int v_cand
) {
    const int row = blockIdx.y;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ half s_x[SC_K];
    const half* x_src = h_in + (size_t)row * SC_K;
    for (int i = tid * 8; i < SC_K; i += 256 * 8) {
        *reinterpret_cast<uint4*>(&s_x[i]) = *reinterpret_cast<const uint4*>(x_src + i);
    }
    __syncthreads();

    const int ci_base = blockIdx.x * 32 + warp * 4;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        const int ci = ci_base + cc;
        if (ci >= v_cand) break;
        const int vid = cand_ids[(size_t)row * v_cand + ci];
        const int tile = vid >> 4;
        const int r8 = vid & 7;
        const bool is_hi = (vid & 8) != 0;

        float acc = 0.0f;
        #pragma unroll 1
        for (int idx = lane; idx < SC_NG * 16; idx += 32) {
            const int g = idx >> 4;
            const int k4 = (idx >> 2) & 3;
            const int c = idx & 3;
            const uint8_t* slab = W + ((size_t)tile * SC_NG + g) * 2176;
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(slab) + k4 * 32 + r8 * 4 + c);
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r8);
            const uint32_t d_word = is_hi ? hdr.z : hdr.x;
            const uint32_t ls_pack = is_hi ? hdr.w : hdr.y;
            const float d_base = __half2float(*reinterpret_cast<const half*>(&d_word));
            const uint32_t sh_hi = d_word >> 16;
            const int k32_0 = k4 * 2;
            const int k32_1 = k32_0 + 1;
            const float s0 = d_base * (float)((int)(((ls_pack >> (4 * k32_0)) & 0xFu) | (((sh_hi >> (2 * k32_0)) & 3u) << 4)) - 32);
            const float s1 = d_base * (float)((int)(((ls_pack >> (4 * k32_1)) & 0xFu) | (((sh_hi >> (2 * k32_1)) & 3u) << 4)) - 32);

            const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int w_in = 0; w_in < 4; ++w_in) {
                const int k0 = g * 256 + (k4 * 4 + w_in) * 16 + c * 4;
                const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[k0]);
                const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                const uint32_t wv = is_hi ? (words[w_in] >> 4) : words[w_in];
                const uint32_t m = sc_iq4nl_map4(wv);
                const float q0 = (float)(int8_t)(m & 0xFFu);
                const float q1 = (float)(int8_t)((m >> 8) & 0xFFu);
                const float q2 = (float)(int8_t)((m >> 16) & 0xFFu);
                const float q3 = (float)(int8_t)((m >> 24) & 0xFFu);
                const float p = fmaf(q0, xf0.x, fmaf(q1, xf0.y, fmaf(q2, xf1.x, q3 * xf1.y)));
                if (w_in < 2) sum0 += p;
                else          sum1 += p;
            }
            acc = fmaf(s0, sum0, fmaf(s1, sum1, acc));
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            cand_vals[(size_t)row * v_cand + ci] = acc;
        }
    }
}

// 0C. IQ3_S packer (1760 B slab): [0..32) d[8] half2, [32..96) uint2 scales[8],
//     k4 blocks at 96+k4*416: lows uint32[lane][sub], s16 uint16[lane][sub],
//     hb byte[lane] (sub0 low nibble, sub1 high). idx9 = low | ((h4>>b)<<8);
//     byte b -> a-order b (lo chunk0, lo chunk1, hi chunk0, hi chunk1).
__global__ void __launch_bounds__(32)
dflash_screen_pack_iq3s_kernel(const uint8_t* __restrict__ W, uint4* __restrict__ w_sign,
    float* __restrict__ row_scale, float* __restrict__ col_abs, int n_vocab) {
    const int tile = blockIdx.x, g = blockIdx.y, lane = threadIdx.x, r = lane >> 2, c = lane & 3;
    const int v_lo = tile * 16 + r;
    const bool ok_lo = v_lo < n_vocab, ok_hi = v_lo + 8 < n_vocab;
    const uint8_t* slab = W + ((size_t)tile * SC_NG + g) * 1760;
    float dr, dhi; half2_to_floats(reinterpret_cast<const uint32_t*>(slab)[r], dr, dhi);
    const uint2 sc = reinterpret_cast<const uint2*>(slab + 32)[r];
    uint32_t a[4] = {0, 0, 0, 0}; float sums[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const uint8_t* blk = slab + 96 + k4 * 416;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k32 = 2 * k4 + sub;
            const uint32_t lows = __ldg(reinterpret_cast<const uint32_t*>(blk + lane * 8 + sub * 4));
            const uint32_t s16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 256 + lane * 4 + sub * 2));
            const uint32_t hb = blk[384 + lane];
            const uint32_t h4 = sub ? (hb >> 4) : (hb & 0xFu);
            const float s[2] = {dr * (float)(1 + 2 * ((sc.x >> (4 * k32)) & 0xFu)),
                                dhi * (float)(1 + 2 * ((sc.y >> (4 * k32)) & 0xFu))};
            uint32_t bits[2] = {0, 0};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t base = apply_sign4(c_iq3s_grid[((lows >> (8 * b)) & 0xFFu) | (((h4 >> b) & 1u) << 8)], (s16 >> (4 * b)) & 0xFu);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float v = s[b >> 1] * (float)(int8_t)(base >> (8 * j));
                    if (v >= 0.0f) bits[b >> 1] |= (1u << (((b & 1) << 4) | (c << 2) | j));
                    sums[b >> 1] += fabsf(v);
                    if (col_abs && ((tile & 127) == 0))
                        atomicAdd(&col_abs[g * 256 + k4 * 64 + sub * 32 + (b & 1) * 16 + c * 4 + j], fabsf(v));
                }
            }
            bits[0] |= __shfl_xor_sync(0xffffffffu, bits[0], 1); bits[0] |= __shfl_xor_sync(0xffffffffu, bits[0], 2);
            bits[1] |= __shfl_xor_sync(0xffffffffu, bits[1], 1); bits[1] |= __shfl_xor_sync(0xffffffffu, bits[1], 2);
            if (k32 == c) { a[0] = bits[0]; a[1] = bits[1]; } else if (k32 == c + 4) { a[2] = bits[0]; a[3] = bits[1]; }
        }
    }
    w_sign[((size_t)tile * SC_NG + g) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    sums[0] += __shfl_xor_sync(0xffffffffu, sums[0], 2); sums[0] += __shfl_xor_sync(0xffffffffu, sums[0], 1);
    sums[1] += __shfl_xor_sync(0xffffffffu, sums[1], 2); sums[1] += __shfl_xor_sync(0xffffffffu, sums[1], 1);
    if (c == 0) {
        if (ok_lo) atomicAdd(&row_scale[v_lo], sums[0] * (1.0f / (float)SC_K));
        if (ok_hi) atomicAdd(&row_scale[v_lo + 8], sums[1] * (1.0f / (float)SC_K));
    }
}

// Stage 2C: exact IQ3_S row dot product ONLY on V_cand candidates.
__global__ void __launch_bounds__(256)
dflash_screen_rescore_iq3s_kernel(const uint8_t* __restrict__ W, const half* __restrict__ h_in,
    const int32_t* __restrict__ cand_ids, float* __restrict__ cand_vals, int out_rows, int v_cand) {
    const int row = blockIdx.y; if (row >= out_rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ half s_x[SC_K]; __shared__ __align__(16) uint32_t s_grid[512];
    for (int i = tid * 8; i < SC_K; i += 256 * 8) *reinterpret_cast<uint4*>(&s_x[i]) = *reinterpret_cast<const uint4*>(h_in + (size_t)row * SC_K + i);
    for (int i = tid; i < 512; i += 256) s_grid[i] = c_iq3s_grid[i];
    __syncthreads();
    const int ci_base = blockIdx.x * 32 + warp * 4;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        const int ci = ci_base + cc; if (ci >= v_cand) break;
        const int vid = cand_ids[(size_t)row * v_cand + ci];
        const int tile = vid >> 4, r8 = vid & 7; const bool is_hi = (vid & 8) != 0;
        float acc = 0.0f;
        #pragma unroll 1
        for (int idx = lane; idx < SC_NG * 16; idx += 32) {
            const int g = idx >> 4, k4 = (idx >> 2) & 3, c = idx & 3;
            const uint8_t* slab = W + ((size_t)tile * SC_NG + g) * 1760;
            float d_lo, d_hi; half2_to_floats(reinterpret_cast<const uint32_t*>(slab)[r8], d_lo, d_hi);
            const uint2 sc = reinterpret_cast<const uint2*>(slab + 32)[r8];
            const uint8_t* blk = slab + 96 + k4 * 416; const int ln = r8 * 4 + c;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k32 = 2 * k4 + sub;
                const uint32_t lows = __ldg(reinterpret_cast<const uint32_t*>(blk + ln * 8 + sub * 4));
                const uint32_t s16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 256 + ln * 4 + sub * 2));
                const uint32_t hb = blk[384 + ln]; const uint32_t h4 = sub ? (hb >> 4) : (hb & 0xFu);
                float p[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t base = apply_sign4(s_grid[((lows >> (8 * b)) & 0xFFu) | (((h4 >> b) & 1u) << 8)], (s16 >> (4 * b)) & 0xFu);
                    const int bk = g * 256 + k32 * 32 + (b & 1) * 16 + c * 4;
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&s_x[bk]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&s_x[bk + 2]));
                    p[b >> 1] += fmaf((float)(int8_t)(base), f0.x, fmaf((float)(int8_t)(base >> 8), f0.y, fmaf((float)(int8_t)(base >> 16), f1.x, (float)(int8_t)(base >> 24) * f1.y)));
                }
                const float scf = is_hi ? d_hi * (float)(1 + 2 * ((sc.y >> (4 * k32)) & 0xFu))
                                        : d_lo * (float)(1 + 2 * ((sc.x >> (4 * k32)) & 0xFu));
                acc = fmaf(scf, is_hi ? p[1] : p[0], acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) cand_vals[(size_t)row * v_cand + ci] = acc;
    }
}

static void sc_launch_bmma(
    const void* w_sign, const float* row_scale, const void* h_bits, const float* h_alpha,
    int32_t* cand_ids, int first_tile, int n_vtiles, int n_vocab, int out_rows, int n_bt, int c_per_warp, cudaStream_t stream
) {
    const int n_rt = (out_rows + 15) >> 4;
    dim3 g(SC_N_CTA, n_rt);
    if (c_per_warp <= 1) {
        dflash_screen_b1_bmma_rt_kernel<1><<<g, 256, 0, stream>>>(
            (const uint4*)w_sign, row_scale, (const uint2*)h_bits, h_alpha,
            cand_ids, first_tile, n_vtiles, n_vocab, out_rows, n_bt
        );
    } else if (c_per_warp <= 2) {
        dflash_screen_b1_bmma_rt_kernel<2><<<g, 256, 0, stream>>>(
            (const uint4*)w_sign, row_scale, (const uint2*)h_bits, h_alpha,
            cand_ids, first_tile, n_vtiles, n_vocab, out_rows, n_bt
        );
    } else {
        dflash_screen_b1_bmma_rt_kernel<4><<<g, 256, 0, stream>>>(
            (const uint4*)w_sign, row_scale, (const uint2*)h_bits, h_alpha,
            cand_ids, first_tile, n_vtiles, n_vocab, out_rows, n_bt
        );
    }
}

extern "C" void glimmer_dflash_screen_pack_q4tcqe(
    const void* w, const void* os, const float* grid,
    void* w_sign, float* row_scale, float* col_abs,
    int n_vocab, cudaStream_t stream
) {
    const int n_vtiles = (n_vocab + 15) / 16;
    dim3 g(n_vtiles, SC_NG);
    dflash_screen_pack_q4tcqe_kernel<<<g, 32, 0, stream>>>(
        (const uint4*)w, (const uint2*)os, grid,
        (uint4*)w_sign, row_scale, col_abs, n_vocab
    );
}

extern "C" void glimmer_dflash_screen_forward_q4tcqe(
    const void* w_sign, const float* row_scale, const float* col_abs,
    const void* w_qe, const void* os_qe, const float* grid_qe,
    const void* h_in, void* h_bits, float* h_alpha,
    int32_t* cand_ids, float* cand_vals,
    const int32_t* dense_ids, const float* dense_vals,
    int32_t* topk_ids, float* topk_vals,
    int out_rows, int n_vocab, int n_dense, int c_per_warp, cudaStream_t stream
) {
    static int prof_sc = -1;
    if (prof_sc < 0) {
        const char* env = getenv("GLIMMER_PROFILE_SCREEN");
        prof_sc = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    const int n_vtiles = (n_vocab + 15) / 16;
    const int n_bt = (out_rows <= 16) ? 2 : ((out_rows + 7) >> 3);
    const int v_cand = SC_N_WARPS_TOT * c_per_warp;
    cudaEvent_t ev0, ev1, ev2, ev3, ev4;
    if (prof_sc) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventCreate(&ev3); cudaEventCreate(&ev4);
        cudaEventRecord(ev0, stream);
    }
    dflash_screen_quant_b1_kernel<<<out_rows, 256, 0, stream>>>(
        (const half*)h_in, col_abs, (uint2*)h_bits, h_alpha, out_rows, n_bt
    );
    if (prof_sc) cudaEventRecord(ev1, stream);
    sc_launch_bmma(w_sign, row_scale, h_bits, h_alpha, cand_ids, n_dense / 16, n_vtiles, n_vocab, out_rows, n_bt, c_per_warp, stream);
    if (prof_sc) cudaEventRecord(ev2, stream);
    dim3 rgrid((v_cand + 31) / 32, out_rows);
    dflash_screen_rescore_q4tcqe_kernel<<<rgrid, 256, 0, stream>>>(
        (const uint4*)w_qe, (const uint2*)os_qe, grid_qe,
        (const half*)h_in, cand_ids, cand_vals, out_rows, v_cand
    );
    if (prof_sc) cudaEventRecord(ev3, stream);
    dflash_screen_topk16_kernel<<<out_rows, 256, 0, stream>>>(
        cand_ids, cand_vals, dense_ids, dense_vals, topk_ids, topk_vals, out_rows, v_cand
    );
    if (prof_sc) {
        cudaEventRecord(ev4, stream);
        cudaEventSynchronize(ev4);
        float t01 = 0, t12 = 0, t23 = 0, t34 = 0, tot = 0;
        cudaEventElapsedTime(&t01, ev0, ev1);
        cudaEventElapsedTime(&t12, ev1, ev2);
        cudaEventElapsedTime(&t23, ev2, ev3);
        cudaEventElapsedTime(&t34, ev3, ev4);
        cudaEventElapsedTime(&tot, ev0, ev4);
        fprintf(stderr, "PROF_SCR rows=%d vc=%d quant=%.3f bmma=%.3f rescore=%.3f topk16=%.3f tot=%.3f\n",
                out_rows, v_cand, t01, t12, t23, t34, tot);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaEventDestroy(ev3); cudaEventDestroy(ev4);
    }
}

extern "C" void glimmer_dflash_screen_pack_iq4xs(
    const void* w,
    void* w_sign, float* row_scale, float* col_abs,
    int n_vocab, cudaStream_t stream
) {
    const int n_vtiles = (n_vocab + 15) / 16;
    dim3 g(n_vtiles, SC_NG);
    dflash_screen_pack_iq4xs_kernel<<<g, 32, 0, stream>>>(
        (const uint8_t*)w, (uint4*)w_sign, row_scale, col_abs, n_vocab
    );
}

extern "C" void glimmer_dflash_screen_forward_iq4xs(
    const void* w_sign, const float* row_scale, const float* col_abs,
    const void* w_iq,
    const void* h_in, void* h_bits, float* h_alpha,
    int32_t* cand_ids, float* cand_vals,
    const int32_t* dense_ids, const float* dense_vals,
    int32_t* topk_ids, float* topk_vals,
    int out_rows, int n_vocab, int n_dense, int c_per_warp, cudaStream_t stream
) {
    const int n_vtiles = (n_vocab + 15) / 16;
    const int n_bt = (out_rows <= 16) ? 2 : ((out_rows + 7) >> 3);
    const int v_cand = SC_N_WARPS_TOT * c_per_warp;
    dflash_screen_quant_b1_kernel<<<out_rows, 256, 0, stream>>>(
        (const half*)h_in, col_abs, (uint2*)h_bits, h_alpha, out_rows, n_bt
    );
    // Dense top-8K merge parity with the Q4TC_QE path: Stage 1 skips the
    // first `n_dense` ids (caller scored them exactly into dense_*), and
    // Stage 3 merges those 16 entries with the screened tail candidates.
    sc_launch_bmma(w_sign, row_scale, h_bits, h_alpha, cand_ids, n_dense / 16, n_vtiles, n_vocab, out_rows, n_bt, c_per_warp, stream);
    dim3 rgrid((v_cand + 31) / 32, out_rows);
    dflash_screen_rescore_iq4xs_kernel<<<rgrid, 256, 0, stream>>>(
        (const uint8_t*)w_iq, (const half*)h_in, cand_ids, cand_vals, out_rows, v_cand
    );
    dflash_screen_topk16_kernel<<<out_rows, 256, 0, stream>>>(
        cand_ids, cand_vals, dense_ids, dense_vals, topk_ids, topk_vals, out_rows, v_cand
    );
}

extern "C" void glimmer_dflash_screen_pack_iq3s(const void* w, void* w_sign, float* row_scale, float* col_abs,
    int n_vocab, cudaStream_t stream) {
    dflash_screen_pack_iq3s_kernel<<<dim3((n_vocab + 15) / 16, SC_NG), 32, 0, stream>>>(
        (const uint8_t*)w, (uint4*)w_sign, row_scale, col_abs, n_vocab);
}

extern "C" void glimmer_dflash_screen_forward_iq3s(const void* w_sign, const float* row_scale, const float* col_abs,
    const void* w_iq, const void* h_in, void* h_bits, float* h_alpha, int32_t* cand_ids, float* cand_vals,
    const int32_t* dense_ids, const float* dense_vals, int32_t* topk_ids, float* topk_vals,
    int out_rows, int n_vocab, int n_dense, int c_per_warp, cudaStream_t stream) {
    const int n_vtiles = (n_vocab + 15) / 16, n_bt = (out_rows <= 16) ? 2 : ((out_rows + 7) >> 3);
    const int v_cand = SC_N_WARPS_TOT * c_per_warp;
    dflash_screen_quant_b1_kernel<<<out_rows, 256, 0, stream>>>((const half*)h_in, col_abs, (uint2*)h_bits, h_alpha, out_rows, n_bt);
    sc_launch_bmma(w_sign, row_scale, h_bits, h_alpha, cand_ids, n_dense / 16, n_vtiles, n_vocab, out_rows, n_bt, c_per_warp, stream);
    dflash_screen_rescore_iq3s_kernel<<<dim3((v_cand + 31) / 32, out_rows), 256, 0, stream>>>(
        (const uint8_t*)w_iq, (const half*)h_in, cand_ids, cand_vals, out_rows, v_cand);
    dflash_screen_topk16_kernel<<<out_rows, 256, 0, stream>>>(
        cand_ids, cand_vals, dense_ids, dense_vals, topk_ids, topk_vals, out_rows, v_cand);
}
