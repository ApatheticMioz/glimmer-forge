// glimmer_iq.cu - Profile 2 (2M Pool, ISTA-DASLab Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS)
// Standalone Mixed-IQ / K-Quant Tensor Core GEMM, Split-K GEMV, UVA BF16 Embd, and Fused IQ8 Activations.
//
// Copyright / conventions: matches glimmer_common.cuh & src/iq slab layouts.

#include "glimmer_common.cuh"
#include <stdint.h>
#include <stddef.h>
#include "iq/iq_tables.cuh"
#include "iq/iq_decode.cuh"
#include "iq/iq_decode_full.cuh"
#include "iq/iq_quant.cuh"

__device__ __forceinline__ int iq_shfl_xor_i32_fast(int v, int lane_mask) {
    int out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(out) : "r"(v), "r"(lane_mask));
    return out;
}

__device__ __forceinline__ float iq_shfl_xor_f32_fast(float v, int lane_mask) {
    float out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(v), "r"(lane_mask));
    return out;
}

// ============================================================================
// Coalesced full-k32 GEMV (r = lane & 7, kslot = lane >> 3) for M = 1..4
// Zero 4x redundant header/qs loads and zero intra-loop shuffles on [k32*8 + r] slabs.
// ============================================================================
template <int KIND, int TOK_MAX, int MIN_BLOCKS>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemv_iq_full_k32_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = blockIdx.x * 2 + tg;
    const int r        = lane & 7;
    const int kslot    = lane >> 3;
    const int total_nt = (M == 1) ? 1 : ((m_pad + 7) >> 3);

    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    float acc_r[TOK_MAX], acc_h[TOK_MAX];
    #pragma unroll
    for (int t = 0; t < TOK_MAX; ++t) { acc_r[t] = 0.0f; acc_h[t] = 0.0f; }

    constexpr bool SPLIT    = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                               KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                               KIND == IQ_KIND_IQ1_M);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K ||
                               KIND == IQ_KIND_IQ1_M);

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k32 = kslot + kh * 4;
                const int g32 = g * 8 + k32;
                uint32_t wr[8], wh[8];
                float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
                float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
                float dlt_r[4], dlt_h[4];
                decode_full_k32<KIND, DO_SMEM>(slab, k32, r, smem32, smem64, wr, wh,
                    s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);

                #pragma unroll
                for (int t = 0; t < TOK_MAX; ++t) {
                    if (TOK_MAX == 1 || t < M) {
                        const uint2* xp = (TOK_MAX == 1)
                            ? (xq_u2 + static_cast<size_t>(g32) * 4)
                            : (xq_u2 + (static_cast<size_t>(g32) * total_nt + (t >> 3)) * 32 + (t & 7) * 4);
                        const uint4 x01 = __ldg(reinterpret_cast<const uint4*>(xp));
                        const uint4 x23 = __ldg(reinterpret_cast<const uint4*>(xp + 2));
                        const float sx  = __ldg(sx32 + static_cast<size_t>(g32) * m_pad + t);

                        int lo_r = 0, hi_r = 0, lo_h = 0, hi_h = 0;
                        lo_r = __dp4a(static_cast<int>(wr[0]), static_cast<int>(x01.x), lo_r);
                        hi_r = __dp4a(static_cast<int>(wr[4]), static_cast<int>(x01.y), hi_r);
                        lo_r = __dp4a(static_cast<int>(wr[1]), static_cast<int>(x01.z), lo_r);
                        hi_r = __dp4a(static_cast<int>(wr[5]), static_cast<int>(x01.w), hi_r);
                        lo_r = __dp4a(static_cast<int>(wr[2]), static_cast<int>(x23.x), lo_r);
                        hi_r = __dp4a(static_cast<int>(wr[6]), static_cast<int>(x23.y), hi_r);
                        lo_r = __dp4a(static_cast<int>(wr[3]), static_cast<int>(x23.z), lo_r);
                        hi_r = __dp4a(static_cast<int>(wr[7]), static_cast<int>(x23.w), hi_r);

                        lo_h = __dp4a(static_cast<int>(wh[0]), static_cast<int>(x01.x), lo_h);
                        hi_h = __dp4a(static_cast<int>(wh[4]), static_cast<int>(x01.y), hi_h);
                        lo_h = __dp4a(static_cast<int>(wh[1]), static_cast<int>(x01.z), lo_h);
                        hi_h = __dp4a(static_cast<int>(wh[5]), static_cast<int>(x01.w), hi_h);
                        lo_h = __dp4a(static_cast<int>(wh[2]), static_cast<int>(x23.x), lo_h);
                        hi_h = __dp4a(static_cast<int>(wh[6]), static_cast<int>(x23.y), hi_h);
                        lo_h = __dp4a(static_cast<int>(wh[3]), static_cast<int>(x23.z), lo_h);
                        hi_h = __dp4a(static_cast<int>(wh[7]), static_cast<int>(x23.w), hi_h);

                        [[maybe_unused]] int xs0 = 0, xs1 = 0, xs2 = 0, xs3 = 0;
                        if constexpr (NEEDS_XS) {
                            const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t);
                            const short4 xs = *reinterpret_cast<const short4*>(&xsu);
                            xs0 = xs.x; xs1 = xs.y; xs2 = xs.z; xs3 = xs.w;
                        }
                        if constexpr (SPLIT) {
                            if constexpr (KIND == IQ_KIND_Q2K) {
                                const float sum0 = static_cast<float>(xs0 + xs1);
                                const float sum1 = static_cast<float>(xs2 + xs3);
                                acc_r[t] += sx * (s0_r * static_cast<float>(lo_r) + m0_r * sum0 +
                                                  s1_r * static_cast<float>(hi_r) + m1_r * sum1);
                                acc_h[t] += sx * (s0_h * static_cast<float>(lo_h) + m0_h * sum0 +
                                                  s1_h * static_cast<float>(hi_h) + m1_h * sum1);
                            } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                const float da0 = dlt_r[0] * xs0 + dlt_r[1] * xs1;
                                const float da1 = dlt_r[2] * xs2 + dlt_r[3] * xs3;
                                const float dc0 = dlt_h[0] * xs0 + dlt_h[1] * xs1;
                                const float dc1 = dlt_h[2] * xs2 + dlt_h[3] * xs3;
                                acc_r[t] += sx * (s0_r * (static_cast<float>(lo_r) + da0) +
                                                  s1_r * (static_cast<float>(hi_r) + da1));
                                acc_h[t] += sx * (s0_h * (static_cast<float>(lo_h) + dc0) +
                                                  s1_h * (static_cast<float>(hi_h) + dc1));
                            } else {
                                acc_r[t] += sx * (s0_r * static_cast<float>(lo_r) + s1_r * static_cast<float>(hi_r));
                                acc_h[t] += sx * (s0_h * static_cast<float>(lo_h) + s1_h * static_cast<float>(hi_h));
                            }
                        } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                            const float sum32 = static_cast<float>(xs0 + xs1 + xs2 + xs3);
                            acc_r[t] += sx * s0_r * (static_cast<float>(lo_r + hi_r) + m0_r * sum32);
                            acc_h[t] += sx * s0_h * (static_cast<float>(lo_h + hi_h) + m0_h * sum32);
                        } else {
                            acc_r[t] += sx * s0_r * static_cast<float>(lo_r + hi_r);
                            acc_h[t] += sx * s0_h * static_cast<float>(lo_h + hi_h);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TOK_MAX; ++t) {
        acc_r[t] += __shfl_xor_sync(0xffffffffu, acc_r[t], 8);
        acc_r[t] += __shfl_xor_sync(0xffffffffu, acc_r[t], 16);
        acc_h[t] += __shfl_xor_sync(0xffffffffu, acc_h[t], 8);
        acc_h[t] += __shfl_xor_sync(0xffffffffu, acc_h[t], 16);
    }

    __shared__ float s_red[2][4][16][TOK_MAX];
    if (tile < n_tiles && kslot == 0) {
        #pragma unroll
        for (int t = 0; t < TOK_MAX; ++t) {
            s_red[tg][wid4][r][t]     = acc_r[t];
            s_red[tg][wid4][r + 8][t] = acc_h[t];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * TOK_MAX; idx += 256) {
        const int tt   = idx / (16 * TOK_MAX);
        const int rem  = idx - tt * (16 * TOK_MAX);
        const int rowi = rem / TOK_MAX;
        const int t    = rem - rowi * TOK_MAX;
        const int row  = (blockIdx.x * 2 + tt) * 16 + rowi;
        if (t < M && row < rows) {
            Y[static_cast<size_t>(t) * y_stride + row] = __float2half(
                s_red[tt][0][rowi][t] + s_red[tt][1][rowi][t] +
                s_red[tt][2][rowi][t] + s_red[tt][3][rowi][t]);
        }
    }
}

// ============================================================================
// Hoisted-header Q4_K warpsplit (k4-loop loads uint4 q_u4 and headers once!)
// Accelerates StdQ4K DFlash-2 (M=8: 467->768 GB/s, M=16: 334->548 GB/s).
// ============================================================================
template <int TN>
__global__ void __launch_bounds__(256, 2)
q4k_fast_warpsplit_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    const int n_tiles  = (rows + 15) >> 4;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = blockIdx.x * 2 + tg;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * 2304;
            const uint4 hr  = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2 + 0);
            const uint4 hhi = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2 + 1);
            float dr, dmr, dhi, dmhi;
            half2_to_floats(hr.x, dr, dmr);
            half2_to_floats(hhi.x, dhi, dmhi);

            for (int k4 = 0; k4 < 4; ++k4) {
                const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + k4 * 32 + lane);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = k4 * 2 + sub;
                    const uint32_t w01 = sub ? q_u4.z : q_u4.x;
                    const uint32_t w23 = sub ? q_u4.w : q_u4.y;
                    const uint32_t a0 = w01 & 0x0F0F0F0Fu, a1 = (w01 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t a2 = w23 & 0x0F0F0F0Fu, a3 = (w23 >> 4) & 0x0F0F0F0Fu;

                    uint32_t sc_r, mn_r, sc_hi, mn_hi;
                    if (k4 < 2) {
                        const int sh = k32 * 8;
                        sc_r  = (hr.y  >> sh) & 63u; mn_r  = (hr.z  >> sh) & 63u;
                        sc_hi = (hhi.y >> sh) & 63u; mn_hi = (hhi.z >> sh) & 63u;
                    } else {
                        const int sh = (k32 - 4) * 8;
                        const uint32_t b2r = (hr.w >> sh) & 0xFFu, b0r = (hr.y >> sh) & 0xFFu, b1r = (hr.z >> sh) & 0xFFu;
                        sc_r = (b2r & 0xFu) | ((b0r >> 6) << 4); mn_r = (b2r >> 4) | ((b1r >> 6) << 4);
                        const uint32_t b2h = (hhi.w >> sh) & 0xFFu, b0h = (hhi.y >> sh) & 0xFFu, b1h = (hhi.z >> sh) & 0xFFu;
                        sc_hi = (b2h & 0xFu) | ((b0h >> 6) << 4); mn_hi = (b2h >> 4) | ((b1h >> 6) << 4);
                    }
                    const float sr = dr  * static_cast<float>(sc_r),  mr = -dmr  * static_cast<float>(mn_r);
                    const float sh = dhi * static_cast<float>(sc_hi), mh = -dmhi * static_cast<float>(mn_hi);
                    const int g32 = g * 8 + k32;
                    #pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + nt) * 32 + lane]);
                        const int t0 = nt * 8 + 2 * c;
                        const int t1 = t0 + 1;
                        float sx0 = 0.0f, sx1 = 0.0f;
                        short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                        if (t0 < M) {
                            sx0 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]);
                            const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                            xs0 = *reinterpret_cast<const short4*>(&u0);
                        }
                        if (t1 < M) {
                            sx1 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]);
                            const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                            xs1 = *reinterpret_cast<const short4*>(&u1);
                        }
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                        const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                        const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                        acc[nt][0] += sx0 * (sr * static_cast<float>(d0) + mr * sum0);
                        acc[nt][1] += sx1 * (sr * static_cast<float>(d1) + mr * sum1);
                        acc[nt][2] += sx0 * (sh * static_cast<float>(d2) + mh * sum0);
                        acc[nt][3] += sx1 * (sh * static_cast<float>(d3) + mh * sum1);
                    }
                }
            }
        }
    }

    __shared__ float s_red[2][4][16][TN * 8];
    if (tile < n_tiles) {
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int t0 = nt * 8 + 2 * c;
            s_red[tg][wid4][r][t0]         = acc[nt][0];
            s_red[tg][wid4][r][t0 + 1]     = acc[nt][1];
            s_red[tg][wid4][r + 8][t0]     = acc[nt][2];
            s_red[tg][wid4][r + 8][t0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    const int n_cols_m = TN * 8;
    for (int idx = tid; idx < 32 * n_cols_m; idx += 256) {
        const int tt   = idx / (16 * n_cols_m);
        const int rem  = idx - tt * (16 * n_cols_m);
        const int rowi = rem / n_cols_m;
        const int tok  = rem - rowi * n_cols_m;
        const int row  = (blockIdx.x * 2 + tt) * 16 + rowi;
        if (tok < M && row < rows) {
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(
                s_red[tt][0][rowi][tok] + s_red[tt][1][rowi][tok] +
                s_red[tt][2][rowi][tok] + s_red[tt][3][rowi][tok]);
        }
    }
}

// ============================================================================
// Hybrid 1-thr/k32 decode -> warp SMEM -> mma.m16n8k32 for M = 5..16 (TN = 1, 2)
// ============================================================================
template <int KIND, int TN>
__global__ void __launch_bounds__(256, 2)
iq_hybrid_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    __shared__ uint4 s_w[8][4][32];
    __shared__ float4 s_sc[8][4][8];
    __shared__ float4 s_mn[KIND == IQ_KIND_Q2K ? 8 : 1][4][8];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int wid = tid >> 5, lane = tid & 31;
    const int tg = wid >> 2, wid4 = wid & 3;
    const int tile = blockIdx.x * 2 + tg;
    const int n_tiles = (rows + 15) >> 4, n_groups = cols >> 8, slab_b = iq_slab_bytes(KIND);
    const int total_nt = (m_pad + 7) >> 3;
    const int r_d = lane & 7, ks = lane >> 3;
    const int r_m = lane >> 2, c_m = lane & 3;
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    constexpr bool SPLIT = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                            KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k32_d = ks + kh * 4;
                uint32_t wr[8], wh[8];
                float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
                float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
                float dlt_r[4], dlt_h[4];
                decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                    s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s_w[wid][ks][(r_d << 2) | c] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
                }
                s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
                if constexpr (KIND == IQ_KIND_Q2K) {
                    s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
                }
                __syncwarp();

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 a = s_w[wid][k][lane];
                    const float4 sc = s_sc[wid][k][r_m];
                    float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (KIND == IQ_KIND_Q2K) mn = s_mn[wid][k][r_m];
                    const int g32 = g * 8 + kh * 4 + k;
                    #pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + nt) * 32 + lane]);
                        const int t0 = nt * 8 + 2 * c_m, t1 = t0 + 1;
                        const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                        const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                        if constexpr (SPLIT) {
                            int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                            mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                            if constexpr (KIND == IQ_KIND_Q2K) {
                                short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                                if (t0 < M) {
                                    const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                                    xs0 = *reinterpret_cast<const short4*>(&u0);
                                }
                                if (t1 < M) {
                                    const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                                    xs1 = *reinterpret_cast<const short4*>(&u1);
                                }
                                const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                acc[nt][0] += sx0 * (sc.x * d0 + mn.x * s0a + sc.y * e0 + mn.y * s1a);
                                acc[nt][1] += sx1 * (sc.x * d1 + mn.x * s0b + sc.y * e1 + mn.y * s1b);
                                acc[nt][2] += sx0 * (sc.z * d2 + mn.z * s0a + sc.w * e2 + mn.w * s1a);
                                acc[nt][3] += sx1 * (sc.z * d3 + mn.z * s0b + sc.w * e3 + mn.w * s1b);
                            } else {
                                acc[nt][0] += sx0 * (sc.x * d0 + sc.y * e0);
                                acc[nt][1] += sx1 * (sc.x * d1 + sc.y * e1);
                                acc[nt][2] += sx0 * (sc.z * d2 + sc.w * e2);
                                acc[nt][3] += sx1 * (sc.z * d3 + sc.w * e3);
                            }
                        } else {
                            int32_t d0, d1, d2, d3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                            acc[nt][0] += sx0 * sc.x * static_cast<float>(d0);
                            acc[nt][1] += sx1 * sc.x * static_cast<float>(d1);
                            acc[nt][2] += sx0 * sc.z * static_cast<float>(d2);
                            acc[nt][3] += sx1 * sc.z * static_cast<float>(d3);
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    __shared__ float s_red[2][4][16][TN * 8];
    if (tile < n_tiles) {
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int t0 = nt * 8 + 2 * c_m;
            s_red[tg][wid4][r_m][t0]         = acc[nt][0];
            s_red[tg][wid4][r_m][t0 + 1]     = acc[nt][1];
            s_red[tg][wid4][r_m + 8][t0]     = acc[nt][2];
            s_red[tg][wid4][r_m + 8][t0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    const int nm = TN * 8;
    for (int idx = tid; idx < 32 * nm; idx += 256) {
        const int tt   = idx / (16 * nm);
        const int rem  = idx - tt * (16 * nm);
        const int ri   = rem / nm;
        const int tok  = rem - ri * nm;
        const int row  = (blockIdx.x * 2 + tt) * 16 + ri;
        if (tok < M && row < rows) {
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(
                s_red[tt][0][ri][tok] + s_red[tt][1][ri][tok] +
                s_red[tt][2][ri][tok] + s_red[tt][3][ri][tok]);
        }
    }
}

// ============================================================================
// Tier 0: gemv_iq_m1_kernel (M == 1, DP4A, 4-warp split-K, single 16-row tile)
//   - Replaces the 8-token MMA (7/8 wasted) with per-lane __dp4a partial dots over
//     the exact same fragment-major slab layout; only 2 accumulators/lane.
//   - Arithmetic sign expansion (ksigns_field_to_mask32) removes 7-bit LUT gathers.
//   - k32 loop fully unrolled so slab-invariant header loads are CSE-hoisted.
// ============================================================================
template <int KIND>
__global__ void gemv_iq_m1_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride, int m_pad
) {
    const int n_tiles = (rows + 15) >> 4;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int tg       = wid >> 2;   // 0/1: row-tile within CTA (32 rows/CTA)
    const int wid4     = wid & 3;    // 4-way split-K within tile group
    const int tile     = blockIdx.x * 2 + tg;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);

    constexpr bool SPLIT_SCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                                  KIND == IQ_KIND_IQ1_M);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_IQ1_S ||
                               KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    // Small GGML grid tables cached in shared memory per CTA (replaces divergent L1 gathers).
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 : 0;
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0);
    __shared__ uint8_t s_grid[USE_SMEM_TBL ? TBL_BYTES : 16];
    if constexpr (USE_SMEM_TBL) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += 256) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }

    float acc_r = 0.0f, acc_r8 = 0.0f;

    if (tile < n_tiles) {
    for (int g = wid4; g < n_groups; g += 4) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        #pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
            const IqDecodedK32<KIND> dec =
                decode_k32_codes<KIND, USE_SMEM_TBL>(slab, k32, lane, r, c, s_grid);
            const int g32 = g * 8 + k32;
            const uint2 xv = __ldg(&xq_u2[static_cast<size_t>(g32) * 4 + c]);
            const float sx = __ldg(&sx32[static_cast<size_t>(g32) * m_pad]);

            [[maybe_unused]] int xs0 = 0, xs1 = 0, xs2 = 0, xs3 = 0;
            if constexpr (NEEDS_XS) {
                const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) +
                                        static_cast<size_t>(g32) * m_pad);
                const short4 xs = *reinterpret_cast<const short4*>(&xsu);
                xs0 = xs.x; xs1 = xs.y; xs2 = xs.z; xs3 = xs.w;
            }

            int lo_r  = __dp4a(static_cast<int>(dec.a0), static_cast<int>(xv.x), 0);
            int hi_r  = __dp4a(static_cast<int>(dec.a2), static_cast<int>(xv.y), 0);
            int lo_r8 = __dp4a(static_cast<int>(dec.a1), static_cast<int>(xv.x), 0);
            int hi_r8 = __dp4a(static_cast<int>(dec.a3), static_cast<int>(xv.y), 0);

            // Integer-reduce the 4 c-lanes BEFORE the float scale multiply, so the
            // floating-point expression is bitwise identical to the mma.m16n8k32 path
            // (required for exact M=1 vs batched/spec-decode parity).
            if constexpr (SPLIT_SCALE) {
                lo_r  += iq_shfl_xor_i32_fast(lo_r,  1);
                lo_r  += iq_shfl_xor_i32_fast(lo_r,  2);
                hi_r  += iq_shfl_xor_i32_fast(hi_r,  1);
                hi_r  += iq_shfl_xor_i32_fast(hi_r,  2);
                lo_r8 += iq_shfl_xor_i32_fast(lo_r8, 1);
                lo_r8 += iq_shfl_xor_i32_fast(lo_r8, 2);
                hi_r8 += iq_shfl_xor_i32_fast(hi_r8, 1);
                hi_r8 += iq_shfl_xor_i32_fast(hi_r8, 2);
                if constexpr (KIND == IQ_KIND_Q2K) {
                    if (c == 0) {
                        const float sum0 = static_cast<float>(xs0 + xs1);
                        const float sum1 = static_cast<float>(xs2 + xs3);
                        acc_r  += sx * (dec.s0_r  * static_cast<float>(lo_r)  + dec.m0_r  * sum0 +
                                        dec.s1_r  * static_cast<float>(hi_r)  + dec.m1_r  * sum1);
                        acc_r8 += sx * (dec.s0_hi * static_cast<float>(lo_r8) + dec.m0_hi * sum0 +
                                        dec.s1_hi * static_cast<float>(hi_r8) + dec.m1_hi * sum1);
                    }
                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                    if (c == 0) {
                        const float da0 = dec.dlt0_r  * static_cast<float>(xs0) + dec.dlt1_r  * static_cast<float>(xs1);
                        const float da1 = dec.dlt2_r  * static_cast<float>(xs2) + dec.dlt3_r  * static_cast<float>(xs3);
                        const float dc0 = dec.dlt0_hi * static_cast<float>(xs0) + dec.dlt1_hi * static_cast<float>(xs1);
                        const float dc1 = dec.dlt2_hi * static_cast<float>(xs2) + dec.dlt3_hi * static_cast<float>(xs3);
                        acc_r  += sx * (dec.s0_r  * (static_cast<float>(lo_r)  + da0) +
                                        dec.s1_r  * (static_cast<float>(hi_r)  + da1));
                        acc_r8 += sx * (dec.s0_hi * (static_cast<float>(lo_r8) + dc0) +
                                        dec.s1_hi * (static_cast<float>(hi_r8) + dc1));
                    }
                } else {
                    acc_r  += sx * (dec.s0_r  * static_cast<float>(lo_r)  + dec.s1_r  * static_cast<float>(hi_r));
                    acc_r8 += sx * (dec.s0_hi * static_cast<float>(lo_r8) + dec.s1_hi * static_cast<float>(hi_r8));
                }
            } else {
                int dot_r  = lo_r + hi_r;
                int dot_r8 = lo_r8 + hi_r8;
                dot_r  += iq_shfl_xor_i32_fast(dot_r,  1);
                dot_r  += iq_shfl_xor_i32_fast(dot_r,  2);
                dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 1);
                dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 2);
                if constexpr (KIND == IQ_KIND_Q4K) {
                    const float sum32 = static_cast<float>(xs0 + xs1 + xs2 + xs3);
                    acc_r  += sx * (dec.s0_r  * static_cast<float>(dot_r)  + dec.m0_r  * sum32);
                    acc_r8 += sx * (dec.s0_hi * static_cast<float>(dot_r8) + dec.m0_hi * sum32);
                } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                    const float sum32 = static_cast<float>(xs0 + xs1 + xs2 + xs3);
                    acc_r  += sx * dec.s0_r  * (static_cast<float>(dot_r)  + dec.m0_r  * sum32);
                    acc_r8 += sx * dec.s0_hi * (static_cast<float>(dot_r8) + dec.m0_hi * sum32);
                } else {
                    acc_r  += sx * dec.s0_r  * static_cast<float>(dot_r);
                    acc_r8 += sx * dec.s0_hi * static_cast<float>(dot_r8);
                }
            }
        }
    }

    } // tile < n_tiles

    // 4 warps per tile reduce via shared memory in fixed order wid4=0..3 (same as mma path).
    __shared__ float s_red[2][4][16];
    if (tile < n_tiles && c == 0) {
        s_red[tg][wid4][r]     = acc_r;
        s_red[tg][wid4][r + 8] = acc_r8;
    }
    __syncthreads();

    if (tid < 32) {
        const int tt   = tid >> 4;
        const int rowi = tid & 15;
        const int trow = (blockIdx.x * 2 + tt) * 16 + rowi;
        if (trow < rows) {
            const float sum = s_red[tt][0][rowi] + s_red[tt][1][rowi] +
                              s_red[tt][2][rowi] + s_red[tt][3][rowi];
            Y[trow] = __float2half(sum);
        }
    }
}

// ============================================================================
// Tier 1: gemv_iq_kernel (M <= 4, 4-warp split-K, 2 tiles/CTA, s_grid, unrolled k32)
// ============================================================================
template <int KIND>
__global__ void __launch_bounds__(256, 2) gemv_iq_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    const int n_tiles  = (rows + 15) >> 4;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = blockIdx.x * 2 + tg;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int total_nt = (M == 1) ? 1 : ((m_pad + 7) >> 3);

    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 : 0;
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0);
    __shared__ uint8_t s_grid[USE_SMEM_TBL ? TBL_BYTES : 16];
    if constexpr (USE_SMEM_TBL) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += 256) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int t0 = 2 * c;
    const int t1 = 2 * c + 1;

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll
            for (int k32 = 0; k32 < 8; ++k32) {
                const IqDecodedK32<KIND> dec =
                    decode_k32_codes<KIND, USE_SMEM_TBL>(slab, k32, lane, r, c, s_grid);
                const int g32 = g * 8 + k32;

                uint2 xv = make_uint2(0u, 0u);
                if (M == 1) {
                    if (r == 0) xv = __ldg(&xq_u2[static_cast<size_t>(g32) * 4 + c]);
                } else {
                    if (r < M) xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt) * 32 + lane]);
                }

                float sx0 = 0.0f, sx1 = 0.0f;
                short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                if (t0 < M) {
                    sx0 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]);
                    const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) +
                                            static_cast<size_t>(g32) * m_pad + t0);
                    xs0 = *reinterpret_cast<const short4*>(&xsu);
                }
                if (t1 < M) {
                    sx1 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]);
                    const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) +
                                            static_cast<size_t>(g32) * m_pad + t1);
                    xs1 = *reinterpret_cast<const short4*>(&xsu);
                }

                mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1, acc0, acc1, acc2, acc3);
            }
        }
    }

    __shared__ float s_red[2][4][16][4];
    if (tile < n_tiles && c < 2) {
        if (t0 < M) {
            s_red[tg][wid4][r][t0]     = acc0;
            s_red[tg][wid4][r + 8][t0] = acc2;
        }
        if (t1 < M) {
            s_red[tg][wid4][r][t1]     = acc1;
            s_red[tg][wid4][r + 8][t1] = acc3;
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int tt   = tid >> 4;
        const int rowi = tid & 15;
        const int row  = (blockIdx.x * 2 + tt) * 16 + rowi;
        if (row < rows) {
            for (int t = 0; t < M; ++t) {
                const float sum = s_red[tt][0][rowi][t] + s_red[tt][1][rowi][t] +
                                  s_red[tt][2][rowi][t] + s_red[tt][3][rowi][t];
                Y[static_cast<size_t>(t) * y_stride + row] = __float2half(sum);
            }
        }
    }
}

// ============================================================================
// Tier 2: k_iq_warpsplit_kernel (M = 5..32, TN in {1, 2, 3, 4}, 2 tiles/CTA, s_grid, unrolled k32)
// ============================================================================
template <int KIND, int TN>
__global__ void __launch_bounds__(256, 2) k_iq_warpsplit_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    const int n_tiles  = (rows + 15) >> 4;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = blockIdx.x * 2 + tg;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int total_nt = (m_pad + 7) >> 3;

    constexpr bool UNROLL_K32 = !(KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K ||
                                  KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M);
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 : 0;
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0);
    __shared__ uint8_t s_grid[USE_SMEM_TBL ? TBL_BYTES : 16];
    if constexpr (USE_SMEM_TBL) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += 256) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll (UNROLL_K32 ? 8 : 1)
            for (int k32 = 0; k32 < 8; ++k32) {
                const IqDecodedK32<KIND> dec =
                    decode_k32_codes<KIND, USE_SMEM_TBL>(slab, k32, lane, r, c, s_grid);
                const int g32 = g * 8 + k32;

                #pragma unroll
                for (int nt = 0; nt < TN; ++nt) {
                    const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + nt) * 32 + lane]);
                    const int t0 = nt * 8 + 2 * c;
                    const int t1 = t0 + 1;
                    float sx0 = 0.0f, sx1 = 0.0f;
                    short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                    if (t0 < M) {
                        sx0 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]);
                        const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) +
                                                static_cast<size_t>(g32) * m_pad + t0);
                        xs0 = *reinterpret_cast<const short4*>(&xsu);
                    }
                    if (t1 < M) {
                        sx1 = __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]);
                        const uint2 xsu = __ldg(reinterpret_cast<const uint2*>(xsum16) +
                                                static_cast<size_t>(g32) * m_pad + t1);
                        xs1 = *reinterpret_cast<const short4*>(&xsu);
                    }
                    mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1,
                                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
        }
    }

    __shared__ float s_red[2][4][16][TN * 8];
    if (tile < n_tiles) {
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int t0 = nt * 8 + 2 * c;
            s_red[tg][wid4][r][t0]         = acc[nt][0];
            s_red[tg][wid4][r][t0 + 1]     = acc[nt][1];
            s_red[tg][wid4][r + 8][t0]     = acc[nt][2];
            s_red[tg][wid4][r + 8][t0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();

    const int n_cols_m = TN * 8;
    for (int idx = tid; idx < 32 * n_cols_m; idx += 256) {
        const int tt          = idx / (16 * n_cols_m);
        const int rem         = idx - tt * (16 * n_cols_m);
        const int row_in_tile = rem / n_cols_m;
        const int tok         = rem - row_in_tile * n_cols_m;
        const int row         = (blockIdx.x * 2 + tt) * 16 + row_in_tile;
        if (tok < M && row < rows) {
            const float sum = s_red[tt][0][row_in_tile][tok] + s_red[tt][1][row_in_tile][tok] +
                              s_red[tt][2][row_in_tile][tok] + s_red[tt][3][row_in_tile][tok];
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
        }
    }
}

// ============================================================================
// Tier 3: k_iq_chunk_kernel (M >= 33, persistent SMEM double-buffered ring)
//   - CTA_NT = 8 (64 tokens) for 33 <= M <= 64 reads & decodes W ONCE instead of twice!
//   - CTA_NT = 4 (32 tokens) for M > 64.
//   - Omits xsum16 SMEM for !NEEDS_XS kinds so 2 CTAs/SM fit at CTA_NT = 8 on sm_86.
// ============================================================================
template <int KIND, int CTA_NT>
__global__ void __launch_bounds__(288, 2) k_iq_chunk_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int NS = 2;
    constexpr int CTA_TILES = 8;
    constexpr int CTA_TOK   = CTA_NT * 8;
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_IQ1_S ||
                               KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int XS_TOK    = NEEDS_XS ? CTA_TOK : 1;

    struct StageSmem {
        uint2  xq[8][CTA_NT][32];
        float  sx[8][CTA_TOK];
        short4 xs[8][XS_TOK];
    };

    __shared__ StageSmem s_ring[NS];
    __shared__ uint64_t  s_bar_prod[NS];
    __shared__ uint64_t  s_bar_cons[NS];
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];

    const int tid  = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 288);
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int n_tiles    = (rows + 15) >> 4;
    const int n_groups   = cols >> 8;
    const int total_nt   = (m_pad + 7) >> 3;
    const int row_blocks = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int m_blocks   = (total_nt + CTA_NT - 1) / CTA_NT;
    const int n_units    = row_blocks * m_blocks;
    const int slab_b     = iq_slab_bytes(KIND);

    const size_t rb_bytes = static_cast<size_t>(CTA_TILES) * n_groups * slab_b;
    const int fit_rb = static_cast<int>(3500000ULL / (rb_bytes > 0 ? rb_bytes : 1ULL));
    const int stay   = min(row_blocks, max(1, fit_rb));
    const int band_sz = stay * m_blocks;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        const int band     = u / band_sz;
        const int rem      = u % band_sz;
        const int stay_cur = min(stay, row_blocks - band * stay);
        const int mb       = rem / stay_cur;
        const int rb       = band * stay + (rem % stay_cur);

        const int rb_tile_base = rb * CTA_TILES;
        const int mb_nt_base   = mb * CTA_NT;
        const int mb_tok_base  = mb_nt_base * 8;

        __syncthreads();
        if (tid < NS) {
            iq_bar_init(&s_bar_prod[tid], 32);
            iq_bar_init(&s_bar_cons[tid], 256);
        }
        __syncthreads();

        if (wid == 8) {
            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                if (g >= NS) {
                    iq_bar_wait(&s_bar_cons[st], (cy - 1) & 1);
                }

                // 1) Copy xq: 8*CTA_NT rows of 256B = (128*CTA_NT) uint4
                constexpr int XQ_IT = 4 * CTA_NT;
                #pragma unroll
                for (int it = 0; it < XQ_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k32    = idx_u4 / (CTA_NT * 16);
                    const int rem_k  = idx_u4 - k32 * (CTA_NT * 16);
                    const int nt     = rem_k >> 4;
                    const int u4_in  = rem_k & 15;
                    const int g32    = g * 8 + k32;
                    const int g_nt   = mb_nt_base + nt;
                    const bool valid = (g_nt < total_nt);
                    const uint2* g_ptr = xq_u2 + (static_cast<size_t>(g32) * total_nt + (valid ? g_nt : 0)) * 32 + u4_in * 2;
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].xq[k32][nt][u4_in * 2]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 2) Copy sx32: 8 * CTA_TOK floats
                constexpr int SX_IT = CTA_NT / 2;
                #pragma unroll
                for (int it = 0; it < SX_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k32    = idx_u4 / (CTA_TOK / 4);
                    const int t_off  = (idx_u4 % (CTA_TOK / 4)) * 4;
                    const int g32    = g * 8 + k32;
                    const int g_tok  = mb_tok_base + t_off;
                    const bool valid = (g_tok < m_pad);
                    const float* g_ptr = sx32 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].sx[k32][t_off]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 3) Copy xsum16 only when NEEDS_XS
                if constexpr (NEEDS_XS) {
                    constexpr int XS_IT = CTA_NT;
                    #pragma unroll
                    for (int it = 0; it < XS_IT; ++it) {
                        const int idx_u4 = it * 32 + lane;
                        const int k32    = idx_u4 / (CTA_TOK / 2);
                        const int t_off  = (idx_u4 % (CTA_TOK / 2)) * 2;
                        const int g32    = g * 8 + k32;
                        const int g_tok  = mb_tok_base + t_off;
                        const bool valid = (g_tok < m_pad);
                        const short4* g_ptr = xsum16 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                        const uint32_t s_addr = iq_smem_addr(&s_ring[st].xs[k32][t_off]);
                        iq_cp16_pred(s_addr, g_ptr, valid);
                    }
                }

                iq_cp_async_bar_arrive(&s_bar_prod[st]);
            }
        } else {
            const int tile = rb_tile_base + wid;
            const int r  = lane >> 2;
            const int c  = lane & 3;
            const int tok_c_off = 2 * c;

            float acc[CTA_NT][4];
            #pragma unroll
            for (int nn = 0; nn < CTA_NT; ++nn) {
                acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
                acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
            }

            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                iq_bar_wait(&s_bar_prod[st], cy & 1);

                if (tile < n_tiles) {
                    const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
                    for (int k32 = 0; k32 < 8; ++k32) {
                        const IqDecodedK32<KIND> dec = decode_k32_codes<KIND, DO_SMEM>(slab, k32, lane, r, c, s_grid);
                        #pragma unroll
                        for (int nn = 0; nn < CTA_NT; ++nn) {
                            const uint2 xv    = s_ring[st].xq[k32][nn][lane];
                            const int t_smem  = nn * 8 + tok_c_off;
                            const float sx0   = s_ring[st].sx[k32][t_smem];
                            const float sx1   = s_ring[st].sx[k32][t_smem + 1];
                            short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                            if constexpr (NEEDS_XS) {
                                xs0 = s_ring[st].xs[k32][t_smem];
                                xs1 = s_ring[st].xs[k32][t_smem + 1];
                            }
                            mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1,
                                                acc[nn][0], acc[nn][1], acc[nn][2], acc[nn][3]);
                        }
                    }
                }

                iq_bar_arrive(&s_bar_cons[st]);
            }

            if (tile < n_tiles) {
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int nn = 0; nn < CTA_NT; ++nn) {
                    const int tok0 = mb_tok_base + nn * 8 + tok_c_off;
                    const int tok1 = tok0 + 1;
                    if (tok0 < M) {
                        if (row0 < rows) Y[static_cast<size_t>(tok0) * y_stride + row0] = __float2half(acc[nn][0]);
                        if (row1 < rows) Y[static_cast<size_t>(tok0) * y_stride + row1] = __float2half(acc[nn][2]);
                    }
                    if (tok1 < M) {
                        if (row0 < rows) Y[static_cast<size_t>(tok1) * y_stride + row0] = __float2half(acc[nn][1]);
                        if (row1 < rows) Y[static_cast<size_t>(tok1) * y_stride + row1] = __float2half(acc[nn][3]);
                    }
                }
            }
        }
    }
}

// Fused Q8_0 K+V pair GEMV for M == 1 (1 launch, 32 CTAs on 82 SMs, 8-way split-K/tile).
// ISTA GSQ-RCO IQ3_XXS uses Q8_0 for attn_k and attn_v on all 52 layers.
__global__ void __launch_bounds__(256, 4)
gemv_q8_kv_pair_m1_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    int kv_rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    __half* __restrict__ Yk,
    __half* __restrict__ Yv,
    int m_pad
) {
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int is_v         = (blockIdx.x >= n_tiles_each) ? 1 : 0;
    const int tile         = is_v ? (blockIdx.x - n_tiles_each) : blockIdx.x;
    const uint8_t* W       = is_v ? Wv : Wk;
    __half* Y              = is_v ? Yv : Yk;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;

    float acc_r = 0.0f, acc_r8 = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
        const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(slab + 4096);
        #pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint2 q0 = __ldg(&qs[(k32 * 2 + 0) * 32 + lane]);
            const uint2 q1 = __ldg(&qs[(k32 * 2 + 1) * 32 + lane]);
            const uint32_t d_pair = __ldg(&d_ptr[k32 * 8 + r]);
            float s0_r, s0_hi;
            half2_to_floats(d_pair, s0_r, s0_hi);
            const int g32 = g * 8 + k32;
            const uint2 xv = __ldg(&xq_u2[static_cast<size_t>(g32) * 4 + c]);
            const float sx = __ldg(&sx32[static_cast<size_t>(g32) * m_pad]);
            int dot_r  = __dp4a(static_cast<int>(q0.x), static_cast<int>(xv.x),
                                __dp4a(static_cast<int>(q1.x), static_cast<int>(xv.y), 0));
            int dot_r8 = __dp4a(static_cast<int>(q0.y), static_cast<int>(xv.x),
                                __dp4a(static_cast<int>(q1.y), static_cast<int>(xv.y), 0));
            dot_r  += iq_shfl_xor_i32_fast(dot_r, 1);
            dot_r  += iq_shfl_xor_i32_fast(dot_r, 2);
            dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 1);
            dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 2);
            acc_r  += sx * s0_r  * static_cast<float>(dot_r);
            acc_r8 += sx * s0_hi * static_cast<float>(dot_r8);
        }
    }

    __shared__ float s_red[8][16];
    if (c == 0) {
        s_red[wid][r]     = acc_r;
        s_red[wid][r + 8] = acc_r8;
    }
    __syncthreads();

    if (tid < 16) {
        const int row = tile * 16 + tid;
        if (row < kv_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
            Y[row] = __float2half(sum);
        }
    }
}

// ============================================================================
// Exact int8 pre-scaled helpers for Q2_K ([0..45]) and IQ1_M ([-15..15]).
// Cuts mma.m16n8k32 count in half with zero rounding error.
// ============================================================================
__device__ __forceinline__ uint32_t iq_mul_u8x4_s(uint32_t u, uint32_t s) {
    return u * s;
}

__device__ __forceinline__ uint32_t iq_mul_s8x4_s(uint32_t u, int s) {
    const int8_t b0 = static_cast<int8_t>(static_cast<int8_t>(u & 0xFFu) * s);
    const int8_t b1 = static_cast<int8_t>(static_cast<int8_t>((u >> 8) & 0xFFu) * s);
    const int8_t b2 = static_cast<int8_t>(static_cast<int8_t>((u >> 16) & 0xFFu) * s);
    const int8_t b3 = static_cast<int8_t>(static_cast<int8_t>((u >> 24) & 0xFFu) * s);
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// ============================================================================
// 1-warp-per-tile direct __ldg full-k32 MMA kernel (M = 9..64, TN in {2,3,4,8})
// Zero s_ring / mbarrier overhead, zero 4x redundant decode, exact Q2_K/IQ1_M prescale.
// ============================================================================
template <int KIND, int TN, int MIN_BLK>
__global__ void __launch_bounds__(256, MIN_BLK)
iq_1wt_ldg_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr bool EXACT_PRESCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRESCALE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    __shared__ uint4 s_w[8][4][32];
    __shared__ float4 s_sc[8][4][8];
    __shared__ float4 s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ float4 s_mn_h[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int tile     = blockIdx.x * 8 + wid;
    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int slab_b   = iq_slab_bytes(KIND);
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);
    if (tile >= n_tiles) return;

    const int r_d   = lane & 7;
    const int ks    = lane >> 3;
    const int r_m   = lane >> 2;
    const int c_m   = lane & 3;
    const int tok_c = 2 * c_m;

    float acc[TN][4];
    #pragma unroll
    for (int nn = 0; nn < TN; ++nn) {
        acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
        acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
    }

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int k32_d = ks + kh * 4;
            uint32_t wr[8], wh[8];
            float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
            float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
            float dlt_r[4], dlt_h[4];
            if constexpr (KIND == IQ_KIND_Q2K) {
                const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r_d);
                float dr, dmr, dhi, dmhi;
                half2_to_floats(dm.x, dr, dmr);
                half2_to_floats(dm.y, dhi, dmhi);
                const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32_d * 8 + r_d);
                const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32_d * 8 + r_d);
                const uint32_t sr0 = sc_pack & 0xFu, sr1 = (sc_pack >> 8) & 0xFu;
                const uint32_t sh0 = (sc_pack >> 16) & 0xFu, sh1 = (sc_pack >> 24) & 0xFu;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int sh = c * 8;
                    wr[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sr0);
                    wr[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), sr1);
                    wh[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), sh0);
                    wh[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), sh1);
                }
                s0_r = dr; s0_h = dhi;
                m0_r = -dmr  * static_cast<float>((sc_pack >> 4) & 0xFu);
                m1_r = -dmr  * static_cast<float>((sc_pack >> 12) & 0xFu);
                m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
                m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
            } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r_d);
                auto unp = [&](uint32_t lo32, uint32_t hi32, float& d_out, int& i0, int& i1) {
                    const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
                    const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
                    d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                    const int wi = k32_d >> 1;
                    const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
                    const int bsh = (k32_d & 1) * 6;
                    i0 = static_cast<int>(2 * ((scw >> bsh) & 7u) + 1);
                    i1 = static_cast<int>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
                };
                int ir0, ir1, ih0, ih1;
                unp(sc_u4.x, sc_u4.y, s0_r, ir0, ir1);
                unp(sc_u4.z, sc_u4.w, s0_h, ih0, ih1);
                const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32_d * 8 + r_d);
                const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32_d * 8 + r_d);
                const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
                    const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
                    const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
                    const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
                    wr[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r), ir0);
                    wr[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r >> 32), ir0);
                    wr[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r), ir1);
                    wr[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r >> 32), ir1);
                    wh[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi), ih0);
                    wh[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi >> 32), ih0);
                    wh[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi), ih1);
                    wh[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi >> 32), ih1);
                }
                s_mn[wid][ks][r_d] = make_float4(
                    ((qh0r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                    ((qh0r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                    ((qh1r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir1),
                    ((qh1r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir1));
                s_mn_h[wid][ks][r_d] = make_float4(
                    ((qh0h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                    ((qh0h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                    ((qh1h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih1),
                    ((qh1h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih1));
            } else {
                decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                    s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_w[wid][ks][(r_d << 2) | c] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
            }
            s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
            if constexpr (KIND == IQ_KIND_Q2K) {
                s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
            } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                s_mn[wid][ks][r_d] = make_float4(m0_r, m0_h, 0.0f, 0.0f);
            }
            __syncwarp();

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 a = s_w[wid][k][lane];
                const float4 sc = s_sc[wid][k][r_m];
                [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                [[maybe_unused]] float4 mnh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) {
                    mn = s_mn[wid][k][r_m];
                }
                if constexpr (KIND == IQ_KIND_IQ1_M) {
                    mnh = s_mn_h[wid][k][r_m];
                }
                const int g32 = g * 8 + kh * 4 + k;
                #pragma unroll
                for (int nn = 0; nn < TN; ++nn) {
                    const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + nn) * 32 + lane]);
                    const int t0 = nn * 8 + tok_c;
                    const int t1 = t0 + 1;
                    const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                    const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                    if constexpr (SPLIT) {
                        int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                        mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                        acc[nn][0] += sx0 * (sc.x * d0 + sc.y * e0);
                        acc[nn][1] += sx1 * (sc.x * d1 + sc.y * e1);
                        acc[nn][2] += sx0 * (sc.z * d2 + sc.w * e2);
                        acc[nn][3] += sx1 * (sc.z * d3 + sc.w * e3);
                    } else {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                        if constexpr (NEEDS_XS) {
                            short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                            if (t0 < M) {
                                const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                                xs0 = *reinterpret_cast<const short4*>(&u0);
                            }
                            if (t1 < M) {
                                const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                                xs1 = *reinterpret_cast<const short4*>(&u1);
                            }
                            if constexpr (KIND == IQ_KIND_Q2K) {
                                const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                acc[nn][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                acc[nn][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                acc[nn][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                acc[nn][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                            } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                const float da0 = mn.x * xs0.x + mn.y * xs0.y + mn.z * xs0.z + mn.w * xs0.w;
                                const float db0 = mn.x * xs1.x + mn.y * xs1.y + mn.z * xs1.z + mn.w * xs1.w;
                                const float da1 = mnh.x * xs0.x + mnh.y * xs0.y + mnh.z * xs0.z + mnh.w * xs0.w;
                                const float db1 = mnh.x * xs1.x + mnh.y * xs1.y + mnh.z * xs1.z + mnh.w * xs1.w;
                                acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + da0);
                                acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + db0);
                                acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + da1);
                                acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + db1);
                            } else {
                                const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
                            }
                        } else {
                            acc[nn][0] += sx0 * sc.x * static_cast<float>(d0);
                            acc[nn][1] += sx1 * sc.x * static_cast<float>(d1);
                            acc[nn][2] += sx0 * sc.z * static_cast<float>(d2);
                            acc[nn][3] += sx1 * sc.z * static_cast<float>(d3);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    const int row0 = tile * 16 + r_m;
    const int row1 = row0 + 8;
    #pragma unroll
    for (int nn = 0; nn < TN; ++nn) {
        const int tok0 = nn * 8 + tok_c;
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
            if (row0 < rows) Y[static_cast<size_t>(tok0) * y_stride + row0] = __float2half(acc[nn][0]);
            if (row1 < rows) Y[static_cast<size_t>(tok0) * y_stride + row1] = __float2half(acc[nn][2]);
        }
        if (tok1 < M) {
            if (row0 < rows) Y[static_cast<size_t>(tok1) * y_stride + row0] = __float2half(acc[nn][1]);
            if (row1 < rows) Y[static_cast<size_t>(tok1) * y_stride + row1] = __float2half(acc[nn][3]);
        }
    }
}

// ============================================================================
// 4-way split-K full-k32 MMA kernel (2 tiles/CTA, saturates q/g/wo/dn at 128-208+ CTAs!)
// SPLIT_M = false: M = 17..32 (TN = 3, 4) | SPLIT_M = true: M = 33..64 (2 x TN=4 CTAs)
// ============================================================================
template <int KIND, int TN, bool SPLIT_M>
__global__ void __launch_bounds__(256, 2)
iq_4ws_full_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr bool EXACT_PRE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    __shared__ uint4 s_w[8][4][32];
    __shared__ float4 s_sc[8][4][8];
    __shared__ float4 s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ float4 s_mnh[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int n_cta2   = (n_tiles + 1) >> 1;
    const int mb       = SPLIT_M ? (blockIdx.x / n_cta2) : 0;
    const int bx       = SPLIT_M ? (blockIdx.x - mb * n_cta2) : blockIdx.x;
    const int nt_base  = mb * TN;

    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = bx * 2 + tg;
    const int total_nt = (m_pad + 7) >> 3;
    const int r_d      = lane & 7;
    const int ks       = lane >> 3;
    const int r_m      = lane >> 2;
    const int c_m      = lane & 3;
    const int tok_c    = 2 * c_m;
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                const int k32_d = ks + kh * 4;
                uint32_t wr[8], wh[8];
                float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
                float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
                float dlt_r[4], dlt_h[4];
                if constexpr (KIND == IQ_KIND_Q2K) {
                    const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r_d);
                    float dr, dmr, dhi, dmhi;
                    half2_to_floats(dm.x, dr, dmr); half2_to_floats(dm.y, dhi, dmhi);
                    const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32_d * 8 + r_d);
                    const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32_d * 8 + r_d);
                    const uint32_t sr0 = sc_pack & 0xFu, sr1 = (sc_pack >> 8) & 0xFu;
                    const uint32_t sh0 = (sc_pack >> 16) & 0xFu, sh1 = (sc_pack >> 24) & 0xFu;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int sh = c * 8;
                        wr[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sr0);
                        wr[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), sr1);
                        wh[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), sh0);
                        wh[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), sh1);
                    }
                    s0_r = dr; s0_h = dhi;
                    m0_r = -dmr * static_cast<float>((sc_pack >> 4) & 0xFu);
                    m1_r = -dmr * static_cast<float>((sc_pack >> 12) & 0xFu);
                    m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
                    m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                    const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r_d);
                    auto unp = [&](uint32_t lo32, uint32_t hi32, float& d_out, int& i0, int& i1) {
                        const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
                        const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
                        d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                        const int wi = k32_d >> 1;
                        const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
                        const int bsh = (k32_d & 1) * 6;
                        i0 = static_cast<int>(2 * ((scw >> bsh) & 7u) + 1);
                        i1 = static_cast<int>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
                    };
                    int ir0, ir1, ih0, ih1;
                    unp(sc_u4.x, sc_u4.y, s0_r, ir0, ir1);
                    unp(sc_u4.z, sc_u4.w, s0_h, ih0, ih1);
                    const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32_d * 8 + r_d);
                    const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32_d * 8 + r_d);
                    const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
                    #pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
                        const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
                        const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
                        const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
                        wr[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r), ir0);
                        wr[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r >> 32), ir0);
                        wr[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r), ir1);
                        wr[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r >> 32), ir1);
                        wh[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi), ih0);
                        wh[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi >> 32), ih0);
                        wh[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi), ih1);
                        wh[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi >> 32), ih1);
                    }
                    s_mn[wid][ks][r_d] = make_float4(
                        ((qh0r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                        ((qh0r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                        ((qh1r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir1),
                        ((qh1r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir1));
                    s_mnh[wid][ks][r_d] = make_float4(
                        ((qh0h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                        ((qh0h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                        ((qh1h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih1),
                        ((qh1h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih1));
                } else {
                    decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                        s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s_w[wid][ks][(r_d << 2) | c] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
                }
                s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
                if constexpr (KIND == IQ_KIND_Q2K) s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
                else if constexpr (KIND == IQ_KIND_IQ1_S) s_mn[wid][ks][r_d] = make_float4(m0_r, m0_h, 0.0f, 0.0f);
                __syncwarp();

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 a = s_w[wid][k][lane];
                    const float4 sc = s_sc[wid][k][r_m];
                    [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    [[maybe_unused]] float4 mnh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) mn = s_mn[wid][k][r_m];
                    if constexpr (KIND == IQ_KIND_IQ1_M) mnh = s_mnh[wid][k][r_m];
                    const int g32 = g * 8 + kh * 4 + k;
                    #pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const int g_nt = nt_base + nt;
                        const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + g_nt) * 32 + lane]);
                        const int t0 = g_nt * 8 + tok_c;
                        const int t1 = t0 + 1;
                        const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                        const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                        if constexpr (SPLIT) {
                            int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                            mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                            acc[nt][0] += sx0 * (sc.x * d0 + sc.y * e0);
                            acc[nt][1] += sx1 * (sc.x * d1 + sc.y * e1);
                            acc[nt][2] += sx0 * (sc.z * d2 + sc.w * e2);
                            acc[nt][3] += sx1 * (sc.z * d3 + sc.w * e3);
                        } else {
                            int32_t d0, d1, d2, d3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                            if constexpr (NEEDS_XS) {
                                short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                                if (t0 < M) {
                                    const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                                    xs0 = *reinterpret_cast<const short4*>(&u0);
                                }
                                if (t1 < M) {
                                    const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                                    xs1 = *reinterpret_cast<const short4*>(&u1);
                                }
                                if constexpr (KIND == IQ_KIND_Q2K) {
                                    const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                    const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                    const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                    const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                    acc[nt][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                    acc[nt][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                    acc[nt][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                    acc[nt][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                    const float da0 = mn.x * xs0.x + mn.y * xs0.y + mn.z * xs0.z + mn.w * xs0.w;
                                    const float db0 = mn.x * xs1.x + mn.y * xs1.y + mn.z * xs1.z + mn.w * xs1.w;
                                    const float da1 = mnh.x * xs0.x + mnh.y * xs0.y + mnh.z * xs0.z + mnh.w * xs0.w;
                                    const float db1 = mnh.x * xs1.x + mnh.y * xs1.y + mnh.z * xs1.z + mnh.w * xs1.w;
                                    acc[nt][0] += sx0 * sc.x * (static_cast<float>(d0) + da0);
                                    acc[nt][1] += sx1 * sc.x * (static_cast<float>(d1) + db0);
                                    acc[nt][2] += sx0 * sc.z * (static_cast<float>(d2) + da1);
                                    acc[nt][3] += sx1 * sc.z * (static_cast<float>(d3) + db1);
                                } else {
                                    const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                    const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                    acc[nt][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                    acc[nt][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                    acc[nt][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                    acc[nt][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
                                }
                            } else {
                                acc[nt][0] += sx0 * sc.x * static_cast<float>(d0);
                                acc[nt][1] += sx1 * sc.x * static_cast<float>(d1);
                                acc[nt][2] += sx0 * sc.z * static_cast<float>(d2);
                                acc[nt][3] += sx1 * sc.z * static_cast<float>(d3);
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    __shared__ float s_red[2][4][16][TN * 8];
    if (tile < n_tiles) {
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int t0 = nt * 8 + tok_c;
            s_red[tg][wid4][r_m][t0]         = acc[nt][0];
            s_red[tg][wid4][r_m][t0 + 1]     = acc[nt][1];
            s_red[tg][wid4][r_m + 8][t0]     = acc[nt][2];
            s_red[tg][wid4][r_m + 8][t0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    const int nm = TN * 8;
    for (int idx = tid; idx < 32 * nm; idx += 256) {
        const int tt    = idx / (16 * nm);
        const int rem   = idx - tt * (16 * nm);
        const int ri    = rem / nm;
        const int tok_l = rem - ri * nm;
        const int tok   = nt_base * 8 + tok_l;
        const int row   = (bx * 2 + tt) * 16 + ri;
        if (tok < M && row < rows) {
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(
                s_red[tt][0][ri][tok_l] + s_red[tt][1][ri][tok_l] +
                s_red[tt][2][ri][tok_l] + s_red[tt][3][ri][tok_l]);
        }
    }
}

// ============================================================================
// Chunked full-k32 MMA kernel (kh-staged NS=2 s_ring, 0 spills, 2 CTAs/SM!)
// Used for wide_mat (gate/up/lm_head) at M = 33..64 across all 10 full_k32 kinds.
// ============================================================================
template <int KIND, int CTA_NT>
__global__ void __launch_bounds__(288, 2)
iq_chunk_full_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int NS = 2, CTA_TILES = 8, CTA_TOK = CTA_NT * 8;
    constexpr bool EXACT_PRE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int XS_TOK = NEEDS_XS ? CTA_TOK : 1;
    struct StageSmem {
        uint2  xq[4][CTA_NT][32];
        float  sx[4][CTA_TOK];
        short4 xs[4][XS_TOK];
    };
    __shared__ StageSmem s_ring[NS];
    __shared__ uint64_t  s_bar_prod[NS], s_bar_cons[NS];
    __shared__ uint4     s_w[8][4][32];
    __shared__ float4    s_sc[8][4][8];
    __shared__ float4    s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ uint2     s_q1m[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 288);
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    const int n_tiles    = (rows + 15) >> 4;
    const int n_groups   = cols >> 8;
    const int total_nt   = (m_pad + 7) >> 3;
    const int row_blocks = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int m_blocks   = (total_nt + CTA_NT - 1) / CTA_NT;
    const int n_units    = row_blocks * m_blocks;
    const int slab_b     = iq_slab_bytes(KIND);
    const int n_kh       = n_groups * 2;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        const int mb           = u / row_blocks;
        const int rb           = u % row_blocks;
        const int rb_tile_base = rb * CTA_TILES;
        const int mb_nt_base   = mb * CTA_NT;
        const int mb_tok_base  = mb_nt_base * 8;
        __syncthreads();
        if (tid < NS) {
            iq_bar_init(&s_bar_prod[tid], 32);
            iq_bar_init(&s_bar_cons[tid], 256);
        }
        __syncthreads();

        if (wid == 8) {
            for (int gh = 0; gh < n_kh; ++gh) {
                const int st = gh % NS, cy = gh / NS;
                if (gh >= NS) iq_bar_wait(&s_bar_cons[st], (cy - 1) & 1);
                const int g32_base = gh * 4;
                constexpr int XQ_IT = 2 * CTA_NT;
                #pragma unroll
                for (int it = 0; it < XQ_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k4     = idx_u4 / (CTA_NT * 16);
                    const int rem    = idx_u4 - k4 * (CTA_NT * 16);
                    const int nt     = rem >> 4;
                    const int u4_in  = rem & 15;
                    const int g_nt   = mb_nt_base + nt;
                    const bool valid = (g_nt < total_nt);
                    const uint2* gp  = xq_u2 + (static_cast<size_t>(g32_base + k4) * total_nt + (valid ? g_nt : 0)) * 32 + u4_in * 2;
                    iq_cp16_pred(iq_smem_addr(&s_ring[st].xq[k4][nt][u4_in * 2]), gp, valid);
                }
                constexpr int SX_IT = (CTA_NT >= 4) ? (CTA_NT / 4) : 1;
                #pragma unroll
                for (int it = 0; it < SX_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    if (idx_u4 < 4 * (CTA_TOK / 4)) {
                        const int k4    = idx_u4 / (CTA_TOK / 4);
                        const int t_off = (idx_u4 % (CTA_TOK / 4)) * 4;
                        const int g_tok = mb_tok_base + t_off;
                        const bool valid = (g_tok < m_pad);
                        const float* gp  = sx32 + static_cast<size_t>(g32_base + k4) * m_pad + (valid ? g_tok : 0);
                        iq_cp16_pred(iq_smem_addr(&s_ring[st].sx[k4][t_off]), gp, valid);
                    }
                }
                if constexpr (NEEDS_XS) {
                    constexpr int XS_IT = (CTA_NT >= 2) ? (CTA_NT / 2) : 1;
                    #pragma unroll
                    for (int it = 0; it < XS_IT; ++it) {
                        const int idx_u4 = it * 32 + lane;
                        if (idx_u4 < 4 * (CTA_TOK / 2)) {
                            const int k4    = idx_u4 / (CTA_TOK / 2);
                            const int t_off = (idx_u4 % (CTA_TOK / 2)) * 2;
                            const int g_tok = mb_tok_base + t_off;
                            const bool valid = (g_tok < m_pad);
                            const short4* gp = xsum16 + static_cast<size_t>(g32_base + k4) * m_pad + (valid ? g_tok : 0);
                            iq_cp16_pred(iq_smem_addr(&s_ring[st].xs[k4][t_off]), gp, valid);
                        }
                    }
                }
                iq_cp_async_bar_arrive(&s_bar_prod[st]);
            }
        } else {
            const int tile  = rb_tile_base + wid;
            const int r_d   = lane & 7;
            const int ks    = lane >> 3;
            const int r_m   = lane >> 2;
            const int c_m   = lane & 3;
            const int tok_c = 2 * c_m;
            float acc[CTA_NT][4];
            #pragma unroll
            for (int nn = 0; nn < CTA_NT; ++nn) {
                acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
                acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
            }

            for (int gh = 0; gh < n_kh; ++gh) {
                const int st    = gh % NS, cy = gh / NS;
                const int g     = gh >> 1, kh = gh & 1;
                const int k32_d = ks + kh * 4;
                if (tile < n_tiles) {
                    const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
                    uint32_t wr[8], wh[8];
                    float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
                    float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
                    float dlt_r[4], dlt_h[4];
                    if constexpr (KIND == IQ_KIND_Q2K) {
                        const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r_d);
                        float dr, dmr, dhi, dmhi;
                        half2_to_floats(dm.x, dr, dmr); half2_to_floats(dm.y, dhi, dmhi);
                        const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32_d * 8 + r_d);
                        const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32_d * 8 + r_d);
                        const uint32_t sr0 = sc_pack & 0xFu, sr1 = (sc_pack >> 8) & 0xFu;
                        const uint32_t sh0 = (sc_pack >> 16) & 0xFu, sh1 = (sc_pack >> 24) & 0xFu;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int sh = c * 8;
                            wr[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sr0);
                            wr[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), sr1);
                            wh[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), sh0);
                            wh[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), sh1);
                        }
                        s0_r = dr; s0_h = dhi;
                        m0_r = -dmr * static_cast<float>((sc_pack >> 4) & 0xFu);
                        m1_r = -dmr * static_cast<float>((sc_pack >> 12) & 0xFu);
                        m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
                        m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
                    } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                        const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r_d);
                        auto unp = [&](uint32_t lo32, uint32_t hi32, float& d_out, int& i0, int& i1) {
                            const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
                            const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
                            d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                            const int wi = k32_d >> 1;
                            const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
                            const int bsh = (k32_d & 1) * 6;
                            i0 = static_cast<int>(2 * ((scw >> bsh) & 7u) + 1);
                            i1 = static_cast<int>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
                        };
                        int ir0, ir1, ih0, ih1;
                        unp(sc_u4.x, sc_u4.y, s0_r, ir0, ir1);
                        unp(sc_u4.z, sc_u4.w, s0_h, ih0, ih1);
                        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32_d * 8 + r_d);
                        const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32_d * 8 + r_d);
                        const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
                        #pragma unroll
                        for (int ch = 0; ch < 2; ++ch) {
                            const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
                            const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
                            const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
                            const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
                            wr[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r), ir0);
                            wr[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r >> 32), ir0);
                            wr[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r), ir1);
                            wr[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r >> 32), ir1);
                            wh[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi), ih0);
                            wh[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi >> 32), ih0);
                            wh[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi), ih1);
                            wh[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi >> 32), ih1);
                        }
                        const uint32_t p_r = (ir0 & 0xFu) | ((ir1 & 0xFu) << 4)
                                           | ((qh0r & 0x08u) ? (1u << 8) : 0u) | ((qh0r & 0x80u) ? (1u << 9) : 0u)
                                           | ((qh1r & 0x08u) ? (1u << 10) : 0u) | ((qh1r & 0x80u) ? (1u << 11) : 0u);
                        const uint32_t p_h = (ih0 & 0xFu) | ((ih1 & 0xFu) << 4)
                                           | ((qh0h & 0x08u) ? (1u << 8) : 0u) | ((qh0h & 0x80u) ? (1u << 9) : 0u)
                                           | ((qh1h & 0x08u) ? (1u << 10) : 0u) | ((qh1h & 0x80u) ? (1u << 11) : 0u);
                        s_q1m[wid][ks][r_d] = make_uint2(p_r, p_h);
                    } else {
                        decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                            s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
                    }
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_w[wid][ks][(r_d << 2) | c] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
                    }
                    s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
                    if constexpr (KIND == IQ_KIND_Q2K) s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
                    else if constexpr (KIND == IQ_KIND_IQ1_S) s_mn[wid][ks][r_d] = make_float4(m0_r, m0_h, 0.0f, 0.0f);
                }
                iq_bar_wait(&s_bar_prod[st], cy & 1);
                if (tile < n_tiles) {
                    __syncwarp();
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 a = s_w[wid][k][lane];
                        const float4 sc = s_sc[wid][k][r_m];
                        [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        [[maybe_unused]] uint2 q1m = make_uint2(0u, 0u);
                        if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S) mn = s_mn[wid][k][r_m];
                        if constexpr (KIND == IQ_KIND_IQ1_M) q1m = s_q1m[wid][k][r_m];
                        #pragma unroll
                        for (int nn = 0; nn < CTA_NT; ++nn) {
                            const uint2 xv = s_ring[st].xq[k][nn][lane];
                            const int t_sm = nn * 8 + tok_c;
                            const float sx0 = s_ring[st].sx[k][t_sm];
                            const float sx1 = s_ring[st].sx[k][t_sm + 1];
                            if constexpr (SPLIT) {
                                int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                                mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                                mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                                acc[nn][0] += sx0 * (sc.x * d0 + sc.y * e0);
                                acc[nn][1] += sx1 * (sc.x * d1 + sc.y * e1);
                                acc[nn][2] += sx0 * (sc.z * d2 + sc.w * e2);
                                acc[nn][3] += sx1 * (sc.z * d3 + sc.w * e3);
                            } else {
                                int32_t d0, d1, d2, d3;
                                mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                                if constexpr (KIND == IQ_KIND_Q2K) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                    const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                    const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                    const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                    acc[nn][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                    acc[nn][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                    acc[nn][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                    acc[nn][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    auto unpack_dlt = [](uint32_t p, const short4& x) -> float {
                                        const float f0 = static_cast<float>(p & 0xFu);
                                        const float f1 = static_cast<float>((p >> 4) & 0xFu);
                                        const float d0 = ((p & (1u << 8)) ? -0.125f : 0.125f) * f0;
                                        const float d1 = ((p & (1u << 9)) ? -0.125f : 0.125f) * f0;
                                        const float d2 = ((p & (1u << 10)) ? -0.125f : 0.125f) * f1;
                                        const float d3 = ((p & (1u << 11)) ? -0.125f : 0.125f) * f1;
                                        return d0 * x.x + d1 * x.y + d2 * x.z + d3 * x.w;
                                    };
                                    acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + unpack_dlt(q1m.x, xs0));
                                    acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + unpack_dlt(q1m.x, xs1));
                                    acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + unpack_dlt(q1m.y, xs0));
                                    acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + unpack_dlt(q1m.y, xs1));
                                } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                    const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                    acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                    acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                    acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                    acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
                                } else {
                                    acc[nn][0] += sx0 * sc.x * static_cast<float>(d0);
                                    acc[nn][1] += sx1 * sc.x * static_cast<float>(d1);
                                    acc[nn][2] += sx0 * sc.z * static_cast<float>(d2);
                                    acc[nn][3] += sx1 * sc.z * static_cast<float>(d3);
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
                iq_bar_arrive(&s_bar_cons[st]);
            }

            if (tile < n_tiles) {
                const int row0 = tile * 16 + r_m;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int nn = 0; nn < CTA_NT; ++nn) {
                    const int tok0 = mb_tok_base + nn * 8 + tok_c;
                    const int tok1 = tok0 + 1;
                    if (tok0 < M) {
                        if (row0 < rows) Y[static_cast<size_t>(tok0) * y_stride + row0] = __float2half(acc[nn][0]);
                        if (row1 < rows) Y[static_cast<size_t>(tok0) * y_stride + row1] = __float2half(acc[nn][2]);
                    }
                    if (tok1 < M) {
                        if (row0 < rows) Y[static_cast<size_t>(tok1) * y_stride + row0] = __float2half(acc[nn][1]);
                        if (row1 < rows) Y[static_cast<size_t>(tok1) * y_stride + row1] = __float2half(acc[nn][3]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Typed Dispatch Helpers
// ============================================================================
template <int KIND>
static void dispatch_iq_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_tiles = (rows + 15) >> 4;
    const int n_cta2  = (n_tiles + 1) >> 1;
    const int n_cta8  = (n_tiles + 7) >> 3;
    constexpr bool IS_FULL_K32 = (KIND != IQ_KIND_Q8_0 && KIND != IQ_KIND_Q4K && KIND != IQ_KIND_IQ4_XS);
    constexpr bool IS_SIMPLE_FULL = (KIND == IQ_KIND_IQ3_S || KIND == IQ_KIND_IQ3_XXS ||
                                     KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_Q2_0);
    constexpr int M1_MIN_BLK   = (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) ? 2 : 4;
    constexpr bool USE_HYBRID_M8  = (KIND == IQ_KIND_IQ2_S || KIND == IQ_KIND_Q2_0 || KIND == IQ_KIND_Q2K);
    const bool wide_mat = (n_tiles >= 656); // gate/up (19968) & lm_head saturate 82 SMs at 8 tiles/CTA; q/g/wo/dn/k/v need split-K!
    if (M == 1) {
        if constexpr (IS_FULL_K32) {
            gemv_iq_full_k32_kernel<KIND, 1, M1_MIN_BLK><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            gemv_iq_m1_kernel<KIND><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad);
        }
    } else if (M <= 8) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            q4k_fast_warpsplit_kernel<1><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if constexpr (USE_HYBRID_M8) {
            iq_hybrid_mma_kernel<KIND, 1><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            k_iq_warpsplit_kernel<KIND, 1><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else if (M <= 16) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            q4k_fast_warpsplit_kernel<2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                static bool s_carve16 = false;
                if (!s_carve16) {
                    cudaFuncSetAttribute(iq_1wt_ldg_mma_kernel<KIND, 2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_carve16 = true;
                }
                iq_1wt_ldg_mma_kernel<KIND, 2, 2><<<n_cta8, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            } else {
                k_iq_warpsplit_kernel<KIND, 2><<<n_cta2, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            }
        } else {
            k_iq_warpsplit_kernel<KIND, 2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else if (M <= 24) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            q4k_fast_warpsplit_kernel<3><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                static bool s_carve24 = false;
                if (!s_carve24) {
                    cudaFuncSetAttribute(iq_1wt_ldg_mma_kernel<KIND, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_carve24 = true;
                }
                iq_1wt_ldg_mma_kernel<KIND, 3, 2><<<n_cta8, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            } else {
                static bool s_c24ws = false;
                if (!s_c24ws) {
                    cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_c24ws = true;
                }
                iq_4ws_full_mma_kernel<KIND, 3, false><<<n_cta2, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            }
        } else if constexpr (IS_FULL_K32) {
            static bool s_c24ws = false;
            if (!s_c24ws) {
                cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_c24ws = true;
            }
            iq_4ws_full_mma_kernel<KIND, 3, false><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            k_iq_warpsplit_kernel<KIND, 3><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else if (M <= 32) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            q4k_fast_warpsplit_kernel<4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                static bool s_carve32 = false;
                if (!s_carve32) {
                    cudaFuncSetAttribute(iq_1wt_ldg_mma_kernel<KIND, 4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_carve32 = true;
                }
                iq_1wt_ldg_mma_kernel<KIND, 4, 2><<<n_cta8, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            } else {
                static bool s_c32ws = false;
                if (!s_c32ws) {
                    cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_c32ws = true;
                }
                iq_4ws_full_mma_kernel<KIND, 4, false><<<n_cta2, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            }
        } else if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) {
            if (wide_mat) {
                const int total_nt   = (m_pad + 7) >> 3;
                const int row_blocks = (n_tiles + 7) >> 3;
                const int m_blocks   = (total_nt + 3) >> 2;
                const int n_units    = row_blocks * m_blocks;
                const int n_ctas     = (n_units < 164) ? n_units : 164;
                if (n_ctas > 0) {
                    static bool s_cf32 = false;
                    if (!s_cf32) {
                        cudaFuncSetAttribute(iq_chunk_full_mma_kernel<KIND, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        s_cf32 = true;
                    }
                    iq_chunk_full_mma_kernel<KIND, 4><<<n_ctas, 288, 0, stream>>>(
                        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
                }
            } else {
                static bool s_c32ws = false;
                if (!s_c32ws) {
                    cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_c32ws = true;
                }
                iq_4ws_full_mma_kernel<KIND, 4, false><<<n_cta2, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            }
        } else if constexpr (IS_FULL_K32) {
            static bool s_c32ws = false;
            if (!s_c32ws) {
                cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_c32ws = true;
            }
            iq_4ws_full_mma_kernel<KIND, 4, false><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            k_iq_warpsplit_kernel<KIND, 4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else if (M <= 64) {
        if constexpr (IS_FULL_K32) {
            if (!wide_mat) {
                static bool s_c64sm = false;
                if (!s_c64sm) {
                    cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_c64sm = true;
                }
                iq_4ws_full_mma_kernel<KIND, 4, true><<<n_cta2 * 2, 256, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
                return;
            }
            const int total_nt   = (m_pad + 7) >> 3;
            const int row_blocks = (n_tiles + 7) >> 3;
            const int m_blocks   = (total_nt + 7) >> 3;
            const int n_units    = row_blocks * m_blocks;
            const int n_ctas     = (n_units < 164) ? n_units : 164;
            if (n_ctas > 0) {
                static bool s_cf64 = false;
                if (!s_cf64) {
                    cudaFuncSetAttribute(iq_chunk_full_mma_kernel<KIND, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_cf64 = true;
                }
                iq_chunk_full_mma_kernel<KIND, 8><<<n_ctas, 288, 0, stream>>>(
                    W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
            }
            return;
        }
        const int total_nt   = (m_pad + 7) >> 3;
        const int row_blocks = (n_tiles + 7) >> 3;
        const int m_blocks   = (total_nt + 7) >> 3;
        const int n_units    = row_blocks * m_blocks;
        const int n_ctas     = (n_units < 164) ? n_units : 164;
        if (n_ctas > 0) {
            k_iq_chunk_kernel<KIND, 8><<<n_ctas, 288, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else {
        const int total_nt   = (m_pad + 7) >> 3;
        const int row_blocks = (n_tiles + 7) >> 3;
        const int m_blocks   = (total_nt + 3) >> 2;
        const int n_units    = row_blocks * m_blocks;
        const int n_ctas     = (n_units < 164) ? n_units : 164;
        if (n_ctas > 0) {
            k_iq_chunk_kernel<KIND, 4><<<n_ctas, 288, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    }
}

template <int TN>
__global__ void __launch_bounds__(256, 2)
gemv_q8_kv_pair_mma_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    int kv_rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    __half* __restrict__ Yk,
    __half* __restrict__ Yv,
    int y_stride, int M, int m_pad
) {
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int pair_blocks  = n_tiles_each * 2;
    const int mb           = blockIdx.x / pair_blocks;
    const int rem_b        = blockIdx.x - mb * pair_blocks;
    const int is_v         = (rem_b >= n_tiles_each) ? 1 : 0;
    const int tile         = is_v ? (rem_b - n_tiles_each) : rem_b;
    const uint8_t* W       = is_v ? Wv : Wk;
    __half* Y              = is_v ? Yv : Yk;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int nt_base  = mb * TN;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab   = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs       = reinterpret_cast<const uint2*>(slab);
        const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(slab + 4096);
        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint2 q0 = __ldg(&qs[(k32 * 2 + 0) * 32 + lane]);
            const uint2 q1 = __ldg(&qs[(k32 * 2 + 1) * 32 + lane]);
            float s0_r, s0_hi;
            half2_to_floats(__ldg(&d_ptr[k32 * 8 + r]), s0_r, s0_hi);
            const int g32 = g * 8 + k32;
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                const int g_nt = nt_base + nt;
                if (g_nt < total_nt) {
                    const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + g_nt) * 32 + lane]);
                    const int t0 = g_nt * 8 + 2 * c;
                    const int t1 = t0 + 1;
                    const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                    const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, q0.x, q0.y, q1.x, q1.y, xv.x, xv.y);
                    acc[nt][0] += sx0 * s0_r  * static_cast<float>(d0);
                    acc[nt][1] += sx1 * s0_r  * static_cast<float>(d1);
                    acc[nt][2] += sx0 * s0_hi * static_cast<float>(d2);
                    acc[nt][3] += sx1 * s0_hi * static_cast<float>(d3);
                }
            }
        }
    }

    __shared__ float s_red[8][16][TN * 8];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        const int t0 = nt * 8 + 2 * c;
        s_red[wid][r][t0]         = acc[nt][0];
        s_red[wid][r][t0 + 1]     = acc[nt][1];
        s_red[wid][r + 8][t0]     = acc[nt][2];
        s_red[wid][r + 8][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int nm = TN * 8;
    for (int idx = tid; idx < 16 * nm; idx += 256) {
        const int ri    = idx / nm;
        const int tok_l = idx - ri * nm;
        const int tok   = nt_base * 8 + tok_l;
        const int row   = tile * 16 + ri;
        if (tok < M && row < kv_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][tok_l];
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
        }
    }
}

// ============================================================================
// Extern "C" Entry Points
// ============================================================================
extern "C" {

void glimmer_iq_embd_rmsnorm(
    const void* bf16_embd_uva,
    const int32_t* tokens,
    const void* vis_embds,
    const float* layer0_attn_norm,
    void* residual_out,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, float eps, cudaStream_t stream
) {
    if (M <= 0) return;
    embd_lookup_bf16_host_rmsnorm_kernel<<<M, 416, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(bf16_embd_uva),
        tokens,
        reinterpret_cast<const __half*>(vis_embds),
        layer0_attn_norm,
        reinterpret_cast<__half*>(residual_out),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad, eps
    );
}

void glimmer_iq_post_norm_add(
    const void* delta,
    const float* post_w,
    const float* next_pre_w,
    void* residual,
    void* tap_dst,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, cudaStream_t stream
) {
    if (M <= 0) return;
    post_norm_add_rmsnorm_to_iq8_kernel<<<M, 416, 0, stream>>>(
        reinterpret_cast<const __half*>(delta),
        post_w,
        next_pre_w,
        reinterpret_cast<__half*>(residual),
        reinterpret_cast<__half*>(tap_dst),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad, post_eps, pre_eps, tap_t0
    );
}

void glimmer_iq_attn_gate(
    const void* attn_out,
    const void* qkvg,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    attn_gate_to_iq8_kernel<<<dim3(GL_Q_DIM / 256, M), 32, 0, stream>>>(
        reinterpret_cast<const __half*>(attn_out),
        reinterpret_cast<const __half*>(qkvg),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad
    );
}

void glimmer_iq_swiglu(
    const void* gu,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    swiglu_to_iq8_kernel<<<dim3(GL_N_FF / 256, M), 32, 0, stream>>>(
        reinterpret_cast<const __half*>(gu),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad
    );
}

void glimmer_iq_rmsnorm_only(
    const void* x,
    const float* weight,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int cols, int m_pad, float eps, cudaStream_t stream
) {
    if (M <= 0) return;
    const size_t smem = static_cast<size_t>(cols) * sizeof(float);
    rmsnorm_to_iq8_kernel<<<M, 256, smem, stream>>>(
        reinterpret_cast<const __half*>(x),
        weight,
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, cols, m_pad, eps
    );
}

void glimmer_iq_quant_half(
    const void* x,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int cols, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    quant_half_to_iq8_kernel<<<dim3(cols >> 8, M), 32, 0, stream>>>(
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, cols, m_pad
    );
}

void glimmer_iq_q8_kv_pair_mma(
    const void* data_k,
    const void* data_v,
    int kv_rows, int cols,
    const void* xq, const float* sx32,
    void* Yk, void* Yv,
    int y_stride, int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0 || kv_rows <= 0 || cols <= 0) return;
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int pair_blocks  = n_tiles_each * 2;
    const int total_nt     = (m_pad + 7) >> 3;
    const uint8_t* Wk = reinterpret_cast<const uint8_t*>(data_k);
    const uint8_t* Wv = reinterpret_cast<const uint8_t*>(data_v);
    const uint2*   xq_u = reinterpret_cast<const uint2*>(xq);
    __half*        Ykh = reinterpret_cast<__half*>(Yk);
    __half*        Yvh = reinterpret_cast<__half*>(Yv);
    if (M <= 8) {
        gemv_q8_kv_pair_mma_kernel<1><<<pair_blocks, 256, 0, stream>>>(
            Wk, Wv, kv_rows, cols, xq_u, sx32, Ykh, Yvh, y_stride, M, m_pad);
    } else if (M <= 16) {
        gemv_q8_kv_pair_mma_kernel<2><<<pair_blocks, 256, 0, stream>>>(
            Wk, Wv, kv_rows, cols, xq_u, sx32, Ykh, Yvh, y_stride, M, m_pad);
    } else {
        const int n_mb = (total_nt + 3) >> 2;
        gemv_q8_kv_pair_mma_kernel<4><<<pair_blocks * n_mb, 256, 0, stream>>>(
            Wk, Wv, kv_rows, cols, xq_u, sx32, Ykh, Yvh, y_stride, M, m_pad);
    }
}

void glimmer_iq_q8_kv_pair_m1(
    const void* data_k,
    const void* data_v,
    int kv_rows, int cols,
    const void* xq, const float* sx32,
    void* Yk, void* Yv,
    int m_pad, cudaStream_t stream
) {
    if (kv_rows <= 0 || cols <= 0) return;
    const int n_tiles_each = (kv_rows + 15) >> 4;
    gemv_q8_kv_pair_m1_kernel<<<n_tiles_each * 2, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(data_k),
        reinterpret_cast<const uint8_t*>(data_v),
        kv_rows, cols,
        reinterpret_cast<const uint2*>(xq),
        sx32,
        reinterpret_cast<__half*>(Yk),
        reinterpret_cast<__half*>(Yv),
        m_pad
    );
}

void glimmer_iq_matmul(
    const void* data,
    int rows, int cols, int kind,
    const void* xq, const float* sx32, const void* xsum16,
    void* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0 || rows <= 0 || cols <= 0) return;
    const uint8_t* W    = reinterpret_cast<const uint8_t*>(data);
    const uint2*   xq_u = reinterpret_cast<const uint2*>(xq);
    const short4*  xs_p = reinterpret_cast<const short4*>(xsum16);
    __half*        Y_h  = reinterpret_cast<__half*>(Y);

    switch (kind) {
        case IQ_KIND_Q8_0:    dispatch_iq_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2_0:    dispatch_iq_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q4K:     dispatch_iq_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ4_XS:  dispatch_iq_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XXS: dispatch_iq_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_XXS: dispatch_iq_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_S:   dispatch_iq_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_S:   dispatch_iq_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2K:     dispatch_iq_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q3K:     dispatch_iq_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XS:  dispatch_iq_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_S:   dispatch_iq_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_M:   dispatch_iq_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        default: break;
    }
}

} // extern "C"

// ============================================================================
// WHT-256 IQ Dequant -> W_i8[rows, cols] + w_scale[rows] (Single-Pass SMEM)
//   Reused by glimmer_w8a8_iq_matmul for 284-TOPS INT8 Tensor Core prefill (M >= 128).
// ============================================================================
__device__ __forceinline__ int8_t iq_clamp_s8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ void iq_fwht256_warp(float v[8], int lane) {
    constexpr uint32_t kWhtSignsIq[8] = {
        0x59bf832bu, 0xd2bdb308u, 0x6525a969u, 0xa2fdd3fcu,
        0xdedfdf38u, 0xffb8d123u, 0x3dee1c54u, 0x6b38fbd8u
    };
    const uint32_t mask = kWhtSignsIq[lane >> 2];
    const int bit0 = (lane & 3) * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((mask >> (bit0 + e)) & 1u) v[e] = -v[e];
    }
    #pragma unroll
    for (int e = 0; e < 8; e += 2) {
        float a = v[e], b = v[e + 1];
        v[e] = a + b; v[e + 1] = a - b;
    }
    #pragma unroll
    for (int e = 0; e < 8; e += 4) {
        float a0 = v[e], b0 = v[e + 2], a1 = v[e + 1], b1 = v[e + 3];
        v[e] = a0 + b0; v[e + 2] = a0 - b0;
        v[e + 1] = a1 + b1; v[e + 3] = a1 - b1;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float a = v[e], b = v[e + 4];
        v[e] = a + b; v[e + 4] = a - b;
    }
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool upper = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float p = iq_shfl_xor_f32_fast(v[e], m);
            v[e] = upper ? (p - v[e]) : (v[e] + p);
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= 0.0625f;
}

template <int KIND>
__global__ void __launch_bounds__(256, 3)
iq_dequant_wht256_to_i8_kernel(
    const uint8_t* __restrict__ W,
    int8_t* __restrict__ W_i8,
    float* __restrict__ w_scale,
    int rows, int cols
) {
    extern __shared__ uint8_t dyn_smem[];
    __half* const s_row0 = reinterpret_cast<__half*>(dyn_smem);
    __half* const s_row1 = s_row0 + cols;
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 :
        (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) ? 16384 : 0;
    // Keep IQ1_* tables on __ldg() when K > 10000 so total dynamic SMEM stays <= 99 KiB.
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0 && TBL_BYTES <= 8192);
    uint8_t* const s_grid = reinterpret_cast<uint8_t*>(s_row1 + cols);

    const int pair_idx = blockIdx.x;
    const int tile     = pair_idx >> 3;
    const int r        = pair_idx & 7;
    const int row0     = tile * 16 + r;
    const int row1     = row0 + 8;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int k32      = lane >> 2;
    const int c        = lane & 3;
    const int q_lane   = (r << 2) | c;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);

    if constexpr (USE_SMEM_TBL) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += 256) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }

    constexpr bool SPLIT_SCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                                  KIND == IQ_KIND_IQ1_M);

    // Pass A: single global read of IQ slabs -> exact decoded halfs in s_row0/s_row1
    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        const IqDecodedK32<KIND> dec =
            decode_k32_codes<KIND, USE_SMEM_TBL>(slab, k32, q_lane, r, c, s_grid);

        const float sr0 = dec.s0_r;
        const float sr1 = SPLIT_SCALE ? dec.s1_r : dec.s0_r;
        const float sh0 = dec.s0_hi;
        const float sh1 = SPLIT_SCALE ? dec.s1_hi : dec.s0_hi;

        const float mr0 = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K) ? dec.m0_r
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s0_r * ((c < 2) ? dec.dlt0_r : dec.dlt1_r))
                        : 0.0f;
        const float mr1 = (KIND == IQ_KIND_Q4K) ? dec.m0_r
                        : (KIND == IQ_KIND_Q2K) ? dec.m1_r
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s1_r * ((c < 2) ? dec.dlt2_r : dec.dlt3_r))
                        : 0.0f;
        const float mh0 = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K) ? dec.m0_hi
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s0_hi * ((c < 2) ? dec.dlt0_hi : dec.dlt1_hi))
                        : 0.0f;
        const float mh1 = (KIND == IQ_KIND_Q4K) ? dec.m0_hi
                        : (KIND == IQ_KIND_Q2K) ? dec.m1_hi
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s1_hi * ((c < 2) ? dec.dlt2_hi : dec.dlt3_hi))
                        : 0.0f;

        const int base0 = g * 256 + k32 * 32 + c * 4;
        const int base1 = base0 + 16;
        auto pack_h4 = [](uint32_t u, float s, float m) -> uint2 {
            float f0 = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), s, m);
            float f1 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), s, m);
            float f2 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), s, m);
            float f3 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), s, m);
            half2 h0 = __floats2half2_rn(f0, f1);
            half2 h1 = __floats2half2_rn(f2, f3);
            return make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        };
        if (row0 < rows) {
            *reinterpret_cast<uint2*>(s_row0 + base0) = pack_h4(dec.a0, sr0, mr0);
            *reinterpret_cast<uint2*>(s_row0 + base1) = pack_h4(dec.a2, sr1, mr1);
        }
        if (row1 < rows) {
            *reinterpret_cast<uint2*>(s_row1 + base0) = pack_h4(dec.a1, sh0, mh0);
            *reinterpret_cast<uint2*>(s_row1 + base1) = pack_h4(dec.a3, sh1, mh1);
        }
    }
    __syncthreads();

    // Pass B: in-place WHT-256 on s_row0/s_row1 + per-row amax
    float am0 = 0.0f, am1 = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const int off = g * 256 + lane * 8;
        if (row0 < rows) {
            const uint4 u = *reinterpret_cast<const uint4*>(s_row0 + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            iq_fwht256_warp(v, lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am0 = fmaxf(am0, fabsf(v[e]));
            half2 h0 = __floats2half2_rn(v[0], v[1]);
            half2 h1 = __floats2half2_rn(v[2], v[3]);
            half2 h2 = __floats2half2_rn(v[4], v[5]);
            half2 h3 = __floats2half2_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(s_row0 + off) = make_uint4(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        }
        if (row1 < rows) {
            const uint4 u = *reinterpret_cast<const uint4*>(s_row1 + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            iq_fwht256_warp(v, lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am1 = fmaxf(am1, fabsf(v[e]));
            half2 h0 = __floats2half2_rn(v[0], v[1]);
            half2 h1 = __floats2half2_rn(v[2], v[3]);
            half2 h2 = __floats2half2_rn(v[4], v[5]);
            half2 h3 = __floats2half2_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(s_row1 + off) = make_uint4(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        }
    }

    __shared__ float s_max0[8], s_max1[8];
    am0 = warp_reduce_max(am0);
    am1 = warp_reduce_max(am1);
    if (lane == 0) {
        s_max0[wid] = am0;
        s_max1[wid] = am1;
    }
    __syncthreads();
    if (tid == 0) {
        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m0 = fmaxf(m0, s_max0[w]);
            m1 = fmaxf(m1, s_max1[w]);
        }
        s_max0[0] = m0;
        s_max1[0] = m1;
        if (row0 < rows) w_scale[row0] = (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
        if (row1 < rows) w_scale[row1] = (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
    }
    __syncthreads();

    // Pass C: streaming uint2 stores to W_i8 (bypass L2 pollute so IQ slabs stay hot!)
    const float inv0 = (s_max0[0] > 0.0f) ? (127.0f / s_max0[0]) : 0.0f;
    const float inv1 = (s_max1[0] > 0.0f) ? (127.0f / s_max1[0]) : 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const int off = g * 256 + lane * 8;
        auto write_row = [&](const __half* src, int row, float inv) {
            const uint4 u = *reinterpret_cast<const uint4*>(src + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            uint32_t p0 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.x * inv)))))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.y * inv)))) << 8)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.x * inv)))) << 16)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.y * inv)))) << 24);
            uint32_t p1 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.x * inv)))))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.y * inv)))) << 8)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.x * inv)))) << 16)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.y * inv)))) << 24);
            __stcs(reinterpret_cast<uint2*>(W_i8 + static_cast<size_t>(row) * cols + off), make_uint2(p0, p1));
        };
        if (row0 < rows) write_row(s_row0, row0, inv0);
        if (row1 < rows) write_row(s_row1, row1, inv1);
    }
}

__device__ __forceinline__ void iq_transpose_c4_to_contig8(
    uint32_t lo, uint32_t hi, int c, uint32_t& o0, uint32_t& o1
) {
    const bool is_hi  = (c & 2) != 0;
    const bool is_odd = (c & 1) != 0;
    const uint32_t r1 = __shfl_xor_sync(0xffffffffu, is_hi ? lo : hi, 2);
    const uint32_t m1 = is_hi ? hi : lo;
    const uint32_t x  = is_hi ? r1 : m1;
    const uint32_t y  = is_hi ? m1 : r1;
    const uint32_t r2 = __shfl_xor_sync(0xffffffffu, is_odd ? x : y, 1);
    o0 = is_odd ? r2 : x;
    o1 = is_odd ? y : r2;
}

__device__ __forceinline__ void iq_fwht256_to_h2(float v[8], int lane, half2 h[4]) {
    constexpr uint32_t kWhtSignsIq[8] = {
        0x59bf832bu, 0xd2bdb308u, 0x6525a969u, 0xa2fdd3fcu,
        0xdedfdf38u, 0xffb8d123u, 0x3dee1c54u, 0x6b38fbd8u
    };
    const uint32_t mask = kWhtSignsIq[lane >> 2];
    const int bit0 = (lane & 3) * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((mask >> (bit0 + e)) & 1u) v[e] = -v[e];
    }
    #pragma unroll
    for (int e = 0; e < 8; e += 2) {
        float a = v[e], b = v[e + 1];
        v[e] = a + b; v[e + 1] = a - b;
    }
    #pragma unroll
    for (int e = 0; e < 8; e += 4) {
        float a0 = v[e], b0 = v[e + 2], a1 = v[e + 1], b1 = v[e + 3];
        v[e] = a0 + b0; v[e + 2] = a0 - b0;
        v[e + 1] = a1 + b1; v[e + 3] = a1 - b1;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float a = v[e], b = v[e + 4];
        v[e] = a + b; v[e + 4] = a - b;
    }
    h[0] = __floats2half2_rn(v[0], v[1]);
    h[1] = __floats2half2_rn(v[2], v[3]);
    h[2] = __floats2half2_rn(v[4], v[5]);
    h[3] = __floats2half2_rn(v[6], v[7]);
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool upper = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t raw  = *reinterpret_cast<uint32_t*>(&h[e]);
            uint32_t praw = __shfl_xor_sync(0xffffffffu, raw, m);
            half2 p = *reinterpret_cast<half2*>(&praw);
            h[e] = upper ? __hsub2(p, h[e]) : __hadd2(h[e], p);
        }
    }
    const half2 sc = __float2half2_rn(0.0625f);
    #pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc);
}

// Single-pass register-resident half2 WHT-256 dequant (zero s_row0/s_row1 SMEM!).
// 13 warps x 2 groups covers cols <= 6656 (exact 2 groups/warp, 3 CTAs/SM).
// 26 warps x 3 groups covers cols <= 19968 (exact 3 groups/warp at ffn_down).
template <int KIND, int N_WARPS, int MAX_IT, int MIN_BLK>
__global__ void __launch_bounds__(N_WARPS * 32, MIN_BLK)
iq_dequant_wht256_h2_reg_kernel(
    const uint8_t* __restrict__ W,
    int8_t* __restrict__ W_i8,
    float* __restrict__ w_scale,
    int rows, int cols
) {
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, N_WARPS * 32);
    }

    const int pair_idx = blockIdx.x;
    const int tile     = pair_idx >> 3;
    const int r        = pair_idx & 7;
    const int row0     = tile * 16 + r;
    const int row1     = row0 + 8;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int k32      = lane >> 2;
    const int c        = lane & 3;
    const int q_lane   = (r << 2) | c;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    constexpr bool SPLIT_SCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                                  KIND == IQ_KIND_IQ1_M);

    half2 h0[MAX_IT][4], h1[MAX_IT][4];
    half2 am0 = __float2half2_rn(0.0f), am1 = __float2half2_rn(0.0f);

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int g = wid + it * N_WARPS;
        if (g < n_groups) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            const IqDecodedK32<KIND> dec =
                decode_k32_codes<KIND, DO_SMEM>(slab, k32, q_lane, r, c, s_grid);

            uint32_t a0, a1, b0, b1;
            iq_transpose_c4_to_contig8(dec.a0, dec.a2, c, a0, a1);
            iq_transpose_c4_to_contig8(dec.a1, dec.a3, c, b0, b1);

            const bool hi_half = (c >= 2);
            const float sr = (SPLIT_SCALE && hi_half) ? dec.s1_r : dec.s0_r;
            const float sh = (SPLIT_SCALE && hi_half) ? dec.s1_hi : dec.s0_hi;
            const float mr = (KIND == IQ_KIND_Q4K) ? dec.m0_r
                           : (KIND == IQ_KIND_Q2K) ? (hi_half ? dec.m1_r : dec.m0_r)
                           : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                           : (KIND == IQ_KIND_IQ1_M) ? (sr * (c == 0 ? dec.dlt0_r : c == 1 ? dec.dlt1_r : c == 2 ? dec.dlt2_r : dec.dlt3_r))
                           : 0.0f;
            const float mh = (KIND == IQ_KIND_Q4K) ? dec.m0_hi
                           : (KIND == IQ_KIND_Q2K) ? (hi_half ? dec.m1_hi : dec.m0_hi)
                           : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                           : (KIND == IQ_KIND_IQ1_M) ? (sh * (c == 0 ? dec.dlt0_hi : c == 1 ? dec.dlt1_hi : c == 2 ? dec.dlt2_hi : dec.dlt3_hi))
                           : 0.0f;

            float v0[8], v1[8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                v0[e]     = fmaf(static_cast<float>(static_cast<int8_t>((a0 >> (e * 8)) & 0xFFu)), sr, mr);
                v0[e + 4] = fmaf(static_cast<float>(static_cast<int8_t>((a1 >> (e * 8)) & 0xFFu)), sr, mr);
                v1[e]     = fmaf(static_cast<float>(static_cast<int8_t>((b0 >> (e * 8)) & 0xFFu)), sh, mh);
                v1[e + 4] = fmaf(static_cast<float>(static_cast<int8_t>((b1 >> (e * 8)) & 0xFFu)), sh, mh);
            }
            iq_fwht256_to_h2(v0, lane, h0[it]);
            iq_fwht256_to_h2(v1, lane, h1[it]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                am0 = __hmax2(am0, __habs2(h0[it][e]));
                am1 = __hmax2(am1, __habs2(h1[it][e]));
            }
        }
    }

    float fm0 = warp_reduce_max(fmaxf(__low2float(am0), __high2float(am0)));
    float fm1 = warp_reduce_max(fmaxf(__low2float(am1), __high2float(am1)));
    __shared__ float s_max0[N_WARPS], s_max1[N_WARPS];
    if (lane == 0) { s_max0[wid] = fm0; s_max1[wid] = fm1; }
    __syncthreads();
    if (tid == 0) {
        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            m0 = fmaxf(m0, s_max0[w]);
            m1 = fmaxf(m1, s_max1[w]);
        }
        s_max0[0] = m0; s_max1[0] = m1;
        if (row0 < rows) w_scale[row0] = (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
        if (row1 < rows) w_scale[row1] = (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
    }
    __syncthreads();

    const float inv0 = (s_max0[0] > 0.0f) ? (127.0f / s_max0[0]) : 0.0f;
    const float inv1 = (s_max1[0] > 0.0f) ? (127.0f / s_max1[0]) : 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int g = wid + it * N_WARPS;
        if (g < n_groups) {
            const int off = g * 256 + lane * 8;
            auto wr_row = [&](const half2 h[4], int row, float inv) {
                float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
                float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
                uint32_t p0 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.x * inv)))))
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.y * inv)))) << 8)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.x * inv)))) << 16)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.y * inv)))) << 24);
                uint32_t p1 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.x * inv)))))
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.y * inv)))) << 8)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.x * inv)))) << 16)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.y * inv)))) << 24);
                __stcs(reinterpret_cast<uint2*>(W_i8 + static_cast<size_t>(row) * cols + off), make_uint2(p0, p1));
            };
            if (row0 < rows) wr_row(h0[it], row0, inv0);
            if (row1 < rows) wr_row(h1[it], row1, inv1);
        }
    }
}

template <int KIND>
static void launch_iq_dequant_wht256_kind(
    const uint8_t* W, int8_t* W_i8, float* w_scale, int rows, int cols, cudaStream_t stream
) {
    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    if (n_groups <= 26) {
        iq_dequant_wht256_h2_reg_kernel<KIND, 13, 2, 3><<<n_tiles * 8, 13 * 32, 0, stream>>>(
            W, W_i8, w_scale, rows, cols);
        return;
    }
    if (n_groups <= 78) {
        iq_dequant_wht256_h2_reg_kernel<KIND, 26, 3, 1><<<n_tiles * 8, 26 * 32, 0, stream>>>(
            W, W_i8, w_scale, rows, cols);
        return;
    }
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 : 0;
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0 && TBL_BYTES <= 8192);
    const size_t smem = static_cast<size_t>(2 * cols) * sizeof(__half) + (USE_SMEM_TBL ? TBL_BYTES : 0);
    static size_t s_max_smem = 0;
    if (smem > s_max_smem) {
        cudaFuncSetAttribute(
            iq_dequant_wht256_to_i8_kernel<KIND>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        if (smem > s_max_smem) s_max_smem = smem;
    }
    iq_dequant_wht256_to_i8_kernel<KIND><<<n_tiles * 8, 256, smem, stream>>>(W, W_i8, w_scale, rows, cols);
}

extern "C" void glimmer_iq_dequant_wht256_to_i8(
    const void* data, int rows, int cols, int kind,
    void* W_i8, float* w_scale, cudaStream_t stream
) {
    const uint8_t* W = reinterpret_cast<const uint8_t*>(data);
    int8_t* O = reinterpret_cast<int8_t*>(W_i8);
    switch (kind) {
        case IQ_KIND_Q8_0:    launch_iq_dequant_wht256_kind<IQ_KIND_Q8_0>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q2_0:    launch_iq_dequant_wht256_kind<IQ_KIND_Q2_0>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q4K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q4K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ4_XS:  launch_iq_dequant_wht256_kind<IQ_KIND_IQ4_XS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_XXS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ3_XXS: launch_iq_dequant_wht256_kind<IQ_KIND_IQ3_XXS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ3_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ3_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ1_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ1_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q2K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q2K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q3K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q3K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_XS:  launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_XS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ1_M:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ1_M>(W, O, w_scale, rows, cols, stream); break;
        default: break;
    }
}
