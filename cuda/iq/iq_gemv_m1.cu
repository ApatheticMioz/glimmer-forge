#include "common.cuh"
#include <cassert>

// M==1 / M<=4 GEMV kernels (moved verbatim from cuda/glimmer_iq.cu) and
// their non-templated launch_* wrappers (see cuda/iq/common.cuh).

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
// Internal launch_* wrappers (non-templated; see cuda/iq/common.cuh)
// ============================================================================

template <int KIND>
static void launch_gemv_iq_full_k32_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_tiles = (rows + 15) >> 4;
    const int n_cta2 = (n_tiles + 1) >> 1;
    // TOK_MAX tracks M exactly (1..4): the kernel decodes each slab once
    // and reuses it across all tokens, bounds-checking t < M for the
    // padded slots. Dispatch (iq_dispatch.cu) guarantees M <= 4 here.
    // MIN_BLOCKS is a per-kind constant (2 for Q3_K/IQ1_S/IQ1_M, else 4);
    // selecting it with if constexpr keeps the dead <KIND, 4, 4> IQ1_M
    // instantiation (8 B stack / 4 B spill stores) out of the binary.
    assert(M >= 1 && M <= 4);
    if constexpr (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) {
        if (M <= 1) {
            gemv_iq_full_k32_kernel<KIND, 1, 2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if (M <= 2) {
            gemv_iq_full_k32_kernel<KIND, 2, 2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if (M <= 3) {
            gemv_iq_full_k32_kernel<KIND, 3, 2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            gemv_iq_full_k32_kernel<KIND, 4, 2><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    } else {
        if (M <= 1) {
            gemv_iq_full_k32_kernel<KIND, 1, 4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if (M <= 2) {
            gemv_iq_full_k32_kernel<KIND, 2, 4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else if (M <= 3) {
            gemv_iq_full_k32_kernel<KIND, 3, 4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        } else {
            gemv_iq_full_k32_kernel<KIND, 4, 4><<<n_cta2, 256, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    }
}

void launch_gemv_iq_full_k32(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind,
    cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0:    launch_gemv_iq_full_k32_typed<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2_0:    launch_gemv_iq_full_k32_typed<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q4K:     launch_gemv_iq_full_k32_typed<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ4_XS:  launch_gemv_iq_full_k32_typed<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XXS: launch_gemv_iq_full_k32_typed<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_XXS: launch_gemv_iq_full_k32_typed<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_S:   launch_gemv_iq_full_k32_typed<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_S:   launch_gemv_iq_full_k32_typed<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2K:     launch_gemv_iq_full_k32_typed<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q3K:     launch_gemv_iq_full_k32_typed<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XS:  launch_gemv_iq_full_k32_typed<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_S:   launch_gemv_iq_full_k32_typed<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_M:   launch_gemv_iq_full_k32_typed<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        default: break;
    }
}

template <int KIND>
static void launch_gemv_iq_m1_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int m_pad, cudaStream_t stream
) {
    const int n_cta2 = (((rows + 15) >> 4) + 1) >> 1;
    gemv_iq_m1_kernel<KIND><<<n_cta2, 256, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad);
}

void launch_gemv_iq_m1(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int m_pad, int kind, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0:    launch_gemv_iq_m1_typed<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_Q2_0:    launch_gemv_iq_m1_typed<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_Q4K:     launch_gemv_iq_m1_typed<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ4_XS:  launch_gemv_iq_m1_typed<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ2_XXS: launch_gemv_iq_m1_typed<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ3_XXS: launch_gemv_iq_m1_typed<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ3_S:   launch_gemv_iq_m1_typed<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ1_S:   launch_gemv_iq_m1_typed<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_Q2K:     launch_gemv_iq_m1_typed<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_Q3K:     launch_gemv_iq_m1_typed<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ2_XS:  launch_gemv_iq_m1_typed<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ2_S:   launch_gemv_iq_m1_typed<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        case IQ_KIND_IQ1_M:   launch_gemv_iq_m1_typed<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, stream); break;
        default: break;
    }
}
