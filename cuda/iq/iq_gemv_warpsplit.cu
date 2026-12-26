#include "common.cuh"

// Warpsplit GEMV kernels (moved verbatim from cuda/glimmer_iq.cu) and
// their non-templated launch_* wrappers (see cuda/iq/common.cuh).
// (gemv_iq_kernel removed: zero call sites.)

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

// Internal launch_* wrappers (non-templated; see cuda/iq/common.cuh)
// ============================================================================

template <int TN>
static void launch_q4k_fast_warpsplit_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_cta2 = (((rows + 15) >> 4) + 1) >> 1;
    q4k_fast_warpsplit_kernel<TN><<<n_cta2, 256, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
}

void launch_q4k_fast_warpsplit(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int tn, cudaStream_t stream) {
    switch (tn) {
        case 1: launch_q4k_fast_warpsplit_typed<1>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case 2: launch_q4k_fast_warpsplit_typed<2>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case 3: launch_q4k_fast_warpsplit_typed<3>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        case 4: launch_q4k_fast_warpsplit_typed<4>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, stream); break;
        default: break;
    }
}
template <int KIND>
static void launch_k_iq_warpsplit_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int tn, cudaStream_t stream
) {
    const int n_cta2 = (((rows + 15) >> 4) + 1) >> 1;
    switch (tn) {
        case 1: k_iq_warpsplit_kernel<KIND, 1><<<n_cta2, 256, 0, stream>>>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad); break;
        case 2: k_iq_warpsplit_kernel<KIND, 2><<<n_cta2, 256, 0, stream>>>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad); break;
        case 3: k_iq_warpsplit_kernel<KIND, 3><<<n_cta2, 256, 0, stream>>>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad); break;
        case 4: k_iq_warpsplit_kernel<KIND, 4><<<n_cta2, 256, 0, stream>>>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad); break;
        default: break;
    }
}

void launch_k_iq_warpsplit(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0: launch_k_iq_warpsplit_typed<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_Q2_0: launch_k_iq_warpsplit_typed<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_Q4K: launch_k_iq_warpsplit_typed<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ4_XS: launch_k_iq_warpsplit_typed<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ2_XXS: launch_k_iq_warpsplit_typed<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ3_XXS: launch_k_iq_warpsplit_typed<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ3_S: launch_k_iq_warpsplit_typed<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ1_S: launch_k_iq_warpsplit_typed<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_Q2K: launch_k_iq_warpsplit_typed<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_Q3K: launch_k_iq_warpsplit_typed<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ2_XS: launch_k_iq_warpsplit_typed<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ2_S: launch_k_iq_warpsplit_typed<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        case IQ_KIND_IQ1_M: launch_k_iq_warpsplit_typed<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, stream); break;
        default: break;
    }
}
