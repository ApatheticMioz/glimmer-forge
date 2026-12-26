#include "common.cuh"

// Legacy Q4G256_TC GEMV kernels (M=1 and M<=16) and their launch wrappers.

// ============================================================================
// 1. Q4G256_TC GEMV (M = 1) — Coalesced W[4][32] + Contiguous uint4 xq_m1 + dp4a + FP16 TC Zero-Fold
// ============================================================================
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
gemv_q4g256_dp4a_kernel(
    const uint4* __restrict__ W,
    const uint32_t* __restrict__ S,
    const uint4* __restrict__ Z,
    const uint4* __restrict__ xq_m1,
    const float* __restrict__ ratios,
    const float* __restrict__ scales,
    const uint2* __restrict__ sums,
    half* __restrict__ Y,
    int rows, int n_groups, int n_slabs, int gps, int m_pad
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= rows) return;

    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_s_base = (size_t)tile * n_groups * 8 + r;
    const size_t tile_z_base = (size_t)tile * n_slabs * 64 + lane;

    float total0 = 0.0f, total1 = 0.0f;

    uint4 next0 = W[tile_w_base + 0];
    uint4 next1 = W[tile_w_base + 32];
    uint4 next2 = W[tile_w_base + 64];
    uint4 next3 = W[tile_w_base + 96];

    for (int slab = 0; slab < n_slabs; ++slab) {
        float f0 = 0.0f, f1 = 0.0f;
        const int g_beg = slab * gps;
        const int g_end = g_beg + gps;

        for (int g = g_beg; g < g_end; ++g) {
            uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
            if (g + 1 < n_groups) {
                const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                next0 = W[nw + 0];
                next1 = W[nw + 32];
                next2 = W[nw + 64];
                next3 = W[nw + 96];
            }

            const uint4* xg = xq_m1 + (size_t)g * 16 + c * 4;
            const uint4 x0 = xg[0];
            const uint4 x1 = xg[1];
            const uint4 x2 = xg[2];
            const uint4 x3 = xg[3];

            int d0 = 0, d1 = 0;

            #define DP4A_WORD(w_val, x_val) do { \
                uint32_t a0 = ((w_val) << 4) & 0xF0F0F0F0u; \
                uint32_t a1 = (w_val) & 0xF0F0F0F0u; \
                d0 = __dp4a((int)a0, (int)(x_val), d0); \
                d1 = __dp4a((int)a1, (int)(x_val), d1); \
            } while (0)

            DP4A_WORD(q0.x, x0.x); DP4A_WORD(q0.y, x0.y); DP4A_WORD(q0.z, x0.z); DP4A_WORD(q0.w, x0.w);
            DP4A_WORD(q1.x, x1.x); DP4A_WORD(q1.y, x1.y); DP4A_WORD(q1.z, x1.z); DP4A_WORD(q1.w, x1.w);
            DP4A_WORD(q2.x, x2.x); DP4A_WORD(q2.y, x2.y); DP4A_WORD(q2.z, x2.z); DP4A_WORD(q2.w, x2.w);
            DP4A_WORD(q3.x, x3.x); DP4A_WORD(q3.y, x3.y); DP4A_WORD(q3.z, x3.z); DP4A_WORD(q3.w, x3.w);
            #undef DP4A_WORD

            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
            const uint32_t sp = S[tile_s_base + (size_t)g * 8];
            const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
            const float rg = ratios[(size_t)g * m_pad];
            f0 = fmaf((float)d0, __fmul_rn(rg, sf.x), f0);
            f1 = fmaf((float)d1, __fmul_rn(rg, sf.y), f1);
        }

        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        const int n_kh = (gps + 15) >> 4;
        const size_t sum_slab_base = (size_t)slab * (size_t)(m_pad / 8) * 64;
        for (int kh = 0; kh < n_kh; ++kh) {
            const uint4 zm = Z[tile_z_base + (size_t)slab * 64 + kh * 32];
            const uint2 sb = sums[sum_slab_base + kh * 32 + lane];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(z0), "+f"(z1), "+f"(z2), "+f"(z3)
                : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
            );
        }

        const float sc = scales[(size_t)slab * m_pad];
        total0 = fmaf(f0 - z0, sc, total0);
        total1 = fmaf(f1 - z2, sc, total1);
    }

    if (c == 0) {
        const int base_row = tile * 16 + r;
        Y[base_row]     = __float2half(total0);
        Y[base_row + 8] = __float2half(total1);
    }
}
// ============================================================================
// 1B. Barrier-Free Software-Pipelined L2-Cached Q4G256_TC GEMM (M = 2..16, total_nt = 1..2)
//     For M <= 16, xq is <= 104 KB (< 2% of RTX 3090's 6 MB L2 cache!).
//     Eliminating smem_x + 52 __syncthreads() + pipelining W (next0..next3) hits ~800+ GB/s!
// ============================================================================
template <int WARPS, int TN_TILES, bool SINGLE_SLAB>
__global__ void __launch_bounds__(WARPS * 32, 1)
gemm_q4g256_tc_smallm_kernel(
    const uint4* __restrict__ W,
    const uint32_t* __restrict__ S,
    const uint4* __restrict__ Z,
    const uint2* __restrict__ xq,
    const float* __restrict__ ratios,
    const float* __restrict__ scales,
    const uint2* __restrict__ sums,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int n_slabs, int gps, int m_pad
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int total_nt = m_pad >> 3;
    const int tile = blockIdx.y * WARPS + warp;
    if (tile >= (rows >> 4)) return;

    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_s_base = (size_t)tile * n_groups * 8 + r;
    const size_t tile_z_base = (size_t)tile * n_slabs * 64 + lane;

    [[maybe_unused]] float total[SINGLE_SLAB ? 1 : TN_TILES][4];
    if constexpr (!SINGLE_SLAB) {
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt)
            total[tt][0] = total[tt][1] = total[tt][2] = total[tt][3] = 0.0f;
    }

    uint4 next0 = W[tile_w_base + 0];
    uint4 next1 = W[tile_w_base + 32];
    uint4 next2 = W[tile_w_base + 64];
    uint4 next3 = W[tile_w_base + 96];

    const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;
    for (int slab = 0; slab < slab_lim; ++slab) {
        float f_acc[TN_TILES][4];
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt)
            f_acc[tt][0] = f_acc[tt][1] = f_acc[tt][2] = f_acc[tt][3] = 0.0f;

        const int g_beg = slab * gps;
        const int g_end = g_beg + gps;

        for (int g = g_beg; g < g_end; ++g) {
            const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
            if (g + 1 < n_groups) {
                const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                next0 = W[nw + 0];
                next1 = W[nw + 32];
                next2 = W[nw + 64];
                next3 = W[nw + 96];
            }

            int d[TN_TILES][4];
            constexpr int MAGIC_I = 0x4B400000;
            constexpr float MAGIC_F = 12582912.0f;
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt)
                d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = MAGIC_I;

            const size_t xq_g_base = (size_t)g * total_nt * 256 + lane;

            #define SMALLM_MMA(w_lo, w_hi, kc) do { \
                uint32_t a0 = ((w_lo) << 4) & 0xF0F0F0F0u; \
                uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                uint32_t a2 = ((w_hi) << 4) & 0xF0F0F0F0u; \
                uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                for (int tt = 0; tt < TN_TILES; ++tt) { \
                    uint2 bv = xq[xq_g_base + (size_t)tt * 256 + (kc) * 32]; \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n" \
                        : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                    ); \
                } \
            } while (0)

            SMALLM_MMA(q0.x, q0.y, 0);
            SMALLM_MMA(q0.z, q0.w, 1);
            SMALLM_MMA(q1.x, q1.y, 2);
            SMALLM_MMA(q1.z, q1.w, 3);
            SMALLM_MMA(q2.x, q2.y, 4);
            SMALLM_MMA(q2.z, q2.w, 5);
            SMALLM_MMA(q3.x, q3.y, 6);
            SMALLM_MMA(q3.z, q3.w, 7);
            #undef SMALLM_MMA

            const uint32_t sp = S[tile_s_base + (size_t)g * 8];
            const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt) {
                const int tok0 = tt * 8 + 2 * c;
                const float2 rg = (tok0 < m_pad)
                    ? *reinterpret_cast<const float2*>(&ratios[(size_t)g * m_pad + tok0])
                    : make_float2(0.0f, 0.0f);
                f_acc[tt][0] = fmaf(__int_as_float(d[tt][0]) - MAGIC_F, __fmul_rn(rg.x, sf.x), f_acc[tt][0]);
                f_acc[tt][1] = fmaf(__int_as_float(d[tt][1]) - MAGIC_F, __fmul_rn(rg.y, sf.x), f_acc[tt][1]);
                f_acc[tt][2] = fmaf(__int_as_float(d[tt][2]) - MAGIC_F, __fmul_rn(rg.x, sf.y), f_acc[tt][2]);
                f_acc[tt][3] = fmaf(__int_as_float(d[tt][3]) - MAGIC_F, __fmul_rn(rg.y, sf.y), f_acc[tt][3]);
            }
        }

        const int n_kh = (gps + 15) >> 4;
        const size_t sum_slab_base = (size_t)slab * total_nt * 64 + lane;
        float z[TN_TILES][4];
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt)
            z[tt][0] = z[tt][1] = z[tt][2] = z[tt][3] = 0.0f;

        for (int kh = 0; kh < n_kh; ++kh) {
            const uint4 zm = Z[tile_z_base + (size_t)slab * 64 + kh * 32];
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt) {
                const uint2 sb = sums[sum_slab_base + (size_t)tt * 64 + kh * 32];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(z[tt][0]), "+f"(z[tt][1]), "+f"(z[tt][2]), "+f"(z[tt][3])
                    : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                );
            }
        }

        [[maybe_unused]] const int row0 = tile * 16 + r;
        [[maybe_unused]] const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt) {
            const int tok0 = tt * 8 + 2 * c;
            [[maybe_unused]] const int tok1 = tok0 + 1;
            const float2 sc = (tok0 < m_pad)
                ? *reinterpret_cast<const float2*>(&scales[(size_t)slab * m_pad + tok0])
                : make_float2(0.0f, 0.0f);
            if constexpr (SINGLE_SLAB) {
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[tt][0] - z[tt][0]) * sc.x);
                    Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[tt][2] - z[tt][2]) * sc.x);
                }
                if (tok1 < M) {
                    Y[(size_t)tok1 * rows + row0] = __float2half((f_acc[tt][1] - z[tt][1]) * sc.y);
                    Y[(size_t)tok1 * rows + row1] = __float2half((f_acc[tt][3] - z[tt][3]) * sc.y);
                }
            } else {
                total[tt][0] = fmaf(f_acc[tt][0] - z[tt][0], sc.x, total[tt][0]);
                total[tt][1] = fmaf(f_acc[tt][1] - z[tt][1], sc.y, total[tt][1]);
                total[tt][2] = fmaf(f_acc[tt][2] - z[tt][2], sc.x, total[tt][2]);
                total[tt][3] = fmaf(f_acc[tt][3] - z[tt][3], sc.y, total[tt][3]);
            }
        }
    }

    if constexpr (!SINGLE_SLAB) {
        [[maybe_unused]] const int row0 = tile * 16 + r;
        [[maybe_unused]] const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt) {
            const int tok0 = tt * 8 + 2 * c;
            [[maybe_unused]] const int tok1 = tok0 + 1;
            if (tok0 < M) {
                Y[(size_t)tok0 * rows + row0] = __float2half(total[tt][0]);
                Y[(size_t)tok0 * rows + row1] = __float2half(total[tt][2]);
            }
            if (tok1 < M) {
                Y[(size_t)tok1 * rows + row0] = __float2half(total[tt][1]);
                Y[(size_t)tok1 * rows + row1] = __float2half(total[tt][3]);
            }
        }
    }
}
// ============================================================================
// 2D. A5: Split-K-Across-Warps Verify Kernels (M = 1..32, NWARPS = 4)
//     - gemv_q4g256_dp4a_warpsplit_kernel: M=1, n_tiles<=600 (4 warps/tile -> 20-26 warps/SM!)
//     - gemm_q4g256_tc_warpsplit_kernel:   M=2..32, TN=1..4 (4 warps/tile, 0 spills!)
// ============================================================================

template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
gemv_q4g256_dp4a_warpsplit_kernel(
    const uint4* __restrict__ W,
    const uint32_t* __restrict__ S,
    const uint4* __restrict__ Z,
    const uint4* __restrict__ xq_m1,
    const float* __restrict__ ratios,
    const float* __restrict__ scales,
    const uint2* __restrict__ sums,
    half* __restrict__ Y,
    int rows, int n_groups, int n_slabs, int gps, int m_pad
) {
    const int tile = blockIdx.x;
    if (tile * 16 >= rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    __shared__ float2 s_part[NWARPS][32];
    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_s_base = (size_t)tile * n_groups * 8 + r;
    const size_t tile_z_base = (size_t)tile * n_slabs * 64 + lane;
    const int g_lo = (warp * gps) / NWARPS;
    const int g_hi = ((warp + 1) * gps) / NWARPS;
    const int n_kh = (gps + 15) >> 4;

    float total0 = 0.0f, total1 = 0.0f;

    for (int slab = 0; slab < n_slabs; ++slab) {
        const int g_beg = slab * gps;
        const int g0 = g_beg + g_lo;
        const int g1 = g_beg + g_hi;
        float f0 = 0.0f, f1 = 0.0f;

        if (g0 < g1) {
            uint4 next0 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 0]);
            uint4 next1 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 32]);
            uint4 next2 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 64]);
            uint4 next3 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 96]);

            for (int g = g0; g < g1; ++g) {
                const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
                if (g + 1 < g1) {
                    const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                    next0 = ldg_stream_u4(&W[nw + 0]);
                    next1 = ldg_stream_u4(&W[nw + 32]);
                    next2 = ldg_stream_u4(&W[nw + 64]);
                    next3 = ldg_stream_u4(&W[nw + 96]);
                }
                const uint4* xg = xq_m1 + (size_t)g * 16 + c * 4;
                const uint4 x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];

                int d0 = 0, d1 = 0;
                #define WS_DP4A(w_val, x_val) do { \
                    uint32_t a0 = ((w_val) << 4) & 0xF0F0F0F0u; \
                    uint32_t a1 = (w_val) & 0xF0F0F0F0u; \
                    d0 = __dp4a((int)a0, (int)(x_val), d0); \
                    d1 = __dp4a((int)a1, (int)(x_val), d1); \
                } while (0)
                WS_DP4A(q0.x, x0.x); WS_DP4A(q0.y, x0.y); WS_DP4A(q0.z, x0.z); WS_DP4A(q0.w, x0.w);
                WS_DP4A(q1.x, x1.x); WS_DP4A(q1.y, x1.y); WS_DP4A(q1.z, x1.z); WS_DP4A(q1.w, x1.w);
                WS_DP4A(q2.x, x2.x); WS_DP4A(q2.y, x2.y); WS_DP4A(q2.z, x2.z); WS_DP4A(q2.w, x2.w);
                WS_DP4A(q3.x, x3.x); WS_DP4A(q3.y, x3.y); WS_DP4A(q3.z, x3.z); WS_DP4A(q3.w, x3.w);
                #undef WS_DP4A

                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                const uint32_t sp = S[tile_s_base + (size_t)g * 8];
                const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
                const float rg = ratios[(size_t)g * m_pad];
                f0 = fmaf((float)d0, __fmul_rn(rg, sf.x), f0);
                f1 = fmaf((float)d1, __fmul_rn(rg, sf.y), f1);
            }
        }
        s_part[warp][lane] = make_float2(f0, f1);
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) {
                const float2 p = s_part[w][lane];
                f0 += p.x;
                f1 += p.y;
            }

            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
            const size_t sum_slab_base = (size_t)slab * (size_t)(m_pad / 8) * 64;
            for (int kh = 0; kh < n_kh; ++kh) {
                const uint4 zm = Z[tile_z_base + (size_t)slab * 64 + kh * 32];
                const uint2 sb = sums[sum_slab_base + kh * 32 + lane];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(z0), "+f"(z1), "+f"(z2), "+f"(z3)
                    : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                );
            }
            const float sc = scales[(size_t)slab * m_pad];
            total0 = fmaf(f0 - z0, sc, total0);
            total1 = fmaf(f1 - z2, sc, total1);
        }
        if (slab + 1 < n_slabs) __syncthreads();
    }

    if (warp == 0 && c == 0) {
        const int base_row = tile * 16 + r;
        Y[base_row]     = __float2half(total0);
        Y[base_row + 8] = __float2half(total1);
    }
}

void launch_gemv_q4g256_dp4a(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int warps, cudaStream_t stream) {
    if (warps == 8) {
        const int grid = (n_tiles + warps - 1) / warps;
        gemv_q4g256_dp4a_kernel<8><<<grid, warps * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint4*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, rows, n_groups, n_slabs, gps, m_pad);
    } else if (warps == 4) {
        const int grid = (n_tiles + warps - 1) / warps;
        gemv_q4g256_dp4a_kernel<4><<<grid, warps * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint4*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, rows, n_groups, n_slabs, gps, m_pad);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemv_q4g256_dp4a: unsupported warps");
    }
}

void launch_gemv_q4g256_dp4a_warpsplit(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, cudaStream_t stream) {
    gemv_q4g256_dp4a_warpsplit_kernel<4><<<n_tiles, 128, 0, stream>>>(
        (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
        (const uint4*)xq, ratios, scales, (const uint2*)sums,
        (half*)Y, rows, n_groups, n_slabs, gps, m_pad);
}

void launch_gemm_q4g256_tc_smallm(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int tn, cudaStream_t stream) {
    if (tn == 1 || tn == 2 || tn == 3 || tn == 4) {
        dim3 grid(1, (n_tiles + 3) / 4);
        if (n_slabs == 1) {
            if (tn == 1) gemm_q4g256_tc_smallm_kernel<4, 1, true><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 2) gemm_q4g256_tc_smallm_kernel<4, 2, true><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 3) gemm_q4g256_tc_smallm_kernel<4, 3, true><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else gemm_q4g256_tc_smallm_kernel<4, 4, true><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
        } else {
            if (tn == 1) gemm_q4g256_tc_smallm_kernel<4, 1, false><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 2) gemm_q4g256_tc_smallm_kernel<4, 2, false><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 3) gemm_q4g256_tc_smallm_kernel<4, 3, false><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else gemm_q4g256_tc_smallm_kernel<4, 4, false><<<grid, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
        }
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4g256_tc_smallm: unsupported tn");
    }
}
