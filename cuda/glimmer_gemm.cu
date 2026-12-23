#include "glimmer_common.cuh"
#include <cublasLt.h>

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

            const uint32_t sp = S[tile_s_base + (size_t)g * 8];
            const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
            const float rg = ratios[(size_t)g * m_pad];
            f0 = fmaf((float)d0 * rg, sf.x, f0);
            f1 = fmaf((float)d1 * rg, sf.y, f1);
        }

        f0 += __shfl_xor_sync(0xffffffffu, f0, 2);
        f0 += __shfl_xor_sync(0xffffffffu, f0, 1);
        f1 += __shfl_xor_sync(0xffffffffu, f1, 2);
        f1 += __shfl_xor_sync(0xffffffffu, f1, 1);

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
                const float rg0 = ratios[(size_t)g * m_pad + tok0];
                const float rg1 = ratios[(size_t)g * m_pad + tok0 + 1];
                f_acc[tt][0] = fmaf((__int_as_float(d[tt][0]) - MAGIC_F) * rg0, sf.x, f_acc[tt][0]);
                f_acc[tt][1] = fmaf((__int_as_float(d[tt][1]) - MAGIC_F) * rg1, sf.x, f_acc[tt][1]);
                f_acc[tt][2] = fmaf((__int_as_float(d[tt][2]) - MAGIC_F) * rg0, sf.y, f_acc[tt][2]);
                f_acc[tt][3] = fmaf((__int_as_float(d[tt][3]) - MAGIC_F) * rg1, sf.y, f_acc[tt][3]);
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
            const int tok1 = tok0 + 1;
            const float sc0 = scales[(size_t)slab * m_pad + tok0];
            const float sc1 = scales[(size_t)slab * m_pad + tok1];
            if constexpr (SINGLE_SLAB) {
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[tt][0] - z[tt][0]) * sc0);
                    Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[tt][2] - z[tt][2]) * sc0);
                }
                if (tok1 < M) {
                    Y[(size_t)tok1 * rows + row0] = __float2half((f_acc[tt][1] - z[tt][1]) * sc1);
                    Y[(size_t)tok1 * rows + row1] = __float2half((f_acc[tt][3] - z[tt][3]) * sc1);
                }
            } else {
                total[tt][0] = fmaf(f_acc[tt][0] - z[tt][0], sc0, total[tt][0]);
                total[tt][1] = fmaf(f_acc[tt][1] - z[tt][1], sc1, total[tt][1]);
                total[tt][2] = fmaf(f_acc[tt][2] - z[tt][2], sc0, total[tt][2]);
                total[tt][3] = fmaf(f_acc[tt][3] - z[tt][3], sc1, total[tt][3]);
            }
        }
    }

    if constexpr (!SINGLE_SLAB) {
        [[maybe_unused]] const int row0 = tile * 16 + r;
        [[maybe_unused]] const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt) {
            const int tok0 = tt * 8 + 2 * c;
            const int tok1 = tok0 + 1;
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

template <int WARPS, int TN>
static inline void launch_smallm(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, cudaStream_t stream
) {
    dim3 grid(1, (n_tiles + WARPS - 1) / WARPS);
    if (n_slabs == 1) {
        gemm_q4g256_tc_smallm_kernel<WARPS, TN, true><<<grid, WARPS * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    } else {
        gemm_q4g256_tc_smallm_kernel<WARPS, TN, false><<<grid, WARPS * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    }
}

// ============================================================================
// 2. Q4G256_TC GEMM (M >= 2) — Coalesced W/Z + cp.async Double-Buffered SMEM
//    Specialized SINGLE_SLAB=true eliminates `total` regs (halving register pressure -> TN=8 = 64 tok/CTA!)
// ============================================================================
__device__ __forceinline__ void cp_async_u2(uint2* dst_smem, const uint2* src_glob) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(saddr), "l"(src_glob));
}

template <int WARPS, int TN_TILES, int STACK, bool SINGLE_SLAB>
__global__ void __launch_bounds__(WARPS * 32, 1)
gemm_q4g256_tc_kernel(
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
    __shared__ uint2 smem_x[2][8][TN_TILES][32];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    const int total_nt = m_pad >> 3;
    const int nt_base = blockIdx.x * TN_TILES;
    const int row_tile_base = (blockIdx.y * WARPS + warp) * STACK;
    if (nt_base >= total_nt) return;

    [[maybe_unused]] float total[SINGLE_SLAB ? 1 : STACK][SINGLE_SLAB ? 1 : TN_TILES][4];
    if constexpr (!SINGLE_SLAB) {
        #pragma unroll
        for (int st = 0; st < STACK; ++st)
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt)
                total[st][tt][0] = total[st][tt][1] = total[st][tt][2] = total[st][tt][3] = 0.0f;
    }

    const int n_tiles_total = rows >> 4;
    constexpr int TOTAL_U2 = 8 * TN_TILES * 32;

    auto issue_load_group = [&](int stage, int g) {
        const size_t xq_g_base = (size_t)g * total_nt * 256;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_U2; idx += WARPS * 32) {
            const int l = idx & 31;
            const int rem = idx >> 5;
            const int tt = rem % TN_TILES;
            const int kc = rem / TN_TILES;
            const int nt = nt_base + tt;
            if (nt < total_nt) {
                cp_async_u2(&smem_x[stage][kc][tt][l], &xq[xq_g_base + (size_t)nt * 256 + kc * 32 + l]);
            } else {
                smem_x[stage][kc][tt][l] = make_uint2(0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;
    for (int slab = 0; slab < slab_lim; ++slab) {
        float f_acc[STACK][TN_TILES][4];
        #pragma unroll
        for (int st = 0; st < STACK; ++st)
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt)
                f_acc[st][tt][0] = f_acc[st][tt][1] = f_acc[st][tt][2] = f_acc[st][tt][3] = 0.0f;

        const int g_beg = slab * gps;
        const int g_end = g_beg + gps;

        issue_load_group(0, g_beg);

        for (int g = g_beg; g < g_end; ++g) {
            const int cur_stage = (g - g_beg) & 1;
            const int nxt_stage = cur_stage ^ 1;

            if (g + 1 < g_end) {
                issue_load_group(nxt_stage, g + 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            float rg0[TN_TILES], rg1[TN_TILES];
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt) {
                const int tok0 = (nt_base + tt) * 8 + 2 * c;
                rg0[tt] = (tok0 < m_pad)     ? ratios[(size_t)g * m_pad + tok0]     : 0.0f;
                rg1[tt] = (tok0 + 1 < m_pad) ? ratios[(size_t)g * m_pad + tok0 + 1] : 0.0f;
            }

            #pragma unroll
            for (int st = 0; st < STACK; ++st) {
                const int tile = row_tile_base + st;
                if (tile >= n_tiles_total) continue;

                const size_t w_base = ((size_t)tile * n_groups + g) * 128 + lane;
                const uint4 q0 = W[w_base + 0];
                const uint4 q1 = W[w_base + 32];
                const uint4 q2 = W[w_base + 64];
                const uint4 q3 = W[w_base + 96];

                int d[TN_TILES][4];
                // FA8_MAGIC trick: init s32 acc to 0x4B400000 (12582912.0f) so |dot| < 2^22 converts to f32 without cvt!
                constexpr int MAGIC_I = 0x4B400000;
                constexpr float MAGIC_F = 12582912.0f;
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt)
                    d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = MAGIC_I;

                #define MMA_KCHUNK(w_lo, w_hi, kc) do { \
                    uint32_t a0 = ((w_lo) << 4) & 0xF0F0F0F0u; \
                    uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                    uint32_t a2 = ((w_hi) << 4) & 0xF0F0F0F0u; \
                    uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                    for (int tt = 0; tt < TN_TILES; ++tt) { \
                        uint2 bv = smem_x[cur_stage][(kc)][tt][lane]; \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n" \
                            : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                        ); \
                    } \
                } while (0)

                MMA_KCHUNK(q0.x, q0.y, 0);
                MMA_KCHUNK(q0.z, q0.w, 1);
                MMA_KCHUNK(q1.x, q1.y, 2);
                MMA_KCHUNK(q1.z, q1.w, 3);
                MMA_KCHUNK(q2.x, q2.y, 4);
                MMA_KCHUNK(q2.z, q2.w, 5);
                MMA_KCHUNK(q3.x, q3.y, 6);
                MMA_KCHUNK(q3.z, q3.w, 7);
                #undef MMA_KCHUNK

                const uint32_t sp = S[((size_t)tile * n_groups + g) * 8 + r];
                const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));

                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    const float df0 = __int_as_float(d[tt][0]) - MAGIC_F;
                    const float df1 = __int_as_float(d[tt][1]) - MAGIC_F;
                    const float df2 = __int_as_float(d[tt][2]) - MAGIC_F;
                    const float df3 = __int_as_float(d[tt][3]) - MAGIC_F;
                    f_acc[st][tt][0] = fmaf(df0 * rg0[tt], sf.x, f_acc[st][tt][0]);
                    f_acc[st][tt][1] = fmaf(df1 * rg1[tt], sf.x, f_acc[st][tt][1]);
                    f_acc[st][tt][2] = fmaf(df2 * rg0[tt], sf.y, f_acc[st][tt][2]);
                    f_acc[st][tt][3] = fmaf(df3 * rg1[tt], sf.y, f_acc[st][tt][3]);
                }
            }
            if (g + 2 < g_end) __syncthreads();
        }

        const int n_kh = (gps + 15) >> 4;
        const size_t sum_slab_base = (size_t)slab * total_nt * 64;

        float sc0[TN_TILES], sc1[TN_TILES];
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt) {
            const int tok0 = (nt_base + tt) * 8 + 2 * c;
            sc0[tt] = (tok0 < m_pad)     ? scales[(size_t)slab * m_pad + tok0]     : 0.0f;
            sc1[tt] = (tok0 + 1 < m_pad) ? scales[(size_t)slab * m_pad + tok0 + 1] : 0.0f;
        }

        #pragma unroll
        for (int st = 0; st < STACK; ++st) {
            const int tile = row_tile_base + st;
            if (tile >= n_tiles_total) continue;
            const size_t z_base = ((size_t)tile * n_slabs + slab) * 64 + lane;

            float z[TN_TILES][4];
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt)
                z[tt][0] = z[tt][1] = z[tt][2] = z[tt][3] = 0.0f;

            for (int kh = 0; kh < n_kh; ++kh) {
                const uint4 zm = Z[z_base + kh * 32];
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    const int nt = nt_base + tt;
                    if (nt >= total_nt) continue;
                    const uint2 sb = sums[sum_slab_base + (size_t)nt * 64 + kh * 32 + lane];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(z[tt][0]), "+f"(z[tt][1]), "+f"(z[tt][2]), "+f"(z[tt][3])
                        : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                    );
                }
            }

            if constexpr (SINGLE_SLAB) {
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    const int tok0 = (nt_base + tt) * 8 + 2 * c;
                    const int tok1 = tok0 + 1;
                    if (tok0 < M) {
                        Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[st][tt][0] - z[tt][0]) * sc0[tt]);
                        Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[st][tt][2] - z[tt][2]) * sc0[tt]);
                    }
                    if (tok1 < M) {
                        Y[(size_t)tok1 * rows + row0] = __float2half((f_acc[st][tt][1] - z[tt][1]) * sc1[tt]);
                        Y[(size_t)tok1 * rows + row1] = __float2half((f_acc[st][tt][3] - z[tt][3]) * sc1[tt]);
                    }
                }
            } else {
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    total[st][tt][0] = fmaf(f_acc[st][tt][0] - z[tt][0], sc0[tt], total[st][tt][0]);
                    total[st][tt][1] = fmaf(f_acc[st][tt][1] - z[tt][1], sc1[tt], total[st][tt][1]);
                    total[st][tt][2] = fmaf(f_acc[st][tt][2] - z[tt][2], sc0[tt], total[st][tt][2]);
                    total[st][tt][3] = fmaf(f_acc[st][tt][3] - z[tt][3], sc1[tt], total[st][tt][3]);
                }
            }
        }
        if constexpr (!SINGLE_SLAB) {
            if (slab + 1 < n_slabs) __syncthreads();
        }
    }

    if constexpr (!SINGLE_SLAB) {
        #pragma unroll
        for (int st = 0; st < STACK; ++st) {
            const int tile = row_tile_base + st;
            if (tile >= n_tiles_total) continue;
            const int row0 = tile * 16 + r;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt) {
                const int tok0 = (nt_base + tt) * 8 + 2 * c;
                const int tok1 = tok0 + 1;
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half(total[st][tt][0]);
                    Y[(size_t)tok0 * rows + row1] = __float2half(total[st][tt][2]);
                }
                if (tok1 < M) {
                    Y[(size_t)tok1 * rows + row0] = __float2half(total[st][tt][1]);
                    Y[(size_t)tok1 * rows + row1] = __float2half(total[st][tt][3]);
                }
            }
        }
    }
}

// ============================================================================
// 2B. High-Throughput Prefill Q4G256_TC GEMM (Single-Buffered SMEM, TN=8 = 64 tok/CTA!)
//     16 KB SMEM -> 2-3 CTAs/SM, 8x MMA per nibble unpack, ZERO extra VRAM!
// ============================================================================
template <int WARPS, int TN_TILES, bool SINGLE_SLAB>
__global__ void __launch_bounds__(WARPS * 32, 1)
gemm_q4g256_tc_prefill_kernel(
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
    __shared__ uint2 smem_x[8][TN_TILES][32];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    const int total_nt = m_pad >> 3;
    const int nt_base = blockIdx.x * TN_TILES;
    const int tile = blockIdx.y * WARPS + warp;
    if (nt_base >= total_nt) return;
    const int n_tiles_total = rows >> 4;
    const bool tile_ok = (tile < n_tiles_total);

    constexpr int TOTAL_U2 = 8 * TN_TILES * 32;
    constexpr int MAGIC_I = 0x4B400000;
    constexpr float MAGIC_F = 12582912.0f;

    [[maybe_unused]] float total[TN_TILES][4];
    if constexpr (!SINGLE_SLAB) {
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt)
            total[tt][0] = total[tt][1] = total[tt][2] = total[tt][3] = 0.0f;
    }

    const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;
    const int n_kh = (gps + 15) >> 4;

    for (int slab = 0; slab < slab_lim; ++slab) {
        float f_acc[TN_TILES][4];
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt)
            f_acc[tt][0] = f_acc[tt][1] = f_acc[tt][2] = f_acc[tt][3] = 0.0f;

        const int g_beg = slab * gps;
        const int g_end = g_beg + gps;

        for (int g = g_beg; g < g_end; ++g) {
            const size_t xq_g_base = (size_t)g * total_nt * 256;
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_U2; idx += WARPS * 32) {
                const int l = idx & 31;
                const int rem = idx >> 5;
                const int tt = rem % TN_TILES;
                const int kc = rem / TN_TILES;
                const int nt = nt_base + tt;
                smem_x[kc][tt][l] = (nt < total_nt) ? xq[xq_g_base + (size_t)nt * 256 + kc * 32 + l] : make_uint2(0, 0);
            }
            __syncthreads();

            if (tile_ok) {
                const size_t w_base = ((size_t)tile * n_groups + g) * 128 + lane;
                const uint4 q0 = W[w_base + 0];
                const uint4 q1 = W[w_base + 32];
                const uint4 q2 = W[w_base + 64];
                const uint4 q3 = W[w_base + 96];

                int d[TN_TILES][4];
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt)
                    d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = MAGIC_I;

                #define MMA_KC_SB(w_lo, w_hi, kc) do { \
                    uint32_t a0 = ((w_lo) << 4) & 0xF0F0F0F0u; \
                    uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                    uint32_t a2 = ((w_hi) << 4) & 0xF0F0F0F0u; \
                    uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                    for (int tt = 0; tt < TN_TILES; ++tt) { \
                        uint2 bv = smem_x[(kc)][tt][lane]; \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n" \
                            : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                        ); \
                    } \
                } while (0)

                MMA_KC_SB(q0.x, q0.y, 0);
                MMA_KC_SB(q0.z, q0.w, 1);
                MMA_KC_SB(q1.x, q1.y, 2);
                MMA_KC_SB(q1.z, q1.w, 3);
                MMA_KC_SB(q2.x, q2.y, 4);
                MMA_KC_SB(q2.z, q2.w, 5);
                MMA_KC_SB(q3.x, q3.y, 6);
                MMA_KC_SB(q3.z, q3.w, 7);
                #undef MMA_KC_SB

                const uint32_t sp = S[((size_t)tile * n_groups + g) * 8 + r];
                const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));

                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    const int tok0 = (nt_base + tt) * 8 + 2 * c;
                    const float rg0 = (tok0 < m_pad)     ? ratios[(size_t)g * m_pad + tok0]     : 0.0f;
                    const float rg1 = (tok0 + 1 < m_pad) ? ratios[(size_t)g * m_pad + tok0 + 1] : 0.0f;
                    f_acc[tt][0] = fmaf((__int_as_float(d[tt][0]) - MAGIC_F) * rg0, sf.x, f_acc[tt][0]);
                    f_acc[tt][1] = fmaf((__int_as_float(d[tt][1]) - MAGIC_F) * rg1, sf.x, f_acc[tt][1]);
                    f_acc[tt][2] = fmaf((__int_as_float(d[tt][2]) - MAGIC_F) * rg0, sf.y, f_acc[tt][2]);
                    f_acc[tt][3] = fmaf((__int_as_float(d[tt][3]) - MAGIC_F) * rg1, sf.y, f_acc[tt][3]);
                }
            }
            __syncthreads();
        }

        if (tile_ok) {
            const size_t z_base = ((size_t)tile * n_slabs + slab) * 64 + lane;
            const size_t sums_slab_base = (size_t)slab * total_nt * 64;
            float z[TN_TILES][4];
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt)
                z[tt][0] = z[tt][1] = z[tt][2] = z[tt][3] = 0.0f;

            for (int kh = 0; kh < n_kh; ++kh) {
                const uint4 zm = Z[z_base + kh * 32];
                #pragma unroll
                for (int tt = 0; tt < TN_TILES; ++tt) {
                    const int nt = nt_base + tt;
                    if (nt >= total_nt) continue;
                    const uint2 sb = sums[sums_slab_base + (size_t)nt * 64 + kh * 32 + lane];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(z[tt][0]), "+f"(z[tt][1]), "+f"(z[tt][2]), "+f"(z[tt][3])
                        : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                    );
                }
            }

            const size_t sc_base = (size_t)slab * m_pad;
            const int row0 = tile * 16 + r;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int tt = 0; tt < TN_TILES; ++tt) {
                const int tok0 = (nt_base + tt) * 8 + 2 * c;
                const int tok1 = tok0 + 1;
                const float sc0 = (tok0 < m_pad) ? scales[sc_base + tok0] : 0.0f;
                const float sc1 = (tok1 < m_pad) ? scales[sc_base + tok1] : 0.0f;
                if constexpr (SINGLE_SLAB) {
                    if (tok0 < M) {
                        Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[tt][0] - z[tt][0]) * sc0);
                        Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[tt][2] - z[tt][2]) * sc0);
                    }
                    if (tok1 < M) {
                        Y[(size_t)tok1 * rows + row0] = __float2half((f_acc[tt][1] - z[tt][1]) * sc1);
                        Y[(size_t)tok1 * rows + row1] = __float2half((f_acc[tt][3] - z[tt][3]) * sc1);
                    }
                } else {
                    total[tt][0] += (f_acc[tt][0] - z[tt][0]) * sc0;
                    total[tt][1] += (f_acc[tt][1] - z[tt][1]) * sc1;
                    total[tt][2] += (f_acc[tt][2] - z[tt][2]) * sc0;
                    total[tt][3] += (f_acc[tt][3] - z[tt][3]) * sc1;
                }
            }
        }
    }

    if constexpr (!SINGLE_SLAB) {
        if (!tile_ok) return;
        [[maybe_unused]] const int row0 = tile * 16 + r;
        [[maybe_unused]] const int row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN_TILES; ++tt) {
            const int tok0 = (nt_base + tt) * 8 + 2 * c;
            const int tok1 = tok0 + 1;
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

template <int WARPS, int TN, int ST>
static inline void launch_gemm(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int total_nt, int n_tiles, cudaStream_t stream
) {
    dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS * ST - 1) / (WARPS * ST));
    if (n_slabs == 1) {
        gemm_q4g256_tc_kernel<WARPS, TN, ST, true><<<grid, WARPS * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    } else {
        gemm_q4g256_tc_kernel<WARPS, TN, ST, false><<<grid, WARPS * 32, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    }
}

// ============================================================================
// C FFI Entry Point: Unified Full-82-SM Q4G256_TC Matmul Dispatch (M = 1..4096+)
// ============================================================================
extern "C" void glimmer_q4tc_matmul(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y,
    int M, int rows, int cols, int n_slabs, int gps, int m_pad,
    cudaStream_t stream
) {
    const int n_groups = cols / GL_GROUP;
    const int n_tiles = rows / 16;

    if (M == 1) {
        if (n_tiles <= 600) {
            // WARPS=1 -> 416..544 CTAs = 5.07..6.63 full waves on 82 SMs (minimal tail effect!)
            constexpr int WARPS = 1;
            const int grid = (n_tiles + WARPS - 1) / WARPS;
            gemv_q4g256_dp4a_kernel<WARPS><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint4*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, rows, n_groups, n_slabs, gps, m_pad
            );
        } else {
            // ffn_gu (2496 tiles -> 312 CTAs) and lm_head (12628 tiles): WARPS=8 saturates GDDR6X!
            constexpr int WARPS = 8;
            const int grid = (n_tiles + WARPS - 1) / WARPS;
            gemv_q4g256_dp4a_kernel<WARPS><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint4*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, rows, n_groups, n_slabs, gps, m_pad
            );
        }
        return;
    }

    const int total_nt = m_pad / 8;
    if (total_nt == 1) {
        if (n_tiles <= 600) launch_smallm<1, 1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        else                launch_smallm<4, 1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
    } else if (total_nt == 2) {
        if (n_tiles <= 600) launch_smallm<1, 2>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        else                launch_smallm<4, 2>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
    } else if (total_nt <= 4) {
        if (total_nt == 4) {
            // M = 25..32 (BOTH single-slab AND ffn_down multi-slab!): barrier-free L2-cached (eliminates 2x ffn_down read -> -4.1 ms!)
            if (n_tiles <= 600) launch_smallm<1, 4>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
            else                launch_smallm<4, 4>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        } else if (n_tiles <= 600) {
            launch_smallm<1, 3>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        } else {
            launch_smallm<4, 3>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        }
    } else if (total_nt <= 12) {
        if (n_slabs == 1) {
            // M = 33..96 (N=40..64 batched decode!): 8 warps x TN=8 (64 tok) single-buffered -> grid.x=1 for M<=64!
            constexpr int WARPS = 8, TN = 8;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            gemm_q4g256_tc_prefill_kernel<WARPS, TN, true><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint2*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
            );
        } else if (n_tiles <= 600) {
            launch_gemm<4, 4, 1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
        } else {
            launch_gemm<4, 4, 2>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
        }
    } else {
        // M >= 97 (N=128 & prefill M=128..2048):
        // Single-slab: 16 warps (256 rows) x TN=8 (64 tok) single-buffered SMEM (16KB -> 84KB L1 -> 2,356 tok/s!)
        // Multi-slab (ffn_down): double-buffered cp.async 8 warps x TN=4 (high occupancy, 0 bytes spill!)
        if (n_slabs == 1) {
            constexpr int WARPS = 16, TN = 8;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            gemm_q4g256_tc_prefill_kernel<WARPS, TN, true><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint2*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
            );
        } else {
            launch_gemm<8, 4, 1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
        }
    }
}
