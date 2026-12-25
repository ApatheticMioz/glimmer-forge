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
                    f_acc[st][tt][0] = fmaf(df0, __fmul_rn(rg0[tt], sf.x), f_acc[st][tt][0]);
                    f_acc[st][tt][1] = fmaf(df1, __fmul_rn(rg1[tt], sf.x), f_acc[st][tt][1]);
                    f_acc[st][tt][2] = fmaf(df2, __fmul_rn(rg0[tt], sf.y), f_acc[st][tt][2]);
                    f_acc[st][tt][3] = fmaf(df3, __fmul_rn(rg1[tt], sf.y), f_acc[st][tt][3]);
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
                    f_acc[tt][0] = fmaf(__int_as_float(d[tt][0]) - MAGIC_F, __fmul_rn(rg0, sf.x), f_acc[tt][0]);
                    f_acc[tt][1] = fmaf(__int_as_float(d[tt][1]) - MAGIC_F, __fmul_rn(rg1, sf.x), f_acc[tt][1]);
                    f_acc[tt][2] = fmaf(__int_as_float(d[tt][2]) - MAGIC_F, __fmul_rn(rg0, sf.y), f_acc[tt][2]);
                    f_acc[tt][3] = fmaf(__int_as_float(d[tt][3]) - MAGIC_F, __fmul_rn(rg1, sf.y), f_acc[tt][3]);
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
            [[maybe_unused]] const int row1 = row0 + 8;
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
// 2C. Occupancy-Forced cp.async + Software-Pipelined W (ld.global.cg) Q4TC GEMM
//     - Single-pass TN=8 (64 tok/CTA) for BOTH single-slab AND multi-slab (ffn_down)!
//     - Uses SMEM total buffer for multi-slab to stay <= 128 regs (0 spills, 2 CTAs/SM!)
//     - Pre-multiplies rg * sf once per group inside fmaf(__int_as_float(d) - MAGIC_F, rg*sf, acc)
// ============================================================================
__device__ __forceinline__ void cp_async_ca_16(void* dst_smem, const void* src_glob) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(src_glob));
}

__device__ __forceinline__ uint4 ldg_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int WARPS, int TN, bool SINGLE_SLAB, bool DB, int MB, bool ILP_B>
__global__ void __launch_bounds__(WARPS * 32, MB)
gemm_q4g256_tc_fast_kernel(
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
    constexpr int STAGES = DB ? 2 : 1;
    __shared__ uint2 smem_x[STAGES][8][TN][32];
    [[maybe_unused]] __shared__ float sTotal[SINGLE_SLAB ? 1 : (WARPS * TN * 4 * 32)];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    const int total_nt = m_pad >> 3;
    const int nt_base  = blockIdx.x * TN;
    const int tile     = blockIdx.y * WARPS + warp;
    const int n_tiles  = rows >> 4;
    if (nt_base >= total_nt) return;
    const bool tile_ok = (tile < n_tiles);

    constexpr int TOTAL_X_U4 = 4 * TN * 32;
    constexpr int MAGIC_I = 0x4B400000;
    constexpr float MAGIC_F = 12582912.0f;

    auto issue_x = [&](int stage, int g) {
        const size_t xq_g_base = (size_t)g * total_nt * 256;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_X_U4; idx += WARPS * 32) {
            const int l2  = (idx & 15) * 2;
            const int rem = idx >> 4;
            const int tt  = rem % TN;
            const int kc  = rem / TN;
            const int nt  = nt_base + tt;
            if (nt < total_nt) {
                cp_async_ca_16(&smem_x[stage][kc][tt][l2], &xq[xq_g_base + (size_t)nt * 256 + kc * 32 + l2]);
            } else {
                *reinterpret_cast<uint4*>(&smem_x[stage][kc][tt][l2]) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;
    const int n_kh = (gps + 15) >> 4;

    for (int slab = 0; slab < slab_lim; ++slab) {
        float f_acc[TN][4];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt)
            f_acc[tt][0] = f_acc[tt][1] = f_acc[tt][2] = f_acc[tt][3] = 0.0f;

        const int g_beg = slab * gps;
        const int g_end = g_beg + gps;

        uint4 next0, next1, next2, next3;
        if (tile_ok) {
            const size_t wb = ((size_t)tile * n_groups + g_beg) * 128 + lane;
            next0 = ldg_cg_u4(&W[wb + 0]);
            next1 = ldg_cg_u4(&W[wb + 32]);
            next2 = ldg_cg_u4(&W[wb + 64]);
            next3 = ldg_cg_u4(&W[wb + 96]);
        }
        issue_x(0, g_beg);

        for (int g = g_beg; g < g_end; ++g) {
            const int cur = DB ? ((g - g_beg) & 1) : 0;
            if constexpr (DB) {
                const int nxt = cur ^ 1;
                if (g + 1 < g_end) {
                    issue_x(nxt, g + 1);
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();

            const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
            if (tile_ok && g + 1 < g_end) {
                const size_t wb = ((size_t)tile * n_groups + (g + 1)) * 128 + lane;
                next0 = ldg_cg_u4(&W[wb + 0]);
                next1 = ldg_cg_u4(&W[wb + 32]);
                next2 = ldg_cg_u4(&W[wb + 64]);
                next3 = ldg_cg_u4(&W[wb + 96]);
            }

            if (tile_ok) {
                int d[TN][4];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt)
                    d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = MAGIC_I;

                auto do_kc = [&](uint32_t w_lo, uint32_t w_hi, int kc) {
                    uint32_t a0 = (w_lo << 4) & 0xF0F0F0F0u;
                    uint32_t a1 = w_lo & 0xF0F0F0F0u;
                    uint32_t a2 = (w_hi << 4) & 0xF0F0F0F0u;
                    uint32_t a3 = w_hi & 0xF0F0F0F0u;
                    if constexpr (ILP_B) {
                        uint2 bv[TN];
                        #pragma unroll
                        for (int tt = 0; tt < TN; ++tt) bv[tt] = smem_x[cur][kc][tt][lane];
                        #pragma unroll
                        for (int tt = 0; tt < TN; ++tt) {
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv[tt].x), "r"(bv[tt].y));
                        }
                    } else {
                        #pragma unroll
                        for (int tt = 0; tt < TN; ++tt) {
                            uint2 bv = smem_x[cur][kc][tt][lane];
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y));
                        }
                    }
                };
                do_kc(q0.x, q0.y, 0); do_kc(q0.z, q0.w, 1);
                do_kc(q1.x, q1.y, 2); do_kc(q1.z, q1.w, 3);
                do_kc(q2.x, q2.y, 4); do_kc(q2.z, q2.w, 5);
                do_kc(q3.x, q3.y, 6); do_kc(q3.z, q3.w, 7);

                const uint32_t sp = S[((size_t)tile * n_groups + g) * 8 + r];
                const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const int tok0 = (nt_base + tt) * 8 + 2 * c;
                    const float2 rg = (tok0 < m_pad)
                        ? *reinterpret_cast<const float2*>(&ratios[(size_t)g * m_pad + tok0])
                        : make_float2(0.0f, 0.0f);
                    f_acc[tt][0] = fmaf(__int_as_float(d[tt][0]) - MAGIC_F, __fmul_rn(rg.x, sf.x), f_acc[tt][0]);
                    f_acc[tt][1] = fmaf(__int_as_float(d[tt][1]) - MAGIC_F, __fmul_rn(rg.y, sf.x), f_acc[tt][1]);
                    f_acc[tt][2] = fmaf(__int_as_float(d[tt][2]) - MAGIC_F, __fmul_rn(rg.x, sf.y), f_acc[tt][2]);
                    f_acc[tt][3] = fmaf(__int_as_float(d[tt][3]) - MAGIC_F, __fmul_rn(rg.y, sf.y), f_acc[tt][3]);
                }
            }
            if constexpr (!DB) {
                if (g + 1 < g_end) {
                    __syncthreads();
                    issue_x(0, g + 1);
                }
            } else {
                if (g + 2 < g_end) __syncthreads();
            }
        }

        if (tile_ok) {
            const size_t z_base = ((size_t)tile * n_slabs + slab) * 64 + lane;
            const size_t sums_slab_base = (size_t)slab * total_nt * 64;
            float z[TN][4];
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt)
                z[tt][0] = z[tt][1] = z[tt][2] = z[tt][3] = 0.0f;
            for (int kh = 0; kh < n_kh; ++kh) {
                const uint4 zm = Z[z_base + kh * 32];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const int nt = nt_base + tt;
                    if (nt >= total_nt) continue;
                    const uint2 sb = sums[sums_slab_base + (size_t)nt * 64 + kh * 32 + lane];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(z[tt][0]), "+f"(z[tt][1]), "+f"(z[tt][2]), "+f"(z[tt][3])
                        : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y));
                }
            }
            const size_t sc_base = (size_t)slab * m_pad;
            const int row0 = tile * 16 + r;
            [[maybe_unused]] const int row1 = row0 + 8;
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const int tok0 = (nt_base + tt) * 8 + 2 * c;
                const float2 sc = (tok0 < m_pad)
                    ? *reinterpret_cast<const float2*>(&scales[sc_base + tok0])
                    : make_float2(0.0f, 0.0f);
                if constexpr (SINGLE_SLAB) {
                    if (tok0 < M) {
                        Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[tt][0] - z[tt][0]) * sc.x);
                        Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[tt][2] - z[tt][2]) * sc.x);
                    }
                    if (tok0 + 1 < M) {
                        Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((f_acc[tt][1] - z[tt][1]) * sc.y);
                        Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((f_acc[tt][3] - z[tt][3]) * sc.y);
                    }
                } else {
                    float* tp = &sTotal[(warp * TN + tt) * 128 + lane * 4];
                    float v0 = fmaf(f_acc[tt][0] - z[tt][0], sc.x, (slab == 0) ? 0.0f : tp[0]);
                    float v1 = fmaf(f_acc[tt][1] - z[tt][1], sc.y, (slab == 0) ? 0.0f : tp[1]);
                    float v2 = fmaf(f_acc[tt][2] - z[tt][2], sc.x, (slab == 0) ? 0.0f : tp[2]);
                    float v3 = fmaf(f_acc[tt][3] - z[tt][3], sc.y, (slab == 0) ? 0.0f : tp[3]);
                    if (slab + 1 < slab_lim) {
                        tp[0] = v0; tp[1] = v1; tp[2] = v2; tp[3] = v3;
                    } else {
                        if (tok0 < M) {
                            Y[(size_t)tok0 * rows + row0] = __float2half(v0);
                            Y[(size_t)tok0 * rows + row1] = __float2half(v2);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(v1);
                            Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(v3);
                        }
                    }
                }
            }
        }
        if constexpr (!SINGLE_SLAB) {
            if (slab + 1 < slab_lim) __syncthreads();
        }
    }
}

// ============================================================================
// 2D. A5: Split-K-Across-Warps Verify Kernels (M = 1..32, NWARPS = 4)
//     - gemv_q4g256_dp4a_warpsplit_kernel: M=1, n_tiles<=600 (4 warps/tile -> 20-26 warps/SM!)
//     - gemm_q4g256_tc_warpsplit_kernel:   M=2..32, TN=1..4 (4 warps/tile, 0 spills!)
// ============================================================================
__device__ __forceinline__ uint4 ldg_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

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

template <int NWARPS, int TN, bool SINGLE_SLAB>
__global__ void __launch_bounds__(NWARPS * 32, (!SINGLE_SLAB && TN >= 3) ? 3 : 1)
gemm_q4g256_tc_warpsplit_kernel(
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
    constexpr int MAGIC_I = 0x4B400000;
    constexpr float MAGIC_F = 12582912.0f;
    constexpr bool TOTAL_IN_SMEM = (!SINGLE_SLAB && TN >= 3);
    __shared__ uint4 s_part[NWARPS][TN][32];
    [[maybe_unused]] __shared__ float4 s_total[TOTAL_IN_SMEM ? TN : 1][32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;

    const int total_nt = m_pad >> 3;
    const int n_kh = (gps + 15) >> 4;
    const int g_lo = (warp * gps) / NWARPS;
    const int g_hi = ((warp + 1) * gps) / NWARPS;

    [[maybe_unused]] float total_reg[(!SINGLE_SLAB && !TOTAL_IN_SMEM) ? TN : 1][4];
    if constexpr (!SINGLE_SLAB && !TOTAL_IN_SMEM) {
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt)
            total_reg[tt][0] = total_reg[tt][1] = total_reg[tt][2] = total_reg[tt][3] = 0.0f;
    }

    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_s_base = (size_t)tile * n_groups * 8 + r;
    const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;

    for (int slab = 0; slab < slab_lim; ++slab) {
        float f_acc[TN][4];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt)
            f_acc[tt][0] = f_acc[tt][1] = f_acc[tt][2] = f_acc[tt][3] = 0.0f;

        const int g_beg = slab * gps;
        const int g0 = g_beg + g_lo;
        const int g1 = g_beg + g_hi;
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

                int d[TN][4];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt)
                    d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = MAGIC_I;

                const size_t xq_g_base = (size_t)g * total_nt * 256 + lane;
                #define WS_TC_MMA(w_lo, w_hi, kc) do { \
                    uint32_t a0 = ((w_lo) << 4) & 0xF0F0F0F0u; \
                    uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                    uint32_t a2 = ((w_hi) << 4) & 0xF0F0F0F0u; \
                    uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                    for (int tt = 0; tt < TN; ++tt) { \
                        uint2 bv = xq[xq_g_base + (size_t)tt * 256 + (kc) * 32]; \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                            : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                        ); \
                    } \
                } while (0)
                WS_TC_MMA(q0.x, q0.y, 0); WS_TC_MMA(q0.z, q0.w, 1);
                WS_TC_MMA(q1.x, q1.y, 2); WS_TC_MMA(q1.z, q1.w, 3);
                WS_TC_MMA(q2.x, q2.y, 4); WS_TC_MMA(q2.z, q2.w, 5);
                WS_TC_MMA(q3.x, q3.y, 6); WS_TC_MMA(q3.z, q3.w, 7);
                #undef WS_TC_MMA

                const uint32_t sp = S[tile_s_base + (size_t)g * 8];
                const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const int tok0 = tt * 8 + 2 * c;
                    const float2 rg = *reinterpret_cast<const float2*>(&ratios[(size_t)g * m_pad + tok0]);
                    f_acc[tt][0] = fmaf(__int_as_float(d[tt][0]) - MAGIC_F, __fmul_rn(rg.x, sf.x), f_acc[tt][0]);
                    f_acc[tt][1] = fmaf(__int_as_float(d[tt][1]) - MAGIC_F, __fmul_rn(rg.y, sf.x), f_acc[tt][1]);
                    f_acc[tt][2] = fmaf(__int_as_float(d[tt][2]) - MAGIC_F, __fmul_rn(rg.x, sf.y), f_acc[tt][2]);
                    f_acc[tt][3] = fmaf(__int_as_float(d[tt][3]) - MAGIC_F, __fmul_rn(rg.y, sf.y), f_acc[tt][3]);
                }
            }
        }

        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            s_part[warp][tt][lane] = make_uint4(
                __float_as_uint(f_acc[tt][0]),
                __float_as_uint(f_acc[tt][1]),
                __float_as_uint(f_acc[tt][2]),
                __float_as_uint(f_acc[tt][3])
            );
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int q = 1; q < NWARPS; ++q) {
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const uint4 v = s_part[q][tt][lane];
                    f_acc[tt][0] += __uint_as_float(v.x);
                    f_acc[tt][1] += __uint_as_float(v.y);
                    f_acc[tt][2] += __uint_as_float(v.z);
                    f_acc[tt][3] += __uint_as_float(v.w);
                }
            }
            const size_t z_base = ((size_t)tile * n_slabs + slab) * 64 + lane;
            const size_t sums_slab_base = (size_t)slab * total_nt * 64 + lane;
            float z[TN][4];
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt)
                z[tt][0] = z[tt][1] = z[tt][2] = z[tt][3] = 0.0f;

            for (int kh = 0; kh < n_kh; ++kh) {
                const uint4 zm = Z[z_base + kh * 32];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    const uint2 sb = sums[sums_slab_base + (size_t)tt * 64 + kh * 32];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(z[tt][0]), "+f"(z[tt][1]), "+f"(z[tt][2]), "+f"(z[tt][3])
                        : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                    );
                }
            }

            const size_t sc_base = (size_t)slab * m_pad;
            const int row0 = tile * 16 + r;
            [[maybe_unused]] const int row1 = row0 + 8;
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const int tok0 = tt * 8 + 2 * c;
                const float2 sc = *reinterpret_cast<const float2*>(&scales[sc_base + tok0]);
                if constexpr (SINGLE_SLAB) {
                    if (tok0 < M) {
                        Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[tt][0] - z[tt][0]) * sc.x);
                        Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[tt][2] - z[tt][2]) * sc.x);
                    }
                    if (tok0 + 1 < M) {
                        Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((f_acc[tt][1] - z[tt][1]) * sc.y);
                        Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((f_acc[tt][3] - z[tt][3]) * sc.y);
                    }
                } else if constexpr (TOTAL_IN_SMEM) {
                    const float4 prev = (slab == 0) ? make_float4(0.f, 0.f, 0.f, 0.f) : s_total[tt][lane];
                    const float4 cur = make_float4(
                        fmaf(f_acc[tt][0] - z[tt][0], sc.x, prev.x),
                        fmaf(f_acc[tt][1] - z[tt][1], sc.y, prev.y),
                        fmaf(f_acc[tt][2] - z[tt][2], sc.x, prev.z),
                        fmaf(f_acc[tt][3] - z[tt][3], sc.y, prev.w)
                    );
                    if (slab + 1 < slab_lim) {
                        s_total[tt][lane] = cur;
                    } else {
                        if (tok0 < M) {
                            Y[(size_t)tok0 * rows + row0] = __float2half(cur.x);
                            Y[(size_t)tok0 * rows + row1] = __float2half(cur.z);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(cur.y);
                            Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(cur.w);
                        }
                    }
                } else {
                    total_reg[tt][0] = fmaf(f_acc[tt][0] - z[tt][0], sc.x, total_reg[tt][0]);
                    total_reg[tt][1] = fmaf(f_acc[tt][1] - z[tt][1], sc.y, total_reg[tt][1]);
                    total_reg[tt][2] = fmaf(f_acc[tt][2] - z[tt][2], sc.x, total_reg[tt][2]);
                    total_reg[tt][3] = fmaf(f_acc[tt][3] - z[tt][3], sc.y, total_reg[tt][3]);
                }
            }
        }
        if constexpr (!SINGLE_SLAB) {
            if (slab + 1 < slab_lim) __syncthreads();
        }
    }

    if constexpr (!SINGLE_SLAB && !TOTAL_IN_SMEM) {
        if (warp == 0) {
            const int row0 = tile * 16 + r;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const int tok0 = tt * 8 + 2 * c;
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half(total_reg[tt][0]);
                    Y[(size_t)tok0 * rows + row1] = __float2half(total_reg[tt][2]);
                }
                if (tok0 + 1 < M) {
                    Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(total_reg[tt][1]);
                    Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(total_reg[tt][3]);
                }
            }
        }
    }
}

template <int TN>
static inline void launch_warpsplit(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, cudaStream_t stream
) {
    if (n_slabs == 1) {
        gemm_q4g256_tc_warpsplit_kernel<4, TN, true><<<n_tiles, 128, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    } else {
        gemm_q4g256_tc_warpsplit_kernel<4, TN, false><<<n_tiles, 128, 0, stream>>>(
            (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
            (const uint2*)xq, ratios, scales, (const uint2*)sums,
            (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
        );
    }
}

// ============================================================================
// 2E. A4: Persistent QEngine-Style Prefill Chunk Kernel (sm_86)
//     - 8-stage cp.async.cg ring + mbarrier full/empty (0 __syncthreads() in group loop!)
//     - ROWS=256 (RW=4,TW=2,MR=4,NT=4, 98,448B dyn SMEM) for large N (gu)
//     - ROWS=128 (RW=2,TW=4,MR=4,NT=2, 65,680B dyn SMEM) for small N / tail removal (down/wo/qkvg)
//     - Self-resetting atomicInc ticket + QEngine `stay` L2 unit order
// ============================================================================
__device__ __forceinline__ uint32_t chunk_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void chunk_cp16_pred(uint32_t s, const void* g, bool valid) {
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ uint4 chunk_lds4(uint32_t s) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s));
    return v;
}
__device__ __forceinline__ uint2 chunk_lds2(uint32_t s) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(s));
    return v;
}
__device__ __forceinline__ void chunk_bar_init(uint32_t a, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void chunk_bar_wait(uint32_t a, uint32_t par) {
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(ok) : "r"(a), "r"(par) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void chunk_bar_arrive(uint32_t a) {
    [[maybe_unused]] unsigned long long z;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(z) : "r"(a) : "memory");
}
__device__ __forceinline__ void chunk_bar_arrive_lane0(uint32_t a, int lane) {
    [[maybe_unused]] unsigned long long z;
    asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, 0; @p mbarrier.arrive.shared.b64 %0, [%1]; }\n"
        : "=l"(z) : "r"(a), "r"(lane) : "memory");
}
__device__ __forceinline__ void chunk_bar_sent(uint32_t a) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}

template <int RW, int TW, int MR, int NT, bool MULTI_SLAB, bool USE_WS>
__global__ void __launch_bounds__(256, 1)
gemm_q4g256_tc_chunk_kernel(
    const uint4* __restrict__ W,
    const uint32_t* __restrict__ S,
    const uint4* __restrict__ Z,
    const uint2* __restrict__ xq,
    const float* __restrict__ ratios,
    const float* __restrict__ scales,
    const uint2* __restrict__ sums,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    unsigned* __restrict__ ticket, float* __restrict__ ws,
    int n_units, int nrb, int ntb, int stay
) {
    static_assert(RW * TW == 8 && TW * NT == 8, "Chunk CTA must be 8 warps x 64 tokens");
    constexpr int CTA_TILES = RW * MR;
    constexpr int WB = CTA_TILES * 512;
    constexpr int XB = 8 * 512;
    constexpr int ST = WB + XB;
    constexpr int NS = 8;
    constexpr int MAGIC_I = 0x4B400000;
    constexpr float MAGIC_F = 12582912.0f;

    extern __shared__ __align__(128) char sm[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rw   = warp / TW;
    const int tw   = warp % TW;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const uint32_t s0    = chunk_smem_addr(sm);
    const uint32_t full  = s0 + NS * ST;
    const uint32_t empty = full + NS * 8;

    __shared__ int s_unit;
    for (;;) {
        if (tid == 0) s_unit = (int)atomicInc(ticket, (unsigned)(n_units + gridDim.x - 1));
        __syncthreads();
        const int unit = s_unit;
        if (unit >= n_units) break;

        const int grp = unit / (stay * nrb);
        const int gsz = (stay < ntb - grp * stay) ? stay : (ntb - grp * stay);
        const int ix = unit - grp * stay * nrb;
        const int row_blk = ix / gsz;
        const int tok_blk = grp * stay + ix % gsz;
        const int total_nt = m_pad >> 3;
        const int tok_nt0 = tok_blk * 8;
        const int tile0 = row_blk * CTA_TILES;

        if (tid == 0) {
            for (int i = 0; i < NS; ++i) {
                chunk_bar_init(full + i * 8, 256);
                chunk_bar_init(empty + i * 8, 8);
            }
        }
        __syncthreads();

        const int NK = n_groups * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;
        auto issue = [&](int k) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            const int g = k >> 2, k4 = k & 3;
            #pragma unroll
            for (int u = 0; u < CTA_TILES / 8; ++u) {
                const int idx = tid + u * 256;
                const int tl = idx >> 5, ln = idx & 31;
                const uint4* src = W + (((size_t)(tile0 + tl) * n_groups + g) * 4 + k4) * 32 + ln;
                chunk_cp16_pred(d + idx * 16, src, true);
            }
            {
                const int nt_l = tid >> 5, j = tid & 31;
                const int kc2 = j >> 4, l2 = (j & 15) * 2;
                const int nt = tok_nt0 + nt_l;
                const bool nt_ok = (nt < total_nt);
                const uint2* src = nt_ok ? (xq + ((size_t)g * total_nt + nt) * 256 + (2 * k4 + kc2) * 32 + l2) : xq;
                chunk_cp16_pred(d + WB + nt_l * 512 + kc2 * 256 + l2 * 8, src, nt_ok);
            }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
        };

        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) issue(k);

        [[maybe_unused]] float total_reg[(MULTI_SLAB && !USE_WS) ? MR : 1][(MULTI_SLAB && !USE_WS) ? NT : 1][4];
        if constexpr (MULTI_SLAB && !USE_WS) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    total_reg[rr][n][0] = total_reg[rr][n][1] = total_reg[rr][n][2] = total_reg[rr][n][3] = 0.0f;
        }
        [[maybe_unused]] float* const my_ws = (MULTI_SLAB && USE_WS)
            ? (ws + ((size_t)blockIdx.x * 256 + tid) * (MR * NT * 4))
            : nullptr;

        const int slab_lim = MULTI_SLAB ? n_slabs : 1;
        const int n_kh = (gps + 15) >> 4;

        for (int slab = 0; slab < slab_lim; ++slab) {
            const int g_beg = slab * gps;
            const int g_end = g_beg + gps;
            float f_acc[MR][NT][4];
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    f_acc[rr][n][0] = f_acc[rr][n][1] = f_acc[rr][n][2] = f_acc[rr][n][3] = 0.0f;

            for (int g = g_beg; g < g_end; ++g) {
                uint32_t sp[MR];
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr)
                    sp[rr] = S[((size_t)(tile0 + rw * MR + rr) * n_groups + g) * 8 + r];
                float2 rg[NT];
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    rg[n] = (tok0 < m_pad)
                        ? *reinterpret_cast<const float2*>(&ratios[(size_t)g * m_pad + tok0])
                        : make_float2(0.0f, 0.0f);
                }

                uint32_t d[MR][NT][4];
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr)
                    #pragma unroll
                    for (int n = 0; n < NT; ++n)
                        d[rr][n][0] = d[rr][n][1] = d[rr][n][2] = d[rr][n][3] = MAGIC_I;

                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    chunk_bar_wait(full + ci * 8, cs & 1);
                    const uint32_t so = ci * ST;
                    uint4 w[MR];
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr)
                        w[rr] = chunk_lds4(s0 + so + (rw * MR + rr) * 512 + lane * 16);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 bv[NT];
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            const int nt_l = tw * NT + n;
                            bv[n] = chunk_lds2(s0 + so + WB + nt_l * 512 + h * 256 + lane * 8);
                        }
                        #pragma unroll
                        for (int rr = 0; rr < MR; ++rr) {
                            const uint32_t wl = (h == 0) ? w[rr].x : w[rr].z;
                            const uint32_t wh = (h == 0) ? w[rr].y : w[rr].w;
                            uint32_t a0 = (wl << 4) & 0xF0F0F0F0u, a1 = wl & 0xF0F0F0F0u;
                            uint32_t a2 = (wh << 4) & 0xF0F0F0F0u, a3 = wh & 0xF0F0F0F0u;
                            #pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                    : "+r"(d[rr][n][0]), "+r"(d[rr][n][1]), "+r"(d[rr][n][2]), "+r"(d[rr][n][3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv[n].x), "r"(bv[n].y)
                                );
                            }
                        }
                    }
                    if (lane == 0) chunk_bar_arrive(empty + ci * 8);
                    if (++ci == NS) { ci = 0; cs++; }
                    const int next_k = g * 4 + k4 + NS - 1;
                    if (next_k < NK) issue(next_k);
                }

                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp[rr]));
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        f_acc[rr][n][0] = fmaf(__int_as_float(d[rr][n][0]) - MAGIC_F, __fmul_rn(rg[n].x, sf.x), f_acc[rr][n][0]);
                        f_acc[rr][n][1] = fmaf(__int_as_float(d[rr][n][1]) - MAGIC_F, __fmul_rn(rg[n].y, sf.x), f_acc[rr][n][1]);
                        f_acc[rr][n][2] = fmaf(__int_as_float(d[rr][n][2]) - MAGIC_F, __fmul_rn(rg[n].x, sf.y), f_acc[rr][n][2]);
                        f_acc[rr][n][3] = fmaf(__int_as_float(d[rr][n][3]) - MAGIC_F, __fmul_rn(rg[n].y, sf.y), f_acc[rr][n][3]);
                    }
                }
            }

            float z[MR][NT][4];
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    z[rr][n][0] = z[rr][n][1] = z[rr][n][2] = z[rr][n][3] = 0.0f;

            for (int kh = 0; kh < n_kh; ++kh) {
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const int tile = tile0 + rw * MR + rr;
                    const uint4 zm = Z[((size_t)tile * n_slabs + slab) * 64 + kh * 32 + lane];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int nt = tok_nt0 + tw * NT + n;
                        if (nt >= total_nt) continue;
                        const uint2 sb = sums[((size_t)slab * total_nt + nt) * 64 + kh * 32 + lane];
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(z[rr][n][0]), "+f"(z[rr][n][1]), "+f"(z[rr][n][2]), "+f"(z[rr][n][3])
                            : "r"(zm.x), "r"(zm.y), "r"(zm.z), "r"(zm.w), "r"(sb.x), "r"(sb.y)
                        );
                    }
                }
            }

            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                const float2 sc = (tok0 < m_pad)
                    ? *reinterpret_cast<const float2*>(&scales[(size_t)slab * m_pad + tok0])
                    : make_float2(0.0f, 0.0f);
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    if constexpr (!MULTI_SLAB) {
                        const int tile = tile0 + rw * MR + rr;
                        const int row0 = tile * 16 + r;
                        const int row1 = row0 + 8;
                        if (tok0 < M) {
                            Y[(size_t)tok0 * rows + row0] = __float2half((f_acc[rr][n][0] - z[rr][n][0]) * sc.x);
                            Y[(size_t)tok0 * rows + row1] = __float2half((f_acc[rr][n][2] - z[rr][n][2]) * sc.x);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((f_acc[rr][n][1] - z[rr][n][1]) * sc.y);
                            Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((f_acc[rr][n][3] - z[rr][n][3]) * sc.y);
                        }
                    } else if constexpr (USE_WS) {
                        const int off = (rr * NT + n) * 4;
                        float t0 = fmaf(f_acc[rr][n][0] - z[rr][n][0], sc.x, slab ? my_ws[off + 0] : 0.0f);
                        float t1 = fmaf(f_acc[rr][n][1] - z[rr][n][1], sc.y, slab ? my_ws[off + 1] : 0.0f);
                        float t2 = fmaf(f_acc[rr][n][2] - z[rr][n][2], sc.x, slab ? my_ws[off + 2] : 0.0f);
                        float t3 = fmaf(f_acc[rr][n][3] - z[rr][n][3], sc.y, slab ? my_ws[off + 3] : 0.0f);
                        if (slab + 1 < n_slabs) {
                            my_ws[off + 0] = t0; my_ws[off + 1] = t1;
                            my_ws[off + 2] = t2; my_ws[off + 3] = t3;
                        } else {
                            const int tile = tile0 + rw * MR + rr;
                            const int row0 = tile * 16 + r;
                            const int row1 = row0 + 8;
                            if (tok0 < M) {
                                Y[(size_t)tok0 * rows + row0] = __float2half(t0);
                                Y[(size_t)tok0 * rows + row1] = __float2half(t2);
                            }
                            if (tok0 + 1 < M) {
                                Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(t1);
                                Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(t3);
                            }
                        }
                    } else {
                        total_reg[rr][n][0] = fmaf(f_acc[rr][n][0] - z[rr][n][0], sc.x, total_reg[rr][n][0]);
                        total_reg[rr][n][1] = fmaf(f_acc[rr][n][1] - z[rr][n][1], sc.y, total_reg[rr][n][1]);
                        total_reg[rr][n][2] = fmaf(f_acc[rr][n][2] - z[rr][n][2], sc.x, total_reg[rr][n][2]);
                        total_reg[rr][n][3] = fmaf(f_acc[rr][n][3] - z[rr][n][3], sc.y, total_reg[rr][n][3]);
                    }
                }
            }
        }

        if constexpr (MULTI_SLAB && !USE_WS) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    const int tile = tile0 + rw * MR + rr;
                    const int row0 = tile * 16 + r;
                    const int row1 = row0 + 8;
                    if (tok0 < M) {
                        Y[(size_t)tok0 * rows + row0] = __float2half(total_reg[rr][n][0]);
                        Y[(size_t)tok0 * rows + row1] = __float2half(total_reg[rr][n][2]);
                    }
                    if (tok0 + 1 < M) {
                        Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(total_reg[rr][n][1]);
                        Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(total_reg[rr][n][3]);
                    }
                }
        }
        __syncthreads();
    }
}

#include <cstdio>
#include <cstdlib>

static unsigned* g_q4tc_ticket = nullptr;
static float*    g_q4tc_ws     = nullptr;
static int       g_q4tc_sms    = 0;

static inline void q4tc_check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FATAL CUDA error in %s: %s (%d)\n", what, cudaGetErrorString(err), (int)err);
        std::abort();
    }
}

template <int RW, int TW, int MR, int NT, bool MULTI_SLAB, bool USE_WS>
static void launch_chunk_variant(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int cols, int n_groups, int n_slabs, int gps, int m_pad,
    int total_nt, int n_tiles, cudaStream_t stream
) {
    constexpr int CTA_TILES = RW * MR;
    constexpr int ST = CTA_TILES * 512 + 8 * 512;
    constexpr int SMEM_BYTES = 8 * ST + 16 + 2 * 8 * 8;
    auto* k = gemm_q4g256_tc_chunk_kernel<RW, TW, MR, NT, MULTI_SLAB, USE_WS>;

    static bool attr_set = false;
    if (!attr_set) {
        q4tc_check_cuda(
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES),
            "cudaFuncSetAttribute(gemm_q4g256_tc_chunk_kernel)"
        );
        attr_set = true;
    }
    if (g_q4tc_sms == 0) {
        int dev = 0;
        q4tc_check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
        int sms = 0;
        q4tc_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount");
        g_q4tc_sms = (sms > 0) ? sms : 82;
    }
    if (!g_q4tc_ticket) {
        q4tc_check_cuda(cudaMalloc(&g_q4tc_ticket, sizeof(unsigned)), "cudaMalloc(g_q4tc_ticket)");
        q4tc_check_cuda(cudaMemsetAsync(g_q4tc_ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_q4tc_ticket)");
    }
    if constexpr (MULTI_SLAB && USE_WS) {
        if (!g_q4tc_ws) {
            const size_t ws_bytes = (size_t)g_q4tc_sms * 256 * 64 * sizeof(float);
            q4tc_check_cuda(cudaMalloc(&g_q4tc_ws, ws_bytes), "cudaMalloc(g_q4tc_ws)");
        }
    }

    const int nrb = n_tiles / CTA_TILES;
    const int ntb = (total_nt + 7) / 8;
    const int n_units = nrb * ntb;
    const int grid = (n_units < g_q4tc_sms) ? n_units : g_q4tc_sms;
    const int fit = (int)(3500000ULL / ((size_t)64 * (size_t)cols));
    const int stay = (fit >= 4 && fit < ntb) ? fit : ntb;

    k<<<grid, 256, SMEM_BYTES, stream>>>(
        (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
        (const uint2*)xq, ratios, scales, (const uint2*)sums,
        (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad,
        g_q4tc_ticket, g_q4tc_ws, n_units, nrb, ntb, stay
    );
    q4tc_check_cuda(cudaGetLastError(), "gemm_q4g256_tc_chunk_kernel launch");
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
    static int chunk_enabled = -1;
    static int chunk_multislab = -1;
    if (chunk_enabled < 0) {
        const char* e = getenv("GLIMMER_PREFILL_CHUNK");
        chunk_enabled = (e && e[0] == '0') ? 0 : 1;
        const char* m = getenv("GLIMMER_PREFILL_CHUNK_MULTISLAB");
        chunk_multislab = (m && m[0] == '1') ? 1 : 0;
    }

    const int n_groups = cols / GL_GROUP;
    const int n_tiles = rows / 16;

    if (M == 1) {
        if (n_tiles <= 600) {
            gemv_q4g256_dp4a_warpsplit_kernel<4><<<n_tiles, 128, 0, stream>>>(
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
        if (n_tiles <= 600) launch_warpsplit<1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        else                launch_smallm<4, 1>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
    } else if (total_nt == 2) {
        if (n_tiles <= 600) launch_warpsplit<2>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        else                launch_smallm<4, 2>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
    } else if (total_nt <= 4) {
        if (total_nt == 4) {
            if (n_tiles <= 600) launch_warpsplit<4>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
            else                launch_smallm<4, 4>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        } else if (n_tiles <= 600) {
            launch_warpsplit<3>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        } else {
            launch_smallm<4, 3>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        }
    } else if (total_nt <= 12) {
        // M = 33..96 (M=64 bursts & N=40..64 batched decode!)
        if (n_slabs == 1) {
            if (n_tiles <= 600) {
                constexpr int WARPS = 8, TN = 4;
                dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
                gemm_q4g256_tc_fast_kernel<WARPS, TN, true, true, 2, true><<<grid, WARPS * 32, 0, stream>>>(
                    (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                    (const uint2*)xq, ratios, scales, (const uint2*)sums,
                    (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
                );
            } else {
                constexpr int WARPS = 8, TN = 8;
                dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
                gemm_q4g256_tc_fast_kernel<WARPS, TN, true, true, 2, false><<<grid, WARPS * 32, 0, stream>>>(
                    (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                    (const uint2*)xq, ratios, scales, (const uint2*)sums,
                    (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
                );
            }
        } else {
            constexpr int WARPS = 4, TN = 4;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            gemm_q4g256_tc_fast_kernel<WARPS, TN, false, true, 3, true><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint2*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
            );
        }
    } else {
        // M >= 97 (Prefill M=128..2048):
        //   A4 Persistent Chunk Kernel when M >= 128, rows % 128 == 0, and single-slab (ffn_gu 192.8 TOPS, qkvg, wo):
        //     - For n_slabs > 1 (ffn_down), A1 <4,8,false,false,2,true> at M >= 256 beats ROWS=128 multi-slab
        //       (55.52 ms vs 60.26 ms); multi-slab chunk remains explicitly selectable via GLIMMER_PREFILL_CHUNK_MULTISLAB=1.
        if (chunk_enabled && M >= 128 && (rows % 128 == 0) && (n_slabs == 1 || chunk_multislab)) {
            if ((rows % 256 == 0) && rows > 8704) {
                if (n_slabs == 1) {
                    launch_chunk_variant<4, 2, 4, 4, false, false>(
                        W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream
                    );
                } else {
                    launch_chunk_variant<4, 2, 4, 4, true, true>(
                        W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream
                    );
                }
            } else {
                if (n_slabs == 1) {
                    launch_chunk_variant<2, 4, 4, 2, false, false>(
                        W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream
                    );
                } else {
                    launch_chunk_variant<2, 4, 4, 2, true, false>(
                        W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream
                    );
                }
            }
            return;
        }

        if (n_slabs == 1) {
            constexpr int WARPS = 8, TN = 8;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            if (M >= 768) {
                gemm_q4g256_tc_fast_kernel<WARPS, TN, true, false, 2, false><<<grid, WARPS * 32, 0, stream>>>(
                    (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                    (const uint2*)xq, ratios, scales, (const uint2*)sums,
                    (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
                );
            } else {
                gemm_q4g256_tc_fast_kernel<WARPS, TN, true, true, 2, false><<<grid, WARPS * 32, 0, stream>>>(
                    (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                    (const uint2*)xq, ratios, scales, (const uint2*)sums,
                    (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
                );
            }
        } else if (M >= 256) {
            constexpr int WARPS = 4, TN = 8;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            gemm_q4g256_tc_fast_kernel<WARPS, TN, false, false, 2, true><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint2*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
            );
        } else {
            constexpr int WARPS = 8, TN = 4;
            dim3 grid((total_nt + TN - 1) / TN, (n_tiles + WARPS - 1) / WARPS);
            gemm_q4g256_tc_fast_kernel<WARPS, TN, false, false, 2, true><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint32_t*)S, (const uint4*)Z,
                (const uint2*)xq, ratios, scales, (const uint2*)sums,
                (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad
            );
        }
    }
}

extern "C" void glimmer_q4tc_matmul_chunk_ws(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y,
    int M, int rows, int cols, int n_slabs, int gps, int m_pad,
    cudaStream_t stream
) {
    const int n_groups = cols / GL_GROUP;
    const int n_tiles  = rows / 16;
    const int total_nt = m_pad / 8;
    launch_chunk_variant<4, 2, 4, 4, true, true>(
        W, S, Z, xq, ratios, scales, sums, Y,
        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream
    );
}

// ============================================================================
// QEngine-Format (Q4TC-QE) Kernels: Single-Pass (Zero Slabs/Z-MMA), Exact Int32 Term Accumulation
//   W    : [n_tiles][n_groups][4 k4][32 lanes][16 B] (lo=q 0..15, hi=q^8)
//   OS   : [n_tiles][n_groups][8 r8][uint2 {half2(o_lo,s_lo'), half2(o_hi,s_hi')}]
//   GRID : [rows] f32 per-row power-of-2 grid
//   xq   : [n_groups][n_tok_tiles][8 kc][32 lanes] uint2 (M==1: [n_groups][4 c][8 kc] uint4)
//   xs   : [n_groups][m_pad] int32 exact sum of quantized activations
//   sx   : [m_pad] float per-token activation scale
// ============================================================================
static constexpr uint32_t QE_MAGIC_U = 0x4B400000u;
static constexpr float    QE_MAGIC_F = 12582912.0f;

__device__ __forceinline__ uint32_t qe_term_u32(int mma_d, int xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf((float)xsum, o, (float)mma_d), sog, QE_MAGIC_F));
}
__device__ __forceinline__ uint32_t qe_term_f32(int mma_d, float xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf(xsum, o, (float)mma_d), sog, QE_MAGIC_F));
}

__device__ __forceinline__ half qe_glu_half(uint32_t fg, float grg, float sxg, uint32_t fu, float gru, float sxu) {
    const float g = (float)(int32_t)fg * (grg * sxg);
    const float u = (float)(int32_t)fu * (gru * sxu);
    const half gh = __float2half(g), uh = __float2half(u);
    const float gf = __half2float(gh), uf = __half2float(uh);
    return __float2half((gf / (1.0f + __expf(-gf))) * uf);
}

__device__ __forceinline__ half qe_glu_half_f(float fg, float grg, float sxg, float fu, float gru, float sxu) {
    const float g = fg * (grg * sxg);
    const float u = fu * (gru * sxu);
    const half gh = __float2half(g), uh = __float2half(u);
    const float gf = __half2float(gh), uf = __half2float(uh);
    return __float2half((gf / (1.0f + __expf(-gf))) * uf);
}

__device__ __forceinline__ void qe_glu_split_store_f(
    half* __restrict__ Y, int tok, int rows, int ffn_col,
    float fg, float grg, float sxg, float fu, float gru, float sxu
) {
    const int up_off = rows >> 1;
    Y[(size_t)tok * rows + ffn_col]          = __float2half(fg * (grg * sxg));
    Y[(size_t)tok * rows + up_off + ffn_col] = __float2half(fu * (gru * sxu));
}

// Deinterleaved GLU write for LoRA-capable ffn_gu: standard [M, 2*n_ff] layout (gate rows
// [0,n_ff), up rows [n_ff,2*n_ff)) identical to a non-interleaved pack so LoRA row slices
// apply directly and glimmer_swiglu_to_qe produces the exact same gated activations.
__device__ __forceinline__ void qe_glu_split_store(
    half* __restrict__ Y, int tok, int rows, int ffn_col,
    uint32_t fg, float grg, float sxg, uint32_t fu, float gru, float sxu
) {
    const int up_off = rows >> 1;
    Y[(size_t)tok * rows + ffn_col]          = __float2half((float)(int32_t)fg * (grg * sxg));
    Y[(size_t)tok * rows + up_off + ffn_col] = __float2half((float)(int32_t)fu * (gru * sxu));
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
gemv_q4tcqe_dp4a_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint4* __restrict__ xq_m1,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int rows, int n_groups, int m_pad, int glu
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= rows) return;

    const size_t tile_w_base  = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_os_base = (size_t)tile * n_groups * 8 + r;

    uint32_t f0 = (uint32_t)(-(int64_t)n_groups * (int64_t)QE_MAGIC_U);
    uint32_t f1 = f0;

    uint4 next0 = W[tile_w_base + 0];
    uint4 next1 = W[tile_w_base + 32];
    uint4 next2 = W[tile_w_base + 64];
    uint4 next3 = W[tile_w_base + 96];

    for (int g = 0; g < n_groups; ++g) {
        const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
        if (g + 1 < n_groups) {
            const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
            next0 = W[nw + 0];
            next1 = W[nw + 32];
            next2 = W[nw + 64];
            next3 = W[nw + 96];
        }

        const uint4* xg = xq_m1 + (size_t)g * 16 + c * 4;
        const uint4 x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];

        int d0 = 0, d1 = 0;
        #define QE_DP4A(w_val, x_val) do { \
            uint32_t a0 = (w_val) & 0x0F0F0F0Fu; \
            uint32_t a1 = (w_val) & 0xF0F0F0F0u; \
            d0 = __dp4a((int)a0, (int)(x_val), d0); \
            d1 = __dp4a((int)a1, (int)(x_val), d1); \
        } while (0)
        QE_DP4A(q0.x, x0.x); QE_DP4A(q0.y, x0.y); QE_DP4A(q0.z, x0.z); QE_DP4A(q0.w, x0.w);
        QE_DP4A(q1.x, x1.x); QE_DP4A(q1.y, x1.y); QE_DP4A(q1.z, x1.z); QE_DP4A(q1.w, x1.w);
        QE_DP4A(q2.x, x2.x); QE_DP4A(q2.y, x2.y); QE_DP4A(q2.z, x2.z); QE_DP4A(q2.w, x2.w);
        QE_DP4A(q3.x, x3.x); QE_DP4A(q3.y, x3.y); QE_DP4A(q3.z, x3.z); QE_DP4A(q3.w, x3.w);
        #undef QE_DP4A

        d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 1);

        if (c == 0) {
            const uint2 osv = OS[tile_os_base + (size_t)g * 8];
            const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
            const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
            const float xsv = xs[(size_t)g * m_pad];
            f0 += qe_term_f32(d0, xsv, os0.x, os0.y);
            f1 += qe_term_f32(d1, xsv, os1.x, os1.y);
        }
    }

    if (c == 0) {
        const float tok_sc = sx[0];
        const int base_row = tile * 16 + r;
        if (glu == 1) {
            Y[tile * 8 + r] = qe_glu_half(f0, GRID[base_row], tok_sc, f1, GRID[base_row + 8], tok_sc);
        } else if (glu == 2) {
            qe_glu_split_store(Y, 0, rows, tile * 8 + r, f0, GRID[base_row], tok_sc, f1, GRID[base_row + 8], tok_sc);
        } else {
            Y[base_row]     = __float2half((float)(int32_t)f0 * (GRID[base_row]     * tok_sc));
            Y[base_row + 8] = __float2half((float)(int32_t)f1 * (GRID[base_row + 8] * tok_sc));
        }
    }
}

template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
gemv_q4tcqe_dp4a_warpsplit_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint4* __restrict__ xq_m1,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int rows, int n_groups, int m_pad
) {
    const int tile = blockIdx.x;
    if (tile * 16 >= rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    __shared__ uint2 s_part[NWARPS][8];
    const size_t tile_w_base  = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_os_base = (size_t)tile * n_groups * 8 + r;
    const int g0 = (warp * n_groups) / NWARPS;
    const int g1 = ((warp + 1) * n_groups) / NWARPS;

    uint32_t f0 = (uint32_t)(-(int64_t)(g1 - g0) * (int64_t)QE_MAGIC_U);
    uint32_t f1 = f0;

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
            #define QE_WS_DP4A(w_val, x_val) do { \
                uint32_t a0 = (w_val) & 0x0F0F0F0Fu; \
                uint32_t a1 = (w_val) & 0xF0F0F0F0u; \
                d0 = __dp4a((int)a0, (int)(x_val), d0); \
                d1 = __dp4a((int)a1, (int)(x_val), d1); \
            } while (0)
            QE_WS_DP4A(q0.x, x0.x); QE_WS_DP4A(q0.y, x0.y); QE_WS_DP4A(q0.z, x0.z); QE_WS_DP4A(q0.w, x0.w);
            QE_WS_DP4A(q1.x, x1.x); QE_WS_DP4A(q1.y, x1.y); QE_WS_DP4A(q1.z, x1.z); QE_WS_DP4A(q1.w, x1.w);
            QE_WS_DP4A(q2.x, x2.x); QE_WS_DP4A(q2.y, x2.y); QE_WS_DP4A(q2.z, x2.z); QE_WS_DP4A(q2.w, x2.w);
            QE_WS_DP4A(q3.x, x3.x); QE_WS_DP4A(q3.y, x3.y); QE_WS_DP4A(q3.z, x3.z); QE_WS_DP4A(q3.w, x3.w);
            #undef QE_WS_DP4A

            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);

            if (c == 0) {
                const uint2 osv = OS[tile_os_base + (size_t)g * 8];
                const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
                const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
                const float xsv = xs[(size_t)g * m_pad];
                f0 += qe_term_f32(d0, xsv, os0.x, os0.y);
                f1 += qe_term_f32(d1, xsv, os1.x, os1.y);
            }
        }
    }
    if (c == 0) s_part[warp][r] = make_uint2(f0, f1);
    __syncthreads();

    if (warp == 0 && c == 0) {
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            const uint2 p = s_part[w][r];
            f0 += p.x;
            f1 += p.y;
        }
        const float tok_sc = sx[0];
        const int base_row = tile * 16 + r;
        Y[base_row]     = __float2half((float)(int32_t)f0 * (GRID[base_row]     * tok_sc));
        Y[base_row + 8] = __float2half((float)(int32_t)f1 * (GRID[base_row + 8] * tok_sc));
    }
}

template <int NWARPS, int TN>
__global__ void __launch_bounds__(NWARPS * 32)
gemm_q4tcqe_tc_warpsplit_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint2* __restrict__ xq,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int glu
) {
    __shared__ uint4 s_part[NWARPS][TN][32];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;

    const int total_nt = m_pad >> 3;
    const int g0 = (warp * n_groups) / NWARPS;
    const int g1 = ((warp + 1) * n_groups) / NWARPS;

    uint32_t f[TN][4];
    const uint32_t init_f = (uint32_t)(-(int64_t)(g1 - g0) * (int64_t)QE_MAGIC_U);
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt)
        f[tt][0] = f[tt][1] = f[tt][2] = f[tt][3] = init_f;

    const size_t tile_w_base  = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_os_base = (size_t)tile * n_groups * 8 + r;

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

            int d[TN][4];
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt)
                d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = 0;

            const size_t xq_g_base = (size_t)g * total_nt * 256 + lane;
            #define QE_WS_TC(w_lo, w_hi, kc) do { \
                uint32_t a0 = (w_lo) & 0x0F0F0F0Fu; \
                uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                uint32_t a2 = (w_hi) & 0x0F0F0F0Fu; \
                uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                for (int tt = 0; tt < TN; ++tt) { \
                    uint2 bv = xq[xq_g_base + (size_t)tt * 256 + (kc) * 32]; \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                        : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                    ); \
                } \
            } while (0)
            QE_WS_TC(q0.x, q0.y, 0); QE_WS_TC(q0.z, q0.w, 1);
            QE_WS_TC(q1.x, q1.y, 2); QE_WS_TC(q1.z, q1.w, 3);
            QE_WS_TC(q2.x, q2.y, 4); QE_WS_TC(q2.z, q2.w, 5);
            QE_WS_TC(q3.x, q3.y, 6); QE_WS_TC(q3.z, q3.w, 7);
            #undef QE_WS_TC

            const uint2 osv = OS[tile_os_base + (size_t)g * 8];
            const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
            const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const int tok0 = tt * 8 + 2 * c;
                const float2 xsv = *reinterpret_cast<const float2*>(&xs[(size_t)g * m_pad + tok0]);
                f[tt][0] += qe_term_f32(d[tt][0], xsv.x, os0.x, os0.y);
                f[tt][1] += qe_term_f32(d[tt][1], xsv.y, os0.x, os0.y);
                f[tt][2] += qe_term_f32(d[tt][2], xsv.x, os1.x, os1.y);
                f[tt][3] += qe_term_f32(d[tt][3], xsv.y, os1.x, os1.y);
            }
        }
    }

    #pragma unroll
    for (int tt = 0; tt < TN; ++tt) {
        s_part[warp][tt][lane] = make_uint4(f[tt][0], f[tt][1], f[tt][2], f[tt][3]);
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int q = 1; q < NWARPS; ++q) {
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const uint4 v = s_part[q][tt][lane];
                f[tt][0] += v.x; f[tt][1] += v.y;
                f[tt][2] += v.z; f[tt][3] += v.w;
            }
        }
        const int row0 = tile * 16 + r;
        const int row1 = row0 + 8;
        const float gr0 = GRID[row0];
        const float gr1 = GRID[row1];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            const int tok0 = tt * 8 + 2 * c;
            const float2 s2 = *reinterpret_cast<const float2*>(&sx[tok0]);
            if (glu == 1) {
                const int ffn_col = tile * 8 + r;
                if (tok0 < M) {
                    Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half(f[tt][0], gr0, s2.x, f[tt][2], gr1, s2.x);
                }
                if (tok0 + 1 < M) {
                    Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half(f[tt][1], gr0, s2.y, f[tt][3], gr1, s2.y);
                }
            } else if (glu == 2) {
                const int ffn_col = tile * 8 + r;
                if (tok0 < M) {
                    qe_glu_split_store(Y, tok0, rows, ffn_col, f[tt][0], gr0, s2.x, f[tt][2], gr1, s2.x);
                }
                if (tok0 + 1 < M) {
                    qe_glu_split_store(Y, tok0 + 1, rows, ffn_col, f[tt][1], gr0, s2.y, f[tt][3], gr1, s2.y);
                }
            } else {
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half((float)(int32_t)f[tt][0] * (gr0 * s2.x));
                    Y[(size_t)tok0 * rows + row1] = __float2half((float)(int32_t)f[tt][2] * (gr1 * s2.x));
                }
                if (tok0 + 1 < M) {
                    Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((float)(int32_t)f[tt][1] * (gr0 * s2.y));
                    Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((float)(int32_t)f[tt][3] * (gr1 * s2.y));
                }
            }
        }
    }
}

template <int WARPS, int TN>
__global__ void __launch_bounds__(WARPS * 32)
gemm_q4tcqe_tc_fast_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint2* __restrict__ xq,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int glu
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int nt_base = blockIdx.x * TN;
    const int tile    = blockIdx.y * WARPS + warp;
    const int total_nt = m_pad >> 3;
    const bool tile_ok = (tile < (rows >> 4));

    __shared__ uint2 smem_x[8][TN][32];

    uint32_t f[TN][4];
    const uint32_t init_f = (uint32_t)(-(int64_t)n_groups * (int64_t)QE_MAGIC_U);
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt)
        f[tt][0] = f[tt][1] = f[tt][2] = f[tt][3] = init_f;

    const size_t tile_w_base  = tile_ok ? ((size_t)tile * n_groups * 128 + lane) : 0;
    const size_t tile_os_base = tile_ok ? ((size_t)tile * n_groups * 8 + r) : 0;

    for (int g = 0; g < n_groups; ++g) {
        const size_t xq_g_base = (size_t)g * total_nt * 256;
        constexpr int TOTAL_U2 = 8 * TN * 32;
        for (int idx = tid; idx < TOTAL_U2; idx += WARPS * 32) {
            const int l = idx & 31;
            const int rem = idx >> 5;
            const int tt = rem % TN;
            const int kc = rem / TN;
            const int nt = nt_base + tt;
            if (M >= 128) {
                if (nt < total_nt) {
                    const uint4 q = reinterpret_cast<const uint4*>(xq)[((size_t)g * total_nt + nt) * 128 + (kc >> 1) * 32 + l];
                    smem_x[kc][tt][l] = (kc & 1) ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y);
                } else {
                    smem_x[kc][tt][l] = make_uint2(0, 0);
                }
            } else {
                smem_x[kc][tt][l] = (nt < total_nt) ? xq[xq_g_base + (size_t)nt * 256 + kc * 32 + l] : make_uint2(0, 0);
            }
        }
        __syncthreads();

        if (tile_ok) {
            const size_t nw = tile_w_base + (size_t)g * 128;
            const uint4 q0 = W[nw + 0];
            const uint4 q1 = W[nw + 32];
            const uint4 q2 = W[nw + 64];
            const uint4 q3 = W[nw + 96];

            int d[TN][4];
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt)
                d[tt][0] = d[tt][1] = d[tt][2] = d[tt][3] = 0;

            #define QE_FAST_TC(w_lo, w_hi, kc) do { \
                uint32_t a0 = (w_lo) & 0x0F0F0F0Fu; \
                uint32_t a1 = (w_lo) & 0xF0F0F0F0u; \
                uint32_t a2 = (w_hi) & 0x0F0F0F0Fu; \
                uint32_t a3 = (w_hi) & 0xF0F0F0F0u; \
                for (int tt = 0; tt < TN; ++tt) { \
                    uint2 bv = smem_x[(kc)][tt][lane]; \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                        : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                    ); \
                } \
            } while (0)
            QE_FAST_TC(q0.x, q0.y, 0); QE_FAST_TC(q0.z, q0.w, 1);
            QE_FAST_TC(q1.x, q1.y, 2); QE_FAST_TC(q1.z, q1.w, 3);
            QE_FAST_TC(q2.x, q2.y, 4); QE_FAST_TC(q2.z, q2.w, 5);
            QE_FAST_TC(q3.x, q3.y, 6); QE_FAST_TC(q3.z, q3.w, 7);
            #undef QE_FAST_TC

            const uint2 osv = OS[tile_os_base + (size_t)g * 8];
            const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
            const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                const int tok0 = (nt_base + tt) * 8 + 2 * c;
                const float2 xsv = (tok0 < m_pad)
                    ? *reinterpret_cast<const float2*>(&xs[(size_t)g * m_pad + tok0])
                    : make_float2(0.0f, 0.0f);
                f[tt][0] += qe_term_f32(d[tt][0], xsv.x, os0.x, os0.y);
                f[tt][1] += qe_term_f32(d[tt][1], xsv.y, os0.x, os0.y);
                f[tt][2] += qe_term_f32(d[tt][2], xsv.x, os1.x, os1.y);
                f[tt][3] += qe_term_f32(d[tt][3], xsv.y, os1.x, os1.y);
            }
        }
        __syncthreads();
    }

    if (tile_ok) {
        const int row0 = tile * 16 + r;
        const int row1 = row0 + 8;
        const float gr0 = GRID[row0];
        const float gr1 = GRID[row1];
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            const int tok0 = (nt_base + tt) * 8 + 2 * c;
            if (tok0 >= m_pad) continue;
            const float2 s2 = *reinterpret_cast<const float2*>(&sx[tok0]);
            if (glu == 1) {
                const int ffn_col = tile * 8 + r;
                if (tok0 < M) {
                    Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half(f[tt][0], gr0, s2.x, f[tt][2], gr1, s2.x);
                }
                if (tok0 + 1 < M) {
                    Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half(f[tt][1], gr0, s2.y, f[tt][3], gr1, s2.y);
                }
            } else if (glu == 2) {
                const int ffn_col = tile * 8 + r;
                if (tok0 < M) {
                    qe_glu_split_store(Y, tok0, rows, ffn_col, f[tt][0], gr0, s2.x, f[tt][2], gr1, s2.x);
                }
                if (tok0 + 1 < M) {
                    qe_glu_split_store(Y, tok0 + 1, rows, ffn_col, f[tt][1], gr0, s2.y, f[tt][3], gr1, s2.y);
                }
            } else {
                if (tok0 < M) {
                    Y[(size_t)tok0 * rows + row0] = __float2half((float)(int32_t)f[tt][0] * (gr0 * s2.x));
                    Y[(size_t)tok0 * rows + row1] = __float2half((float)(int32_t)f[tt][2] * (gr1 * s2.x));
                }
                if (tok0 + 1 < M) {
                    Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((float)(int32_t)f[tt][1] * (gr0 * s2.y));
                    Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((float)(int32_t)f[tt][3] * (gr1 * s2.y));
                }
            }
        }
    }
}

// ============================================================================
// QEngine-style Persistent Prefill Kernel (sm_86)
//   - 128x128 token/row tile: RW=4 row-warps x TW=2 token-warps, per warp MR=2 row tiles x NT=8 token groups
//   - 7-stage cp.async.cg ring (64 columns/stage) + mbarriers full/empty, 0 __syncthreads() in group loop
//   - Activation layout: uint4 [g][nt][4 k4][32 lanes] = two k32 B fragments per LDS.128
//   - Per-group scale/offset + activation sums staged via cp.async into a 4-slot SMEM record ring
//   - Precomputed rolling loader pointers (no address recomputation per stage)
//   - QEngine rgrp L2 unit order (groups of rgrp row blocks, token blocks outer)
// ============================================================================
__device__ __forceinline__ uint32_t qe_term_magic(uint32_t d, float xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf(xsum, o, __uint_as_float(d) - QE_MAGIC_F), sog, QE_MAGIC_F));
}

// Magic-biased mma.m16n8k32.s8.s8: first k32 chunk loads the magic bias directly through the
// C operand (no per-group 64-register d init MOVs); subsequent chunks accumulate in place.
__device__ __forceinline__ void qe_mma_magic_s8(
    uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, bool first, uint32_t magic
) {
    if (first) {
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(magic)
        );
    } else {
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

template <int RW, int TW, int MR, int NT, int NS>
__global__ void __launch_bounds__(256, 1)
gemm_q4tcqe_prefill_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint4* __restrict__ xq4,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work,
    int nrb, int ntb, int rgrp, int glu
) {
    static_assert(RW * TW == 8, "prefill CTA must be 8 warps");
    constexpr int CTA_TILES = RW * MR;
    constexpr int ROWS = CTA_TILES * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int NTC = TOK / 8;
    constexpr int WB = ROWS * 32;
    constexpr int XB = TOK * 64;
    constexpr int ST = WB + XB;
    constexpr int RB = ROWS * 4 + TOK * 4;
    constexpr int NRW = ROWS * 4 / 16;
    constexpr int NRX = TOK * 4 / 16;
    constexpr int NW = (WB / 16 + 255) / 256;
    constexpr int NX = (XB / 16 + 255) / 256;
    static_assert(NRW + NRX <= 256, "record copy threads exceed block");

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0 = chunk_smem_addr(sm);
    const uint32_t full = s0 + NS * ST;
    const uint32_t empty = full + NS * 8;
    const uint32_t rec = empty + NS * 8;

    __shared__ int s_work;
    __shared__ unsigned s_arr;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rw = warp / TW;
    const int tw = warp % TW;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int total_nt = m_pad >> 3;

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;

        int unit, g_beg, g_end;
        bool is_ksplit = false;
        int tail_i = 0, k_idx = 0;
        if (work_id < full_units) {
            unit = work_id;
            g_beg = 0;
            g_end = n_groups;
        } else {
            is_ksplit = true;
            k_idx = work_id - full_units;
            tail_i = k_idx / k_q;
            const int piece = k_idx - tail_i * k_q;
            unit = full_units + tail_i;
            g_beg = (piece * n_groups) / k_q;
            g_end = ((piece + 1) * n_groups) / k_q;
        }

        const int grp = unit / (rgrp * ntb);
        const int gsz = (rgrp < nrb - grp * rgrp) ? rgrp : (nrb - grp * rgrp);
        const int ix = unit - grp * rgrp * ntb;
        const int row_blk = grp * rgrp + ix % gsz;
        const int tok_blk = ix / gsz;
        const int tile0 = row_blk * CTA_TILES;
        const int tok_nt0 = tok_blk * NTC;

        if (tid == 0) {
            for (int i = 0; i < NS; ++i) {
                chunk_bar_init(full + i * 8, 256);
                chunk_bar_init(empty + i * 8, 8);
            }
        }
        __syncthreads();

        const int g_cnt = g_end - g_beg;
        const int NK = g_cnt * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;

        const uint4* wp[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = tid + u * 256;
            const int tl = idx >> 5, ln = idx & 31;
            wp[u] = W + ((size_t)(tile0 + tl) * n_groups + g_beg) * 128 + ln;
        }
        const uint4* xp[NX];
        bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int idx = tid + u * 256;
            const int nt_l = idx >> 5, ln = idx & 31;
            const int nt = tok_nt0 + nt_l;
            xok[u] = (nt < total_nt);
            xp[u] = xok[u] ? (xq4 + ((size_t)g_beg * total_nt + nt) * 128 + ln) : xq4;
        }
        int iss_kg = 0;
        const size_t xg_step = (size_t)total_nt * 128 - 96;

        auto issue = [&](int k4) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                chunk_cp16_pred(d + idx * 16, wp[u], true);
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) {
                const int idx = tid + u * 256;
                chunk_cp16_pred(d + WB + idx * 16, xp[u], xok[u]);
            }
            if (k4 == 0) {
                const int g = g_beg + iss_kg;
                const uint32_t rbase = rec + (iss_kg & 3) * RB;
                if (tid < NRW) {
                    const int tl = tid >> 2, part = tid & 3;
                    const uint2* src = OS + ((size_t)(tile0 + tl) * n_groups + g) * 8 + part * 2;
                    chunk_cp16_pred(rbase + tid * 16, src, true);
                } else if (tid < NRW + NRX) {
                    const int j = tid - NRW;
                    const int tok_abs = tok_blk * TOK + j * 4;
                    const bool ok = (tok_abs < m_pad);
                    const float* src = ok ? (xs + (size_t)g * m_pad + tok_abs) : xs;
                    chunk_cp16_pred(rbase + NRW * 16 + j * 16, src, ok);
                }
                iss_kg++;
            }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
            #pragma unroll
            for (int u = 0; u < NW; ++u) wp[u] += 32;
            if (k4 == 3) {
                #pragma unroll
                for (int u = 0; u < NX; ++u) xp[u] += xg_step;
            } else {
                #pragma unroll
                for (int u = 0; u < NX; ++u) xp[u] += 32;
            }
        };

        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) issue(k & 3);
        int k_issued = k_pref;

        float f[MR][NT][4];
        #pragma unroll
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                f[rr][n][0] = f[rr][n][1] = f[rr][n][2] = f[rr][n][3] = 0.0f;

        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            uint32_t d[MR][NT][4];

            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                chunk_bar_wait(full + ci * 8, cs & 1);
                const uint32_t so = ci * ST;
                uint32_t a0[MR][4], a1[MR][4];
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const uint4 w = chunk_lds4(s0 + so + (rw * MR + rr) * 512 + lane * 16);
                    a0[rr][0] = w.x & 0x0F0F0F0Fu; a0[rr][1] = w.x & 0xF0F0F0F0u;
                    a0[rr][2] = w.y & 0x0F0F0F0Fu; a0[rr][3] = w.y & 0xF0F0F0F0u;
                    a1[rr][0] = w.z & 0x0F0F0F0Fu; a1[rr][1] = w.z & 0xF0F0F0F0u;
                    a1[rr][2] = w.w & 0x0F0F0F0Fu; a1[rr][3] = w.w & 0xF0F0F0F0u;
                }
                uint4 bv_cur = chunk_lds4(s0 + so + WB + (tw * NT + 0) * 512 + lane * 16);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint4 bv = bv_cur;
                    if (n + 1 < NT) {
                        bv_cur = chunk_lds4(s0 + so + WB + (tw * NT + n + 1) * 512 + lane * 16);
                    }
                    const bool first_k = (k4 == 0);
                    const uint32_t magic_u = QE_MAGIC_U;
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr) {
                        qe_mma_magic_s8(
                            d[rr][n][0], d[rr][n][1], d[rr][n][2], d[rr][n][3],
                            a0[rr][0], a0[rr][1], a0[rr][2], a0[rr][3], bv.x, bv.y, first_k, magic_u
                        );
                        qe_mma_magic_s8(
                            d[rr][n][0], d[rr][n][1], d[rr][n][2], d[rr][n][3],
                            a1[rr][0], a1[rr][1], a1[rr][2], a1[rr][3], bv.z, bv.w, false, magic_u
                        );
                    }
                }
                chunk_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) { ci = 0; cs++; }
                if (k_issued < NK) { issue((k4 + NS - 1) & 3); ++k_issued; }
            }

            const uint32_t rbase = rec + (kg & 3) * RB;
            float xv0[NT], xv1[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int rel = (tw * NT + n) * 8 + 2 * c;
                const uint2 q = chunk_lds2(rbase + ROWS * 4 + rel * 4);
                xv0[n] = __uint_as_float(q.x);
                xv1[n] = __uint_as_float(q.y);
            }
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const uint2 osv = chunk_lds2(rbase + (rw * MR + rr) * 64 + r * 8);
                const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
                const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float x0 = xv0[n], x1 = xv1[n];
                    f[rr][n][0] = fmaf(fmaf(x0, os0.x, __uint_as_float(d[rr][n][0]) - QE_MAGIC_F), os0.y, f[rr][n][0]);
                    f[rr][n][1] = fmaf(fmaf(x1, os0.x, __uint_as_float(d[rr][n][1]) - QE_MAGIC_F), os0.y, f[rr][n][1]);
                    f[rr][n][2] = fmaf(fmaf(x0, os1.x, __uint_as_float(d[rr][n][2]) - QE_MAGIC_F), os1.y, f[rr][n][2]);
                    f[rr][n][3] = fmaf(fmaf(x1, os1.x, __uint_as_float(d[rr][n][3]) - QE_MAGIC_F), os1.y, f[rr][n][3]);
                }
            }
        }

        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                const float gr0 = __ldg(GRID + row0);
                const float gr1 = __ldg(GRID + row1);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    if (tok0 >= m_pad) continue;
                    const float2 s2 = __ldg(reinterpret_cast<const float2*>(sx + tok0));
                    if (glu == 1) {
                        const int ffn_col = tile * 8 + r;
                        if (tok0 < M) {
                            Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half_f(f[rr][n][0], gr0, s2.x, f[rr][n][2], gr1, s2.x);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half_f(f[rr][n][1], gr0, s2.y, f[rr][n][3], gr1, s2.y);
                        }
                    } else if (glu == 2) {
                        const int ffn_col = tile * 8 + r;
                        if (tok0 < M) {
                            qe_glu_split_store_f(Y, tok0, rows, ffn_col, f[rr][n][0], gr0, s2.x, f[rr][n][2], gr1, s2.x);
                        }
                        if (tok0 + 1 < M) {
                            qe_glu_split_store_f(Y, tok0 + 1, rows, ffn_col, f[rr][n][1], gr0, s2.y, f[rr][n][3], gr1, s2.y);
                        }
                    } else {
                        if (tok0 < M) {
                            Y[(size_t)tok0 * rows + row0] = __float2half(f[rr][n][0] * (gr0 * s2.x));
                            Y[(size_t)tok0 * rows + row1] = __float2half(f[rr][n][2] * (gr1 * s2.x));
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(f[rr][n][1] * (gr0 * s2.y));
                            Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(f[rr][n][3] * (gr1 * s2.y));
                        }
                    }
                }
            }
        } else {
            // Coalesced float4 workspace: [piece][MR*NT][256 threads] float4 (64 KB per piece)
            constexpr int NELEM = MR * NT;
            float4* ws4 = reinterpret_cast<float4*>(ws);
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int elem = rr * NT + n;
                    ws4[((size_t)k_idx * NELEM + elem) * 256 + tid] =
                        make_float4(f[rr][n][0], f[rr][n][1], f[rr][n][2], f[rr][n][3]);
                }
            __threadfence();
            __syncthreads();
            if (tid == 0) s_arr = atomicInc(&flags[tail_i], (unsigned)(k_q - 1));
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1)) {
                __threadfence();
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const int tile = tile0 + rw * MR + rr;
                    const int row0 = tile * 16 + r;
                    const int row1 = row0 + 8;
                    const float gr0 = __ldg(GRID + row0);
                    const float gr1 = __ldg(GRID + row1);
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                        if (tok0 >= m_pad) continue;
                        const int elem = rr * NT + n;
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int p = 0; p < k_q; ++p) {
                            const float4* p_ws = ws4 + ((size_t)(tail_i * k_q + p) * NELEM + elem) * 256 + tid;
                            const float4 v = __ldcg(p_ws);
                            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                        }
                        const float2 s2 = __ldg(reinterpret_cast<const float2*>(sx + tok0));
                        if (glu == 1) {
                            const int ffn_col = tile * 8 + r;
                            if (tok0 < M) {
                                Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half_f(acc.x, gr0, s2.x, acc.z, gr1, s2.x);
                            }
                            if (tok0 + 1 < M) {
                                Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half_f(acc.y, gr0, s2.y, acc.w, gr1, s2.y);
                            }
                        } else if (glu == 2) {
                            const int ffn_col = tile * 8 + r;
                            if (tok0 < M) {
                                qe_glu_split_store_f(Y, tok0, rows, ffn_col, acc.x, gr0, s2.x, acc.z, gr1, s2.x);
                            }
                            if (tok0 + 1 < M) {
                                qe_glu_split_store_f(Y, tok0 + 1, rows, ffn_col, acc.y, gr0, s2.y, acc.w, gr1, s2.y);
                            }
                        } else {
                            if (tok0 < M) {
                                Y[(size_t)tok0 * rows + row0] = __float2half(acc.x * (gr0 * s2.x));
                                Y[(size_t)tok0 * rows + row1] = __float2half(acc.z * (gr1 * s2.x));
                            }
                            if (tok0 + 1 < M) {
                                Y[(size_t)(tok0 + 1) * rows + row0] = __float2half(acc.y * (gr0 * s2.y));
                                Y[(size_t)(tok0 + 1) * rows + row1] = __float2half(acc.w * (gr1 * s2.y));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

static unsigned* g_qe_ticket = nullptr;
static unsigned* g_qe_flags  = nullptr;
static int32_t*  g_qe_ws     = nullptr;
static int       g_qe_sms    = 0;
static bool      g_qe_attr   = false;

extern "C" void glimmer_q4tcqe_init(cudaStream_t stream) {
    if (g_qe_sms == 0) {
        int dev = 0;
        q4tc_check_cuda(cudaGetDevice(&dev), "cudaGetDevice(q4tcqe)");
        int sms = 0;
        q4tc_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount(q4tcqe)");
        g_qe_sms = (sms > 0) ? sms : 82;
    }
    if (!g_qe_attr) {
        {
            constexpr int RW = 4, TW = 2, MR = 2, NT = 8, NS = 7;
            constexpr int CTA_TILES = RW * MR;
            constexpr int ROWS = CTA_TILES * 16;
            constexpr int TOK = TW * NT * 8;
            constexpr int ST = ROWS * 32 + TOK * 64;
            constexpr int RB = ROWS * 4 + TOK * 4;
            constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES),
                "cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel)"
            );
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
                "cudaFuncSetAttribute(carveout gemm_prefill)"
            );
            constexpr int RW2 = 4, TW2 = 2, MR2 = 4, NT2 = 4, NS2 = 7;
            constexpr int ROWS2 = RW2 * MR2 * 16;
            constexpr int TOK2 = TW2 * NT2 * 8;
            constexpr int ST2 = ROWS2 * 32 + TOK2 * 64;
            constexpr int RB2 = ROWS2 * 4 + TOK2 * 4;
            constexpr int SMEM2 = NS2 * ST2 + 2 * NS2 * 8 + 4 * RB2;
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW2, TW2, MR2, NT2, NS2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM2),
                "cudaFuncSetAttribute(prefill256)"
            );
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW2, TW2, MR2, NT2, NS2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
                "cudaFuncSetAttribute(carveout prefill256)"
            );
        }
        g_qe_attr = true;
    }
    if (!g_qe_ticket) {
        q4tc_check_cuda(cudaMalloc(&g_qe_ticket, sizeof(unsigned)), "cudaMalloc(g_qe_ticket)");
        q4tc_check_cuda(cudaMemsetAsync(g_qe_ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_ticket)");
    }
    if (!g_qe_flags) {
        q4tc_check_cuda(cudaMalloc(&g_qe_flags, (size_t)g_qe_sms * sizeof(unsigned)), "cudaMalloc(g_qe_flags)");
        q4tc_check_cuda(cudaMemsetAsync(g_qe_flags, 0, (size_t)g_qe_sms * sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_flags)");
    }
    if (!g_qe_ws) {
        // 512 K-slice workspace slots (64 KB each = 32 MiB) so wave-tail splitting can cover rem*k <= 512
        const size_t ws_bytes = (size_t)512 * 256 * 64 * sizeof(int32_t);
        q4tc_check_cuda(cudaMalloc(&g_qe_ws, ws_bytes), "cudaMalloc(g_qe_ws)");
    }
}

static void q4tcqe_matmul_impl(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream, int glu
) {
    const int n_groups = cols / GL_GROUP;
    const int n_tiles  = rows / 16;

    if (M == 1) {
        if (n_tiles <= 600 && glu == 0) {
            gemv_q4tcqe_dp4a_warpsplit_kernel<4><<<n_tiles, 128, 0, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint4*)xq, (const float*)xs, sx, (half*)Y,
                rows, n_groups, m_pad
            );
        } else {
            constexpr int WARPS = 8;
            const int grid = (n_tiles + WARPS - 1) / WARPS;
            gemv_q4tcqe_dp4a_kernel<WARPS><<<grid, WARPS * 32, 0, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint4*)xq, (const float*)xs, sx, (half*)Y,
                rows, n_groups, m_pad, glu
            );
        }
        q4tc_check_cuda(cudaGetLastError(), "gemv_q4tcqe launch");
        return;
    }

    const int total_nt = m_pad / 8;
    if (total_nt <= 4) {
        if (n_tiles <= 600) {
            if (total_nt == 1)      gemm_q4tcqe_tc_warpsplit_kernel<4, 1><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint2*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
            else if (total_nt == 2) gemm_q4tcqe_tc_warpsplit_kernel<4, 2><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint2*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
            else if (total_nt == 3) gemm_q4tcqe_tc_warpsplit_kernel<4, 3><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint2*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
            else                    gemm_q4tcqe_tc_warpsplit_kernel<4, 4><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint2*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
        } else {
            if (total_nt == 1)      { constexpr int W0=4,T0=1; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); gemm_q4tcqe_tc_fast_kernel<W0,T0><<<g,W0*32,0,stream>>>((const uint4*)W,(const uint2*)OS,(const float*)GRID,(const uint2*)xq,(const float*)xs,sx,(half*)Y,M,rows,n_groups,m_pad,glu); }
            else if (total_nt == 2) { constexpr int W0=4,T0=2; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); gemm_q4tcqe_tc_fast_kernel<W0,T0><<<g,W0*32,0,stream>>>((const uint4*)W,(const uint2*)OS,(const float*)GRID,(const uint2*)xq,(const float*)xs,sx,(half*)Y,M,rows,n_groups,m_pad,glu); }
            else if (total_nt == 3) { constexpr int W0=4,T0=3; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); gemm_q4tcqe_tc_fast_kernel<W0,T0><<<g,W0*32,0,stream>>>((const uint4*)W,(const uint2*)OS,(const float*)GRID,(const uint2*)xq,(const float*)xs,sx,(half*)Y,M,rows,n_groups,m_pad,glu); }
            else                    { constexpr int W0=4,T0=4; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); gemm_q4tcqe_tc_fast_kernel<W0,T0><<<g,W0*32,0,stream>>>((const uint4*)W,(const uint2*)OS,(const float*)GRID,(const uint2*)xq,(const float*)xs,sx,(half*)Y,M,rows,n_groups,m_pad,glu); }
        }
        q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe smallm launch");
        return;
    }

    static int qe_geom = -1;
    if (qe_geom < 0) {
        const char* e = getenv("GLIMMER_QE_GEOM");
        qe_geom = (e && e[0] == '2') ? 256 : 128;
    }
    const bool use_geom256 = (qe_geom == 256);
    const bool use_chunk = (M >= 128) && ((rows % (use_geom256 ? 256 : 128)) == 0);
    if (use_chunk) {
        if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
            if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
                q4tc_check_cuda(cudaErrorStreamCaptureInvalidated, "glimmer_q4tcqe_init must be called before CUDA graph capture");
            }
            glimmer_q4tcqe_init(stream);
        }
        const bool use256 = use_geom256;
        const int rows_sel = use256 ? 256 : 128;
        const int ntc_sel = use256 ? 8 : 16;
        const int ntb = (total_nt + ntc_sel - 1) / ntc_sel;
        const int max_k = ((n_groups / 2) < 16) ? (n_groups / 2) : 16;
        const int cta_tiles_sel = use256 ? 16 : 8;
        const int nrb = n_tiles / cta_tiles_sel;
        const int n_units = nrb * ntb;
        const int rem = n_units % g_qe_sms;
        int k_q = 1;
        if (rem > 0 && max_k >= 2) {
            const int full_rounds = (n_units - rem) / g_qe_sms;
            const double full_cost = (double)full_rounds * (double)n_groups;
            double best_cost = full_cost + (double)n_groups;   // k = 1
            for (int k = 2; k <= max_k; ++k) {
                if (rem * k > 512) break;
                const int piece_waves = (rem * k + g_qe_sms - 1) / g_qe_sms;
                const double piece_groups = (double)((n_groups + k - 1) / k) + 4.0;
                const double cost = full_cost + (double)piece_waves * piece_groups;
                if (cost < best_cost - 1e-9) {
                    best_cost = cost;
                    k_q = k;
                }
            }
        }
        static int qe_kq_env = -2, qe_rgrp_env = -2;
        if (qe_kq_env == -2) {
            const char* e = getenv("GLIMMER_QE_KQ");
            qe_kq_env = (e && e[0]) ? atoi(e) : -1;
            const char* r = getenv("GLIMMER_QE_RGRP");
            qe_rgrp_env = (r && r[0]) ? atoi(r) : -1;
        }
        if (qe_kq_env > 0 && rem > 0 && qe_kq_env <= 16) k_q = qe_kq_env;
        const int tail_cnt = (k_q > 1) ? rem : 0;
        const int full_units = n_units - tail_cnt;
        const int total_work = full_units + tail_cnt * k_q;
        const int grid = (total_work < g_qe_sms) ? total_work : g_qe_sms;
        int rgrp = (int)((3u << 20) / ((size_t)rows_sel * (size_t)cols / 2));
        if (qe_rgrp_env > 0) rgrp = qe_rgrp_env;
        if (use256) {
            constexpr int RW = 4, TW = 2, MR = 4, NT = 4, NS = 7;
            constexpr int ROWS = RW * MR * 16;
            constexpr int TOK = TW * NT * 8;
            constexpr int ST = ROWS * 32 + TOK * 64;
            constexpr int RB = ROWS * 4 + TOK * 4;
            constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
            gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint4*)xq, (const float*)xs, sx, (half*)Y,
                M, rows, n_groups, m_pad,
                g_qe_ticket, g_qe_flags, g_qe_ws,
                n_units, full_units, k_q, total_work,
                nrb, ntb, rgrp, glu
            );
        } else {
            constexpr int RW = 4, TW = 2, MR = 2, NT = 8, NS = 7;
            constexpr int ROWS = RW * MR * 16;
            constexpr int TOK = TW * NT * 8;
            constexpr int ST = ROWS * 32 + TOK * 64;
            constexpr int RB = ROWS * 4 + TOK * 4;
            constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
            gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint4*)xq, (const float*)xs, sx, (half*)Y,
                M, rows, n_groups, m_pad,
                g_qe_ticket, g_qe_flags, g_qe_ws,
                n_units, full_units, k_q, total_work,
                nrb, ntb, rgrp, glu
            );
        }
        q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe_prefill_kernel launch");
        return;
    }

    if (total_nt <= 12) {
        if (n_tiles <= 600) {
            constexpr int W0 = 8, T0 = 4;
            dim3 g((total_nt + T0 - 1) / T0, (n_tiles + W0 - 1) / W0);
            gemm_q4tcqe_tc_fast_kernel<W0, T0><<<g, W0 * 32, 0, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint2*)xq, (const float*)xs, sx, (half*)Y,
                M, rows, n_groups, m_pad, glu
            );
        } else {
            constexpr int W0 = 8, T0 = 8;
            dim3 g((total_nt + T0 - 1) / T0, (n_tiles + W0 - 1) / W0);
            gemm_q4tcqe_tc_fast_kernel<W0, T0><<<g, W0 * 32, 0, stream>>>(
                (const uint4*)W, (const uint2*)OS, (const float*)GRID,
                (const uint2*)xq, (const float*)xs, sx, (half*)Y,
                M, rows, n_groups, m_pad, glu
            );
        }
    } else {
        constexpr int W0 = 8, T0 = 8;
        dim3 g((total_nt + T0 - 1) / T0, (n_tiles + W0 - 1) / W0);
        gemm_q4tcqe_tc_fast_kernel<W0, T0><<<g, W0 * 32, 0, stream>>>(
            (const uint4*)W, (const uint2*)OS, (const float*)GRID,
            (const uint2*)xq, (const float*)xs, sx, (half*)Y,
            M, rows, n_groups, m_pad, glu
        );
    }
    q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe_tc_fast_kernel launch");
}

extern "C" void glimmer_q4tcqe_matmul(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 0);
}

extern "C" void glimmer_q4tcqe_matmul_glu(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 1);
}

// Deinterleaved split-GLU output (standard [M, 2*n_ff] layout) for LoRA-enabled ffn_gu.
extern "C" void glimmer_q4tcqe_matmul_glu_split(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 2);
}
