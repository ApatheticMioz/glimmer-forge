#include "common.cuh"

// Legacy Q4G256_TC fast / warpsplit GEMM kernels and their launch wrappers.

// ============================================================================
// 2C. Occupancy-Forced cp.async + Software-Pipelined W (ld.global.cg) Q4TC GEMM
//     - Single-pass TN=8 (64 tok/CTA) for BOTH single-slab AND multi-slab (ffn_down)!
//     - Uses SMEM total buffer for multi-slab to stay <= 128 regs (0 spills, 2 CTAs/SM!)
//     - Pre-multiplies rg * sf once per group inside fmaf(__int_as_float(d) - MAGIC_F, rg*sf, acc)
// ============================================================================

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

void launch_gemm_q4g256_tc_warpsplit(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int tn, cudaStream_t stream) {
    if (tn == 1 || tn == 2 || tn == 3 || tn == 4) {
        if (n_slabs == 1) {
            if (tn == 1) gemm_q4g256_tc_warpsplit_kernel<4, 1, true><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 2) gemm_q4g256_tc_warpsplit_kernel<4, 2, true><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 3) gemm_q4g256_tc_warpsplit_kernel<4, 3, true><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else gemm_q4g256_tc_warpsplit_kernel<4, 4, true><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
        } else {
            if (tn == 1) gemm_q4g256_tc_warpsplit_kernel<4, 1, false><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 2) gemm_q4g256_tc_warpsplit_kernel<4, 2, false><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else if (tn == 3) gemm_q4g256_tc_warpsplit_kernel<4, 3, false><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
            else gemm_q4g256_tc_warpsplit_kernel<4, 4, false><<<n_tiles, 128, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad);
        }
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4g256_tc_warpsplit: unsupported tn");
    }
}

void launch_gemm_q4g256_tc_fast(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int warps, int tn, bool single_slab, bool db, int mb, bool ilp_b,
    cudaStream_t stream) {
    if (warps == 8 && tn == 4 && single_slab && db && mb == 2 && ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<8, 4, true, true, 2, true><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 8 && tn == 8 && single_slab && db && mb == 2 && !ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<8, 8, true, true, 2, false><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 4 && tn == 4 && !single_slab && db && mb == 3 && ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<4, 4, false, true, 3, true><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 8 && tn == 8 && single_slab && !db && mb == 2 && !ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<8, 8, true, false, 2, false><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 8 && tn == 8 && single_slab && db && mb == 2 && !ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<8, 8, true, true, 2, false><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 4 && tn == 8 && !single_slab && !db && mb == 2 && ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<4, 8, false, false, 2, true><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    if (warps == 8 && tn == 4 && !single_slab && !db && mb == 2 && ilp_b) { dim3 grid((m_pad / 8 + tn - 1) / tn, (rows / 16 + warps - 1) / warps); gemm_q4g256_tc_fast_kernel<8, 4, false, false, 2, true><<<grid, warps * 32, 0, stream>>>((const uint4*)W, (const uint32_t*)S, (const uint4*)Z, (const uint2*)xq, ratios, scales, (const uint2*)sums, (half*)Y, M, rows, n_groups, n_slabs, gps, m_pad); return; }
    q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4g256_tc_fast: unsupported specialization");
}
