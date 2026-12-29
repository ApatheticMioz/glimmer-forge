#include "common.cuh"

// Legacy persistent chunk prefill kernel and its launch wrapper.

// ============================================================================
// 2E. A4: Persistent QEngine-Style Prefill Chunk Kernel (sm_86)
//     - 8-stage cp.async.cg ring + mbarrier full/empty (0 __syncthreads() in group loop!)
//     - ROWS=256 (RW=4,TW=2,MR=4,NT=4, 98,448B dyn SMEM) for large N (gu)
//     - ROWS=128 (RW=2,TW=4,MR=4,NT=2, 65,680B dyn SMEM) for small N / tail removal (down/wo/qkvg)
//     - Self-resetting atomicInc ticket + QEngine `stay` L2 unit order
// ============================================================================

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
    bool bar_live = false;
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
            if (bar_live) {
                for (int i = 0; i < NS; ++i) {
                    chunk_bar_inval(full + i * 8);
                    chunk_bar_inval(empty + i * 8);
                }
            }
            for (int i = 0; i < NS; ++i) {
                chunk_bar_init(full + i * 8, 256);
                chunk_bar_init(empty + i * 8, 8);
            }
            bar_live = true;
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
                    __syncwarp();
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
template <int RW, int TW, int MR, int NT, bool MULTI_SLAB, bool USE_WS>
static void launch_chunk_variant_typed(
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
void launch_chunk_variant(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int cols, int n_groups, int n_slabs, int gps, int m_pad,
    int total_nt, int n_tiles, int shape, bool multi_slab, bool use_ws,
    cudaStream_t stream) {
    if (shape == 256 && !multi_slab && !use_ws) {
        launch_chunk_variant_typed<4, 2, 4, 4, false, false>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
    } else if (shape == 256 && multi_slab && use_ws) {
        launch_chunk_variant_typed<4, 2, 4, 4, true, true>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
    } else if (shape == 128 && !multi_slab && !use_ws) {
        launch_chunk_variant_typed<2, 4, 4, 2, false, false>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
    } else if (shape == 128 && multi_slab && !use_ws) {
        launch_chunk_variant_typed<2, 4, 4, 2, true, false>(W, S, Z, xq, ratios, scales, sums, Y, M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, stream);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_chunk_variant: unsupported shape/multi_slab/use_ws");
    }
}
