#include "common.cuh"

// Q4TC-QE decode kernels (warpsplit GEMV/TC and fast TC) and launch wrappers.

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
    const uint4* __restrict__ xq4,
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

            const size_t xq4_g_base = (size_t)g * total_nt * 128 + lane;
            #define QE_WS_TC_PAIR(w0, w1, w2, w3, k4) do { \
                uint32_t a0 = (w0) & 0x0F0F0F0Fu; \
                uint32_t a1 = (w0) & 0xF0F0F0F0u; \
                uint32_t a2 = (w1) & 0x0F0F0F0Fu; \
                uint32_t a3 = (w1) & 0xF0F0F0F0u; \
                uint32_t b0 = (w2) & 0x0F0F0F0Fu; \
                uint32_t b1 = (w2) & 0xF0F0F0F0u; \
                uint32_t b2 = (w3) & 0x0F0F0F0Fu; \
                uint32_t b3 = (w3) & 0xF0F0F0F0u; \
                for (int tt = 0; tt < TN; ++tt) { \
                    uint4 bv = xq4[xq4_g_base + (size_t)tt * 128 + (k4) * 32]; \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                        : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv.x), "r"(bv.y) \
                    ); \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 " \
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
                        : "+r"(d[tt][0]), "+r"(d[tt][1]), "+r"(d[tt][2]), "+r"(d[tt][3]) \
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(bv.z), "r"(bv.w) \
                    ); \
                } \
            } while (0)
            QE_WS_TC_PAIR(q0.x, q0.y, q0.z, q0.w, 0);
            QE_WS_TC_PAIR(q1.x, q1.y, q1.z, q1.w, 1);
            QE_WS_TC_PAIR(q2.x, q2.y, q2.z, q2.w, 2);
            QE_WS_TC_PAIR(q3.x, q3.y, q3.z, q3.w, 3);
            #undef QE_WS_TC_PAIR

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
    const uint4* __restrict__ xq4,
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
        constexpr int TOTAL_U4 = 4 * TN * 32;
        for (int idx = tid; idx < TOTAL_U4; idx += WARPS * 32) {
            const int l = idx & 31;
            const int rem = idx >> 5;
            const int tt = rem % TN;
            const int k4 = rem / TN;
            const int nt = nt_base + tt;
            if (nt < total_nt) {
                const uint4 q = xq4[((size_t)g * total_nt + nt) * 128 + k4 * 32 + l];
                smem_x[k4 * 2][tt][l]     = make_uint2(q.x, q.y);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(q.z, q.w);
            } else {
                smem_x[k4 * 2][tt][l]     = make_uint2(0, 0);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(0, 0);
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

void launch_gemv_q4tcqe_dp4a_warpsplit(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int rows, int n_groups, int m_pad, cudaStream_t stream) {
    gemv_q4tcqe_dp4a_warpsplit_kernel<4><<<(rows >> 4), 128, 0, stream>>>(
        (const uint4*)W, (const uint2*)OS, (const float*)GRID,
        (const uint4*)xq, (const float*)xs, sx, (half*)Y,
        rows, n_groups, m_pad);
}

void launch_gemm_q4tcqe_tc_warpsplit(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int n_groups, int m_pad, int tn, int glu, cudaStream_t stream) {
    if (tn == 1) gemm_q4tcqe_tc_warpsplit_kernel<4, 1><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 2) gemm_q4tcqe_tc_warpsplit_kernel<4, 2><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 3) gemm_q4tcqe_tc_warpsplit_kernel<4, 3><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 4) gemm_q4tcqe_tc_warpsplit_kernel<4, 4><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 5) gemm_q4tcqe_tc_warpsplit_kernel<4, 5><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 6) gemm_q4tcqe_tc_warpsplit_kernel<4, 6><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 7) gemm_q4tcqe_tc_warpsplit_kernel<4, 7><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else if (tn == 8) gemm_q4tcqe_tc_warpsplit_kernel<4, 8><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    else q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4tcqe_tc_warpsplit: unsupported tn");
}

void launch_gemm_q4tcqe_tc_fast(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int n_groups, int m_pad, int warps, int tn, int glu,
    cudaStream_t stream) {
    if (warps == 4 && (tn == 1 || tn == 2 || tn == 3 || tn == 4)) {
        dim3 g((m_pad / 8 + tn - 1) / tn, ((rows >> 4) + warps - 1) / warps);
        if (tn == 1) gemm_q4tcqe_tc_fast_kernel<4, 1><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
        else if (tn == 2) gemm_q4tcqe_tc_fast_kernel<4, 2><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
        else if (tn == 3) gemm_q4tcqe_tc_fast_kernel<4, 3><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
        else gemm_q4tcqe_tc_fast_kernel<4, 4><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    } else if (warps == 8 && tn == 4) {
        dim3 g((m_pad / 8 + tn - 1) / tn, ((rows >> 4) + warps - 1) / warps);
        gemm_q4tcqe_tc_fast_kernel<8, 4><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    } else if (warps == 8 && tn == 8) {
        dim3 g((m_pad / 8 + tn - 1) / tn, ((rows >> 4) + warps - 1) / warps);
        gemm_q4tcqe_tc_fast_kernel<8, 8><<<g, warps * 32, 0, stream>>>((const uint4*)W, (const uint2*)OS, (const float*)GRID, (const uint4*)xq, (const float*)xs, sx, (half*)Y, M, rows, n_groups, m_pad, glu);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4tcqe_tc_fast: unsupported warps/tn");
    }
}
