#include "q4k_qe_persistent.cuh"

// Native non-uniform Q4_K ("Q4K-QE") GEMV/GEMM tiers:
//   M==1:      dp4a warpsplit (4 warps, group-partitioned) / 8-warp tile-per-warp
//   M=2..16+:  tc_warpsplit<TN> (ldg_stream next-group prefetch, 1 tile/CTA)
//              + tc_fast<NW,TN> (smem_x shared across warps for wide mats)
//   M=9..128:  persistent cp.async.cg+mbarrier (q4k_qe_persistent.cuh)
// Math per k32 is integer-only (see persistent header): zeroed-C
// mma.m16n8k32 (dp4a for M==1), sq/sm accumulated over k32=0..7, one
// fmaf(d,(float)sq,-dmin*(float)sm) per 256-group, sx[tok] once at store.
// k32 mapping: k4=0..3, sub=0..1 -> k32=2*k4+sub; W words x,y cover k32
// even, z,w cover k32 odd; xq uint4 x,y / z,w likewise.

static __device__ __forceinline__ void q4kqe_dp4a_word(uint32_t w, uint32_t x,
                                                       int32_t& d_lo, int32_t& d_hi) {
    d_lo = __dp4a((int)(w & 0x0F0F0F0Fu), (int)x, d_lo);
    d_hi = __dp4a((int)(w & 0xF0F0F0F0u), (int)x, d_hi);
}

template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
gemv_q4kqe_dp4a_kernel(const uint4* __restrict__ W, const uint4* __restrict__ H,
                       const uint4* __restrict__ xq_m1, const int16_t* __restrict__ xs32,
                       const float* __restrict__ sx, half* __restrict__ Y,
                       int rows, int n_groups, int m_pad) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;
    int tile, g0, g1;
    if constexpr (NWARPS == 8) { tile = blockIdx.x * NWARPS + warp; g0 = 0; g1 = n_groups; }
    else { tile = blockIdx.x; g0 = (warp * n_groups) / NWARPS; g1 = ((warp + 1) * n_groups) / NWARPS; }
    if (tile * 16 >= rows) return;
    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_h_base = (size_t)tile * n_groups * 16 + r * 2;
    float acc_lo = 0.0f, acc_hi = 0.0f;
    if (g0 < g1) {
        uint4 next0 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 0]);
        uint4 next1 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 32]);
        uint4 next2 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 64]);
        uint4 next3 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 96]);
        for (int g = g0; g < g1; ++g) {
            const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
            if (g + 1 < g1) {
                const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                next0 = ldg_stream_u4(&W[nw + 0]); next1 = ldg_stream_u4(&W[nw + 32]);
                next2 = ldg_stream_u4(&W[nw + 64]); next3 = ldg_stream_u4(&W[nw + 96]);
            }
            const uint4* xg = xq_m1 + (size_t)g * 16 + c * 4;
            const uint4 x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];
            int32_t d_lo[8] = {}, d_hi[8] = {};
            q4kqe_dp4a_word(q0.x, x0.x, d_lo[0], d_hi[0]); q4kqe_dp4a_word(q0.y, x0.y, d_lo[0], d_hi[0]);
            q4kqe_dp4a_word(q0.z, x0.z, d_lo[1], d_hi[1]); q4kqe_dp4a_word(q0.w, x0.w, d_lo[1], d_hi[1]);
            q4kqe_dp4a_word(q1.x, x1.x, d_lo[2], d_hi[2]); q4kqe_dp4a_word(q1.y, x1.y, d_lo[2], d_hi[2]);
            q4kqe_dp4a_word(q1.z, x1.z, d_lo[3], d_hi[3]); q4kqe_dp4a_word(q1.w, x1.w, d_lo[3], d_hi[3]);
            q4kqe_dp4a_word(q2.x, x2.x, d_lo[4], d_hi[4]); q4kqe_dp4a_word(q2.y, x2.y, d_lo[4], d_hi[4]);
            q4kqe_dp4a_word(q2.z, x2.z, d_lo[5], d_hi[5]); q4kqe_dp4a_word(q2.w, x2.w, d_lo[5], d_hi[5]);
            q4kqe_dp4a_word(q3.x, x3.x, d_lo[6], d_hi[6]); q4kqe_dp4a_word(q3.y, x3.y, d_lo[6], d_hi[6]);
            q4kqe_dp4a_word(q3.z, x3.z, d_lo[7], d_hi[7]); q4kqe_dp4a_word(q3.w, x3.w, d_lo[7], d_hi[7]);
            #pragma unroll
            for (int k32 = 0; k32 < 8; ++k32) {
                d_lo[k32] += __shfl_xor_sync(0xffffffffu, d_lo[k32], 2);
                d_lo[k32] += __shfl_xor_sync(0xffffffffu, d_lo[k32], 1);
                d_hi[k32] += __shfl_xor_sync(0xffffffffu, d_hi[k32], 2);
                d_hi[k32] += __shfl_xor_sync(0xffffffffu, d_hi[k32], 1);
            }
            if (c == 0) {
                const uint4 h_lo = H[tile_h_base + (size_t)g * 16];
                const uint4 h_hi = H[tile_h_base + (size_t)g * 16 + 1];
                float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
                q4kqe_header_dm(h_lo, d_lo_f, dmin_lo_f);
                q4kqe_header_dm(h_hi, d_hi_f, dmin_hi_f);
                int32_t sq_lo = 0, sm_lo = 0, sq_hi = 0, sm_hi = 0;
                #pragma unroll
                for (int k32 = 0; k32 < 8; ++k32) {
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    q4kqe_extract_sc_m(h_lo, k32, sc_lo, mn_lo);
                    q4kqe_extract_sc_m(h_hi, k32, sc_hi, mn_hi);
                    const int32_t xs = (int32_t)xs32[((size_t)g * m_pad) * 8 + k32];
                    q4kqe_k32_scalar(d_lo[k32], d_hi[k32], xs, sc_lo, mn_lo, sc_hi, mn_hi,
                                     sq_lo, sm_lo, sq_hi, sm_hi);
                }
                acc_lo += fmaf(d_lo_f, (float)sq_lo, -dmin_lo_f * (float)sm_lo);
                acc_hi += fmaf(d_hi_f, (float)sq_hi, -dmin_hi_f * (float)sm_hi);
            }
        }
    }
    if constexpr (NWARPS == 8) {
        if (c == 0) {
            Y[tile * 16 + r] = __float2half(acc_lo * sx[0]);
            Y[tile * 16 + r + 8] = __float2half(acc_hi * sx[0]);
        }
    } else {
        __shared__ float s_part[8][8][2];
        if (c == 0) s_part[warp][r][0] = acc_lo, s_part[warp][r][1] = acc_hi;
        __syncthreads();
        if (warp == 0 && c == 0) {
            float lo = acc_lo, hi = acc_hi;
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w) { lo += s_part[w][r][0]; hi += s_part[w][r][1]; }
            Y[tile * 16 + r] = __float2half(lo * sx[0]);
            Y[tile * 16 + r + 8] = __float2half(hi * sx[0]);
        }
    }
}

template <int NWARPS, int TN>
__global__ void __launch_bounds__(NWARPS * 32)
gemm_q4kqe_tc_warpsplit_kernel(const uint4* __restrict__ W, const uint4* __restrict__ H,
                               const uint4* __restrict__ xq4, const int16_t* __restrict__ xs32,
                               const float* __restrict__ sx, half* __restrict__ Y,
                               int M, int rows, int n_groups, int m_pad, int y_stride) {
    __shared__ float s_part[NWARPS][TN][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3, tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;
    const int g0 = (warp * n_groups) / NWARPS, g1 = ((warp + 1) * n_groups) / NWARPS;
    float acc[TN][4] = {};
    const size_t tile_w_base = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_h_base = (size_t)tile * n_groups * 16 + r * 2;
    if (g0 < g1) {
        uint4 next0 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 0]);
        uint4 next1 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 32]);
        uint4 next2 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 64]);
        uint4 next3 = ldg_stream_u4(&W[tile_w_base + (size_t)g0 * 128 + 96]);
        for (int g = g0; g < g1; ++g) {
            const uint4 q[4] = {next0, next1, next2, next3};
            if (g + 1 < g1) {
                const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
                next0 = ldg_stream_u4(&W[nw + 0]); next1 = ldg_stream_u4(&W[nw + 32]);
                next2 = ldg_stream_u4(&W[nw + 64]); next3 = ldg_stream_u4(&W[nw + 96]);
            }
            const uint4 h_lo = H[tile_h_base + (size_t)g * 16];
            const uint4 h_hi = H[tile_h_base + (size_t)g * 16 + 1];
            float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
            q4kqe_header_dm(h_lo, d_lo_f, dmin_lo_f);
            q4kqe_header_dm(h_hi, d_hi_f, dmin_hi_f);
            int32_t sq_lo[TN][2] = {}, sq_hi[TN][2] = {}, sm_lo[TN][2] = {}, sm_hi[TN][2] = {};
            const size_t xq_g_base = (size_t)g * total_nt * 128 + lane;
            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                uint4 bv[TN];
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) bv[tt] = xq4[xq_g_base + (size_t)tt * 128 + k4 * 32];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = 2 * k4 + sub;
                    const uint32_t w0 = sub ? q[k4].z : q[k4].x, w1 = sub ? q[k4].w : q[k4].y;
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    q4kqe_extract_sc_m(h_lo, k32, sc_lo, mn_lo);
                    q4kqe_extract_sc_m(h_hi, k32, sc_hi, mn_hi);
                    #pragma unroll
                    for (int tt = 0; tt < TN; ++tt) {
                        int32_t d[4];
                        q4kqe_mma_zero(d[0], d[1], d[2], d[3],
                                       w0 & 0x0F0F0F0Fu, w0 & 0xF0F0F0F0u,
                                       w1 & 0x0F0F0F0Fu, w1 & 0xF0F0F0F0u,
                                       sub ? bv[tt].z : bv[tt].x, sub ? bv[tt].w : bv[tt].y);
                        const int tok0 = tt * 8 + 2 * c;
                        const int32_t xs0 = (int32_t)xs32[((size_t)g * m_pad + tok0) * 8 + k32];
                        const int32_t xs1 = (int32_t)xs32[((size_t)g * m_pad + tok0 + 1) * 8 + k32];
                        q4kqe_k32_contrib(d[0], d[1], d[2], d[3], xs0, xs1,
                                          sc_lo, mn_lo, sc_hi, mn_hi,
                                          sq_lo[tt][0], sq_lo[tt][1], sm_lo[tt][0], sm_lo[tt][1],
                                          sq_hi[tt][0], sq_hi[tt][1], sm_hi[tt][0], sm_hi[tt][1]);
                    }
                }
            }
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                acc[tt][0] += fmaf(d_lo_f, (float)sq_lo[tt][0], -dmin_lo_f * (float)sm_lo[tt][0]);
                acc[tt][1] += fmaf(d_lo_f, (float)sq_lo[tt][1], -dmin_lo_f * (float)sm_lo[tt][1]);
                acc[tt][2] += fmaf(d_hi_f, (float)sq_hi[tt][0], -dmin_hi_f * (float)sm_hi[tt][0]);
                acc[tt][3] += fmaf(d_hi_f, (float)sq_hi[tt][1], -dmin_hi_f * (float)sm_hi[tt][1]);
            }
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TN; ++tt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_part[warp][tt][lane][i] = acc[tt][i];
    __syncthreads();
    if (warp == 0) {
        const int row0 = tile * 16 + r, row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            float v[4] = {acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3]};
            #pragma unroll
            for (int w = 1; w < NWARPS; ++w)
                for (int i = 0; i < 4; ++i) v[i] += s_part[w][tt][lane][i];
            const int tok0 = tt * 8 + 2 * c;
            if (tok0 < M) {
                Y[(size_t)tok0 * y_stride + row0] = __float2half(v[0] * sx[tok0]);
                Y[(size_t)tok0 * y_stride + row1] = __float2half(v[2] * sx[tok0]);
            }
            if (tok0 + 1 < M) {
                Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(v[1] * sx[tok0 + 1]);
                Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(v[3] * sx[tok0 + 1]);
            }
        }
    }
}

template <int NWARPS, int TN>
__global__ void __launch_bounds__(NWARPS * 32)
gemm_q4kqe_tc_fast_kernel(const uint4* __restrict__ W, const uint4* __restrict__ H,
                          const uint4* __restrict__ xq4, const int16_t* __restrict__ xs32,
                          const float* __restrict__ sx, half* __restrict__ Y,
                          int M, int rows, int n_groups, int m_pad, int y_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;
    const int nt_base = blockIdx.x * TN, tile = blockIdx.y * NWARPS + warp;
    const int total_nt = m_pad >> 3;
    const bool tile_ok = (tile < (rows >> 4));
    __shared__ uint2 smem_x[8][TN][32];
    float acc[TN][4] = {};
    const size_t tile_w_base = tile_ok ? ((size_t)tile * n_groups * 128 + lane) : 0;
    const size_t tile_h_base = tile_ok ? ((size_t)tile * n_groups * 16 + r * 2) : 0;
    for (int g = 0; g < n_groups; ++g) {
        constexpr int TOTAL_U4 = 4 * TN * 32;
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += NWARPS * 32) {
            const int l = idx & 31, rem = idx >> 5, tt = rem % TN, k4 = rem / TN, nt = nt_base + tt;
            if (nt < total_nt) {
                const uint4 q = xq4[((size_t)g * total_nt + nt) * 128 + k4 * 32 + l];
                smem_x[k4 * 2][tt][l] = make_uint2(q.x, q.y);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(q.z, q.w);
            } else {
                smem_x[k4 * 2][tt][l] = make_uint2(0, 0);
                smem_x[k4 * 2 + 1][tt][l] = make_uint2(0, 0);
            }
        }
        __syncthreads();
        if (tile_ok) {
            const size_t nw = tile_w_base + (size_t)g * 128;
            const uint4 q[4] = {W[nw + 0], W[nw + 32], W[nw + 64], W[nw + 96]};
            const uint4 h_lo = H[tile_h_base + (size_t)g * 16];
            const uint4 h_hi = H[tile_h_base + (size_t)g * 16 + 1];
            float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
            q4kqe_header_dm(h_lo, d_lo_f, dmin_lo_f);
            q4kqe_header_dm(h_hi, d_hi_f, dmin_hi_f);
            int32_t sq_lo[TN][2] = {}, sq_hi[TN][2] = {}, sm_lo[TN][2] = {}, sm_hi[TN][2] = {};
            #pragma unroll
            for (int k32 = 0; k32 < 8; ++k32) {
                const int k4 = k32 >> 1, sub = k32 & 1;
                const uint32_t w0 = sub ? q[k4].z : q[k4].x, w1 = sub ? q[k4].w : q[k4].y;
                uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                q4kqe_extract_sc_m(h_lo, k32, sc_lo, mn_lo);
                q4kqe_extract_sc_m(h_hi, k32, sc_hi, mn_hi);
                #pragma unroll
                for (int tt = 0; tt < TN; ++tt) {
                    int32_t d[4];
                    const uint2 bv = smem_x[k32][tt][lane];
                    q4kqe_mma_zero(d[0], d[1], d[2], d[3],
                                   w0 & 0x0F0F0F0Fu, w0 & 0xF0F0F0F0u,
                                   w1 & 0x0F0F0F0Fu, w1 & 0xF0F0F0F0u, bv.x, bv.y);
                    const int tok0 = (nt_base + tt) * 8 + 2 * c;
                    const int32_t xs0 = (tok0 < m_pad) ? (int32_t)xs32[((size_t)g * m_pad + tok0) * 8 + k32] : 0;
                    const int32_t xs1 = (tok0 + 1 < m_pad) ? (int32_t)xs32[((size_t)g * m_pad + tok0 + 1) * 8 + k32] : 0;
                    q4kqe_k32_contrib(d[0], d[1], d[2], d[3], xs0, xs1,
                                      sc_lo, mn_lo, sc_hi, mn_hi,
                                      sq_lo[tt][0], sq_lo[tt][1], sm_lo[tt][0], sm_lo[tt][1],
                                      sq_hi[tt][0], sq_hi[tt][1], sm_hi[tt][0], sm_hi[tt][1]);
                }
            }
            #pragma unroll
            for (int tt = 0; tt < TN; ++tt) {
                acc[tt][0] += fmaf(d_lo_f, (float)sq_lo[tt][0], -dmin_lo_f * (float)sm_lo[tt][0]);
                acc[tt][1] += fmaf(d_lo_f, (float)sq_lo[tt][1], -dmin_lo_f * (float)sm_lo[tt][1]);
                acc[tt][2] += fmaf(d_hi_f, (float)sq_hi[tt][0], -dmin_hi_f * (float)sm_hi[tt][0]);
                acc[tt][3] += fmaf(d_hi_f, (float)sq_hi[tt][1], -dmin_hi_f * (float)sm_hi[tt][1]);
            }
        }
        __syncthreads();
    }
    if (tile_ok) {
        const int row0 = tile * 16 + r, row1 = row0 + 8;
        #pragma unroll
        for (int tt = 0; tt < TN; ++tt) {
            const int tok0 = (nt_base + tt) * 8 + 2 * c;
            if (tok0 >= m_pad) continue;
            if (tok0 < M) {
                Y[(size_t)tok0 * y_stride + row0] = __float2half(acc[tt][0] * sx[tok0]);
                Y[(size_t)tok0 * y_stride + row1] = __float2half(acc[tt][2] * sx[tok0]);
            }
            if (tok0 + 1 < M) {
                Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(acc[tt][1] * sx[tok0 + 1]);
                Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(acc[tt][3] * sx[tok0 + 1]);
            }
        }
    }
}

static void launch_gemv_q4kqe_dp4a(const void* W, const void* H, const void* xq,
                                  const int16_t* xs32, const float* sx, void* Y,
                                  int rows, int n_groups, int m_pad, int warps, cudaStream_t stream) {
    if (warps == 8) {
        gemv_q4kqe_dp4a_kernel<8><<<((rows >> 4) + 7) / 8, 256, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y,
            rows, n_groups, m_pad);
    } else {
        gemv_q4kqe_dp4a_kernel<4><<<(rows >> 4), 128, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y,
            rows, n_groups, m_pad);
    }
}
static void launch_gemm_q4kqe_tc_warpsplit(const void* W, const void* H, const void* xq,
                                           const int16_t* xs32, const float* sx, void* Y,
                                           int M, int rows, int n_groups, int m_pad,
                                           int tn, int y_stride, cudaStream_t stream) {
    if (tn == 1) gemm_q4kqe_tc_warpsplit_kernel<4, 1><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    else if (tn == 2) gemm_q4kqe_tc_warpsplit_kernel<4, 2><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    else if (tn == 3) gemm_q4kqe_tc_warpsplit_kernel<4, 3><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    else gemm_q4kqe_tc_warpsplit_kernel<4, 4><<<(rows >> 4), 128, 0, stream>>>((const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
}
static void launch_gemm_q4kqe_tc_fast(const void* W, const void* H, const void* xq,
                                      const int16_t* xs32, const float* sx, void* Y,
                                      int M, int rows, int n_groups, int m_pad,
                                      int warps, int tn, int y_stride, cudaStream_t stream) {
    const int total_nt = m_pad >> 3, tiles = rows >> 4;
    if (warps == 8) {
        gemm_q4kqe_tc_fast_kernel<8, 8><<<dim3((total_nt + 7) / 8, (tiles + 7) / 8), 256, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else if (tn == 1) {
        gemm_q4kqe_tc_fast_kernel<4, 1><<<dim3(total_nt, (tiles + 3) / 4), 128, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    } else if (tn == 2) {
        gemm_q4kqe_tc_fast_kernel<4, 2><<<dim3((total_nt + 1) / 2, (tiles + 3) / 4), 128, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    } else if (tn == 3) {
        gemm_q4kqe_tc_fast_kernel<4, 3><<<dim3((total_nt + 2) / 3, (tiles + 3) / 4), 128, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    } else {
        gemm_q4kqe_tc_fast_kernel<4, 4><<<dim3((total_nt + 3) / 4, (tiles + 3) / 4), 128, 0, stream>>>(
            (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride);
    }
}

extern "C" void glimmer_q4kqe_matmul(const void* W, const void* H, const void* xq,
                                     const int16_t* xs32, const float* sx, void* Y_f16,
                                     int rows, int cols, int M, int m_pad, int y_stride,
                                     cudaStream_t stream) {
    if (!W || !H || !xq || !xs32 || !sx || !Y_f16)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_q4kqe_matmul: null pointer");
    if (M < 1 || rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % 256) != 0 ||
        m_pad < 8 || (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_q4kqe_matmul: invalid shape");
    const int n_groups = cols / 256, n_tiles = rows / 16;
    if (M == 1) {
        launch_gemv_q4kqe_dp4a(W, H, xq, xs32, sx, Y_f16, rows, n_groups, m_pad,
                               (n_tiles <= 600) ? 4 : 8, stream);
        q4tc_check_cuda(cudaGetLastError(), "gemv_q4kqe launch");
        return;
    }
    const int total_nt = m_pad >> 3;
    if (total_nt == 2 && (rows % 256) == 0 && rows > 8704) {
        launch_gemm_q4kqe_decode_persistent(W, H, xq, xs32, sx, Y_f16, M, rows, cols, m_pad, total_nt, n_tiles, 16, y_stride, stream);
    } else if (total_nt >= 3 && total_nt <= 4 && (rows % 256) == 0 && rows > 8704) {
        launch_gemm_q4kqe_decode_persistent(W, H, xq, xs32, sx, Y_f16, M, rows, cols, m_pad, total_nt, n_tiles, 32, y_stride, stream);
    } else if (total_nt >= 5 && total_nt <= 6 && (rows % 128) == 0) {
        launch_gemm_q4kqe_decode_persistent(W, H, xq, xs32, sx, Y_f16, M, rows, cols, m_pad, total_nt, n_tiles,
                                            (rows % 256 == 0) ? 48 : 348, y_stride, stream);
    } else if (total_nt >= 7 && total_nt <= 8 && (rows % 128) == 0) {
        launch_gemm_q4kqe_decode_persistent(W, H, xq, xs32, sx, Y_f16, M, rows, cols, m_pad, total_nt, n_tiles,
                                            (rows % 256 == 0) ? 164 : 64, y_stride, stream);
    } else if (total_nt >= 9 && (rows % 128) == 0) {
        launch_gemm_q4kqe_decode_persistent(W, H, xq, xs32, sx, Y_f16, M, rows, cols, m_pad, total_nt, n_tiles, 128, y_stride, stream);
    } else if (total_nt <= 4 && n_tiles <= 600) {
        launch_gemm_q4kqe_tc_warpsplit(W, H, xq, xs32, sx, Y_f16, M, rows, n_groups, m_pad, total_nt, y_stride, stream);
    } else if (total_nt <= 4) {
        launch_gemm_q4kqe_tc_fast(W, H, xq, xs32, sx, Y_f16, M, rows, n_groups, m_pad, 4, total_nt, y_stride, stream);
    } else {
        launch_gemm_q4kqe_tc_fast(W, H, xq, xs32, sx, Y_f16, M, rows, n_groups, m_pad, 8, 8, y_stride, stream);
    }
    q4tc_check_cuda(cudaGetLastError(), "glimmer_q4kqe_matmul launch");
}
