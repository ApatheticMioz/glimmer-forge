#include "common.cuh"
#include "../gemm/common.cuh"
#include <atomic>
#include <mutex>

// Q8_0-QE and Q4_K-QE (IQ_KIND_Q8_0 / IQ_KIND_Q4K) on the unified IQ-QE
// layout: xq_u4 uint4 [g][nt][4 k4][32 mma_lane] (even kc .x/.y, odd kc
// .z/.w), xs8 short4 [((g*m_pad+tok)*8)+kc] (four per-c sums over the 8
// k values of kc), one global sx[tok]. No iq_sx32: sx once at store
// (and once in the split-K reduce).
// Q8_0 slab 4,352 B (pack.rs:129-150): qs uint2[(k32*2+h)*32+lane]
// (.x=row r, .y=row r+8), d half2 at slab+4096 [k32*8+r].
// Q4_K slab 2,304 B (pack.rs:172-194): [0..2048) tc nibbles, low=row r
// / high=row r+8 (NO ^8 on high nibble, unlike GEMM Q4K-QE), [2048..2304)
// [8 r][2] 16 B headers. Fragments/extraction exactly as
// iq_decode.cuh:216-223 (Q8_0) and :233-268 (Q4_K). Unsigned Q4_K
// nibbles give weight d*sc*q - dmin*mn: int32 sq_lo/sq_hi (sc*mma),
// sm_lo/sm_hi (mn*xs32, xs32 = sum of four xs8 components), folded
// once per g. Q8_0 and Q4_K: split-K TN=2 for n_tiles<=32, M=2..64
// (fixed 2 MiB float partials, capture-safe), else 4-warp warpsplit
// (TN=1..4 for M<=32, TN=4 + mb loop above). K+V pair: split-K M=9..48,
// direct TN=2 for M=2..8 and M>=49.

static __device__ __forceinline__ void iq_qe_q8_q4_extract_sc_m(const uint4& h, int k32, uint32_t& sc, uint32_t& mn) {
    if (k32 < 4) { sc = (h.y >> (k32 * 8)) & 63u; mn = (h.z >> (k32 * 8)) & 63u; }
    else {
        const int j = k32 - 4;
        const uint32_t b2 = (h.w >> (j * 8)) & 0xFFu, b0 = (h.y >> (j * 8)) & 0xFFu, b1 = (h.z >> (j * 8)) & 0xFFu;
        sc = (b2 & 0x0Fu) | ((b0 >> 6) << 4); mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}
static __device__ __forceinline__ int32_t iq_qe_xs32(const short4& s) {
    return (int32_t)s.x + (int32_t)s.y + (int32_t)s.z + (int32_t)s.w;
}

// 256-thread Q8_0 accumulation over [g_begin, g_end) for the two token
// tiles at nt_base. Per k32 one zeroed-C mma, folded by the per-k32
// half2 scale.
static __device__ __forceinline__ void iq_qe_q8_accum256(const uint8_t* __restrict__ W, int tile, int n_groups,
    int g_begin, int g_end, const uint4* __restrict__ xq4, int total_nt, int nt_base,
    int wid, int lane, int r, int c, float acc[2][4]) {
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    for (int g = wid + g_begin; g < g_end; g += 8) {
        const uint8_t* slab = W + ((size_t)tile * n_groups + g) * 4352;
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
        const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(slab + 4096);
        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint2 q0 = __ldg(&qs[(k32 * 2 + 0) * 32 + lane]);
            const uint2 q1 = __ldg(&qs[(k32 * 2 + 1) * 32 + lane]);
            float d_lo, d_hi; half2_to_floats(__ldg(&d_ptr[k32 * 8 + r]), d_lo, d_hi);
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int g_nt = nt_base + tn; if (g_nt >= total_nt) break;
                const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + g_nt) * 4 + (k32 >> 1)) * 32 + lane);
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, q0.x, q0.y, q1.x, q1.y, (k32 & 1) ? bv.z : bv.x, (k32 & 1) ? bv.w : bv.y);
                acc[tn][0] += d_lo * (float)d0; acc[tn][1] += d_lo * (float)d1;
                acc[tn][2] += d_hi * (float)d2; acc[tn][3] += d_hi * (float)d3;
            }
        }
    }
}

// 256-thread Q4_K accumulation over [g_begin, g_end) for the two token
// tiles at nt_base. Same slab math as the Q4_K warpsplit branch: unsigned
// nibbles, per-k32 sc/mn, xs8 sums folded once per group.
static __device__ __forceinline__ void iq_qe_q4k_accum256(const uint8_t* __restrict__ W,
    const short4* __restrict__ xs8, int tile, int n_groups,
    int g_begin, int g_end, const uint4* __restrict__ xq4, int total_nt,
    int nt_base, int m_pad, int wid, int lane, int r, int c, float acc[2][4]) {
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    for (int g = wid + g_begin; g < g_end; g += 8) {
        const uint8_t* slab = W + ((size_t)tile * n_groups + g) * 2304;
        const uint4 hr = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2);
        const uint4 hhi = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2 + 1);
        float dr = 0.0f, dmr = 0.0f, dhi = 0.0f, dmhi = 0.0f;
        half2_to_floats(hr.x, dr, dmr); half2_to_floats(hhi.x, dhi, dmhi);
        int32_t sq_lo[2][2], sq_hi[2][2], sm_lo[2][2], sm_hi[2][2];
        sq_lo[0][0] = sq_lo[0][1] = sq_lo[1][0] = sq_lo[1][1] = 0;
        sq_hi[0][0] = sq_hi[0][1] = sq_hi[1][0] = sq_hi[1][1] = 0;
        sm_lo[0][0] = sm_lo[0][1] = sm_lo[1][0] = sm_lo[1][1] = 0;
        sm_hi[0][0] = sm_hi[0][1] = sm_hi[1][0] = sm_hi[1][1] = 0;
        #pragma unroll 8
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + (k32 >> 1) * 32 + lane);
            const uint32_t w01 = (k32 & 1) ? q_u4.z : q_u4.x, w23 = (k32 & 1) ? q_u4.w : q_u4.y;
            const uint32_t a0 = w01 & 0x0F0F0F0Fu, a1 = (w01 >> 4) & 0x0F0F0F0Fu;
            const uint32_t a2 = w23 & 0x0F0F0F0Fu, a3 = (w23 >> 4) & 0x0F0F0F0Fu;
            uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
            iq_qe_q8_q4_extract_sc_m(hr, k32, sc_lo, mn_lo);
            iq_qe_q8_q4_extract_sc_m(hhi, k32, sc_hi, mn_hi);
            #pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int g_nt = nt_base + tn; if (g_nt >= total_nt) break;
                const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + g_nt) * 4 + (k32 >> 1)) * 32 + lane);
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (k32 & 1) ? bv.z : bv.x, (k32 & 1) ? bv.w : bv.y);
                const int t0 = g_nt * 8 + 2 * c, t1 = t0 + 1;
                const int32_t xs0 = xs8 ? iq_qe_xs32(__ldg(xs8 + ((size_t)g * m_pad + t0) * 8 + k32)) : 0;
                const int32_t xs1 = xs8 ? iq_qe_xs32(__ldg(xs8 + ((size_t)g * m_pad + t1) * 8 + k32)) : 0;
                sq_lo[tn][0] += (int32_t)sc_lo * d0; sq_lo[tn][1] += (int32_t)sc_lo * d1;
                sm_lo[tn][0] += (int32_t)mn_lo * xs0; sm_lo[tn][1] += (int32_t)mn_lo * xs1;
                sq_hi[tn][0] += (int32_t)sc_hi * d2; sq_hi[tn][1] += (int32_t)sc_hi * d3;
                sm_hi[tn][0] += (int32_t)mn_hi * xs0; sm_hi[tn][1] += (int32_t)mn_hi * xs1;
            }
        }
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            acc[tn][0] += dr * (float)sq_lo[tn][0] - dmr * (float)sm_lo[tn][0];
            acc[tn][1] += dr * (float)sq_lo[tn][1] - dmr * (float)sm_lo[tn][1];
            acc[tn][2] += dhi * (float)sq_hi[tn][0] - dmhi * (float)sm_hi[tn][0];
            acc[tn][3] += dhi * (float)sq_hi[tn][1] - dmhi * (float)sm_hi[tn][1];
        }
    }
}

// Warpsplit: 128 threads (4 warps), 1 tile x mb CTA, mb mapped to blockIdx.y.
template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_q8_q4_warpsplit_kernel(const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const short4* __restrict__ xs8, const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride) {
    static_assert(KIND == IQ_KIND_Q8_0 || KIND == IQ_KIND_Q4K, "q8/q4 warpsplit supports Q8_0 and Q4_K only");
    static_assert(TN >= 1 && TN <= 4, "warpsplit TN must be 1..4");
    constexpr bool IS_Q8 = (KIND == IQ_KIND_Q8_0);
    constexpr int SLAB_BYTES = IS_Q8 ? 4352 : 2304;
    __shared__ float s_red[4][16][TN * 8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, tile = blockIdx.x, mb = blockIdx.y;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;
    const int nt_base = mb * TN;
    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB_BYTES;
    float acc[TN][4]; [[maybe_unused]] int32_t sq_lo[TN][2], sq_hi[TN][2], sm_lo[TN][2], sm_hi[TN][2];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
        sq_lo[tn][0] = sq_lo[tn][1] = sq_hi[tn][0] = sq_hi[tn][1] = 0;
        sm_lo[tn][0] = sm_lo[tn][1] = sm_hi[tn][0] = sm_hi[tn][1] = 0;
    }
    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = tile_base + (size_t)g * SLAB_BYTES;
        uint4 hr = make_uint4(0u, 0u, 0u, 0u), hhi = make_uint4(0u, 0u, 0u, 0u);
        float dr = 0.0f, dmr = 0.0f, dhi = 0.0f, dmhi = 0.0f;
        if constexpr (!IS_Q8) {
            hr = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2);
            hhi = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r * 2 + 1);
            half2_to_floats(hr.x, dr, dmr); half2_to_floats(hhi.x, dhi, dmhi);
        }
        #pragma unroll 8
        for (int k32 = 0; k32 < 8; ++k32) {
            uint32_t a0, a1, a2, a3; [[maybe_unused]] float d_lo = 0.0f, d_hi = 0.0f;
            if constexpr (IS_Q8) {
                const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(slab) + (k32 * 2 + 0) * 32 + lane);
                const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(slab) + (k32 * 2 + 1) * 32 + lane);
                a0 = q0.x; a1 = q0.y; a2 = q1.x; a3 = q1.y;
                half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + 4096) + k32 * 8 + r), d_lo, d_hi);
            } else {
                const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + (k32 >> 1) * 32 + lane);
                const uint32_t w01 = (k32 & 1) ? q_u4.z : q_u4.x, w23 = (k32 & 1) ? q_u4.w : q_u4.y;
                a0 = w01 & 0x0F0F0F0Fu; a1 = (w01 >> 4) & 0x0F0F0F0Fu;
                a2 = w23 & 0x0F0F0F0Fu; a3 = (w23 >> 4) & 0x0F0F0F0Fu;
            }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int g_nt = nt_base + tn; if (g_nt >= total_nt) break;
                const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + g_nt) * 4 + (k32 >> 1)) * 32 + lane);
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (k32 & 1) ? bv.z : bv.x, (k32 & 1) ? bv.w : bv.y);
                if constexpr (IS_Q8) {
                    acc[tn][0] += d_lo * (float)d0; acc[tn][1] += d_lo * (float)d1;
                    acc[tn][2] += d_hi * (float)d2; acc[tn][3] += d_hi * (float)d3;
                } else {
                    uint32_t sc_lo, mn_lo, sc_hi, mn_hi;
                    iq_qe_q8_q4_extract_sc_m(hr, k32, sc_lo, mn_lo);
                    iq_qe_q8_q4_extract_sc_m(hhi, k32, sc_hi, mn_hi);
                    const int t0 = g_nt * 8 + 2 * c, t1 = t0 + 1;
                    const int32_t xs0 = xs8 ? iq_qe_xs32(__ldg(xs8 + ((size_t)g * m_pad + t0) * 8 + k32)) : 0;
                    const int32_t xs1 = xs8 ? iq_qe_xs32(__ldg(xs8 + ((size_t)g * m_pad + t1) * 8 + k32)) : 0;
                    sq_lo[tn][0] += (int32_t)sc_lo * d0; sq_lo[tn][1] += (int32_t)sc_lo * d1;
                    sm_lo[tn][0] += (int32_t)mn_lo * xs0; sm_lo[tn][1] += (int32_t)mn_lo * xs1;
                    sq_hi[tn][0] += (int32_t)sc_hi * d2; sq_hi[tn][1] += (int32_t)sc_hi * d3;
                    sm_hi[tn][0] += (int32_t)mn_hi * xs0; sm_hi[tn][1] += (int32_t)mn_hi * xs1;
                }
            }
        }
        if constexpr (!IS_Q8) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                acc[tn][0] += dr * (float)sq_lo[tn][0] - dmr * (float)sm_lo[tn][0];
                acc[tn][1] += dr * (float)sq_lo[tn][1] - dmr * (float)sm_lo[tn][1];
                acc[tn][2] += dhi * (float)sq_hi[tn][0] - dmhi * (float)sm_hi[tn][0];
                acc[tn][3] += dhi * (float)sq_hi[tn][1] - dmhi * (float)sm_hi[tn][1];
                sq_lo[tn][0] = sq_lo[tn][1] = sq_hi[tn][0] = sq_hi[tn][1] = 0;
                sm_lo[tn][0] = sm_lo[tn][1] = sm_hi[tn][0] = sm_hi[tn][1] = 0;
            }
        }
    }
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int t0 = tn * 8 + 2 * c;
        s_red[wid][r][t0] = acc[tn][0]; s_red[wid][r][t0 + 1] = acc[tn][1];
        s_red[wid][r + 8][t0] = acc[tn][2]; s_red[wid][r + 8][t0 + 1] = acc[tn][3];
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int t0 = tn * 8 + 2 * c; float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { f0 += s_red[w][r][t0]; f1 += s_red[w][r][t0 + 1]; f2 += s_red[w][r + 8][t0]; f3 += s_red[w][r + 8][t0 + 1]; }
            const int row0 = tile * 16 + r, row1 = row0 + 8, tok0 = nt_base * 8 + t0, tok1 = tok0 + 1;
            if (tok0 < M) { const float s = sx[tok0]; if (row0 < rows) Y[(size_t)tok0 * y_stride + row0] = __float2half(f0 * s); if (row1 < rows) Y[(size_t)tok0 * y_stride + row1] = __float2half(f2 * s); }
            if (tok1 < M) { const float s = sx[tok1]; if (row0 < rows) Y[(size_t)tok1 * y_stride + row0] = __float2half(f1 * s); if (row1 < rows) Y[(size_t)tok1 * y_stride + row1] = __float2half(f3 * s); }
        }
    }
}

static __device__ __forceinline__ void iq_qe_q8_store_red(float s_red[8][16][16], int wid, int r, int c, const float acc[2][4]) {
    s_red[wid][r][2 * c] = acc[0][0]; s_red[wid][r][2 * c + 1] = acc[0][1];
    s_red[wid][r + 8][2 * c] = acc[0][2]; s_red[wid][r + 8][2 * c + 1] = acc[0][3];
    s_red[wid][r][8 + 2 * c] = acc[1][0]; s_red[wid][r][8 + 2 * c + 1] = acc[1][1];
    s_red[wid][r + 8][8 + 2 * c] = acc[1][2]; s_red[wid][r + 8][8 + 2 * c + 1] = acc[1][3];
}

template <int KIND>
__global__ void __launch_bounds__(256, 2)
gemm_iq_qe_q8_q4_splitk_kernel(const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const short4* __restrict__ xs8, float* __restrict__ partials, int rows, int n_groups,
    int n_tiles, int n_mb, int n_splits, int M, int m_pad) {
    static_assert(KIND == IQ_KIND_Q8_0 || KIND == IQ_KIND_Q4K, "splitk supports Q8_0 and Q4_K only");
    const int split = blockIdx.x % n_splits, rem = blockIdx.x / n_splits;
    const int tile = rem % n_tiles, mb = rem / n_tiles;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    float acc[2][4];
    if constexpr (KIND == IQ_KIND_Q8_0) {
        iq_qe_q8_accum256(W, tile, n_groups, (split * n_groups) / n_splits, ((split + 1) * n_groups) / n_splits,
                          xq4, m_pad >> 3, mb * 2, wid, lane, r, c, acc);
    } else {
        iq_qe_q4k_accum256(W, xs8, tile, n_groups, (split * n_groups) / n_splits, ((split + 1) * n_groups) / n_splits,
                           xq4, m_pad >> 3, mb * 2, m_pad, wid, lane, r, c, acc);
    }
    __shared__ float s_red[8][16][16]; iq_qe_q8_store_red(s_red, wid, r, c, acc); __syncthreads();
    const size_t base = ((size_t)((split * n_mb + mb) * n_tiles + tile) * 16) * (size_t)M;
    for (int idx = tid; idx < 16 * 16; idx += 256) {
        const int ri = idx >> 4, tok = mb * 16 + (idx & 15);
        if (tok < M && tile * 16 + ri < rows) { float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][idx & 15];
            partials[base + (size_t)ri * M + tok] = sum; }
    }
}

__global__ void __launch_bounds__(256)
gemm_iq_qe_q8_splitk_reduce_kernel(const float* __restrict__ partials, const float* __restrict__ sx,
    half* __restrict__ Y, int rows, int n_tiles, int n_mb, int n_splits, int y_stride, int M) {
    const int tile = blockIdx.x % n_tiles, mb = blockIdx.x / n_tiles;
    for (int idx = threadIdx.x; idx < 16 * 16; idx += 256) {
        const int ri = idx >> 4, tok = mb * 16 + (idx & 15);
        if (tok >= M || tile * 16 + ri >= rows) continue;
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s) sum += partials[((size_t)((s * n_mb + mb) * n_tiles + tile) * 16 + ri) * (size_t)M + tok];
        Y[(size_t)tok * y_stride + tile * 16 + ri] = __float2half(sum * sx[tok]);
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_iq_qe_q8_kv_direct_kernel(const uint8_t* __restrict__ Wk, const uint8_t* __restrict__ Wv,
    const uint4* __restrict__ xq4, const float* __restrict__ sx, half* __restrict__ Yk, half* __restrict__ Yv,
    int kv_rows, int n_groups, int n_tiles_each, int n_mb, int y_stride, int M, int m_pad) {
    const int pair_blocks = n_tiles_each * 2, mb = blockIdx.x / pair_blocks, rem_b = blockIdx.x % pair_blocks;
    const int is_v = rem_b >= n_tiles_each, tile = is_v ? rem_b - n_tiles_each : rem_b;
    const uint8_t* W = is_v ? Wv : Wk; half* Y = is_v ? Yv : Yk;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    float acc[2][4];
    iq_qe_q8_accum256(W, tile, n_groups, 0, n_groups, xq4, m_pad >> 3, mb * 2, wid, lane, r, c, acc);
    __shared__ float s_red[8][16][16]; iq_qe_q8_store_red(s_red, wid, r, c, acc); __syncthreads();
    for (int idx = tid; idx < 16 * 16; idx += 256) {
        const int ri = idx >> 4, tok = mb * 16 + (idx & 15);
        if (tok < M && tile * 16 + ri < kv_rows) { float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][idx & 15];
            Y[(size_t)tok * y_stride + tile * 16 + ri] = __float2half(sum * sx[tok]); }
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_iq_qe_q8_kv_splitk_kernel(const uint8_t* __restrict__ Wk, const uint8_t* __restrict__ Wv,
    const uint4* __restrict__ xq4, float* __restrict__ partials, int kv_rows, int n_groups,
    int pair_blocks, int n_mb, int n_splits, int M, int m_pad) {
    (void)kv_rows;
    const int split = blockIdx.x % n_splits, rem = blockIdx.x / n_splits;
    const int mb = rem / pair_blocks, rem_b = rem % pair_blocks, is_v = rem_b >= pair_blocks / 2;
    const uint8_t* W = is_v ? Wv : Wk; const int tile = is_v ? rem_b - pair_blocks / 2 : rem_b;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    float acc[2][4];
    iq_qe_q8_accum256(W, tile, n_groups, (split * n_groups) / n_splits, ((split + 1) * n_groups) / n_splits,
                      xq4, m_pad >> 3, mb * 2, wid, lane, r, c, acc);
    __shared__ float s_red[8][16][16]; iq_qe_q8_store_red(s_red, wid, r, c, acc); __syncthreads();
    const size_t base = ((size_t)((split * n_mb + mb) * pair_blocks + rem_b) * 16) * (size_t)M;
    for (int idx = tid; idx < 16 * 16; idx += 256) {
        const int ri = idx >> 4, tok = mb * 16 + (idx & 15);
        if (tok < M) { float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][idx & 15];
            partials[base + (size_t)ri * M + tok] = sum; }
    }
}

__global__ void __launch_bounds__(256)
gemm_iq_qe_q8_kv_reduce_kernel(const float* __restrict__ partials, const float* __restrict__ sx,
    half* __restrict__ Yk, half* __restrict__ Yv, int kv_rows, int n_tiles_each, int n_mb,
    int n_splits, int y_stride, int M) {
    const int pair_blocks = n_tiles_each * 2, rem_b = blockIdx.x % pair_blocks, mb = blockIdx.x / pair_blocks;
    const int is_v = rem_b >= n_tiles_each, tile = is_v ? rem_b - n_tiles_each : rem_b;
    half* Y = is_v ? Yv : Yk;
    for (int idx = threadIdx.x; idx < 16 * 16; idx += 256) {
        const int ri = idx >> 4, tok = mb * 16 + (idx & 15);
        if (tok >= M || tile * 16 + ri >= kv_rows) continue;
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s) sum += partials[((size_t)((s * n_mb + mb) * pair_blocks + rem_b) * 16 + ri) * (size_t)M + tok];
        Y[(size_t)tok * y_stride + tile * 16 + ri] = __float2half(sum * sx[tok]);
    }
}

static int iq_qe_q8_splits(int base_ctas, int n_groups) {
    if (n_groups < 2) return 1;
    int splits = 1;
    while (splits * 2 <= 8 && splits * 2 <= n_groups && base_ctas * splits < 128) splits *= 2;
    return splits;
}
static constexpr size_t IQ_QE_Q8_Q4_MAX_PARTIALS = 524288;  // 2 MiB of float
static std::atomic<float*> g_iq_qe_q8_q4_partials{nullptr};
static std::mutex g_iq_qe_q8_q4_partials_mutex;

void iq_qe_q8_q4_init(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_iq_qe_q8_q4_partials_mutex);
    if (g_iq_qe_q8_q4_partials.load(std::memory_order_acquire) != nullptr) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    float* p = nullptr;
    if (cudaMalloc(&p, IQ_QE_Q8_Q4_MAX_PARTIALS * sizeof(float)) == cudaSuccess)
        g_iq_qe_q8_q4_partials.store(p, std::memory_order_release);
}

static float* iq_qe_q8_q4_get_partials(size_t elems, cudaStream_t stream) {
    if (elems > IQ_QE_Q8_Q4_MAX_PARTIALS) return nullptr;
    if (float* cached = g_iq_qe_q8_q4_partials.load(std::memory_order_acquire); cached != nullptr) return cached;
    std::lock_guard<std::mutex> lock(g_iq_qe_q8_q4_partials_mutex);
    if (float* cached = g_iq_qe_q8_q4_partials.load(std::memory_order_acquire); cached != nullptr) return cached;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    float* p = nullptr;
    if (cudaMalloc(&p, IQ_QE_Q8_Q4_MAX_PARTIALS * sizeof(float)) == cudaSuccess) {
        g_iq_qe_q8_q4_partials.store(p, std::memory_order_release);
        return p;
    }
    return nullptr;
}

static void iq_qe_q8_q4_check(const char* what, const void* W, const void* xq,
    const float* sx, void* Y, int rows, int cols, int M, int m_pad, int y_stride,
    const void* xs8, bool need_xs8) {
    if (!W || !xq || !sx || !Y || (need_xs8 && !xs8))
        q4tc_check_cuda(cudaErrorInvalidValue, what);
    if (M < 2 || rows <= 0 || (rows % 16) != 0 || cols <= 0 ||
        (cols % 256) != 0 || m_pad < 8 || (m_pad % 8) != 0 ||
        m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        q4tc_check_cuda(cudaErrorInvalidValue, what);
}

static bool iq_qe_q8_dispatch(const void* W, const void* xq, const float* sx,
    void* Y_f16, int rows, int cols, int M, int m_pad, int y_stride, cudaStream_t stream) {
    iq_qe_q8_q4_check("iq_qe_q8_dispatch: invalid argument", W, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, nullptr, false);
    const int n_tiles = rows >> 4, n_groups = cols >> 8, total_nt = m_pad >> 3;
    if (n_tiles <= 32 && M >= 9 && M <= 64) {
        const int n_mb = (total_nt + 1) >> 1, splits = iq_qe_q8_splits(n_tiles * n_mb, n_groups);
        float* partials = iq_qe_q8_q4_get_partials((size_t)splits * (size_t)n_mb * (size_t)n_tiles * 16u * (size_t)M, stream);
        if (partials != nullptr) {
            gemm_iq_qe_q8_q4_splitk_kernel<IQ_KIND_Q8_0><<<n_tiles * n_mb * splits, 256, 0, stream>>>(
                (const uint8_t*)W, (const uint4*)xq, nullptr, partials, rows, n_groups, n_tiles, n_mb, splits, M, m_pad);
            gemm_iq_qe_q8_splitk_reduce_kernel<<<n_tiles * n_mb, 256, 0, stream>>>(
                partials, sx, (half*)Y_f16, rows, n_tiles, n_mb, splits, y_stride, M);
            q4tc_check_cuda(cudaGetLastError(), "iq_qe_q8_dispatch splitk launch");
            return true;
        }
    }
    const int TN = (n_tiles <= 32 && total_nt >= 8) ? 2 : (total_nt <= 4 ? total_nt : 4);
    const dim3 grid(n_tiles, (total_nt + TN - 1) / TN);
    if (TN == 1) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q8_0, 1><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, nullptr, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else if (TN == 2) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q8_0, 2><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, nullptr, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else if (TN == 3) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q8_0, 3><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, nullptr, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q8_0, 4><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, nullptr, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    q4tc_check_cuda(cudaGetLastError(), "iq_qe_q8_dispatch launch");
    return true;
}

static bool iq_qe_q4k_dispatch(const void* W, const void* xq, const void* xs8,
    const float* sx, void* Y_f16, int rows, int cols, int M, int m_pad, int y_stride, cudaStream_t stream) {
    iq_qe_q8_q4_check("iq_qe_q4k_dispatch: invalid argument", W, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, xs8, true);
    const int n_tiles = rows >> 4, n_groups = cols >> 8, total_nt = m_pad >> 3;
    if (n_tiles <= 32 && M >= 2 && M <= 64) {
        const int n_mb = (total_nt + 1) >> 1, splits = iq_qe_q8_splits(n_tiles * n_mb, n_groups);
        const size_t elems = (size_t)splits * (size_t)n_mb * (size_t)n_tiles * 16u * (size_t)M;
        if (elems <= IQ_QE_Q8_Q4_MAX_PARTIALS) {
            float* partials = iq_qe_q8_q4_get_partials(elems, stream);
            if (partials != nullptr) {
                gemm_iq_qe_q8_q4_splitk_kernel<IQ_KIND_Q4K><<<n_tiles * n_mb * splits, 256, 0, stream>>>(
                    (const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, partials,
                    rows, n_groups, n_tiles, n_mb, splits, M, m_pad);
                gemm_iq_qe_q8_splitk_reduce_kernel<<<n_tiles * n_mb, 256, 0, stream>>>(
                    partials, sx, (half*)Y_f16, rows, n_tiles, n_mb, splits, y_stride, M);
                q4tc_check_cuda(cudaGetLastError(), "iq_qe_q4k_dispatch splitk launch");
                return true;
            }
        }
    }
    const int TN = total_nt <= 4 ? total_nt : 4;
    const dim3 grid(n_tiles, (total_nt + TN - 1) / TN);
    if (TN == 1) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q4K, 1><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else if (TN == 2) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q4K, 2><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else if (TN == 3) gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q4K, 3><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    else gemm_iq_qe_q8_q4_warpsplit_kernel<IQ_KIND_Q4K, 4><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, sx, (half*)Y_f16, M, rows, n_groups, m_pad, y_stride);
    q4tc_check_cuda(cudaGetLastError(), "iq_qe_q4k_dispatch launch");
    return true;
}

bool iq_qe_q8_q4_dispatch(const void* W, int kind, const void* xq, const void* xs8,
    const float* sx, void* Y_f16, int rows, int cols, int M, int m_pad, int y_stride, cudaStream_t stream) {
    if (kind == IQ_KIND_Q8_0) return iq_qe_q8_dispatch(W, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream);
    if (kind == IQ_KIND_Q4K) return iq_qe_q4k_dispatch(W, xq, xs8, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream);
    return false;
}

extern "C" void glimmer_iq_qe_q8_kv_pair_mma(const void* Wk, const void* Wv, const void* xq,
    const float* sx, void* Yk, void* Yv, int kv_rows, int cols, int M, int m_pad,
    int y_stride, cudaStream_t stream) {
    if (!Wk || !Wv || !xq || !sx || !Yk || !Yv)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_q8_kv_pair_mma: null pointer");
    if (M < 2 || kv_rows <= 0 || cols <= 0 || (cols % 256) != 0 ||
        m_pad < 8 || (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < kv_rows)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_q8_kv_pair_mma: invalid shape");
    const int n_tiles_each = (kv_rows + 15) >> 4, pair_blocks = n_tiles_each * 2;
    const int n_mb = ((m_pad >> 3) + 1) >> 1;
    if (M >= 9 && M <= 48) {
        const int splits = iq_qe_q8_splits(pair_blocks * n_mb, cols >> 8);
        float* partials = (splits > 1) ? iq_qe_q8_q4_get_partials(
            (size_t)splits * (size_t)n_mb * (size_t)pair_blocks * 16u * (size_t)M, stream) : nullptr;
        if (partials != nullptr) {
            gemm_iq_qe_q8_kv_splitk_kernel<<<pair_blocks * n_mb * splits, 256, 0, stream>>>(
                (const uint8_t*)Wk, (const uint8_t*)Wv, (const uint4*)xq, partials,
                kv_rows, cols >> 8, pair_blocks, n_mb, splits, M, m_pad);
            gemm_iq_qe_q8_kv_reduce_kernel<<<pair_blocks * n_mb, 256, 0, stream>>>(
                partials, sx, (half*)Yk, (half*)Yv, kv_rows, n_tiles_each, n_mb, splits, y_stride, M);
            q4tc_check_cuda(cudaGetLastError(), "glimmer_iq_qe_q8_kv_pair_mma splitk launch");
            return;
        }
    }
    gemm_iq_qe_q8_kv_direct_kernel<<<pair_blocks * n_mb, 256, 0, stream>>>(
        (const uint8_t*)Wk, (const uint8_t*)Wv, (const uint4*)xq, sx,
        (half*)Yk, (half*)Yv, kv_rows, cols >> 8, n_tiles_each, n_mb, y_stride, M, m_pad);
    q4tc_check_cuda(cudaGetLastError(), "glimmer_iq_qe_q8_kv_pair_mma launch");
}
