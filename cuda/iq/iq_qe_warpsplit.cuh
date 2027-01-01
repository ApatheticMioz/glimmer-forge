#pragma once
#include "../gemm/common.cuh"
#include "iq_decode.cuh"

// High-occupancy IQ3_XXS-QE / IQ3_S-QE warpsplit GEMM for M = 2..32.
// One CTA per 16-row tile, 128 threads (4 warps), 4 warps split groups
// (g = wid, wid+4, ...). Slabs use the lane-major k4-tiled layouts from
// src/iq/pack.rs:
//   IQ3_XXS 1632 B: [0..32) d; per k4 at 32+k4*400:
//     +0..256 grid idx [lane][2 k32 x u32] (a0,a2,a1,a3 low bytes)
//     +256..384 sign4 [lane][2 k32 x u16] (a0,a2,a1,a3 nibbles)
//     +384..400 usc [r][2 k32 bytes] (lo nib = row r, hi nib = row r+8)
//   IQ3_S 1760 B: [0..32) d; [32..96) scales; per k4 at 96+k4*416:
//     +0..256 grid low bytes [lane][2 k32 x u32]
//     +256..384 sign4 [lane][2 k32 x u16]
//     +384..416 highbit nibbles [lane][1B: sub0 lo nib, sub1 hi nib]
// Lane (r,c) loads coalesced per-k4 grid/sign/high planes instead of
// broadcasting per-k32 slabs from 4 c lanes, then decodes 4 s_grid LDS
// lookups + apply_sign4 into one zeroed-C mma.m16n8k32 per k32/tn.
// Two occupancy variants are compiled (MINB=4/6): the launcher picks LB6
// for both IQ3 kinds when the 16-row tile count lands in (328, 492] (one
// wave at 6 CTAs/SM; rows=6656), otherwise LB4 avoids the low-occupancy
// second wave (rows=4096 and large shapes).
static __device__ __forceinline__ void iq_qe_ws_mma_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

static __device__ __forceinline__ uint32_t iq_qe_ws_lds32(uint32_t s) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s));
    return v;
}

template <int KIND, int TN, int MINB>
__global__ void __launch_bounds__(128, MINB)
gemm_iq_qe_warpsplit_kernel(
    const uint8_t* __restrict__ W,
    const uint4* __restrict__ xq4,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride
) {
    static_assert(KIND == IQ_KIND_IQ3_XXS || KIND == IQ_KIND_IQ3_S,
                  "warpsplit supports IQ3_XXS and IQ3_S only");
    static_assert(TN >= 1 && TN <= 4, "warpsplit TN must be 1..4 (M = 2..32)");
    constexpr bool IS_XXS = (KIND == IQ_KIND_IQ3_XXS);
    constexpr int SLAB_BYTES = IS_XXS ? 1632 : 1760;
    constexpr int GRID_ENTRIES = IS_XXS ? 256 : 512;
    constexpr int BLK_STRIDE = IS_XXS ? 400 : 416;
    constexpr int BLK_BASE = IS_XXS ? 32 : 96;

    __align__(16) __shared__ uint32_t s_grid[GRID_ENTRIES];
    __shared__ float s_red[4][16][TN * 8];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;

    {
        const uint32_t* grid = IS_XXS ? c_iq3xxs_grid : c_iq3s_grid;
        constexpr int N_U4 = GRID_ENTRIES / 4;
        for (int i = tid; i < N_U4; i += 128)
            reinterpret_cast<uint4*>(s_grid)[i] =
                __ldg(reinterpret_cast<const uint4*>(grid) + i);
    }
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    auto grid_ld = [&](uint32_t idx) { return iq_qe_ws_lds32(grid_base + idx * 4u); };

    int32_t sq[TN][4];
    float acc[TN][4];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    }

    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB_BYTES;
    float d_lo = 0.0f, d_hi = 0.0f;
    uint2 scales_hdr = make_uint2(0u, 0u);
    bool have_hdr = false;
    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = tile_base + (size_t)g * SLAB_BYTES;
        if (!have_hdr) {
            half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + r * 4)), d_lo, d_hi);
            if constexpr (!IS_XXS)
                scales_hdr = __ldg(reinterpret_cast<const uint2*>(slab + 32 + r * 8));
            have_hdr = true;
        }
        const int g_next = g + 4;
        const bool has_next = g_next < n_groups;
        float nd_lo = 0.0f, nd_hi = 0.0f;
        uint2 nscales = make_uint2(0u, 0u);
        if (has_next) {
            const uint8_t* nsb = tile_base + (size_t)g_next * SLAB_BYTES;
            half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(nsb + r * 4)), nd_lo, nd_hi);
            if constexpr (!IS_XXS)
                nscales = __ldg(reinterpret_cast<const uint2*>(nsb + 32 + r * 8));
        }

        // Per-k4 coalesced planes (all 4 k4 upfront for full MLP).
        uint2 gv[4];
        uint32_t sv[4];
        uint32_t hv[4];
        #pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const uint8_t* blk = slab + BLK_BASE + k4 * BLK_STRIDE;
            gv[k4] = __ldg(reinterpret_cast<const uint2*>(blk) + lane);
            sv[k4] = __ldg(reinterpret_cast<const uint32_t*>(blk + 256) + lane);
            if constexpr (IS_XXS) {
                hv[k4] = __ldg(reinterpret_cast<const uint16_t*>(blk + 384) + r);
            } else {
                hv[k4] = __ldg(blk + 384 + lane);
            }
        }
        #pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const uint32_t gw[2] = {gv[k4].x, gv[k4].y};
            const uint32_t sw[2] = {sv[k4] & 0xFFFFu, sv[k4] >> 16};
            const uint32_t ub[2] = {hv[k4] & 0xFu, hv[k4] >> 4};
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k32 = k4 * 2 + sub;
                const uint32_t w = gw[sub];
                const uint32_t s16 = sw[sub];
                uint32_t a0, a1, a2, a3;
                int32_t usc_lo, usc_hi;
                if constexpr (IS_XXS) {
                    const uint32_t ubute = (sub == 0) ? (hv[k4] & 0xFFu) : ((hv[k4] >> 8) & 0xFFu);
                    (void)ub;
                    const uint32_t g0 = grid_ld(w & 0xFFu);
                    const uint32_t g2 = grid_ld((w >> 8) & 0xFFu);
                    const uint32_t g1 = grid_ld((w >> 16) & 0xFFu);
                    const uint32_t g3 = grid_ld(w >> 24);
                    a0 = apply_sign4(g0, s16 & 0xFu);
                    a2 = apply_sign4(g2, (s16 >> 4) & 0xFu);
                    a1 = apply_sign4(g1, (s16 >> 8) & 0xFu);
                    a3 = apply_sign4(g3, s16 >> 12);
                    usc_lo = (int32_t)(2 * (ubute & 0xFu) + 1);
                    usc_hi = (int32_t)(2 * (ubute >> 4) + 1);
                } else {
                    const uint32_t h4 = ub[sub];
                    const uint32_t i0 = (w & 0xFFu) | ((h4 & 1u) << 8);
                    const uint32_t i2 = ((w >> 8) & 0xFFu) | (((h4 >> 1) & 1u) << 8);
                    const uint32_t i1 = ((w >> 16) & 0xFFu) | (((h4 >> 2) & 1u) << 8);
                    const uint32_t i3 = (w >> 24) | (((h4 >> 3) & 1u) << 8);
                    a0 = apply_sign4(grid_ld(i0), s16 & 0xFu);
                    a2 = apply_sign4(grid_ld(i2), (s16 >> 4) & 0xFu);
                    a1 = apply_sign4(grid_ld(i1), (s16 >> 8) & 0xFu);
                    a3 = apply_sign4(grid_ld(i3), s16 >> 12);
                    usc_lo = (int32_t)(1 + 2 * ((scales_hdr.x >> (4 * k32)) & 0xFu));
                    usc_hi = (int32_t)(1 + 2 * ((scales_hdr.y >> (4 * k32)) & 0xFu));
                }
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + tn) * 4 + k4) * 32 + lane);
                    const uint32_t bv0 = sub ? bv.z : bv.x;
                    const uint32_t bv1 = sub ? bv.w : bv.y;
                    int32_t d0, d1, d2, d3;
                    iq_qe_ws_mma_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                    sq[tn][0] += usc_lo * d0;
                    sq[tn][1] += usc_lo * d1;
                    sq[tn][2] += usc_hi * d2;
                    sq[tn][3] += usc_hi * d3;
                }
            }
        }
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            if constexpr (IS_XXS) {
                acc[tn][0] += (d_lo * 0.25f) * (float)sq[tn][0];
                acc[tn][1] += (d_lo * 0.25f) * (float)sq[tn][1];
                acc[tn][2] += (d_hi * 0.25f) * (float)sq[tn][2];
                acc[tn][3] += (d_hi * 0.25f) * (float)sq[tn][3];
            } else {
                acc[tn][0] += d_lo * (float)sq[tn][0];
                acc[tn][1] += d_lo * (float)sq[tn][1];
                acc[tn][2] += d_hi * (float)sq[tn][2];
                acc[tn][3] += d_hi * (float)sq[tn][3];
            }
            sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        }
        if (has_next) {
            d_lo = nd_lo; d_hi = nd_hi; scales_hdr = nscales; have_hdr = true;
        } else {
            have_hdr = false;
        }
    }

    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        const int t0 = tn * 8 + 2 * c;
        s_red[wid][r][t0] = acc[tn][0];
        s_red[wid][r][t0 + 1] = acc[tn][1];
        s_red[wid][r + 8][t0] = acc[tn][2];
        s_red[wid][r + 8][t0 + 1] = acc[tn][3];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int t0 = tn * 8 + 2 * c;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                f0 += s_red[w][r][t0];
                f1 += s_red[w][r][t0 + 1];
                f2 += s_red[w][r + 8][t0];
                f3 += s_red[w][r + 8][t0 + 1];
            }
            const int row0 = tile * 16 + r, row1 = row0 + 8;
            if (t0 < M) {
                const float s_t0 = sx[t0];
                if (row0 < rows) Y[(size_t)t0 * y_stride + row0] = __float2half(f0 * s_t0);
                if (row1 < rows) Y[(size_t)t0 * y_stride + row1] = __float2half(f2 * s_t0);
            }
            if (t0 + 1 < M) {
                const float s_t1 = sx[t0 + 1];
                if (row0 < rows) Y[(size_t)(t0 + 1) * y_stride + row0] = __float2half(f1 * s_t1);
                if (row1 < rows) Y[(size_t)(t0 + 1) * y_stride + row1] = __float2half(f3 * s_t1);
            }
        }
    }
}

template <int KIND, int TN>
static inline void launch_iq_qe_warpsplit_tn(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream
) {
    const int n_groups = cols / GL_GROUP;
    const dim3 grid(rows >> 4);
    const int blocks = rows >> 4;
    // IQ3_S always prefers LB4 (128-reg no-spill ILP beats 80-reg LB6).
    // IQ3_XXS picks LB6 only for the 328 < blocks <= 492 single-wave fit.
    // Microbench (rows=6656, blocks=416): LB6 wins for both IQ3 kinds at
    // M=32 and M=16; rows=4096 (blocks=256) and large shapes keep LB4.
    const bool use_lb6 = blocks > 328 && blocks <= 492;
    if (use_lb6) {
        gemm_iq_qe_warpsplit_kernel<KIND, TN, 6><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else {
        gemm_iq_qe_warpsplit_kernel<KIND, TN, 4><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    }
}

template <int KIND>
inline void launch_iq_qe_warpsplit(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream
) {
    const int total_nt = m_pad >> 3;
    if (total_nt == 1) {
        launch_iq_qe_warpsplit_tn<KIND, 1>(W, xq, sx, Y, M, rows, cols, m_pad, y_stride, stream);
    } else if (total_nt == 2) {
        launch_iq_qe_warpsplit_tn<KIND, 2>(W, xq, sx, Y, M, rows, cols, m_pad, y_stride, stream);
    } else if (total_nt == 3) {
        launch_iq_qe_warpsplit_tn<KIND, 3>(W, xq, sx, Y, M, rows, cols, m_pad, y_stride, stream);
    } else if (total_nt == 4) {
        launch_iq_qe_warpsplit_tn<KIND, 4>(W, xq, sx, Y, M, rows, cols, m_pad, y_stride, stream);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue,
                        "launch_iq_qe_warpsplit: TN must be 1..4 (M = 2..32)");
    }
}
