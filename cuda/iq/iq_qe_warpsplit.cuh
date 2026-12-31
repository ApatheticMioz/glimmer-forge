#pragma once
#include "../gemm/common.cuh"
#include "iq_decode.cuh"

// High-occupancy IQ3_XXS-QE / IQ3_S-QE warpsplit GEMM for M = 2..32.
// Exact mirror of gemm_q4tcqe_tc_warpsplit_kernel
// (cuda/gemm/q4tc_qe_decode.cu:96-250): one CTA per 16-row tile
// (dim3(rows >> 4) CTAs -- 416 on rows=6656, 1,248 on rows=19968, no SM
// starvation), 128 threads (4 warps), no g_qe_ticket / g_qe_flags /
// g_qe_ws persistent barrier state, no cp.async / mbarrier pipeline.
//
// Shared memory is only s_grid (256 entries = 1 KiB for XXS, 512 entries
// = 2 KiB for IQ3_S, loaded once by the 128 threads) plus the tiny
// warp-reduction buffer s_red[4][16][TN*8] (at most 4*16*32*4 = 8 KiB
// for TN=4), so total SMEM <= 10 KiB and 6-8 CTAs/SM are SMEM-feasible.
//
// Each warp (wid in 0..3) strides g by 4. Per group it loads the header
// d (and scales for IQ3_S) once, prefetches the next group's header
// while decoding the current group, then for each k32 = 0..7 decodes its
// own MMA-lane weights directly from global memory (lane = (r << 2) | c,
// no s_w SMEM transpose): 4 s_grid LDS.32 lookups, apply_ksigns7
// (XXS) / apply_sign4 (IQ3_S) in registers, one zeroed-C
// mma.m16n8k32.s32.s8.s8, and sq[tn][0..3] += u_sc * d_mma in int32.
// Once per g, sq is folded into acc (XXS: (d_f*0.25f)*sq; IQ3_S: d_f*sq)
// and zeroed. After the g loop, warp 0 sums the 4 warps' s_red entries,
// multiplies by sx[tok] once, and stores __half to Y[tok*y_stride+row].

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

template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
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
    constexpr int SLAB_BYTES = IS_XXS ? 1568 : 1760;
    constexpr int GRID_ENTRIES = IS_XXS ? 256 : 512;

    __align__(16) __shared__ uint32_t s_grid[GRID_ENTRIES];            // 1 KiB / 2 KiB
    __shared__ float s_red[4][16][TN * 8];               // <= 8 KiB (TN=4)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;                     // == TN by dispatch

    // Load the grid once by the 128 threads (64 / 128 uint4 loads).
    {
        const uint32_t* grid = IS_XXS ? c_iq3xxs_grid : c_iq3s_grid;
        constexpr int N_U4 = GRID_ENTRIES / 4;
        for (int i = tid; i < N_U4; i += 128)
            reinterpret_cast<uint4*>(s_grid)[i] =
                __ldg(reinterpret_cast<const uint4*>(grid) + i);
    }
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    auto grid_ld = [&](uint32_t idx) {
        return iq_qe_ws_lds32(grid_base + idx * 4u);
    };

    int32_t sq[TN][4];
    float acc[TN][4];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    }

    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB_BYTES;
    auto load_header = [&](int gg, float& lo, float& hi, uint2& scales) {
        const uint8_t* sb = tile_base + (size_t)gg * SLAB_BYTES;
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(sb + r * 4)), lo, hi);
        if constexpr (!IS_XXS)
            scales = __ldg(reinterpret_cast<const uint2*>(sb + 32 + r * 8));
        else
            scales = make_uint2(0u, 0u);
    };

    const int sh = c * 8;
    float d_lo = 0.0f, d_hi = 0.0f;
    uint2 scales_hdr = make_uint2(0u, 0u);
    bool have_hdr = false;
    for (int g = wid; g < n_groups; g += 4) {
        if (!have_hdr) load_header(g, d_lo, d_hi, scales_hdr);
        // Prefetch the next group's header while decoding this group.
        const int g_next = g + 4;
        const bool has_next = g_next < n_groups;
        float nd_lo = 0.0f, nd_hi = 0.0f;
        uint2 nscales = make_uint2(0u, 0u);
        if (has_next) load_header(g_next, nd_lo, nd_hi, nscales);

        const uint8_t* slab = tile_base + (size_t)g * SLAB_BYTES;
        auto decode_step = [&](int k32, const uint4 (&bvs)[TN]) {
            uint32_t a0, a1, a2, a3;
            int32_t usc_lo, usc_hi;
            if constexpr (IS_XXS) {
                const uint2 aux = __ldg(reinterpret_cast<const uint2*>(slab + 32 + (k32 * 8 + r) * 8));
                const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 544 + (k32 * 8 + r) * 16));
                const int l0 = c >> 1, l1 = 2 + (c >> 1);
                a0 = apply_ksigns7(grid_ld((qs.x >> sh) & 0xFFu), (aux.x >> (7 * l0)) & 127u, c & 1);
                a2 = apply_ksigns7(grid_ld((qs.y >> sh) & 0xFFu), (aux.x >> (7 * l1)) & 127u, c & 1);
                a1 = apply_ksigns7(grid_ld((qs.z >> sh) & 0xFFu), (aux.y >> (7 * l0)) & 127u, c & 1);
                a3 = apply_ksigns7(grid_ld((qs.w >> sh) & 0xFFu), (aux.y >> (7 * l1)) & 127u, c & 1);
                usc_lo = (int32_t)(2 * (aux.x >> 28) + 1);
                usc_hi = (int32_t)(2 * (aux.y >> 28) + 1);
            } else {
                const uint2 sg = __ldg(reinterpret_cast<const uint2*>(slab + 1248 + (k32 * 8 + r) * 8));
                const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(slab + 96 + ((k32 >> 1) * 8 + r) * 4));
                const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 224 + (k32 * 8 + r) * 16));
                const uint32_t qhr = (qh >> ((k32 & 1) * 8)) & 0xFFu;
                const uint32_t qhhi = (qh >> (16 + (k32 & 1) * 8)) & 0xFFu;
                const uint32_t i0 = ((qs.x >> sh) & 0xFFu) | (((qhr >> c) & 1u) << 8);
                const uint32_t i2 = ((qs.y >> sh) & 0xFFu) | (((qhr >> (4 + c)) & 1u) << 8);
                const uint32_t i1 = ((qs.z >> sh) & 0xFFu) | (((qhhi >> c) & 1u) << 8);
                const uint32_t i3 = ((qs.w >> sh) & 0xFFu) | (((qhhi >> (4 + c)) & 1u) << 8);
                a0 = apply_sign4(grid_ld(i0), (sg.x >> (c * 4)) & 0xFu);
                a2 = apply_sign4(grid_ld(i2), (sg.x >> (16 + c * 4)) & 0xFu);
                a1 = apply_sign4(grid_ld(i1), (sg.y >> (c * 4)) & 0xFu);
                a3 = apply_sign4(grid_ld(i3), (sg.y >> (16 + c * 4)) & 0xFu);
                usc_lo = (int32_t)(1 + 2 * ((scales_hdr.x >> (4 * k32)) & 0xFu));
                usc_hi = (int32_t)(1 + 2 * ((scales_hdr.y >> (4 * k32)) & 0xFu));
            }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const uint4 bv = bvs[tn];
                const uint32_t bv0 = (k32 & 1) ? bv.z : bv.x;
                const uint32_t bv1 = (k32 & 1) ? bv.w : bv.y;
                int32_t d0, d1, d2, d3;
                iq_qe_ws_mma_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                sq[tn][0] += usc_lo * d0;
                sq[tn][1] += usc_lo * d1;
                sq[tn][2] += usc_hi * d2;
                sq[tn][3] += usc_hi * d3;
            }
        };
        if constexpr (TN == 4) {
            #pragma unroll 1
            for (int k2 = 0; k2 < 4; ++k2) {
                uint4 bvs[TN];
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    bvs[tn] = __ldg(xq4 + (((size_t)g * total_nt + tn) * 4 + k2) * 32 + lane);
                decode_step(2 * k2, bvs);
                decode_step(2 * k2 + 1, bvs);
            }
        } else {
            #pragma unroll 4
            for (int k2 = 0; k2 < 4; ++k2) {
                uint4 bvs[TN];
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    bvs[tn] = __ldg(xq4 + (((size_t)g * total_nt + tn) * 4 + k2) * 32 + lane);
                decode_step(2 * k2, bvs);
                decode_step(2 * k2 + 1, bvs);
            }
        }
        // Fold once per g, then reset sq for the next group.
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
                const float s_t0 = sx[t0];  // sx[tok] applied once
                if (row0 < rows) Y[(size_t)t0 * y_stride + row0] = __float2half(f0 * s_t0);
                if (row1 < rows) Y[(size_t)t0 * y_stride + row1] = __float2half(f2 * s_t0);
            }
            if (t0 + 1 < M) {
                const float s_t1 = sx[t0 + 1];  // sx[tok] applied once
                if (row0 < rows) Y[(size_t)(t0 + 1) * y_stride + row0] = __float2half(f1 * s_t1);
                if (row1 < rows) Y[(size_t)(t0 + 1) * y_stride + row1] = __float2half(f3 * s_t1);
            }
        }
    }
}

template <int KIND>
inline void launch_iq_qe_warpsplit(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream
) {
    const int total_nt = m_pad >> 3;
    const int n_groups = cols / GL_GROUP;
    const dim3 grid(rows >> 4);
    if (total_nt == 1) {
        gemm_iq_qe_warpsplit_kernel<KIND, 1><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else if (total_nt == 2) {
        gemm_iq_qe_warpsplit_kernel<KIND, 2><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else if (total_nt == 3) {
        gemm_iq_qe_warpsplit_kernel<KIND, 3><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else if (total_nt == 4) {
        gemm_iq_qe_warpsplit_kernel<KIND, 4><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
            M, rows, n_groups, m_pad, y_stride);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue,
                        "launch_iq_qe_warpsplit: TN must be 1..4 (M = 2..32)");
    }
}
