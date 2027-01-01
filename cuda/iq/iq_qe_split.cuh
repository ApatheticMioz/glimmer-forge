#pragma once
#include "iq_qe_ora_codec.cuh"

// IQ-QE for dual-half zero-min kinds: IQ2_S (1312 B, 48 mats), Q3K (1824 B,
// 30 mats), IQ2_XS (1184 B, 22 mats). No xs8/min term, no s_w transpose,
// sx[tok] once at store. (iq_tables.cuh:19 spells it IQ_KIND_Q3K.) Slabs:
// IQ2_S lane-major k4-tiled (1312 B, zero growth): [0..32) d half2; per k4 at
// 32+k4*320: +0..128 u32 idxw[2 sub][8 r][2 g] bytes [A[g],A[g+2],C[g],C[g+2]];
// +128..256 u16 sgn[2 sub][32 lane] nibbles [a0,a2,a1,a3]; +256..320 u32
// hdr[2 sub][8 r] bytes QH0,QH1,scr,schi.
// Q3K lane-major k4-tiled (1824 B): [0..32) d; per k4 at 32+k4*448:
// +0..256 u32 qs[2 sub][32 lane] (bytes a0,a2,a1,a3); +256..384 u16 hm
// [2 sub][32 lane] (nibbles a0,a2,a1,a3); +384..448 u32 sc[2 sub][8 r]
// (bytes signed6+32). IQ2_XS [0..32] d, [32..160] u16 scp, [160..] uint4 qs.
// Per k32, a0/a1 = low-16 k (row r / r+8), a2/a3 = high-16 k, each with
// its own integer scale (nibble 0/1 for IQ2_S/IQ2_XS, signed-byte-32 for
// Q3K). Two masked zero-C mma.m16n8k32.s32.s8.s8 calls per k32 --
// (a0,a1,0,0) then (0,0,a2,a3) -- sq[4] in exact int32 over 8 k32s,
// folded once per g (d*0.125f IQ2_S/IQ2_XS, i.e. (1+2*nib)/8; d for Q3K).
// LUTs are uint32_t halves: warpsplit R=1 (8 KiB IQ2_S, 4 KiB IQ2_XS, 0 B
// Q3K), persistent R=4 / R=8 (32 KiB each, 0 B Q3K).

void iq_qe_split_register_all(cudaStream_t stream);

static __device__ __forceinline__ void iq_qe_split_mma_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
// Staged SMEM only (decode_stage hdr/idx/sgn/lane planes): volatile so the
// compiler cannot cache a word across k4 ring stages.
static __device__ __forceinline__ uint32_t iq_qe_split_lds32(uint32_t s) {
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s)); return v;
}
// Immutable SMEM only: the warpsplit s_grid and the persistent replicated
// LUT, each populated once before __syncthreads() and never rewritten.
static __device__ __forceinline__ uint32_t iq_qe_split_lds32_imm(uint32_t s) {
    uint32_t v; asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s)); return v;
}
static __device__ __forceinline__ uint32_t iq_qe_split_grid_half(uint32_t base, uint32_t idx, uint32_t half) {
    return iq_qe_split_lds32_imm(base + ((idx << 1u) | half) * 4u);
}
__host__ __device__ constexpr int iq_qe_split_slab_bytes(int kind) { return kind == IQ_KIND_IQ2_S ? 1312 : kind == IQ_KIND_Q3K ? 1824 : kind == IQ_KIND_IQ2_XS ? 1184 : 0; }
__host__ __device__ constexpr int iq_qe_split_tile_u4(int kind) { return kind == IQ_KIND_IQ2_S ? 20 : kind == IQ_KIND_Q3K ? 28 : 18; }  // contiguous k4 blocks IQ2_S 320 B / Q3K 448 B; IQ2_XS qs16+scp2
__host__ __device__ constexpr int iq_qe_split_lut_entries(int kind) { return kind == IQ_KIND_IQ2_S ? 1024 : kind == IQ_KIND_IQ2_XS ? 512 : 0; }
__host__ __device__ constexpr int iq_qe_split_lut_r(int kind) { return kind == IQ_KIND_IQ2_S ? 4 : kind == IQ_KIND_IQ2_XS ? 8 : 0; }
__host__ __device__ constexpr int iq_qe_split_lut_shift(int kind) { return kind == IQ_KIND_IQ2_S ? 2 : kind == IQ_KIND_IQ2_XS ? 3 : 0; }
__host__ __device__ constexpr int iq_qe_split_lut_bytes(int kind) { return iq_qe_split_lut_entries(kind) * iq_qe_split_lut_r(kind) * 8; }

struct IqQeSplitDec {
    uint32_t a0, a1, a2, a3;
    int32_t u_lo0, u_lo1, u_hi0, u_hi1;  // row r low/high, row r+8 low/high
};

// Global-memory decode (warpsplit): direct __ldg from one slab (Q3K and
// IQ2_XS; IQ2_S warpsplit uses the shared Ora codec in
// gemm_iq_qe_split_ora_warpsplit_kernel below).
template <int KIND>
static __device__ __forceinline__ IqQeSplitDec iq_qe_split_decode_global(
    const uint8_t* slab, int k32, int r, int c, uint32_t grid_base) {
    static_assert(KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS,
                  "split decode_global: Q3K or IQ2_XS only");
    IqQeSplitDec d{};
    if constexpr (KIND == IQ_KIND_Q3K) {
        const int k4 = k32 >> 1, sub = k32 & 1, lane = r * 4 + c;
        const uint8_t* blk = slab + 32 + k4 * 448;
        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + sub * 128) + lane);
        const uint32_t hw = static_cast<uint32_t>(
            __ldg(reinterpret_cast<const uint16_t*>(blk + 256 + sub * 64) + lane));
        const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(blk + 384 + sub * 32) + r);
        d.u_lo0 = static_cast<int32_t>(sw & 0xFFu) - 32;
        d.u_lo1 = static_cast<int32_t>((sw >> 8) & 0xFFu) - 32;
        d.u_hi0 = static_cast<int32_t>((sw >> 16) & 0xFFu) - 32;
        d.u_hi1 = static_cast<int32_t>(sw >> 24) - 32;
        // grid_base holds the 4096-entry combined (qs byte, h4 nibble) LUT
        // built in SMEM for warpsplit; 4 LDS.32 replace u2_expand+mask math.
        auto lut = [&](uint32_t byte8, uint32_t h4) {
            return iq_qe_split_lds32_imm(grid_base + (((byte8 & 0xFFu) << 4) | (h4 & 0xFu)) * 4u);
        };
        d.a0 = lut(qw, hw);
        d.a2 = lut(qw >> 8, hw >> 4);
        d.a1 = lut(qw >> 16, hw >> 8);
        d.a3 = lut(qw >> 24, hw >> 12);
    } else {  // IQ_KIND_IQ2_XS
        const uint32_t scp = __ldg(reinterpret_cast<const uint16_t*>(slab + 32) + k32 * 8 + r);
        const uint32_t scr = scp & 0xFFu, schi = scp >> 8;
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 160) + k32 * 8 + r);
        const int qsh = (c >> 1) * 16, half = c & 1;
        const uint32_t q0r = (qs.x >> qsh) & 0xFFFFu, q1r = (qs.y >> qsh) & 0xFFFFu;
        const uint32_t q0hi = (qs.z >> qsh) & 0xFFFFu, q1hi = (qs.w >> qsh) & 0xFFFFu;
        d.a0 = apply_ksigns7(iq_qe_split_grid_half(grid_base, q0r & 511u, half), q0r >> 9, half);
        d.a2 = apply_ksigns7(iq_qe_split_grid_half(grid_base, q1r & 511u, half), q1r >> 9, half);
        d.a1 = apply_ksigns7(iq_qe_split_grid_half(grid_base, q0hi & 511u, half), q0hi >> 9, half);
        d.a3 = apply_ksigns7(iq_qe_split_grid_half(grid_base, q1hi & 511u, half), q1hi >> 9, half);
        d.u_lo0 = 1 + 2 * static_cast<int32_t>(scr & 0xFu);  d.u_lo1 = 1 + 2 * static_cast<int32_t>(scr >> 4);
        d.u_hi0 = 1 + 2 * static_cast<int32_t>(schi & 0xFu); d.u_hi1 = 1 + 2 * static_cast<int32_t>(schi >> 4);
    }
    return d;
}

// Warpsplit: M = 2..32, one CTA per 16-row tile, 4 warps split-K over g.
template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_split_warpsplit_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride) {
    static_assert(KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS,
                  "split warpsplit: Q3K or IQ2_XS only (IQ2_S uses the Ora warpsplit kernel)");
    static_assert(TN >= 1 && TN <= 4, "split warpsplit TN must be 1..4");
    constexpr int SLAB_BYTES = iq_qe_split_slab_bytes(KIND);
    constexpr int LUT_ENTRIES = iq_qe_split_lut_entries(KIND);
    constexpr bool HAS_LUT = (LUT_ENTRIES > 0);
    constexpr bool HAS_Q3LUT = (KIND == IQ_KIND_Q3K);
    __shared__ __align__(16) uint32_t s_grid[HAS_LUT ? LUT_ENTRIES * 2 : 1];  // 8/4 KiB, 0 for Q3K
    __shared__ __align__(16) uint32_t s_q3lut[HAS_Q3LUT ? 4096 : 1];          // 16 KiB Q3K combined LUT
    __shared__ __align__(16) float s_red[4][16][TN * 8];                      // <= 8 KiB
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3, tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;
    if constexpr (HAS_LUT) {
        const uint32_t* g32 = reinterpret_cast<const uint32_t*>(KIND == IQ_KIND_IQ2_S ? c_iq2s_grid : c_iq2xs_grid);
        for (int i = tid; i < LUT_ENTRIES / 2; i += 128)  // ENTRIES*2 u32 = ENTRIES/2 uint4
            reinterpret_cast<uint4*>(s_grid)[i] = __ldg(reinterpret_cast<const uint4*>(g32) + i);
    } else if constexpr (HAS_Q3LUT) {
        for (int i = tid; i < 1024; i += 128)
            reinterpret_cast<uint4*>(s_q3lut)[i] =
                __ldg(reinterpret_cast<const uint4*>(c_q3k_lut) + i);
    }
    __syncthreads();
    const uint32_t grid_base = HAS_Q3LUT ? chunk_smem_addr(s_q3lut) : chunk_smem_addr(s_grid);
    int32_t sq[TN][4]; float acc[TN][4];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    }
    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB_BYTES;
    auto load_d = [&](int gg, float& lo, float& hi) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(tile_base + (size_t)gg * SLAB_BYTES + r * 4)), lo, hi);
    };
    float d_lo = 0.0f, d_hi = 0.0f; bool have_d = false;
    for (int g = wid; g < n_groups; g += 4) {
        if (!have_d) load_d(g, d_lo, d_hi);
        const int g_next = g + 4, has_next = g_next < n_groups;
        float nd_lo = 0.0f, nd_hi = 0.0f;
        if (has_next) load_d(g_next, nd_lo, nd_hi);
        const uint8_t* slab = tile_base + (size_t)g * SLAB_BYTES;
        #pragma unroll 4
        for (int k4 = 0; k4 < 4; ++k4) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k32 = 2 * k4 + sub;
                const IqQeSplitDec dec = iq_qe_split_decode_global<KIND>(slab, k32, r, c, grid_base);
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + tn) * 4 + k4) * 32 + lane);
                    const uint32_t bv0 = sub ? bv.z : bv.x;
                    const uint32_t bv1 = sub ? bv.w : bv.y;
                    int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                    iq_qe_split_mma_zero(d0, d1, d2, d3, dec.a0, dec.a1, 0u, 0u, bv0, bv1);
                    iq_qe_split_mma_zero(e0, e1, e2, e3, 0u, 0u, dec.a2, dec.a3, bv0, bv1);
                    sq[tn][0] += dec.u_lo0 * d0; sq[tn][1] += dec.u_lo0 * d1;
                    sq[tn][2] += dec.u_hi0 * d2; sq[tn][3] += dec.u_hi0 * d3;
                    sq[tn][0] += dec.u_lo1 * e0; sq[tn][1] += dec.u_lo1 * e1;
                    sq[tn][2] += dec.u_hi1 * e2; sq[tn][3] += dec.u_hi1 * e3;
                }
            }
        }
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            if constexpr (KIND == IQ_KIND_Q3K) {
                acc[tn][0] += d_lo * (float)sq[tn][0]; acc[tn][1] += d_lo * (float)sq[tn][1];
                acc[tn][2] += d_hi * (float)sq[tn][2]; acc[tn][3] += d_hi * (float)sq[tn][3];
            } else {
                acc[tn][0] += (d_lo * 0.125f) * (float)sq[tn][0]; acc[tn][1] += (d_lo * 0.125f) * (float)sq[tn][1];
                acc[tn][2] += (d_hi * 0.125f) * (float)sq[tn][2]; acc[tn][3] += (d_hi * 0.125f) * (float)sq[tn][3];
            }
            sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        }
        if (has_next) { d_lo = nd_lo; d_hi = nd_hi; have_d = true; } else have_d = false;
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
            const int t0 = tn * 8 + 2 * c;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                f0 += s_red[w][r][t0]; f1 += s_red[w][r][t0 + 1];
                f2 += s_red[w][r + 8][t0]; f3 += s_red[w][r + 8][t0 + 1];
            }
            const int row0 = tile * 16 + r, row1 = row0 + 8;
            if (t0 < M) {
                Y[(size_t)t0 * y_stride + row0] = __float2half(f0 * sx[t0]);
                Y[(size_t)t0 * y_stride + row1] = __float2half(f2 * sx[t0]);
            }
            if (t0 + 1 < M) {
                Y[(size_t)(t0 + 1) * y_stride + row0] = __float2half(f1 * sx[t0 + 1]);
                Y[(size_t)(t0 + 1) * y_stride + row1] = __float2half(f3 * sx[t0 + 1]);
            }
        }
    }
}

// Ora warpsplit for IQ2_S (M = 2..32): same 16-row / 4-warp / group-split
// topology and epilogue as the Q3K kernel above (no barriers in the K
// loop), with the shared Ora codec (m16n8k16 x2 dual-half decode), one-k4
// rolling weight prefetch, per-group header load and x B fragments hoisted
// to one uint4 load per (tn, k4). SMEM: 8 KiB grid LUT + 8 KiB reduction
// tile = 16.4 KiB (4 CTAs/SM). Microbench (M=32): +8..15% over the
// committed masked-mma32 warpsplit kernel; LB4 beats LB5/LB6 on all
// measured shapes, so the kernel is fixed at launch_bounds(128, 4).
template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_split_ora_warpsplit_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride) {
    static_assert(KIND == IQ_KIND_IQ2_S, "split Ora warpsplit: IQ2_S only");
    static_assert(TN >= 1 && TN <= 4, "split Ora warpsplit TN must be 1..4");
    using Tr = IqQeOraWsTrait<KIND>;
    using Slot = typename Tr::type;
    constexpr int SLAB = Tr::SLAB;
    constexpr int GRID_N = Tr::GRID_N;
    __shared__ __align__(16) uint32_t s_grid[GRID_N];
    __shared__ __align__(16) uint32_t s_sgn[1];
    __shared__ float s_red[4][16][TN * 8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3, tile = blockIdx.x;
    if (tile >= (rows >> 4)) return;
    {
        const uint32_t* g32 = reinterpret_cast<const uint32_t*>(c_iq2s_grid);
        for (int i = tid; i < GRID_N; i += 128)
            s_grid[i] = __ldg(g32 + i);
    }
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    int32_t sq[TN][4];
    float acc[TN][4];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    }
    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB;
    Slot cur{};
    if (wid < n_groups) cur = Tr::load(tile_base + (size_t)wid * SLAB, 0, lane, r);
    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = tile_base + (size_t)g * SLAB;
        const uint8_t* slab_next = (g + 4 < n_groups)
            ? (tile_base + (size_t)(g + 4) * SLAB) : nullptr;
        IqQeOraWsHdr h{};
        iq_qe_ora_ws_load_hdr<KIND>(slab, r, h);
        #pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            Slot nxt{};
            if (k4 < 3) nxt = Tr::load(slab, k4 + 1, lane, r);
            else if (slab_next) nxt = Tr::load(slab_next, 0, lane, r);
            uint4 bvv[TN];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn)
                bvv[tn] = __ldg(xq4 + (((size_t)g * TN + tn) * 4 + k4) * 32 + lane);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub)
                iq_qe_ora_ws_k32<KIND, TN>(cur, sub, 2 * k4 + sub, c, h,
                                           grid_base, 0u, bvv, sq);
            cur = nxt;
        }
        iq_qe_ora_ws_fold<KIND, TN>(h, acc, sq);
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
            const int t0 = tn * 8 + 2 * c;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                f0 += s_red[w][r][t0]; f1 += s_red[w][r][t0 + 1];
                f2 += s_red[w][r + 8][t0]; f3 += s_red[w][r + 8][t0 + 1];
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

template <int KIND>
inline void launch_iq_qe_split_warpsplit(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream) {
    const int total_nt = m_pad >> 3, n_groups = cols / GL_GROUP;
    const dim3 grid(rows >> 4);
    if constexpr (KIND == IQ_KIND_IQ2_S) {
        #define IQ_QE_SPLIT_ORA_WS_TN(TN) \
            gemm_iq_qe_split_ora_warpsplit_kernel<KIND, TN><<<grid, 128, 0, stream>>>( \
                (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride)
        if (total_nt == 1) IQ_QE_SPLIT_ORA_WS_TN(1);
        else if (total_nt == 2) IQ_QE_SPLIT_ORA_WS_TN(2);
        else if (total_nt == 3) IQ_QE_SPLIT_ORA_WS_TN(3);
        else if (total_nt == 4) IQ_QE_SPLIT_ORA_WS_TN(4);
        else q4tc_check_cuda(cudaErrorInvalidValue, "launch_iq_qe_split_warpsplit: TN must be 1..4");
        #undef IQ_QE_SPLIT_ORA_WS_TN
    } else {
        #define IQ_QE_SPLIT_WS_TN(TN) \
            gemm_iq_qe_split_warpsplit_kernel<KIND, TN><<<grid, 128, 0, stream>>>( \
                (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride)
        if (total_nt == 1) IQ_QE_SPLIT_WS_TN(1);
        else if (total_nt == 2) IQ_QE_SPLIT_WS_TN(2);
        else if (total_nt == 3) IQ_QE_SPLIT_WS_TN(3);
        else if (total_nt == 4) IQ_QE_SPLIT_WS_TN(4);
        else q4tc_check_cuda(cudaErrorInvalidValue, "launch_iq_qe_split_warpsplit: TN must be 1..4");
        #undef IQ_QE_SPLIT_WS_TN
    }
}

// Staged decode (persistent): wbase = stage base + tile_local * TILE_B.
// Q3K stages one contiguous 448 B k4 block per tile (qs/hm/sc planes).
template <int KIND>
static __device__ __forceinline__ IqQeSplitDec iq_qe_split_decode_stage(
    uint32_t wbase, int sub, int r, int c, uint32_t lut_lane_base, int lut_shift) {
    IqQeSplitDec d{};
    [[maybe_unused]] const int idx32 = sub * 8 + r;
    [[maybe_unused]] auto lut_half = [&](uint32_t idx, uint32_t half) {
        return iq_qe_split_lds32_imm(lut_lane_base + (((idx << 1u) | half) << (lut_shift + 2)));
    };
    if constexpr (KIND == IQ_KIND_IQ2_S) {
        const int g = c >> 1;
        const uint32_t H = iq_qe_split_lds32(wbase + 256 + sub * 32 + r * 4);
        const uint32_t W = iq_qe_split_lds32(wbase + sub * 64 + (r * 2 + g) * 4);
        const uint32_t Sp = iq_qe_split_lds32(wbase + 128 + sub * 64 + (r * 4 + (c & 2)) * 2);
        const uint32_t S = (c & 1) ? (Sp >> 16) : (Sp & 0xFFFFu);
        const uint32_t scr = (H >> 16) & 0xFFu, schi = H >> 24;
        const uint32_t qh = (H >> ((c & 2) << 2)) & 0xFFu;
        const uint32_t i0 = (W & 0xFFu) | ((qh & 3u) << 8);
        const uint32_t i2 = ((W >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
        const uint32_t i1 = ((W >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
        const uint32_t i3 = (W >> 24) | ((qh >> 6) << 8);
        d.a0 = apply_sign4(lut_half(i0, c & 1), S & 0xFu);
        d.a2 = apply_sign4(lut_half(i2, c & 1), (S >> 4) & 0xFu);
        d.a1 = apply_sign4(lut_half(i1, c & 1), (S >> 8) & 0xFu);
        d.a3 = apply_sign4(lut_half(i3, c & 1), S >> 12);
        d.u_lo0 = 1 + 2 * (int32_t)(scr & 0xFu);  d.u_lo1 = 1 + 2 * (int32_t)(scr >> 4);
        d.u_hi0 = 1 + 2 * (int32_t)(schi & 0xFu); d.u_hi1 = 1 + 2 * (int32_t)(schi >> 4);
    } else if constexpr (KIND == IQ_KIND_IQ2_XS) {
        const uint4 qs = chunk_lds4(wbase + idx32 * 16);
        const uint32_t scw = iq_qe_split_lds32(wbase + 256 + (idx32 >> 1) * 4);
        const uint32_t scp = (idx32 & 1) ? (scw >> 16) : (scw & 0xFFFFu);
        const uint32_t scr = scp & 0xFFu, schi = scp >> 8;
        const int qsh = (c >> 1) * 16, half = c & 1;
        const uint32_t q0r = (qs.x >> qsh) & 0xFFFFu, q1r = (qs.y >> qsh) & 0xFFFFu;
        const uint32_t q0hi = (qs.z >> qsh) & 0xFFFFu, q1hi = (qs.w >> qsh) & 0xFFFFu;
        d.a0 = apply_ksigns7(lut_half(q0r & 511u, half), q0r >> 9, half);
        d.a2 = apply_ksigns7(lut_half(q1r & 511u, half), q1r >> 9, half);
        d.a1 = apply_ksigns7(lut_half(q0hi & 511u, half), q0hi >> 9, half);
        d.a3 = apply_ksigns7(lut_half(q1hi & 511u, half), q1hi >> 9, half);
        d.u_lo0 = 1 + 2 * (int32_t)(scr & 0xFu);  d.u_lo1 = 1 + 2 * (int32_t)(scr >> 4);
        d.u_hi0 = 1 + 2 * (int32_t)(schi & 0xFu); d.u_hi1 = 1 + 2 * (int32_t)(schi >> 4);
    } else {  // Q3K
        const int lane = r * 4 + c;
        const uint32_t qw = iq_qe_split_lds32(wbase + sub * 128 + lane * 4);
        const uint32_t hmw = iq_qe_split_lds32(wbase + 256 + sub * 64 + (lane >> 1) * 4);
        const uint32_t hw = (lane & 1) ? (hmw >> 16) : (hmw & 0xFFFFu);
        const uint32_t sw = iq_qe_split_lds32(wbase + 384 + sub * 32 + r * 4);
        d.u_lo0 = static_cast<int32_t>(sw & 0xFFu) - 32;
        d.u_lo1 = static_cast<int32_t>((sw >> 8) & 0xFFu) - 32;
        d.u_hi0 = static_cast<int32_t>((sw >> 16) & 0xFFu) - 32;
        d.u_hi1 = static_cast<int32_t>(sw >> 24) - 32;
        const uint32_t n0 = hw & 0xFu, n2 = (hw >> 4) & 0xFu;
        const uint32_t n1 = (hw >> 8) & 0xFu, n3 = (hw >> 12) & 0xFu;
        d.a0 = u2_expand_byte(qw & 0xFFu)         | q3_h4_sub4_mask(n0);
        d.a2 = u2_expand_byte((qw >> 8) & 0xFFu)  | q3_h4_sub4_mask(n2);
        d.a1 = u2_expand_byte((qw >> 16) & 0xFFu) | q3_h4_sub4_mask(n1);
        d.a3 = u2_expand_byte(qw >> 24)           | q3_h4_sub4_mask(n3);
    }
    return d;
}

// Persistent: cp.async.cg + mbarrier, K-split on g_qe_ticket/flags/ws,
// rgrp L2 swizzle, bar_live re-init per work unit. Stages per k4: IQ2_S
// contiguous 320 B k4 block (20 uint4); Q3K contiguous 448 B k4 block
// (28 uint4); IQ2_XS qs (16) + scp (2); d via __ldg.
template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK = 1>
__global__ void __launch_bounds__(256, MIN_BLK)
gemm_iq_qe_split_persistent_kernel(
    const uint4* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int n_tiles,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work,
    int nrb, int ntb, int rgrp, int y_stride) {
    static_assert(RW * TW == 8, "split persistent CTA must be 8 warps");
    static_assert(NS >= 2 && NS <= 11, "NS must fit the mbarrier ring safely");
    static_assert(MR * NT <= 16, "K-split workspace assumes MR*NT <= 16");
    constexpr bool IS_IQ2S = (KIND == IQ_KIND_IQ2_S);
    constexpr bool IS_Q3K = (KIND == IQ_KIND_Q3K);
    constexpr int CTA_TILES = RW * MR, ROWS = CTA_TILES * 16, TOK = TW * NT * 8, NTC = TOK / 8;
    constexpr int SLAB_BYTES = iq_qe_split_slab_bytes(KIND), SLAB_U4 = SLAB_BYTES / 16;
    constexpr int TILE_U4 = iq_qe_split_tile_u4(KIND), TILE_B = TILE_U4 * 16;
    constexpr int WB = ROWS * TILE_U4, XB = TOK * 64, ST = WB + XB;
    constexpr int NW_TOTAL = WB / 16, NX_TOTAL = XB / 16;
    constexpr int NW = (NW_TOTAL + 255) / 256, NX = (NX_TOTAL + 255) / 256;
    constexpr int LUT_ENTRIES = iq_qe_split_lut_entries(KIND), LUT_R = iq_qe_split_lut_r(KIND);
    constexpr int LUT_SHIFT = iq_qe_split_lut_shift(KIND), LUT_BYTES = iq_qe_split_lut_bytes(KIND);
    constexpr bool HAS_LUT = (LUT_ENTRIES > 0);
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + LUT_BYTES;
    static_assert((SLAB_BYTES % 16) == 0 && (WB % 16) == 0 && (XB % 16) == 0, "cp.async.cg 16 B alignment");
    static_assert(SMEM_BYTES <= 101376, "split IQ-QE SMEM over sm_86/89/120 opt-in limit");
    static_assert(MIN_BLK == 1, "MIN_BLK must be 1");

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0 = chunk_smem_addr(sm);
    const uint32_t full = s0 + NS * ST, empty = full + NS * 8, lut_base = empty + NS * 8;
    __shared__ int s_work; __shared__ unsigned s_arr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rw = warp / TW, tw = warp % TW, r = lane >> 2, c = lane & 3, total_nt = m_pad >> 3;
    const uint32_t lut_lane_base = HAS_LUT ? lut_base + (uint32_t)(lane & (LUT_R - 1)) * 4u : lut_base;
    bool bar_live = false;
    if constexpr (HAS_LUT) {
        const uint32_t* g32 = reinterpret_cast<const uint32_t*>(IS_IQ2S ? c_iq2s_grid : c_iq2xs_grid);
        uint32_t* lut_ptr = reinterpret_cast<uint32_t*>(sm + NS * ST + 2 * NS * 8);
        constexpr int LUT_U4 = LUT_ENTRIES * LUT_R / 2;
        for (int i = tid; i < LUT_U4; i += 256) {
            const uint32_t v = g32[(i * 4) / LUT_R];
            reinterpret_cast<uint4*>(lut_ptr)[i] = make_uint4(v, v, v, v);
        }
    }
    __syncthreads();
    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;
        int unit, g_beg, g_end; bool is_ksplit = false; int tail_i = 0, k_idx = 0;
        if (work_id < full_units) { unit = work_id; g_beg = 0; g_end = n_groups; }
        else {
            is_ksplit = true; k_idx = work_id - full_units; tail_i = k_idx / k_q;
            const int piece = k_idx - tail_i * k_q; unit = full_units + tail_i;
            g_beg = (piece * n_groups) / k_q; g_end = ((piece + 1) * n_groups) / k_q;
        }
        const int grp = unit / (rgrp * ntb);
        const int gsz = (rgrp < nrb - grp * rgrp) ? rgrp : (nrb - grp * rgrp);
        const int ix = unit - grp * rgrp * ntb, row_blk = grp * rgrp + ix % gsz, tok_blk = ix / gsz;
        const int tile0 = row_blk * CTA_TILES, tok_nt0 = tok_blk * NTC;
        if (tid == 0) {
            if (bar_live) for (int i = 0; i < NS; ++i) { chunk_bar_inval(full + i * 8); chunk_bar_inval(empty + i * 8); }
            for (int i = 0; i < NS; ++i) { chunk_bar_init(full + i * 8, 256); chunk_bar_init(empty + i * 8, 8); }
            bar_live = true;
        }
        __syncthreads();
        const int g_cnt = g_end - g_beg, NK = g_cnt * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;
        const uint4* wp[NW]; bool wvalid[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = tid + u * 256;
            if (idx < NW_TOTAL) {
                const int tile_local = idx / TILE_U4, local = idx % TILE_U4, tile = tile0 + tile_local;
                wvalid[u] = (tile < n_tiles);
                const uint4* base = W + ((size_t)tile * n_groups + g_beg) * SLAB_U4;
                if constexpr (IS_IQ2S || IS_Q3K) {
                    wp[u] = base + 2 + local;  // contiguous k4 block (320/448 B)
                } else {
                    if (local < 16) wp[u] = base + 10 + local;
                    else wp[u] = base + 2 + (local - 16);
                }
                if (!wvalid[u]) wp[u] = W;
            } else { wvalid[u] = false; wp[u] = W; }
        }
        const uint4* xp[NX]; bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int idx = tid + u * 256;
            if (idx < NX_TOTAL) {
                const int nt = tok_nt0 + (idx >> 5);
                xok[u] = (nt < total_nt);
                xp[u] = xok[u] ? (xq4 + ((size_t)g_beg * total_nt + nt) * 128 + (idx & 31)) : xq4;
            } else { xok[u] = false; xp[u] = xq4; }
        }
        const size_t xg_step = (size_t)total_nt * 128 - 96;
        auto issue = [&](int k4) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) { const int idx = tid + u * 256; if (idx < NW_TOTAL) chunk_cp16_pred(d + idx * 16, wp[u], wvalid[u]); }
            #pragma unroll
            for (int u = 0; u < NX; ++u) { const int idx = tid + u * 256; if (idx < NX_TOTAL) chunk_cp16_pred(d + WB + idx * 16, xp[u], xok[u]); }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL && wvalid[u]) {
                    if constexpr (IS_IQ2S || IS_Q3K) {
                        wp[u] += (k4 == 3) ? (SLAB_U4 - 3 * TILE_U4) : TILE_U4;
                    } else {
                        const int local = idx % TILE_U4;
                        const int step = local < 16 ? 16 : 2;
                        wp[u] += (k4 == 3) ? (SLAB_U4 - 3 * step) : step;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) if (xok[u]) xp[u] += (k4 == 3) ? xg_step : 32;
        };
        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) issue(k & 3);
        int k_issued = k_pref;
        float acc[MR][NT][4];
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n) acc[rr][n][0] = acc[rr][n][1] = acc[rr][n][2] = acc[rr][n][3] = 0.0f;
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(W);
        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            const int g = g_beg + kg;
            float d_lo[MR], d_hi[MR]; int32_t sq[MR][NT][4];
            for (int rr0 = 0; rr0 < MR; ++rr0)
                #pragma unroll
                for (int n0 = 0; n0 < NT; ++n0) sq[rr0][n0][0] = sq[rr0][n0][1] = sq[rr0][n0][2] = sq[rr0][n0][3] = 0;
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const size_t slab_off = ((size_t)tile * n_groups + g) * (size_t)SLAB_BYTES;
                if (tile < n_tiles) half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(w_bytes + slab_off + r * 4)), d_lo[rr], d_hi[rr]);
                else d_lo[rr] = d_hi[rr] = 0.0f;
            }
            #pragma unroll 1
            for (int k4 = 0; k4 < 4; ++k4) {
                chunk_bar_wait(full + ci * 8, cs & 1);
                const uint32_t so = ci * ST;
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const uint32_t wbase = s0 + so + (rw * MR + rr) * TILE_B;
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const IqQeSplitDec dec = iq_qe_split_decode_stage<KIND>(wbase, sub, r, c, lut_lane_base, LUT_SHIFT);
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            const uint4 bv = chunk_lds4(s0 + so + WB + (tw * NT + n) * 512 + lane * 16);
                            const uint32_t bv0 = sub ? bv.z : bv.x, bv1 = sub ? bv.w : bv.y;
                            int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                            iq_qe_split_mma_zero(d0, d1, d2, d3, dec.a0, dec.a1, 0u, 0u, bv0, bv1);
                            iq_qe_split_mma_zero(e0, e1, e2, e3, 0u, 0u, dec.a2, dec.a3, bv0, bv1);
                            sq[rr][n][0] += dec.u_lo0 * d0; sq[rr][n][1] += dec.u_lo0 * d1;
                            sq[rr][n][2] += dec.u_hi0 * d2; sq[rr][n][3] += dec.u_hi0 * d3;
                            sq[rr][n][0] += dec.u_lo1 * e0; sq[rr][n][1] += dec.u_lo1 * e1;
                            sq[rr][n][2] += dec.u_hi1 * e2; sq[rr][n][3] += dec.u_hi1 * e3;
                        }
                    }
                }
                __syncwarp();
                chunk_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) { ci = 0; cs++; }
                if (k_issued < NK) { issue((k4 + NS - 1) & 3); ++k_issued; }
            }
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if constexpr (IS_Q3K) {
                    acc[rr][n][0] += d_lo[rr] * (float)sq[rr][n][0]; acc[rr][n][1] += d_lo[rr] * (float)sq[rr][n][1];
                    acc[rr][n][2] += d_hi[rr] * (float)sq[rr][n][2]; acc[rr][n][3] += d_hi[rr] * (float)sq[rr][n][3];
                } else {
                    acc[rr][n][0] += (d_lo[rr] * 0.125f) * (float)sq[rr][n][0]; acc[rr][n][1] += (d_lo[rr] * 0.125f) * (float)sq[rr][n][1];
                    acc[rr][n][2] += (d_hi[rr] * 0.125f) * (float)sq[rr][n][2]; acc[rr][n][3] += (d_hi[rr] * 0.125f) * (float)sq[rr][n][3];
                }
            }
        }
        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                if (tile >= n_tiles) continue;
                const int row0 = tile * 16 + r, row1 = row0 + 8;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    if (tok0 >= m_pad) continue;
                    if (tok0 < M) {
                        Y[(size_t)tok0 * y_stride + row0] = __float2half(acc[rr][n][0] * sx[tok0]);
                        Y[(size_t)tok0 * y_stride + row1] = __float2half(acc[rr][n][2] * sx[tok0]);
                    }
                    if (tok0 + 1 < M) {
                        Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(acc[rr][n][1] * sx[tok0 + 1]);
                        Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(acc[rr][n][3] * sx[tok0 + 1]);
                    }
                }
            }
        } else {
            constexpr int NELEM = MR * NT;
            uint4* ws4 = reinterpret_cast<uint4*>(ws);
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int elem = rr * NT + n;
                ws4[((size_t)k_idx * NELEM + elem) * 256 + tid] = make_uint4(__float_as_uint(acc[rr][n][0]), __float_as_uint(acc[rr][n][1]), __float_as_uint(acc[rr][n][2]), __float_as_uint(acc[rr][n][3]));
            }
            __threadfence(); __syncthreads();
            if (tid == 0) s_arr = atomicInc(&flags[tail_i], (unsigned)(k_q - 1));
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1)) {
                __threadfence();
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const int tile = tile0 + rw * MR + rr;
                    if (tile >= n_tiles) continue;
                    const int row0 = tile * 16 + r, row1 = row0 + 8;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                        if (tok0 >= m_pad) continue;
                        const int elem = rr * NT + n;
                        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                        for (int p = 0; p < k_q; ++p) {
                            const uint4 v = __ldcg(ws4 + ((size_t)(tail_i * k_q + p) * NELEM + elem) * 256 + tid);
                            f0 += __uint_as_float(v.x); f1 += __uint_as_float(v.y); f2 += __uint_as_float(v.z); f3 += __uint_as_float(v.w);
                        }
                        if (tok0 < M) {
                            Y[(size_t)tok0 * y_stride + row0] = __float2half(f0 * sx[tok0]);
                            Y[(size_t)tok0 * y_stride + row1] = __float2half(f2 * sx[tok0]);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(f1 * sx[tok0 + 1]);
                            Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(f3 * sx[tok0 + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}
