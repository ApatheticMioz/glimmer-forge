#pragma once
#include "../gemm/common.cuh"
#include "iq_decode.cuh"

// Ora 3.1bpw 64-row RM4 IQ-QE GEMM for M = 2..64 (TN = total_nt in 1..8).
// Large-row shapes only (rows % 64 == 0 and rows / 64 >= 164 CTAs; see
// iq_qe_ora_try_launch in iq_qe_ora.cu); long-K small-row shapes run this
// kernel with KSPLIT = true (blockIdx.y = K slice, fp32 partials reduced by
// iq_qe_ora_ks_reduce_kernel); other small-row shapes keep the 16-row
// warpsplit kernels in iq_qe_warpsplit.cuh / iq_qe_split.cuh /
// iq_qe_other.cuh.
//
// One CTA = 64 rows x 32 tokens, 128 threads (4 warps): warp w owns the
// 16-row tile w and all n_groups (no split-K, no s_red reduction). x is
// staged per group in SMEM via cp.async.cg (uint4 [g][nt][4 k4][32 lanes]
// layout, TN*128 uint4 = 16 KiB per buffer at TN=8 (8 KiB at TN=4),
// double buffered, shared
// by all 4 warps). Weight planes are prefetched one k4 ahead from the
// committed lane-major slabs (same layouts as pack.rs: IQ3_S 1760 B,
// IQ3_XXS 1632 B, IQ2_S 1312 B, IQ2_XS 1184 B, IQ2_XXS 1056 B, IQ4_XS
// 2176 B), rolling across the group boundary (k4 == 3 issues the next
// group's k4 == 0). No slab/pack changes.
//
// Per-kind codec notes:
//   IQ3_S / IQ3_XXS / IQ4_XS: unchanged from the warpsplit decoders
//     (4 grid LDS + apply_sign4; IQ4_XS iq4nl PRMT; IQ4_XS hdr hoisted to
//     once per group).
//   IQ2_S / IQ2_XS: two m16n8k16 replace the two masked m16n8k32 (low-16
//     k A=(a0,a1) with B=bv.x, high-16 k A=(a2,a3) with B=bv.y); same
//     per-k16 integer scale fold.
//   IQ2_XXS / IQ2_XS: apply_ksigns7 replaced by a 128 x 2 SMEM table of
//     parity-adjusted 4-bit sign masks (m01 byte flags), 1 KiB.
// TN <= 4 MINB = 4 is the measured best config on sm_86 (LB4 wins over
// MINB 3/5/6 for every kind here). TN 5..8 use MINB = 3 and stream B
// per tn (see bv_of below): sq+acc[TN][4] alone is 64 regs at TN=8, so
// hoisting bvv[TN] (32 regs) on top would spill / lose occupancy.

struct IqQeOraSlotIQ3S  { uint2 gv; uint32_t sv; uint32_t hv; };
struct IqQeOraSlotIQ3X  { uint2 gv; uint32_t sv; uint32_t hv; };
struct IqQeOraSlotIQ2S  { uint32_t W[2], S[2], H[2]; };
struct IqQeOraSlotIQ2XS { uint32_t scp[2]; uint4 qs[2]; };
struct IqQeOraSlotIQ2X  { uint4 aux[2]; };
struct IqQeOraSlotIQ4XS { uint4 q; };

template <int KIND> struct IqQeOraTrait;

template <> struct IqQeOraTrait<IQ_KIND_IQ3_S> {
    using type = IqQeOraSlotIQ3S;
    static constexpr int SLAB = 1760;
    static constexpr int GRID_N = 512;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)r;
        const uint8_t* blk = slab + 96 + k4 * 416;
        IqQeOraSlotIQ3S s;
        s.gv = __ldg(reinterpret_cast<const uint2*>(blk) + lane);
        s.sv = __ldg(reinterpret_cast<const uint32_t*>(blk + 256) + lane);
        s.hv = static_cast<uint32_t>(__ldg(blk + 384 + lane));
        return s;
    }
};

template <> struct IqQeOraTrait<IQ_KIND_IQ3_XXS> {
    using type = IqQeOraSlotIQ3X;
    static constexpr int SLAB = 1632;
    static constexpr int GRID_N = 256;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        const uint8_t* blk = slab + 32 + k4 * 400;
        IqQeOraSlotIQ3X s;
        s.gv = __ldg(reinterpret_cast<const uint2*>(blk) + lane);
        s.sv = __ldg(reinterpret_cast<const uint32_t*>(blk + 256) + lane);
        s.hv = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blk + 384) + r));
        return s;
    }
};

template <> struct IqQeOraTrait<IQ_KIND_IQ2_S> {
    using type = IqQeOraSlotIQ2S;
    static constexpr int SLAB = 1312;
    static constexpr int GRID_N = 2048;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        const int c = lane & 3, g = c >> 1;
        const uint8_t* blk = slab + 32 + k4 * 320;
        IqQeOraSlotIQ2S s;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            s.W[sub] = __ldg(reinterpret_cast<const uint32_t*>(blk + sub * 64 + (r * 2 + g) * 4));
            s.S[sub] = static_cast<uint32_t>(
                __ldg(reinterpret_cast<const uint16_t*>(blk + 128 + sub * 64 + (r * 4 + c) * 2)));
            s.H[sub] = __ldg(reinterpret_cast<const uint32_t*>(blk + 256 + sub * 32 + r * 4));
        }
        return s;
    }
};

template <> struct IqQeOraTrait<IQ_KIND_IQ2_XS> {
    using type = IqQeOraSlotIQ2XS;
    static constexpr int SLAB = 1184;
    static constexpr int GRID_N = 1024;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)lane;
        IqQeOraSlotIQ2XS s;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k32 = 2 * k4 + sub;
            s.scp[sub] = static_cast<uint32_t>(
                __ldg(reinterpret_cast<const uint16_t*>(slab + 32) + (k32 * 8 + r)));
            s.qs[sub] = __ldg(reinterpret_cast<const uint4*>(slab + 160) + (k32 * 8 + r));
        }
        return s;
    }
};

template <> struct IqQeOraTrait<IQ_KIND_IQ2_XXS> {
    using type = IqQeOraSlotIQ2X;
    static constexpr int SLAB = 1056;
    static constexpr int GRID_N = 512;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)lane;
        IqQeOraSlotIQ2X s;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k32 = 2 * k4 + sub;
            s.aux[sub] = __ldg(reinterpret_cast<const uint4*>(slab + 32) + (k32 * 8 + r));
        }
        return s;
    }
};

template <> struct IqQeOraTrait<IQ_KIND_IQ4_XS> {
    using type = IqQeOraSlotIQ4XS;
    static constexpr int SLAB = 2176;
    static constexpr int GRID_N = 1;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)r;
        IqQeOraSlotIQ4XS s;
        s.q = __ldg(reinterpret_cast<const uint4*>(slab) + k4 * 32 + lane);
        return s;
    }
};

static __device__ __forceinline__ void iq_qe_ora_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
static __device__ __forceinline__ void iq_qe_ora_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
static __device__ __forceinline__ void iq_qe_ora_mma32_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
static __device__ __forceinline__ void iq_qe_ora_mma16_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
static __device__ __forceinline__ uint32_t iq_qe_ora_lds32(uint32_t s) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s));
    return v;
}
static __device__ __forceinline__ uint32_t iq_qe_ora_grid_ld(uint32_t grid_base, uint32_t idx) {
    return iq_qe_ora_lds32(grid_base + idx * 4u);
}
static __device__ __forceinline__ uint32_t iq_qe_ora_grid_half(
    uint32_t grid_base, uint32_t idx, uint32_t half) {
    return iq_qe_ora_lds32(grid_base + ((idx << 1) | half) * 4u);
}
static __device__ __forceinline__ uint32_t iq_qe_ora_sgn_apply(
    uint32_t sgn_base, uint32_t val, uint32_t field7, uint32_t half) {
    const uint32_t m01 = iq_qe_ora_lds32(sgn_base + ((((field7 & 127u) << 1) | (half & 1u)) * 4u));
    return (val ^ (m01 * 0xFFu)) + m01;
}

template <int KIND, int TN, int MINB, bool KSPLIT>
__global__ void __launch_bounds__(128, MINB)
gemm_iq_qe_ora_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride,
    int kp, float* __restrict__ ws)
{
    static_assert(KIND == IQ_KIND_IQ3_S || KIND == IQ_KIND_IQ3_XXS ||
                  KIND == IQ_KIND_IQ2_S || KIND == IQ_KIND_IQ2_XS ||
                  KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_IQ4_XS,
                  "iq_qe_ora_kernel: Ora 3.1bpw kinds only");
    static_assert(TN >= 1 && TN <= 8, "TN 1..8");
    static_assert(MINB == 3 || MINB == 4, "Ora RM4 kernel: MINB 3 or 4");
    using Tr = IqQeOraTrait<KIND>;
    using Slot = typename Tr::type;
    constexpr int SLAB = Tr::SLAB;
    constexpr int GRID_N = Tr::GRID_N;
    constexpr bool USE_SGN = (KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_IQ2_XS);

    __shared__ __align__(16) uint4 s_x[2][TN * 128];
    __shared__ __align__(16) uint32_t s_grid[GRID_N];
    __shared__ __align__(16) uint32_t s_sgn[USE_SGN ? 256 : 1];
    // TN=8 worst case: 2*8*128*16 (s_x) + 2048*4 (s_grid) + 256*4 (s_sgn)
    // = 41984 B < 48 KiB static-SMEM limit; 3 CTAs/SM fit in 164 KiB.
    static_assert(2 * TN * 128 * 16 + GRID_N * 4 + (USE_SGN ? 256 : 1) * 4 <= 49152,
                  "Ora static SMEM over 48 KiB");

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x;
    if (tile >= (rows >> 6)) return;

    if constexpr (GRID_N > 1) {
        const uint32_t* g32 = KIND == IQ_KIND_IQ3_S ? c_iq3s_grid
                            : KIND == IQ_KIND_IQ2_S ? reinterpret_cast<const uint32_t*>(c_iq2s_grid)
                            : KIND == IQ_KIND_IQ2_XS ? reinterpret_cast<const uint32_t*>(c_iq2xs_grid)
                            : KIND == IQ_KIND_IQ2_XXS ? reinterpret_cast<const uint32_t*>(c_iq2xxs_grid)
                            : c_iq3xxs_grid;
        constexpr int N_U4 = GRID_N / 4;
        for (int i = tid; i < N_U4; i += 128)
            reinterpret_cast<uint4*>(s_grid)[i] = __ldg(reinterpret_cast<const uint4*>(g32) + i);
    }
    if constexpr (USE_SGN) {
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int i = tid * 4 + u;
                const uint32_t field7 = static_cast<uint32_t>(i) >> 1, half = static_cast<uint32_t>(i) & 1;
                const uint32_t p = static_cast<uint32_t>(__popc(field7)) & 1u;
                const uint32_t s = field7 ^ (p << 7);
                const uint32_t s4 = (s >> (half * 4)) & 0xFu;
                s_sgn[i] = ((s4 * 0x01020408u) & 0x08080808u) >> 3;
            }
        }
    }
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    const uint32_t sgn_base = chunk_smem_addr(s_sgn);

    // KSPLIT: blockIdx.y selects one of kp equal n_groups slices; the
    // partial float sums go to ws[k][tok * rows + row] and are reduced by
    // iq_qe_ora_ks_reduce_kernel. Plain path: g_beg = 0, g_end = n_groups.
    const int g_beg = KSPLIT ? (blockIdx.y * n_groups) / kp : 0;
    const int g_end = KSPLIT ? ((blockIdx.y + 1) * n_groups) / kp : n_groups;
    const int row_tile = tile * 4 + wid;
    const uint8_t* wtile = W + (size_t)row_tile * n_groups * SLAB;

    int32_t sq[TN][4];
    float acc[TN][4];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
    }

    auto issue_x = [&](int g, int buf) {
        const uint4* src = xq4 + (size_t)g * (TN * 128);
        const uint32_t dst = chunk_smem_addr(&s_x[buf][0]);
        #pragma unroll
        for (int u = 0; u < TN; ++u) {
            const int idx = tid + u * 128;
            chunk_cp16_pred(dst + (uint32_t)idx * 16u, src + idx, true);
        }
    };

    float d_lo = 0.0f, d_hi = 0.0f;
    uint2 sc2 = make_uint2(0u, 0u);
    uint4 hdr4 = make_uint4(0u, 0u, 0u, 0u);
    auto load_hdr = [&](int g) {
        const uint8_t* slab = wtile + (size_t)g * SLAB;
        if constexpr (KIND == IQ_KIND_IQ4_XS) {
            hdr4 = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r);
            half2_to_floats((hdr4.x & 0xFFFFu) | ((hdr4.z & 0xFFFFu) << 16), d_lo, d_hi);
        } else {
            half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + r * 4)), d_lo, d_hi);
            if constexpr (KIND == IQ_KIND_IQ3_S)
                sc2 = __ldg(reinterpret_cast<const uint2*>(slab + 32 + r * 8));
        }
    };

    issue_x(g_beg, 0);
    iq_qe_ora_cp_commit();
    Slot cur{};
    if (g_beg < g_end) cur = Tr::load(wtile + (size_t)g_beg * SLAB, 0, lane, r);

    for (int g = g_beg; g < g_end; ++g) {
        const int nb = g - g_beg;
        iq_qe_ora_cp_wait0();
        __syncthreads();
        if (g + 1 < g_end) {
            issue_x(g + 1, (nb + 1) & 1);
            iq_qe_ora_cp_commit();
        }
        load_hdr(g);
        const uint32_t xbase = chunk_smem_addr(&s_x[nb & 1][0]);
        #pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            Slot nxt;
            if (k4 < 3) {
                nxt = Tr::load(wtile + (size_t)g * SLAB, k4 + 1, lane, r);
            } else if (g + 1 < g_end) {
                nxt = Tr::load(wtile + (size_t)(g + 1) * SLAB, 0, lane, r);
            }
            // TN<=4: hoist bvv[TN] (<=16 regs) while decoding a0..a3.
            // TN>4: no hoist (bvv[TN] would be 32 regs at TN=8 on top of
            // sq+acc[TN][4] = 64 regs); bv_of() issues one chunk_lds4 per
            // tn inside the sub loop, keeping one live uint4 B vector.
            [[maybe_unused]] uint4 bvv[TN];
            if constexpr (TN <= 4) {
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn)
                    bvv[tn] = chunk_lds4(xbase + (uint32_t)((tn * 4 + k4) * 32 + lane) * 16u);
            }
            auto bv_of = [&](int tn) -> uint4 {
                if constexpr (TN <= 4) return bvv[tn];
                return chunk_lds4(xbase + (uint32_t)((tn * 4 + k4) * 32 + lane) * 16u);
            };

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                [[maybe_unused]] const int k32 = 2 * k4 + sub;
                if constexpr (KIND == IQ_KIND_IQ3_S) {
                    const uint32_t w = sub ? cur.gv.y : cur.gv.x;
                    const uint32_t s16 = sub ? (cur.sv >> 16) : (cur.sv & 0xFFFFu);
                    const uint32_t h4 = sub ? (cur.hv >> 4) : (cur.hv & 0xFu);
                    const uint32_t i0 = (w & 0xFFu) | ((h4 & 1u) << 8);
                    const uint32_t i2 = ((w >> 8) & 0xFFu) | (((h4 >> 1) & 1u) << 8);
                    const uint32_t i1 = ((w >> 16) & 0xFFu) | (((h4 >> 2) & 1u) << 8);
                    const uint32_t i3 = (w >> 24) | (((h4 >> 3) & 1u) << 8);
                    const uint32_t a0 = apply_sign4(iq_qe_ora_grid_ld(grid_base, i0), s16 & 0xFu);
                    const uint32_t a2 = apply_sign4(iq_qe_ora_grid_ld(grid_base, i2), (s16 >> 4) & 0xFu);
                    const uint32_t a1 = apply_sign4(iq_qe_ora_grid_ld(grid_base, i1), (s16 >> 8) & 0xFu);
                    const uint32_t a3 = apply_sign4(iq_qe_ora_grid_ld(grid_base, i3), s16 >> 12);
                    const int32_t usc_lo = static_cast<int32_t>(1 + 2 * ((sc2.x >> (4 * k32)) & 0xFu));
                    const int32_t usc_hi = static_cast<int32_t>(1 + 2 * ((sc2.y >> (4 * k32)) & 0xFu));
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bv0 = sub ? bv.z : bv.x;
                        const uint32_t bv1 = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3;
                        iq_qe_ora_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                        sq[tn][0] += usc_lo * d0; sq[tn][1] += usc_lo * d1;
                        sq[tn][2] += usc_hi * d2; sq[tn][3] += usc_hi * d3;
                    }
                } else if constexpr (KIND == IQ_KIND_IQ3_XXS) {
                    const uint32_t w = sub ? cur.gv.y : cur.gv.x;
                    const uint32_t s16 = sub ? (cur.sv >> 16) : (cur.sv & 0xFFFFu);
                    const uint32_t ubute = (sub == 0) ? (cur.hv & 0xFFu) : ((cur.hv >> 8) & 0xFFu);
                    const uint32_t a0 = apply_sign4(iq_qe_ora_grid_ld(grid_base, w & 0xFFu), s16 & 0xFu);
                    const uint32_t a2 = apply_sign4(iq_qe_ora_grid_ld(grid_base, (w >> 8) & 0xFFu), (s16 >> 4) & 0xFu);
                    const uint32_t a1 = apply_sign4(iq_qe_ora_grid_ld(grid_base, (w >> 16) & 0xFFu), (s16 >> 8) & 0xFu);
                    const uint32_t a3 = apply_sign4(iq_qe_ora_grid_ld(grid_base, w >> 24), s16 >> 12);
                    const int32_t usc_lo = static_cast<int32_t>(2 * (ubute & 0xFu) + 1);
                    const int32_t usc_hi = static_cast<int32_t>(2 * (ubute >> 4) + 1);
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bv0 = sub ? bv.z : bv.x;
                        const uint32_t bv1 = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3;
                        iq_qe_ora_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                        sq[tn][0] += usc_lo * d0; sq[tn][1] += usc_lo * d1;
                        sq[tn][2] += usc_hi * d2; sq[tn][3] += usc_hi * d3;
                    }
                } else if constexpr (KIND == IQ_KIND_IQ2_S) {
                    const uint32_t Hw = cur.H[sub];
                    const uint32_t W = cur.W[sub];
                    const uint32_t Sw = cur.S[sub];
                    const uint32_t scr = (Hw >> 16) & 0xFFu, schi = Hw >> 24;
                    const uint32_t qh = (Hw >> ((c & 2) << 2)) & 0xFFu;
                    const uint32_t i0 = (W & 0xFFu) | ((qh & 3u) << 8);
                    const uint32_t i2 = ((W >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
                    const uint32_t i1 = ((W >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
                    const uint32_t i3 = (W >> 24) | ((qh >> 6) << 8);
                    const uint32_t a0 = apply_sign4(iq_qe_ora_grid_half(grid_base, i0, c & 1), Sw & 0xFu);
                    const uint32_t a2 = apply_sign4(iq_qe_ora_grid_half(grid_base, i2, c & 1), (Sw >> 4) & 0xFu);
                    const uint32_t a1 = apply_sign4(iq_qe_ora_grid_half(grid_base, i1, c & 1), (Sw >> 8) & 0xFu);
                    const uint32_t a3 = apply_sign4(iq_qe_ora_grid_half(grid_base, i3, c & 1), Sw >> 12);
                    const int32_t u_lo0 = 1 + 2 * static_cast<int32_t>(scr & 0xFu);
                    const int32_t u_lo1 = 1 + 2 * static_cast<int32_t>(scr >> 4);
                    const int32_t u_hi0 = 1 + 2 * static_cast<int32_t>(schi & 0xFu);
                    const int32_t u_hi1 = 1 + 2 * static_cast<int32_t>(schi >> 4);
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bl = sub ? bv.z : bv.x;
                        const uint32_t bh = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                        iq_qe_ora_mma16_zero(d0, d1, d2, d3, a0, a1, bl);
                        iq_qe_ora_mma16_zero(e0, e1, e2, e3, a2, a3, bh);
                        sq[tn][0] += u_lo0 * d0; sq[tn][1] += u_lo0 * d1;
                        sq[tn][2] += u_hi0 * d2; sq[tn][3] += u_hi0 * d3;
                        sq[tn][0] += u_lo1 * e0; sq[tn][1] += u_lo1 * e1;
                        sq[tn][2] += u_hi1 * e2; sq[tn][3] += u_hi1 * e3;
                    }
                } else if constexpr (KIND == IQ_KIND_IQ2_XS) {
                    const uint32_t scp = cur.scp[sub];
                    const uint4 qs = cur.qs[sub];
                    const uint32_t scr = scp & 0xFFu, schi = scp >> 8;
                    const int qsh = (c >> 1) * 16;
                    const uint32_t q0r = (qs.x >> qsh) & 0xFFFFu, q1r = (qs.y >> qsh) & 0xFFFFu;
                    const uint32_t q0hi = (qs.z >> qsh) & 0xFFFFu, q1hi = (qs.w >> qsh) & 0xFFFFu;
                    const uint32_t a0 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, q0r & 511u, c & 1), q0r >> 9, c & 1);
                    const uint32_t a2 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, q1r & 511u, c & 1), q1r >> 9, c & 1);
                    const uint32_t a1 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, q0hi & 511u, c & 1), q0hi >> 9, c & 1);
                    const uint32_t a3 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, q1hi & 511u, c & 1), q1hi >> 9, c & 1);
                    const int32_t u_lo0 = 1 + 2 * static_cast<int32_t>(scr & 0xFu);
                    const int32_t u_lo1 = 1 + 2 * static_cast<int32_t>(scr >> 4);
                    const int32_t u_hi0 = 1 + 2 * static_cast<int32_t>(schi & 0xFu);
                    const int32_t u_hi1 = 1 + 2 * static_cast<int32_t>(schi >> 4);
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bl = sub ? bv.z : bv.x;
                        const uint32_t bh = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                        iq_qe_ora_mma16_zero(d0, d1, d2, d3, a0, a1, bl);
                        iq_qe_ora_mma16_zero(e0, e1, e2, e3, a2, a3, bh);
                        sq[tn][0] += u_lo0 * d0; sq[tn][1] += u_lo0 * d1;
                        sq[tn][2] += u_hi0 * d2; sq[tn][3] += u_hi0 * d3;
                        sq[tn][0] += u_lo1 * e0; sq[tn][1] += u_lo1 * e1;
                        sq[tn][2] += u_hi1 * e2; sq[tn][3] += u_hi1 * e3;
                    }
                } else if constexpr (KIND == IQ_KIND_IQ2_XXS) {
                    const uint4 aux = cur.aux[sub];
                    const int l0 = c >> 1, l1 = 2 + (c >> 1);
                    const uint32_t a0 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, (aux.x >> (8 * l0)) & 0xFFu, c & 1), (aux.y >> (7 * l0)) & 127u, c & 1);
                    const uint32_t a2 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, (aux.x >> (8 * l1)) & 0xFFu, c & 1), (aux.y >> (7 * l1)) & 127u, c & 1);
                    const uint32_t a1 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, (aux.z >> (8 * l0)) & 0xFFu, c & 1), (aux.w >> (7 * l0)) & 127u, c & 1);
                    const uint32_t a3 = iq_qe_ora_sgn_apply(sgn_base, iq_qe_ora_grid_half(grid_base, (aux.z >> (8 * l1)) & 0xFFu, c & 1), (aux.w >> (7 * l1)) & 127u, c & 1);
                    const int32_t usc_lo = static_cast<int32_t>(2 * (aux.y >> 28) + 1);
                    const int32_t usc_hi = static_cast<int32_t>(2 * (aux.w >> 28) + 1);
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bv0 = sub ? bv.z : bv.x;
                        const uint32_t bv1 = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3;
                        iq_qe_ora_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                        sq[tn][0] += usc_lo * d0; sq[tn][1] += usc_lo * d1;
                        sq[tn][2] += usc_hi * d2; sq[tn][3] += usc_hi * d3;
                    }
                } else {  // IQ4_XS
                    const uint4 q = cur.q;
                    const uint32_t w01 = sub ? q.z : q.x;
                    const uint32_t w23 = sub ? q.w : q.y;
                    const uint32_t a0 = iq4nl_map4(w01);
                    const uint32_t a1 = iq4nl_map4(w01 >> 4);
                    const uint32_t a2 = iq4nl_map4(w23);
                    const uint32_t a3 = iq4nl_map4(w23 >> 4);
                    const uint32_t sh_r = hdr4.x >> 16, sh_hi = hdr4.z >> 16;
                    const int32_t usc_lo = static_cast<int32_t>(((hdr4.y >> (4 * k32)) & 0xFu) |
                                                               (((sh_r >> (2 * k32)) & 3u) << 4)) - 32;
                    const int32_t usc_hi = static_cast<int32_t>(((hdr4.w >> (4 * k32)) & 0xFu) |
                                                               (((sh_hi >> (2 * k32)) & 3u) << 4)) - 32;
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        const uint4 bv = bv_of(tn);
                        const uint32_t bv0 = sub ? bv.z : bv.x;
                        const uint32_t bv1 = sub ? bv.w : bv.y;
                        int32_t d0, d1, d2, d3;
                        iq_qe_ora_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                        sq[tn][0] += usc_lo * d0; sq[tn][1] += usc_lo * d1;
                        sq[tn][2] += usc_hi * d2; sq[tn][3] += usc_hi * d3;
                    }
                }
            }
            cur = nxt;
        }

        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            if constexpr (KIND == IQ_KIND_IQ3_XXS) {
                acc[tn][0] += (d_lo * 0.25f) * (float)sq[tn][0];
                acc[tn][1] += (d_lo * 0.25f) * (float)sq[tn][1];
                acc[tn][2] += (d_hi * 0.25f) * (float)sq[tn][2];
                acc[tn][3] += (d_hi * 0.25f) * (float)sq[tn][3];
            } else if constexpr (KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_IQ2_S || KIND == IQ_KIND_IQ2_XS) {
                acc[tn][0] += (d_lo * 0.125f) * (float)sq[tn][0];
                acc[tn][1] += (d_lo * 0.125f) * (float)sq[tn][1];
                acc[tn][2] += (d_hi * 0.125f) * (float)sq[tn][2];
                acc[tn][3] += (d_hi * 0.125f) * (float)sq[tn][3];
            } else {
                acc[tn][0] += d_lo * (float)sq[tn][0];
                acc[tn][1] += d_lo * (float)sq[tn][1];
                acc[tn][2] += d_hi * (float)sq[tn][2];
                acc[tn][3] += d_hi * (float)sq[tn][3];
            }
            sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        }
    }

    const int row0 = row_tile * 16 + r;
    const int row1 = row0 + 8;
    if constexpr (KSPLIT) {
        float* wsl = ws + (size_t)blockIdx.y * (size_t)M * (size_t)rows;
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int t0 = tn * 8 + 2 * c;
            if (t0 < M) {
                if (row0 < rows) wsl[(size_t)t0 * rows + row0] = acc[tn][0];
                if (row1 < rows) wsl[(size_t)t0 * rows + row1] = acc[tn][2];
            }
            if (t0 + 1 < M) {
                if (row0 < rows) wsl[(size_t)(t0 + 1) * rows + row0] = acc[tn][1];
                if (row1 < rows) wsl[(size_t)(t0 + 1) * rows + row1] = acc[tn][3];
            }
        }
    } else {
        (void)kp; (void)ws;
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const int t0 = tn * 8 + 2 * c;
            if (t0 < M) {
                const float s_t0 = sx[t0];
                if (row0 < rows) Y[(size_t)t0 * y_stride + row0] = __float2half(acc[tn][0] * s_t0);
                if (row1 < rows) Y[(size_t)t0 * y_stride + row1] = __float2half(acc[tn][2] * s_t0);
            }
            if (t0 + 1 < M) {
                const float s_t1 = sx[t0 + 1];
                if (row0 < rows) Y[(size_t)(t0 + 1) * y_stride + row0] = __float2half(acc[tn][1] * s_t1);
                if (row1 < rows) Y[(size_t)(t0 + 1) * y_stride + row1] = __float2half(acc[tn][3] * s_t1);
            }
        }
    }
}
