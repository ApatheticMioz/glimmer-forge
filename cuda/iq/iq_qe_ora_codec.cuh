#pragma once
#include "../gemm/common.cuh"
#include "iq_decode.cuh"

// Shared Ora 3.1bpw IQ-QE codec for the 16-row warpsplit kernels that
// replaced the committed Ora decode paths (iq_qe_split.cuh: IQ2_S;
// iq_qe_other.cuh: IQ4_XS, IQ2_XXS). The 64-row RM4 kernel
// (iq_qe_ora.cuh) keeps its own inline codec. Slab layouts are unchanged
// (same lane-major slabs as pack.rs): IQ2_S 1312 B, IQ2_XXS 1056 B,
// IQ4_XS 2176 B.
//
// Codec notes:
//   IQ2_S: two m16n8k16 replace the two masked m16n8k32 (low-16 k
//     A=(a0,a1) with B=bv.x, high-16 k A=(a2,a3) with B=bv.y); same
//     per-k16 integer scale fold.
//   IQ2_XXS: apply_ksigns7 replaced by a 128 x 2 x SGN_R SMEM table of
//     parity-adjusted 4-bit sign masks (m01 byte flags); SGN_R=4 lane
//     replicas (4 KiB) cut random-table bank conflicts.
//   IQ4_XS: iq4nl PRMT decode unchanged; the block header is loaded once
//     per group (iq_qe_ora_ws_load_hdr) instead of per k32.
// No slab expansion (0 B VRAM growth).

struct IqQeOraWsSlotIQ2S  { uint32_t W[2], S[2], H[2]; };
struct IqQeOraWsSlotIQ2X  { uint4 aux[2]; };
struct IqQeOraWsSlotIQ4XS { uint4 q; };

template <int KIND> struct IqQeOraWsTrait;

template <> struct IqQeOraWsTrait<IQ_KIND_IQ2_S> {
    using type = IqQeOraWsSlotIQ2S;
    static constexpr int SLAB = 1312;
    static constexpr int GRID_N = 2048;  // u32 words (1024 x 2 halves)
    static constexpr bool USE_SGN = false;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        const int c = lane & 3, g = c >> 1;
        const uint8_t* blk = slab + 32 + k4 * 320;
        IqQeOraWsSlotIQ2S s;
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

template <> struct IqQeOraWsTrait<IQ_KIND_IQ2_XXS> {
    using type = IqQeOraWsSlotIQ2X;
    static constexpr int SLAB = 1056;
    static constexpr int GRID_N = 512;  // u32 words (256 x 2 halves)
    static constexpr bool USE_SGN = true;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)lane;
        IqQeOraWsSlotIQ2X s;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k32 = 2 * k4 + sub;
            s.aux[sub] = __ldg(reinterpret_cast<const uint4*>(slab + 32) + (k32 * 8 + r));
        }
        return s;
    }
};

template <> struct IqQeOraWsTrait<IQ_KIND_IQ4_XS> {
    using type = IqQeOraWsSlotIQ4XS;
    static constexpr int SLAB = 2176;
    static constexpr int GRID_N = 1;
    static constexpr bool USE_SGN = false;
    static __device__ __forceinline__ type load(const uint8_t* slab, int k4, int lane, int r) {
        (void)r;
        IqQeOraWsSlotIQ4XS s;
        s.q = __ldg(reinterpret_cast<const uint4*>(slab) + k4 * 32 + lane);
        return s;
    }
};

static constexpr int IQ_QE_ORA_WS_SGN_R = 4;

static __device__ __forceinline__ uint32_t iq_qe_ora_ws_lds32(uint32_t s) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s));
    return v;
}
static __device__ __forceinline__ uint32_t iq_qe_ora_ws_grid_half(
    uint32_t grid_base, uint32_t idx, uint32_t half) {
    return iq_qe_ora_ws_lds32(grid_base + (((idx << 1) | (half & 1u)) * 4u));
}
static __device__ __forceinline__ uint32_t iq_qe_ora_ws_sgn_apply(
    uint32_t sgn_lane_base, uint32_t val, uint32_t field7, uint32_t half) {
    const uint32_t idx = ((field7 & 127u) << 1) | (half & 1u);
    const uint32_t m01 = iq_qe_ora_ws_lds32(sgn_lane_base + idx * (uint32_t)(IQ_QE_ORA_WS_SGN_R * 4));
    return (val ^ (m01 * 0xFFu)) + m01;
}
static __device__ __forceinline__ void iq_qe_ora_ws_mma32_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
static __device__ __forceinline__ void iq_qe_ora_ws_mma16_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}

// Per-group header (d, and the IQ4_XS header words) loaded once per group.
struct IqQeOraWsHdr {
    float d_lo, d_hi;
    uint4 hdr4;
};

template <int KIND>
static __device__ __forceinline__ void iq_qe_ora_ws_load_hdr(
    const uint8_t* slab, int r, IqQeOraWsHdr& h) {
    if constexpr (KIND == IQ_KIND_IQ4_XS) {
        h.hdr4 = __ldg(reinterpret_cast<const uint4*>(slab + 2048) + r);
        half2_to_floats((h.hdr4.x & 0xFFFFu) | ((h.hdr4.z & 0xFFFFu) << 16), h.d_lo, h.d_hi);
    } else {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + r * 4)), h.d_lo, h.d_hi);
    }
}

// Fill the sign-mask table (only for USE_SGN kinds): 256 (field7<<1|half)
// entries x SGN_R replicas of the parity-adjusted m01 byte flags.
template <int KIND>
static __device__ __forceinline__ void iq_qe_ora_ws_fill_sgn(
    uint32_t* sgn, int tid, int nthreads) {
    if constexpr (IqQeOraWsTrait<KIND>::USE_SGN) {
        constexpr int N = 256 * IQ_QE_ORA_WS_SGN_R;
        for (int i = tid; i < N; i += nthreads) {
            const int idx = i / IQ_QE_ORA_WS_SGN_R;
            const uint32_t field7 = static_cast<uint32_t>(idx) >> 1;
            const uint32_t half = static_cast<uint32_t>(idx) & 1u;
            const uint32_t p = static_cast<uint32_t>(__popc(field7)) & 1u;
            const uint32_t s = field7 ^ (p << 7);
            const uint32_t s4 = (s >> (half * 4)) & 0xFu;
            sgn[i] = ((s4 * 0x01020408u) & 0x08080808u) >> 3;
        }
    } else {
        (void)sgn; (void)tid; (void)nthreads;
    }
}

// Decode and accumulate one k32 for all TN token tiles.
template <int KIND, int TN>
static __device__ __forceinline__ void iq_qe_ora_ws_k32(
    const typename IqQeOraWsTrait<KIND>::type& cur, int sub, int k32, int c,
    const IqQeOraWsHdr& h, uint32_t grid_base, uint32_t sgn_lane_base,
    const uint4 (&bvv)[TN], int32_t (&sq)[TN][4]) {
    if constexpr (KIND == IQ_KIND_IQ2_S) {
        const uint32_t Hw = cur.H[sub];
        const uint32_t W = cur.W[sub];
        const uint32_t Sw = cur.S[sub];
        const uint32_t scr = (Hw >> 16) & 0xFFu, schi = Hw >> 24;
        const uint32_t qh = (Hw >> ((c & 2) << 2)) & 0xFFu;
        const uint32_t i0 = (W & 0xFFu) | ((qh & 3u) << 8);
        const uint32_t i2 = ((W >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
        const uint32_t i1 = ((W >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
        const uint32_t i3 = (W >> 24) | ((qh >> 6) << 8);
        const uint32_t a0 = apply_sign4(iq_qe_ora_ws_grid_half(grid_base, i0, c & 1), Sw & 0xFu);
        const uint32_t a2 = apply_sign4(iq_qe_ora_ws_grid_half(grid_base, i2, c & 1), (Sw >> 4) & 0xFu);
        const uint32_t a1 = apply_sign4(iq_qe_ora_ws_grid_half(grid_base, i1, c & 1), (Sw >> 8) & 0xFu);
        const uint32_t a3 = apply_sign4(iq_qe_ora_ws_grid_half(grid_base, i3, c & 1), Sw >> 12);
        const int32_t u_lo0 = 1 + 2 * static_cast<int32_t>(scr & 0xFu);
        const int32_t u_lo1 = 1 + 2 * static_cast<int32_t>(scr >> 4);
        const int32_t u_hi0 = 1 + 2 * static_cast<int32_t>(schi & 0xFu);
        const int32_t u_hi1 = 1 + 2 * static_cast<int32_t>(schi >> 4);
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const uint32_t bl = sub ? bvv[tn].z : bvv[tn].x;
            const uint32_t bh = sub ? bvv[tn].w : bvv[tn].y;
            int32_t d0, d1, d2, d3, e0, e1, e2, e3;
            iq_qe_ora_ws_mma16_zero(d0, d1, d2, d3, a0, a1, bl);
            iq_qe_ora_ws_mma16_zero(e0, e1, e2, e3, a2, a3, bh);
            sq[tn][0] += u_lo0 * d0; sq[tn][1] += u_lo0 * d1;
            sq[tn][2] += u_hi0 * d2; sq[tn][3] += u_hi0 * d3;
            sq[tn][0] += u_lo1 * e0; sq[tn][1] += u_lo1 * e1;
            sq[tn][2] += u_hi1 * e2; sq[tn][3] += u_hi1 * e3;
        }
    } else if constexpr (KIND == IQ_KIND_IQ2_XXS) {
        const uint4 aux = cur.aux[sub];
        const int l0 = c >> 1, l1 = 2 + (c >> 1);
        const uint32_t a0 = iq_qe_ora_ws_sgn_apply(sgn_lane_base, iq_qe_ora_ws_grid_half(grid_base, (aux.x >> (8 * l0)) & 0xFFu, c & 1), (aux.y >> (7 * l0)) & 127u, c & 1);
        const uint32_t a2 = iq_qe_ora_ws_sgn_apply(sgn_lane_base, iq_qe_ora_ws_grid_half(grid_base, (aux.x >> (8 * l1)) & 0xFFu, c & 1), (aux.y >> (7 * l1)) & 127u, c & 1);
        const uint32_t a1 = iq_qe_ora_ws_sgn_apply(sgn_lane_base, iq_qe_ora_ws_grid_half(grid_base, (aux.z >> (8 * l0)) & 0xFFu, c & 1), (aux.w >> (7 * l0)) & 127u, c & 1);
        const uint32_t a3 = iq_qe_ora_ws_sgn_apply(sgn_lane_base, iq_qe_ora_ws_grid_half(grid_base, (aux.z >> (8 * l1)) & 0xFFu, c & 1), (aux.w >> (7 * l1)) & 127u, c & 1);
        const int32_t usc_lo = static_cast<int32_t>(2 * (aux.y >> 28) + 1);
        const int32_t usc_hi = static_cast<int32_t>(2 * (aux.w >> 28) + 1);
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const uint32_t bv0 = sub ? bvv[tn].z : bvv[tn].x;
            const uint32_t bv1 = sub ? bvv[tn].w : bvv[tn].y;
            int32_t d0, d1, d2, d3;
            iq_qe_ora_ws_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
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
        const uint32_t sh_r = h.hdr4.x >> 16, sh_hi = h.hdr4.z >> 16;
        const int32_t usc_lo = static_cast<int32_t>(((h.hdr4.y >> (4 * k32)) & 0xFu) |
                                                   (((sh_r >> (2 * k32)) & 3u) << 4)) - 32;
        const int32_t usc_hi = static_cast<int32_t>(((h.hdr4.w >> (4 * k32)) & 0xFu) |
                                                   (((sh_hi >> (2 * k32)) & 3u) << 4)) - 32;
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn) {
            const uint32_t bv0 = sub ? bvv[tn].z : bvv[tn].x;
            const uint32_t bv1 = sub ? bvv[tn].w : bvv[tn].y;
            int32_t d0, d1, d2, d3;
            iq_qe_ora_ws_mma32_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
            sq[tn][0] += usc_lo * d0; sq[tn][1] += usc_lo * d1;
            sq[tn][2] += usc_hi * d2; sq[tn][3] += usc_hi * d3;
        }
    }
}

// Fold one group's integer sq partials into the float accumulators.
template <int KIND, int TN>
static __device__ __forceinline__ void iq_qe_ora_ws_fold(
    const IqQeOraWsHdr& h, float (&acc)[TN][4], int32_t (&sq)[TN][4]) {
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
        if constexpr (KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_IQ2_S) {
            acc[tn][0] += (h.d_lo * 0.125f) * (float)sq[tn][0];
            acc[tn][1] += (h.d_lo * 0.125f) * (float)sq[tn][1];
            acc[tn][2] += (h.d_hi * 0.125f) * (float)sq[tn][2];
            acc[tn][3] += (h.d_hi * 0.125f) * (float)sq[tn][3];
        } else {
            acc[tn][0] += h.d_lo * (float)sq[tn][0];
            acc[tn][1] += h.d_lo * (float)sq[tn][1];
            acc[tn][2] += h.d_hi * (float)sq[tn][2];
            acc[tn][3] += h.d_hi * (float)sq[tn][3];
        }
        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
    }
}
