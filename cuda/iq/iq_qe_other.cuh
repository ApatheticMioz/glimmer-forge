#pragma once
#include "iq_qe_ora_codec.cuh"

extern "C" void glimmer_iq_qe_init(cudaStream_t stream);
// Defined in iq_qe_other.cu: sets MaxDynamicSharedMemorySize and the
// 100% SMEM carveout for the persistent IQ4_XS / IQ2_XXS kernels.
// Idempotent (guarded by a static flag there); safe to call on
// first entry even when glimmer_iq_qe_init was never called.
void iq_qe_other_register_all();

// IQ-QE kernels for six single-MMA kinds: IQ4_XS, IQ2_XXS, IQ1_S, Q2_K
// (IQ_KIND_Q2K), IQ1_M, Q2_0. Warpsplit M=2..32 (TN=total_nt 1..4, 128
// threads, 1 tile/CTA). IQ4_XS / IQ2_XXS only, M=33..64 (total_nt 5..8):
// ticket-claimed persistent CTAs (grid <= g_qe_sms, MIN_BLK=1, 128
// threads, TN=8 in two TN=4 halves) reusing the Ora warpsplit codec and
// epilogue verbatim -- no cp.async ring and no K-split, so g_qe_ws
// (32 MiB, 512 pieces in dispatch.cu) is not touched; only the shared
// g_qe_ticket is reset per launch. Static SMEM (IQ4_XS 16392 B,
// IQ2_XXS 22528 B incl. s_red[4][16][64]) <= 101376 B (static_asserted,
// plus cudaFuncSetAttribute in iq_qe_other_register_all). One
// mma.m16n8k32 per k32: zero-min kinds fold integer scales into sq
// (Q2_0 per k64=2xk32); prescaled kinds fold integer scales into A.
// sx[tok] applied once at store. No pack.rs / s_w / extra-VRAM changes.
// Slabs: 2176/1056/800/1344/896/1152 B. xs8 (iq_qe_quant.cu:62-70) is
// per-c (first 4 k + same 4 k+16), so it cannot separate k16 halves:
// IQ1_S uses its total (one delta/k32/row half, int32 sdelta folded
// once per g); Q2_K/IQ1_M derive k16/per-8 sums from the B fragment
// via shuffles (exact int32, folded per k32; sq folds once per g).
// Only IQ1_S reads xs8, so dispatch requires non-null xs8 only for
// IQ1_S; Q2_K/IQ1_M compute their sums from bv in registers.
// IQ2_XXS grid: SMEM 2 KiB warpsplit (GRID_ENTRIES=256; 1 for other
// kinds), 1 KiB parity sign table (SGN_R=4). IQ1_S/IQ1_M grid via
// __ldg. IQ4_XS PRMT, Q2_0 arithmetic (0 B).

static __device__ __forceinline__ void iq_other_mma_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

static __device__ __forceinline__ uint32_t iq_other_lds32(uint32_t s) { uint32_t v; asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s)); return v; }

// Exact per-byte prescale helpers (cuda/iq/common.cuh:38-51).
static __device__ __forceinline__ uint32_t iq_other_mul_u8x4_s(uint32_t u, uint32_t s) {
    return u * s;  // bytes are 0..3, s <= 15: no cross-byte carry
}
static __device__ __forceinline__ uint32_t iq_other_mul_s8x4_s(uint32_t u, int s) {
    const int8_t b0 = static_cast<int8_t>(static_cast<int8_t>(u & 0xFFu) * s);
    const int8_t b1 = static_cast<int8_t>(static_cast<int8_t>((u >> 8) & 0xFFu) * s);
    const int8_t b2 = static_cast<int8_t>(static_cast<int8_t>((u >> 16) & 0xFFu) * s);
    const int8_t b3 = static_cast<int8_t>(static_cast<int8_t>((u >> 24) & 0xFFu) * s);
    return (uint32_t)(uint8_t)b0 | ((uint32_t)(uint8_t)b1 << 8) | ((uint32_t)(uint8_t)b2 << 16) | ((uint32_t)(uint8_t)b3 << 24);
}

static __device__ __forceinline__ int32_t iq_other_sum_s8_word(uint32_t w) {
    return static_cast<int32_t>(static_cast<int8_t>(w & 0xFFu)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 8) & 0xFFu)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 16) & 0xFFu)) +
           static_cast<int32_t>(static_cast<int8_t>((w >> 24) & 0xFFu));
}

struct IqOtherCoeff {
    float d_lo, d_hi, dmin_lo, dmin_hi;  // d (Q2_K: d; correction uses dmin_*)
    int32_t usc_lo, usc_hi;       // IQ4_XS: ls-32; IQ2_XXS: 2*ls+1
    int32_t sc_lo0, sc_lo1, sc_hi0, sc_hi1;  // prescale ints: lo/hi row, first/second 16
    int32_t mn_lo0, mn_lo1, mn_hi0, mn_hi1;  // Q2_K mins (nibbles)
    int32_t sign_lo, sign_hi;     // IQ1_S delta sign: -1 for -0.125, +1 for +0.125
    int32_t dlt_lo[4], dlt_hi[4]; // IQ1_M delta signs: [first pair0, first pair1,
                                  //                  second pair0, second pair1]
};

// B-derived partial sums for the MMA token pair 2c / 2c+1 from one lane's
// bv (sub selects the k16 pair: 0 -> bv.x/bv.y, 1 -> bv.z/bv.w). out[parity]
// holds, for Q2_K, [first16, second16]; for IQ1_M,
// [first pair0, first pair1, second pair0, second pair1] (pair = c 0,1 / 2,3).
template <int KIND>
static __device__ __forceinline__ void iq_other_b_sums(uint4 bv, int sub, int c, int32_t out[2][4]) {
    const uint32_t wf = sub ? bv.z : bv.x, ws = sub ? bv.w : bv.y;
    if constexpr (KIND == IQ_KIND_Q2K) {
        int32_t sf = iq_other_sum_s8_word(wf), ss = iq_other_sum_s8_word(ws);
        sf += __shfl_xor_sync(0xffffffffu, sf, 1); sf += __shfl_xor_sync(0xffffffffu, sf, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        out[0][0] = __shfl_sync(0xffffffffu, sf, (2 * c << 2));
        out[0][1] = __shfl_sync(0xffffffffu, ss, (2 * c << 2));
        out[1][0] = __shfl_sync(0xffffffffu, sf, ((2 * c + 1) << 2));
        out[1][1] = __shfl_sync(0xffffffffu, ss, ((2 * c + 1) << 2));
    } else {
        int32_t f0 = iq_other_sum_s8_word(wf), s0 = iq_other_sum_s8_word(ws);
        f0 += __shfl_xor_sync(0xffffffffu, f0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        out[0][0] = __shfl_sync(0xffffffffu, f0, (2 * c << 2));
        out[0][1] = __shfl_sync(0xffffffffu, f0, (2 * c << 2) | 2);
        out[0][2] = __shfl_sync(0xffffffffu, s0, (2 * c << 2));
        out[0][3] = __shfl_sync(0xffffffffu, s0, (2 * c << 2) | 2);
        out[1][0] = __shfl_sync(0xffffffffu, f0, ((2 * c + 1) << 2));
        out[1][1] = __shfl_sync(0xffffffffu, f0, ((2 * c + 1) << 2) | 2);
        out[1][2] = __shfl_sync(0xffffffffu, s0, ((2 * c + 1) << 2));
        out[1][3] = __shfl_sync(0xffffffffu, s0, ((2 * c + 1) << 2) | 2);
    }
}

static __device__ __forceinline__ void iq_other_apply_q2k_corr(const IqOtherCoeff& cf, const int32_t part[2][4], float acc[4]) {
    acc[0] += -cf.dmin_lo * (float)(cf.mn_lo0 * part[0][0] + cf.mn_lo1 * part[0][1]); acc[1] += -cf.dmin_lo * (float)(cf.mn_lo0 * part[1][0] + cf.mn_lo1 * part[1][1]);
    acc[2] += -cf.dmin_hi * (float)(cf.mn_hi0 * part[0][0] + cf.mn_hi1 * part[0][1]); acc[3] += -cf.dmin_hi * (float)(cf.mn_hi0 * part[1][0] + cf.mn_hi1 * part[1][1]);
}
static __device__ __forceinline__ void iq_other_apply_iq1m_corr(const IqOtherCoeff& cf, const int32_t part[2][4], float acc[4]) {
    acc[0] += cf.d_lo * 0.125f * (float)(cf.sc_lo0 * (cf.dlt_lo[0] * part[0][0] + cf.dlt_lo[1] * part[0][1]) +
                                          cf.sc_lo1 * (cf.dlt_lo[2] * part[0][2] + cf.dlt_lo[3] * part[0][3]));
    acc[1] += cf.d_lo * 0.125f * (float)(cf.sc_lo0 * (cf.dlt_lo[0] * part[1][0] + cf.dlt_lo[1] * part[1][1]) +
                                          cf.sc_lo1 * (cf.dlt_lo[2] * part[1][2] + cf.dlt_lo[3] * part[1][3]));
    acc[2] += cf.d_hi * 0.125f * (float)(cf.sc_hi0 * (cf.dlt_hi[0] * part[0][0] + cf.dlt_hi[1] * part[0][1]) +
                                          cf.sc_hi1 * (cf.dlt_hi[2] * part[0][2] + cf.dlt_hi[3] * part[0][3]));
    acc[3] += cf.d_hi * 0.125f * (float)(cf.sc_hi0 * (cf.dlt_hi[0] * part[1][0] + cf.dlt_hi[1] * part[1][1]) +
                                          cf.sc_hi1 * (cf.dlt_hi[2] * part[1][2] + cf.dlt_hi[3] * part[1][3]));
}

static __device__ __forceinline__ uint32_t iq_other_iq1s_half(uint32_t idx, uint32_t half) {
    return iq_grid_ld_half32<false>(nullptr, c_iq1s_grid, idx, half);
}

// Decode for the four remaining warpsplit kinds (Q2_0, Q2_K, IQ1_S,
// IQ1_M). IQ4_XS / IQ2_XXS moved to
// gemm_iq_qe_other_ora_warpsplit_kernel below (shared Ora codec).
template <int KIND>
static __device__ __forceinline__ IqOtherCoeff iq_other_decode_k32(
    const uint8_t* __restrict__ slab, int k32, int r, int c,
    uint32_t a_out[4],
    float pd_lo = 0.0f, float pdmin_lo = 0.0f, float pd_hi = 0.0f, float pdmin_hi = 0.0f) {
    static_assert(KIND == IQ_KIND_Q2_0 || KIND == IQ_KIND_Q2K ||
                  KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M,
                  "iq_other_decode_k32: Q2_0/Q2K/IQ1_S/IQ1_M only");
    IqOtherCoeff cf{};
    cf.d_lo = cf.d_hi = cf.dmin_lo = cf.dmin_hi = 0.0f;
    cf.usc_lo = cf.usc_hi = 0;
    cf.sc_lo0 = cf.sc_lo1 = cf.sc_hi0 = cf.sc_hi1 = 0;
    cf.mn_lo0 = cf.mn_lo1 = cf.mn_hi0 = cf.mn_hi1 = 0;
    cf.sign_lo = cf.sign_hi = 1;
    for (int i = 0; i < 4; ++i) cf.dlt_lo[i] = cf.dlt_hi[i] = 1;
    if constexpr (KIND == IQ_KIND_Q2_0) {
        const int sh = c * 8;
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab) + (k32 * 8 + r));
        a_out[0] = q2_expand_byte((qs.x >> sh) & 0xFFu);
        a_out[2] = q2_expand_byte((qs.y >> sh) & 0xFFu);
        a_out[1] = q2_expand_byte((qs.z >> sh) & 0xFFu);
        a_out[3] = q2_expand_byte((qs.w >> sh) & 0xFFu);
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + 1024) + ((k32 >> 1) * 8 + r)), cf.d_lo, cf.d_hi);
    } else if constexpr (KIND == IQ_KIND_Q2K) {
        const int sh = c * 8;
        cf.d_lo = pd_lo; cf.dmin_lo = pdmin_lo;
        cf.d_hi = pd_hi; cf.dmin_hi = pdmin_hi;
        const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + (k32 * 8 + r));
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 320) + (k32 * 8 + r));
        a_out[0] = iq_other_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sc_pack & 0xFu);
        a_out[2] = iq_other_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), (sc_pack >> 8) & 0xFu);
        a_out[1] = iq_other_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), (sc_pack >> 16) & 0xFu);
        a_out[3] = iq_other_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), (sc_pack >> 24) & 0xFu);
        cf.sc_lo0 = sc_pack & 0xFu; cf.sc_lo1 = (sc_pack >> 8) & 0xFu;
        cf.sc_hi0 = (sc_pack >> 16) & 0xFu; cf.sc_hi1 = (sc_pack >> 24) & 0xFu;
        cf.mn_lo0 = (sc_pack >> 4) & 0xFu; cf.mn_lo1 = (sc_pack >> 12) & 0xFu;
        cf.mn_hi0 = (sc_pack >> 20) & 0xFu; cf.mn_hi1 = (sc_pack >> 28) & 0xFu;
    } else if constexpr (KIND == IQ_KIND_IQ1_S) {
        const int l0 = c >> 1, l1 = 2 + (c >> 1);
        float dr, dhi;
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        cf.d_lo = dr; cf.d_hi = dhi;
        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 32) + (k32 * 8 + r));
        const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 544) + (k32 * 8 + r));
        const uint32_t qhr = qhp & 0xFFFFu, qhhi = qhp >> 16;
        const uint32_t i0r = ((qs.x >> (8 * l0)) & 0xFFu) | (((qhr >> (3 * l0)) & 7u) << 8);
        const uint32_t i1r = ((qs.x >> (8 * l1)) & 0xFFu) | (((qhr >> (3 * l1)) & 7u) << 8);
        const uint32_t i0hi = ((qs.y >> (8 * l0)) & 0xFFu) | (((qhhi >> (3 * l0)) & 7u) << 8);
        const uint32_t i1hi = ((qs.y >> (8 * l1)) & 0xFFu) | (((qhhi >> (3 * l1)) & 7u) << 8);
        a_out[0] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i0r, c & 1), 2 * ((qhr >> 12) & 7u) + 1);
        a_out[2] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i1r, c & 1), 2 * ((qhr >> 12) & 7u) + 1);
        a_out[1] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i0hi, c & 1), 2 * ((qhhi >> 12) & 7u) + 1);
        a_out[3] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i1hi, c & 1), 2 * ((qhhi >> 12) & 7u) + 1);
        cf.sc_lo0 = 2 * ((qhr >> 12) & 7u) + 1;
        cf.sc_hi0 = 2 * ((qhhi >> 12) & 7u) + 1;
        cf.sign_lo = (qhr & 0x8000u) ? -1 : 1;
        cf.sign_hi = (qhhi & 0x8000u) ? -1 : 1;
    } else {  // IQ1_M
        const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r);
        auto unpack_sc = [&](uint32_t lo32, uint32_t hi32, float& d_out,
                             int32_t& s_first, int32_t& s_second) {
            const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16;
            const uint32_t sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
            const uint16_t d_bits = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int wi = k32 >> 1;
            const uint32_t scw = (wi == 0) ? sc0 : (wi == 1) ? sc1 : (wi == 2) ? sc2 : sc3;
            const int bsh = (k32 & 1) * 6;
            s_first = static_cast<int32_t>(2 * ((scw >> bsh) & 7u) + 1);
            s_second = static_cast<int32_t>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
        };
        unpack_sc(sc_u4.x, sc_u4.y, cf.d_lo, cf.sc_lo0, cf.sc_lo1);
        unpack_sc(sc_u4.z, sc_u4.w, cf.d_hi, cf.sc_hi0, cf.sc_hi1);
        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + (k32 * 8 + r));
        const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + (k32 * 8 + r));
        const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu;
        const uint32_t qh0hi = (qhp >> 16) & 0xFFu, qh1hi = qhp >> 24;
        const int c_hi = c >> 1;
        const uint32_t i0r = ((qs.x >> (8 * c_hi)) & 0xFFu) | (((qh0r << (8 - 4 * c_hi)) & 0x700u));
        const uint32_t i1r = ((qs.x >> (16 + 8 * c_hi)) & 0xFFu) | (((qh1r << (8 - 4 * c_hi)) & 0x700u));
        const uint32_t i0hi = ((qs.y >> (8 * c_hi)) & 0xFFu) | (((qh0hi << (8 - 4 * c_hi)) & 0x700u));
        const uint32_t i1hi = ((qs.y >> (16 + 8 * c_hi)) & 0xFFu) | (((qh1hi << (8 - 4 * c_hi)) & 0x700u));
        a_out[0] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i0r, c & 1), cf.sc_lo0);
        a_out[1] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i0hi, c & 1), cf.sc_hi0);
        a_out[2] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i1r, c & 1), cf.sc_lo1);
        a_out[3] = iq_other_mul_s8x4_s(iq_other_iq1s_half(i1hi, c & 1), cf.sc_hi1);
        cf.dlt_lo[0] = (qh0r & 0x08u) ? -1 : 1; cf.dlt_lo[1] = (qh0r & 0x80u) ? -1 : 1; cf.dlt_lo[2] = (qh1r & 0x08u) ? -1 : 1; cf.dlt_lo[3] = (qh1r & 0x80u) ? -1 : 1;
        cf.dlt_hi[0] = (qh0hi & 0x08u) ? -1 : 1; cf.dlt_hi[1] = (qh0hi & 0x80u) ? -1 : 1; cf.dlt_hi[2] = (qh1hi & 0x08u) ? -1 : 1; cf.dlt_hi[3] = (qh1hi & 0x80u) ? -1 : 1;
    }
    return cf;
}

// ---------------------------------------------------------------------------
// Warpsplit: M >= 2, TN = min(total_nt, 4), mb mapped to blockIdx.y, 128
// threads (Q2_0, Q2_K, IQ1_S, IQ1_M only).
// ---------------------------------------------------------------------------
template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_other_warpsplit_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const short4* __restrict__ xs8, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad, int y_stride) {
    static_assert((KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_Q2_0) && TN >= 1 && TN <= 4, "warpsplit other kinds / TN");
    constexpr int SLAB_BYTES = (KIND == IQ_KIND_IQ1_S) ? 800 : (KIND == IQ_KIND_Q2K) ? 1344 : (KIND == IQ_KIND_IQ1_M) ? 896 : 1152;
    __shared__ float s_red[4][16][TN * 8];        // <= 8 KiB (TN=4)

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x, mb = blockIdx.y, nt_base = mb * TN;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;

    int32_t sq[TN][4];
    float acc[TN][4];
    int32_t sdelta_lo[TN][2], sdelta_hi[TN][2];
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) { sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
        acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
        sdelta_lo[tn][0] = sdelta_lo[tn][1] = 0; sdelta_hi[tn][0] = sdelta_hi[tn][1] = 0; }
    const uint8_t* tile_base = W + (size_t)tile * n_groups * SLAB_BYTES;
    float d_g_lo = 0.0f, d_g_hi = 0.0f;
    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = tile_base + (size_t)g * SLAB_BYTES;
        uint32_t q2sum[8];
        float pd_lo = 0.0f, pdmin_lo = 0.0f, pd_hi = 0.0f, pdmin_hi = 0.0f;
        if constexpr (KIND == IQ_KIND_Q2K) {
            // Each lane owns one token's 8 k32 Q2_K half-sums in registers;
            // inner loop broadcasts via SHFL instead of 64 global xs8 loads.
            const int my_tok = mb * 32 + lane;
            const int safe_tok = (my_tok < m_pad) ? my_tok : (m_pad - 1);
            const uint4* xp4 = reinterpret_cast<const uint4*>(xs8 + ((size_t)g * m_pad + safe_tok) * 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 u = __ldg(xp4 + j);
                const int f0 = (int32_t)(int16_t)(u.x & 0xFFFFu) + (int32_t)(int16_t)(u.x >> 16);
                const int h0 = (int32_t)(int16_t)(u.y & 0xFFFFu) + (int32_t)(int16_t)(u.y >> 16);
                const int f1 = (int32_t)(int16_t)(u.z & 0xFFFFu) + (int32_t)(int16_t)(u.z >> 16);
                const int h1 = (int32_t)(int16_t)(u.w & 0xFFFFu) + (int32_t)(int16_t)(u.w >> 16);
                q2sum[2 * j] = (uint32_t)(uint16_t)(int16_t)f0 | ((uint32_t)(uint16_t)(int16_t)h0 << 16);
                q2sum[2 * j + 1] = (uint32_t)(uint16_t)(int16_t)f1 | ((uint32_t)(uint16_t)(int16_t)h1 << 16);
            }
            const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r);
            half2_to_floats(dm.x, pd_lo, pdmin_lo);
            half2_to_floats(dm.y, pd_hi, pdmin_hi);
        }
        #pragma unroll 8
        for (int k32 = 0; k32 < 8; ++k32) {
            uint32_t a_out[4];
            IqOtherCoeff cf = iq_other_decode_k32<KIND>(slab, k32, r, c, a_out,
                pd_lo, pdmin_lo, pd_hi, pdmin_hi);
            if (k32 == 0) { d_g_lo = cf.d_lo; d_g_hi = cf.d_hi; }
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                const int g_nt = nt_base + tn;
                if (g_nt >= total_nt) break;
                const uint4 bv = __ldg(xq4 + (((size_t)g * total_nt + g_nt) * 4 + (k32 >> 1)) * 32 + lane);
                const uint32_t bv0 = (k32 & 1) ? bv.z : bv.x, bv1 = (k32 & 1) ? bv.w : bv.y;
                int32_t d0, d1, d2, d3;
                if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M) {
                    int32_t part[2][4];
                    if constexpr (KIND == IQ_KIND_Q2K) {
                        const int ltok0 = tn * 8 + 2 * c;
                        const uint32_t p0 = __shfl_sync(0xffffffffu, q2sum[k32], ltok0);
                        const uint32_t p1 = __shfl_sync(0xffffffffu, q2sum[k32], ltok0 + 1);
                        part[0][0] = (int32_t)(int16_t)(p0 & 0xFFFFu);
                        part[0][1] = (int32_t)(int16_t)(p0 >> 16);
                        part[1][0] = (int32_t)(int16_t)(p1 & 0xFFFFu);
                        part[1][1] = (int32_t)(int16_t)(p1 >> 16);
                    } else {
                        const int t0 = g_nt * 8 + 2 * c;
                        const short4 x0 = __ldg(xs8 + ((size_t)g * m_pad + t0) * 8 + k32);
                        const short4 x1 = __ldg(xs8 + ((size_t)g * m_pad + t0 + 1) * 8 + k32);
                        part[0][0] = x0.x; part[0][1] = x0.y; part[0][2] = x0.z; part[0][3] = x0.w;
                        part[1][0] = x1.x; part[1][1] = x1.y; part[1][2] = x1.z; part[1][3] = x1.w;
                    }
                    iq_other_mma_zero(d0, d1, d2, d3, a_out[0], a_out[1], a_out[2], a_out[3], bv0, bv1);
                    sq[tn][0] += d0; sq[tn][1] += d1; sq[tn][2] += d2; sq[tn][3] += d3;
                    if constexpr (KIND == IQ_KIND_Q2K) iq_other_apply_q2k_corr(cf, part, acc[tn]); else iq_other_apply_iq1m_corr(cf, part, acc[tn]);
                } else {
                    iq_other_mma_zero(d0, d1, d2, d3, a_out[0], a_out[1], a_out[2], a_out[3], bv0, bv1);
                    sq[tn][0] += d0; sq[tn][1] += d1; sq[tn][2] += d2; sq[tn][3] += d3;
                    if constexpr (KIND == IQ_KIND_IQ1_S) {
                        const int t0 = g_nt * 8 + 2 * c;
                        const short4 x0 = __ldg(xs8 + ((size_t)g * m_pad + t0) * 8 + k32);
                        const short4 x1 = __ldg(xs8 + ((size_t)g * m_pad + t0 + 1) * 8 + k32);
                        sdelta_lo[tn][0] += cf.sc_lo0 * cf.sign_lo * ((int32_t)x0.x + x0.y + x0.z + x0.w);
                        sdelta_lo[tn][1] += cf.sc_lo0 * cf.sign_lo * ((int32_t)x1.x + x1.y + x1.z + x1.w);
                        sdelta_hi[tn][0] += cf.sc_hi0 * cf.sign_hi * ((int32_t)x0.x + x0.y + x0.z + x0.w);
                        sdelta_hi[tn][1] += cf.sc_hi0 * cf.sign_hi * ((int32_t)x1.x + x1.y + x1.z + x1.w);
                    }
                }
                if constexpr (KIND == IQ_KIND_Q2_0) {
                    if (k32 & 1) {
                        acc[tn][0] += cf.d_lo * (float)sq[tn][0]; acc[tn][1] += cf.d_lo * (float)sq[tn][1];
                        acc[tn][2] += cf.d_hi * (float)sq[tn][2]; acc[tn][3] += cf.d_hi * (float)sq[tn][3];
                        sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
                    }
                }
            }
        }
        if constexpr (KIND != IQ_KIND_Q2_0) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M) {
                    acc[tn][0] += d_g_lo * (float)sq[tn][0]; acc[tn][1] += d_g_lo * (float)sq[tn][1];
                    acc[tn][2] += d_g_hi * (float)sq[tn][2]; acc[tn][3] += d_g_hi * (float)sq[tn][3];
                } else {
                    acc[tn][0] += d_g_lo * ((float)sq[tn][0] + 0.125f * (float)sdelta_lo[tn][0]);
                    acc[tn][1] += d_g_lo * ((float)sq[tn][1] + 0.125f * (float)sdelta_lo[tn][1]);
                    acc[tn][2] += d_g_hi * ((float)sq[tn][2] + 0.125f * (float)sdelta_hi[tn][0]);
                    acc[tn][3] += d_g_hi * ((float)sq[tn][3] + 0.125f * (float)sdelta_hi[tn][1]);
                }
                sq[tn][0] = sq[tn][1] = sq[tn][2] = sq[tn][3] = 0;
                sdelta_lo[tn][0] = sdelta_lo[tn][1] = 0;
                sdelta_hi[tn][0] = sdelta_hi[tn][1] = 0;
            }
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
            const int s_t = tn * 8 + 2 * c;
            const int t0 = nt_base * 8 + s_t;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { f0 += s_red[w][r][s_t]; f1 += s_red[w][r][s_t + 1]; f2 += s_red[w][r + 8][s_t]; f3 += s_red[w][r + 8][s_t + 1]; }
            const int row0 = tile * 16 + r, row1 = row0 + 8;
            if (t0 < M) { const float s_t0 = sx[t0]; if (row0 < rows) Y[(size_t)t0 * y_stride + row0] = __float2half(f0 * s_t0); if (row1 < rows) Y[(size_t)t0 * y_stride + row1] = __float2half(f2 * s_t0); }
            if (t0 + 1 < M) { const float s_t1 = sx[t0 + 1]; if (row0 < rows) Y[(size_t)(t0 + 1) * y_stride + row0] = __float2half(f1 * s_t1); if (row1 < rows) Y[(size_t)(t0 + 1) * y_stride + row1] = __float2half(f3 * s_t1); }
        }
    }
}

// ---------------------------------------------------------------------------
// Ora warpsplit for IQ4_XS / IQ2_XXS (M >= 2, TN = min(total_nt, 4), mb on
// blockIdx.y): same 16-row / 4-warp / group-split topology and epilogue as
// above (no K-loop barriers), with the shared Ora codec (IQ4_XS header
// hoisted to once per group, IQ2_XXS grid LUT R=2 + SGN_R=4 sign table),
// one-k4 rolling weight prefetch and x B fragments hoisted to one uint4
// load per (tn, k4). launch_bounds(128, 4): LB4 wins on all measured
// shapes (LB5/LB6 cost ILP). SMEM: IQ4_XS 8.2 KiB, IQ2_XXS 14.4 KiB.
// ---------------------------------------------------------------------------
template <int KIND, int TN>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_other_ora_warpsplit_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride) {
    static_assert(KIND == IQ_KIND_IQ4_XS || KIND == IQ_KIND_IQ2_XXS,
                  "other Ora warpsplit: IQ4_XS or IQ2_XXS only");
    static_assert(TN >= 1 && TN <= 4, "other Ora warpsplit TN must be 1..4");
    using Tr = IqQeOraWsTrait<KIND>;
    using Slot = typename Tr::type;
    constexpr int SLAB = Tr::SLAB;
    constexpr int GRID_N = Tr::GRID_N;
    constexpr int SGN_N = Tr::USE_SGN ? 256 * IQ_QE_ORA_WS_SGN_R : 1;
    __shared__ __align__(16) uint32_t s_grid[GRID_N];
    __shared__ __align__(16) uint32_t s_sgn[SGN_N];
    __shared__ float s_red[4][16][TN * 8];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    const int tile = blockIdx.x, mb = blockIdx.y, nt_base = mb * TN;
    if (tile >= (rows >> 4)) return;
    const int total_nt = m_pad >> 3;

    if constexpr (GRID_N > 1) {
        const uint32_t* g32 = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid);
        for (int i = tid; i < GRID_N; i += 128)
            s_grid[i] = __ldg(g32 + i);
    }
    iq_qe_ora_ws_fill_sgn<KIND>(s_sgn, tid, 128);
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    const uint32_t sgn_lane_base = Tr::USE_SGN
        ? (chunk_smem_addr(s_sgn) + (uint32_t)(lane & (IQ_QE_ORA_WS_SGN_R - 1)) * 4u) : 0u;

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
            for (int tn = 0; tn < TN; ++tn) {
                const int g_nt = nt_base + tn;
                bvv[tn] = (g_nt < total_nt)
                    ? __ldg(xq4 + (((size_t)g * total_nt + g_nt) * 4 + k4) * 32 + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub)
                iq_qe_ora_ws_k32<KIND, TN>(cur, sub, 2 * k4 + sub, c, h,
                                           grid_base, sgn_lane_base, bvv, sq);
            cur = nxt;
        }
        iq_qe_ora_ws_fold<KIND, TN>(h, acc, sq);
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
            const int s_t = tn * 8 + 2 * c;
            const int t0 = nt_base * 8 + s_t;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                f0 += s_red[w][r][s_t]; f1 += s_red[w][r][s_t + 1];
                f2 += s_red[w][r + 8][s_t]; f3 += s_red[w][r + 8][s_t + 1];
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

// ---------------------------------------------------------------------------
// Persistent M=33..64 for IQ4_XS / IQ2_XXS (total_nt 5..8): ticket-claimed
// 16-row x 64-token (TN=8) CTAs, grid <= g_qe_sms. Decode/fold/epilogue
// are the Ora warpsplit ones (iq_qe_ora_ws_*), chunked by TN=4 halves so
// sq/bvv stay TN=4-sized; the per-half fold adds acc_h into acc[tn0+i]
// once per group, exactly as the warpsplit fold does per TN. Both halves
// replay the same 4 k4 slots of the current slab, so the rolling `cur`
// (which the first half leaves holding the next slab's k4=0 prefetch, or
// a zero Slot when there is no next slab) must be rewound to slab k4=0
// before the second half -- see the half-loop fix below. No K-split:
// g_qe_ws is unused (its 512-piece / 32 MiB sizing is not relied on).
// ---------------------------------------------------------------------------
template <int KIND>
__global__ void __launch_bounds__(128, 4)
gemm_iq_qe_other_persistent_kernel(
    const uint8_t* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int y_stride,
    unsigned* __restrict__ ticket, int n_tiles) {
    static_assert(KIND == IQ_KIND_IQ4_XS || KIND == IQ_KIND_IQ2_XXS,
                  "other persistent: IQ4_XS or IQ2_XXS only");
    using Tr = IqQeOraWsTrait<KIND>;
    using Slot = typename Tr::type;
    constexpr int SLAB = Tr::SLAB, GRID_N = Tr::GRID_N;
    constexpr int SGN_N = Tr::USE_SGN ? 256 * IQ_QE_ORA_WS_SGN_R : 1;
    static_assert(GRID_N * 4 + SGN_N * 4 + 4 * 16 * 64 * 4 <= 101376,
                  "other persistent SMEM over 101376 B");
    __shared__ __align__(16) uint32_t s_grid[GRID_N];
    __shared__ __align__(16) uint32_t s_sgn[SGN_N];
    __shared__ float s_red[4][16][64];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3, total_nt = m_pad >> 3;
    if constexpr (GRID_N > 1) {
        const uint32_t* g32 = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid);
        for (int i = tid; i < GRID_N; i += 128) s_grid[i] = __ldg(g32 + i);
    }
    iq_qe_ora_ws_fill_sgn<KIND>(s_sgn, tid, 128);
    __syncthreads();
    const uint32_t grid_base = chunk_smem_addr(s_grid);
    const uint32_t sgn_lane_base = Tr::USE_SGN
        ? (chunk_smem_addr(s_sgn) + (uint32_t)(lane & (IQ_QE_ORA_WS_SGN_R - 1)) * 4u) : 0u;
    __shared__ int s_work;
    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(n_tiles + gridDim.x - 1));
        __syncthreads();
        const int tile = s_work;
        if (tile >= n_tiles) break;
        float acc[8][4];
        #pragma unroll
        for (int tn = 0; tn < 8; ++tn)
            acc[tn][0] = acc[tn][1] = acc[tn][2] = acc[tn][3] = 0.0f;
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
            for (int half = 0; half < 2; ++half) {
                const int tn0 = half * 4;
                // Second half replays k4 0..3 of THIS slab for tn0=4..7;
                // `cur` still holds the slab_next k4=0 prefetch issued
                // by the first half's k4=3 (zero Slot for the last
                // group), so rewind it or k32 0/1 are decoded from the
                // wrong slab for every token in the second half.
                if (half == 1) cur = Tr::load(slab, 0, lane, r);
                int32_t sq[4][4]; float acc_h[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sq[i][0] = sq[i][1] = sq[i][2] = sq[i][3] = 0;
                    acc_h[i][0] = acc_h[i][1] = acc_h[i][2] = acc_h[i][3] = 0.0f;
                }
                #pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    Slot nxt{};
                    if (k4 < 3) nxt = Tr::load(slab, k4 + 1, lane, r);
                    else if (slab_next) nxt = Tr::load(slab_next, 0, lane, r);
                    uint4 bvv[4];
                    #pragma unroll
                    for (int tn = 0; tn < 4; ++tn)
                        bvv[tn] = ((tn0 + tn) < total_nt)
                            ? __ldg(xq4 + (((size_t)g * total_nt + tn0 + tn) * 4 + k4) * 32 + lane)
                            : make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub)
                        iq_qe_ora_ws_k32<KIND, 4>(cur, sub, 2 * k4 + sub, c, h,
                                                  grid_base, sgn_lane_base, bvv, sq);
                    cur = nxt;
                }
                iq_qe_ora_ws_fold<KIND, 4>(h, acc_h, sq);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) acc[tn0 + i][j] += acc_h[i][j];
            }
        }
        #pragma unroll
        for (int tn = 0; tn < 8; ++tn) {
            const int t0 = tn * 8 + 2 * c;
            s_red[wid][r][t0] = acc[tn][0]; s_red[wid][r][t0 + 1] = acc[tn][1];
            s_red[wid][r + 8][t0] = acc[tn][2]; s_red[wid][r + 8][t0 + 1] = acc[tn][3];
        }
        __syncthreads();
        if (wid == 0) {
            #pragma unroll
            for (int tn = 0; tn < 8; ++tn) {
                const int s_t = tn * 8 + 2 * c, t0 = s_t;
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    f0 += s_red[w][r][s_t]; f1 += s_red[w][r][s_t + 1];
                    f2 += s_red[w][r + 8][s_t]; f3 += s_red[w][r + 8][s_t + 1];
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
        __syncthreads();
    }
}

template <int KIND>
inline void launch_iq_qe_other_persistent(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream) {
    // First entry only: register the persistent kernels' SMEM carveout
    // even when the workspace was initialised without glimmer_iq_qe_init
    // (which is the only other caller of iq_qe_other_register_all).
    static bool registered = false;
    if (!registered) {
        iq_qe_other_register_all();
        registered = true;
    }
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws || g_qe_sms == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone)
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                            "glimmer_q4tcqe_init must be called before CUDA graph capture");
        glimmer_q4tcqe_init(stream);
    }
    // Unlike the cp.async persistent launchers, reset the shared ticket
    // host-side: this kernel is the only consumer that must work on a
    // second launch without a fresh glimmer_q4tcqe_init.
    q4tc_check_cuda(cudaMemsetAsync(g_qe_ticket, 0, sizeof(unsigned), stream),
                    "iq_qe_other_persistent: reset g_qe_ticket");
    const int n_tiles = rows >> 4, n_groups = cols / GL_GROUP;
    const int grid = (n_tiles < g_qe_sms) ? n_tiles : g_qe_sms;
    gemm_iq_qe_other_persistent_kernel<KIND><<<grid, 128, 0, stream>>>(
        (const uint8_t*)W, (const uint4*)xq, sx, (half*)Y,
        M, rows, n_groups, m_pad, y_stride, g_qe_ticket, n_tiles);
    q4tc_check_cuda(cudaGetLastError(), "gemm_iq_qe_other_persistent_kernel launch");
}

template <int KIND>
inline void launch_iq_qe_other_warpsplit(
    const void* W, const void* xq, const void* xs8, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream) {
    const int total_nt = m_pad >> 3, n_groups = cols / GL_GROUP;
    const int TN = total_nt <= 4 ? total_nt : 4;
    if constexpr (KIND == IQ_KIND_IQ4_XS || KIND == IQ_KIND_IQ2_XXS) {
        (void)xs8;
        const dim3 grid(rows >> 4, (total_nt + TN - 1) / TN);
        #define IQ_QE_OTHER_ORA_WS_LAUNCH(TNV) gemm_iq_qe_other_ora_warpsplit_kernel<KIND, TNV><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride)
        if (TN == 1) IQ_QE_OTHER_ORA_WS_LAUNCH(1);
        else if (TN == 2) IQ_QE_OTHER_ORA_WS_LAUNCH(2);
        else if (TN == 3) IQ_QE_OTHER_ORA_WS_LAUNCH(3);
        else IQ_QE_OTHER_ORA_WS_LAUNCH(4);
        #undef IQ_QE_OTHER_ORA_WS_LAUNCH
    } else {
        const dim3 grid(rows >> 4, (total_nt + TN - 1) / TN);
        #define IQ_QE_OTHER_WS_LAUNCH(TNV) gemm_iq_qe_other_warpsplit_kernel<KIND, TNV><<<grid, 128, 0, stream>>>((const uint8_t*)W, (const uint4*)xq, (const short4*)xs8, sx, (half*)Y, M, rows, n_groups, m_pad, y_stride)
        if (TN == 1) IQ_QE_OTHER_WS_LAUNCH(1);
        else if (TN == 2) IQ_QE_OTHER_WS_LAUNCH(2);
        else if (TN == 3) IQ_QE_OTHER_WS_LAUNCH(3);
        else IQ_QE_OTHER_WS_LAUNCH(4);
        #undef IQ_QE_OTHER_WS_LAUNCH
    }
}
