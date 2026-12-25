// iq_decode.cuh - PTX/device helpers, per-kind LUT code decoders, and MMA dot accumulators.
#pragma once
#include "iq_tables.cuh"

// ============================================================================
// PTX & Inline Device Helpers
// ============================================================================
static __device__ __forceinline__ int iq_slab_bytes(int kind) {
    switch (kind) {
        case IQ_KIND_Q8_0:    return 4352;
        case IQ_KIND_Q2_0:    return 1152;
        case IQ_KIND_Q4K:     return 2304;
        case IQ_KIND_IQ4_XS:  return 2176;
        case IQ_KIND_IQ2_XXS: return 1056;
        case IQ_KIND_IQ3_XXS: return 1568;
        case IQ_KIND_IQ3_S:   return 1760;
        case IQ_KIND_IQ1_S:   return 800;
        case IQ_KIND_Q2K:     return 1344;
        case IQ_KIND_Q3K:     return 1760;
        case IQ_KIND_IQ2_XS:  return 1184;
        case IQ_KIND_IQ2_S:   return 1312;
        case IQ_KIND_IQ1_M:   return 896;
        default:              return 0;
    }
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}

static __device__ __forceinline__ uint32_t iq_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void iq_cp16_pred(uint32_t s_addr, const void* g_ptr, bool p) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n"
        :: "r"(s_addr), "l"(g_ptr), "r"(static_cast<int>(p))
        : "memory"
    );
}

static __device__ __forceinline__ void iq_bar_init(uint64_t* bar, int count) {
    uint32_t a = iq_smem_addr(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
}

static __device__ __forceinline__ void iq_bar_wait(uint64_t* bar, int parity) {
    uint32_t a = iq_smem_addr(bar);
    uint32_t ok;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(ok) : "r"(a), "r"(parity) : "memory"
        );
    } while (!ok);
}

static __device__ __forceinline__ void iq_cp_async_bar_arrive(uint64_t* bar) {
    uint32_t a = iq_smem_addr(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}

static __device__ __forceinline__ void iq_bar_arrive(uint64_t* bar) {
    uint32_t a = iq_smem_addr(bar);
    [[maybe_unused]] uint64_t state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(state) : "r"(a) : "memory");
}

// ============================================================================
// Per-Kind Bitwise / LUT Code Decoders & MMA Dot Accumulator (all 13 Kinds)
// ============================================================================
static __device__ __forceinline__ uint32_t u2_expand_byte(uint32_t b) {
    return (b & 0x03u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
}

static __device__ __forceinline__ uint32_t q2_expand_byte(uint32_t b) {
    const uint32_t t = u2_expand_byte(b);
    return (t + 0x7F7F7F7Fu) ^ 0x80808080u;
}

static __device__ __forceinline__ uint32_t q3_h4_sub4_mask(uint32_t h4) {
    const uint32_t inv = (~h4) & 0x0Fu;
    return ((inv & 1u) | ((inv & 2u) << 7) | ((inv & 4u) << 14) | ((inv & 8u) << 21)) * 0xFCu;
}

static __device__ __forceinline__ uint32_t sign4_to_mask32(uint32_t s4) {
    return ((s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21)) * 0xFFu;
}

static __device__ __forceinline__ uint32_t apply_sign_mask(uint32_t val, uint32_t mask) {
    return (val ^ mask) + (mask & 0x01010101u);
}

// Arithmetic expansion of a 7-bit GGML sign code into a 32-bit byte mask (half=0: low 4
// signs, half=1: high 4 signs). Matches c_ksigns64[field] >> (half*32) exactly, but
// replaces a divergent 64-bit L1 gather with popc + bit ops.
static __device__ __forceinline__ uint32_t ksigns_field_to_mask32(uint32_t field7, uint32_t half) {
    const uint32_t p = static_cast<uint32_t>(__popc(field7)) & 1u;
    const uint32_t s = field7 ^ (p << 7);
    return sign4_to_mask32((s >> (half * 4)) & 0xFu);
}

static __device__ __forceinline__ uint32_t iq_ldg_u32(const uint32_t* p) {
    return __ldg(p);
}

static __device__ __forceinline__ uint64_t iq_ldg_u64(const uint64_t* p) {
    return static_cast<uint64_t>(__ldg(reinterpret_cast<const unsigned long long*>(p)));
}

static __device__ __forceinline__ uint32_t iq_ldg_u8(const int8_t* p) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint8_t*>(p)));
}

static __device__ __forceinline__ uint32_t iq_lds_u32(const uint32_t* p) {
    uint32_t v;
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}

static __device__ __forceinline__ uint64_t iq_lds_u64(const uint64_t* p) {
    uint64_t v;
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(a));
    return v;
}

template <bool SHARED>
static __device__ __forceinline__ uint32_t iq_grid_ld32(
    const uint32_t* smem_tbl, const uint32_t* glob_tbl, uint32_t idx
) {
    if constexpr (SHARED) return iq_lds_u32(smem_tbl + idx);
    else return iq_ldg_u32(glob_tbl + idx);
}

// Load ONLY the low/high 32-bit half of a 64-bit table entry (half = c & 1).
// Same bytes as (uint32_t)(tbl64[idx] >> (half*32)), but half the shared/global width.
template <bool SHARED>
static __device__ __forceinline__ uint32_t iq_grid_ld_half32(
    const uint64_t* smem_tbl, const uint64_t* glob_tbl, uint32_t idx, uint32_t half
) {
    const uint32_t word_idx = (idx << 1) | half;
    if constexpr (SHARED) return iq_lds_u32(reinterpret_cast<const uint32_t*>(smem_tbl) + word_idx);
    else return iq_ldg_u32(reinterpret_cast<const uint32_t*>(glob_tbl) + word_idx);
}

static __device__ __forceinline__ uint32_t iq4nl_map4(uint32_t nib4) {
    // 16-entry IQ4_NL LUT via PRMT.B32 (0 L1 gathers): indices live in the low nibble of each byte.
    const uint32_t sel = (nib4 & 0xFu) | ((nib4 >> 4) & 0xF0u) |
                         ((nib4 >> 8) & 0xF00u) | ((nib4 >> 12) & 0xF000u);
    constexpr uint32_t t0 = 0xBFAD9881u; // -127, -104,  -83,  -65
    constexpr uint32_t t1 = 0xF6EADDCFu; //  -49,  -35,  -22,  -10
    constexpr uint32_t t2 = 0x26190D01u; //    1,   13,   25,   38
    constexpr uint32_t t3 = 0x71594535u; //   53,   69,   89,  113
    const uint32_t lo = __byte_perm(t0, t1, sel);
    const uint32_t hi = __byte_perm(t2, t3, sel);
    const uint32_t mask = 0x3210u | ((sel & 0x8888u) >> 1);
    return __byte_perm(lo, hi, mask);
}

static __device__ __forceinline__ void half2_to_floats(uint32_t h2, float& lo, float& hi) {
    const half2 v = *reinterpret_cast<const half2*>(&h2);
    lo = __low2float(v);
    hi = __high2float(v);
}

template <int KIND>
struct IqDecodedK32 {
    uint32_t a0, a1, a2, a3;
    float s0_r, s0_hi;
    float s1_r, s1_hi;
    float m0_r, m0_hi;
    float m1_r, m1_hi;
    // Extra per-8 deltas for IQ1_M (KIND == IQ_KIND_IQ1_M)
    float dlt0_r, dlt1_r, dlt2_r, dlt3_r;
    float dlt0_hi, dlt1_hi, dlt2_hi, dlt3_hi;
};

template <int KIND, bool SHARED_GRID = false>
static __device__ __forceinline__ IqDecodedK32<KIND> decode_k32_codes(
    const uint8_t* __restrict__ slab, int k32, int lane, int r, int c,
    const void* __restrict__ grid_smem = nullptr
) {
    const uint32_t* const smem32 = static_cast<const uint32_t*>(grid_smem);
    const uint64_t* const smem64 = static_cast<const uint64_t*>(grid_smem);
    IqDecodedK32<KIND> res{};
    if constexpr (KIND == IQ_KIND_Q8_0) {
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
        const uint2 q0 = qs[(k32 * 2 + 0) * 32 + lane];
        const uint2 q1 = qs[(k32 * 2 + 1) * 32 + lane];
        res.a0 = q0.x; res.a1 = q0.y;
        res.a2 = q1.x; res.a3 = q1.y;
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab + 4096)[k32 * 8 + r];
        half2_to_floats(d_pair, res.s0_r, res.s0_hi);
    } else if constexpr (KIND == IQ_KIND_Q2_0) {
        const uint4 qs = reinterpret_cast<const uint4*>(slab)[k32 * 8 + r];
        const int sh = c * 8;
        res.a0 = q2_expand_byte((qs.x >> sh) & 0xFFu);
        res.a2 = q2_expand_byte((qs.y >> sh) & 0xFFu);
        res.a1 = q2_expand_byte((qs.z >> sh) & 0xFFu);
        res.a3 = q2_expand_byte((qs.w >> sh) & 0xFFu);
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab + 1024)[(k32 >> 1) * 8 + r];
        half2_to_floats(d_pair, res.s0_r, res.s0_hi);
    } else if constexpr (KIND == IQ_KIND_Q4K) {
        const int k4 = k32 >> 1;
        const uint4 q_u4 = reinterpret_cast<const uint4*>(slab)[k4 * 32 + lane];
        const uint32_t w01 = (k32 & 1) ? q_u4.z : q_u4.x;
        const uint32_t w23 = (k32 & 1) ? q_u4.w : q_u4.y;
        res.a0 = w01 & 0x0F0F0F0Fu;
        res.a1 = (w01 >> 4) & 0x0F0F0F0Fu;
        res.a2 = w23 & 0x0F0F0F0Fu;
        res.a3 = (w23 >> 4) & 0x0F0F0F0Fu;

        const uint4 hr  = reinterpret_cast<const uint4*>(slab + 2048)[r * 2 + 0];
        const uint4 hhi = reinterpret_cast<const uint4*>(slab + 2048)[r * 2 + 1];
        float dr, dmr, dhi, dmhi;
        half2_to_floats(hr.x, dr, dmr);
        half2_to_floats(hhi.x, dhi, dmhi);

        auto extract_sc_m = [&](const uint4& h, uint32_t& sc, uint32_t& mn) {
            if (k32 < 4) {
                sc = (h.y >> (k32 * 8)) & 63u;
                mn = (h.z >> (k32 * 8)) & 63u;
            } else {
                const int j = k32 - 4;
                const uint32_t b2 = (h.w >> (j * 8)) & 0xFFu;
                const uint32_t b0 = (h.y >> (j * 8)) & 0xFFu;
                const uint32_t b1 = (h.z >> (j * 8)) & 0xFFu;
                sc = (b2 & 0x0Fu) | ((b0 >> 6) << 4);
                mn = (b2 >> 4) | ((b1 >> 6) << 4);
            }
        };
        uint32_t sc_r, mn_r, sc_hi, mn_hi;
        extract_sc_m(hr, sc_r, mn_r);
        extract_sc_m(hhi, sc_hi, mn_hi);
        res.s0_r  = dr * static_cast<float>(sc_r);
        res.m0_r  = -dmr * static_cast<float>(mn_r);
        res.s0_hi = dhi * static_cast<float>(sc_hi);
        res.m0_hi = -dmhi * static_cast<float>(mn_hi);
    } else if constexpr (KIND == IQ_KIND_IQ4_XS) {
        const int k4 = k32 >> 1;
        const uint4 q_u4 = reinterpret_cast<const uint4*>(slab)[k4 * 32 + lane];
        const uint32_t w01 = (k32 & 1) ? q_u4.z : q_u4.x;
        const uint32_t w23 = (k32 & 1) ? q_u4.w : q_u4.y;
        res.a0 = iq4nl_map4(w01);
        res.a1 = iq4nl_map4(w01 >> 4);
        res.a2 = iq4nl_map4(w23);
        res.a3 = iq4nl_map4(w23 >> 4);

        const uint4 hdr = reinterpret_cast<const uint4*>(slab + 2048)[r];
        float dr, dhi;
        uint32_t sh_r  = hdr.x >> 16;
        uint32_t sh_hi = hdr.z >> 16;
        half2_to_floats((hdr.x & 0xFFFFu) | ((hdr.z & 0xFFFFu) << 16), dr, dhi);
        const int ls_r  = static_cast<int>(((hdr.y >> (4 * k32)) & 0xFu) | (((sh_r >> (2 * k32)) & 3u) << 4)) - 32;
        const int ls_hi = static_cast<int>(((hdr.w >> (4 * k32)) & 0xFu) | (((sh_hi >> (2 * k32)) & 3u) << 4)) - 32;
        res.s0_r  = dr * static_cast<float>(ls_r);
        res.s0_hi = dhi * static_cast<float>(ls_hi);
    } else if constexpr (KIND == IQ_KIND_IQ2_XXS) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint4 aux = reinterpret_cast<const uint4*>(slab + 32)[k32 * 8 + r];
        const int l0 = c >> 1;
        const int l1 = 2 + (c >> 1);
        [[maybe_unused]] const int half_sh = (c & 1) * 32;

        const uint32_t g0r  = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xxs_grid, (aux.x >> (8 * l0)) & 0xFFu, c & 1);
        const uint32_t s0r  = ksigns_field_to_mask32((aux.y >> (7 * l0)) & 127u, c & 1);
        const uint32_t g1r  = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xxs_grid, (aux.x >> (8 * l1)) & 0xFFu, c & 1);
        const uint32_t s1r  = ksigns_field_to_mask32((aux.y >> (7 * l1)) & 127u, c & 1);
        res.a0 = apply_sign_mask(g0r, s0r);
        res.a2 = apply_sign_mask(g1r, s1r);

        const uint32_t g0hi = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xxs_grid, (aux.z >> (8 * l0)) & 0xFFu, c & 1);
        const uint32_t s0hi = ksigns_field_to_mask32((aux.w >> (7 * l0)) & 127u, c & 1);
        const uint32_t g1hi = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xxs_grid, (aux.z >> (8 * l1)) & 0xFFu, c & 1);
        const uint32_t s1hi = ksigns_field_to_mask32((aux.w >> (7 * l1)) & 127u, c & 1);
        res.a1 = apply_sign_mask(g0hi, s0hi);
        res.a3 = apply_sign_mask(g1hi, s1hi);

        res.s0_r  = dr * (0.5f + static_cast<float>(aux.y >> 28)) * 0.25f;
        res.s0_hi = dhi * (0.5f + static_cast<float>(aux.w >> 28)) * 0.25f;
    } else if constexpr (KIND == IQ_KIND_IQ3_XXS) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint2 aux = reinterpret_cast<const uint2*>(slab + 32)[k32 * 8 + r];
        const uint4 qs  = reinterpret_cast<const uint4*>(slab + 544)[k32 * 8 + r];

        const int sh = c * 8;
        const int l0 = c >> 1;
        const int l1 = 2 + (c >> 1);

        const uint32_t g0r  = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3xxs_grid, (qs.x >> sh) & 0xFFu);
        const uint32_t g1r  = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3xxs_grid, (qs.y >> sh) & 0xFFu);
        const uint32_t m0r  = ksigns_field_to_mask32((aux.x >> (7 * l0)) & 127u, c & 1);
        const uint32_t m1r  = ksigns_field_to_mask32((aux.x >> (7 * l1)) & 127u, c & 1);
        res.a0 = apply_sign_mask(g0r, m0r);
        res.a2 = apply_sign_mask(g1r, m1r);

        const uint32_t g0hi = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3xxs_grid, (qs.z >> sh) & 0xFFu);
        const uint32_t g1hi = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3xxs_grid, (qs.w >> sh) & 0xFFu);
        const uint32_t m0hi = ksigns_field_to_mask32((aux.y >> (7 * l0)) & 127u, c & 1);
        const uint32_t m1hi = ksigns_field_to_mask32((aux.y >> (7 * l1)) & 127u, c & 1);
        res.a1 = apply_sign_mask(g0hi, m0hi);
        res.a3 = apply_sign_mask(g1hi, m1hi);

        res.s0_r  = dr * (0.5f + static_cast<float>(aux.x >> 28)) * 0.5f;
        res.s0_hi = dhi * (0.5f + static_cast<float>(aux.y >> 28)) * 0.5f;
    } else if constexpr (KIND == IQ_KIND_IQ3_S) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint2 sc    = reinterpret_cast<const uint2*>(slab + 32)[r];
        const uint32_t qh = reinterpret_cast<const uint32_t*>(slab + 96)[(k32 >> 1) * 8 + r];
        const uint4 qs    = reinterpret_cast<const uint4*>(slab + 224)[k32 * 8 + r];
        const uint2 sg    = reinterpret_cast<const uint2*>(slab + 1248)[k32 * 8 + r];

        const uint32_t qhr  = (qh >> ((k32 & 1) * 8)) & 0xFFu;
        const uint32_t qhhi = (qh >> (16 + (k32 & 1) * 8)) & 0xFFu;
        const int sh = c * 8;

        const uint32_t g0r  = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3s_grid, ((qs.x >> sh) & 0xFFu) | (((qhr >> c) & 1u) << 8));
        const uint32_t g1r  = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3s_grid, ((qs.y >> sh) & 0xFFu) | (((qhr >> (4 + c)) & 1u) << 8));
        const uint32_t m0r  = sign4_to_mask32((sg.x >> (c * 4)) & 0xFu);
        const uint32_t m1r  = sign4_to_mask32((sg.x >> (16 + c * 4)) & 0xFu);
        res.a0 = apply_sign_mask(g0r, m0r);
        res.a2 = apply_sign_mask(g1r, m1r);

        const uint32_t g0hi = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3s_grid, ((qs.z >> sh) & 0xFFu) | (((qhhi >> c) & 1u) << 8));
        const uint32_t g1hi = iq_grid_ld32<SHARED_GRID>(smem32, c_iq3s_grid, ((qs.w >> sh) & 0xFFu) | (((qhhi >> (4 + c)) & 1u) << 8));
        const uint32_t m0hi = sign4_to_mask32((sg.y >> (c * 4)) & 0xFu);
        const uint32_t m1hi = sign4_to_mask32((sg.y >> (16 + c * 4)) & 0xFu);
        res.a1 = apply_sign_mask(g0hi, m0hi);
        res.a3 = apply_sign_mask(g1hi, m1hi);

        const uint32_t sb_r  = (sc.x >> ((k32 >> 1) * 8)) & 0xFFu;
        const uint32_t sb_hi = (sc.y >> ((k32 >> 1) * 8)) & 0xFFu;
        const int sn_r  = (k32 & 1) ? (sb_r >> 4) : (sb_r & 0xFu);
        const int sn_hi = (k32 & 1) ? (sb_hi >> 4) : (sb_hi & 0xFu);
        res.s0_r  = dr * static_cast<float>(1 + 2 * sn_r);
        res.s0_hi = dhi * static_cast<float>(1 + 2 * sn_hi);
    } else if constexpr (KIND == IQ_KIND_IQ1_S) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint2 qs     = reinterpret_cast<const uint2*>(slab + 32)[k32 * 8 + r];
        const uint32_t qhp = reinterpret_cast<const uint32_t*>(slab + 544)[k32 * 8 + r];
        const uint32_t qhr  = qhp & 0xFFFFu;
        const uint32_t qhhi = qhp >> 16;

        const int l0 = c >> 1;
        const int l1 = 2 + (c >> 1);
        [[maybe_unused]] const int half_sh = (c & 1) * 32;

        const uint32_t i0r  = ((qs.x >> (8 * l0)) & 0xFFu) | (((qhr >> (3 * l0)) & 7u) << 8);
        const uint32_t i1r  = ((qs.x >> (8 * l1)) & 0xFFu) | (((qhr >> (3 * l1)) & 7u) << 8);
        const uint32_t i0hi = ((qs.y >> (8 * l0)) & 0xFFu) | (((qhhi >> (3 * l0)) & 7u) << 8);
        const uint32_t i1hi = ((qs.y >> (8 * l1)) & 0xFFu) | (((qhhi >> (3 * l1)) & 7u) << 8);

        res.a0 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i0r, c & 1);
        res.a2 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i1r, c & 1);
        res.a1 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i0hi, c & 1);
        res.a3 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i1hi, c & 1);

        res.s0_r  = dr * static_cast<float>(2 * ((qhr >> 12) & 7u) + 1);
        res.s0_hi = dhi * static_cast<float>(2 * ((qhhi >> 12) & 7u) + 1);
        res.m0_r  = (qhr & 0x8000u) ? -0.125f : 0.125f;
        res.m0_hi = (qhhi & 0x8000u) ? -0.125f : 0.125f;
    } else if constexpr (KIND == IQ_KIND_Q2K) {
        const uint2 dm = reinterpret_cast<const uint2*>(slab)[r];
        float dr, dmr, dhi, dmhi;
        half2_to_floats(dm.x, dr, dmr);
        half2_to_floats(dm.y, dhi, dmhi);
        const uint32_t sc_pack = reinterpret_cast<const uint32_t*>(slab + 64)[k32 * 8 + r];
        const uint4 qs         = reinterpret_cast<const uint4*>(slab + 320)[k32 * 8 + r];

        const int sh = c * 8;
        res.a0 = u2_expand_byte((qs.x >> sh) & 0xFFu);
        res.a2 = u2_expand_byte((qs.y >> sh) & 0xFFu);
        res.a1 = u2_expand_byte((qs.z >> sh) & 0xFFu);
        res.a3 = u2_expand_byte((qs.w >> sh) & 0xFFu);

        res.s0_r  = dr   * static_cast<float>(sc_pack & 0xFu);
        res.m0_r  = -dmr * static_cast<float>((sc_pack >> 4) & 0xFu);
        res.s1_r  = dr   * static_cast<float>((sc_pack >> 8) & 0xFu);
        res.m1_r  = -dmr * static_cast<float>((sc_pack >> 12) & 0xFu);

        res.s0_hi = dhi   * static_cast<float>((sc_pack >> 16) & 0xFu);
        res.m0_hi = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
        res.s1_hi = dhi   * static_cast<float>((sc_pack >> 24) & 0xFu);
        res.m1_hi = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
    } else if constexpr (KIND == IQ_KIND_Q3K) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);

        const int w_idx  = (k32 & 2) ? 1 : 0;
        const int shift4 = (k32 >= 4) ? 4 : 0;
        const int shift2 = (k32 >> 1) * 2;
        const uint32_t* sc_ptr = reinterpret_cast<const uint32_t*>(slab + 32);

        const uint32_t wx_r  = sc_ptr[w_idx * 8 + r];
        const uint32_t w2_r  = sc_ptr[2 * 8 + r];
        const uint32_t aux_r = ((wx_r >> shift4) & 0x0F0F0F0Fu) | (((w2_r >> shift2) & 0x03030303u) << 4);

        const uint32_t wx_hi  = sc_ptr[(3 + w_idx) * 8 + r];
        const uint32_t w2_hi  = sc_ptr[(3 + 2) * 8 + r];
        const uint32_t aux_hi = ((wx_hi >> shift4) & 0x0F0F0F0Fu) | (((w2_hi >> shift2) & 0x03030303u) << 4);

        const int bsh = (k32 & 1) * 16;
        res.s0_r  = dr  * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_r >> bsh) & 0xFFu)) - 32);
        res.s1_r  = dr  * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_r >> (bsh + 8)) & 0xFFu)) - 32);
        res.s0_hi = dhi * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_hi >> bsh) & 0xFFu)) - 32);
        res.s1_hi = dhi * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_hi >> (bsh + 8)) & 0xFFu)) - 32);

        const uint2 hm = reinterpret_cast<const uint2*>(slab + 224)[k32 * 8 + r];
        const uint4 qs = reinterpret_cast<const uint4*>(slab + 736)[k32 * 8 + r];
        const int sh = c * 8;
        res.a0 = u2_expand_byte((qs.x >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.x >> (c * 4)) & 0xFu);
        res.a2 = u2_expand_byte((qs.y >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.x >> (16 + c * 4)) & 0xFu);
        res.a1 = u2_expand_byte((qs.z >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.y >> (c * 4)) & 0xFu);
        res.a3 = u2_expand_byte((qs.w >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.y >> (16 + c * 4)) & 0xFu);
    } else if constexpr (KIND == IQ_KIND_IQ2_XS) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint16_t scp = reinterpret_cast<const uint16_t*>(slab + 32)[k32 * 8 + r];
        const uint32_t scr  = scp & 0xFFu;
        const uint32_t schi = scp >> 8;
        res.s0_r  = dr  * (0.5f + static_cast<float>(scr & 0xFu)) * 0.25f;
        res.s1_r  = dr  * (0.5f + static_cast<float>(scr >> 4)) * 0.25f;
        res.s0_hi = dhi * (0.5f + static_cast<float>(schi & 0xFu)) * 0.25f;
        res.s1_hi = dhi * (0.5f + static_cast<float>(schi >> 4)) * 0.25f;

        const uint4 qs = reinterpret_cast<const uint4*>(slab + 160)[k32 * 8 + r];
        const int qsh = (c >> 1) * 16;
        [[maybe_unused]] const int half_sh = (c & 1) * 32;

        const uint32_t q0r  = (qs.x >> qsh) & 0xFFFFu;
        const uint32_t q1r  = (qs.y >> qsh) & 0xFFFFu;
        const uint32_t q0hi = (qs.z >> qsh) & 0xFFFFu;
        const uint32_t q1hi = (qs.w >> qsh) & 0xFFFFu;

        res.a0 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xs_grid, q0r & 511u, c & 1),
                                 ksigns_field_to_mask32(q0r >> 9, c & 1));
        res.a2 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xs_grid, q1r & 511u, c & 1),
                                 ksigns_field_to_mask32(q1r >> 9, c & 1));
        res.a1 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xs_grid, q0hi & 511u, c & 1),
                                 ksigns_field_to_mask32(q0hi >> 9, c & 1));
        res.a3 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2xs_grid, q1hi & 511u, c & 1),
                                 ksigns_field_to_mask32(q1hi >> 9, c & 1));
    } else if constexpr (KIND == IQ_KIND_IQ2_S) {
        const uint32_t d_pair = reinterpret_cast<const uint32_t*>(slab)[r];
        float dr, dhi;
        half2_to_floats(d_pair, dr, dhi);
        const uint32_t hs   = reinterpret_cast<const uint32_t*>(slab + 32)[k32 * 8 + r];
        const uint32_t qhr  = hs & 0xFFu;
        const uint32_t scr  = (hs >> 8) & 0xFFu;
        const uint32_t qhhi = (hs >> 16) & 0xFFu;
        const uint32_t schi = hs >> 24;

        res.s0_r  = dr  * (0.5f + static_cast<float>(scr & 0xFu)) * 0.25f;
        res.s1_r  = dr  * (0.5f + static_cast<float>(scr >> 4)) * 0.25f;
        res.s0_hi = dhi * (0.5f + static_cast<float>(schi & 0xFu)) * 0.25f;
        res.s1_hi = dhi * (0.5f + static_cast<float>(schi >> 4)) * 0.25f;

        const uint4 qs_sg = reinterpret_cast<const uint4*>(slab + 288)[k32 * 8 + r];
        const int l0 = c >> 1;
        const int l1 = 2 + (c >> 1);
        [[maybe_unused]] const int half_sh = (c & 1) * 32;
        const int sg_sh0  = 8 * l0 + (c & 1) * 4;
        const int sg_sh1  = 8 * l1 + (c & 1) * 4;

        const uint32_t i0r  = ((qs_sg.x >> (8 * l0)) & 0xFFu) | (((qhr >> (2 * l0)) & 3u) << 8);
        const uint32_t i1r  = ((qs_sg.x >> (8 * l1)) & 0xFFu) | (((qhr >> (2 * l1)) & 3u) << 8);
        const uint32_t i0hi = ((qs_sg.z >> (8 * l0)) & 0xFFu) | (((qhhi >> (2 * l0)) & 3u) << 8);
        const uint32_t i1hi = ((qs_sg.z >> (8 * l1)) & 0xFFu) | (((qhhi >> (2 * l1)) & 3u) << 8);

        res.a0 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2s_grid, i0r, c & 1),
                                 sign4_to_mask32((qs_sg.y >> sg_sh0) & 0xFu));
        res.a2 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2s_grid, i1r, c & 1),
                                 sign4_to_mask32((qs_sg.y >> sg_sh1) & 0xFu));
        res.a1 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2s_grid, i0hi, c & 1),
                                 sign4_to_mask32((qs_sg.w >> sg_sh0) & 0xFu));
        res.a3 = apply_sign_mask(iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq2s_grid, i1hi, c & 1),
                                 sign4_to_mask32((qs_sg.w >> sg_sh1) & 0xFu));
    } else if constexpr (KIND == IQ_KIND_IQ1_M) {
        const uint4 sc_u4 = reinterpret_cast<const uint4*>(slab)[r];
        auto unpack_iq1m_scales = [&](uint32_t lo32, uint32_t hi32, float& s0, float& s1) {
            const uint32_t sc0 = lo32 & 0xFFFFu;
            const uint32_t sc1 = lo32 >> 16;
            const uint32_t sc2 = hi32 & 0xFFFFu;
            const uint32_t sc3 = hi32 >> 16;
            const uint16_t d_bits = static_cast<uint16_t>(
                (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u)
            );
            const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int wi = k32 >> 1;
            const uint32_t scw = (wi == 0) ? sc0 : (wi == 1) ? sc1 : (wi == 2) ? sc2 : sc3;
            const int bsh = (k32 & 1) * 6;
            s0 = d * static_cast<float>(2 * ((scw >> bsh) & 7u) + 1);
            s1 = d * static_cast<float>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
        };
        unpack_iq1m_scales(sc_u4.x, sc_u4.y, res.s0_r, res.s1_r);
        unpack_iq1m_scales(sc_u4.z, sc_u4.w, res.s0_hi, res.s1_hi);

        const uint2 qs     = reinterpret_cast<const uint2*>(slab + 128)[k32 * 8 + r];
        const uint32_t qhp = reinterpret_cast<const uint32_t*>(slab + 640)[k32 * 8 + r];
        const uint32_t qhr  = qhp & 0xFFFFu;
        const uint32_t qhhi = qhp >> 16;

        const uint32_t qh0r  = qhr & 0xFFu,  qh1r  = qhr >> 8;
        const uint32_t qh0hi = qhhi & 0xFFu, qh1hi = qhhi >> 8;

        res.dlt0_r  = (qh0r & 0x08u)  ? -0.125f : 0.125f;
        res.dlt1_r  = (qh0r & 0x80u)  ? -0.125f : 0.125f;
        res.dlt2_r  = (qh1r & 0x08u)  ? -0.125f : 0.125f;
        res.dlt3_r  = (qh1r & 0x80u)  ? -0.125f : 0.125f;
        res.dlt0_hi = (qh0hi & 0x08u) ? -0.125f : 0.125f;
        res.dlt1_hi = (qh0hi & 0x80u) ? -0.125f : 0.125f;
        res.dlt2_hi = (qh1hi & 0x08u) ? -0.125f : 0.125f;
        res.dlt3_hi = (qh1hi & 0x80u) ? -0.125f : 0.125f;

        [[maybe_unused]] const int half_sh = (c & 1) * 32;
        const int c_hi = (c >> 1);
        const uint32_t i0r  = ((qs.x >> (8 * c_hi)) & 0xFFu) | (((qh0r << (8 - 4 * c_hi))) & 0x700u);
        const uint32_t i1r  = ((qs.x >> (16 + 8 * c_hi)) & 0xFFu) | (((qh1r << (8 - 4 * c_hi))) & 0x700u);
        const uint32_t i0hi = ((qs.y >> (8 * c_hi)) & 0xFFu) | (((qh0hi << (8 - 4 * c_hi))) & 0x700u);
        const uint32_t i1hi = ((qs.y >> (16 + 8 * c_hi)) & 0xFFu) | (((qh1hi << (8 - 4 * c_hi))) & 0x700u);

        res.a0 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i0r, c & 1);
        res.a2 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i1r, c & 1);
        res.a1 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i0hi, c & 1);
        res.a3 = iq_grid_ld_half32<SHARED_GRID>(smem64, c_iq1s_grid, i1hi, c & 1);
    }
    return res;
}

template <int KIND>
static __device__ __forceinline__ void mma_accum_k32(
    const IqDecodedK32<KIND>& dec,
    uint32_t b0, uint32_t b1,
    float sx0, float sx1,
    short4 xs0, short4 xs1,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                  KIND == IQ_KIND_IQ1_M) {
        int32_t d0, d1, d2, d3, e0, e1, e2, e3;
        mma_m16n8k32_s8(d0, d1, d2, d3, dec.a0, dec.a1, 0u, 0u, b0, b1);
        mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, dec.a2, dec.a3, b0, b1);

        if constexpr (KIND == IQ_KIND_Q2K) {
            const float sum0_a = static_cast<float>(static_cast<int>(xs0.x) + static_cast<int>(xs0.y));
            const float sum1_a = static_cast<float>(static_cast<int>(xs0.z) + static_cast<int>(xs0.w));
            const float sum0_b = static_cast<float>(static_cast<int>(xs1.x) + static_cast<int>(xs1.y));
            const float sum1_b = static_cast<float>(static_cast<int>(xs1.z) + static_cast<int>(xs1.w));
            acc0 += sx0 * (dec.s0_r  * static_cast<float>(d0) + dec.m0_r  * sum0_a + dec.s1_r  * static_cast<float>(e0) + dec.m1_r  * sum1_a);
            acc1 += sx1 * (dec.s0_r  * static_cast<float>(d1) + dec.m0_r  * sum0_b + dec.s1_r  * static_cast<float>(e1) + dec.m1_r  * sum1_b);
            acc2 += sx0 * (dec.s0_hi * static_cast<float>(d2) + dec.m0_hi * sum0_a + dec.s1_hi * static_cast<float>(e2) + dec.m1_hi * sum1_a);
            acc3 += sx1 * (dec.s0_hi * static_cast<float>(d3) + dec.m0_hi * sum0_b + dec.s1_hi * static_cast<float>(e3) + dec.m1_hi * sum1_b);
        } else if constexpr (KIND == IQ_KIND_IQ1_M) {
            const float da0 = dec.dlt0_r  * static_cast<float>(xs0.x) + dec.dlt1_r  * static_cast<float>(xs0.y);
            const float da1 = dec.dlt2_r  * static_cast<float>(xs0.z) + dec.dlt3_r  * static_cast<float>(xs0.w);
            const float db0 = dec.dlt0_r  * static_cast<float>(xs1.x) + dec.dlt1_r  * static_cast<float>(xs1.y);
            const float db1 = dec.dlt2_r  * static_cast<float>(xs1.z) + dec.dlt3_r  * static_cast<float>(xs1.w);
            const float dc0 = dec.dlt0_hi * static_cast<float>(xs0.x) + dec.dlt1_hi * static_cast<float>(xs0.y);
            const float dc1 = dec.dlt2_hi * static_cast<float>(xs0.z) + dec.dlt3_hi * static_cast<float>(xs0.w);
            const float dd0 = dec.dlt0_hi * static_cast<float>(xs1.x) + dec.dlt1_hi * static_cast<float>(xs1.y);
            const float dd1 = dec.dlt2_hi * static_cast<float>(xs1.z) + dec.dlt3_hi * static_cast<float>(xs1.w);
            acc0 += sx0 * (dec.s0_r  * (static_cast<float>(d0) + da0) + dec.s1_r  * (static_cast<float>(e0) + da1));
            acc1 += sx1 * (dec.s0_r  * (static_cast<float>(d1) + db0) + dec.s1_r  * (static_cast<float>(e1) + db1));
            acc2 += sx0 * (dec.s0_hi * (static_cast<float>(d2) + dc0) + dec.s1_hi * (static_cast<float>(e2) + dc1));
            acc3 += sx1 * (dec.s0_hi * (static_cast<float>(d3) + dd0) + dec.s1_hi * (static_cast<float>(e3) + dd1));
        } else {
            acc0 += sx0 * (dec.s0_r  * static_cast<float>(d0) + dec.s1_r  * static_cast<float>(e0));
            acc1 += sx1 * (dec.s0_r  * static_cast<float>(d1) + dec.s1_r  * static_cast<float>(e1));
            acc2 += sx0 * (dec.s0_hi * static_cast<float>(d2) + dec.s1_hi * static_cast<float>(e2));
            acc3 += sx1 * (dec.s0_hi * static_cast<float>(d3) + dec.s1_hi * static_cast<float>(e3));
        }
    } else {
        int32_t d0, d1, d2, d3;
        mma_m16n8k32_s8(d0, d1, d2, d3, dec.a0, dec.a1, dec.a2, dec.a3, b0, b1);

        if constexpr (KIND == IQ_KIND_Q4K) {
            const float sum32_a = static_cast<float>(static_cast<int>(xs0.x) + static_cast<int>(xs0.y) +
                                                     static_cast<int>(xs0.z) + static_cast<int>(xs0.w));
            const float sum32_b = static_cast<float>(static_cast<int>(xs1.x) + static_cast<int>(xs1.y) +
                                                     static_cast<int>(xs1.z) + static_cast<int>(xs1.w));
            acc0 += sx0 * (dec.s0_r  * static_cast<float>(d0) + dec.m0_r  * sum32_a);
            acc1 += sx1 * (dec.s0_r  * static_cast<float>(d1) + dec.m0_r  * sum32_b);
            acc2 += sx0 * (dec.s0_hi * static_cast<float>(d2) + dec.m0_hi * sum32_a);
            acc3 += sx1 * (dec.s0_hi * static_cast<float>(d3) + dec.m0_hi * sum32_b);
        } else if constexpr (KIND == IQ_KIND_IQ1_S) {
            const float sum32_a = static_cast<float>(static_cast<int>(xs0.x) + static_cast<int>(xs0.y) +
                                                     static_cast<int>(xs0.z) + static_cast<int>(xs0.w));
            const float sum32_b = static_cast<float>(static_cast<int>(xs1.x) + static_cast<int>(xs1.y) +
                                                     static_cast<int>(xs1.z) + static_cast<int>(xs1.w));
            acc0 += sx0 * dec.s0_r  * (static_cast<float>(d0) + dec.m0_r  * sum32_a);
            acc1 += sx1 * dec.s0_r  * (static_cast<float>(d1) + dec.m0_r  * sum32_b);
            acc2 += sx0 * dec.s0_hi * (static_cast<float>(d2) + dec.m0_hi * sum32_a);
            acc3 += sx1 * dec.s0_hi * (static_cast<float>(d3) + dec.m0_hi * sum32_b);
        } else {
            acc0 += sx0 * dec.s0_r  * static_cast<float>(d0);
            acc1 += sx1 * dec.s0_r  * static_cast<float>(d1);
            acc2 += sx0 * dec.s0_hi * static_cast<float>(d2);
            acc3 += sx1 * dec.s0_hi * static_cast<float>(d3);
        }
    }
}
