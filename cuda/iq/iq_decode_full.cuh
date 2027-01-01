// iq_decode_full.cuh - Coalesced r=(lane&7) 1-thread-per-k32 decoders (row r and r+8).
// Eliminates 4x redundant header/qs loads and all intra-loop shuffles on [k32*8 + r] slabs.
#pragma once
#include "iq_decode.cuh"

__host__ __device__ constexpr uint32_t iq_tbl_bytes_of(int kind) {
    return (kind == IQ_KIND_IQ3_XXS) ? 1024 :
           (kind == IQ_KIND_IQ3_S)   ? 2048 :
           (kind == IQ_KIND_IQ2_S)   ? 8192 :
           (kind == IQ_KIND_IQ2_XS)  ? 4096 :
           (kind == IQ_KIND_IQ2_XXS) ? 2048 : 0;
}

__host__ __device__ constexpr bool iq_use_smem_tbl_full(int kind) {
    // IQ2_XS and IQ2_XXS hit 672-680 GB/s via L1 __ldg vs 427-469 GB/s via 64-bit LDS bank conflicts.
    return (kind == IQ_KIND_IQ3_S || kind == IQ_KIND_IQ3_XXS || kind == IQ_KIND_IQ2_S);
}

template <int KIND>
static __device__ __forceinline__ void iq_load_sgrid(uint8_t* s_grid, int tid, int block_threads) {
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    if constexpr (TBL_BYTES > 0) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += block_threads) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }
}

template <int KIND, bool USE_SMEM_TBL>
static __device__ __forceinline__ void decode_full_k32(
    const uint8_t* __restrict__ slab, int k32, int r,
    const uint32_t* __restrict__ smem32, const uint64_t* __restrict__ smem64,
    uint32_t wr[8], uint32_t wh[8],
    float& s0_r, float& s1_r, float& s0_h, float& s1_h,
    float& m0_r, float& m1_r, float& m0_h, float& m1_h,
    float dlt_r[4], float dlt_h[4]
) {
    [[maybe_unused]] float dr = 0.0f, dhi = 0.0f;
    if constexpr (KIND == IQ_KIND_Q2_0) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab + 1024) + (k32 >> 1) * 8 + r), s0_r, s0_h);
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab) + k32 * 8 + r);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sh = c * 8;
            wr[c]     = q2_expand_byte((qs.x >> sh) & 0xFFu);
            wr[c + 4] = q2_expand_byte((qs.y >> sh) & 0xFFu);
            wh[c]     = q2_expand_byte((qs.z >> sh) & 0xFFu);
            wh[c + 4] = q2_expand_byte((qs.w >> sh) & 0xFFu);
        }
    } else if constexpr (KIND == IQ_KIND_IQ3_S) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint2 sc = __ldg(reinterpret_cast<const uint2*>(slab + 32) + r);
        const int k4 = k32 >> 1, sub = k32 & 1;
        const uint8_t* blk = slab + 96 + k4 * 416;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int lane = r * 4 + c;
            const uint32_t lows = __ldg(reinterpret_cast<const uint32_t*>(blk + lane * 8 + sub * 4));
            const uint32_t s16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 256 + lane * 4 + sub * 2));
            const uint32_t hb = __ldg(blk + 384 + lane);
            const uint32_t h4 = sub ? (hb >> 4) : (hb & 0xFu);
            const uint32_t i0 = (lows & 0xFFu) | ((h4 & 1u) << 8);
            const uint32_t i2 = ((lows >> 8) & 0xFFu) | (((h4 >> 1) & 1u) << 8);
            const uint32_t i1 = ((lows >> 16) & 0xFFu) | (((h4 >> 2) & 1u) << 8);
            const uint32_t i3 = (lows >> 24) | (((h4 >> 3) & 1u) << 8);
            wr[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, i0), s16 & 0xFu);
            wr[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, i2), (s16 >> 4) & 0xFu);
            wh[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, i1), (s16 >> 8) & 0xFu);
            wh[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, i3), s16 >> 12);
        }
        const uint32_t sb_r  = (sc.x >> ((k32 >> 1) * 8)) & 0xFFu;
        const uint32_t sb_hi = (sc.y >> ((k32 >> 1) * 8)) & 0xFFu;
        s0_r = dr  * static_cast<float>(1 + 2 * ((k32 & 1) ? (sb_r >> 4) : (sb_r & 0xFu)));
        s0_h = dhi * static_cast<float>(1 + 2 * ((k32 & 1) ? (sb_hi >> 4) : (sb_hi & 0xFu)));
    } else if constexpr (KIND == IQ_KIND_IQ3_XXS) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const int k4 = k32 >> 1, sub = k32 & 1;
        const uint8_t* blk = slab + 32 + k4 * 400;
        const uint32_t ub = __ldg(blk + 384 + r * 2 + sub);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int lane = r * 4 + c;
            const uint32_t idxs = __ldg(reinterpret_cast<const uint32_t*>(blk + lane * 8 + sub * 4));
            const uint32_t s16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 256 + lane * 4 + sub * 2));
            wr[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, idxs & 0xFFu), s16 & 0xFu);
            wr[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (idxs >> 8) & 0xFFu), (s16 >> 4) & 0xFu);
            wh[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (idxs >> 16) & 0xFFu), (s16 >> 8) & 0xFu);
            wh[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, idxs >> 24), s16 >> 12);
        }
        s0_r = dr  * (0.5f + static_cast<float>(ub & 0xFu)) * 0.5f;
        s0_h = dhi * (0.5f + static_cast<float>(ub >> 4)) * 0.5f;
    } else if constexpr (KIND == IQ_KIND_IQ2_S) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const int k4 = k32 >> 1, sub = k32 & 1;
        const uint8_t* blk = slab + 32 + k4 * 320;
        const uint32_t hdr = __ldg(reinterpret_cast<const uint32_t*>(blk + 256 + sub * 32 + r * 4));
        const uint32_t scr = (hdr >> 16) & 0xFFu, schi = hdr >> 24;
        s0_r = dr  * (0.5f + static_cast<float>(scr & 0xFu)) * 0.25f;
        s1_r = dr  * (0.5f + static_cast<float>(scr >> 4)) * 0.25f;
        s0_h = dhi * (0.5f + static_cast<float>(schi & 0xFu)) * 0.25f;
        s1_h = dhi * (0.5f + static_cast<float>(schi >> 4)) * 0.25f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t qh = (hdr >> (8 * g)) & 0xFFu;
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(blk + sub * 64 + (r * 2 + g) * 4));
            const uint32_t i0r  = (w & 0xFFu) | ((qh & 3u) << 8);
            const uint32_t i1r  = ((w >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
            const uint32_t i0hi = ((w >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
            const uint32_t i1hi = (w >> 24) | ((qh >> 6) << 8);
            const uint64_t g0r  = USE_SMEM_TBL ? iq_lds_u64(smem64 + i0r)  : iq_ldg_u64(c_iq2s_grid + i0r);
            const uint64_t g1r  = USE_SMEM_TBL ? iq_lds_u64(smem64 + i1r)  : iq_ldg_u64(c_iq2s_grid + i1r);
            const uint64_t g0hi = USE_SMEM_TBL ? iq_lds_u64(smem64 + i0hi) : iq_ldg_u64(c_iq2s_grid + i0hi);
            const uint64_t g1hi = USE_SMEM_TBL ? iq_lds_u64(smem64 + i1hi) : iq_ldg_u64(c_iq2s_grid + i1hi);
            const int lane0 = r * 4 + 2 * g;
            const uint32_t s0 = __ldg(reinterpret_cast<const uint16_t*>(blk + 128 + sub * 64 + lane0 * 2));
            const uint32_t s1 = __ldg(reinterpret_cast<const uint16_t*>(blk + 128 + sub * 64 + (lane0 + 1) * 2));
            wr[g*2+0] = apply_sign4(static_cast<uint32_t>(g0r),       s0 & 0xFu);
            wr[g*2+1] = apply_sign4(static_cast<uint32_t>(g0r >> 32), s1 & 0xFu);
            wr[g*2+4] = apply_sign4(static_cast<uint32_t>(g1r),       (s0 >> 4) & 0xFu);
            wr[g*2+5] = apply_sign4(static_cast<uint32_t>(g1r >> 32), (s1 >> 4) & 0xFu);
            wh[g*2+0] = apply_sign4(static_cast<uint32_t>(g0hi),       (s0 >> 8) & 0xFu);
            wh[g*2+1] = apply_sign4(static_cast<uint32_t>(g0hi >> 32), (s1 >> 8) & 0xFu);
            wh[g*2+4] = apply_sign4(static_cast<uint32_t>(g1hi),       s0 >> 12);
            wh[g*2+5] = apply_sign4(static_cast<uint32_t>(g1hi >> 32), s1 >> 12);
        }
    } else if constexpr (KIND == IQ_KIND_IQ2_XS) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint16_t scp = __ldg(reinterpret_cast<const uint16_t*>(slab + 32) + k32 * 8 + r);
        s0_r = dr  * (0.5f + static_cast<float>(scp & 0xFu)) * 0.25f;
        s1_r = dr  * (0.5f + static_cast<float>((scp >> 4) & 0xFu)) * 0.25f;
        s0_h = dhi * (0.5f + static_cast<float>((scp >> 8) & 0xFu)) * 0.25f;
        s1_h = dhi * (0.5f + static_cast<float>(scp >> 12)) * 0.25f;
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 160) + k32 * 8 + r);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t q0r  = (qs.x>>(16*l))&0xFFFFu, q1r  = (qs.y>>(16*l))&0xFFFFu;
            const uint32_t q0hi = (qs.z>>(16*l))&0xFFFFu, q1hi = (qs.w>>(16*l))&0xFFFFu;
            const uint64_t g0r  = iq_ldg_u64(c_iq2xs_grid + (q0r&511u));
            const uint64_t g1r  = iq_ldg_u64(c_iq2xs_grid + (q1r&511u));
            const uint64_t g0hi = iq_ldg_u64(c_iq2xs_grid + (q0hi&511u));
            const uint64_t g1hi = iq_ldg_u64(c_iq2xs_grid + (q1hi&511u));
            const uint32_t sr0 = (q0r>>9)^((static_cast<uint32_t>(__popc(q0r>>9))&1u)<<7);
            const uint32_t sr1 = (q1r>>9)^((static_cast<uint32_t>(__popc(q1r>>9))&1u)<<7);
            const uint32_t sh0 = (q0hi>>9)^((static_cast<uint32_t>(__popc(q0hi>>9))&1u)<<7);
            const uint32_t sh1 = (q1hi>>9)^((static_cast<uint32_t>(__popc(q1hi>>9))&1u)<<7);
            wr[l*2+0] = apply_sign4(static_cast<uint32_t>(g0r), sr0&0xFu);
            wr[l*2+1] = apply_sign4(static_cast<uint32_t>(g0r>>32), (sr0>>4)&0xFu);
            wr[l*2+4] = apply_sign4(static_cast<uint32_t>(g1r), sr1&0xFu);
            wr[l*2+5] = apply_sign4(static_cast<uint32_t>(g1r>>32), (sr1>>4)&0xFu);
            wh[l*2+0] = apply_sign4(static_cast<uint32_t>(g0hi), sh0&0xFu);
            wh[l*2+1] = apply_sign4(static_cast<uint32_t>(g0hi>>32), (sh0>>4)&0xFu);
            wh[l*2+4] = apply_sign4(static_cast<uint32_t>(g1hi), sh1&0xFu);
            wh[l*2+5] = apply_sign4(static_cast<uint32_t>(g1hi>>32), (sh1>>4)&0xFu);
        }
    } else if constexpr (KIND == IQ_KIND_IQ2_XXS) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint4 aux = __ldg(reinterpret_cast<const uint4*>(slab + 32) + k32 * 8 + r);
        s0_r = dr  * (0.5f + static_cast<float>(aux.y >> 28)) * 0.25f;
        s0_h = dhi * (0.5f + static_cast<float>(aux.w >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint64_t g0r  = iq_ldg_u64(c_iq2xxs_grid + ((aux.x>>(8*l))&0xFFu));
            const uint64_t g1r  = iq_ldg_u64(c_iq2xxs_grid + ((aux.x>>(8*(l+2)))&0xFFu));
            const uint64_t g0hi = iq_ldg_u64(c_iq2xxs_grid + ((aux.z>>(8*l))&0xFFu));
            const uint64_t g1hi = iq_ldg_u64(c_iq2xxs_grid + ((aux.z>>(8*(l+2)))&0xFFu));
            const uint32_t fr0 = (aux.y>>(7*l))&127u, fr1 = (aux.y>>(7*(l+2)))&127u;
            const uint32_t fh0 = (aux.w>>(7*l))&127u, fh1 = (aux.w>>(7*(l+2)))&127u;
            const uint32_t sr0 = fr0^((static_cast<uint32_t>(__popc(fr0))&1u)<<7);
            const uint32_t sr1 = fr1^((static_cast<uint32_t>(__popc(fr1))&1u)<<7);
            const uint32_t sh0 = fh0^((static_cast<uint32_t>(__popc(fh0))&1u)<<7);
            const uint32_t sh1 = fh1^((static_cast<uint32_t>(__popc(fh1))&1u)<<7);
            wr[l*2+0] = apply_sign4(static_cast<uint32_t>(g0r), sr0&0xFu);
            wr[l*2+1] = apply_sign4(static_cast<uint32_t>(g0r>>32), (sr0>>4)&0xFu);
            wr[l*2+4] = apply_sign4(static_cast<uint32_t>(g1r), sr1&0xFu);
            wr[l*2+5] = apply_sign4(static_cast<uint32_t>(g1r>>32), (sr1>>4)&0xFu);
            wh[l*2+0] = apply_sign4(static_cast<uint32_t>(g0hi), sh0&0xFu);
            wh[l*2+1] = apply_sign4(static_cast<uint32_t>(g0hi>>32), (sh0>>4)&0xFu);
            wh[l*2+4] = apply_sign4(static_cast<uint32_t>(g1hi), sh1&0xFu);
            wh[l*2+5] = apply_sign4(static_cast<uint32_t>(g1hi>>32), (sh1>>4)&0xFu);
        }
    } else if constexpr (KIND == IQ_KIND_Q3K) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const int k4  = k32 >> 1;
        const int sub = k32 & 1;
        const int blk = 32 + k4 * 448;
        const uint32_t sw = __ldg(reinterpret_cast<const uint32_t*>(slab + blk + 384 + sub * 32) + r);
        s0_r = dr  * static_cast<float>(static_cast<int>(sw & 0xFFu) - 32);
        s1_r = dr  * static_cast<float>(static_cast<int>((sw >> 8) & 0xFFu) - 32);
        s0_h = dhi * static_cast<float>(static_cast<int>((sw >> 16) & 0xFFu) - 32);
        s1_h = dhi * static_cast<float>(static_cast<int>(sw >> 24) - 32);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int lane = r * 4 + c;
            const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(slab + blk + sub * 128) + lane);
            const uint32_t hw = static_cast<uint32_t>(
                __ldg(reinterpret_cast<const uint16_t*>(slab + blk + 256 + sub * 64) + lane));
            const uint32_t n0 = hw & 0xFu, n2 = (hw >> 4) & 0xFu;
            const uint32_t n1 = (hw >> 8) & 0xFu, n3 = (hw >> 12) & 0xFu;
            wr[c]     = u2_expand_byte(qw & 0xFFu)         | q3_h4_sub4_mask(n0);
            wr[c + 4] = u2_expand_byte((qw >> 8) & 0xFFu)  | q3_h4_sub4_mask(n2);
            wh[c]     = u2_expand_byte((qw >> 16) & 0xFFu) | q3_h4_sub4_mask(n1);
            wh[c + 4] = u2_expand_byte(qw >> 24)           | q3_h4_sub4_mask(n3);
        }
    } else if constexpr (KIND == IQ_KIND_Q2K) {
        const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r);
        float dmr, dmhi;
        half2_to_floats(dm.x, dr, dmr);
        half2_to_floats(dm.y, dhi, dmhi);
        const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32 * 8 + r);
        const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32 * 8 + r);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sh = c * 8;
            wr[c]     = u2_expand_byte((qs.x >> sh) & 0xFFu);
            wr[c + 4] = u2_expand_byte((qs.y >> sh) & 0xFFu);
            wh[c]     = u2_expand_byte((qs.z >> sh) & 0xFFu);
            wh[c + 4] = u2_expand_byte((qs.w >> sh) & 0xFFu);
        }
        s0_r = dr   * static_cast<float>(sc_pack & 0xFu);         m0_r = -dmr  * static_cast<float>((sc_pack >> 4) & 0xFu);
        s1_r = dr   * static_cast<float>((sc_pack >> 8) & 0xFu);  m1_r = -dmr  * static_cast<float>((sc_pack >> 12) & 0xFu);
        s0_h = dhi  * static_cast<float>((sc_pack >> 16) & 0xFu); m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
        s1_h = dhi  * static_cast<float>((sc_pack >> 24) & 0xFu); m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
    } else if constexpr (KIND == IQ_KIND_IQ1_M) {
        const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r);
        auto unpack_s = [&](uint32_t lo32, uint32_t hi32, float& s0, float& s1) {
            const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
            const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
            const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int wi = k32 >> 1;
            const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
            const int bsh = (k32 & 1) * 6;
            s0 = d * static_cast<float>(2 * ((scw >> bsh) & 7u) + 1);
            s1 = d * static_cast<float>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
        };
        unpack_s(sc_u4.x, sc_u4.y, s0_r, s1_r);
        unpack_s(sc_u4.z, sc_u4.w, s0_h, s1_h);
        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32 * 8 + r);
        const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32 * 8 + r);
        const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
        dlt_r[0] = (qh0r & 0x08u) ? -0.125f : 0.125f; dlt_r[1] = (qh0r & 0x80u) ? -0.125f : 0.125f;
        dlt_r[2] = (qh1r & 0x08u) ? -0.125f : 0.125f; dlt_r[3] = (qh1r & 0x80u) ? -0.125f : 0.125f;
        dlt_h[0] = (qh0h & 0x08u) ? -0.125f : 0.125f; dlt_h[1] = (qh0h & 0x80u) ? -0.125f : 0.125f;
        dlt_h[2] = (qh1h & 0x08u) ? -0.125f : 0.125f; dlt_h[3] = (qh1h & 0x80u) ? -0.125f : 0.125f;
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
            const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
            const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
            const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
            wr[ch*2+0] = static_cast<uint32_t>(g0r);  wr[ch*2+1] = static_cast<uint32_t>(g0r>>32);
            wr[ch*2+4] = static_cast<uint32_t>(g1r);  wr[ch*2+5] = static_cast<uint32_t>(g1r>>32);
            wh[ch*2+0] = static_cast<uint32_t>(g0hi); wh[ch*2+1] = static_cast<uint32_t>(g0hi>>32);
            wh[ch*2+4] = static_cast<uint32_t>(g1hi); wh[ch*2+5] = static_cast<uint32_t>(g1hi>>32);
        }
    } else if constexpr (KIND == IQ_KIND_IQ1_S) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 32) + k32 * 8 + r);
        const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 544) + k32 * 8 + r);
        const uint32_t qhr = qhp & 0xFFFFu, qhhi = qhp >> 16;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*l))&0xFFu) | (((qhr>>(3*l))&7u)<<8)));
            const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*(l+2)))&0xFFu) | (((qhr>>(3*(l+2)))&7u)<<8)));
            const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*l))&0xFFu) | (((qhhi>>(3*l))&7u)<<8)));
            const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*(l+2)))&0xFFu) | (((qhhi>>(3*(l+2)))&7u)<<8)));
            wr[l*2+0] = static_cast<uint32_t>(g0r);  wr[l*2+1] = static_cast<uint32_t>(g0r>>32);
            wr[l*2+4] = static_cast<uint32_t>(g1r);  wr[l*2+5] = static_cast<uint32_t>(g1r>>32);
            wh[l*2+0] = static_cast<uint32_t>(g0hi); wh[l*2+1] = static_cast<uint32_t>(g0hi>>32);
            wh[l*2+4] = static_cast<uint32_t>(g1hi); wh[l*2+5] = static_cast<uint32_t>(g1hi>>32);
        }
        s0_r = dr  * static_cast<float>(2 * ((qhr >> 12) & 7u) + 1);
        s0_h = dhi * static_cast<float>(2 * ((qhhi >> 12) & 7u) + 1);
        m0_r = (qhr & 0x8000u) ? -0.125f : 0.125f;
        m0_h = (qhhi & 0x8000u) ? -0.125f : 0.125f;
    }
}
