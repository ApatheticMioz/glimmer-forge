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
        const uint2 sc    = __ldg(reinterpret_cast<const uint2*>(slab + 32) + r);
        const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(slab + 96) + (k32 >> 1) * 8 + r);
        const uint4 qs    = __ldg(reinterpret_cast<const uint4*>(slab + 224) + k32 * 8 + r);
        const uint2 sg    = __ldg(reinterpret_cast<const uint2*>(slab + 1248) + k32 * 8 + r);
        const uint32_t qhr  = (qh >> ((k32 & 1) * 8)) & 0xFFu;
        const uint32_t qhhi = (qh >> (16 + (k32 & 1) * 8)) & 0xFFu;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sh = c * 8;
            wr[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, ((qs.x>>sh)&0xFFu)|(((qhr>>c)&1u)<<8)), (sg.x>>(c*4))&0xFu);
            wr[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, ((qs.y>>sh)&0xFFu)|(((qhr>>(4+c))&1u)<<8)), (sg.x>>(16+c*4))&0xFu);
            wh[c]     = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, ((qs.z>>sh)&0xFFu)|(((qhhi>>c)&1u)<<8)), (sg.y>>(c*4))&0xFu);
            wh[c + 4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3s_grid, ((qs.w>>sh)&0xFFu)|(((qhhi>>(4+c))&1u)<<8)), (sg.y>>(16+c*4))&0xFu);
        }
        const uint32_t sb_r  = (sc.x >> ((k32 >> 1) * 8)) & 0xFFu;
        const uint32_t sb_hi = (sc.y >> ((k32 >> 1) * 8)) & 0xFFu;
        s0_r = dr  * static_cast<float>(1 + 2 * ((k32 & 1) ? (sb_r >> 4) : (sb_r & 0xFu)));
        s0_h = dhi * static_cast<float>(1 + 2 * ((k32 & 1) ? (sb_hi >> 4) : (sb_hi & 0xFu)));
    } else if constexpr (KIND == IQ_KIND_IQ3_XXS) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint2 aux = __ldg(reinterpret_cast<const uint2*>(slab + 32) + k32 * 8 + r);
        const uint4 qs  = __ldg(reinterpret_cast<const uint4*>(slab + 544) + k32 * 8 + r);
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t fr0 = (aux.x>>(7*l))&127u, fr1 = (aux.x>>(7*(l+2)))&127u;
            const uint32_t sr0 = fr0^((static_cast<uint32_t>(__popc(fr0))&1u)<<7);
            const uint32_t sr1 = fr1^((static_cast<uint32_t>(__popc(fr1))&1u)<<7);
            const uint32_t fh0 = (aux.y>>(7*l))&127u, fh1 = (aux.y>>(7*(l+2)))&127u;
            const uint32_t sh0 = fh0^((static_cast<uint32_t>(__popc(fh0))&1u)<<7);
            const uint32_t sh1 = fh1^((static_cast<uint32_t>(__popc(fh1))&1u)<<7);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c = l*2+h, sh = c*8;
                wr[c]   = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (qs.x>>sh)&0xFFu), (sr0>>(h*4))&0xFu);
                wr[c+4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (qs.y>>sh)&0xFFu), (sr1>>(h*4))&0xFu);
                wh[c]   = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (qs.z>>sh)&0xFFu), (sh0>>(h*4))&0xFu);
                wh[c+4] = apply_sign4(iq_grid_ld32<USE_SMEM_TBL>(smem32, c_iq3xxs_grid, (qs.w>>sh)&0xFFu), (sh1>>(h*4))&0xFu);
            }
        }
        s0_r = dr  * (0.5f + static_cast<float>(aux.x >> 28)) * 0.5f;
        s0_h = dhi * (0.5f + static_cast<float>(aux.y >> 28)) * 0.5f;
    } else if constexpr (KIND == IQ_KIND_IQ2_S) {
        half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(slab) + r), dr, dhi);
        const uint32_t hs = __ldg(reinterpret_cast<const uint32_t*>(slab + 32) + k32 * 8 + r);
        const uint4 qs_sg = __ldg(reinterpret_cast<const uint4*>(slab + 288) + k32 * 8 + r);
        const uint32_t qhr = hs & 0xFFu, scr = (hs >> 8) & 0xFFu, qhhi = (hs >> 16) & 0xFFu, schi = hs >> 24;
        s0_r = dr  * (0.5f + static_cast<float>(scr & 0xFu)) * 0.25f;
        s1_r = dr  * (0.5f + static_cast<float>(scr >> 4)) * 0.25f;
        s0_h = dhi * (0.5f + static_cast<float>(schi & 0xFu)) * 0.25f;
        s1_h = dhi * (0.5f + static_cast<float>(schi >> 4)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t i0r  = ((qs_sg.x>>(8*l))&0xFFu) | (((qhr>>(2*l))&3u)<<8);
            const uint32_t i1r  = ((qs_sg.x>>(8*(l+2)))&0xFFu) | (((qhr>>(2*(l+2)))&3u)<<8);
            const uint32_t i0hi = ((qs_sg.z>>(8*l))&0xFFu) | (((qhhi>>(2*l))&3u)<<8);
            const uint32_t i1hi = ((qs_sg.z>>(8*(l+2)))&0xFFu) | (((qhhi>>(2*(l+2)))&3u)<<8);
            const uint64_t g0r  = USE_SMEM_TBL ? iq_lds_u64(smem64 + i0r)  : iq_ldg_u64(c_iq2s_grid + i0r);
            const uint64_t g1r  = USE_SMEM_TBL ? iq_lds_u64(smem64 + i1r)  : iq_ldg_u64(c_iq2s_grid + i1r);
            const uint64_t g0hi = USE_SMEM_TBL ? iq_lds_u64(smem64 + i0hi) : iq_ldg_u64(c_iq2s_grid + i0hi);
            const uint64_t g1hi = USE_SMEM_TBL ? iq_lds_u64(smem64 + i1hi) : iq_ldg_u64(c_iq2s_grid + i1hi);
            wr[l*2+0] = apply_sign4(static_cast<uint32_t>(g0r),       (qs_sg.y>>(8*l))&0xFu);
            wr[l*2+1] = apply_sign4(static_cast<uint32_t>(g0r >> 32), (qs_sg.y>>(8*l+4))&0xFu);
            wr[l*2+4] = apply_sign4(static_cast<uint32_t>(g1r),       (qs_sg.y>>(8*(l+2)))&0xFu);
            wr[l*2+5] = apply_sign4(static_cast<uint32_t>(g1r >> 32), (qs_sg.y>>(8*(l+2)+4))&0xFu);
            wh[l*2+0] = apply_sign4(static_cast<uint32_t>(g0hi),       (qs_sg.w>>(8*l))&0xFu);
            wh[l*2+1] = apply_sign4(static_cast<uint32_t>(g0hi >> 32), (qs_sg.w>>(8*l+4))&0xFu);
            wh[l*2+4] = apply_sign4(static_cast<uint32_t>(g1hi),       (qs_sg.w>>(8*(l+2)))&0xFu);
            wh[l*2+5] = apply_sign4(static_cast<uint32_t>(g1hi >> 32), (qs_sg.w>>(8*(l+2)+4))&0xFu);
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
        const int w_idx = (k32 & 2) ? 1 : 0, shift4 = (k32 >= 4) ? 4 : 0, shift2 = (k32 >> 1) * 2;
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(slab + 32);
        const uint32_t wx_r = __ldg(sp + w_idx * 8 + r), w2_r = __ldg(sp + 16 + r);
        const uint32_t wx_h = __ldg(sp + (3 + w_idx) * 8 + r), w2_h = __ldg(sp + 40 + r);
        const uint32_t aux_r  = ((wx_r >> shift4) & 0x0F0F0F0Fu) | (((w2_r >> shift2) & 0x03030303u) << 4);
        const uint32_t aux_hi = ((wx_h >> shift4) & 0x0F0F0F0Fu) | (((w2_h >> shift2) & 0x03030303u) << 4);
        const int bsh = (k32 & 1) * 16;
        s0_r = dr  * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_r >> bsh) & 0xFFu)) - 32);
        s1_r = dr  * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_r >> (bsh + 8)) & 0xFFu)) - 32);
        s0_h = dhi * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_hi >> bsh) & 0xFFu)) - 32);
        s1_h = dhi * static_cast<float>(static_cast<int>(static_cast<int8_t>((aux_hi >> (bsh + 8)) & 0xFFu)) - 32);
        const uint2 hm = __ldg(reinterpret_cast<const uint2*>(slab + 224) + k32 * 8 + r);
        const uint4 qs = __ldg(reinterpret_cast<const uint4*>(slab + 736) + k32 * 8 + r);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int sh = c * 8;
            wr[c]     = u2_expand_byte((qs.x >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.x >> (c * 4)) & 0xFu);
            wr[c + 4] = u2_expand_byte((qs.y >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.x >> (16 + c * 4)) & 0xFu);
            wh[c]     = u2_expand_byte((qs.z >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.y >> (c * 4)) & 0xFu);
            wh[c + 4] = u2_expand_byte((qs.w >> sh) & 0xFFu) | q3_h4_sub4_mask((hm.y >> (16 + c * 4)) & 0xFu);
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
