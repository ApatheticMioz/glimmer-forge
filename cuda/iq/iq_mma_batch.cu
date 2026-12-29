#include "common.cuh"

// Batched full-k32 MMA kernels (moved verbatim from cuda/glimmer_iq.cu)
// and their non-templated launch_* wrappers (see cuda/iq/common.cuh).

// ============================================================================
// 1-warp-per-tile direct __ldg full-k32 MMA kernel (M = 5..64, TN in {1,2,3,4,8})
// Zero s_ring / mbarrier overhead, zero 4x redundant decode, exact Q2_K/IQ1_M prescale.
// ============================================================================
template <int KIND, int TN, int MIN_BLK>
__global__ void __launch_bounds__(256, MIN_BLK)
iq_1wt_ldg_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr bool EXACT_PRESCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRESCALE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    __shared__ uint4 s_w[8][4][32];
    __shared__ float4 s_sc[8][4][8];
    __shared__ float4 s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ float4 s_mn_h[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int tile     = blockIdx.x * 8 + wid;
    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int slab_b   = iq_slab_bytes(KIND);
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);
    if (tile >= n_tiles) return;

    const int r_d   = lane & 7;
    const int ks    = lane >> 3;
    const int r_m   = lane >> 2;
    const int c_m   = lane & 3;
    const int tok_c = 2 * c_m;

    float acc[TN][4];
    #pragma unroll
    for (int nn = 0; nn < TN; ++nn) {
        acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
        acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
    }

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const int k32_d = ks + kh * 4;
            uint32_t wr[8], wh[8];
            float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
            float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
            float dlt_r[4], dlt_h[4];
            if constexpr (KIND == IQ_KIND_Q2K) {
                const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r_d);
                float dr, dmr, dhi, dmhi;
                half2_to_floats(dm.x, dr, dmr);
                half2_to_floats(dm.y, dhi, dmhi);
                const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32_d * 8 + r_d);
                const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32_d * 8 + r_d);
                const uint32_t sr0 = sc_pack & 0xFu, sr1 = (sc_pack >> 8) & 0xFu;
                const uint32_t sh0 = (sc_pack >> 16) & 0xFu, sh1 = (sc_pack >> 24) & 0xFu;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int sh = c * 8;
                    wr[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sr0);
                    wr[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), sr1);
                    wh[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), sh0);
                    wh[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), sh1);
                }
                s0_r = dr; s0_h = dhi;
                m0_r = -dmr  * static_cast<float>((sc_pack >> 4) & 0xFu);
                m1_r = -dmr  * static_cast<float>((sc_pack >> 12) & 0xFu);
                m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
                m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
            } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r_d);
                auto unp = [&](uint32_t lo32, uint32_t hi32, float& d_out, int& i0, int& i1) {
                    const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
                    const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
                    d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                    const int wi = k32_d >> 1;
                    const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
                    const int bsh = (k32_d & 1) * 6;
                    i0 = static_cast<int>(2 * ((scw >> bsh) & 7u) + 1);
                    i1 = static_cast<int>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
                };
                int ir0, ir1, ih0, ih1;
                unp(sc_u4.x, sc_u4.y, s0_r, ir0, ir1);
                unp(sc_u4.z, sc_u4.w, s0_h, ih0, ih1);
                const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32_d * 8 + r_d);
                const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32_d * 8 + r_d);
                const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
                    const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
                    const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
                    const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
                    wr[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r), ir0);
                    wr[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r >> 32), ir0);
                    wr[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r), ir1);
                    wr[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r >> 32), ir1);
                    wh[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi), ih0);
                    wh[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi >> 32), ih0);
                    wh[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi), ih1);
                    wh[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi >> 32), ih1);
                }
                s_mn[wid][ks][r_d] = make_float4(
                    ((qh0r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                    ((qh0r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                    ((qh1r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir1),
                    ((qh1r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir1));
                s_mn_h[wid][ks][r_d] = make_float4(
                    ((qh0h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                    ((qh0h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                    ((qh1h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih1),
                    ((qh1h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih1));
            } else {
                decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                    s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_w[wid][ks][(r_d << 2) | (c ^ (r_d >> 1))] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
            }
            s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
            if constexpr (KIND == IQ_KIND_Q2K) {
                s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
            } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                s_mn[wid][ks][r_d] = make_float4(m0_r, m0_h, 0.0f, 0.0f);
            }
            __syncwarp();

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 a = s_w[wid][k][(r_m << 2) | (c_m ^ (r_m >> 1))];
                const float4 sc = s_sc[wid][k][r_m];
                [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                [[maybe_unused]] float4 mnh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) {
                    mn = s_mn[wid][k][r_m];
                }
                if constexpr (KIND == IQ_KIND_IQ1_M) {
                    mnh = s_mn_h[wid][k][r_m];
                }
                const int g32 = g * 8 + kh * 4 + k;
                #pragma unroll
                for (int nn = 0; nn < TN; ++nn) {
                    const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + nn) * 32 + lane]);
                    const int t0 = nn * 8 + tok_c;
                    const int t1 = t0 + 1;
                    const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                    const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                    if constexpr (SPLIT) {
                        int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                        mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                        acc[nn][0] += sx0 * (sc.x * d0 + sc.y * e0);
                        acc[nn][1] += sx1 * (sc.x * d1 + sc.y * e1);
                        acc[nn][2] += sx0 * (sc.z * d2 + sc.w * e2);
                        acc[nn][3] += sx1 * (sc.z * d3 + sc.w * e3);
                    } else {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                        if constexpr (NEEDS_XS) {
                            short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                            if (t0 < M) {
                                const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                                xs0 = *reinterpret_cast<const short4*>(&u0);
                            }
                            if (t1 < M) {
                                const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                                xs1 = *reinterpret_cast<const short4*>(&u1);
                            }
                            if constexpr (KIND == IQ_KIND_Q2K) {
                                const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                acc[nn][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                acc[nn][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                acc[nn][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                acc[nn][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                            } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                const float da0 = mn.x * xs0.x + mn.y * xs0.y + mn.z * xs0.z + mn.w * xs0.w;
                                const float db0 = mn.x * xs1.x + mn.y * xs1.y + mn.z * xs1.z + mn.w * xs1.w;
                                const float da1 = mnh.x * xs0.x + mnh.y * xs0.y + mnh.z * xs0.z + mnh.w * xs0.w;
                                const float db1 = mnh.x * xs1.x + mnh.y * xs1.y + mnh.z * xs1.z + mnh.w * xs1.w;
                                acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + da0);
                                acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + db0);
                                acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + da1);
                                acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + db1);
                            } else {
                                const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
                            }
                        } else {
                            acc[nn][0] += sx0 * sc.x * static_cast<float>(d0);
                            acc[nn][1] += sx1 * sc.x * static_cast<float>(d1);
                            acc[nn][2] += sx0 * sc.z * static_cast<float>(d2);
                            acc[nn][3] += sx1 * sc.z * static_cast<float>(d3);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    const int row0 = tile * 16 + r_m;
    const int row1 = row0 + 8;
    #pragma unroll
    for (int nn = 0; nn < TN; ++nn) {
        const int tok0 = nn * 8 + tok_c;
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
            if (row0 < rows) Y[static_cast<size_t>(tok0) * y_stride + row0] = __float2half(acc[nn][0]);
            if (row1 < rows) Y[static_cast<size_t>(tok0) * y_stride + row1] = __float2half(acc[nn][2]);
        }
        if (tok1 < M) {
            if (row0 < rows) Y[static_cast<size_t>(tok1) * y_stride + row0] = __float2half(acc[nn][1]);
            if (row1 < rows) Y[static_cast<size_t>(tok1) * y_stride + row1] = __float2half(acc[nn][3]);
        }
    }
}

// ============================================================================
// 4-way split-K full-k32 MMA kernel (2 tiles/CTA, saturates q/g/wo/dn at 128-208+ CTAs!)
// SPLIT_M = false: M = 17..32 (TN = 3, 4) | SPLIT_M = true: M = 33..64 (2 x TN=4 CTAs)
// ============================================================================
template <int KIND, int TN, bool SPLIT_M>
__global__ void __launch_bounds__(256, 2)
iq_4ws_full_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr bool EXACT_PRE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    __shared__ uint4 s_w[8][4][32];
    __shared__ float4 s_sc[8][4][8];
    __shared__ float4 s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ float4 s_mnh[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 256);
    }

    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int n_cta2   = (n_tiles + 1) >> 1;
    const int mb       = SPLIT_M ? (blockIdx.x / n_cta2) : 0;
    const int bx       = SPLIT_M ? (blockIdx.x - mb * n_cta2) : blockIdx.x;
    const int nt_base  = mb * TN;

    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int tg       = wid >> 2;
    const int wid4     = wid & 3;
    const int tile     = bx * 2 + tg;
    const int total_nt = (m_pad + 7) >> 3;
    const int r_d      = lane & 7;
    const int ks       = lane >> 3;
    const int r_m      = lane >> 2;
    const int c_m      = lane & 3;
    const int tok_c    = 2 * c_m;
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (tile < n_tiles) {
        for (int g = wid4; g < n_groups; g += 4) {
            const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
            #pragma unroll 1
            for (int kh = 0; kh < 2; ++kh) {
                const int k32_d = ks + kh * 4;
                uint32_t wr[8], wh[8];
                float s0_r = 0.0f, s1_r = 0.0f, s0_h = 0.0f, s1_h = 0.0f;
                float m0_r = 0.0f, m1_r = 0.0f, m0_h = 0.0f, m1_h = 0.0f;
                float dlt_r[4], dlt_h[4];
                if constexpr (KIND == IQ_KIND_Q2K) {
                    const uint2 dm = __ldg(reinterpret_cast<const uint2*>(slab) + r_d);
                    float dr, dmr, dhi, dmhi;
                    half2_to_floats(dm.x, dr, dmr); half2_to_floats(dm.y, dhi, dmhi);
                    const uint32_t sc_pack = __ldg(reinterpret_cast<const uint32_t*>(slab + 64) + k32_d * 8 + r_d);
                    const uint4 qs         = __ldg(reinterpret_cast<const uint4*>(slab + 320) + k32_d * 8 + r_d);
                    const uint32_t sr0 = sc_pack & 0xFu, sr1 = (sc_pack >> 8) & 0xFu;
                    const uint32_t sh0 = (sc_pack >> 16) & 0xFu, sh1 = (sc_pack >> 24) & 0xFu;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int sh = c * 8;
                        wr[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.x >> sh) & 0xFFu), sr0);
                        wr[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.y >> sh) & 0xFFu), sr1);
                        wh[c]     = iq_mul_u8x4_s(u2_expand_byte((qs.z >> sh) & 0xFFu), sh0);
                        wh[c + 4] = iq_mul_u8x4_s(u2_expand_byte((qs.w >> sh) & 0xFFu), sh1);
                    }
                    s0_r = dr; s0_h = dhi;
                    m0_r = -dmr * static_cast<float>((sc_pack >> 4) & 0xFu);
                    m1_r = -dmr * static_cast<float>((sc_pack >> 12) & 0xFu);
                    m0_h = -dmhi * static_cast<float>((sc_pack >> 20) & 0xFu);
                    m1_h = -dmhi * static_cast<float>((sc_pack >> 28) & 0xFu);
                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                    const uint4 sc_u4 = __ldg(reinterpret_cast<const uint4*>(slab) + r_d);
                    auto unp = [&](uint32_t lo32, uint32_t hi32, float& d_out, int& i0, int& i1) {
                        const uint32_t sc0 = lo32 & 0xFFFFu, sc1 = lo32 >> 16, sc2 = hi32 & 0xFFFFu, sc3 = hi32 >> 16;
                        const uint16_t d_bits = static_cast<uint16_t>((sc0>>12)|((sc1>>8)&0x00F0u)|((sc2>>4)&0x0F00u)|(sc3&0xF000u));
                        d_out = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                        const int wi = k32_d >> 1;
                        const uint32_t scw = (wi==0)?sc0:(wi==1)?sc1:(wi==2)?sc2:sc3;
                        const int bsh = (k32_d & 1) * 6;
                        i0 = static_cast<int>(2 * ((scw >> bsh) & 7u) + 1);
                        i1 = static_cast<int>(2 * ((scw >> (bsh + 3)) & 7u) + 1);
                    };
                    int ir0, ir1, ih0, ih1;
                    unp(sc_u4.x, sc_u4.y, s0_r, ir0, ir1);
                    unp(sc_u4.z, sc_u4.w, s0_h, ih0, ih1);
                    const uint2 qs = __ldg(reinterpret_cast<const uint2*>(slab + 128) + k32_d * 8 + r_d);
                    const uint32_t qhp = __ldg(reinterpret_cast<const uint32_t*>(slab + 640) + k32_d * 8 + r_d);
                    const uint32_t qh0r = qhp & 0xFFu, qh1r = (qhp >> 8) & 0xFFu, qh0h = (qhp >> 16) & 0xFFu, qh1h = qhp >> 24;
                    #pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        const uint64_t g0r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(8*ch))&0xFFu) | ((qh0r<<(8-4*ch))&0x700u)));
                        const uint64_t g1r  = iq_ldg_u64(c_iq1s_grid + (((qs.x>>(16+8*ch))&0xFFu) | ((qh1r<<(8-4*ch))&0x700u)));
                        const uint64_t g0hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(8*ch))&0xFFu) | ((qh0h<<(8-4*ch))&0x700u)));
                        const uint64_t g1hi = iq_ldg_u64(c_iq1s_grid + (((qs.y>>(16+8*ch))&0xFFu) | ((qh1h<<(8-4*ch))&0x700u)));
                        wr[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r), ir0);
                        wr[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0r >> 32), ir0);
                        wr[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r), ir1);
                        wr[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1r >> 32), ir1);
                        wh[ch*2+0] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi), ih0);
                        wh[ch*2+1] = iq_mul_s8x4_s(static_cast<uint32_t>(g0hi >> 32), ih0);
                        wh[ch*2+4] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi), ih1);
                        wh[ch*2+5] = iq_mul_s8x4_s(static_cast<uint32_t>(g1hi >> 32), ih1);
                    }
                    s_mn[wid][ks][r_d] = make_float4(
                        ((qh0r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                        ((qh0r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir0),
                        ((qh1r & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ir1),
                        ((qh1r & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ir1));
                    s_mnh[wid][ks][r_d] = make_float4(
                        ((qh0h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                        ((qh0h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih0),
                        ((qh1h & 0x08u) ? -0.125f : 0.125f) * static_cast<float>(ih1),
                        ((qh1h & 0x80u) ? -0.125f : 0.125f) * static_cast<float>(ih1));
                } else {
                    decode_full_k32<KIND, DO_SMEM>(slab, k32_d, r_d, smem32, smem64, wr, wh,
                        s0_r, s1_r, s0_h, s1_h, m0_r, m1_r, m0_h, m1_h, dlt_r, dlt_h);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s_w[wid][ks][(r_d << 2) | (c ^ (r_d >> 1))] = make_uint4(wr[c], wh[c], wr[c + 4], wh[c + 4]);
                }
                s_sc[wid][ks][r_d] = make_float4(s0_r, s1_r, s0_h, s1_h);
                if constexpr (KIND == IQ_KIND_Q2K) s_mn[wid][ks][r_d] = make_float4(m0_r, m1_r, m0_h, m1_h);
                else if constexpr (KIND == IQ_KIND_IQ1_S) s_mn[wid][ks][r_d] = make_float4(m0_r, m0_h, 0.0f, 0.0f);
                __syncwarp();

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 a = s_w[wid][k][(r_m << 2) | (c_m ^ (r_m >> 1))];
                    const float4 sc = s_sc[wid][k][r_m];
                    [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    [[maybe_unused]] float4 mnh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M || KIND == IQ_KIND_IQ1_S) mn = s_mn[wid][k][r_m];
                    if constexpr (KIND == IQ_KIND_IQ1_M) mnh = s_mnh[wid][k][r_m];
                    const int g32 = g * 8 + kh * 4 + k;
                    #pragma unroll
                    for (int nt = 0; nt < TN; ++nt) {
                        const int g_nt = nt_base + nt;
                        const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + g_nt) * 32 + lane]);
                        const int t0 = g_nt * 8 + tok_c;
                        const int t1 = t0 + 1;
                        const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                        const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                        if constexpr (SPLIT) {
                            int32_t d0, d1, d2, d3, e0, e1, e2, e3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, 0u, 0u, xv.x, xv.y);
                            mma_m16n8k32_s8(e0, e1, e2, e3, 0u, 0u, a.z, a.w, xv.x, xv.y);
                            acc[nt][0] += sx0 * (sc.x * d0 + sc.y * e0);
                            acc[nt][1] += sx1 * (sc.x * d1 + sc.y * e1);
                            acc[nt][2] += sx0 * (sc.z * d2 + sc.w * e2);
                            acc[nt][3] += sx1 * (sc.z * d3 + sc.w * e3);
                        } else {
                            int32_t d0, d1, d2, d3;
                            mma_m16n8k32_s8(d0, d1, d2, d3, a.x, a.y, a.z, a.w, xv.x, xv.y);
                            if constexpr (NEEDS_XS) {
                                short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                                if (t0 < M) {
                                    const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t0);
                                    xs0 = *reinterpret_cast<const short4*>(&u0);
                                }
                                if (t1 < M) {
                                    const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xsum16) + static_cast<size_t>(g32) * m_pad + t1);
                                    xs1 = *reinterpret_cast<const short4*>(&u1);
                                }
                                if constexpr (KIND == IQ_KIND_Q2K) {
                                    const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                    const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                    const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                    const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                    acc[nt][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                    acc[nt][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                    acc[nt][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                    acc[nt][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                    const float da0 = mn.x * xs0.x + mn.y * xs0.y + mn.z * xs0.z + mn.w * xs0.w;
                                    const float db0 = mn.x * xs1.x + mn.y * xs1.y + mn.z * xs1.z + mn.w * xs1.w;
                                    const float da1 = mnh.x * xs0.x + mnh.y * xs0.y + mnh.z * xs0.z + mnh.w * xs0.w;
                                    const float db1 = mnh.x * xs1.x + mnh.y * xs1.y + mnh.z * xs1.z + mnh.w * xs1.w;
                                    acc[nt][0] += sx0 * sc.x * (static_cast<float>(d0) + da0);
                                    acc[nt][1] += sx1 * sc.x * (static_cast<float>(d1) + db0);
                                    acc[nt][2] += sx0 * sc.z * (static_cast<float>(d2) + da1);
                                    acc[nt][3] += sx1 * sc.z * (static_cast<float>(d3) + db1);
                                } else {
                                    const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                    const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                    acc[nt][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                    acc[nt][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                    acc[nt][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                    acc[nt][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
                                }
                            } else {
                                acc[nt][0] += sx0 * sc.x * static_cast<float>(d0);
                                acc[nt][1] += sx1 * sc.x * static_cast<float>(d1);
                                acc[nt][2] += sx0 * sc.z * static_cast<float>(d2);
                                acc[nt][3] += sx1 * sc.z * static_cast<float>(d3);
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    }

    __shared__ float s_red[2][4][16][TN * 8];
    if (tile < n_tiles) {
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int t0 = nt * 8 + tok_c;
            s_red[tg][wid4][r_m][t0]         = acc[nt][0];
            s_red[tg][wid4][r_m][t0 + 1]     = acc[nt][1];
            s_red[tg][wid4][r_m + 8][t0]     = acc[nt][2];
            s_red[tg][wid4][r_m + 8][t0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    const int nm = TN * 8;
    for (int idx = tid; idx < 32 * nm; idx += 256) {
        const int tt    = idx / (16 * nm);
        const int rem   = idx - tt * (16 * nm);
        const int ri    = rem / nm;
        const int tok_l = rem - ri * nm;
        const int tok   = nt_base * 8 + tok_l;
        const int row   = (bx * 2 + tt) * 16 + ri;
        if (tok < M && row < rows) {
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(
                s_red[tt][0][ri][tok_l] + s_red[tt][1][ri][tok_l] +
                s_red[tt][2][ri][tok_l] + s_red[tt][3][ri][tok_l]);
        }
    }
}

// ============================================================================
// Internal launch_* wrappers (non-templated; see cuda/iq/common.cuh)
// Carveout guards are per template instantiation (one static per <KIND, TN>),
// preserving the original dispatch behaviour of setting the attribute at
// most once per kernel instantiation.
// ============================================================================

template <int KIND, int TN>
static void launch_iq_1wt_ldg_mma_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, bool set_carveout, cudaStream_t stream
) {
    static bool s_carved = false;
    if (set_carveout && !s_carved) {
        cudaFuncSetAttribute(iq_1wt_ldg_mma_kernel<KIND, TN, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carved = true;
    }
    const int n_cta8 = (((rows + 15) >> 4) + 7) >> 3;
    iq_1wt_ldg_mma_kernel<KIND, TN, 2><<<n_cta8, 256, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
}

template <int KIND>
static void launch_iq_1wt_ldg_mma_by_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int tn, bool set_carveout, cudaStream_t stream
) {
    switch (tn) {
        case 1: launch_iq_1wt_ldg_mma_typed<KIND, 1>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream); break;
        case 2: launch_iq_1wt_ldg_mma_typed<KIND, 2>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream); break;
        case 3: launch_iq_1wt_ldg_mma_typed<KIND, 3>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream); break;
        case 4: launch_iq_1wt_ldg_mma_typed<KIND, 4>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream); break;
        default: break;
    }
}

void launch_iq_1wt_ldg_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn,
    bool set_carveout, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_Q2_0: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_Q4K: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ4_XS: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ3_XXS: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ3_S: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ1_S: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_Q2K: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_Q3K: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ2_XS: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ2_S: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        case IQ_KIND_IQ1_M: launch_iq_1wt_ldg_mma_by_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, set_carveout, stream); break;
        default: break;
    }
}

template <int KIND, int TN, bool SPLIT_M>
static void launch_iq_4ws_full_mma_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, bool set_carveout, cudaStream_t stream
) {
    static bool s_carved = false;
    if (set_carveout && !s_carved) {
        cudaFuncSetAttribute(iq_4ws_full_mma_kernel<KIND, TN, SPLIT_M>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carved = true;
    }
    const int n_cta2 = (((rows + 15) >> 4) + 1) >> 1;
    iq_4ws_full_mma_kernel<KIND, TN, SPLIT_M><<<(SPLIT_M ? n_cta2 * 2 : n_cta2), 256, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
}

template <int KIND>
static void launch_iq_4ws_full_mma_by_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int tn, bool split_m,
    bool set_carveout, cudaStream_t stream
) {
    switch (tn) {
        case 1:
            if (split_m) launch_iq_4ws_full_mma_typed<KIND, 1, true>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            else         launch_iq_4ws_full_mma_typed<KIND, 1, false>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            break;
        case 2:
            if (split_m) launch_iq_4ws_full_mma_typed<KIND, 2, true>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            else         launch_iq_4ws_full_mma_typed<KIND, 2, false>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            break;
        case 3:
            if (split_m) launch_iq_4ws_full_mma_typed<KIND, 3, true>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            else         launch_iq_4ws_full_mma_typed<KIND, 3, false>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            break;
        case 4:
            if (split_m) launch_iq_4ws_full_mma_typed<KIND, 4, true>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            else         launch_iq_4ws_full_mma_typed<KIND, 4, false>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, set_carveout, stream);
            break;
        default: break;
    }
}

void launch_iq_4ws_full_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn,
    bool split_m, bool set_carveout, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0: launch_iq_4ws_full_mma_by_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_Q2_0: launch_iq_4ws_full_mma_by_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_Q4K: launch_iq_4ws_full_mma_by_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ4_XS: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ3_XXS: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ3_S: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ1_S: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_Q2K: launch_iq_4ws_full_mma_by_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_Q3K: launch_iq_4ws_full_mma_by_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ2_XS: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ2_S: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        case IQ_KIND_IQ1_M: launch_iq_4ws_full_mma_by_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, tn, split_m, set_carveout, stream); break;
        default: break;
    }
}
