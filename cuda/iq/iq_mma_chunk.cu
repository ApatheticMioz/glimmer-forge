#include "common.cuh"

// Chunked/persistent MMA kernels (moved verbatim from cuda/glimmer_iq.cu)
// and their non-templated launch_* wrappers (see cuda/iq/common.cuh).

// ============================================================================
// Chunked full-k32 MMA kernel (kh-staged NS=2 s_ring, 0 spills, 2 CTAs/SM!)
// Used for wide_mat (gate/up/lm_head) at M = 33..64 across all 10 full_k32 kinds.
// ============================================================================
template <int KIND, int CTA_NT>
__global__ void __launch_bounds__(288, 2)
iq_chunk_full_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int NS = 2, CTA_TILES = 8, CTA_TOK = CTA_NT * 8;
    constexpr bool EXACT_PRE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr bool SPLIT = !EXACT_PRE && (KIND == IQ_KIND_Q3K || KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S);
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int XS_TOK = NEEDS_XS ? CTA_TOK : 1;
    struct StageSmem {
        uint2  xq[4][CTA_NT][32];
        float  sx[4][CTA_TOK];
        short4 xs[4][XS_TOK];
    };
    __shared__ StageSmem s_ring[NS];
    __shared__ uint64_t  s_bar_prod[NS], s_bar_cons[NS];
    __shared__ uint4     s_w[8][4][32];
    __shared__ float4    s_sc[8][4][8];
    __shared__ float4    s_mn[(KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S) ? 8 : 1][4][8];
    __shared__ uint2     s_q1m[(KIND == IQ_KIND_IQ1_M) ? 8 : 1][4][8];
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 288);
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t* const smem32 = reinterpret_cast<const uint32_t*>(s_grid);
    const uint64_t* const smem64 = reinterpret_cast<const uint64_t*>(s_grid);

    const int n_tiles    = (rows + 15) >> 4;
    const int n_groups   = cols >> 8;
    const int total_nt   = (m_pad + 7) >> 3;
    const int row_blocks = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int m_blocks   = (total_nt + CTA_NT - 1) / CTA_NT;
    const int n_units    = row_blocks * m_blocks;
    const int slab_b     = iq_slab_bytes(KIND);
    const int n_kh       = n_groups * 2;
    bool bar_live = false;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        const int mb           = u / row_blocks;
        const int rb           = u % row_blocks;
        const int rb_tile_base = rb * CTA_TILES;
        const int mb_nt_base   = mb * CTA_NT;
        const int mb_tok_base  = mb_nt_base * 8;
        __syncthreads();
        if (tid < NS) {
            if (bar_live) {
                iq_bar_inval(&s_bar_prod[tid]);
                iq_bar_inval(&s_bar_cons[tid]);
            }
            iq_bar_init(&s_bar_prod[tid], 32);
            iq_bar_init(&s_bar_cons[tid], 256);
            bar_live = true;
        }
        __syncthreads();

        if (wid == 8) {
            for (int gh = 0; gh < n_kh; ++gh) {
                const int st = gh % NS, cy = gh / NS;
                if (gh >= NS) iq_bar_wait(&s_bar_cons[st], (cy - 1) & 1);
                const int g32_base = gh * 4;
                constexpr int XQ_IT = 2 * CTA_NT;
                #pragma unroll
                for (int it = 0; it < XQ_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k4     = idx_u4 / (CTA_NT * 16);
                    const int rem    = idx_u4 - k4 * (CTA_NT * 16);
                    const int nt     = rem >> 4;
                    const int u4_in  = rem & 15;
                    const int g_nt   = mb_nt_base + nt;
                    const bool valid = (g_nt < total_nt);
                    const uint2* gp  = xq_u2 + (static_cast<size_t>(g32_base + k4) * total_nt + (valid ? g_nt : 0)) * 32 + u4_in * 2;
                    iq_cp16_pred(iq_smem_addr(&s_ring[st].xq[k4][nt][u4_in * 2]), gp, valid);
                }
                constexpr int SX_IT = (CTA_NT >= 4) ? (CTA_NT / 4) : 1;
                #pragma unroll
                for (int it = 0; it < SX_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    if (idx_u4 < 4 * (CTA_TOK / 4)) {
                        const int k4    = idx_u4 / (CTA_TOK / 4);
                        const int t_off = (idx_u4 % (CTA_TOK / 4)) * 4;
                        const int g_tok = mb_tok_base + t_off;
                        const bool valid = (g_tok < m_pad);
                        const float* gp  = sx32 + static_cast<size_t>(g32_base + k4) * m_pad + (valid ? g_tok : 0);
                        iq_cp16_pred(iq_smem_addr(&s_ring[st].sx[k4][t_off]), gp, valid);
                    }
                }
                if constexpr (NEEDS_XS) {
                    constexpr int XS_IT = (CTA_NT >= 2) ? (CTA_NT / 2) : 1;
                    #pragma unroll
                    for (int it = 0; it < XS_IT; ++it) {
                        const int idx_u4 = it * 32 + lane;
                        if (idx_u4 < 4 * (CTA_TOK / 2)) {
                            const int k4    = idx_u4 / (CTA_TOK / 2);
                            const int t_off = (idx_u4 % (CTA_TOK / 2)) * 2;
                            const int g_tok = mb_tok_base + t_off;
                            const bool valid = (g_tok < m_pad);
                            const short4* gp = xsum16 + static_cast<size_t>(g32_base + k4) * m_pad + (valid ? g_tok : 0);
                            iq_cp16_pred(iq_smem_addr(&s_ring[st].xs[k4][t_off]), gp, valid);
                        }
                    }
                }
                iq_cp_async_bar_arrive(&s_bar_prod[st]);
            }
        } else {
            const int tile  = rb_tile_base + wid;
            const int r_d   = lane & 7;
            const int ks    = lane >> 3;
            const int r_m   = lane >> 2;
            const int c_m   = lane & 3;
            const int tok_c = 2 * c_m;
            float acc[CTA_NT][4];
            #pragma unroll
            for (int nn = 0; nn < CTA_NT; ++nn) {
                acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
                acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
            }

            for (int gh = 0; gh < n_kh; ++gh) {
                const int st    = gh % NS, cy = gh / NS;
                const int g     = gh >> 1, kh = gh & 1;
                const int k32_d = ks + kh * 4;
                if (tile < n_tiles) {
                    const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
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
                        const uint32_t p_r = (ir0 & 0xFu) | ((ir1 & 0xFu) << 4)
                                           | ((qh0r & 0x08u) ? (1u << 8) : 0u) | ((qh0r & 0x80u) ? (1u << 9) : 0u)
                                           | ((qh1r & 0x08u) ? (1u << 10) : 0u) | ((qh1r & 0x80u) ? (1u << 11) : 0u);
                        const uint32_t p_h = (ih0 & 0xFu) | ((ih1 & 0xFu) << 4)
                                           | ((qh0h & 0x08u) ? (1u << 8) : 0u) | ((qh0h & 0x80u) ? (1u << 9) : 0u)
                                           | ((qh1h & 0x08u) ? (1u << 10) : 0u) | ((qh1h & 0x80u) ? (1u << 11) : 0u);
                        s_q1m[wid][ks][r_d] = make_uint2(p_r, p_h);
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
                }
                iq_bar_wait(&s_bar_prod[st], cy & 1);
                if (tile < n_tiles) {
                    __syncwarp();
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 a = s_w[wid][k][(r_m << 2) | (c_m ^ (r_m >> 1))];
                        const float4 sc = s_sc[wid][k][r_m];
                        [[maybe_unused]] float4 mn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        [[maybe_unused]] uint2 q1m = make_uint2(0u, 0u);
                        if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S) mn = s_mn[wid][k][r_m];
                        if constexpr (KIND == IQ_KIND_IQ1_M) q1m = s_q1m[wid][k][r_m];
                        #pragma unroll
                        for (int nn = 0; nn < CTA_NT; ++nn) {
                            const uint2 xv = s_ring[st].xq[k][nn][lane];
                            const int t_sm = nn * 8 + tok_c;
                            const float sx0 = s_ring[st].sx[k][t_sm];
                            const float sx1 = s_ring[st].sx[k][t_sm + 1];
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
                                if constexpr (KIND == IQ_KIND_Q2K) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    const float s0a = static_cast<float>(static_cast<int>(xs0.x) + xs0.y);
                                    const float s1a = static_cast<float>(static_cast<int>(xs0.z) + xs0.w);
                                    const float s0b = static_cast<float>(static_cast<int>(xs1.x) + xs1.y);
                                    const float s1b = static_cast<float>(static_cast<int>(xs1.z) + xs1.w);
                                    acc[nn][0] += sx0 * (sc.x * static_cast<float>(d0) + mn.x * s0a + mn.y * s1a);
                                    acc[nn][1] += sx1 * (sc.x * static_cast<float>(d1) + mn.x * s0b + mn.y * s1b);
                                    acc[nn][2] += sx0 * (sc.z * static_cast<float>(d2) + mn.z * s0a + mn.w * s1a);
                                    acc[nn][3] += sx1 * (sc.z * static_cast<float>(d3) + mn.z * s0b + mn.w * s1b);
                                } else if constexpr (KIND == IQ_KIND_IQ1_M) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    auto unpack_dlt = [](uint32_t p, const short4& x) -> float {
                                        const float f0 = static_cast<float>(p & 0xFu);
                                        const float f1 = static_cast<float>((p >> 4) & 0xFu);
                                        const float d0 = ((p & (1u << 8)) ? -0.125f : 0.125f) * f0;
                                        const float d1 = ((p & (1u << 9)) ? -0.125f : 0.125f) * f0;
                                        const float d2 = ((p & (1u << 10)) ? -0.125f : 0.125f) * f1;
                                        const float d3 = ((p & (1u << 11)) ? -0.125f : 0.125f) * f1;
                                        return d0 * x.x + d1 * x.y + d2 * x.z + d3 * x.w;
                                    };
                                    acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + unpack_dlt(q1m.x, xs0));
                                    acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + unpack_dlt(q1m.x, xs1));
                                    acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + unpack_dlt(q1m.y, xs0));
                                    acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + unpack_dlt(q1m.y, xs1));
                                } else if constexpr (KIND == IQ_KIND_IQ1_S) {
                                    const short4 xs0 = s_ring[st].xs[k][t_sm];
                                    const short4 xs1 = s_ring[st].xs[k][t_sm + 1];
                                    const float sum0 = static_cast<float>(static_cast<int>(xs0.x) + xs0.y + xs0.z + xs0.w);
                                    const float sum1 = static_cast<float>(static_cast<int>(xs1.x) + xs1.y + xs1.z + xs1.w);
                                    acc[nn][0] += sx0 * sc.x * (static_cast<float>(d0) + mn.x * sum0);
                                    acc[nn][1] += sx1 * sc.x * (static_cast<float>(d1) + mn.x * sum1);
                                    acc[nn][2] += sx0 * sc.z * (static_cast<float>(d2) + mn.y * sum0);
                                    acc[nn][3] += sx1 * sc.z * (static_cast<float>(d3) + mn.y * sum1);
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
                iq_bar_arrive(&s_bar_cons[st]);
            }

            if (tile < n_tiles) {
                const int row0 = tile * 16 + r_m;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int nn = 0; nn < CTA_NT; ++nn) {
                    const int tok0 = mb_tok_base + nn * 8 + tok_c;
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
        }
    }
}

// ============================================================================
// Tier 3: k_iq_chunk_kernel (M >= 33, persistent SMEM double-buffered ring)
//   - CTA_NT = 8 (64 tokens) for 33 <= M <= 64 reads & decodes W ONCE instead of twice!
//   - CTA_NT = 4 (32 tokens) for M > 64.
//   - Omits xsum16 SMEM for !NEEDS_XS kinds so 2 CTAs/SM fit at CTA_NT = 8 on sm_86.
// ============================================================================
template <int KIND, int CTA_NT>
__global__ void __launch_bounds__(288, 2) k_iq_chunk_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int NS = 2;
    constexpr int CTA_TILES = 8;
    constexpr int CTA_TOK   = CTA_NT * 8;
    constexpr bool NEEDS_XS = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_IQ1_S ||
                               KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_M);
    constexpr int XS_TOK    = NEEDS_XS ? CTA_TOK : 1;

    struct StageSmem {
        uint2  xq[8][CTA_NT][32];
        float  sx[8][CTA_TOK];
        short4 xs[8][XS_TOK];
    };

    __shared__ StageSmem s_ring[NS];
    __shared__ uint64_t  s_bar_prod[NS];
    __shared__ uint64_t  s_bar_cons[NS];
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];

    const int tid  = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, 288);
    }
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int n_tiles    = (rows + 15) >> 4;
    const int n_groups   = cols >> 8;
    const int total_nt   = (m_pad + 7) >> 3;
    const int row_blocks = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int m_blocks   = (total_nt + CTA_NT - 1) / CTA_NT;
    const int n_units    = row_blocks * m_blocks;
    const int slab_b     = iq_slab_bytes(KIND);

    const size_t rb_bytes = static_cast<size_t>(CTA_TILES) * n_groups * slab_b;
    const int fit_rb = static_cast<int>(3500000ULL / (rb_bytes > 0 ? rb_bytes : 1ULL));
    const int stay   = min(row_blocks, max(1, fit_rb));
    const int band_sz = stay * m_blocks;
    bool bar_live = false;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        const int band     = u / band_sz;
        const int rem      = u % band_sz;
        const int stay_cur = min(stay, row_blocks - band * stay);
        const int mb       = rem / stay_cur;
        const int rb       = band * stay + (rem % stay_cur);

        const int rb_tile_base = rb * CTA_TILES;
        const int mb_nt_base   = mb * CTA_NT;
        const int mb_tok_base  = mb_nt_base * 8;

        __syncthreads();
        if (tid < NS) {
            if (bar_live) {
                iq_bar_inval(&s_bar_prod[tid]);
                iq_bar_inval(&s_bar_cons[tid]);
            }
            iq_bar_init(&s_bar_prod[tid], 32);
            iq_bar_init(&s_bar_cons[tid], 256);
            bar_live = true;
        }
        __syncthreads();

        if (wid == 8) {
            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                if (g >= NS) {
                    iq_bar_wait(&s_bar_cons[st], (cy - 1) & 1);
                }

                // 1) Copy xq: 8*CTA_NT rows of 256B = (128*CTA_NT) uint4
                constexpr int XQ_IT = 4 * CTA_NT;
                #pragma unroll
                for (int it = 0; it < XQ_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k32    = idx_u4 / (CTA_NT * 16);
                    const int rem_k  = idx_u4 - k32 * (CTA_NT * 16);
                    const int nt     = rem_k >> 4;
                    const int u4_in  = rem_k & 15;
                    const int g32    = g * 8 + k32;
                    const int g_nt   = mb_nt_base + nt;
                    const bool valid = (g_nt < total_nt);
                    const uint2* g_ptr = xq_u2 + (static_cast<size_t>(g32) * total_nt + (valid ? g_nt : 0)) * 32 + u4_in * 2;
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].xq[k32][nt][u4_in * 2]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 2) Copy sx32: 8 * CTA_TOK floats
                constexpr int SX_IT = CTA_NT / 2;
                #pragma unroll
                for (int it = 0; it < SX_IT; ++it) {
                    const int idx_u4 = it * 32 + lane;
                    const int k32    = idx_u4 / (CTA_TOK / 4);
                    const int t_off  = (idx_u4 % (CTA_TOK / 4)) * 4;
                    const int g32    = g * 8 + k32;
                    const int g_tok  = mb_tok_base + t_off;
                    const bool valid = (g_tok < m_pad);
                    const float* g_ptr = sx32 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].sx[k32][t_off]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 3) Copy xsum16 only when NEEDS_XS
                if constexpr (NEEDS_XS) {
                    constexpr int XS_IT = CTA_NT;
                    #pragma unroll
                    for (int it = 0; it < XS_IT; ++it) {
                        const int idx_u4 = it * 32 + lane;
                        const int k32    = idx_u4 / (CTA_TOK / 2);
                        const int t_off  = (idx_u4 % (CTA_TOK / 2)) * 2;
                        const int g32    = g * 8 + k32;
                        const int g_tok  = mb_tok_base + t_off;
                        const bool valid = (g_tok < m_pad);
                        const short4* g_ptr = xsum16 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                        const uint32_t s_addr = iq_smem_addr(&s_ring[st].xs[k32][t_off]);
                        iq_cp16_pred(s_addr, g_ptr, valid);
                    }
                }

                iq_cp_async_bar_arrive(&s_bar_prod[st]);
            }
        } else {
            const int tile = rb_tile_base + wid;
            const int r  = lane >> 2;
            const int c  = lane & 3;
            const int tok_c_off = 2 * c;

            float acc[CTA_NT][4];
            #pragma unroll
            for (int nn = 0; nn < CTA_NT; ++nn) {
                acc[nn][0] = 0.0f; acc[nn][1] = 0.0f;
                acc[nn][2] = 0.0f; acc[nn][3] = 0.0f;
            }

            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                iq_bar_wait(&s_bar_prod[st], cy & 1);

                if (tile < n_tiles) {
                    const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
                    #pragma unroll
                    for (int k32 = 0; k32 < 8; ++k32) {
                        const IqDecodedK32<KIND> dec = decode_k32_codes<KIND, DO_SMEM>(slab, k32, lane, r, c, s_grid);
                        #pragma unroll
                        for (int nn = 0; nn < CTA_NT; ++nn) {
                            const uint2 xv    = s_ring[st].xq[k32][nn][lane];
                            const int t_smem  = nn * 8 + tok_c_off;
                            const float sx0   = s_ring[st].sx[k32][t_smem];
                            const float sx1   = s_ring[st].sx[k32][t_smem + 1];
                            short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                            if constexpr (NEEDS_XS) {
                                xs0 = s_ring[st].xs[k32][t_smem];
                                xs1 = s_ring[st].xs[k32][t_smem + 1];
                            }
                            mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1,
                                                acc[nn][0], acc[nn][1], acc[nn][2], acc[nn][3]);
                        }
                    }
                }

                iq_bar_arrive(&s_bar_cons[st]);
            }

            if (tile < n_tiles) {
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                #pragma unroll
                for (int nn = 0; nn < CTA_NT; ++nn) {
                    const int tok0 = mb_tok_base + nn * 8 + tok_c_off;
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
        }
    }
}

// ============================================================================
// Internal launch_* wrappers (non-templated; see cuda/iq/common.cuh)
// n_ctas is computed by the caller (iq_dispatch.cu) exactly as in the
// original dispatch, preserving each branch's row/m-block formula.
// ============================================================================

template <int KIND, int CTA_NT>
static void launch_iq_chunk_full_mma_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int n_ctas, bool set_carveout, cudaStream_t stream
) {
    static bool s_carved = false;
    if (set_carveout && !s_carved) {
        cudaFuncSetAttribute(iq_chunk_full_mma_kernel<KIND, CTA_NT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carved = true;
    }
    iq_chunk_full_mma_kernel<KIND, CTA_NT><<<n_ctas, 288, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
}

template <int KIND>
static void launch_iq_chunk_full_mma_by_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int cta_nt, int n_ctas,
    bool set_carveout, cudaStream_t stream
) {
    switch (cta_nt) {
        case 4: launch_iq_chunk_full_mma_typed<KIND, 4>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, n_ctas, set_carveout, stream); break;
        case 8: launch_iq_chunk_full_mma_typed<KIND, 8>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, n_ctas, set_carveout, stream); break;
        default: break;
    }
}

void launch_iq_chunk_full_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int cta_nt,
    int n_ctas, bool set_carveout, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0: launch_iq_chunk_full_mma_by_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_Q2_0: launch_iq_chunk_full_mma_by_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_Q4K: launch_iq_chunk_full_mma_by_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ4_XS: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ3_XXS: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ3_S: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ1_S: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_Q2K: launch_iq_chunk_full_mma_by_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_Q3K: launch_iq_chunk_full_mma_by_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ2_XS: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ2_S: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        case IQ_KIND_IQ1_M: launch_iq_chunk_full_mma_by_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, set_carveout, stream); break;
        default: break;
    }
}

template <int KIND, int CTA_NT>
static void launch_k_iq_chunk_typed(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int n_ctas, cudaStream_t stream
) {
    k_iq_chunk_kernel<KIND, CTA_NT><<<n_ctas, 288, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
}

template <int KIND>
static void launch_k_iq_chunk_by_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int cta_nt, int n_ctas, cudaStream_t stream
) {
    switch (cta_nt) {
        case 4: launch_k_iq_chunk_typed<KIND, 4>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, n_ctas, stream); break;
        case 8: launch_k_iq_chunk_typed<KIND, 8>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, n_ctas, stream); break;
        default: break;
    }
}

void launch_k_iq_chunk(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int cta_nt,
    int n_ctas, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_Q8_0: launch_k_iq_chunk_by_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_Q2_0: launch_k_iq_chunk_by_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_Q4K: launch_k_iq_chunk_by_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ4_XS: launch_k_iq_chunk_by_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ2_XXS: launch_k_iq_chunk_by_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ3_XXS: launch_k_iq_chunk_by_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ3_S: launch_k_iq_chunk_by_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ1_S: launch_k_iq_chunk_by_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_Q2K: launch_k_iq_chunk_by_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_Q3K: launch_k_iq_chunk_by_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ2_XS: launch_k_iq_chunk_by_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ2_S: launch_k_iq_chunk_by_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        case IQ_KIND_IQ1_M: launch_k_iq_chunk_by_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, cta_nt, n_ctas, stream); break;
        default: break;
    }
}
