#include "decode_global_i8_48k.cuh"

// Phase 1B INT8 TC Global Q4_1 Attention kernels (sm_86).
//   - M=1..4:  Cfg<8,  4, 2, 4,  4>, HEAD_MODE=true,  2 CTAs/SM, o[12..15] in SMEM
//   - M=5..8:  Cfg<8,  8, 2, 2,  8>, HEAD_MODE=false, 2 CTAs/SM, o[14..15] in SMEM (lmem == 0)
//   - M=9..64 qualified (kv_group_size proves <=8 rows/grp, <=16 grps):
//              Cfg<8, 8, 2, 2, 16>, HEAD_MODE=false, 2 CTAs/SM, o[14..15] in SMEM (lmem == 0)
//   - M=9..64 fallback: Cfg<16,16, 4, 2, 64>, HEAD_MODE=false, 1 CTA/SM, o[14..15] in SMEM
//              (lmem == 0, 16 rows/CTA halves KV HBM reads at M=16/32/64 vs 8 rows/CTA).
// Both QK h==0 and PV IMMA use C={0,0,0,0} (zero mq_s register cost, exact integer dot).

template <int CW, int ROW_CAP, int STG, int OT_TILES, int MAX_G, bool HEAD_MODE, int ALD = 2>
__global__ void __launch_bounds__(
    gi48::Cfg<CW, ROW_CAP, STG, OT_TILES, MAX_G, ALD>::THREADS,
    gi48::Cfg<CW, ROW_CAP, STG, OT_TILES, MAX_G, ALD>::MIN_BLOCKS
)
gqa16_global_i8_48k_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float k_mul
) {
    using C = gi48::Cfg<CW, ROW_CAP, STG, OT_TILES, MAX_G, ALD>;
    static_assert(!HEAD_MODE || (CW == 8 && ROW_CAP == 4), "HEAD_MODE requires CW=8, ROW_CAP=4");
    extern __shared__ __align__(128) char sm[];
    const uint32_t s_base = attn_smem_addr(sm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        gi48::build_plan<ROW_CAP, MAX_G>(reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN), meta, M, gridDim.x);
        gi48::sts_u32(s_base + C::OFF_CTX + 36, (uint32_t)blockIdx.x);
    }
    __syncthreads();
    bool bar_live = false;

    for (; gi48::lds_i32(s_base + C::OFF_CTX + 36) < reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN)->total_split_units; ) {
        if (tid == 0) {
            auto* s_ctx  = reinterpret_cast<int*>(sm + C::OFF_CTX);
            auto* s_plan = reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN);
            auto* s_full = reinterpret_cast<uint64_t*>(sm + C::OFF_BARS);
            const int uid = s_ctx[9];
            int grp_i = 0;
            for (int i = 0; i < s_plan->n_grps; ++i)
                if (uid < s_plan->grp_split0[i] + s_plan->grp_n_splits[i] * GL_N_HEAD_KV) { grp_i = i; break; }
            const int n_splits = s_plan->grp_n_splits[grp_i];
            const int local_u  = uid - s_plan->grp_split0[grp_i];
            const int hkv = local_u / n_splits, split = local_u - hkv * n_splits;
            const int grp_nt = s_plan->grp_n_tiles[grp_i];
            const int t_per = (grp_nt + n_splits - 1) / n_splits;
            const int t_lo = split * t_per;
            const int t_hi = (t_lo + t_per < grp_nt) ? (t_lo + t_per) : grp_nt;
            s_ctx[0] = s_plan->grp_page_off[grp_i]; s_ctx[1] = s_plan->grp_k_hi[grp_i];
            s_ctx[2] = t_lo; s_ctx[3] = (t_hi > t_lo) ? (t_hi - t_lo) : 0;
            s_ctx[4] = s_plan->grp_row_off[grp_i]; s_ctx[5] = s_plan->grp_n_rows[grp_i];
            s_ctx[6] = hkv; s_ctx[7] = n_splits; s_ctx[8] = uid;
            if (bar_live) {
                #pragma unroll
                for (int s = 0; s < STG; ++s) {
                    gi48::bar_inval_a(attn_smem_addr(&s_full[s]));
                    gi48::bar_inval_a(attn_smem_addr(&s_full[STG + s]));
                }
            }
            #pragma unroll
            for (int s = 0; s < STG; ++s) {
                gi48::bar_init(&s_full[s], C::THREADS_LD);
                gi48::bar_init(&s_full[STG + s], CW);
            }
            bar_live = true;
        }
        __syncthreads();

        if (warp >= CW) {
            auto* s_ctx  = reinterpret_cast<int*>(sm + C::OFF_CTX);
            auto* s_full = reinterpret_cast<uint64_t*>(sm + C::OFF_BARS);
            const int ld_warp = warp - CW;
            const int n_loop = s_ctx[3], t_lo = s_ctx[2], p_off = s_ctx[0], k_hi = s_ctx[1], hkv = s_ctx[6];
            int slot = 0;
            #pragma unroll 1
            for (int it = 0; it < n_loop; ++it) {
                gi48::load_and_widen_tile32<STG, ALD>(
                    sm + C::OFF_T8 + slot * gi48::T8_BYTES,
                    reinterpret_cast<uint32_t*>(sm + C::OFF_VMC),
                    &s_full[STG + slot], &s_full[slot],
                    kv_pool, page_tbl, p_off, layer_idx, n_layers, hkv,
                    t_lo + it, k_hi, k_mul, ld_warp, lane, it
                );
                if (++slot == STG) slot = 0;
            }
        } else {
            // Pack HEAD_MODE state: [3:0]=row_w, [6:4]=wpr, [9:8]=j_sub, [12]=active, [19:16]=jmask.
            uint32_t hst;
            {
                const int n_rows = gi48::lds_i32(s_base + C::OFF_CTX + 20);
                int row_w = warp, wpr = 1, j_sub = 0;
                if constexpr (HEAD_MODE) {
                    if (n_rows <= 2) { wpr = 4; row_w = warp >> 2; j_sub = warp & 3; }
                    else             { wpr = 2; row_w = warp >> 1; j_sub = warp & 1; }
                }
                const uint32_t active = (row_w < n_rows) ? 1u : 0u;
                const uint32_t jmask = (wpr == 1) ? 0xFu : (wpr == 2) ? (j_sub ? 0xCu : 0x3u) : (1u << j_sub);
                hst = (uint32_t)row_w | ((uint32_t)wpr << 4) | ((uint32_t)j_sub << 8) | (active << 12) | (jmask << 16);
                if constexpr (HEAD_MODE) if (lane == 0) gi48::sts_u32(s_base + C::OFF_CTX + 40 + warp * 4, hst);
            }
            const int g = lane >> 2, t = lane & 3;
            if ((hst & (1u << 12)) && (!HEAD_MODE || ((hst >> 8) & 3u) == 0u)) {
                [[maybe_unused]] const int row_w = (int)(hst & 0xFu);
                const int q_row = reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN)->row_idx[gi48::lds_i32(s_base + C::OFF_CTX + 16) + row_w];
                const TokenMeta tm_q = meta[q_row];
                const int qkh = (tm_q.tree_base_kv >= 0) ? tm_q.kv_len : ((tm_q.kv_pos + 1 < tm_q.kv_len) ? (tm_q.kv_pos + 1) : tm_q.kv_len);
                const int qfe = (tm_q.tree_base_kv >= 0) ? ((tm_q.tree_base_kv < tm_q.kv_len) ? tm_q.tree_base_kv : tm_q.kv_len) : qkh;
                if (lane == 0) {
                    reinterpret_cast<TokenMeta*>(sm + C::OFF_TM)[row_w] = tm_q;
                    gi48::sts_u2(s_base + C::OFF_QI + row_w * 8, make_uint2((uint32_t)qkh, (uint32_t)qfe));
                }
                __half2 sq[2]; uint32_t qw[4][4];
                const int hkv = gi48::lds_i32(s_base + C::OFF_CTX + 24);
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const half* q_ptr = Q + ((size_t)q_row * GL_N_HEAD + hkv * 16 + g + a * 8) * GL_HEAD_DIM;
                    float qv[8][4], am = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint2 u = *reinterpret_cast<const uint2*>(q_ptr + i * 16 + t * 4);
                        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                        qv[i][0] = f0.x; qv[i][1] = f0.y; qv[i][2] = f1.x; qv[i][3] = f1.y;
                        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    sq[a] = fa8_dup((am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f);
                    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qw[i >> 1][a + 2 * (i & 1)] =
                            ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][0] * inv))) |
                            ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][1] * inv)) << 8) |
                            ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][2] * inv)) << 16) |
                            ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][3] * inv)) << 24);
                    }
                }
                const uint32_t qp_a = s_base + C::OFF_Q + row_w * 2048 + lane * 16;
                #pragma unroll
                for (int s = 0; s < 4; ++s) gi48::sts_u4(qp_a + s * 512, make_uint4(qw[s][0], qw[s][1], qw[s][2], qw[s][3]));
                if (t == 0) gi48::sts_u2(s_base + C::OFF_SQ + (row_w * 8 + g) * 8, make_uint2(fa8_hu(sq[0]), fa8_hu(sq[1])));
            }
            if constexpr (HEAD_MODE) asm volatile("bar.sync 2, 256;\n" ::: "memory");
            else __syncwarp();

            gi48::sts_f4(s_base + C::OFF_LO + tid * 16, make_float4(0.0f, 0.0f, -1e37f, -1e37f));
            const uint32_t s_ot_a = s_base + C::OFF_OT + tid * (OT_TILES * 16);
            #pragma unroll
            for (int k = 0; k < OT_TILES; ++k) gi48::sts_f4(s_ot_a + k * 16, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            float o[C::REG_N][4];
            #pragma unroll
            for (int n = 0; n < C::REG_N; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

            int slot = 0;
            #pragma unroll 1
            for (int it = 0; it < gi48::lds_i32(s_base + C::OFF_CTX + 12); ++it) {
                gi48::bar_wait_a(s_base + C::OFF_BARS + slot * 8, (uint32_t)((it / STG) & 1));
                const uint32_t row_w = hst & 0xFu;
                const uint2 qi = gi48::lds_u2(s_base + C::OFF_QI + row_w * 8);
                const int tk0 = (gi48::lds_i32(s_base + C::OFF_CTX + 8) + it) * gi48::TILE;

                if ((hst & (1u << 12)) && tk0 < (int)qi.x) {
                    const uint32_t t8_a = s_base + C::OFF_T8 + slot * gi48::T8_BYTES;
                    const uint32_t qp_a = s_base + C::OFF_Q + row_w * 2048 + lane * 16;
                    const uint32_t jmask = (hst >> 16) & 0xFu;
                    __half2 sc[4][2];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!(jmask & (1u << j))) {
                            const uint32_t neg_inf = 0xfbfffbffu;
                            sc[j][0] = *reinterpret_cast<const __half2*>(&neg_inf);
                            sc[j][1] = *reinterpret_cast<const __half2*>(&neg_inf);
                            continue;
                        }
                        uint32_t c_acc[4];
                        #pragma unroll 1
                        for (int h = 0; h < 2; ++h) {
                            const uint4 b = gi48::lds_u4(t8_a + g * 128 + ((g ^ h) & 1) * 64 + (j * 64 + t) * 16);
                            {
                                const uint4 u = gi48::lds_u4(qp_a + h * 1024);
                                if (h == 0) asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                                    : "=r"(c_acc[0]), "=r"(c_acc[1]), "=r"(c_acc[2]), "=r"(c_acc[3])
                                    : "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "r"(b.x), "r"(b.y));
                                else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(c_acc[0]), "+r"(c_acc[1]), "+r"(c_acc[2]), "+r"(c_acc[3])
                                    : "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "r"(b.x), "r"(b.y));
                            }
                            {
                                const uint4 v = gi48::lds_u4(qp_a + h * 1024 + 512);
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(c_acc[0]), "+r"(c_acc[1]), "+r"(c_acc[2]), "+r"(c_acc[3])
                                    : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(b.z), "r"(b.w));
                            }
                        }
                        const float ka = __uint_as_float(gi48::lds_u32(t8_a + gi48::T8_K_OFF + (j * 8 + 2 * t) * 8));
                        const float kb = __uint_as_float(gi48::lds_u32(t8_a + gi48::T8_K_OFF + (j * 8 + 2 * t + 1) * 8));
                        sc[j][0] = __floats2half2_rn((float)(int32_t)c_acc[0] * ka, (float)(int32_t)c_acc[1] * kb);
                        sc[j][1] = __floats2half2_rn((float)(int32_t)c_acc[2] * ka, (float)(int32_t)c_acc[3] * kb);
                    }

                    const bool full_vis = (tk0 + gi48::TILE <= (int)qi.y);
                    uint32_t seen_mask = 0u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) if (jmask & (1u << j)) seen_mask |= (3u << (2 * j));
                    bool any_vis = full_vis;
                    if (!full_vis) {
                        const TokenMeta& tm_ref = reinterpret_cast<const TokenMeta*>(sm + C::OFF_TM)[row_w];
                        uint32_t vis = 0u;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (!(jmask & (1u << j))) continue;
                            const int k0 = tk0 + 8 * j + 2 * t;
                            const bool s0 = key_visible(tm_ref, k0, 0), s1 = key_visible(tm_ref, k0 + 1, 0);
                            const uint32_t seen = (s0 ? 0xffffu : 0u) | (s1 ? 0xffff0000u : 0u);
                            if (s0) vis |= (1u << (2 * j));
                            if (s1) vis |= (1u << (2 * j + 1));
                            const uint32_t h0 = (fa8_hu(sc[j][0]) & seen) | (0xfbfffbffu & ~seen);
                            const uint32_t h1 = (fa8_hu(sc[j][1]) & seen) | (0xfbfffbffu & ~seen);
                            sc[j][0] = *reinterpret_cast<const __half2*>(&h0);
                            sc[j][1] = *reinterpret_cast<const __half2*>(&h1);
                        }
                        seen_mask = vis; any_vis = __any_sync(0xffffffffu, seen_mask != 0u);
                    }

                    if (any_vis) {
                        const uint32_t vs_a = t8_a + gi48::T8_V_OFF + t * 16;
                        float sv = 0x1p-6f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t sm_j = (((seen_mask >> (2 * j)) & 1u ? 0xffffu : 0u) | ((seen_mask >> (2 * j + 1)) & 1u ? 0xffff0000u : 0u));
                            const uint32_t vv = gi48::lds_u32(vs_a + j * 4) & sm_j;
                            sv = fmaxf(sv, fa8_hmaxf(*reinterpret_cast<const __half2*>(&vv)));
                        }
                        float mx[2];
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) mx[r] = fa8_hmaxf(__hmax2(__hmax2(sc[0][r], sc[1][r]), __hmax2(sc[2][r], sc[3][r])));
                        #pragma unroll
                        for (int off = 1; off < 4; off <<= 1) {
                            mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], off));
                            mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], off));
                            sv    = fmaxf(sv,    __shfl_xor_sync(0xffffffffu, sv,    off));
                        }

                        uint32_t P[4]; float ref[2], lt[2];
                        {
                            const __half2 z = fa8_dup(__fdividef(254.0f, sv));
                            const uint32_t sq0_u = gi48::lds_u32(s_base + C::OFF_SQ + (row_w * 16 + g * 2 + 0) * 4);
                            const uint32_t sq1_u = gi48::lds_u32(s_base + C::OFF_SQ + (row_w * 16 + g * 2 + 1) * 4);
                            const __half2 sq_r0 = *reinterpret_cast<const __half2*>(&sq0_u);
                            const __half2 sq_r1 = *reinterpret_cast<const __half2*>(&sq1_u);
                            const __half mh0 = __float2half_rd(-(fmaxf(mx[0], -60000.0f) * __half2float(__low2half(sq_r0))));
                            const __half mh1 = __float2half_rd(-(fmaxf(mx[1], -60000.0f) * __half2float(__low2half(sq_r1))));
                            const __half2 md0 = __halves2half2(mh0, mh0), md1 = __halves2half2(mh1, mh1);
                            const uint32_t wpr = (hst >> 4) & 7u;
                            __half2 l0 = fa8_dup(0.0f), l1 = fa8_dup(0.0f);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t sm_j = (((seen_mask >> (2 * j)) & 1u ? 0xffffu : 0u) | ((seen_mask >> (2 * j + 1)) & 1u ? 0xffff0000u : 0u));
                                const uint32_t vv = gi48::lds_u32(vs_a + j * 4) & sm_j;
                                const __half2 w = __hmul2(*reinterpret_cast<const __half2*>(&vv), z);
                                const float d0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f;
                                const float d1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
                                const __half2 d = __floats2half2_rn(d0 > -0.25f ? d0 : -0.25f, d1 > -0.25f ? d1 : -0.25f);
                                __half2 p0 = fa8_h2ex2(__hfma2(sc[j][0], sq_r0, md0));
                                __half2 p1 = fa8_h2ex2(__hfma2(sc[j][1], sq_r1, md1));
                                if (!full_vis || (wpr > 1)) {
                                    const uint32_t pu0 = fa8_hu(p0) & sm_j, pu1 = fa8_hu(p1) & sm_j;
                                    p0 = *reinterpret_cast<const __half2*>(&pu0);
                                    p1 = *reinterpret_cast<const __half2*>(&pu1);
                                }
                                l0 = __hadd2(l0, p0); l1 = __hadd2(l1, p1);
                                const uint32_t rb0 = fa8_hu(__hadd2(__hfma2(p0, w, d), fa8_dup(1024.0f)));
                                const uint32_t rb1 = fa8_hu(__hadd2(__hfma2(p1, w, d), fa8_dup(1024.0f)));
                                const uint32_t b0 = (full_vis && wpr == 1) ? rb0 : (rb0 & sm_j);
                                const uint32_t b1 = (full_vis && wpr == 1) ? rb1 : (rb1 & sm_j);
                                if (j & 1) { P[(j & 2) + 0] = __byte_perm(P[(j & 2) + 0], b0, 0x6420u); P[(j & 2) + 1] = __byte_perm(P[(j & 2) + 1], b1, 0x6420u); }
                                else       { P[(j & 2) + 0] = b0; P[(j & 2) + 1] = b1; }
                            }
                            ref[0] = -__half2float(mh0); ref[1] = -__half2float(mh1);
                            const float2 fl0 = __half22float2(l0), fl1 = __half22float2(l1);
                            lt[0] = fl0.x + fl0.y; lt[1] = fl1.x + fl1.y;
                        }

                        float f_s[2], al[2]; bool move = false;
                        float4 ml_v = gi48::lds_f4(s_base + C::OFF_LO + tid * 16);
                        { const float m = fmaxf(ml_v.z, ref[0]), be = gi48::ex2(ref[0] - m); move |= (m != ml_v.z); al[0] = gi48::ex2(ml_v.z - m); ml_v.x = fmaf(ml_v.x, al[0], lt[0] * be); ml_v.z = m; f_s[0] = be * sv * (1.0f / 65024.0f); }
                        { const float m = fmaxf(ml_v.w, ref[1]), be = gi48::ex2(ref[1] - m); move |= (m != ml_v.w); al[1] = gi48::ex2(ml_v.w - m); ml_v.y = fmaf(ml_v.y, al[1], lt[1] * be); ml_v.w = m; f_s[1] = be * sv * (1.0f / 65024.0f); }
                        gi48::sts_f4(s_base + C::OFF_LO + tid * 16, ml_v);
                        const bool do_scale = __any_sync(0xffffffffu, move);
                        if (do_scale) {
                            #pragma unroll
                            for (int n = 0; n < C::REG_N; ++n)
                                #pragma unroll
                                for (int e = 0; e < 4; ++e) o[n][e] *= al[e >> 1];
                        }

                        const uint32_t v8_a = t8_a + gi48::T8_V_OFF_B;
                        #pragma unroll
                        for (int n = 0; n < C::REG_N; ++n) {
                            const int d = n * 8 + g;
                            const uint2 v = gi48::lds_u2(v8_a + (d * 4 + (t ^ (d & 3))) * 8);
                            uint32_t c_pv[4];
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                                : "=r"(c_pv[0]), "=r"(c_pv[1]), "=r"(c_pv[2]), "=r"(c_pv[3])
                                : "r"(P[0]), "r"(P[1]), "r"(P[2]), "r"(P[3]), "r"(v.x), "r"(v.y));
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) o[n][e] = fmaf((float)(int32_t)c_pv[e], f_s[e >> 1], o[n][e]);
                        }
                        #pragma unroll
                        for (int n = C::REG_N; n < 16; ++n) {
                            const int d = n * 8 + g;
                            const uint2 v = gi48::lds_u2(v8_a + (d * 4 + (t ^ (d & 3))) * 8);
                            uint32_t c_pv[4];
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                                : "=r"(c_pv[0]), "=r"(c_pv[1]), "=r"(c_pv[2]), "=r"(c_pv[3])
                                : "r"(P[0]), "r"(P[1]), "r"(P[2]), "r"(P[3]), "r"(v.x), "r"(v.y));
                            float4 ot = gi48::lds_f4(s_ot_a + (n - C::REG_N) * 16);
                            if (do_scale) { ot.x *= al[0]; ot.y *= al[0]; ot.z *= al[1]; ot.w *= al[1]; }
                            ot.x = fmaf((float)(int32_t)c_pv[0], f_s[0], ot.x);
                            ot.y = fmaf((float)(int32_t)c_pv[1], f_s[0], ot.y);
                            ot.z = fmaf((float)(int32_t)c_pv[2], f_s[1], ot.z);
                            ot.w = fmaf((float)(int32_t)c_pv[3], f_s[1], ot.w);
                            gi48::sts_f4(s_ot_a + (n - C::REG_N) * 16, ot);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) gi48::bar_arrive_a(s_base + C::OFF_BARS + (STG + slot) * 8);
                if (++slot == STG) slot = 0;
            }

            const bool active = (hst & (1u << 12)) != 0u;
            [[maybe_unused]] const int row_w = (int)(hst & 0xFu);
            const float4 ml_fin = gi48::lds_f4(s_base + C::OFF_LO + tid * 16);
            float L_acc[2] = { ml_fin.x, ml_fin.y }, M_acc[2] = { ml_fin.z, ml_fin.w };
            if (active) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const bool any = (M_acc[r] > -1e20f);
                    L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 1)) : 0.0f;
                    L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 2)) : 0.0f;
                    if (!any) M_acc[r] = -1e37f;
                }
            }
            if constexpr (HEAD_MODE) {
                const uint32_t eh = gi48::lds_u32(s_base + C::OFF_CTX + 40 + (threadIdx.x >> 5) * 4);
                const bool act = (eh & (1u << 12)) != 0u;
                const int rw = (int)(eh & 0xFu), wpr = (int)((eh >> 4) & 7u), j_sub = (int)((eh >> 8) & 3u);
                const int gl = (threadIdx.x & 31) >> 2, tl = threadIdx.x & 3;
                const uint32_t s_ml_a = s_base + C::OFF_T8, s_wm_a = s_ml_a + 1024, s_o_a = s_ml_a + 2048;
                if (act && tl == 0) {
                    gi48::sts_u2(s_ml_a + ((rw * wpr + j_sub) * 16 + gl) * 8, make_uint2(__float_as_uint(M_acc[0]), __float_as_uint(L_acc[0])));
                    gi48::sts_u2(s_ml_a + ((rw * wpr + j_sub) * 16 + gl + 8) * 8, make_uint2(__float_as_uint(M_acc[1]), __float_as_uint(L_acc[1])));
                }
                asm volatile("bar.sync 2, 256;\n" ::: "memory");
                if (act) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int h_loc = gl + r * 8; float mx = -1e37f;
                        for (int s = 0; s < wpr; ++s) {
                            const uint2 u = gi48::lds_u2(s_ml_a + ((rw * wpr + s) * 16 + h_loc) * 8);
                            const float m = __uint_as_float(u.x), l = __uint_as_float(u.y);
                            if (l > 0.0f && m > mx) mx = m;
                        }
                        float ls = 0.0f, wme = 0.0f;
                        if (mx > -1e20f) {
                            for (int s = 0; s < wpr; ++s) {
                                const uint2 u = gi48::lds_u2(s_ml_a + ((rw * wpr + s) * 16 + h_loc) * 8);
                                const float m = __uint_as_float(u.x), l = __uint_as_float(u.y);
                                if (l > 0.0f) ls += l * gi48::ex2(m - mx);
                            }
                            wme = (L_acc[r] > 0.0f) ? gi48::ex2(M_acc[r] - mx) : 0.0f;
                        }
                        if (j_sub == 0 && gi48::lds_i32(s_base + C::OFF_CTX + 28) != 1 && tl == 0)
                            reinterpret_cast<float2*>(part_L)[((size_t)gi48::lds_i32(s_base + C::OFF_CTX + 32) * ROW_CAP + rw) * 16 + h_loc] = make_float2(mx, ls);
                        if (tl == 0) gi48::sts_u2(s_wm_a + ((rw * wpr + j_sub) * 16 + h_loc) * 8, make_uint2(__float_as_uint(wme), __float_as_uint((ls > 0.0f) ? (1.0f / ls) : 0.0f)));
                    }
                }
                asm volatile("bar.sync 2, 256;\n" ::: "memory");
                auto* s_ctx = reinterpret_cast<int*>(sm + C::OFF_CTX);
                auto* s_plan = reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN);
                #pragma unroll
                for (int n0 = 0; n0 < 16; n0 += 2) {
                    if (act) {
                        const float w0 = __uint_as_float(gi48::lds_u32(s_wm_a + ((rw * wpr + j_sub) * 16 + gl) * 8));
                        const float w1 = __uint_as_float(gi48::lds_u32(s_wm_a + ((rw * wpr + j_sub) * 16 + gl + 8) * 8));
                        const uint32_t d_a = s_o_a + ((rw * wpr + j_sub) * 16) * 64;
                        #pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int n = n0 + k;
                            float4 val = (n < C::REG_N) ? make_float4(o[n < C::REG_N ? n : 0][0], o[n < C::REG_N ? n : 0][1], o[n < C::REG_N ? n : 0][2], o[n < C::REG_N ? n : 0][3])
                                                        : gi48::lds_f4(s_ot_a + (n - C::REG_N) * 16);
                            gi48::sts_u2(d_a + ((gl * 16) + k * 8 + 2 * tl) * 4, make_uint2(__float_as_uint(val.x * w0), __float_as_uint(val.y * w0)));
                            gi48::sts_u2(d_a + (((gl + 8) * 16) + k * 8 + 2 * tl) * 4, make_uint2(__float_as_uint(val.z * w1), __float_as_uint(val.w * w1)));
                        }
                    }
                    asm volatile("bar.sync 2, 256;\n" ::: "memory");
                    if (act && j_sub == 0) {
                        const int q_row = s_plan->row_idx[s_ctx[4] + rw];
                        const float inv0 = __uint_as_float(gi48::lds_u32(s_wm_a + ((rw * wpr) * 16 + gl) * 8 + 4));
                        const float inv1 = __uint_as_float(gi48::lds_u32(s_wm_a + ((rw * wpr) * 16 + gl + 8) * 8 + 4));
                        #pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int n = n0 + k; float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                            for (int s = 0; s < wpr; ++s) {
                                const uint32_t sr_a = s_o_a + ((rw * wpr + s) * 16) * 64;
                                const uint2 u0 = gi48::lds_u2(sr_a + ((gl * 16) + k * 8 + 2 * tl) * 4);
                                const uint2 u1 = gi48::lds_u2(sr_a + (((gl + 8) * 16) + k * 8 + 2 * tl) * 4);
                                v0 += __uint_as_float(u0.x); v1 += __uint_as_float(u0.y);
                                v2 += __uint_as_float(u1.x); v3 += __uint_as_float(u1.y);
                            }
                            if (s_ctx[7] == 1) {
                                half* d0 = out + ((size_t)q_row * GL_N_HEAD + s_ctx[6] * 16 + gl) * GL_HEAD_DIM;
                                reinterpret_cast<half2*>(d0 + n * 8)[tl] = __floats2half2_rn(v0 * inv0, v1 * inv0);
                                reinterpret_cast<half2*>(d0 + 8 * GL_HEAD_DIM + n * 8)[tl] = __floats2half2_rn(v2 * inv1, v3 * inv1);
                            } else {
                                const size_t base_h = ((size_t)s_ctx[8] * ROW_CAP + rw) * 16;
                                float* pO0 = part_O + (base_h + gl) * GL_HEAD_DIM;
                                pO0[n * 8 + 2 * tl + 0] = v0 * inv0; pO0[n * 8 + 2 * tl + 1] = v1 * inv0;
                                pO0[8 * GL_HEAD_DIM + n * 8 + 2 * tl + 0] = v2 * inv1; pO0[8 * GL_HEAD_DIM + n * 8 + 2 * tl + 1] = v3 * inv1;
                            }
                        }
                    }
                    asm volatile("bar.sync 2, 256;\n" ::: "memory");
                }
            } else if (active) {
                auto* s_ctx = reinterpret_cast<int*>(sm + C::OFF_CTX);
                auto* s_plan = reinterpret_cast<gi48::Plan<MAX_G>*>(sm + C::OFF_PLAN);
                const int q_row = s_plan->row_idx[s_ctx[4] + row_w];
                const float inv0 = (L_acc[0] > 0.0f) ? (1.0f / L_acc[0]) : 0.0f;
                const float inv1 = (L_acc[1] > 0.0f) ? (1.0f / L_acc[1]) : 0.0f;
                if (s_ctx[7] == 1) {
                    half* d0 = out + ((size_t)q_row * GL_N_HEAD + s_ctx[6] * 16 + g) * GL_HEAD_DIM;
                    half* d1 = d0 + 8 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int n = 0; n < C::REG_N; ++n) {
                        reinterpret_cast<half2*>(d0 + n * 8)[t] = __floats2half2_rn(o[n][0] * inv0, o[n][1] * inv0);
                        reinterpret_cast<half2*>(d1 + n * 8)[t] = __floats2half2_rn(o[n][2] * inv1, o[n][3] * inv1);
                    }
                    #pragma unroll
                    for (int n = C::REG_N; n < 16; ++n) {
                        const float4 ot = gi48::lds_f4(s_ot_a + (n - C::REG_N) * 16);
                        reinterpret_cast<half2*>(d0 + n * 8)[t] = __floats2half2_rn(ot.x * inv0, ot.y * inv0);
                        reinterpret_cast<half2*>(d1 + n * 8)[t] = __floats2half2_rn(ot.z * inv1, ot.w * inv1);
                    }
                } else {
                    const size_t base_h = ((size_t)s_ctx[8] * ROW_CAP + row_w) * 16;
                    float* pO0 = part_O + (base_h + g) * GL_HEAD_DIM;
                    float* pO1 = pO0 + 8 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int n = 0; n < C::REG_N; ++n) {
                        pO0[n * 8 + 2 * t + 0] = o[n][0] * inv0; pO0[n * 8 + 2 * t + 1] = o[n][1] * inv0;
                        pO1[n * 8 + 2 * t + 0] = o[n][2] * inv1; pO1[n * 8 + 2 * t + 1] = o[n][3] * inv1;
                    }
                    #pragma unroll
                    for (int n = C::REG_N; n < 16; ++n) {
                        const float4 ot = gi48::lds_f4(s_ot_a + (n - C::REG_N) * 16);
                        pO0[n * 8 + 2 * t + 0] = ot.x * inv0; pO0[n * 8 + 2 * t + 1] = ot.y * inv0;
                        pO1[n * 8 + 2 * t + 0] = ot.z * inv1; pO1[n * 8 + 2 * t + 1] = ot.w * inv1;
                    }
                    if (t == 0) {
                        reinterpret_cast<float2*>(part_L)[base_h + g]     = make_float2(M_acc[0], L_acc[0]);
                        reinterpret_cast<float2*>(part_L)[base_h + g + 8] = make_float2(M_acc[1], L_acc[1]);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) gi48::sts_u32(s_base + C::OFF_CTX + 36, (uint32_t)(gi48::lds_i32(s_base + C::OFF_CTX + 36) + gridDim.x));
        __syncthreads();
    }
}

template <int ROW_CAP, int MAX_G>
__global__ void __launch_bounds__(320, 2)
gqa16_global_i8_48k_combine_kernel(
    const TokenMeta* __restrict__ meta,
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int plan_grid
) {
    extern __shared__ __align__(128) char csm[];
    auto* plan = reinterpret_cast<gi48::Plan<MAX_G>*>(csm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) gi48::build_plan<ROW_CAP, MAX_G>(plan, meta, M, plan_grid);
    __syncthreads();
    if (!plan->any_split) return;
    int n_combine = 0;
    for (int i = 0; i < plan->n_grps; ++i)
        if (plan->grp_n_splits[i] > 1) n_combine += plan->grp_n_rows[i] * GL_N_HEAD_KV;
    for (int cid = blockIdx.x; cid < n_combine; cid += gridDim.x) {
        int rem = cid, grp_i = 0;
        for (int i = 0; i < plan->n_grps; ++i) {
            if (plan->grp_n_splits[i] <= 1) continue;
            const int cnt = plan->grp_n_rows[i] * GL_N_HEAD_KV;
            if (rem < cnt) { grp_i = i; break; }
            rem -= cnt;
        }
        const int n_rows = plan->grp_n_rows[grp_i], hkv = rem / n_rows, local_r = rem - hkv * n_rows;
        const int q_row = plan->row_idx[plan->grp_row_off[grp_i] + local_r];
        const int n_splits = plan->grp_n_splits[grp_i], uid0 = plan->grp_split0[grp_i] + hkv * n_splits;
        for (int wh = warp; wh < 16; wh += 10) {
            float m_max = -1e37f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float2 ml = reinterpret_cast<const float2*>(part_L)[((size_t)(uid0 + sp) * ROW_CAP + local_r) * 16 + wh];
                if (ml.y > 0.0f && ml.x > m_max) m_max = ml.x;
            }
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f); float w_sum = 0.0f;
            if (m_max > -1e20f) {
                for (int sp = 0; sp < n_splits; ++sp) {
                    const size_t base_h = ((size_t)(uid0 + sp) * ROW_CAP + local_r) * 16 + wh;
                    const float2 ml = reinterpret_cast<const float2*>(part_L)[base_h];
                    if (ml.y <= 0.0f) continue;
                    const float w = ml.y * gi48::ex2(ml.x - m_max);
                    const float4 v = reinterpret_cast<const float4*>(part_O + base_h * GL_HEAD_DIM)[lane];
                    acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y);
                    acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
                    w_sum += w;
                }
            }
            const float inv = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
            const half2 h01 = __floats2half2_rn(acc.x * inv, acc.y * inv), h23 = __floats2half2_rn(acc.z * inv, acc.w * inv);
            reinterpret_cast<uint2*>(out + ((size_t)q_row * GL_N_HEAD + hkv * 16 + wh) * GL_HEAD_DIM)[lane] =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
}

void global_i8_48k_configure_attrs(int* out_smem_bytes, int* out_active_blocks) {
    using C4   = gi48::Cfg<8, 4, 2, 4, 4, 2>;
    using C8   = gi48::Cfg<8, 8, 2, 2, 8, 2>;
    using C8_16 = gi48::Cfg<8, 8, 2, 2, 16, 2>;
    using C16  = gi48::Cfg<16, 16, 4, 2, 64, 4>;
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 4, 2, 4, 4, true, 2>,   cudaFuncAttributeMaxDynamicSharedMemorySize, C4::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 4, 2, 4, 4, true, 2>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 8, 2, 2, 8, false, 2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, C8::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 8, 2, 2, 8, false, 2>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 8, 2, 2, 16, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C8_16::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<8, 8, 2, 2, 16, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<16, 16, 4, 2, 64, false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, C16::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_48k_kernel<16, 16, 4, 2, 64, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int occ4 = 0, occ8 = 0, occ8_16 = 0, occ16 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ4,    gqa16_global_i8_48k_kernel<8, 4, 2, 4, 4, true, 2>,   C4::THREADS,   C4::SMEM_BYTES);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ8,    gqa16_global_i8_48k_kernel<8, 8, 2, 2, 8, false, 2>,  C8::THREADS,   C8::SMEM_BYTES);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ8_16, gqa16_global_i8_48k_kernel<8, 8, 2, 2, 16, false, 2>, C8_16::THREADS, C8_16::SMEM_BYTES);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16,   gqa16_global_i8_48k_kernel<16, 16, 4, 2, 64, false, 4>, C16::THREADS, C16::SMEM_BYTES);
    if (out_smem_bytes) *out_smem_bytes = C8::SMEM_BYTES;
    if (out_active_blocks) {
        const int occ_2cta = (occ4 < occ8) ? occ4 : occ8;
        *out_active_blocks = (occ16 >= 1 && occ8_16 >= 2) ? ((occ_2cta < occ8_16) ? occ_2cta : occ8_16) : 0;
    }
}

void launch_gqa16_global_i8_48k(
    const half* Q, const uint8_t* kv_pool, const int32_t* page_tbl, const TokenMeta* meta,
    float* part_O, float* part_L, half* out,
    int grid_sms, int M, int kv_group_size, int layer_idx, int n_layers, float kq_scale, cudaStream_t stream
) {
    const float k_mul = kq_scale * FA8_LOG2E;
    // n_grps <= M always (one group per row at most), so MAX_G=8 covers M<=8.
    const bool use_c8 = (M > 4 && M <= 8);
    // 2-CTA/SM M=9..64: kv_group_size proves <=8 rows/group and <=16 groups
    // under ROW_CAP=8 (see build_plan comment in decode_global_i8_48k.cuh).
    // Negative counts 8-row groups (kv_groups.rs ROWS_PER_GROUP=8, rounded up).
    // Single-sequence M=13..15 now report kv_group_size == M, so they do not
    // match any arm below and fall through to the ROW_CAP=16 kernel as one
    // group; kv_group_size == 1 therefore only occurs for genuinely
    // ungrouped batches (e.g. 16 distinct sequences), where ROW_CAP=8 is
    // still bounded by M <= 16 groups.
    const bool use_c16 = (M >= 9 && M <= 64) && (
        (kv_group_size < 0 && -kv_group_size <= 16)
        || ((kv_group_size == 2 || kv_group_size == 4 || kv_group_size == 8)
            && (M + kv_group_size - 1) / kv_group_size <= 16)
        || (kv_group_size == 1 && M <= 16));
    if (M <= 4) {
        using C = gi48::Cfg<8, 4, 2, 4, 4, 2>;
        const int grid = grid_sms * 2, ps = (((int)sizeof(gi48::Plan<4>) + 127) / 128) * 128;
        gqa16_global_i8_48k_kernel<8, 4, 2, 4, 4, true, 2><<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out, M, layer_idx, n_layers, k_mul);
        gqa16_global_i8_48k_combine_kernel<4, 4><<<(M * GL_N_HEAD_KV < grid ? M * GL_N_HEAD_KV : grid), 320, ps, stream>>>(
            meta, part_O, part_L, out, M, grid);
    } else if (use_c8) {
        using C = gi48::Cfg<8, 8, 2, 2, 8, 2>;
        const int grid = grid_sms * 2, ps = (((int)sizeof(gi48::Plan<8>) + 127) / 128) * 128;
        gqa16_global_i8_48k_kernel<8, 8, 2, 2, 8, false, 2><<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out, M, layer_idx, n_layers, k_mul);
        gqa16_global_i8_48k_combine_kernel<8, 8><<<(M * GL_N_HEAD_KV < grid ? M * GL_N_HEAD_KV : grid), 320, ps, stream>>>(
            meta, part_O, part_L, out, M, grid);
    } else if (use_c16) {
        using C = gi48::Cfg<8, 8, 2, 2, 16, 2>;
        const int grid = grid_sms * 2, ps = (((int)sizeof(gi48::Plan<16>) + 127) / 128) * 128;
        gqa16_global_i8_48k_kernel<8, 8, 2, 2, 16, false, 2><<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out, M, layer_idx, n_layers, k_mul);
        gqa16_global_i8_48k_combine_kernel<8, 16><<<(M * GL_N_HEAD_KV < grid ? M * GL_N_HEAD_KV : grid), 320, ps, stream>>>(
            meta, part_O, part_L, out, M, grid);
    } else {
        using C = gi48::Cfg<16, 16, 4, 2, 64, 4>;
        const int grid = grid_sms, ps = (((int)sizeof(gi48::Plan<64>) + 127) / 128) * 128;
        gqa16_global_i8_48k_kernel<16, 16, 4, 2, 64, false, 4><<<grid, C::THREADS, C::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out, M, layer_idx, n_layers, k_mul);
        gqa16_global_i8_48k_combine_kernel<16, 64><<<(M * GL_N_HEAD_KV < grid * 2 ? M * GL_N_HEAD_KV : grid * 2), 320, ps, stream>>>(
            meta, part_O, part_L, out, M, grid);
    }
}
