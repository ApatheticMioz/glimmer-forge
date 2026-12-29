#include "decode_shared_kv_i8.cuh"

// Warp-Specialized 4-Slot mbarrier INT8 TC (m16n8k32) Global Q4_1 Attention.
//   Warps 0..11  (A_W = 12): compute warps (1 query row each, ZERO __syncthreads() in tile loop).
//   Warps 12..15 (A_LD = 4): dedicated HBM loader/widener warps writing directly into s_T8[4].
//   No grid_barrier: separate gqa16_global_i8_combine_kernel (100% WDDM deadlock-free!).

__global__ void __launch_bounds__(gi8::THREADS, 1)
gqa16_global_i8_persistent_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float k_mul
) {
    extern __shared__ __align__(128) char sm[];
    char* const s_t8_base     = sm + gi8::OFF_T8;
    char* const s_Q           = sm + gi8::OFF_Q;
    float4* const s_lo        = reinterpret_cast<float4*>(sm + gi8::OFF_LO);
    uint64_t* const s_full    = reinterpret_cast<uint64_t*>(sm + gi8::OFF_BARS);
    uint64_t* const s_empty   = s_full + gi8::A_S;
    TokenMeta* const s_tm     = reinterpret_cast<TokenMeta*>(sm + gi8::OFF_TM);
    int2* const s_qi          = reinterpret_cast<int2*>(sm + gi8::OFF_QI);
    uint2* const s_sq         = reinterpret_cast<uint2*>(sm + gi8::OFF_SQ);
    int* const s_ctx          = reinterpret_cast<int*>(sm + gi8::OFF_CTX);
    gi8::Plan* const plan     = reinterpret_cast<gi8::Plan*>(sm + gi8::OFF_PLAN);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int grid = gridDim.x;

    if (tid == 0) {
        gi8::build_plan(plan, meta, M, grid);
        s_ctx[9] = blockIdx.x;
    }
    __syncthreads();
    bool bar_live = false;

    for (; s_ctx[9] < plan->total_split_units; ) {
        const int uid = s_ctx[9];
        if (tid == 0) {
            int grp_i = 0;
            for (int i = 0; i < plan->n_grps; ++i) {
                if (uid < plan->grp_split0[i] + plan->grp_n_splits[i] * GL_N_HEAD_KV) { grp_i = i; break; }
            }
            const int n_splits = plan->grp_n_splits[grp_i];
            const int local_u  = uid - plan->grp_split0[grp_i];
            const int hkv      = local_u / n_splits;
            const int split    = local_u - hkv * n_splits;
            const int grp_nt   = plan->grp_n_tiles[grp_i];
            const int t_per    = (grp_nt + n_splits - 1) / n_splits;
            const int t_lo     = split * t_per;
            const int t_hi     = (t_lo + t_per < grp_nt) ? (t_lo + t_per) : grp_nt;
            s_ctx[0] = plan->grp_page_off[grp_i];
            s_ctx[1] = plan->grp_k_hi[grp_i];
            s_ctx[2] = t_lo;
            s_ctx[3] = (t_hi > t_lo) ? (t_hi - t_lo) : 0;
            s_ctx[4] = plan->grp_row_off[grp_i];
            s_ctx[5] = plan->grp_n_rows[grp_i];
            s_ctx[6] = hkv;
            s_ctx[7] = n_splits;
            s_ctx[8] = uid;
            if (bar_live) {
                #pragma unroll
                for (int s = 0; s < gi8::A_S; ++s) {
                    gi8::bar_inval(&s_full[s]);
                    gi8::bar_inval(&s_empty[s]);
                }
            }
            #pragma unroll
            for (int s = 0; s < gi8::A_S; ++s) {
                gi8::bar_init(&s_full[s], gi8::THREADS_LD);
                gi8::bar_init(&s_empty[s], gi8::A_W);
            }
            bar_live = true;
        }
        __syncthreads();

        if (warp >= gi8::A_W) {
            // ===== Dedicated Loader / Widener Warps (12..15, 128 threads) =====
            const int ld_tid = tid - gi8::THREADS_COMP;
            const int n_loop = s_ctx[3];
            const int t_lo   = s_ctx[2];
            const int p_off  = s_ctx[0];
            const int k_hi   = s_ctx[1];
            const int hkv    = s_ctx[6];
            int slot = 0;
            #pragma unroll 1
            for (int it = 0; it < n_loop; ++it) {
                gi8::load_and_widen_tile(
                    s_t8_base + slot * gi8::T8_BYTES,
                    &s_empty[slot], &s_full[slot],
                    kv_pool, page_tbl, p_off, layer_idx, n_layers, hkv,
                    t_lo + it, k_hi, k_mul, ld_tid, it
                );
                slot = (slot + 1) & (gi8::A_S - 1);
            }
        } else {
            // ===== Compute Warps (0..11, 384 threads, 1 query row per warp) =====
            const uint4* const qp = reinterpret_cast<const uint4*>(s_Q + warp * 2048) + lane;
            if (warp < s_ctx[5]) {
                __half2 sq[2] = { fa8_dup(0.0f), fa8_dup(0.0f) };
                const int q_row = plan->row_idx[s_ctx[4] + warp];
                const TokenMeta tm_q = meta[q_row];
                const int qkh = (tm_q.tree_base_kv >= 0) ? tm_q.kv_len
                              : ((tm_q.kv_pos + 1 < tm_q.kv_len) ? (tm_q.kv_pos + 1) : tm_q.kv_len);
                const int qfe = (tm_q.tree_base_kv >= 0)
                              ? ((tm_q.tree_base_kv < tm_q.kv_len) ? tm_q.tree_base_kv : tm_q.kv_len)
                              : qkh;
                if (lane == 0) { s_tm[warp] = tm_q; s_qi[warp] = make_int2(qkh, qfe); }

                uint32_t qw[4][4];
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const half* q_ptr = Q + ((size_t)q_row * GL_N_HEAD + s_ctx[6] * 16 + g + a * 8) * GL_HEAD_DIM;
                    float qv[8][4];
                    float am = 0.0f;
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
                        int q0 = (int)clamp_s8(__float2int_rn(qv[i][0] * inv));
                        int q1 = (int)clamp_s8(__float2int_rn(qv[i][1] * inv));
                        int q2 = (int)clamp_s8(__float2int_rn(qv[i][2] * inv));
                        int q3 = (int)clamp_s8(__float2int_rn(qv[i][3] * inv));
                        qw[i >> 1][a + 2 * (i & 1)] =
                            ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8) |
                            ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
                    }
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const_cast<uint4*>(qp)[s * 32] = make_uint4(qw[s][0], qw[s][1], qw[s][2], qw[s][3]);
                }
                if (t == 0) {
                    s_sq[warp * 8 + g] = make_uint2(fa8_hu(sq[0]), fa8_hu(sq[1]));
                }
                s_lo[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            float M_acc[2] = { -1e37f, -1e37f };
            float o[16][4];
            #pragma unroll
            for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

            int slot = 0;
            #pragma unroll 1
            for (int it = 0; it < s_ctx[3]; ++it) {
                gi8::bar_wait_asleep(&s_full[slot], (uint32_t)((it / gi8::A_S) & 1));
                char* const s_t8 = s_t8_base + slot * gi8::T8_BYTES;
                const int tk0 = (s_ctx[2] + it) * gi8::TILE;

                if (warp < s_ctx[5] && tk0 < s_qi[warp].x) {
                    const uint32_t mq_s = FA8_IMAGIC;
                    __half2 sc[8][2];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t c_acc[4];
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint4* kp = reinterpret_cast<const uint4*>(
                                s_t8 + g * 128 + ((g ^ h) & 1) * 64) + t;
                            const uint4 u = qp[h * 64];
                            const uint4 v = qp[h * 64 + 32];
                            const uint4 b = kp[j * 64];
                            if (h == 0) {
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                    : "=r"(c_acc[0]), "=r"(c_acc[1]), "=r"(c_acc[2]), "=r"(c_acc[3])
                                    : "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "r"(b.x), "r"(b.y), "r"(mq_s));
                            } else {
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(c_acc[0]), "+r"(c_acc[1]), "+r"(c_acc[2]), "+r"(c_acc[3])
                                    : "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "r"(b.x), "r"(b.y));
                            }
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(c_acc[0]), "+r"(c_acc[1]), "+r"(c_acc[2]), "+r"(c_acc[3])
                                : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(b.z), "r"(b.w));
                        }
                        const float4 k4 = reinterpret_cast<const float4*>(s_t8 + gi8::T8_K_OFF)[j * 4 + t];
                        sc[j][0] = __floats2half2_rn(
                            fmaf(__uint_as_float(c_acc[0]), k4.x, k4.y),
                            fmaf(__uint_as_float(c_acc[1]), k4.z, k4.w));
                        sc[j][1] = __floats2half2_rn(
                            fmaf(__uint_as_float(c_acc[2]), k4.x, k4.y),
                            fmaf(__uint_as_float(c_acc[3]), k4.z, k4.w));
                    }

                    const uint32_t* vs_u32 = reinterpret_cast<const uint32_t*>(s_t8 + gi8::T8_V_OFF) + t * 8;
                    const bool full_vis = (tk0 + gi8::TILE <= s_qi[warp].y);
                    uint32_t seen_mask = 0xffffu;
                    bool any_vis = full_vis;
                    if (!full_vis) {
                        const TokenMeta& tm_ref = s_tm[warp];
                        seen_mask = 0u;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int k0 = tk0 + 8 * j + 2 * t;
                            const bool s0 = key_visible(tm_ref, k0, 0);
                            const bool s1 = key_visible(tm_ref, k0 + 1, 0);
                            const uint32_t seen = (s0 ? 0xffffu : 0u) | (s1 ? 0xffff0000u : 0u);
                            if (s0) seen_mask |= (1u << (2 * j));
                            if (s1) seen_mask |= (1u << (2 * j + 1));
                            uint32_t h0 = (fa8_hu(sc[j][0]) & seen) | (0xfbfffbffu & ~seen);
                            uint32_t h1 = (fa8_hu(sc[j][1]) & seen) | (0xfbfffbffu & ~seen);
                            sc[j][0] = *reinterpret_cast<const __half2*>(&h0);
                            sc[j][1] = *reinterpret_cast<const __half2*>(&h1);
                        }
                        any_vis = __any_sync(0xffffffffu, seen_mask != 0u);
                    }

                    if (any_vis) {
                        float sv = 0x1p-6f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t sm_j = full_vis ? 0xffffffffu
                                : (((seen_mask >> (2 * j)) & 1u ? 0xffffu : 0u) |
                                   ((seen_mask >> (2 * j + 1)) & 1u ? 0xffff0000u : 0u));
                            const uint32_t vv = vs_u32[j] & sm_j;
                            sv = fmaxf(sv, fa8_hmaxf(*reinterpret_cast<const __half2*>(&vv)));
                        }

                        float mx[2];
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            mx[r] = fa8_hmaxf(__hmax2(
                                __hmax2(__hmax2(sc[0][r], sc[1][r]), __hmax2(sc[2][r], sc[3][r])),
                                __hmax2(__hmax2(sc[4][r], sc[5][r]), __hmax2(sc[6][r], sc[7][r]))));
                        }
                        #pragma unroll
                        for (int off = 1; off < 4; off <<= 1) {
                            mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], off));
                            mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], off));
                            sv    = fmaxf(sv,    __shfl_xor_sync(0xffffffffu, sv,    off));
                        }

                        uint32_t P[2][4];
                        float ref[2], lt[2];
                        {
                            const __half2 z = fa8_dup(__fdividef(254.0f, sv));
                            const uint32_t sq0_u = reinterpret_cast<const uint32_t*>(s_sq)[warp * 16 + g * 2 + 0];
                            const uint32_t sq1_u = reinterpret_cast<const uint32_t*>(s_sq)[warp * 16 + g * 2 + 1];
                            const __half2 sq_r0 = *reinterpret_cast<const __half2*>(&sq0_u);
                            const __half2 sq_r1 = *reinterpret_cast<const __half2*>(&sq1_u);
                            const __half mh0 = __float2half_rd(-(fmaxf(mx[0], -60000.0f) * __half2float(__low2half(sq_r0))));
                            const __half mh1 = __float2half_rd(-(fmaxf(mx[1], -60000.0f) * __half2float(__low2half(sq_r1))));
                            const __half2 md0 = __halves2half2(mh0, mh0);
                            const __half2 md1 = __halves2half2(mh1, mh1);
                            __half2 l0 = fa8_dup(0.0f), l1 = fa8_dup(0.0f);
                            uint32_t lo0 = 0u, lo1 = 0u;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t sm_j = full_vis ? 0xffffffffu
                                    : (((seen_mask >> (2 * j)) & 1u ? 0xffffu : 0u) |
                                       ((seen_mask >> (2 * j + 1)) & 1u ? 0xffff0000u : 0u));
                                const uint32_t vv = vs_u32[j] & sm_j;
                                const __half2 w = __hmul2(*reinterpret_cast<const __half2*>(&vv), z);
                                const float d0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f;
                                const float d1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
                                const __half2 d = __floats2half2_rn(d0 > -0.25f ? d0 : -0.25f, d1 > -0.25f ? d1 : -0.25f);
                                __half2 p0 = fa8_h2ex2(__hfma2(sc[j][0], sq_r0, md0));
                                __half2 p1 = fa8_h2ex2(__hfma2(sc[j][1], sq_r1, md1));
                                if (!full_vis) {
                                    const uint32_t pu0 = fa8_hu(p0) & sm_j;
                                    const uint32_t pu1 = fa8_hu(p1) & sm_j;
                                    p0 = *reinterpret_cast<const __half2*>(&pu0);
                                    p1 = *reinterpret_cast<const __half2*>(&pu1);
                                }
                                l0 = __hadd2(l0, p0);
                                l1 = __hadd2(l1, p1);
                                const uint32_t rb0 = fa8_hu(__hadd2(__hfma2(p0, w, d), fa8_dup(1024.0f)));
                                const uint32_t rb1 = fa8_hu(__hadd2(__hfma2(p1, w, d), fa8_dup(1024.0f)));
                                const uint32_t b0 = full_vis ? rb0 : (rb0 & sm_j);
                                const uint32_t b1 = full_vis ? rb1 : (rb1 & sm_j);
                                if (j & 1) {
                                    P[j >> 2][(j & 2) + 0] = __byte_perm(lo0, b0, 0x6420u);
                                    P[j >> 2][(j & 2) + 1] = __byte_perm(lo1, b1, 0x6420u);
                                } else {
                                    lo0 = b0;
                                    lo1 = b1;
                                }
                            }
                            ref[0] = -__half2float(mh0);
                            ref[1] = -__half2float(mh1);
                            const float2 fl0 = __half22float2(l0);
                            const float2 fl1 = __half22float2(l1);
                            lt[0] = fl0.x + fl0.y;
                            lt[1] = fl1.x + fl1.y;
                        }

                        float4 lo_v = s_lo[tid];
                        float L_acc[2] = { lo_v.x, lo_v.y };
                        float off_s[2] = { lo_v.z, lo_v.w };
                        float f_s[2], al[2];
                        bool move = false;
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float m = fmaxf(M_acc[r], ref[r]);
                            const float be = gi8::ex2(ref[r] - m);
                            move |= (m != M_acc[r]);
                            al[r] = gi8::ex2(M_acc[r] - m);
                            L_acc[r] = fmaf(L_acc[r], al[r], lt[r] * be);
                            M_acc[r] = m;
                            f_s[r] = be * sv * (1.0f / 65024.0f);
                        }
                        if (__any_sync(0xffffffffu, move) || (((s_ctx[2] + it) & 3) == 0)) {
                            #pragma unroll
                            for (int n = 0; n < 16; ++n)
                                #pragma unroll
                                for (int e = 0; e < 4; ++e)
                                    o[n][e] = (o[n][e] - off_s[e >> 1]) * al[e >> 1];
                            off_s[0] = off_s[1] = 0.0f;
                        }

                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            const uint4 v = *reinterpret_cast<const uint4*>(s_t8 + 8192 + gi8::v_base(n, lane) + n * 512);
                            uint32_t c_pv[4];
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                                : "=r"(c_pv[0]), "=r"(c_pv[1]), "=r"(c_pv[2]), "=r"(c_pv[3])
                                : "r"(P[0][0]), "r"(P[0][1]), "r"(P[0][2]), "r"(P[0][3]),
                                  "r"(v.x), "r"(v.y), "r"(mq_s));
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(c_pv[0]), "+r"(c_pv[1]), "+r"(c_pv[2]), "+r"(c_pv[3])
                                : "r"(P[1][0]), "r"(P[1][1]), "r"(P[1][2]), "r"(P[1][3]),
                                  "r"(v.z), "r"(v.w));
                            #pragma unroll
                            for (int e = 0; e < 4; ++e)
                                o[n][e] = fmaf(__uint_as_float(c_pv[e]), f_s[e >> 1], o[n][e]);
                        }
                        off_s[0] = fmaf(FA8_MAGIC, f_s[0], off_s[0]);
                        off_s[1] = fmaf(FA8_MAGIC, f_s[1], off_s[1]);
                        s_lo[tid] = make_float4(L_acc[0], L_acc[1], off_s[0], off_s[1]);
                    }
                }
                __syncwarp();
                if (lane == 0) gi8::bar_arrive(&s_empty[slot]);
                slot = (slot + 1) & (gi8::A_S - 1);
            }

            if (warp < s_ctx[5]) {
                const int q_row = plan->row_idx[s_ctx[4] + warp];
                const float4 lo_v = s_lo[tid];
                float L_acc[2] = { lo_v.x, lo_v.y };
                const float off_s[2] = { lo_v.z, lo_v.w };
                float inv_l[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const bool any = (M_acc[r] > -1e20f);
                    L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 1)) : 0.0f;
                    L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 2)) : 0.0f;
                    if (!any) M_acc[r] = -1e37f;
                    inv_l[r] = (any && L_acc[r] > 0.0f) ? (1.0f / L_acc[r]) : 0.0f;
                }
                if (s_ctx[7] == 1) {
                    const int h0 = s_ctx[6] * 16 + g;
                    half* d0 = out + ((size_t)q_row * GL_N_HEAD + h0) * GL_HEAD_DIM;
                    half* d1 = d0 + 8 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        reinterpret_cast<half2*>(d0 + n * 8)[t] = __floats2half2_rn(
                            (o[n][0] - off_s[0]) * inv_l[0], (o[n][1] - off_s[0]) * inv_l[0]);
                        reinterpret_cast<half2*>(d1 + n * 8)[t] = __floats2half2_rn(
                            (o[n][2] - off_s[1]) * inv_l[1], (o[n][3] - off_s[1]) * inv_l[1]);
                    }
                } else {
                    const size_t base_h = ((size_t)s_ctx[8] * gi8::A_W + warp) * 16;
                    float* pO0 = part_O + (base_h + g) * GL_HEAD_DIM;
                    float* pO1 = pO0 + 8 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        pO0[n * 8 + 2 * t + 0] = (o[n][0] - off_s[0]) * inv_l[0];
                        pO0[n * 8 + 2 * t + 1] = (o[n][1] - off_s[0]) * inv_l[0];
                        pO1[n * 8 + 2 * t + 0] = (o[n][2] - off_s[1]) * inv_l[1];
                        pO1[n * 8 + 2 * t + 1] = (o[n][3] - off_s[1]) * inv_l[1];
                    }
                    if (t == 0) {
                        reinterpret_cast<float2*>(part_L)[base_h + g]     = make_float2(M_acc[0], L_acc[0]);
                        reinterpret_cast<float2*>(part_L)[base_h + g + 8] = make_float2(M_acc[1], L_acc[1]);
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) s_ctx[9] += grid;
        __syncthreads();
    }
}

// Separate combine kernel eliminates inter-CTA grid_barrier (100% WDDM deadlock-free!).
// Launches with dynamic SMEM = sizeof(gi8::Plan); early-exits when !plan->any_split.
__global__ void __launch_bounds__(gi8::THREADS, 1)
gqa16_global_i8_combine_kernel(
    const TokenMeta* __restrict__ meta,
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int plan_grid
) {
    extern __shared__ __align__(128) char csm[];
    gi8::Plan* const plan = reinterpret_cast<gi8::Plan*>(csm);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) gi8::build_plan(plan, meta, M, plan_grid);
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
        const int n_rows   = plan->grp_n_rows[grp_i];
        const int hkv      = rem / n_rows;
        const int local_r  = rem - hkv * n_rows;
        const int q_row    = plan->row_idx[plan->grp_row_off[grp_i] + local_r];
        const int n_splits = plan->grp_n_splits[grp_i];
        const int uid0     = plan->grp_split0[grp_i] + hkv * n_splits;

        float m_max = -1e37f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float2 ml = reinterpret_cast<const float2*>(part_L)[((size_t)(uid0 + sp) * gi8::A_W + local_r) * 16 + warp];
            if (ml.y > 0.0f && ml.x > m_max) m_max = ml.x;
        }
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float w_sum = 0.0f;
        if (m_max > -1e20f) {
            for (int sp = 0; sp < n_splits; ++sp) {
                const size_t base_h = ((size_t)(uid0 + sp) * gi8::A_W + local_r) * 16 + warp;
                const float2 ml = reinterpret_cast<const float2*>(part_L)[base_h];
                if (ml.y <= 0.0f) continue;
                const float w = ml.y * gi8::ex2(ml.x - m_max);
                const float4 v = reinterpret_cast<const float4*>(part_O + base_h * GL_HEAD_DIM)[lane];
                acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
                w_sum += w;
            }
        }
        const float inv = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        const half2 h01 = __floats2half2_rn(acc.x * inv, acc.y * inv);
        const half2 h23 = __floats2half2_rn(acc.z * inv, acc.w * inv);
        reinterpret_cast<uint2*>(out + ((size_t)q_row * GL_N_HEAD + hkv * 16 + warp) * GL_HEAD_DIM)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
}

void global_i8_configure_attrs(int* out_smem_bytes, int* out_active_blocks) {
    cudaFuncSetAttribute(gqa16_global_i8_persistent_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, gi8::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_persistent_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gqa16_global_i8_persistent_kernel, gi8::THREADS, gi8::SMEM_BYTES);
    if (out_smem_bytes) *out_smem_bytes = gi8::SMEM_BYTES;
    if (out_active_blocks) *out_active_blocks = occ;
}

void launch_gqa16_global_i8_persistent(
    const half* Q, const uint8_t* kv_pool, const int32_t* page_tbl, const TokenMeta* meta,
    float* part_O, float* part_L, half* out,
    int grid_sms, int M, int layer_idx, int n_layers, float kq_scale, cudaStream_t stream
) {
    gqa16_global_i8_persistent_kernel<<<grid_sms, gi8::THREADS, gi8::SMEM_BYTES, stream>>>(
        Q, kv_pool, page_tbl, meta, part_O, part_L, out,
        M, layer_idx, n_layers, kq_scale * FA8_LOG2E
    );
    const int combine_grid = (M * GL_N_HEAD_KV < grid_sms) ? (M * GL_N_HEAD_KV) : grid_sms;
    const int plan_smem = (((int)sizeof(gi8::Plan) + 127) / 128) * 128;
    gqa16_global_i8_combine_kernel<<<combine_grid, gi8::THREADS, plan_smem, stream>>>(
        meta, part_O, part_L, out, M, grid_sms
    );
}
