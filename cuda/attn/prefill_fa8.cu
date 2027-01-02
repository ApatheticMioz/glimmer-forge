#include "common.cuh"

// fa8_v2 persistent INT8 chunk kernel (single cohesive __global__, kept in
// one file; moved verbatim from cuda/glimmer_attn.cu).

// fa8_v2: Double-buffered cp.async.cg + persistent 82-CTA ticket + K-slice wave-tail balancing
// Template IS_SWA: SWA causal prefill reads a per-layer staged+ring Q8->INT8 K8/V8 buffer with
// per-query sliding window [kv_pos-(GL_SWA_WINDOW-1), kv_len) masking; Global uses full causal prefix.
// Audit (M=1024/2048, 480K/900K): dynamic SMEM is RING*(8192+8192+256+256)
// + RING*16 = 67,648 B, well under the 101,376 B sm_120 cap (1 CTA/SM,
// __launch_bounds__(256, 1)); the 4-slot ring prefetches LA=2 tiles ahead.
// mbarrier.inval is issued only by tid 0, only when a previous work unit
// already initialised the barriers, and only after the __syncthreads() at
// the top of the next work-unit iteration, by which point every consumer
// has arrived at the empty barrier for the previous unit's last tile.
// No wait or cp.async is in flight at that point, so re-initialising
// the barriers cannot reset a parity phase mid-wait on
// sm_86/sm_89/sm_120.
template <bool IS_SWA>
__global__ void __launch_bounds__(256, 1)
fa8_v2_chunk_kernel(
    const half* __restrict__ Q,
    const TokenMeta* __restrict__ meta,
    const uint2* __restrict__ K8,
    const uint2* __restrict__ V8,
    const float* __restrict__ SK,
    const float* __restrict__ SV,
    float* __restrict__ state_O,         // [max_splits_total, 32, 128] f32 (0..M-1 persistent, M.. K-slice ws)
    float* __restrict__ state_ML,        // [max_splits_total, 32, 2] f32
    half* __restrict__ out,
    int M, int chunk_beg, int chunk_len, int n_tiles,
    int is_first_chunk, int is_last_chunk,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags,
    int split_start_unit, int k_q, int total_work
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    constexpr int RING = FA8_RING;
    extern __shared__ __align__(128) char fa8_sm[];
    uint2* const s_K8 = reinterpret_cast<uint2*>(fa8_sm);
    uint2* const s_V8 = s_K8 + RING * 1024;
    float* const s_SK = reinterpret_cast<float*>(s_V8 + RING * 1024);
    float* const s_SV = s_SK + RING * 64;
    const uint32_t s_base = attn_smem_addr(fa8_sm);
    const uint32_t bars = s_base + RING * (8192 + 8192 + 256 + 256);
    __shared__ int s_work;
    __shared__ unsigned s_arr;
    auto bar_init = [](uint32_t at, int n) {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(at), "r"(n) : "memory");
    };
    auto bar_inval = [](uint32_t addr) {
        asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
    };
    auto bar_wait = [](uint32_t at, uint32_t par) {
        uint32_t ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(ok) : "r"(at), "r"(par) : "memory");
        } while (!ok);
    };
    auto bar_arrive = [](uint32_t at) {
        unsigned long long z;
        asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(at) : "memory");
    };
    auto bar_sent = [](uint32_t at) {
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(at) : "memory");
    };
    bool bar_live = false;

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;

        int unit, piece = 0, tail_i = 0, k_idx = 0;
        bool is_ksplit = false;
        if (work_id < split_start_unit) {
            unit = work_id;
        } else {
            is_ksplit = true;
            k_idx = work_id - split_start_unit;
            tail_i = k_idx / k_q;
            piece = k_idx - tail_i * k_q;
            unit = split_start_unit + tail_i;
        }

        const int q_blk = (((M + 7) / 8) - 1) - (unit >> 1);
        const int hkv   = unit & 1;
        const int q_beg = q_blk * 8;
        const int q     = q_beg + warp;
        const bool q_ok = (q < M);

        const int q_last = (q_beg + 7 < M) ? (q_beg + 7) : (M - 1);
        const TokenMeta tm_last = meta[q_last];
        int cta_k_hi = tm_last.kv_pos + 1;
        if (tm_last.kv_len < cta_k_hi) cta_k_hi = tm_last.kv_len;
        const int cta_local_end_raw = cta_k_hi - chunk_beg;
        const int cta_local_end = (cta_local_end_raw < 0) ? 0
                                : ((cta_local_end_raw > chunk_len) ? chunk_len : cta_local_end_raw);
        const int cta_tiles = (cta_local_end > 0) ? ((cta_local_end + FA8_TILE - 1) / FA8_TILE) : 0;
        int cta_t0 = 0;
        if constexpr (IS_SWA) {
            const TokenMeta tm_first = meta[q_beg];
            int cta_k_lo = tm_first.kv_pos - (GL_SWA_WINDOW - 1) - chunk_beg;
            if (cta_k_lo < 0) cta_k_lo = 0;
            if (cta_k_lo > cta_local_end) cta_k_lo = cta_local_end;
            cta_t0 = cta_k_lo / FA8_TILE;
        }
        const int cta_span = cta_tiles - cta_t0;

        const int t_lo = is_ksplit ? (cta_t0 + (piece * cta_span) / k_q) : cta_t0;
        const int t_hi = is_ksplit ? (cta_t0 + ((piece + 1) * cta_span) / k_q) : cta_tiles;

        int local_end = 0, local_lo = 0, q_tiles = 0, q_t0 = 0;
        if (q_ok) {
            const TokenMeta tm = meta[q];
            int q_k_hi = tm.kv_pos + 1;
            if (tm.kv_len < q_k_hi) q_k_hi = tm.kv_len;
            const int q_raw_end = q_k_hi - chunk_beg;
            local_end = (q_raw_end < 0) ? 0 : ((q_raw_end > chunk_len) ? chunk_len : q_raw_end);
            if constexpr (IS_SWA) {
                int q_raw_lo = tm.kv_pos - (GL_SWA_WINDOW - 1) - chunk_beg;
                local_lo = (q_raw_lo < 0) ? 0 : ((q_raw_lo > chunk_len) ? chunk_len : q_raw_lo);
                if (local_lo > local_end) local_lo = local_end;
                q_t0 = local_lo / FA8_TILE;
            }
            q_tiles = (local_end > 0) ? ((local_end + FA8_TILE - 1) / FA8_TILE) : 0;
        }

        if (tid == 0) {
            if (bar_live) {
                for (int i = 0; i < RING; ++i) {
                    bar_inval(bars + i * 8);
                    bar_inval(bars + (RING + i) * 8);
                }
            }
            for (int i = 0; i < RING; ++i) {
                bar_init(bars + i * 8, 256);
                bar_init(bars + (RING + i) * 8, 8);
            }
            bar_live = true;
        }
        __syncthreads();
        uint32_t qw[4][4];
        float sq[2] = { 1.0f, 1.0f };
        if (q_ok) {
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                const half* q_ptr = Q + ((size_t)q * GL_N_HEAD + hkv * 16 + r + a * 8) * GL_HEAD_DIM;
                float qv[8][4];
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 u = *reinterpret_cast<const uint2*>(q_ptr + i * 16 + c * 4);
                    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                    qv[i][0] = f0.x; qv[i][1] = f0.y; qv[i][2] = f1.x; qv[i][3] = f1.y;
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                sq[a] = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f;
                const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int q0 = (int)clamp_s8(__float2int_rn(qv[i][0] * inv));
                    int q1 = (int)clamp_s8(__float2int_rn(qv[i][1] * inv));
                    int q2 = (int)clamp_s8(__float2int_rn(qv[i][2] * inv));
                    int q3 = (int)clamp_s8(__float2int_rn(qv[i][3] * inv));
                    uint32_t pk = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                                  ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
                    qw[i >> 1][a + 2 * (i & 1)] = pk;
                }
            }
        }

        float m_log2[2], l_acc[2];
        float off_s[2] = { 0.0f, 0.0f };
        float accO[16][4];
        if (is_first_chunk || is_ksplit || !q_ok) {
            m_log2[0] = m_log2[1] = -1e30f;
            l_acc[0]  = l_acc[1]  = 0.0f;
            #pragma unroll
            for (int gd = 0; gd < 16; ++gd)
                accO[gd][0] = accO[gd][1] = accO[gd][2] = accO[gd][3] = 0.0f;
        } else {
            const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
            const size_t h1 = h0 + 8;
            m_log2[0] = state_ML[h0 * 2 + 0];
            l_acc[0]  = (c == 0) ? state_ML[h0 * 2 + 1] : 0.0f;
            m_log2[1] = state_ML[h1 * 2 + 0];
            l_acc[1]  = (c == 0) ? state_ML[h1 * 2 + 1] : 0.0f;
            #pragma unroll
            for (int gd = 0; gd < 16; ++gd) {
                accO[gd][0] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c];
                accO[gd][1] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1];
                accO[gd][2] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c];
                accO[gd][3] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1];
            }
        }

        const float* sk_base = SK + (size_t)hkv * (n_tiles * FA8_TILE);
        const float* sv_base = SV + (size_t)hkv * (n_tiles * FA8_TILE);
        const uint2* k8_base = K8 + (size_t)hkv * n_tiles * 32 * 32;
        const uint2* v8_base = V8 + (size_t)hkv * n_tiles * 16 * 64;

        auto load_tile_async = [&](int buf, int t_idx) {
            const uint4* kt_g = reinterpret_cast<const uint4*>(k8_base + (size_t)t_idx * 1024);
            const uint4* vt_g = reinterpret_cast<const uint4*>(v8_base + (size_t)t_idx * 1024);
            uint4* ks_dst = reinterpret_cast<uint4*>(s_K8 + buf * 1024);
            uint4* vs_dst = reinterpret_cast<uint4*>(s_V8 + buf * 1024);
            attn_cp16_cg(attn_smem_addr(ks_dst + tid), kt_g + tid);
            attn_cp16_cg(attn_smem_addr(ks_dst + tid + 256), kt_g + tid + 256);
            attn_cp16_cg(attn_smem_addr(vs_dst + tid), vt_g + tid);
            attn_cp16_cg(attn_smem_addr(vs_dst + tid + 256), vt_g + tid + 256);
            if (tid < 16) {
                const int tk0 = t_idx * FA8_TILE;
                attn_cp16_cg(attn_smem_addr(s_SK + buf * 64 + tid * 4), sk_base + tk0 + tid * 4);
                attn_cp16_cg(attn_smem_addr(s_SV + buf * 64 + tid * 4), sv_base + tk0 + tid * 4);
            }
        };

        constexpr int LA = FA8_LA;
        const __half2 dith01[4] = {
            __floats2half2_rn(Fa8Dither<0>::v - 32768.5f, Fa8Dither<1>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<4>::v - 32768.5f, Fa8Dither<5>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<8>::v - 32768.5f, Fa8Dither<9>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<12>::v - 32768.5f, Fa8Dither<13>::v - 32768.5f),
        };
        const __half2 dith23[4] = {
            __floats2half2_rn(Fa8Dither<2>::v - 32768.5f, Fa8Dither<3>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<6>::v - 32768.5f, Fa8Dither<7>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<10>::v - 32768.5f, Fa8Dither<11>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<14>::v - 32768.5f, Fa8Dither<15>::v - 32768.5f),
        };
        const __half2 c1024 = fa8_dup(1024.0f);
        const int n_tiles_loop = (t_hi > t_lo) ? (t_hi - t_lo) : 0;
        for (int j = 0; j < LA && j < n_tiles_loop; ++j) {
            load_tile_async(j % RING, t_lo + j);
            bar_sent(bars + (j % RING) * 8);
        }
        for (int it = 0; it < n_tiles_loop; ++it) {
            const int t = t_lo + it;
            const int it_iss = it + LA;
            if (it_iss < n_tiles_loop) {
                const int slot_i = it_iss % RING;
                const int round_i = it_iss / RING;
                if (round_i > 0) bar_wait(bars + (RING + slot_i) * 8, (round_i - 1) & 1);
                load_tile_async(slot_i, t_lo + it_iss);
                bar_sent(bars + slot_i * 8);
            }
            const int slot_c = it % RING;
            bar_wait(bars + slot_c * 8, (it / RING) & 1);
            const int cur = slot_c;
            const int tk0 = t * FA8_TILE;
            if (q_ok && t >= q_t0 && t < q_tiles) {
                const uint4* kt_ptr = reinterpret_cast<const uint4*>(s_K8 + cur * 1024);
                const uint4* vt_ptr = reinterpret_cast<const uint4*>(s_V8 + cur * 1024);
                const int vis_lo = IS_SWA ? local_lo : 0;
                const bool full_vis = (tk0 >= vis_lo) && (tk0 + FA8_TILE <= local_end);

                // Raw QK dots in fp16 pairs [row half][h][key pair]
                uint32_t sc[2][4][2];
                {
                    int32_t x0[4][4], x1[4][4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        #pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const uint4 kb = kt_ptr[(h * 4 + s) * 32 + lane];
                            fa8_mma_s8(x0[h], qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb.x, kb.y, s == 0);
                            fa8_mma_s8(x1[h], qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb.z, kb.w, s == 0);
                        }
                    }
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float4 sk4 = *reinterpret_cast<const float4*>(s_SK + cur * 64 + h * 16 + c * 4);
                        const float n0 = -FA8_MAGIC * sk4.x, n1 = -FA8_MAGIC * sk4.y;
                        const float n2 = -FA8_MAGIC * sk4.z, n3 = -FA8_MAGIC * sk4.w;
                        #pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            const float f0 = fmaf(__int_as_float(x0[h][2 * a + 0]), sk4.x, n0);
                            const float f1 = fmaf(__int_as_float(x0[h][2 * a + 1]), sk4.y, n1);
                            const float f2 = fmaf(__int_as_float(x1[h][2 * a + 0]), sk4.z, n2);
                            const float f3 = fmaf(__int_as_float(x1[h][2 * a + 1]), sk4.w, n3);
                            const __half2 p01 = __floats2half2_rn(f0, f1);
                            const __half2 p23 = __floats2half2_rn(f2, f3);
                            sc[a][h][0] = *reinterpret_cast<const uint32_t*>(&p01);
                            sc[a][h][1] = *reinterpret_cast<const uint32_t*>(&p23);
                        }
                    }
                }
                if (!full_vis) {
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int k_base = tk0 + h * 16 + c * 4;
                        const bool v0 = (k_base + 0 >= vis_lo) && (k_base + 0 < local_end);
                        const bool v1 = (k_base + 1 >= vis_lo) && (k_base + 1 < local_end);
                        const bool v2 = (k_base + 2 >= vis_lo) && (k_base + 2 < local_end);
                        const bool v3 = (k_base + 3 >= vis_lo) && (k_base + 3 < local_end);
                        const uint32_t keep01 = (v0 ? 0x0000FFFFu : 0u) | (v1 ? 0xFFFF0000u : 0u);
                        const uint32_t keep23 = (v2 ? 0x0000FFFFu : 0u) | (v3 ? 0xFFFF0000u : 0u);
                        #pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            sc[a][h][0] = (sc[a][h][0] & keep01) | (0xFBFFFBFFu & ~keep01);
                            sc[a][h][1] = (sc[a][h][1] & keep23) | (0xFBFFFBFFu & ~keep23);
                        }
                    }
                }

                // Row maxima in scaled (log2) domain + online rescale
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    __half2 mh = *reinterpret_cast<const __half2*>(&sc[a][0][0]);
                    __half2 mh1 = *reinterpret_cast<const __half2*>(&sc[a][0][1]);
                    mh = __hmax2(mh, mh1);
                    #pragma unroll
                    for (int h = 1; h < 4; ++h) {
                        const __half2 q0 = *reinterpret_cast<const __half2*>(&sc[a][h][0]);
                        const __half2 q1 = *reinterpret_cast<const __half2*>(&sc[a][h][1]);
                        mh = __hmax2(mh, __hmax2(q0, q1));
                    }
                    float mt = fa8_hmaxf(mh) * sq[a];
                    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
                    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
                    if (mt > m_log2[a]) {
                        const float f = (m_log2[a] > -1e20f) ? exp2f(m_log2[a] - mt) : 0.0f;
                        m_log2[a] = mt;
                        l_acc[a] *= f;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            accO[gd][2 * a + 0] = (accO[gd][2 * a + 0] - off_s[a]) * f;
                            accO[gd][2 * a + 1] = (accO[gd][2 * a + 1] - off_s[a]) * f;
                        }
                        off_s[a] = 0.0f;
                    }
                }

                // Per-row V-scale normalization (old zm) in fp16 pairs
                const __half2 sqh2[2] = {fa8_dup(sq[0]), fa8_dup(sq[1])};
                const __half2 md2[2] = {fa8_dup(-m_log2[0]), fa8_dup(-m_log2[1])};
                __half2 lh[2] = { fa8_dup(0.0f), fa8_dup(0.0f) };
                __half2 ym[2] = { fa8_dup(-65504.0f), fa8_dup(-65504.0f) };
                uint32_t y2[2][4][2];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 sv4 = *reinterpret_cast<const float4*>(s_SV + cur * 64 + h * 16 + c * 4);
                    const __half2 sv01 = __floats2half2_rn(sv4.x, sv4.y);
                    const __half2 sv23 = __floats2half2_rn(sv4.z, sv4.w);
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const __half2 raw01 = *reinterpret_cast<const __half2*>(&sc[a][h][0]);
                        const __half2 raw23 = *reinterpret_cast<const __half2*>(&sc[a][h][1]);
                        const __half2 e01 = fa8_h2ex2(__hfma2(raw01, sqh2[a], md2[a]));
                        const __half2 e23 = fa8_h2ex2(__hfma2(raw23, sqh2[a], md2[a]));
                        lh[a] = __hadd2(lh[a], __hadd2(e01, e23));
                        const __half2 y01 = __hmul2(e01, sv01);
                        const __half2 y23 = __hmul2(e23, sv23);
                        y2[a][h][0] = fa8_hu(y01);
                        y2[a][h][1] = fa8_hu(y23);
                        ym[a] = __hmax2(ym[a], __hmax2(y01, y23));
                    }
                }
                {
                    const float2 l0 = __half22float2(lh[0]);
                    const float2 l1 = __half22float2(lh[1]);
                    l_acc[0] += l0.x + l0.y;
                    l_acc[1] += l1.x + l1.y;
                }
                float spv[2];
                __half2 inv2[2];
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    float zm = fa8_hmaxf(ym[a]);
                    zm = fmaxf(zm, __shfl_xor_sync(0xffffffffu, zm, 2));
                    zm = fmaxf(zm, __shfl_xor_sync(0xffffffffu, zm, 1));
                    const bool ok = (zm > 0.0f);
                    const float inv = ok ? (254.0f / zm) : 0.0f;
                    spv[a] = ok ? (zm * (1.0f / (254.0f * 256.0f))) : 0.0f;
                    inv2[a] = fa8_dup(inv);
                    off_s[a] += FA8_MAGIC * spv[a];
                }
                uint32_t P[2][4];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const __half2 d01 = dith01[h];
                    const __half2 d23 = dith23[h];
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const __half2 y01 = *reinterpret_cast<const __half2*>(&y2[a][h][0]);
                        const __half2 y23 = *reinterpret_cast<const __half2*>(&y2[a][h][1]);
                        const __half2 q01 = __hmax2(__hadd2(__hfma2(y01, inv2[a], d01), c1024), c1024);
                        const __half2 q23 = __hmax2(__hadd2(__hfma2(y23, inv2[a], d23), c1024), c1024);
                        P[a][h] = __byte_perm(fa8_hu(q01), fa8_hu(q23), 0x6420u);
                    }
                }

                #pragma unroll
                for (int gb = 0; gb < 16; gb += 4) {
                    int32_t Y[4][4];
                    uint4 vv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int gd = gb + i;
                        vv[i] = vt_ptr[gd * 32 + lane];
                        fa8_mma_u8(Y[i], P[0][0], P[1][0], P[0][1], P[1][1], vv[i].x, vv[i].y, true);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fa8_mma_u8(Y[i], P[0][2], P[1][2], P[0][3], P[1][3], vv[i].z, vv[i].w, false);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int gd = gb + i;
                        accO[gd][0] = fmaf(__uint_as_float(Y[i][0]), spv[0], accO[gd][0]);
                        accO[gd][1] = fmaf(__uint_as_float(Y[i][1]), spv[0], accO[gd][1]);
                        accO[gd][2] = fmaf(__uint_as_float(Y[i][2]), spv[1], accO[gd][2]);
                        accO[gd][3] = fmaf(__uint_as_float(Y[i][3]), spv[1], accO[gd][3]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) bar_arrive(bars + (RING + cur) * 8);
        }

        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            accO[gd][0] -= off_s[0]; accO[gd][1] -= off_s[0];
            accO[gd][2] -= off_s[1]; accO[gd][3] -= off_s[1];
        }
        if (!is_ksplit) {
            if (q_ok) {
                const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
                const size_t h1 = h0 + 8;
                float l0_sum = l_acc[0];
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 2);
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 1);
                float l1_sum = l_acc[1];
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 2);
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 1);
                if (is_last_chunk) {
                    const float inv0 = (l0_sum > 0.0f) ? (1.0f / l0_sum) : 0.0f;
                    const float inv1 = (l1_sum > 0.0f) ? (1.0f / l1_sum) : 0.0f;
                    half* dst0 = out + h0 * GL_HEAD_DIM;
                    half* dst1 = out + h1 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        reinterpret_cast<half2*>(dst0 + gd * 8)[c] = __floats2half2_rn(accO[gd][0] * inv0, accO[gd][1] * inv0);
                        reinterpret_cast<half2*>(dst1 + gd * 8)[c] = __floats2half2_rn(accO[gd][2] * inv1, accO[gd][3] * inv1);
                    }
                } else {
                    if (c == 0) {
                        state_ML[h0 * 2 + 0] = m_log2[0];
                        state_ML[h0 * 2 + 1] = l0_sum;
                        state_ML[h1 * 2 + 0] = m_log2[1];
                        state_ML[h1 * 2 + 1] = l1_sum;
                    }
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][0];
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][1];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][2];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][3];
                    }
                }
            }
        } else {
            float* ws_O  = state_O  + (size_t)M * GL_N_HEAD * GL_HEAD_DIM;
            float* ws_ML = state_ML + (size_t)M * GL_N_HEAD * 2;
            if (q_ok) {
                float l0_sum = l_acc[0];
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 2);
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 1);
                float l1_sum = l_acc[1];
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 2);
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 1);
                const size_t l0_idx = ((size_t)k_idx * 8 + warp) * 16 + r;
                const size_t l1_idx = l0_idx + 8;
                if (c == 0) {
                    ws_ML[l0_idx * 2 + 0] = m_log2[0];
                    ws_ML[l0_idx * 2 + 1] = l0_sum;
                    ws_ML[l1_idx * 2 + 0] = m_log2[1];
                    ws_ML[l1_idx * 2 + 1] = l1_sum;
                }
                #pragma unroll
                for (int gd = 0; gd < 16; ++gd) {
                    ws_O[l0_idx * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][0];
                    ws_O[l0_idx * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][1];
                    ws_O[l1_idx * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][2];
                    ws_O[l1_idx * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][3];
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) s_arr = atomicInc(&flags[tail_i], (unsigned)(k_q - 1));
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1) && q_ok) {
                // Acquire side of the split-K handoff: every writer fenced its
                // ws_ML/ws_O stores before its atomicInc, so fence before the
                // reducer's reads and load the workspace through L2 (__ldcg)
                // instead of non-coherent L1. Matches the QE persistent
                // kernels (q4tc_qe_persistent.cuh / q4k_qe_persistent.cuh).
                __threadfence();
                const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
                const size_t h1 = h0 + 8;
                float mm0 = is_first_chunk ? -1e30f : __ldcg(&state_ML[h0 * 2 + 0]);
                float mm1 = is_first_chunk ? -1e30f : __ldcg(&state_ML[h1 * 2 + 0]);
                for (int p = 0; p < k_q; ++p) {
                    const size_t p0 = ((size_t)(tail_i * k_q + p) * 8 + warp) * 16 + r;
                    mm0 = fmaxf(mm0, __ldcg(&ws_ML[p0 * 2 + 0]));
                    mm1 = fmaxf(mm1, __ldcg(&ws_ML[(p0 + 8) * 2 + 0]));
                }
                float sl0 = 0.0f, sl1 = 0.0f;
                float mo[16][4];
                if (!is_first_chunk && state_ML[h0 * 2 + 0] > -1e20f) {
                    const float w = exp2f(state_ML[h0 * 2 + 0] - mm0);
                    sl0 = state_ML[h0 * 2 + 1] * w;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        mo[gd][0] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c] * w;
                        mo[gd][1] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] * w;
                    }
                } else {
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) { mo[gd][0] = 0.0f; mo[gd][1] = 0.0f; }
                }
                if (!is_first_chunk && state_ML[h1 * 2 + 0] > -1e20f) {
                    const float w = exp2f(state_ML[h1 * 2 + 0] - mm1);
                    sl1 = state_ML[h1 * 2 + 1] * w;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        mo[gd][2] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c] * w;
                        mo[gd][3] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] * w;
                    }
                } else {
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) { mo[gd][2] = 0.0f; mo[gd][3] = 0.0f; }
                }
                for (int p = 0; p < k_q; ++p) {
                    const size_t p0 = ((size_t)(tail_i * k_q + p) * 8 + warp) * 16 + r;
                    const size_t p1 = p0 + 8;
                    const float pm0 = __ldcg(&ws_ML[p0 * 2 + 0]);
                    if (pm0 > -1e20f) {
                        const float w0 = exp2f(pm0 - mm0);
                        sl0 += __ldcg(&ws_ML[p0 * 2 + 1]) * w0;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            mo[gd][0] = fmaf(w0, __ldcg(&ws_O[p0 * GL_HEAD_DIM + gd * 8 + 2 * c]),     mo[gd][0]);
                            mo[gd][1] = fmaf(w0, __ldcg(&ws_O[p0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1]), mo[gd][1]);
                        }
                    }
                    const float pm1 = __ldcg(&ws_ML[p1 * 2 + 0]);
                    if (pm1 > -1e20f) {
                        const float w1 = exp2f(pm1 - mm1);
                        sl1 += __ldcg(&ws_ML[p1 * 2 + 1]) * w1;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            mo[gd][2] = fmaf(w1, __ldcg(&ws_O[p1 * GL_HEAD_DIM + gd * 8 + 2 * c]),     mo[gd][2]);
                            mo[gd][3] = fmaf(w1, __ldcg(&ws_O[p1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1]), mo[gd][3]);
                        }
                    }
                }
                if (is_last_chunk) {
                    const float inv0 = (sl0 > 0.0f) ? (1.0f / sl0) : 0.0f;
                    const float inv1 = (sl1 > 0.0f) ? (1.0f / sl1) : 0.0f;
                    half* dst0 = out + h0 * GL_HEAD_DIM;
                    half* dst1 = out + h1 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        reinterpret_cast<half2*>(dst0 + gd * 8)[c] = __floats2half2_rn(mo[gd][0] * inv0, mo[gd][1] * inv0);
                        reinterpret_cast<half2*>(dst1 + gd * 8)[c] = __floats2half2_rn(mo[gd][2] * inv1, mo[gd][3] * inv1);
                    }
                } else {
                    if (c == 0) {
                        state_ML[h0 * 2 + 0] = mm0;
                        state_ML[h0 * 2 + 1] = sl0;
                        state_ML[h1 * 2 + 0] = mm1;
                        state_ML[h1 * 2 + 1] = sl1;
                    }
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c]     = mo[gd][0];
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = mo[gd][1];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c]     = mo[gd][2];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = mo[gd][3];
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Explicit instantiations of the template specializations launched from
// dispatch.cu (which sees only the declarations in common.cuh).
template __global__ void
fa8_v2_chunk_kernel<false>(
    const half* __restrict__ Q,
    const TokenMeta* __restrict__ meta,
    const uint2* __restrict__ K8,
    const uint2* __restrict__ V8,
    const float* __restrict__ SK,
    const float* __restrict__ SV,
    float* __restrict__ state_O,         // [max_splits_total, 32, 128] f32 (0..M-1 persistent, M.. K-slice ws)
    float* __restrict__ state_ML,        // [max_splits_total, 32, 2] f32
    half* __restrict__ out,
    int M, int chunk_beg, int chunk_len, int n_tiles,
    int is_first_chunk, int is_last_chunk,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags,
    int split_start_unit, int k_q, int total_work
);

template __global__ void
fa8_v2_chunk_kernel<true>(
    const half* __restrict__ Q,
    const TokenMeta* __restrict__ meta,
    const uint2* __restrict__ K8,
    const uint2* __restrict__ V8,
    const float* __restrict__ SK,
    const float* __restrict__ SV,
    float* __restrict__ state_O,         // [max_splits_total, 32, 128] f32 (0..M-1 persistent, M.. K-slice ws)
    float* __restrict__ state_ML,        // [max_splits_total, 32, 2] f32
    half* __restrict__ out,
    int M, int chunk_beg, int chunk_len, int n_tiles,
    int is_first_chunk, int is_last_chunk,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags,
    int split_start_unit, int k_q, int total_work
);
