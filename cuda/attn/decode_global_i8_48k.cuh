#pragma once
#include "common.cuh"

// Shared geometry, SMEM layout, 32-bit ld/st/mbarrier helpers, cooperative
// plan builder, and Q4_1 tile-32 loader/widener for decode_global_i8_48k.cu.
//
// Specializations (all <= SMEM limits, target lmem == 0):
//   - Cfg<8,  4, 2, 4,  4>: M=1..4  HEAD_MODE, 320 thr, 47,104 B (2 CTAs/SM)
//   - Cfg<8,  8, 2, 2,  8>: M=5..8  ROW_MODE,  320 thr, 47,616 B (2 CTAs/SM)
//   - Cfg<8,  8, 2, 2, 16>: M=9..64 qualified (<=8 rows/grp, <=16 grps), 320 thr, 47,872 B (2 CTAs/SM)
//   - Cfg<16,16, 4, 2, 64>: M=9..64 fallback, 576 thr, 95,616 B (1 CTA/SM, halves KV reads!)

namespace gi48 {

static constexpr int TILE       = 32;
static constexpr int T8_V_OFF_B = 4096;        // V8 starts at 4,096 B
static constexpr int T8_K_OFF   = 8192;        // float2[32] = 256 B
static constexpr int T8_V_OFF   = 8448;        // half[32]   = 64 B
static constexpr int T8_BYTES   = 8576;        // 8,512 padded to 128 B
static constexpr int MAX_M      = 64;

template <int MAX_G>
struct Plan {
    int32_t n_grps;
    int32_t any_split;
    int32_t total_split_units;
    int32_t grp_page_off[MAX_G];
    int32_t grp_k_hi[MAX_G];
    int32_t grp_n_tiles[MAX_G];
    int32_t grp_split0[MAX_G];
    int16_t grp_n_splits[MAX_G];
    int16_t grp_row_off[MAX_G];
    int16_t grp_n_rows[MAX_G];
    int16_t row_idx[MAX_M];
};

static_assert(sizeof(TokenMeta) == 32, "TokenMeta size changed; update OFF_TM budget");

template <int CW, int ROW_CAP, int STG, int OT_TILES, int MAX_G, int ALD = 2>
struct Cfg {
    static constexpr int A_W            = CW;
    static constexpr int A_LD           = ALD;
    static constexpr int THREADS_LD     = ALD * 32;
    static constexpr int ROWS           = ROW_CAP;
    static constexpr int STAGES         = STG;
    static constexpr int OT_N           = OT_TILES;
    static constexpr int REG_N          = 16 - OT_TILES;
    static constexpr int MAX_GRPS       = MAX_G;
    static constexpr int WARPS          = CW + ALD;
    static constexpr int THREADS        = WARPS * 32;
    static constexpr int PART_UNITS_CAP = 2048 / ROW_CAP;
    static constexpr int MIN_BLOCKS     = (CW == 8) ? 2 : 1;

    static constexpr int OFF_T8   = 0;
    static constexpr int OFF_Q    = OFF_T8   + STG * T8_BYTES;
    static constexpr int OFF_LO   = OFF_Q    + ROW_CAP * 2048;
    static constexpr int OFF_OT   = OFF_LO   + (CW * 32) * 16;
    static constexpr int OFF_VMC  = OFF_OT   + (CW * 32) * (OT_TILES * 16);
    static constexpr int OFF_BARS = OFF_VMC  + TILE * 4 * 4;
    static constexpr int OFF_TM   = OFF_BARS + STG * 16;
    static constexpr int OFF_QI   = OFF_TM   + ROW_CAP * (int)sizeof(TokenMeta);
    static constexpr int OFF_SQ   = OFF_QI   + ROW_CAP * 8;
    static constexpr int OFF_CTX  = OFF_SQ   + ROW_CAP * 64;
    static constexpr int OFF_PLAN = OFF_CTX  + 80;
    static constexpr int SMEM_BYTES = ((OFF_PLAN + (int)sizeof(Plan<MAX_G>) + 127) / 128) * 128;

    static_assert(STG <= 4, "OFF_BARS assumes at most 4 stages");
    static_assert(ALD == 2 || ALD == 4, "ALD must be 2 or 4");
    static_assert(PART_UNITS_CAP * ROW_CAP * 16 * 128 * 4 <= 16 * 1024 * 1024, "part_O cap > 16 MiB");
};

static_assert(Cfg<8, 4, 2, 4, 4, 2>::SMEM_BYTES <= 48128, "M=1..4 kernel exceeds 48,128 B");
static_assert(Cfg<8, 8, 2, 2, 8, 2>::SMEM_BYTES <= 48128, "M=5..8 kernel exceeds 48,128 B");
// 47,872 B: two CTAs fit on sm_86 (96,768 B <= 100 KiB carveout) with lmem == 0.
static_assert(Cfg<8, 8, 2, 2, 16, 2>::SMEM_BYTES <= 48128, "M=9..64 2-CTA kernel exceeds 48,128 B");
static_assert(Cfg<16, 16, 4, 2, 64, 4>::SMEM_BYTES <= 101376, "M=9..64 kernel exceeds 101,376 B");

// 32-bit shared-memory ld/st helpers keep address arithmetic in 1 register
// instead of pinning 64-bit generic pointers across o[REG_N][4].
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ int lds_i32(uint32_t a) { return (int)lds_u32(a); }
__device__ __forceinline__ uint2 lds_u2(uint32_t a) {
    uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ uint4 lds_u4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
    uint4 v = lds_u4(a);
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void sts_u2(uint32_t a, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(a), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void sts_u4(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts_f4(uint32_t a, float4 v) {
    sts_u4(a, make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)));
}

__device__ __forceinline__ int rec32(int kl) {
    return ((kl >> 1) & 3) * 8 + (kl >> 3) * 2 + (kl & 1);
}
__device__ __forceinline__ float up5(float m) {
    return __uint_as_float((__float_as_uint(fmaxf(m, 1e-30f)) + 0x0007ffffu) & 0xfff80000u);
}
__device__ __forceinline__ float ex2(float x) {
    float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(attn_smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_inval_a(uint32_t addr) {
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}
__device__ __forceinline__ void bar_arrive_a(uint32_t a) {
    [[maybe_unused]] uint64_t tok;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(tok) : "r"(a) : "memory");
}
__device__ __forceinline__ void bar_wait_a(uint32_t a, uint32_t parity) {
    uint32_t ok;
    for (;;) {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(a), "r"(parity) : "memory");
        if (ok) break;
    }
}
__device__ __forceinline__ void bar_wait_asleep_a(uint32_t a, uint32_t parity) {
    uint32_t ok;
    for (;;) {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(a), "r"(parity) : "memory");
        if (ok) break;
        asm volatile("nanosleep.u32 200;\n" ::: "memory");
    }
}

__device__ __forceinline__ void widen_u(uint32_t w, uint32_t m, uint32_t c_u, uint32_t (&o)[4]) {
    const uint32_t cc = c_u * 0x00010001u;
    o[0] = (w & 0x000f000fu) * m + cc;
    o[1] = ((w >> 8) & 0x000f000fu) * m + cc;
    o[2] = ((w >> 4) & 0x000f000fu) * m + cc;
    o[3] = ((w >> 12) & 0x000f000fu) * m + cc;
}
__device__ __forceinline__ uint2 pack_k_pair(uint32_t w, uint32_t m, uint32_t c_u) {
    uint32_t o[4]; widen_u(w, m, c_u, o);
    return make_uint2(__byte_perm(o[0], o[1], 0x7351u) ^ 0x80808080u,
                      __byte_perm(o[2], o[3], 0x7351u) ^ 0x80808080u);
}
__device__ __forceinline__ void dm_to_mc_g4(
    half2 dm_h2, bool valid, bool is_v, uint32_t& m_out, uint32_t& c_out, float& s_out
) {
    const float2 df = valid ? __half22float2(dm_h2) : make_float2(0.0f, 0.0f);
    float big = valid ? fmaxf(fabsf(df.y), fabsf(fmaf(15.0f, df.x, df.y))) : 0.0f;
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 1));
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 2));
    if (!valid) { m_out = 0u; c_out = 32896u; s_out = is_v ? 0x1p-14f : 0.0f; return; }
    const float S = up5(fmaxf(big * (1.0f / 127.0f), is_v ? 0x1p-14f : 0.0f));
    const float z = 256.0f / S;
    int m_i = __float2int_rn(df.x * z), c_i = __float2int_rn(df.y * z + 32896.0f);
    m_out = (uint32_t)(m_i < 0 ? 0 : (m_i > 8191 ? 8191 : m_i));
    c_out = (uint32_t)(c_i < 0 ? 0 : (c_i > 65535 ? 65535 : c_i));
    s_out = S;
}

template <int STG, int ALD = 2>
__device__ __forceinline__ void load_and_widen_tile32(
    char* s_t8, uint32_t* s_vmc, uint64_t* s_empty, uint64_t* s_full,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv,
    int tile_idx, int k_hi, float k_mul, int ld_warp, int ld_lane, int it
) {
    constexpr int K_ITERS = (ALD == 2) ? 2 : 1;
    const int lp = tile_idx >> 2, t64 = (tile_idx >> 1) & 1, off0 = (tile_idx & 1) << 5, pp = page_tbl[page_off + lp];
    const uint8_t* const base = kv_pool + ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                        + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                        + (size_t)t64 * KV_GLOBAL_TILE_BYTES;
    const uint4* const kqs_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KQS_OFF + (size_t)off0 * 64);
    const uint32_t* const vqs = reinterpret_cast<const uint32_t*>(base + KV_GLOBAL_T_VQS_OFF + (size_t)off0 * 64);
    const uint4* const kdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KDM_OFF + (size_t)off0 * 16);
    const uint4* const vdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_VDM_OFF + (size_t)off0 * 16);
    const uint32_t* const vdm_u32 = reinterpret_cast<const uint32_t*>(vdm_u4);
    (void)s_vmc;
    const int tk0 = tile_idx * TILE;
    const int kl_lo = ld_warp * (TILE / ALD) + (ld_lane >> 2), g = ld_lane & 3;
    uint4 kq[K_ITERS], kr[K_ITERS], vr[K_ITERS];
    #pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
        const int kl = kl_lo + i * 8;
        if (tk0 + kl < k_hi) {
            kq[i] = __ldg(&kqs_u4[kl * 4 + g]);
            kr[i] = (g == 0) ? __ldg(&kdm_u4[kl]) : make_uint4(0u, 0u, 0u, 0u);
            vr[i] = (g == 0) ? __ldg(&vdm_u4[kl]) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            kq[i] = make_uint4(0u, 0u, 0u, 0u);
            kr[i] = make_uint4(32896u << 16, 32896u << 16, 32896u << 16, 32896u << 16);
            vr[i] = make_uint4(32896u << 16, 32896u << 16, 32896u << 16, 32896u << 16);
        }
    }
    #pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
        const int src_l = ld_lane & ~3;
        kr[i].x = __shfl_sync(0xffffffffu, kr[i].x, src_l);
        kr[i].y = __shfl_sync(0xffffffffu, kr[i].y, src_l);
        kr[i].z = __shfl_sync(0xffffffffu, kr[i].z, src_l);
        kr[i].w = __shfl_sync(0xffffffffu, kr[i].w, src_l);
        vr[i].x = __shfl_sync(0xffffffffu, vr[i].x, src_l);
        vr[i].y = __shfl_sync(0xffffffffu, vr[i].y, src_l);
        vr[i].z = __shfl_sync(0xffffffffu, vr[i].z, src_l);
        vr[i].w = __shfl_sync(0xffffffffu, vr[i].w, src_l);
    }
    const int t_w = ld_lane & 15, G = t_w >> 2, t_sub = t_w & 3, p = ld_lane >> 4;
    const uint32_t sel2 = p ? 0x0073u : 0x0051u;
    const int ld_half = (ALD == 4) ? (ld_warp >> 1) : ld_warp;
    const int q_base  = (ALD == 4) ? ((ld_warp & 1) * 2) : 0;
    constexpr int Q_ITERS = (ALD == 4) ? 2 : 4;
    // Prefetch ALL V_qs + V_dm r words BEFORE stalling on s_empty (zero intra-loader barriers!).
    uint32_t wA_p[Q_ITERS], wB_p[Q_ITERS], mcA_p[Q_ITERS], mcB_p[Q_ITERS];
    #pragma unroll
    for (int qi = 0; qi < Q_ITERS; ++qi) {
        const int q = q_base + qi;
        const int kA = ld_half * 16 + q * 2 + p, kB = kA + 8;
        const bool okA = (tk0 + kA < k_hi), okB = (tk0 + kB < k_hi);
        wA_p[qi]  = okA ? __ldg(&vqs[kA * 16 + t_w]) : 0u;
        wB_p[qi]  = okB ? __ldg(&vqs[kB * 16 + t_w]) : 0u;
        mcA_p[qi] = okA ? __ldg(&vdm_u32[kA * 4 + G]) : (32896u << 16);
        mcB_p[qi] = okB ? __ldg(&vdm_u32[kB * 4 + G]) : (32896u << 16);
    }

    if (it >= STG) bar_wait_asleep_a(attn_smem_addr(s_empty), (uint32_t)(((it / STG) - 1) & 1));

    float2* const sk = reinterpret_cast<float2*>(s_t8 + T8_K_OFF);
    __half* const sv = reinterpret_cast<__half*>(s_t8 + T8_V_OFF);
    #pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
        const int kl = kl_lo + i * 8;
        const bool valid = (tk0 + kl < k_hi);
        const uint32_t rg = (g == 0) ? kr[i].x : (g == 1) ? kr[i].y : (g == 2) ? kr[i].z : kr[i].w;
        const uint32_t mk = rg & 0x1fffu, ck = rg >> 16;
        const int kbase = kl * 128 + (((g >> 1) ^ (kl & 1)) * 64) + (g & 1) * 8;
        const uint32_t ws[4] = { kq[i].x, kq[i].y, kq[i].z, kq[i].w };
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            *reinterpret_cast<uint2*>(s_t8 + kbase + t * 16) = valid ? pack_k_pair(ws[t], mk, ck) : make_uint2(0u, 0u);
        }
        if (g == 0) {
            const float Sk = valid ? global_kv_rec_scale_u4(kr[i]) : 0.0f;
            const float Sv = valid ? global_kv_rec_scale_u4(vr[i]) : 0.0f;
            const float s_sc = Sk * k_mul;
            sk[kl] = valid ? make_float2(s_sc, 0.0f) : make_float2(0.0f, 0.0f);
            sv[rec32(kl)] = valid ? __float2half_rn(Sv * 256.0f) : __float2half_rn(0.0f);
        }
    }

    uint32_t* const v8_u32 = reinterpret_cast<uint32_t*>(s_t8 + T8_V_OFF_B);
    #pragma unroll
    for (int qi = 0; qi < Q_ITERS; ++qi) {
        const int q = q_base + qi;
        const uint32_t mcA = mcA_p[qi], mcB = mcB_p[qi];
        uint32_t oA[4], oB[4];
        widen_u(wA_p[qi], mcA & 0x1fffu, mcA >> 16, oA);
        widen_u(wB_p[qi], mcB & 0x1fffu, mcB >> 16, oB);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t pA = __shfl_xor_sync(0xffffffffu, oA[i], 16);
            const uint32_t pB = __shfl_xor_sync(0xffffffffu, oB[i], 16);
            const uint32_t lo = __byte_perm(p ? pA : oA[i], p ? oA[i] : pA, sel2);
            const uint32_t hi = __byte_perm(p ? pB : oB[i], p ? oB[i] : pB, sel2);
            const int d = 32 * G + 16 * (i >> 1) + 4 * t_sub + (i & 1) + 2 * p;
            v8_u32[(d * 4 + (q ^ (d & 3))) * 2 + ld_half] = __byte_perm(lo, hi, 0x5410u) ^ 0x80808080u;
        }
    }
    bar_arrive_a(attn_smem_addr(s_full));
}

// Dummy-row predicate is identical to `is_dummy` in src/engine/kv_groups.rs
// (swa_slot < 0 || page_off < 0 || kv_len <= 0); groups break on page_off change
// or ROW_CAP rows, so a >ROW_CAP run splits into (8, 4)-style groups and
// n_grps <= M always. Callers must bound n_grps <= MAX_G via kv_group_size.
template <int ROW_CAP, int MAX_G>
__device__ __forceinline__ void build_plan(Plan<MAX_G>* plan, const TokenMeta* __restrict__ meta, int M, int grid) {
    constexpr int PART_CAP = 2048 / ROW_CAP;
    int n_grps = 0, cur_rows = 0, row_cursor = 0, cur_poff = -1, cur_khi = 0;
    for (int i = 0; i < M; ++i) {
        const TokenMeta tm = meta[i];
        if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) continue;
        const int kh = (tm.tree_base_kv >= 0) ? tm.kv_len
                     : ((tm.kv_pos + 1 < tm.kv_len) ? (tm.kv_pos + 1) : tm.kv_len);
        if (cur_rows > 0 && (tm.page_off != cur_poff || cur_rows == ROW_CAP)) {
            if (n_grps < MAX_G) {
                plan->grp_page_off[n_grps] = cur_poff; plan->grp_k_hi[n_grps] = cur_khi;
                plan->grp_n_tiles[n_grps] = (cur_khi + TILE - 1) / TILE;
                plan->grp_row_off[n_grps] = (int16_t)(row_cursor - cur_rows);
                plan->grp_n_rows[n_grps] = (int16_t)cur_rows; ++n_grps;
            }
            cur_rows = 0; cur_khi = 0;
        }
        if (n_grps >= MAX_G) break;
        if (cur_rows == 0) { cur_poff = tm.page_off; cur_khi = kh; }
        else if (kh > cur_khi) cur_khi = kh;
        plan->row_idx[row_cursor++] = (int16_t)i;
        ++cur_rows;
    }
    if (cur_rows > 0 && n_grps < MAX_G) {
        plan->grp_page_off[n_grps] = cur_poff; plan->grp_k_hi[n_grps] = cur_khi;
        plan->grp_n_tiles[n_grps] = (cur_khi + TILE - 1) / TILE;
        plan->grp_row_off[n_grps] = (int16_t)(row_cursor - cur_rows);
        plan->grp_n_rows[n_grps] = (int16_t)cur_rows; ++n_grps;
    }
    plan->n_grps = n_grps;
    if (n_grps == 0) { plan->any_split = 0; plan->total_split_units = 0; return; }
    const int n_base = n_grps * GL_N_HEAD_KV;
    if (n_base >= grid || grid < 2) {
        for (int g = 0; g < n_grps; ++g) { plan->grp_n_splits[g] = 1; plan->grp_split0[g] = g * GL_N_HEAD_KV; }
        plan->any_split = 0; plan->total_split_units = n_base; return;
    }
    int total_tiles = 0;
    for (int g = 0; g < n_grps; ++g) total_tiles += plan->grp_n_tiles[g];
    if (total_tiles <= 0) total_tiles = 1;
    const int max_pairs = grid / 2;
    int used_pairs = 0;
    for (int g = 0; g < n_grps; ++g) {
        int nt = plan->grp_n_tiles[g] > 0 ? plan->grp_n_tiles[g] : 1;
        int s = (int)(((int64_t)max_pairs * nt) / total_tiles);
        if (s < 1) s = 1; if (s > nt) s = nt;
        plan->grp_n_splits[g] = (int16_t)s; used_pairs += s;
    }
    while (used_pairs > max_pairs) {
        int best_g = -1, best_s = 1;
        for (int g = 0; g < n_grps; ++g)
            if (plan->grp_n_splits[g] > best_s) { best_s = plan->grp_n_splits[g]; best_g = g; }
        if (best_g < 0) break;
        plan->grp_n_splits[best_g]--; used_pairs--;
    }
    while (used_pairs < max_pairs) {
        int best_g = -1, best_load = 0;
        for (int g = 0; g < n_grps; ++g) {
            const int s = plan->grp_n_splits[g];
            if (s >= plan->grp_n_tiles[g]) continue;
            const int load = (plan->grp_n_tiles[g] + s - 1) / s;
            if (load > best_load) { best_load = load; best_g = g; }
        }
        if (best_g < 0) break;
        plan->grp_n_splits[best_g]++; used_pairs++;
    }
    int total_units = 0, any_split = 0;
    for (int g = 0; g < n_grps; ++g) {
        const int s = plan->grp_n_splits[g];
        plan->grp_split0[g] = total_units;
        total_units += s * GL_N_HEAD_KV;
        if (s > 1) any_split = 1;
    }
    if (total_units > PART_CAP) {
        total_units = 0; any_split = 0;
        for (int g = 0; g < n_grps; ++g) {
            plan->grp_n_splits[g] = 1; plan->grp_split0[g] = total_units; total_units += GL_N_HEAD_KV;
        }
    }
    plan->any_split = any_split;
    plan->total_split_units = total_units;
}

} // namespace gi48
