#pragma once
#include "common.cuh"

// Shared constants, SMEM plan, mbarrier helpers, and Q4_1 -> INT8 widening
// for warp-specialized 4-slot gqa16_global_i8_persistent_kernel (sm_86).

namespace gi8 {

static constexpr int TILE          = 64;
static constexpr int A_S           = 4;             // 4-slot T8 ring
static constexpr int A_W           = 12;            // 12 compute warps (0..11)
static constexpr int A_LD          = 4;             // 4 loader/widener warps (12..15)
static constexpr int WARPS         = A_W + A_LD;    // 16
static constexpr int THREADS_COMP  = A_W * 32;      // 384
static constexpr int THREADS_LD    = A_LD * 32;     // 128
static constexpr int THREADS       = WARPS * 32;    // 512
static constexpr int T8_K_OFF      = 16384;         // float2[64] = (S_k*k_mul, -MAGIC*S_k*k_mul)
static constexpr int T8_V_OFF      = 16896;         // half[64] = v_scale(S_v)
static constexpr int T8_BYTES      = 17024;         // 16384 + 512 + 128 (128B aligned)
static constexpr int MAX_GRPS      = 24;
static constexpr int MAX_M         = 256;
static constexpr int PART_UNITS_CAP = 256;          // 256 * 12 * 16 * 128 * 4 B = 24 MiB <= part_o

// Dynamic SMEM layout (128B aligned base, total = 101,248 B <= 101,376 B on sm_86):
static constexpr int OFF_T8   = 0;                                    // 4 * 17024 = 68096
static constexpr int OFF_Q    = OFF_T8   + A_S * T8_BYTES;            // 68096 (12 * 2048 = 24576)
static constexpr int OFF_LO   = OFF_Q    + A_W * 2048;                // 92672 (384 * 16 = 6144)
static constexpr int OFF_BARS = OFF_LO   + THREADS_COMP * 16;         // 98816 (full[4] + empty[4] = 64)
static constexpr int OFF_TM   = OFF_BARS + A_S * 16;                  // 98880 (12 * 32 = 384)
static constexpr int OFF_QI   = OFF_TM   + A_W * (int)sizeof(TokenMeta); // 99264 (12 * 8 = 96)
static constexpr int OFF_SQ   = OFF_QI   + A_W * 8;                   // 99360 (12 * 64 = 768)
static constexpr int OFF_CTX  = OFF_SQ   + A_W * 64;                  // 100128 (64 B)
static constexpr int OFF_PLAN = OFF_CTX  + 64;                        // 100192 (1052 B)
static constexpr int OFF_MQ   = 101248;                               // 16 B constant MAGIC_BITS vec4

struct Plan {
    int32_t n_grps;
    int32_t any_split;
    int32_t total_split_units;
    int32_t grp_page_off[MAX_GRPS];
    int32_t grp_k_hi[MAX_GRPS];
    int32_t grp_n_tiles[MAX_GRPS];
    int32_t grp_split0[MAX_GRPS];
    int16_t grp_n_splits[MAX_GRPS];
    int16_t grp_row_off[MAX_GRPS];
    int16_t grp_n_rows[MAX_GRPS];
    int16_t row_idx[MAX_M];
};

static constexpr int SMEM_BYTES = 101376;
static_assert(sizeof(TokenMeta) == 32, "TokenMeta size changed; update OFF_TM budget");
static_assert(SMEM_BYTES <= 101376, "gqa16_global_i8 SMEM exceeds 99 KiB on sm_86");

__device__ __forceinline__ int rec_at(int k) {
    return ((k >> 1) & 3) * 16 + (k >> 3) * 2 + (k & 1);
}

__device__ __forceinline__ int v_place(int quad) {
    return quad ^ (((quad >> 4) & 1) | (((quad >> 7) & 3) << 1));
}

__device__ __forceinline__ int v_base(int n, int lane) {
    return ((lane ^ ((lane >> 4) & 1)) * 16) ^ (((n >> 2) & 3) << 5);
}

__device__ __forceinline__ float up5(float m) {
    return __uint_as_float((__float_as_uint(fmaxf(m, 1e-30f)) + 0x0007ffffu) & 0xfff80000u);
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void bar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(attn_smem_addr(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void bar_inval(uint64_t* bar) {
    uint32_t addr = attn_smem_addr(bar);
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    [[maybe_unused]] uint64_t tok;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(tok) : "r"(attn_smem_addr(b)) : "memory");
}

__device__ __forceinline__ uint4 gi8_ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t gi8_ld_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void bar_arrive_flat(uint64_t* b) {
    [[maybe_unused]] uint64_t tok;
    asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, 0; @p mbarrier.arrive.shared.b64 %0, [%1]; }"
        : "=l"(tok) : "r"(attn_smem_addr(b)), "r"(threadIdx.x & 31) : "memory");
}

__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t parity) {
    const uint32_t a = attn_smem_addr(b);
    uint32_t ok;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(a), "r"(parity) : "memory"
        );
    } while (!ok);
}

__device__ __forceinline__ void bar_wait_asleep(uint64_t* b, uint32_t parity) {
    const uint32_t a = attn_smem_addr(b);
    uint32_t ok;
    for (;;) {
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(ok) : "r"(a), "r"(parity) : "memory"
        );
        if (ok) break;
        asm volatile("nanosleep.u32 200;\n" ::: "memory");
    }
}

// Unsigned-bias fixed-point 8.8 widen of 8 Q4_1 nibbles -> two signed int8x4 words.
// Invariant: 384 <= m*q + c_u <= 65408 (strictly inside uint16_t, ZERO carry/borrow!).
__device__ __forceinline__ void widen_u(
    uint32_t w, uint32_t m, uint32_t c_u, uint32_t (&o)[4]
) {
    const uint32_t cc = c_u * 0x00010001u;
    o[0] = (w & 0x000f000fu) * m + cc;
    o[1] = ((w >> 8) & 0x000f000fu) * m + cc;
    o[2] = ((w >> 4) & 0x000f000fu) * m + cc;
    o[3] = ((w >> 12) & 0x000f000fu) * m + cc;
}

__device__ __forceinline__ uint2 pack_k_pair(uint32_t w, uint32_t m, uint32_t c_u) {
    uint32_t o[4];
    widen_u(w, m, c_u, o);
    return make_uint2(
        __byte_perm(o[0], o[1], 0x7351u) ^ 0x80808080u,
        __byte_perm(o[2], o[3], 0x7351u) ^ 0x80808080u
    );
}

// Reduction across 4 consecutive lanes (g = 0..3) of the same key kl.
// ALL 32 lanes must call shfl before checking !valid (partial tail tiles mix valid/invalid).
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
    int m_i = __float2int_rn(df.x * z);
    int c_i = __float2int_rn(df.y * z + 32896.0f);
    m_out = (uint32_t)(m_i < 0 ? 0 : (m_i > 8191 ? 8191 : m_i));
    c_out = (uint32_t)(c_i < 0 ? 0 : (c_i > 65535 ? 65535 : c_i));
    s_out = S;
}

// Compute (m_u, c_u) for one (key, group G) straight from its 16B V_dm uint4 (no SMEM scratch,
// no shuffles, no local-mem dynamic indexing).
__device__ __forceinline__ uint32_t vdm_u4_to_mc(uint4 raw4, int G, bool valid) {
    if (!valid) return 32896u << 16;
    const float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&raw4.x));
    const float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&raw4.y));
    const float2 d2 = __half22float2(*reinterpret_cast<const half2*>(&raw4.z));
    const float2 d3 = __half22float2(*reinterpret_cast<const half2*>(&raw4.w));
    float big = fmaxf(fabsf(d0.y), fabsf(fmaf(15.0f, d0.x, d0.y)));
    big = fmaxf(big, fmaxf(fabsf(d1.y), fabsf(fmaf(15.0f, d1.x, d1.y))));
    big = fmaxf(big, fmaxf(fabsf(d2.y), fabsf(fmaf(15.0f, d2.x, d2.y))));
    big = fmaxf(big, fmaxf(fabsf(d3.y), fabsf(fmaf(15.0f, d3.x, d3.y))));
    const float dx = (G < 2) ? ((G == 0) ? d0.x : d1.x) : ((G == 2) ? d2.x : d3.x);
    const float dy = (G < 2) ? ((G == 0) ? d0.y : d1.y) : ((G == 2) ? d2.y : d3.y);
    const float S = up5(fmaxf(big * (1.0f / 127.0f), 0x1p-14f));
    const float z = 256.0f / S;
    int m_i = __float2int_rn(dx * z);
    int c_i = __float2int_rn(dy * z + 32896.0f);
    const uint32_t m_u = (uint32_t)(m_i < 0 ? 0 : (m_i > 8191 ? 8191 : m_i));
    const uint32_t c_u = (uint32_t)(c_i < 0 ? 0 : (c_i > 65535 ? 65535 : c_i));
    return m_u | (c_u << 16);
}

// Loader-only (128 threads, 4 warps): prefetch ALL K + V + DM from HBM into
// registers BEFORE stalling on empty[slot], widen K & V directly into
// s_T8[slot], and arrive on full[slot]. Exact 4-plane Q4_1 layout, zero
// intra-loader barriers, 1x vdm_u4_to_mc per key (shared across both t).
__device__ __forceinline__ void load_and_widen_tile(
    char* s_t8, uint64_t* s_empty, uint64_t* s_full,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv,
    int tile_idx, int k_hi, float k_mul, int ld_tid, int it
) {
    const int lp   = tile_idx >> 1;
    const int t64  = tile_idx & 1;
    const int pp   = page_tbl[page_off + lp];
    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                    + (size_t)t64 * KV_GLOBAL_TILE_BYTES;
    const uint8_t* const base = kv_pool + hb;
    const uint4* const kqs_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KQS_OFF);
    const uint32_t* const vqs = reinterpret_cast<const uint32_t*>(base + KV_GLOBAL_T_VQS_OFF);
    const uint4* const kdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KDM_OFF);
    const uint4* const vdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_VDM_OFF);
    const uint32_t* const vdm_u32 = reinterpret_cast<const uint32_t*>(vdm_u4);
    const int tk0 = tile_idx * TILE;

    // 1. Prefetch K_qs, K_dm, V_dm (pre-packed uint32_t r) BEFORE waiting on empty[slot].
    //    Use #pragma unroll 1 on the K widening after wait so kr/vr don't bloat live regs.
    const int kl_lo = ld_tid >> 2;
    const int g     = ld_tid & 3;
    uint4 kq[2], kr[2];
    float sv_pre[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int kl = kl_lo + i * 32;
        const bool ok = (tk0 + kl < k_hi);
        kq[i] = ok ? gi8_ld_cs_u4(&kqs_u4[kl * 4 + g]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 kt = (ok && g == 0) ? gi8_ld_cs_u4(&kdm_u4[kl]) : make_uint4(32896u << 16, 32896u << 16, 32896u << 16, 32896u << 16);
        const uint4 vt = (ok && g == 0) ? gi8_ld_cs_u4(&vdm_u4[kl]) : make_uint4(0u, 0u, 0u, 0u);
        sv_pre[i] = (ok && g == 0) ? (global_kv_rec_scale_u4(vt) * 256.0f) : 0.0f;
        const int src_l = ld_tid & ~3;
        kr[i].x = __shfl_sync(0xffffffffu, kt.x, src_l);
        kr[i].y = __shfl_sync(0xffffffffu, kt.y, src_l);
        kr[i].z = __shfl_sync(0xffffffffu, kt.z, src_l);
        kr[i].w = __shfl_sync(0xffffffffu, kt.w, src_l);
    }

    // 2. Prefetch ALL V_dm (1 uint32 per key/group G!) + ALL V_qs (8 words) BEFORE stalling on empty[slot].
    const int q  = ld_tid & 3;
    const int t0 = (ld_tid >> 2) & 1;
    const int G  = (ld_tid >> 3) & 3;
    const int tk = (ld_tid >> 5) & 3;
    const int k0 = q * 16 + tk * 2;
    const int ks0 = k0, ks1 = k0 + 1, ks2 = k0 + 8, ks3 = k0 + 9;
    const bool v_ok0 = (tk0 + ks0 < k_hi);
    const bool v_ok1 = (tk0 + ks1 < k_hi);
    const bool v_ok2 = (tk0 + ks2 < k_hi);
    const bool v_ok3 = (tk0 + ks3 < k_hi);
    const uint32_t vq0a = v_ok0 ? gi8_ld_cs_u32(&vqs[ks0 * 16 + G * 4 + t0])     : 0u;
    const uint32_t vq1a = v_ok1 ? gi8_ld_cs_u32(&vqs[ks1 * 16 + G * 4 + t0])     : 0u;
    const uint32_t vq2a = v_ok2 ? gi8_ld_cs_u32(&vqs[ks2 * 16 + G * 4 + t0])     : 0u;
    const uint32_t vq3a = v_ok3 ? gi8_ld_cs_u32(&vqs[ks3 * 16 + G * 4 + t0])     : 0u;
    const uint32_t vq0b = v_ok0 ? gi8_ld_cs_u32(&vqs[ks0 * 16 + G * 4 + t0 + 2]) : 0u;
    const uint32_t vq1b = v_ok1 ? gi8_ld_cs_u32(&vqs[ks1 * 16 + G * 4 + t0 + 2]) : 0u;
    const uint32_t vq2b = v_ok2 ? gi8_ld_cs_u32(&vqs[ks2 * 16 + G * 4 + t0 + 2]) : 0u;
    const uint32_t vq3b = v_ok3 ? gi8_ld_cs_u32(&vqs[ks3 * 16 + G * 4 + t0 + 2]) : 0u;
    const uint32_t mc0 = v_ok0 ? gi8_ld_cs_u32(&vdm_u32[ks0 * 4 + G]) : (32896u << 16);
    const uint32_t mc1 = v_ok1 ? gi8_ld_cs_u32(&vdm_u32[ks1 * 4 + G]) : (32896u << 16);
    const uint32_t mc2 = v_ok2 ? gi8_ld_cs_u32(&vdm_u32[ks2 * 4 + G]) : (32896u << 16);
    const uint32_t mc3 = v_ok3 ? gi8_ld_cs_u32(&vdm_u32[ks3 * 4 + G]) : (32896u << 16);

    // 3. Wait for consumer slot release (nanosleep 200 to spare warp scheduler).
    if (it >= A_S) {
        bar_wait_asleep(s_empty, (uint32_t)(((it / A_S) - 1) & 1));
    }

    // 4. Widen K + write scales directly into s_T8[slot] (4 MADs per 8 nibbles, zero dm->mc!).
    float2* const sk = reinterpret_cast<float2*>(s_t8 + T8_K_OFF);
    __half* const sv = reinterpret_cast<__half*>(s_t8 + T8_V_OFF);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int kl = kl_lo + i * 32;
        const bool valid = (tk0 + kl < k_hi);
        const uint32_t rg = (g == 0) ? kr[i].x : (g == 1) ? kr[i].y : (g == 2) ? kr[i].z : kr[i].w;
        const uint32_t mk = rg & 0x1fffu;
        const uint32_t ck = rg >> 16;
        const int kbase = kl * 128 + (((g >> 1) ^ (kl & 1)) * 64) + (g & 1) * 8;
        const uint32_t ws[4] = { kq[i].x, kq[i].y, kq[i].z, kq[i].w };
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint2 pk = valid ? pack_k_pair(ws[t], mk, ck) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(s_t8 + kbase + t * 16) = pk;
        }
        if (g == 0) {
            const float Sk = valid ? global_kv_rec_scale_u4(kr[i]) : 0.0f;
            const float s_sc = Sk * k_mul;
            sk[kl] = valid ? make_float2(s_sc, -FA8_MAGIC * s_sc) : make_float2(0.0f, 0.0f);
            sv[rec_at(kl)] = valid ? __float2half_rn(sv_pre[i]) : __float2half_rn(0.0f);
        }
    }

    // 5. Widen V using pre-packed mc0..mc3 (mask out sb bits 15:13!).
    char* const vm = s_t8 + 8192 + q * 4;
    #pragma unroll 1
    for (int it_t = 0; it_t < 2; ++it_t) {
        const int t = t0 + it_t * 2;
        uint32_t p0[4], p1[4], p2[4], p3[4];
        widen_u(it_t ? vq0b : vq0a, mc0 & 0x1fffu, mc0 >> 16, p0);
        widen_u(it_t ? vq1b : vq1a, mc1 & 0x1fffu, mc1 >> 16, p1);
        widen_u(it_t ? vq2b : vq2a, mc2 & 0x1fffu, mc2 >> 16, p2);
        widen_u(it_t ? vq3b : vq3a, mc3 & 0x1fffu, mc3 >> 16, p3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = __byte_perm(p0[i], p1[i], 0x7351u);
            const uint32_t hi = __byte_perm(p2[i], p3[i], 0x7351u);
            const int d = 32 * G + 16 * (i >> 1) + 4 * t + (i & 1);
            const int quad = d * 4 + tk;
            uint32_t* o = reinterpret_cast<uint32_t*>(vm + ((quad ^ (((quad >> 4) & 1) | (((quad >> 7) & 3) << 1))) << 4));
            o[0]  = __byte_perm(lo, hi, 0x5410u) ^ 0x80808080u;
            o[32] = __byte_perm(lo, hi, 0x7632u) ^ 0x80808080u;
        }
    }

    bar_arrive(s_full);
}

__device__ __forceinline__ void build_plan(Plan* plan, const TokenMeta* __restrict__ meta, int M, int grid) {
    int n_grps = 0, cur_rows = 0, row_cursor = 0, cur_poff = -1, cur_khi = 0;
    for (int i = 0; i < M; ++i) {
        const TokenMeta tm = meta[i];
        if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) continue;
        const int kh = (tm.tree_base_kv >= 0) ? tm.kv_len
                     : ((tm.kv_pos + 1 < tm.kv_len) ? (tm.kv_pos + 1) : tm.kv_len);
        if (cur_rows > 0 && (tm.page_off != cur_poff || cur_rows == A_W)) {
            if (n_grps < MAX_GRPS) {
                plan->grp_page_off[n_grps] = cur_poff;
                plan->grp_k_hi[n_grps]     = cur_khi;
                plan->grp_n_tiles[n_grps]  = (cur_khi + TILE - 1) / TILE;
                plan->grp_row_off[n_grps]  = (int16_t)(row_cursor - cur_rows);
                plan->grp_n_rows[n_grps]   = (int16_t)cur_rows;
                ++n_grps;
            }
            cur_rows = 0; cur_khi = 0;
        }
        if (n_grps >= MAX_GRPS) break;
        if (cur_rows == 0) { cur_poff = tm.page_off; cur_khi = kh; }
        else if (kh > cur_khi) cur_khi = kh;
        plan->row_idx[row_cursor++] = (int16_t)i;
        ++cur_rows;
    }
    if (cur_rows > 0 && n_grps < MAX_GRPS) {
        plan->grp_page_off[n_grps] = cur_poff;
        plan->grp_k_hi[n_grps]     = cur_khi;
        plan->grp_n_tiles[n_grps]  = (cur_khi + TILE - 1) / TILE;
        plan->grp_row_off[n_grps]  = (int16_t)(row_cursor - cur_rows);
        plan->grp_n_rows[n_grps]   = (int16_t)cur_rows;
        ++n_grps;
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
        if (s < 1) s = 1;
        if (s > nt) s = nt;
        plan->grp_n_splits[g] = (int16_t)s;
        used_pairs += s;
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
    if (total_units > PART_UNITS_CAP) {
        total_units = 0; any_split = 0;
        for (int g = 0; g < n_grps; ++g) {
            plan->grp_n_splits[g] = 1; plan->grp_split0[g] = total_units; total_units += GL_N_HEAD_KV;
        }
    }
    plan->any_split = any_split;
    plan->total_split_units = total_units;
}

} // namespace gi8
