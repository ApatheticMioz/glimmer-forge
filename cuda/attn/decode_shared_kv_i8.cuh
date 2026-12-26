#pragma once
#include "common.cuh"

// Shared constants, SMEM plan, and Q4_1 -> INT8 unsigned-bias widening helpers
// for gqa16_global_i8_persistent_kernel.

namespace gi8 {

static constexpr int TILE          = 64;
static constexpr int WARPS         = 16;
static constexpr int THREADS       = WARPS * 32; // 512
static constexpr int RAW_RING      = 3;
static constexpr int RAW_BYTES     = 10240;      // 4096 K_qs + 4096 V_qs + 1024 K_dm + 1024 V_dm
static constexpr int T8_K_OFF      = 16384;      // float2[64] = (S_k*k_mul, -MAGIC*S_k*k_mul)
static constexpr int T8_V_OFF      = 16896;      // half[64] = v_scale(S_v)
static constexpr int T8_BYTES      = 17024;      // 16384 + 512 + 128 (128B aligned)
static constexpr int MAX_GRPS      = 48;
static constexpr int MAX_M         = 256;
static constexpr int PART_UNITS_CAP = 256;       // 256 * 16 * 16 * 128 * 4 B = 32 MiB <= part_o

// Dynamic SMEM layout (128B aligned base, total <= 94 KiB <= 99 KiB on sm_86):
static constexpr int OFF_Q    = 0;
static constexpr int OFF_RAW  = OFF_Q + WARPS * 2048;         // 32768
static constexpr int OFF_T8   = OFF_RAW + RAW_RING * RAW_BYTES; // 63488
static constexpr int OFF_LO   = OFF_T8 + T8_BYTES;            // 80512
static constexpr int OFF_MQ   = OFF_LO + THREADS * 16;        // 88704
static constexpr int OFF_TM   = OFF_MQ + 16;                  // 88720 (TokenMeta[16] = 512 B)
static constexpr int OFF_QI   = OFF_TM + WARPS * (int)sizeof(TokenMeta); // 89232 (int2[16] + uint2[16][8])
static constexpr int OFF_PLAN = OFF_QI + WARPS * 8 + WARPS * 64 + 64;    // 90448 (64 B for ctx)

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

static constexpr int SMEM_BYTES = ((OFF_PLAN + (int)sizeof(Plan) + 127) / 128) * 128;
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

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

__device__ __forceinline__ void issue_raw_tile(
    char* s_raw_slot,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv, int t_idx, int tid
) {
    const int lp   = t_idx >> 1;
    const int off0 = (t_idx & 1) << 6;
    const int pp   = page_tbl[page_off + lp];
    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
    const uint32_t dst_base = attn_smem_addr(s_raw_slot);
    if (tid < 256) {
        attn_cp16_cg(dst_base + (uint32_t)(tid * 16), kv_pool + hb + (size_t)off0 * 64 + (size_t)tid * 16);
    } else {
        const int u = tid - 256;
        attn_cp16_cg(dst_base + 4096u + (uint32_t)(u * 16), kv_pool + hb + 8192 + (size_t)off0 * 64 + (size_t)u * 16);
    }
    if (tid < 64) {
        attn_cp16_cg(dst_base + 8192u + (uint32_t)(tid * 16), kv_pool + hb + 16384 + (size_t)off0 * 16 + (size_t)tid * 16);
    } else if (tid < 128) {
        const int u = tid - 64;
        attn_cp16_cg(dst_base + 9216u + (uint32_t)(u * 16), kv_pool + hb + 18432 + (size_t)off0 * 16 + (size_t)u * 16);
    }
}

__device__ __forceinline__ void dm_to_mc(
    half2 dm_h2, bool valid, bool is_v, uint32_t& m_out, uint32_t& c_out, float& s_out
) {
    const float2 df = valid ? __half22float2(dm_h2) : make_float2(0.0f, 0.0f);
    float big = valid ? fmaxf(fabsf(df.y), fabsf(fmaf(15.0f, df.x, df.y))) : 0.0f;
    // ALL 32 lanes must participate even when !valid (odd kv_len mixes valid/invalid keys in a warp!).
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 4));
    big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, 8));
    if (!valid) { m_out = 0u; c_out = 32896u; s_out = is_v ? 0x1p-14f : 0.0f; return; }
    const float S = up5(fmaxf(big * (1.0f / 127.0f), is_v ? 0x1p-14f : 0.0f));
    const float z = 256.0f / S;
    int m_i = __float2int_rn(df.x * z);
    int c_i = __float2int_rn(df.y * z + 32896.0f);
    m_out = (uint32_t)(m_i < 0 ? 0 : (m_i > 8191 ? 8191 : m_i));
    c_out = (uint32_t)(c_i < 0 ? 0 : (c_i > 65535 ? 65535 : c_i));
    s_out = S;
}

__device__ __forceinline__ void widen_k_and_vdm(
    char* s_raw_slot, char* s_t8, int tk0, int k_hi, float k_mul, int tid
) {
    const uint32_t* kqs = reinterpret_cast<const uint32_t*>(s_raw_slot);
    const half2*    kdm = reinterpret_cast<const half2*>(s_raw_slot + 8192);
    uint32_t*       vdm = reinterpret_cast<uint32_t*>(s_raw_slot + 9216);
    float2*         sk  = reinterpret_cast<float2*>(s_t8 + T8_K_OFF);
    __half*         sv  = reinterpret_cast<__half*>(s_t8 + T8_V_OFF);

    const int kl_lo = tid >> 4;
    const int c     = tid & 15;
    const int g     = c >> 2;
    const int t     = c & 3;
    const int h_xor = g >> 1;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kl = kl_lo + it * 32;
        const bool valid = (tk0 + kl < k_hi);
        uint32_t m_u, c_u;
        float S;
        dm_to_mc(kdm[kl * 4 + g], valid, false, m_u, c_u, S);
        const uint2 pk = valid ? pack_k_pair(kqs[kl * 16 + c], m_u, c_u) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(s_t8 + kl * 128 + ((h_xor ^ (kl & 1)) * 64) + t * 16 + (g & 1) * 8) = pk;
        if (g == 0 && t == 0) {
            const float s_sc = S * k_mul;
            sk[kl] = valid ? make_float2(s_sc, -FA8_MAGIC * s_sc) : make_float2(0.0f, 0.0f);
        }
        const half2 vd_h = *reinterpret_cast<const half2*>(vdm + kl * 4 + g);
        dm_to_mc(vd_h, valid, true, m_u, c_u, S);
        vdm[kl * 4 + g] = m_u | (c_u << 16);
        if (g == 0 && t == 0) sv[rec_at(kl)] = valid ? __float2half_rn(S * 256.0f) : __float2half_rn(0.0f);
    }
}

__device__ __forceinline__ void widen_v(
    const char* s_raw_slot, char* s_t8, int tk0, int k_hi, int u
) {
    // Only 256 unique (q, tk, t, G) shares exist (bit 8 unused); guard avoids duplicate work.
    if (u >= 256) return;
    const int q  = u & 3;
    const int tk = (u >> 5) & 3;
    const int t  = ((u >> 2) & 1) | (((u >> 7) & 1) << 1);
    const int G  = (u >> 3) & 3;
    const int k0 = q * 16 + tk * 2;
    const int ks[4] = { k0, k0 + 1, k0 + 8, k0 + 9 };
    const uint32_t* vqs = reinterpret_cast<const uint32_t*>(s_raw_slot + 4096);
    const uint32_t* vmc = reinterpret_cast<const uint32_t*>(s_raw_slot + 9216);

    uint32_t p[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kl = ks[i];
        if (tk0 + kl < k_hi) {
            const uint32_t mc = vmc[kl * 4 + G];
            widen_u(vqs[kl * 16 + G * 4 + t], mc & 0xffffu, mc >> 16, p[i]);
        } else {
            p[i][0] = p[i][1] = p[i][2] = p[i][3] = 0x80008000u;
        }
    }
    char* vm = s_t8 + 8192;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = __byte_perm(p[0][i], p[1][i], 0x7351u);
        const uint32_t hi = __byte_perm(p[2][i], p[3][i], 0x7351u);
        const int d = 32 * G + 16 * (i >> 1) + 4 * t + (i & 1);
        uint32_t* o = reinterpret_cast<uint32_t*>(vm + v_place(d * 4 + tk) * 16 + q * 4);
        o[0]  = __byte_perm(lo, hi, 0x5410u) ^ 0x80808080u;
        o[32] = __byte_perm(lo, hi, 0x7632u) ^ 0x80808080u;
    }
}

__device__ __forceinline__ void build_plan(Plan* plan, const TokenMeta* __restrict__ meta, int M, int grid) {
    int n_grps = 0, cur_rows = 0, row_cursor = 0, cur_poff = -1, cur_khi = 0;
    for (int i = 0; i < M; ++i) {
        const TokenMeta tm = meta[i];
        if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) continue;
        const int kh = (tm.tree_base_kv >= 0) ? tm.kv_len
                     : ((tm.kv_pos + 1 < tm.kv_len) ? (tm.kv_pos + 1) : tm.kv_len);
        if (cur_rows > 0 && (tm.page_off != cur_poff || cur_rows == WARPS)) {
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
