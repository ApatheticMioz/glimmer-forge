#include "decode_shared_kv_i8.cuh"

// Dedicated 1-launch TILE=64 INT8 TC kernels for shared-KV
// single-sequence global Q4_1 attention (M = 1..12, including 480K/900K decode).
//
// Three register-tailored specializations (measured at --register-usage-level=5):
//   - fast12  (M=9..12): 12W + 4LD, A_S=4, 1 CTA/SM,  512 thr, 128 regs,
//              0 B stack / 0 B spills on sm_86, sm_89, and sm_120
//              (98,688 B SMEM <= 101,376 B; grid = sms).
//   - fast8   (M=5..8) :  8W + 4LD, A_S=4, 1 CTA/SM,  384 thr, REG_LO=false
//              (SMEM-backed L/off, as fast12), 88,192 B SMEM (<= 101,376 B;
//              grid = sms). 168 regs, 0 B stack / 0 B spills on sm_86
//              (was 168 regs with 8 B stack / 4 B spills).
//   - fast4x2 (M=1..4) :  4W + 4LD, A_S=2, 2 CTAs/SM, 256 thr, 128 regs,
//              0 B stack / 0 B spills on sm_86 (grid = 2*sms).
//
// Shared design:
//   - Main kernel runs ONLY 100% full-visible 64-key tiles [0, full_tiles).
//   - Zero-barrier warp-local coalesced V loader (uint4 + shfl_xor(..., 4)).
//   - Tile-constant sv max-reduction hoisted from compute warps to 4 loader warps.
//   - Lossless half K-scale plane (up5() has 4-bit mantissa; k_mul folded into sq_r).
//   - bar_wait_asleep keeps waiting warps off the SM warp scheduler.
//   - n+=2 PV pairing, fmaf rescale, exact tail keys folded in FP32 by 4-way split combine.
//   - Mbarriers are initialized once per launch and the tile loop is a single
//     pass (no reuse), so no mbarrier.inval is needed before exit; the
//     persistent siblings inval only before re-initializing on reuse.

namespace gi8f {

static constexpr int TILE      = 64;
static constexpr int A_LD      = 4;
static constexpr int T8_K_OFF  = 16384; // half[64] lossless up5 S_k (128 B)
static constexpr int T8_V_OFF  = 16512; // half[64] permuted S_v * 256 (128 B)
static constexpr int T8_SV_OFF = 16640; // float[4] per-loader-warp max S_v (16 B)
static constexpr int T8_BYTES  = 16768; // 128 B aligned

template<int A_W, int A_S, int MAX_BLK, bool REG_LO>
struct PlanCfg {
    static constexpr int WARPS        = A_W + A_LD;
    static constexpr int THREADS_COMP = A_W * 32;
    static constexpr int THREADS      = WARPS * 32;
    static constexpr int OFF_T8       = 0;
    static constexpr int OFF_Q        = OFF_T8   + A_S * T8_BYTES;
    static constexpr int OFF_LO       = OFF_Q    + A_W * 2048;
    static constexpr int OFF_BARS     = OFF_LO   + (REG_LO ? 0 : THREADS_COMP * 16);
    static constexpr int OFF_SQ       = OFF_BARS + A_S * 16;
    static constexpr int OFF_HDR      = OFF_SQ   + A_W * 64;
    static constexpr int SMEM_BYTES   = ((OFF_HDR + 32 + 127) / 128) * 128;
    static_assert(SMEM_BYTES * MAX_BLK <= 101376, "fast kernel SMEM exceeds 99 KiB on sm_86");
};

using Cfg12  = PlanCfg<12, 4, 1, false>;
using Cfg8   = PlanCfg< 8, 4, 1, false>; // REG_LO=false: L/off in SMEM (was true: 168 regs, 4 B spills)
using Cfg4x2 = PlanCfg< 4, 2, 2, false>;

__device__ __forceinline__ void mma_s8(uint32_t (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_0(uint32_t (&c)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t m) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(m));
}
__device__ __forceinline__ void mma_u8(uint32_t (&c)[4], const uint32_t (&p)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u8_0(uint32_t (&c)[4], const uint32_t (&p)[4], uint32_t b0, uint32_t b1, uint32_t m) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(b0), "r"(b1), "r"(m));
}

__device__ __forceinline__ __half2 dither_h2(int j) {
    const float d0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f;
    const float d1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
    return __floats2half2_rn(d0 > -0.25f ? d0 : -0.25f, d1 > -0.25f ? d1 : -0.25f);
}

// Store 4 widened K uint2s and lossless fp16 K/V scales (k_mul is folded into sq_r).
__device__ __forceinline__ void t4_store_k_u(
    const uint4& a, const uint4& b, const uint4& c, char* s_t8, int u
) {
    const int key = u >> 2, g = u & 3;
    const uint32_t rg = (g == 0) ? b.x : (g == 1) ? b.y : (g == 2) ? b.z : b.w;
    const uint32_t mk = rg & 0x1fffu;
    const uint32_t ck = rg >> 16;
    const int kbase = key * 128 + (((g >> 1) ^ (key & 1)) * 64) + (g & 1) * 8;
    *reinterpret_cast<uint2*>(s_t8 + kbase + 0)  = gi8::pack_k_pair(a.x, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 16) = gi8::pack_k_pair(a.y, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 32) = gi8::pack_k_pair(a.z, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 48) = gi8::pack_k_pair(a.w, mk, ck);
    if (g == 0) {
        reinterpret_cast<__half*>(s_t8 + T8_K_OFF)[key] = __float2half_rn(global_kv_rec_scale_u4(b));
        reinterpret_cast<__half*>(s_t8 + T8_V_OFF)[gi8::rec_at(key)] =
            __float2half_rn(global_kv_rec_scale_u4(c) * 256.0f);
    }
}

// Zero-barrier warp-local coalesced V loader (1 warp = 16 consecutive keys,
// two 512 B uint4 loads + two 128 B vdm loads, shfl_xor(..., 4) pairs adjacent keys).
template<int A_W, int A_S>
__device__ __forceinline__ void load_and_widen_full_tile(
    char* s_t8, uint64_t* s_empty, uint64_t* s_full,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv,
    int tile_idx, int u, int it
) {
    const int lp  = tile_idx >> 1;
    const int t64 = tile_idx & 1;
    const int pp  = page_tbl[page_off + lp];
    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                    + (size_t)t64 * KV_GLOBAL_TILE_BYTES;
    const uint8_t* const base = kv_pool + hb;
    const uint4* const kqs_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KQS_OFF);
    const uint4* const vqs_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_VQS_OFF);
    const uint4* const kdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_KDM_OFF);
    const uint4* const vdm_u4 = reinterpret_cast<const uint4*>(base + KV_GLOBAL_T_VDM_OFF);
    const uint32_t* const vdm_u32 = reinterpret_cast<const uint32_t*>(vdm_u4);

    // 100% coalesced prefetch of ALL K + V + dm before waiting on empty[slot].
    const int u2 = u + 128;
    const uint4 k0_a = gi8::gi8_ld_cs_u4(kqs_u4 + u);
    const uint4 k1_a = gi8::gi8_ld_cs_u4(kqs_u4 + u2);
    const uint4 k0_b = gi8::gi8_ld_cs_u4(kdm_u4 + (u >> 2));
    const uint4 k1_b = gi8::gi8_ld_cs_u4(kdm_u4 + (u2 >> 2));
    const uint4 k0_c = gi8::gi8_ld_cs_u4(vdm_u4 + (u >> 2));
    const uint4 k1_c = gi8::gi8_ld_cs_u4(vdm_u4 + (u2 >> 2));

    const int q_w = u >> 5, lane_ld = u & 31;
    const int k_off = lane_ld >> 2, G_w = lane_ld & 3, tk_w = k_off >> 1, kp_w = k_off & 1;
    const uint4 vqa = gi8::gi8_ld_cs_u4(vqs_u4 + q_w * 64 + lane_ld);
    const uint4 vqb = gi8::gi8_ld_cs_u4(vqs_u4 + q_w * 64 + 32 + lane_ld);
    const uint32_t vra = gi8::gi8_ld_cs_u32(vdm_u32 + q_w * 64 + lane_ld);
    const uint32_t vrb = gi8::gi8_ld_cs_u32(vdm_u32 + q_w * 64 + 32 + lane_ld);

    if (it >= A_S) gi8::bar_wait_asleep(s_empty, (uint32_t)(((it / A_S) - 1) & 1));

    t4_store_k_u(k0_a, k0_b, k0_c, s_t8, u);
    t4_store_k_u(k1_a, k1_b, k1_c, s_t8, u2);

    // Hoist tile-constant sv max-reduction into the 4 loader warps (1x/tile instead of A_W x).
    float sv_l = 0x1p-6f;
    if ((u & 3) == 0) {
        sv_l = fmaxf(sv_l, __half2float(__float2half_rn(global_kv_rec_scale_u4(k0_c) * 256.0f)));
        sv_l = fmaxf(sv_l, __half2float(__float2half_rn(global_kv_rec_scale_u4(k1_c) * 256.0f)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sv_l = fmaxf(sv_l, __shfl_xor_sync(0xffffffffu, sv_l, off));
    if (lane_ld == 0) reinterpret_cast<float*>(s_t8 + T8_SV_OFF)[q_w] = sv_l;

    // Warp-local V transpose (zero SMEM staging, zero bar.sync 3).
    const uint32_t vqa_p0 = __shfl_xor_sync(0xffffffffu, kp_w ? vqa.x : vqa.z, 4);
    const uint32_t vqa_p1 = __shfl_xor_sync(0xffffffffu, kp_w ? vqa.y : vqa.w, 4);
    const uint32_t vqb_p0 = __shfl_xor_sync(0xffffffffu, kp_w ? vqb.x : vqb.z, 4);
    const uint32_t vqb_p1 = __shfl_xor_sync(0xffffffffu, kp_w ? vqb.y : vqb.w, 4);
    const uint32_t vra_p  = __shfl_xor_sync(0xffffffffu, vra, 4);
    const uint32_t vrb_p  = __shfl_xor_sync(0xffffffffu, vrb, 4);

    const uint4 vr = kp_w ? make_uint4(vra_p, vra, vrb_p, vrb) : make_uint4(vra, vra_p, vrb, vrb_p);
    const uint32_t a0_s = kp_w ? vqa.z : vqa.x, a1_s = kp_w ? vqa.w : vqa.y;
    const uint32_t b0_s = kp_w ? vqb.z : vqb.x, b1_s = kp_w ? vqb.w : vqb.y;
    const uint4 va0 = kp_w ? make_uint4(vqa_p0, a0_s, vqb_p0, b0_s) : make_uint4(a0_s, vqa_p0, b0_s, vqb_p0);
    const uint4 va1 = kp_w ? make_uint4(vqa_p1, a1_s, vqb_p1, b1_s) : make_uint4(a1_s, vqa_p1, b1_s, vqb_p1);

    char* const vm_base = s_t8 + 8192;
    #pragma unroll
    for (int sub_t = 0; sub_t < 2; ++sub_t) {
        const uint4& va = (sub_t == 0) ? va0 : va1;
        const int tv = kp_w * 2 + sub_t;
        uint32_t p[4][4];
        gi8::widen_u(va.x, vr.x & 0x1fffu, vr.x >> 16, p[0]);
        gi8::widen_u(va.y, vr.y & 0x1fffu, vr.y >> 16, p[1]);
        gi8::widen_u(va.z, vr.z & 0x1fffu, vr.z >> 16, p[2]);
        gi8::widen_u(va.w, vr.w & 0x1fffu, vr.w >> 16, p[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = __byte_perm(p[0][i], p[1][i], 0x7351u);
            const uint32_t hi = __byte_perm(p[2][i], p[3][i], 0x7351u);
            const int d = 32 * G_w + 16 * (i >> 1) + 4 * tv + (i & 1);
            const int quad = d * 4 + tk_w;
            uint32_t* o = reinterpret_cast<uint32_t*>(
                vm_base + ((quad ^ (((quad >> 4) & 1) | (((quad >> 7) & 3) << 1))) << 4) + q_w * 4
            );
            o[0]  = __byte_perm(lo, hi, 0x5410u) ^ 0x80808080u;
            o[32] = __byte_perm(lo, hi, 0x7632u) ^ 0x80808080u;
        }
    }
    __syncwarp();
    gi8::bar_arrive_flat(s_full);
}

} // namespace gi8f

template<int A_W, int A_S, int MAX_BLK, bool REG_LO>
__global__ void __launch_bounds__(gi8f::PlanCfg<A_W, A_S, MAX_BLK, REG_LO>::THREADS, MAX_BLK)
gqa16_global_i8_fast_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    int M, int layer_idx, int n_layers, float k_mul
) {
    using C = gi8f::PlanCfg<A_W, A_S, MAX_BLK, REG_LO>;
    extern __shared__ __align__(128) char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int* const s_hdr = reinterpret_cast<int*>(sm + C::OFF_HDR);
    uint64_t* const s_full  = reinterpret_cast<uint64_t*>(sm + C::OFF_BARS);
    uint64_t* const s_empty = s_full + A_S;

    if (tid == 0) {
        const int n_splits = gridDim.x >> 1;
        const int hkv = blockIdx.x / n_splits;
        const int sp  = blockIdx.x - hkv * n_splits;
        int min_qfe = 0x7fffffff, p_off = -1;
        for (int i = 0; i < M; ++i) {
            const TokenMeta tm = meta[i];
            if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) continue;
            if (p_off < 0) p_off = tm.page_off;
            const int qkh = (tm.tree_base_kv >= 0) ? tm.kv_len : min(tm.kv_pos + 1, tm.kv_len);
            const int qfe = (tm.tree_base_kv >= 0) ? min(tm.tree_base_kv, tm.kv_len) : qkh;
            if (qfe < min_qfe) min_qfe = qfe;
        }
        const int full_tiles = (p_off >= 0 && min_qfe > 0 && min_qfe < 0x7fffffff) ? (min_qfe / gi8f::TILE) : 0;
        const int t_per = (full_tiles + n_splits - 1) / n_splits;
        const int t_lo  = sp * t_per;
        const int t_hi  = min(t_lo + t_per, full_tiles);
        s_hdr[0] = p_off;
        s_hdr[1] = full_tiles;
        s_hdr[2] = t_lo;
        s_hdr[3] = (t_hi > t_lo) ? (t_hi - t_lo) : 0;
        s_hdr[4] = hkv;
        #pragma unroll
        for (int s = 0; s < A_S; ++s) {
            gi8::bar_init(&s_full[s], gi8f::A_LD);
            gi8::bar_init(&s_empty[s], A_W);
        }
    }
    __syncthreads();

    const int n_loop = s_hdr[3];
    if (n_loop <= 0 || s_hdr[0] < 0) {
        if (warp < M && t == 0) {
            const size_t base_h = ((size_t)blockIdx.x * A_W + warp) * 16;
            reinterpret_cast<float2*>(part_L)[base_h + g]     = make_float2(-1e37f, 0.0f);
            reinterpret_cast<float2*>(part_L)[base_h + g + 8] = make_float2(-1e37f, 0.0f);
        }
        return;
    }

    if (warp >= A_W) {
        const int ld_tid = tid - C::THREADS_COMP;
        const int p_off = s_hdr[0], t_lo = s_hdr[2], hkv = s_hdr[4];
        #pragma unroll 1
        for (int it = 0; it < n_loop; ++it) {
            const int sl = it & (A_S - 1);
            gi8f::load_and_widen_full_tile<A_W, A_S>(
                sm + C::OFF_T8 + sl * gi8f::T8_BYTES,
                &s_empty[sl], &s_full[sl],
                kv_pool, page_tbl, p_off, layer_idx, n_layers, hkv,
                t_lo + it, ld_tid, it
            );
        }
        return;
    }

    // Quantize Q into SMEM and fold k_mul into sq_r (so T8_K_OFF stores lossless half S_k).
    if (warp < M) {
        const int hkv = s_hdr[4];
        uint32_t qw[4][4];
        __half2 sq[2];
        #pragma unroll
        for (int a = 0; a < 2; ++a) {
            const half* q_ptr = Q + ((size_t)warp * GL_N_HEAD + hkv * 16 + g + a * 8) * GL_HEAD_DIM;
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
            sq[a] = fa8_dup(((am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f) * k_mul);
            const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qw[i >> 1][a + 2 * (i & 1)] =
                    ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][0] * inv)))       |
                    ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][1] * inv)) << 8)  |
                    ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][2] * inv)) << 16) |
                    ((uint32_t)(uint8_t)clamp_s8(__float2int_rn(qv[i][3] * inv)) << 24);
            }
        }
        uint4* const qp_w = reinterpret_cast<uint4*>(sm + C::OFF_Q + warp * 2048) + lane;
        #pragma unroll
        for (int s = 0; s < 4; ++s) qp_w[s * 32] = make_uint4(qw[s][0], qw[s][1], qw[s][2], qw[s][3]);
        if (t == 0) reinterpret_cast<uint2*>(sm + C::OFF_SQ)[warp * 8 + g] = make_uint2(fa8_hu(sq[0]), fa8_hu(sq[1]));
        if constexpr (!REG_LO) {
            reinterpret_cast<float4*>(sm + C::OFF_LO)[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const uint4* const qp = reinterpret_cast<const uint4*>(sm + C::OFF_Q + warp * 2048) + lane;
    [[maybe_unused]] float4* const lo = REG_LO ? nullptr : (reinterpret_cast<float4*>(sm + C::OFF_LO) + tid);
    const uint2 sq_u = (warp < M) ? reinterpret_cast<const uint2*>(sm + C::OFF_SQ)[warp * 8 + g] : make_uint2(0u, 0u);
    const __half2 sq_r[2] = { *reinterpret_cast<const __half2*>(&sq_u.x), *reinterpret_cast<const __half2*>(&sq_u.y) };
    float M_acc[2] = { -1e37f, -1e37f };
    [[maybe_unused]] float L_reg[2] = { 0.0f, 0.0f };
    [[maybe_unused]] float off_reg[2] = { 0.0f, 0.0f };
    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    const uint32_t n_tiles_u = (uint32_t)s_hdr[3];
    #pragma unroll 1
    for (uint32_t fi_u = 0; fi_u < n_tiles_u; ++fi_u) {
        const uint32_t sl = fi_u & (A_S - 1);
        const char* sl_p = sm + C::OFF_T8 + sl * gi8f::T8_BYTES;
        gi8::bar_wait_asleep(&s_full[sl], (fi_u / A_S) & 1u);
        if (warp >= M) {
            gi8::bar_arrive_flat(&s_empty[sl]);
            continue;
        }
        __half2 sc[8][2];
        {
            const uint4* kp0 = reinterpret_cast<const uint4*>(sl_p + g * 128 + ((g & 1) * 64)) + t;
            const uint4* kp1 = reinterpret_cast<const uint4*>(sl_p + g * 128 + (((g ^ 1) & 1) * 64)) + t;
            const uint4 qu0 = qp[0], qv0 = qp[32], qu1 = qp[64], qv1 = qp[96];
            const __half* sk_p = reinterpret_cast<const __half*>(sl_p + gi8f::T8_K_OFF);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t c_acc[4];
                const uint4 b0 = kp0[j * 64];
                gi8f::mma_s8_0(c_acc, qu0, b0.x, b0.y, FA8_IMAGIC);
                gi8f::mma_s8(c_acc, qv0, b0.z, b0.w);
                const uint4 b1 = kp1[j * 64];
                gi8f::mma_s8(c_acc, qu1, b1.x, b1.y);
                gi8f::mma_s8(c_acc, qv1, b1.z, b1.w);
                const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(sk_p + j * 8 + t * 2));
                const float kyx = -FA8_MAGIC * kf.x, kyy = -FA8_MAGIC * kf.y;
                sc[j][0] = __floats2half2_rn(fmaf(__uint_as_float(c_acc[0]), kf.x, kyx),
                                             fmaf(__uint_as_float(c_acc[1]), kf.y, kyy));
                sc[j][1] = __floats2half2_rn(fmaf(__uint_as_float(c_acc[2]), kf.x, kyx),
                                             fmaf(__uint_as_float(c_acc[3]), kf.y, kyy));
            }
        }
        const uint4* vs = reinterpret_cast<const uint4*>(sl_p + gi8f::T8_V_OFF) + t * 2;
        const uint4 v0 = vs[0], v1 = vs[1];
        uint32_t vz[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        const float4 sv4 = *reinterpret_cast<const float4*>(sl_p + gi8f::T8_SV_OFF);
        const float sv = fmaxf(fmaxf(sv4.x, sv4.y), fmaxf(sv4.z, sv4.w));

        float mx[2], ref[2], lt[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            mx[r] = fa8_hmaxf(__hmax2(
                __hmax2(__hmax2(sc[0][r], sc[1][r]), __hmax2(sc[2][r], sc[3][r])),
                __hmax2(__hmax2(sc[4][r], sc[5][r]), __hmax2(sc[6][r], sc[7][r]))));
        #pragma unroll
        for (int i = 1; i < 4; i <<= 1) {
            mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], i));
            mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], i));
        }
        uint32_t P[2][4];
        {
            const __half2 z = fa8_dup(__fdividef(254.0f, sv));
            __half2 md[2], l[2] = { fa8_dup(0.0f), fa8_dup(0.0f) };
            uint32_t lo_p[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const __half mh = __float2half_rd(-(fmaxf(mx[r], -60000.0f) * __half2float(__low2half(sq_r[r]))));
                md[r] = __halves2half2(mh, mh); ref[r] = -__half2float(mh);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 w = __hmul2(*reinterpret_cast<const __half2*>(&vz[j]), z);
                const __half2 d = gi8f::dither_h2(j);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half2 p = fa8_h2ex2(__hfma2(sc[j][r], sq_r[r], md[r]));
                    l[r] = __hadd2(l[r], p);
                    const uint32_t b = fa8_hu(__hadd2(__hfma2(p, w, d), fa8_dup(1024.0f)));
                    if (j & 1) P[j >> 2][(j & 2) + r] = __byte_perm(lo_p[r], b, 0x6420u);
                    else       lo_p[r] = b;
                }
            }
            const float2 l0 = __half22float2(l[0]), l1 = __half22float2(l[1]);
            lt[0] = l0.x + l0.y; lt[1] = l1.x + l1.y;
        }
        float L[2], off[2], f_s[2], al[2];
        if constexpr (REG_LO) {
            L[0] = L_reg[0]; L[1] = L_reg[1]; off[0] = off_reg[0]; off[1] = off_reg[1];
        } else {
            const float4 x = *lo;
            L[0] = x.x; L[1] = x.y; off[0] = x.z; off[1] = x.w;
        }
        bool move = false;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float m = fmaxf(M_acc[r], ref[r]), be = gi8::ex2(ref[r] - m);
            move |= (m != M_acc[r]);
            al[r] = gi8::ex2(M_acc[r] - m); L[r] = fmaf(L[r], al[r], lt[r] * be); M_acc[r] = m;
            f_s[r] = be * sv * (1.0f / 65024.0f);
        }
        if (__any_sync(0xffffffffu, move)) {
            const float n0 = -off[0] * al[0], n1 = -off[1] * al[1];
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] = fmaf(o[n][0], al[0], n0); o[n][1] = fmaf(o[n][1], al[0], n0);
                o[n][2] = fmaf(o[n][2], al[1], n1); o[n][3] = fmaf(o[n][3], al[1], n1);
            }
            off[0] = off[1] = 0.0f;
        }
        #pragma unroll
        for (int n = 0; n < 16; n += 2) {
            const uint4 va = *reinterpret_cast<const uint4*>(sl_p + 8192 + gi8::v_base(n, lane) + n * 512);
            const uint4 vb = *reinterpret_cast<const uint4*>(sl_p + 8192 + gi8::v_base(n + 1, lane) + (n + 1) * 512);
            if (n == 14) {
                __syncwarp();
                gi8::bar_arrive_flat(&s_empty[sl]);
            }
            uint32_t ca[4], cb[4];
            gi8f::mma_u8_0(ca, P[0], va.x, va.y, FA8_IMAGIC);
            gi8f::mma_u8_0(cb, P[0], vb.x, vb.y, FA8_IMAGIC);
            gi8f::mma_u8(ca, P[1], va.z, va.w);
            gi8f::mma_u8(cb, P[1], vb.z, vb.w);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[n][e]     = fmaf(__uint_as_float(ca[e]), f_s[e >> 1], o[n][e]);
                o[n + 1][e] = fmaf(__uint_as_float(cb[e]), f_s[e >> 1], o[n + 1][e]);
            }
        }
        off[0] = fmaf(FA8_MAGIC, f_s[0], off[0]);
        off[1] = fmaf(FA8_MAGIC, f_s[1], off[1]);
        if constexpr (REG_LO) {
            L_reg[0] = L[0]; L_reg[1] = L[1]; off_reg[0] = off[0]; off_reg[1] = off[1];
        } else {
            *lo = make_float4(L[0], L[1], off[0], off[1]);
        }
    }

    if (warp < M) {
        float L_acc[2], off_s[2];
        if constexpr (REG_LO) {
            L_acc[0] = L_reg[0]; L_acc[1] = L_reg[1]; off_s[0] = off_reg[0]; off_s[1] = off_reg[1];
        } else {
            const float4 lo_v = *lo;
            L_acc[0] = lo_v.x; L_acc[1] = lo_v.y; off_s[0] = lo_v.z; off_s[1] = lo_v.w;
        }
        float inv_l[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const bool any = (M_acc[r] > -1e20f);
            L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 1)) : 0.0f;
            L_acc[r] = any ? (L_acc[r] + __shfl_xor_sync(0xffffffffu, L_acc[r], 2)) : 0.0f;
            if (!any) M_acc[r] = -1e37f;
            inv_l[r] = (any && L_acc[r] > 0.0f) ? (1.0f / L_acc[r]) : 0.0f;
        }
        const size_t base_h = ((size_t)blockIdx.x * A_W + warp) * 16;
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

// Vectorized Q4_1 4-element decode (1 uint32_t load + 1 dm decode per 4 elems).
__device__ __forceinline__ float4 load_q4_kv4_vec(
    const uint8_t* __restrict__ qs, uint32_t rg, float S_over_256, int tk, int d0
) {
    const int g = d0 >> 5;
    const int sub = d0 & 31;
    const float2 dmf = global_kv_decode_dm(rg, S_over_256);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(qs + tk * 64 + g * 16 + (sub & 15));
    const int shift = (sub < 16) ? 0 : 4;
    return make_float4(
        fmaf(dmf.x, (float)((w >> shift) & 0xFu), dmf.y),
        fmaf(dmf.x, (float)((w >> (shift + 8)) & 0xFu), dmf.y),
        fmaf(dmf.x, (float)((w >> (shift + 16)) & 0xFu), dmf.y),
        fmaf(dmf.x, (float)((w >> (shift + 24)) & 0xFu), dmf.y)
    );
}

// Combines n_splits full-visible partials AND folds the exact remaining tail keys
// [tail_start, row_khi) (<= 128 keys: partial tile + ZE tree) cooperatively via
// shared memory. Grid dim3(M, GL_N_HEAD_KV, 4) splits the 16 Q heads 4 ways
// (4 warps/CTA, 1 Q head/warp, 56 regs, 0 spills).
template<int A_W>
__global__ void __launch_bounds__(128, 4)
gqa16_global_i8_fast_combine_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int plan_grid, int layer_idx, int n_layers, float k_mul
) {
    const int row  = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int hgrp = blockIdx.z;
    if (row >= M) return;
    const TokenMeta tm = meta[row];
    if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) return;

    __shared__ int s_tail_start;
    __shared__ __align__(16) half2 s_kc[32][64];
    __shared__ __align__(16) half2 s_vc[32][64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wh = hgrp * 4 + warp;

    if (tid == 0) {
        int min_qfe = 0x7fffffff;
        for (int i = 0; i < M; ++i) {
            const TokenMeta tmi = meta[i];
            if (tmi.page_off < 0 || tmi.swa_slot < 0 || tmi.kv_len <= 0) continue;
            const int qkh_i = (tmi.tree_base_kv >= 0) ? tmi.kv_len : min(tmi.kv_pos + 1, tmi.kv_len);
            const int qfe_i = (tmi.tree_base_kv >= 0) ? min(tmi.tree_base_kv, tmi.kv_len) : qkh_i;
            if (qfe_i < min_qfe) min_qfe = qfe_i;
        }
        s_tail_start = (min_qfe > 0 && min_qfe < 0x7fffffff) ? ((min_qfe / gi8f::TILE) * gi8f::TILE) : 0;
    }
    __syncthreads();
    const int tail_start = s_tail_start;
    const int row_khi = (tm.tree_base_kv >= 0) ? tm.kv_len : min(tm.kv_pos + 1, tm.kv_len);

    const int n_splits = plan_grid >> 1;
    const int uid0 = hkv * n_splits;
    float mx = -1e37f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float2 ml = reinterpret_cast<const float2*>(part_L)[((size_t)(uid0 + sp) * A_W + row) * 16 + wh];
        if (ml.y > 0.0f && ml.x > mx) mx = ml.x;
    }
    float4 acc0 = make_float4(0, 0, 0, 0);
    float w0 = 0.0f, m0 = mx;
    if (mx > -1e20f) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const size_t base_h = ((size_t)(uid0 + sp) * A_W + row) * 16 + wh;
            const float2 ml = reinterpret_cast<const float2*>(part_L)[base_h];
            if (ml.y <= 0.0f) continue;
            const float w = ml.y * gi8::ex2(ml.x - mx);
            const float4 v = reinterpret_cast<const float4*>(part_O + base_h * GL_HEAD_DIM)[lane];
            acc0.x = fmaf(w, v.x, acc0.x); acc0.y = fmaf(w, v.y, acc0.y);
            acc0.z = fmaf(w, v.z, acc0.z); acc0.w = fmaf(w, v.w, acc0.w);
            w0 += w;
        }
    }

    // Cooperative vectorized Q4_1 tail KV fold in 32-key chunks (16 KB aligned half2 SMEM).
    if (tail_start < row_khi) {
        const uint2 qu = reinterpret_cast<const uint2*>(Q + ((size_t)row * GL_N_HEAD + hkv * 16 + wh) * GL_HEAD_DIM)[lane];
        const float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&qu.x));
        const float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&qu.y));
        const float4 q0 = make_float4(qf0.x, qf0.y, qf1.x, qf1.y);
        for (int kb = tail_start; kb < row_khi; kb += 32) {
            const int cnt = min(32, row_khi - kb);
            for (int idx = tid; idx < cnt * 32; idx += 128) {
                const int kl = idx >> 5;
                const int ln = idx & 31;
                const int dd = ln * 4;
                const int gg = dd >> 5;
                const int k = kb + kl;
                if (key_visible(tm, k, 0)) {
                    const int lp = k / KV_GLOBAL_PAGE;
                    const int off = k % KV_GLOBAL_PAGE;
                    const int pp = page_tbl[tm.page_off + lp];
                    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                    + global_kv_tile_off(off);
                    const int tk = off & 63;
                    const uint4 kr4 = reinterpret_cast<const uint4*>(kv_pool + hb + KV_GLOBAL_T_KDM_OFF)[tk];
                    const uint4 vr4 = reinterpret_cast<const uint4*>(kv_pool + hb + KV_GLOBAL_T_VDM_OFF)[tk];
                    const float kS = global_kv_rec_scale_u4(kr4) * (1.0f / 256.0f);
                    const float vS = global_kv_rec_scale_u4(vr4) * (1.0f / 256.0f);
                    const uint32_t krg = (gg == 0) ? kr4.x : (gg == 1) ? kr4.y : (gg == 2) ? kr4.z : kr4.w;
                    const uint32_t vrg = (gg == 0) ? vr4.x : (gg == 1) ? vr4.y : (gg == 2) ? vr4.z : vr4.w;
                    const float4 kf = load_q4_kv4_vec(kv_pool + hb + KV_GLOBAL_T_KQS_OFF, krg, kS, tk, dd);
                    const float4 vf = load_q4_kv4_vec(kv_pool + hb + KV_GLOBAL_T_VQS_OFF, vrg, vS, tk, dd);
                    s_kc[kl][ln * 2 + 0] = __floats2half2_rn(kf.x, kf.y);
                    s_kc[kl][ln * 2 + 1] = __floats2half2_rn(kf.z, kf.w);
                    s_vc[kl][ln * 2 + 0] = __floats2half2_rn(vf.x, vf.y);
                    s_vc[kl][ln * 2 + 1] = __floats2half2_rn(vf.z, vf.w);
                }
            }
            __syncthreads();
            for (int kl = 0; kl < cnt; ++kl) {
                if (!key_visible(tm, kb + kl, 0)) continue;
                const uint2 ku = reinterpret_cast<const uint2*>(&s_kc[kl][lane * 2])[0];
                const uint2 vu = reinterpret_cast<const uint2*>(&s_vc[kl][lane * 2])[0];
                const float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&ku.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&ku.y));
                const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&vu.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&vu.y));
                float d_0 = fmaf(q0.x, kf0.x, fmaf(q0.y, kf0.y, fmaf(q0.z, kf1.x, q0.w * kf1.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d_0 += __shfl_xor_sync(0xffffffffu, d_0, off);
                }
                const float sc = d_0 * k_mul, nm = fmaxf(m0, sc);
                const float al = (w0 > 0.0f) ? gi8::ex2(m0 - nm) : 0.0f, p = gi8::ex2(sc - nm);
                acc0.x = fmaf(p, vf0.x, acc0.x * al); acc0.y = fmaf(p, vf0.y, acc0.y * al);
                acc0.z = fmaf(p, vf1.x, acc0.z * al); acc0.w = fmaf(p, vf1.y, acc0.w * al);
                w0 = fmaf(w0, al, p); m0 = nm;
            }
            __syncthreads();
        }
    }

    const float inv = (w0 > 0.0f) ? (1.0f / w0) : 0.0f;
    const half2 h01 = __floats2half2_rn(acc0.x * inv, acc0.y * inv);
    const half2 h23 = __floats2half2_rn(acc0.z * inv, acc0.w * inv);
    reinterpret_cast<uint2*>(out + ((size_t)row * GL_N_HEAD + hkv * 16 + wh) * GL_HEAD_DIM)[lane] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

void global_i8_fast12_configure_attrs(int* out_smem_bytes, int* out_active_blocks) {
    auto k12 = gqa16_global_i8_fast_kernel<12, 4, 1, false>;
    auto k8  = gqa16_global_i8_fast_kernel< 8, 4, 1, false>;
    auto k4  = gqa16_global_i8_fast_kernel< 4, 2, 2, false>;
    cudaFuncSetAttribute(k12, cudaFuncAttributeMaxDynamicSharedMemorySize, gi8f::Cfg12::SMEM_BYTES);
    cudaFuncSetAttribute(k12, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k8,  cudaFuncAttributeMaxDynamicSharedMemorySize, gi8f::Cfg8::SMEM_BYTES);
    cudaFuncSetAttribute(k8,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(k4,  cudaFuncAttributeMaxDynamicSharedMemorySize, gi8f::Cfg4x2::SMEM_BYTES);
    cudaFuncSetAttribute(k4,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k12, gi8f::Cfg12::THREADS, gi8f::Cfg12::SMEM_BYTES);
    if (out_smem_bytes) *out_smem_bytes = gi8f::Cfg12::SMEM_BYTES;
    if (out_active_blocks) *out_active_blocks = occ;
}

void launch_gqa16_global_i8_fast12(
    const half* Q, const uint8_t* kv_pool, const int32_t* page_tbl, const TokenMeta* meta,
    float* part_O, float* part_L, half* out,
    int grid_sms, int M, int layer_idx, int n_layers, float kq_scale, cudaStream_t stream
) {
    const float k_mul = kq_scale * FA8_LOG2E;
    dim3 cgrid(M, GL_N_HEAD_KV, 4);
    if (M <= 4) {
        const int grid = (grid_sms & ~1) * 2;
        gqa16_global_i8_fast_kernel<4, 2, 2, false><<<grid, gi8f::Cfg4x2::THREADS, gi8f::Cfg4x2::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L,
            M, layer_idx, n_layers, k_mul
        );
        gqa16_global_i8_fast_combine_kernel<4><<<cgrid, 128, 0, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out,
            M, grid, layer_idx, n_layers, k_mul
        );
    } else if (M <= 8) {
        const int grid = (grid_sms & ~1);
        gqa16_global_i8_fast_kernel<8, 4, 1, false><<<grid, gi8f::Cfg8::THREADS, gi8f::Cfg8::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L,
            M, layer_idx, n_layers, k_mul
        );
        gqa16_global_i8_fast_combine_kernel<8><<<cgrid, 128, 0, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out,
            M, grid, layer_idx, n_layers, k_mul
        );
    } else {
        const int grid = (grid_sms & ~1);
        gqa16_global_i8_fast_kernel<12, 4, 1, false><<<grid, gi8f::Cfg12::THREADS, gi8f::Cfg12::SMEM_BYTES, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L,
            M, layer_idx, n_layers, k_mul
        );
        gqa16_global_i8_fast_combine_kernel<12><<<cgrid, 128, 0, stream>>>(
            Q, kv_pool, page_tbl, meta, part_O, part_L, out,
            M, grid, layer_idx, n_layers, k_mul
        );
    }
}
