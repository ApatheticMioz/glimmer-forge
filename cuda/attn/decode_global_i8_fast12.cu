#include "decode_shared_kv_i8.cuh"

// Dedicated zero-spill, 1-launch 4-slot TILE=64 INT8 TC kernel for shared-KV
// single-sequence global Q4_1 attention (M = 1..12, including 480K/900K decode).
//
// Exact architecture matching QEngine's 12+4 warp design:
//   - Main kernel runs ONLY 100% full-visible 64-key tiles [0, full_tiles).
//   - Zero fence.acq_rel.cta per tile; full HBM prefetch before bar_wait_asleep(empty).
//   - Early empty-barrier release overlapped with final 2 PV MMAs.
//   - Exact tail keys [full_tiles * 64, k_hi) (<= 128 keys) folded in FP32 by combine.
//   - Target: 0 B stack frame, 0 B spills, <= 128 regs, ~0.40 ms @ 488K / ~0.75 ms @ 890K!

namespace gi8f {

static constexpr int TILE         = 64;
static constexpr int A_S          = 4;
static constexpr int A_W          = 12;
static constexpr int A_LD         = 4;
static constexpr int WARPS        = A_W + A_LD;
static constexpr int THREADS_COMP = A_W * 32;
static constexpr int THREADS      = WARPS * 32;
static constexpr int T8_K_OFF     = 16384;
static constexpr int T8_V_OFF     = 16896;
static constexpr int T8_BYTES     = 17024;

static constexpr int OFF_T8   = 0;                             // 68,096
static constexpr int OFF_Q    = OFF_T8   + A_S * T8_BYTES;     // 68,096 (24,576)
static constexpr int OFF_LO   = OFF_Q    + A_W * 2048;         // 92,672 (6,144)
static constexpr int OFF_BARS = OFF_LO   + THREADS_COMP * 16;  // 98,816 (64)
static constexpr int OFF_SQ   = OFF_BARS + A_S * 16;           // 98,880 (768)
static constexpr int OFF_MQ   = OFF_SQ   + A_W * 64;           // 99,648 (16)
static constexpr int OFF_HDR  = OFF_MQ   + 16;                 // 99,664 (32)
static constexpr int SMEM_BYTES = ((OFF_HDR + 32 + 127) / 128) * 128; // 99,712 B

static_assert(SMEM_BYTES <= 101376, "fast12 SMEM exceeds 99 KiB on sm_86");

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

// Ultra-lean exact K/V loader for FULL-VISIBLE tiles using pre-packed uint32_t r:
//   r = m (13b) | sb (3b of S) | c_u (16b unsigned in [384, 65408], zero carry/borrow).
//   Zero dm_to_mc_g4, zero s_vmc scratch, zero intra-loader bar.sync 3!
struct RawT4 { uint4 a, b, c; };

__device__ __forceinline__ void t4_store_k_u(const RawT4& v, char* s_t8, int u, float k_mul) {
    const int key = u >> 2, g = u & 3;
    const uint32_t rg = (g == 0) ? v.b.x : (g == 1) ? v.b.y : (g == 2) ? v.b.z : v.b.w;
    const uint32_t mk = rg & 0x1fffu;
    const uint32_t ck = rg >> 16;
    const int kbase = key * 128 + (((g >> 1) ^ (key & 1)) * 64) + (g & 1) * 8;
    *reinterpret_cast<uint2*>(s_t8 + kbase + 0)  = gi8::pack_k_pair(v.a.x, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 16) = gi8::pack_k_pair(v.a.y, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 32) = gi8::pack_k_pair(v.a.z, mk, ck);
    *reinterpret_cast<uint2*>(s_t8 + kbase + 48) = gi8::pack_k_pair(v.a.w, mk, ck);
    if (g == 0) {
        const float s_sc = global_kv_rec_scale_u4(v.b) * k_mul;
        reinterpret_cast<float2*>(s_t8 + T8_K_OFF)[key] = make_float2(s_sc, -FA8_MAGIC * s_sc);
        reinterpret_cast<__half*>(s_t8 + T8_V_OFF)[gi8::rec_at(key)] =
            __float2half_rn(global_kv_rec_scale_u4(v.c) * 256.0f);
    }
}

__device__ __forceinline__ void t4_store_v_u(const RawT4& v, char* vm_base, int u) {
    const int q  = u & 3;
    const int tk = (u >> 5) & 3;
    const int tv = ((u >> 2) & 1) | (((u >> 7) & 1) << 1);
    const int G  = (u >> 3) & 3;
    uint32_t p[4][4];
    gi8::widen_u(v.a.x, v.b.x & 0x1fffu, v.b.x >> 16, p[0]);
    gi8::widen_u(v.a.y, v.b.y & 0x1fffu, v.b.y >> 16, p[1]);
    gi8::widen_u(v.a.z, v.b.z & 0x1fffu, v.b.z >> 16, p[2]);
    gi8::widen_u(v.a.w, v.b.w & 0x1fffu, v.b.w >> 16, p[3]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = __byte_perm(p[0][i], p[1][i], 0x7351u);
        const uint32_t hi = __byte_perm(p[2][i], p[3][i], 0x7351u);
        const int d = 32 * G + 16 * (i >> 1) + 4 * tv + (i & 1);
        const int quad = d * 4 + tk;
        uint32_t* o = reinterpret_cast<uint32_t*>(
            vm_base + ((quad ^ (((quad >> 4) & 1) | (((quad >> 7) & 3) << 1))) << 4) + q * 4
        );
        o[0]  = __byte_perm(lo, hi, 0x5410u) ^ 0x80808080u;
        o[32] = __byte_perm(lo, hi, 0x7632u) ^ 0x80808080u;
    }
}

__device__ __forceinline__ void load_and_widen_full_tile(
    char* s_t8, uint64_t* s_empty, uint64_t* s_full,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv,
    int tile_idx, float k_mul, int u, int it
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

    // 100% coalesced 16-byte vector loads over the contiguous 10,240 B T4_B tile:
    //   K_qs: 4096 B (2 x uint4/thr), V_qs: 4096 B (2 x uint4/thr),
    //   K_dm: 1024 B (2 x uint4/4 thr), V_dm: 1024 B (2 x uint4/4 thr).
    const int u2 = u + 128;
    const uint4 k0_a = gi8::gi8_ld_cs_u4(kqs_u4 + u);
    const uint4 k1_a = gi8::gi8_ld_cs_u4(kqs_u4 + u2);
    const uint4 k0_b = gi8::gi8_ld_cs_u4(kdm_u4 + (u >> 2));
    const uint4 k1_b = gi8::gi8_ld_cs_u4(kdm_u4 + (u2 >> 2));
    const uint4 k0_c = gi8::gi8_ld_cs_u4(vdm_u4 + (u >> 2));
    const uint4 k1_c = gi8::gi8_ld_cs_u4(vdm_u4 + (u2 >> 2));
    const uint4 vq_0 = gi8::gi8_ld_cs_u4(vqs_u4 + u);
    const uint4 vq_1 = gi8::gi8_ld_cs_u4(vqs_u4 + u2);

    if (it >= A_S) gi8::bar_wait_asleep(s_empty, (uint32_t)(((it / A_S) - 1) & 1));

    // Stage raw V_qs (4 KB) + V_dm (1 KB) into idle s_t8[8192..13312] so the transpose
    // reads from SMEM instead of issuing 1 KB-strided HBM transactions.
    uint4* const s_vqs_u4 = reinterpret_cast<uint4*>(s_t8 + 8192);
    uint4* const s_vdm_u4 = reinterpret_cast<uint4*>(s_t8 + 12288);
    s_vqs_u4[u]  = vq_0;
    s_vqs_u4[u2] = vq_1;
    if ((u & 3) == 0) {
        s_vdm_u4[u >> 2]        = k0_c;
        s_vdm_u4[(u >> 2) + 32] = k1_c;
    }
    asm volatile("bar.sync 3, 128;\n" ::: "memory");

    const uint32_t* const vqs_s = reinterpret_cast<const uint32_t*>(s_vqs_u4);
    const uint32_t* const vr_s  = reinterpret_cast<const uint32_t*>(s_vdm_u4);
    const int q  = u & 3;
    const int tk = (u >> 5) & 3;
    const int tv = ((u >> 2) & 1) | (((u >> 7) & 1) << 1);
    const int G  = (u >> 3) & 3;
    const int k0 = q * 16 + tk * 2;
    const uint32_t* w0 = vqs_s + k0 * 16 + G * 4 + tv;
    const uint32_t* w1 = vqs_s + k0 * 16 + G * 4 + (tv | 2);
    const uint32_t* r0 = vr_s  + k0 * 4 + G;
    const uint4 v_r = make_uint4(r0[0], r0[4], r0[32], r0[36]);
    const RawT4 v0r = { make_uint4(w0[0], w0[16], w0[128], w0[144]), v_r, make_uint4(0u, 0u, 0u, 0u) };
    const RawT4 v1r = { make_uint4(w1[0], w1[16], w1[128], w1[144]), v_r, make_uint4(0u, 0u, 0u, 0u) };
    asm volatile("bar.sync 3, 128;\n" ::: "memory");

    const RawT4 k0r = { k0_a, k0_b, k0_c };
    const RawT4 k1r = { k1_a, k1_b, k1_c };
    t4_store_k_u(k0r, s_t8, u, k_mul);
    t4_store_k_u(k1r, s_t8, u2, k_mul);
    t4_store_v_u(v0r, s_t8 + 8192, u);
    t4_store_v_u(v1r, s_t8 + 8192, u2);
    gi8::bar_arrive_flat(s_full);
}

} // namespace gi8f

__global__ void __launch_bounds__(gi8f::THREADS, 1)
gqa16_global_i8_fast12_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    int M, int layer_idx, int n_layers, float k_mul
) {
    extern __shared__ __align__(128) char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int* const s_hdr = reinterpret_cast<int*>(sm + gi8f::OFF_HDR);
    uint64_t* const s_full  = reinterpret_cast<uint64_t*>(sm + gi8f::OFF_BARS);
    uint64_t* const s_empty = s_full + gi8f::A_S;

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
        *reinterpret_cast<uint4*>(sm + gi8f::OFF_MQ) = make_uint4(FA8_IMAGIC, FA8_IMAGIC, FA8_IMAGIC, FA8_IMAGIC);
        #pragma unroll
        for (int s = 0; s < gi8f::A_S; ++s) {
            gi8::bar_init(&s_full[s], gi8f::A_LD);
            gi8::bar_init(&s_empty[s], gi8f::A_W);
        }
    }
    __syncthreads();

    const int n_loop = s_hdr[3];
    if (n_loop <= 0 || s_hdr[0] < 0) {
        if (warp < M && t == 0) {
            const size_t base_h = ((size_t)blockIdx.x * gi8f::A_W + warp) * 16;
            reinterpret_cast<float2*>(part_L)[base_h + g]     = make_float2(-1e37f, 0.0f);
            reinterpret_cast<float2*>(part_L)[base_h + g + 8] = make_float2(-1e37f, 0.0f);
        }
        return;
    }

    if (warp >= gi8f::A_W) {
        const int ld_tid = tid - gi8f::THREADS_COMP;
        const int p_off = s_hdr[0], t_lo = s_hdr[2], hkv = s_hdr[4];
        #pragma unroll 1
        for (int it = 0; it < n_loop; ++it) {
            const int sl = it & (gi8f::A_S - 1);
            gi8f::load_and_widen_full_tile(
                sm + gi8f::OFF_T8 + sl * gi8f::T8_BYTES,
                &s_empty[sl], &s_full[sl],
                kv_pool, page_tbl, p_off, layer_idx, n_layers, hkv,
                t_lo + it, k_mul, ld_tid, it
            );
        }
        return;
    }

    // Quantize Q into SMEM (streaming 2 half-rows at a time to keep regs low).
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
            sq[a] = fa8_dup((am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f);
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
        uint4* const qp_w = reinterpret_cast<uint4*>(sm + gi8f::OFF_Q + warp * 2048) + lane;
        #pragma unroll
        for (int s = 0; s < 4; ++s) qp_w[s * 32] = make_uint4(qw[s][0], qw[s][1], qw[s][2], qw[s][3]);
        if (t == 0) reinterpret_cast<uint2*>(sm + gi8f::OFF_SQ)[warp * 8 + g] = make_uint2(fa8_hu(sq[0]), fa8_hu(sq[1]));
        reinterpret_cast<float4*>(sm + gi8f::OFF_LO)[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const uint4* const qp = reinterpret_cast<const uint4*>(sm + gi8f::OFF_Q + warp * 2048) + lane;
    float4* const lo = reinterpret_cast<float4*>(sm + gi8f::OFF_LO) + tid;
    const uint2 sq_u = (warp < M) ? reinterpret_cast<const uint2*>(sm + gi8f::OFF_SQ)[warp * 8 + g] : make_uint2(0u, 0u);
    const __half2 sq_r[2] = { *reinterpret_cast<const __half2*>(&sq_u.x), *reinterpret_cast<const __half2*>(&sq_u.y) };
    float M_acc[2] = { -1e37f, -1e37f };
    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    // Zero-spill high-ILP QK + PV: scalar FA8_IMAGIC (saves 4 regs + SMEM load),
    // jj+=2 / n+=2 keeps 2 MMAs in flight per warp with 0 B local stack frame.
    const uint32_t n_tiles_u = (uint32_t)s_hdr[3];
    #pragma unroll 1
    for (uint32_t fi_u = 0; fi_u < n_tiles_u; ++fi_u) {
        const uint32_t sl = fi_u & (gi8f::A_S - 1);
        const char* sl_p = sm + gi8f::OFF_T8 + sl * gi8f::T8_BYTES;
        gi8::bar_wait(&s_full[sl], (fi_u / gi8f::A_S) & 1u);
        if (warp >= M) {
            gi8::bar_arrive_flat(&s_empty[sl]);
            continue;
        }
        __half2 sc[8][2];
        {
            const uint4* kp0 = reinterpret_cast<const uint4*>(sl_p + g * 128 + ((g & 1) * 64)) + t;
            const uint4* kp1 = reinterpret_cast<const uint4*>(sl_p + g * 128 + (((g ^ 1) & 1) * 64)) + t;
            const uint4 qu0 = qp[0], qv0 = qp[32], qu1 = qp[64], qv1 = qp[96];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t c_acc[4];
                const uint4 b0 = kp0[j * 64];
                gi8f::mma_s8_0(c_acc, qu0, b0.x, b0.y, FA8_IMAGIC);
                gi8f::mma_s8(c_acc, qv0, b0.z, b0.w);
                const uint4 b1 = kp1[j * 64];
                gi8f::mma_s8(c_acc, qu1, b1.x, b1.y);
                gi8f::mma_s8(c_acc, qv1, b1.z, b1.w);
                const float4 k = reinterpret_cast<const float4*>(sl_p + gi8f::T8_K_OFF)[j * 4 + t];
                sc[j][0] = __floats2half2_rn(fmaf(__uint_as_float(c_acc[0]), k.x, k.y),
                                             fmaf(__uint_as_float(c_acc[1]), k.z, k.w));
                sc[j][1] = __floats2half2_rn(fmaf(__uint_as_float(c_acc[2]), k.x, k.y),
                                             fmaf(__uint_as_float(c_acc[3]), k.z, k.w));
            }
        }
        const uint4* vs = reinterpret_cast<const uint4*>(sl_p + gi8f::T8_V_OFF) + t * 2;
        const uint4 v0 = vs[0], v1 = vs[1];
        uint32_t vz[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        float sv = fmaxf(0x1p-6f, fa8_hmaxf(__hmax2(
            __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&vz[0]), *reinterpret_cast<const __half2*>(&vz[1])),
                    __hmax2(*reinterpret_cast<const __half2*>(&vz[2]), *reinterpret_cast<const __half2*>(&vz[3]))),
            __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&vz[4]), *reinterpret_cast<const __half2*>(&vz[5])),
                    __hmax2(*reinterpret_cast<const __half2*>(&vz[6]), *reinterpret_cast<const __half2*>(&vz[7]))))));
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
            sv    = fmaxf(sv,    __shfl_xor_sync(0xffffffffu, sv,    i));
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
                const float d0 = (((j * 22) & 15) + 0.5f) * 0.0625f - 0.5f;
                const float d1 = (((j * 22 + 11) & 15) + 0.5f) * 0.0625f - 0.5f;
                const __half2 d = __floats2half2_rn(d0 > -0.25f ? d0 : -0.25f, d1 > -0.25f ? d1 : -0.25f);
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
        float4 x = *lo;
        float L[2] = { x.x, x.y }, off[2] = { x.z, x.w }, f_s[2], al[2];
        bool move = false;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float m = fmaxf(M_acc[r], ref[r]), be = gi8::ex2(ref[r] - m);
            move |= (m != M_acc[r]);
            al[r] = gi8::ex2(M_acc[r] - m); L[r] = fmaf(L[r], al[r], lt[r] * be); M_acc[r] = m;
            f_s[r] = be * sv * (1.0f / 65024.0f);
        }
        if (__any_sync(0xffffffffu, move)) {
            #pragma unroll
            for (int n = 0; n < 16; ++n)
                #pragma unroll
                for (int e = 0; e < 4; ++e) o[n][e] = (o[n][e] - off[e >> 1]) * al[e >> 1];
            off[0] = off[1] = 0.0f;
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const uint4 v = *reinterpret_cast<const uint4*>(sl_p + 8192 + gi8::v_base(n, lane) + n * 512);
            if (n == 15) gi8::bar_arrive_flat(&s_empty[sl]);
            uint32_t c[4];
            gi8f::mma_u8_0(c, P[0], v.x, v.y, FA8_IMAGIC);
            gi8f::mma_u8(c, P[1], v.z, v.w);
            #pragma unroll
            for (int e = 0; e < 4; ++e) o[n][e] = fmaf(__uint_as_float(c[e]), f_s[e >> 1], o[n][e]);
        }
        off[0] = fmaf(FA8_MAGIC, f_s[0], off[0]);
        off[1] = fmaf(FA8_MAGIC, f_s[1], off[1]);
        *lo = make_float4(L[0], L[1], off[0], off[1]);
    }

    if (warp < M) {
        const float4 lo_v = *lo;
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
        const size_t base_h = ((size_t)blockIdx.x * gi8f::A_W + warp) * 16;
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

// Combines n_splits full-visible partials AND folds the exact remaining tail keys
// [tail_start, row_khi) (<= 128 keys: partial tile + ZE tree) cooperatively via
// shared memory (1 warp/Q-head reads K/V only once across all 16 Q heads!).
__global__ void __launch_bounds__(256, 2)
gqa16_global_i8_fast12_combine_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int plan_grid, int layer_idx, int n_layers, float k_mul
) {
    const int cid = blockIdx.x;
    if (cid >= M * GL_N_HEAD_KV) return;
    const int hkv = cid / M;
    const int row = cid - hkv * M;
    const TokenMeta tm = meta[row];
    if (tm.page_off < 0 || tm.swa_slot < 0 || tm.kv_len <= 0) return;

    __shared__ int s_tail_start;
    __shared__ int s_n_vis;
    __shared__ half s_kc[32][128];
    __shared__ half s_vc[32][128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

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
        s_n_vis = 0;
    }
    __syncthreads();
    const int tail_start = s_tail_start;
    const int row_khi = (tm.tree_base_kv >= 0) ? tm.kv_len : min(tm.kv_pos + 1, tm.kv_len);

    const int n_splits = plan_grid >> 1;
    const int uid0 = hkv * n_splits;
    float4 acc0 = make_float4(0, 0, 0, 0), acc1 = make_float4(0, 0, 0, 0);
    float w0 = 0.0f, w1 = 0.0f, m0 = -1e37f, m1 = -1e37f;

    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int wh = warp + hh * 8;
        float mx = -1e37f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float2 ml = reinterpret_cast<const float2*>(part_L)[((size_t)(uid0 + sp) * gi8f::A_W + row) * 16 + wh];
            if (ml.y > 0.0f && ml.x > mx) mx = ml.x;
        }
        float4 a = make_float4(0, 0, 0, 0);
        float ws = 0.0f;
        if (mx > -1e20f) {
            for (int sp = 0; sp < n_splits; ++sp) {
                const size_t base_h = ((size_t)(uid0 + sp) * gi8f::A_W + row) * 16 + wh;
                const float2 ml = reinterpret_cast<const float2*>(part_L)[base_h];
                if (ml.y <= 0.0f) continue;
                const float w = ml.y * gi8::ex2(ml.x - mx);
                const float4 v = reinterpret_cast<const float4*>(part_O + base_h * GL_HEAD_DIM)[lane];
                a.x = fmaf(w, v.x, a.x); a.y = fmaf(w, v.y, a.y);
                a.z = fmaf(w, v.z, a.z); a.w = fmaf(w, v.w, a.w);
                ws += w;
            }
        }
        if (hh == 0) { acc0 = a; w0 = ws; m0 = mx; }
        else         { acc1 = a; w1 = ws; m1 = mx; }
    }

    // Cooperative tail KV fold in 32-key chunks (all 16 Q heads share each key load!).
    if (tail_start < row_khi) {
        const int d0 = lane * 4;
        const half* qp0 = Q + ((size_t)row * GL_N_HEAD + hkv * 16 + warp) * GL_HEAD_DIM + d0;
        const half* qp1 = qp0 + 8 * GL_HEAD_DIM;
        const float4 q0 = make_float4(__half2float(qp0[0]), __half2float(qp0[1]), __half2float(qp0[2]), __half2float(qp0[3]));
        const float4 q1 = make_float4(__half2float(qp1[0]), __half2float(qp1[1]), __half2float(qp1[2]), __half2float(qp1[3]));
        for (int kb = tail_start; kb < row_khi; kb += 32) {
            const int cnt = min(32, row_khi - kb);
            for (int idx = tid; idx < cnt * 32; idx += 256) {
                const int kl = idx >> 5;
                const int dd = (idx & 31) * 4;
                const int k = kb + kl;
                if (key_visible(tm, k, 0)) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s_kc[kl][dd + e] = __float2half_rn(load_kv_elem_global(kv_pool, page_tbl, tm.page_off, layer_idx, n_layers, hkv, k, dd + e, false));
                        s_vc[kl][dd + e] = __float2half_rn(load_kv_elem_global(kv_pool, page_tbl, tm.page_off, layer_idx, n_layers, hkv, k, dd + e, true));
                    }
                }
            }
            if (tid == 0) {
                s_n_vis = cnt;
            }
            __syncthreads();
            for (int kl = 0; kl < s_n_vis; ++kl) {
                if (!key_visible(tm, kb + kl, 0)) continue;
                const half* kp = &s_kc[kl][d0];
                const half* vp = &s_vc[kl][d0];
                const float k0 = __half2float(kp[0]), k1 = __half2float(kp[1]), k2 = __half2float(kp[2]), k3 = __half2float(kp[3]);
                const float v0 = __half2float(vp[0]), v1 = __half2float(vp[1]), v2 = __half2float(vp[2]), v3 = __half2float(vp[3]);
                float d_0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
                float d_1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d_0 += __shfl_xor_sync(0xffffffffu, d_0, off);
                    d_1 += __shfl_xor_sync(0xffffffffu, d_1, off);
                }
                {
                    const float sc = d_0 * k_mul, nm = fmaxf(m0, sc);
                    const float al = (w0 > 0.0f) ? gi8::ex2(m0 - nm) : 0.0f, p = gi8::ex2(sc - nm);
                    acc0.x = fmaf(p, v0, acc0.x * al); acc0.y = fmaf(p, v1, acc0.y * al);
                    acc0.z = fmaf(p, v2, acc0.z * al); acc0.w = fmaf(p, v3, acc0.w * al);
                    w0 = fmaf(w0, al, p); m0 = nm;
                }
                {
                    const float sc = d_1 * k_mul, nm = fmaxf(m1, sc);
                    const float al = (w1 > 0.0f) ? gi8::ex2(m1 - nm) : 0.0f, p = gi8::ex2(sc - nm);
                    acc1.x = fmaf(p, v0, acc1.x * al); acc1.y = fmaf(p, v1, acc1.y * al);
                    acc1.z = fmaf(p, v2, acc1.z * al); acc1.w = fmaf(p, v3, acc1.w * al);
                    w1 = fmaf(w1, al, p); m1 = nm;
                }
            }
            __syncthreads();
        }
    }

    {
        const float inv = (w0 > 0.0f) ? (1.0f / w0) : 0.0f;
        const half2 h01 = __floats2half2_rn(acc0.x * inv, acc0.y * inv);
        const half2 h23 = __floats2half2_rn(acc0.z * inv, acc0.w * inv);
        reinterpret_cast<uint2*>(out + ((size_t)row * GL_N_HEAD + hkv * 16 + warp) * GL_HEAD_DIM)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    {
        const float inv = (w1 > 0.0f) ? (1.0f / w1) : 0.0f;
        const half2 h01 = __floats2half2_rn(acc1.x * inv, acc1.y * inv);
        const half2 h23 = __floats2half2_rn(acc1.z * inv, acc1.w * inv);
        reinterpret_cast<uint2*>(out + ((size_t)row * GL_N_HEAD + hkv * 16 + warp + 8) * GL_HEAD_DIM)[lane] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
}

void global_i8_fast12_configure_attrs(int* out_smem_bytes, int* out_active_blocks) {
    cudaFuncSetAttribute(gqa16_global_i8_fast12_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, gi8f::SMEM_BYTES);
    cudaFuncSetAttribute(gqa16_global_i8_fast12_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gqa16_global_i8_fast12_kernel, gi8f::THREADS, gi8f::SMEM_BYTES);
    if (out_smem_bytes) *out_smem_bytes = gi8f::SMEM_BYTES;
    if (out_active_blocks) *out_active_blocks = occ;
}

void launch_gqa16_global_i8_fast12(
    const half* Q, const uint8_t* kv_pool, const int32_t* page_tbl, const TokenMeta* meta,
    float* part_O, float* part_L, half* out,
    int grid_sms, int M, int layer_idx, int n_layers, float kq_scale, cudaStream_t stream
) {
    const int grid = (grid_sms & ~1);
    const float k_mul = kq_scale * FA8_LOG2E;
    gqa16_global_i8_fast12_kernel<<<grid, gi8f::THREADS, gi8f::SMEM_BYTES, stream>>>(
        Q, kv_pool, page_tbl, meta, part_O, part_L,
        M, layer_idx, n_layers, k_mul
    );
    gqa16_global_i8_fast12_combine_kernel<<<M * GL_N_HEAD_KV, 256, 0, stream>>>(
        Q, kv_pool, page_tbl, meta, part_O, part_L, out,
        M, grid, layer_idx, n_layers, k_mul
    );
}
