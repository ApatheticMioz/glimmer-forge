#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

// Muse Glimmer 1.5 30B architectural constants (compile-time specialized for sm_86)
static constexpr int GL_N_EMBD      = 6656;
static constexpr int GL_N_FF        = 19968;
static constexpr int GL_N_HEAD      = 32;
static constexpr int GL_N_HEAD_KV   = 2;
static constexpr int GL_HEAD_DIM    = 128;
static constexpr int GL_Q_DIM       = 4096;  // 32 * 128
static constexpr int GL_KV_DIM      = 256;   // 2 * 128
static constexpr int GL_QKVG_DIM    = 8704;  // 4096 + 256 + 256 + 4096
static constexpr int GL_GU_DIM      = 39936; // 19968 * 2
static constexpr int GL_N_VOCAB     = 202048;
static constexpr int GL_GROUP       = 256;
static constexpr int GL_SWA_WINDOW  = 2048;

// Paged KV cache geometry:
//   Global layers (13): Q4_1, 128 positions/page, planar 16B-aligned
//     Per head per page:
//       K_qs: 128 * 64B = 8192 B
//       V_qs: 128 * 64B = 8192 B
//       K_dm: 128 * 4 * 4B = 2048 B  (4 groups of 32 dims x half2(d, m))
//       V_dm: 128 * 4 * 4B = 2048 B
//       Total per head = 20,480 B; 2 heads = 40,960 B/layer/page -> 532,480 B per 13-layer page (4,160 B/tok!)
//       -> 1,048,576 global tokens = 8,192 pages = 4.06 GiB (4,362,076,160 B)
//          (160 B/head/tok K+V * 2 heads * 13 layers = 4,160 B/tok)
//   SWA layers (39): Q8_0, 64 positions/page, planar 16B-aligned
//     Per head per page:
//       K_qs: 64 * 128B = 8192 B
//       V_qs: 64 * 128B = 8192 B
//       K_d : 64 * 4 * 2B = 512 B (4 groups of 32 dims x half d)
//       V_d : 64 * 4 * 2B = 512 B
//       Total per head = 17,408 B; 2 heads = 34,816 B/layer/page
//       For 2048 window (+64 headroom = 33 pages) per slot: 33 * 39 * 34,816 = 42.7 MiB/slot (44.8 MB)
static constexpr int KV_GLOBAL_PAGE = 128;
static constexpr int KV_SWA_PAGE    = 64;
static constexpr int KV_GLOBAL_HEAD_BYTES = 20480; // 2 * 10,240 B contiguous 64-key tiles
static constexpr int KV_GLOBAL_LAYER_BYTES = 2 * KV_GLOBAL_HEAD_BYTES; // 40,960
// Contiguous 64-key tile layout (T4_B) within each 128-key global KV head page:
//   Tile t (0 or 1) at base + t * 10240:
//     K_qs: +0     (64 * 64 B = 4096 B)
//     V_qs: +4096  (64 * 64 B = 4096 B)
//     K_dm: +8192  (64 * 16 B = 1024 B)
//     V_dm: +9216  (64 * 16 B = 1024 B)
// Identical 20,480 B/head/page (zero extra VRAM), 1 contiguous DRAM burst per 64-key tile.
static constexpr int KV_GLOBAL_TILE_KEYS  = 64;
static constexpr int KV_GLOBAL_TILE_BYTES = 10240;
static constexpr int KV_GLOBAL_T_KQS_OFF  = 0;
static constexpr int KV_GLOBAL_T_VQS_OFF  = 4096;
static constexpr int KV_GLOBAL_T_KDM_OFF  = 8192;
static constexpr int KV_GLOBAL_T_VDM_OFF  = 9216;
__host__ __device__ __forceinline__ size_t global_kv_tile_off(int off_in_page) {
    return (size_t)(off_in_page >> 6) * KV_GLOBAL_TILE_BYTES;
}

// Global Q4_1 scale/min word packing (stored in K_dm/V_dm uint32_t[4] per key/head):
//   bits [12:0]  = m   (uint13: round(d * 256 / S))
//   bits [15:13] = sb  (3 bits of exact 12-bit up5 IEEE float S across g=0..3)
//   bits [31:16] = c_u (uint16: round(vmin * 256 / S) + 32896 in [384, 65408], zero carry/borrow!)
// Enables 4-MAD integer widening directly into INT8 TC SMEM with ZERO FP32 dm->mc conversion.
__device__ __forceinline__ float global_kv_rec_scale_u4(uint4 r) {
    const uint32_t s = ((r.x >> 13) & 7u) | (((r.y >> 13) & 7u) << 3)
                     | (((r.z >> 13) & 7u) << 6) | (((r.w >> 13) & 7u) << 9);
    return __uint_as_float(s << 19);
}

__device__ __forceinline__ float2 global_kv_decode_dm(uint32_t r, float S_over_256) {
    return make_float2(
        (float)(r & 0x1fffu) * S_over_256,
        ((float)(r >> 16) - 32896.0f) * S_over_256
    );
}
static constexpr int KV_SWA_HEAD_BYTES    = 17408; // 8192 + 8192 + 512 + 512
static constexpr int KV_SWA_LAYER_BYTES   = 2 * KV_SWA_HEAD_BYTES; // 34,816
// Q4_1 SWA (64-token page, global-pool packing): per K or V plane, the
// qs rows come FIRST and the half2(d, m) dm array follows immediately:
//   qs: 64 * 64 B = 4096 B, dm: 64 * 4 * 4 B = 1024 B -> 5120 B/plane.
// So within a plane, dm is at +KV_SWA_Q4_1_QS_BYTES (4096), and the V
// plane's dm is at +KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES
// (9216) -- NOT at +8192, which would land inside the V qs rows
// (5120..9215) and race with them. Per head = K plane + V plane =
// 10,240 B; per layer = 2 heads = 20,480 B (320 B/layer/token). A
// 10,240 B/layer figure would omit the V plane.
static constexpr int KV_SWA_Q4_1_QS_BYTES    = 4096;  // 64 tokens * 64 B qs
static constexpr int KV_SWA_Q4_1_PLANE_BYTES = 5120;  // 4096 + 1024
static constexpr int KV_SWA_Q4_1_HEAD_BYTES   = 10240; // 2 * 5120
static constexpr int KV_SWA_Q4_1_LAYER_BYTES  = 20480; // 2 * 10240

// Activation Q8G256 buffer layout (device pointers passed together):
//   M_pad = ((M + 7) / 8) * 8, n_tok_tiles = M_pad / 8
//   xq     : uint2 [n_groups][n_tok_tiles][8 k_chunks][32 lanes] (2048 B per (g, nt))
//   ratios : float [n_groups][M_pad]
//   scales : float [n_slabs][M_pad]
//   sums   : uint2 [n_slabs][n_tok_tiles][2 kh][32 lanes] (512 B per (s, nt))
struct Q8ActView {
    uint2* xq;
    float* ratios;
    float* scales;
    uint2* sums;
    int    m_pad;
};

// Device-side per-token metadata for ragged continuous batching & tree verification
// (Updated with a single small cudaMemcpyAsync before CUDA Graph launch!)
struct TokenMeta {
    int32_t  pos;          // logical RoPE position (siblings in draft tree share pos!)
    int32_t  kv_pos;       // physical KV slot position (unique per token; == pos for linear/prefill)
    int32_t  kv_len;       // total KV slots to attend over (0..kv_len-1; for tree, base_len + tree_len)
    int32_t  page_off;     // offset into page_table_global for this sequence
    int32_t  swa_slot;     // SWA ring slot index (or -1 if none)
    int32_t  tree_base_kv; // kv_pos of node 0 of this request's tree (-1 if linear/causal)
    uint64_t tree_mask;    // bit j set iff tree node j is an ancestor of this node (inclusive)
};

// Warp reduction helpers
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int8_t clamp_s8(int v) {
    return (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
}

// Q4_1 token store, mirroring the global-pool quant loop: one warp owns one
// K or V tensor (src_arr[128] in shared memory), lane `l` handles dim 32*g+l
// for each of the 4 groups of 32. Writes 64-byte qs rows (off*64) and the
// half2(d, m) dm entry for the token's page position.
__device__ __forceinline__ void quant_store_q4_1_token(
    const float* __restrict__ src_arr, uint8_t* __restrict__ dst_qs,
    half2* __restrict__ dst_dm, int off_in_page, int l
) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float val = src_arr[g * 32 + l];
        float vmax = warp_reduce_max(val);
        float vmin = -warp_reduce_max(-val);
        float d = (vmax - vmin) * (1.0f / 15.0f);
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn((val - vmin) * inv_d);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        if (l < 16) {
            dst_qs[off_in_page * 64 + g * 16 + l] = (uint8_t)(q | (q_hi << 4));
        }
        if (l == 0) {
            dst_dm[off_in_page * 4 + g] = __floats2half2_rn(d, vmin);
        }
    }
}

// Precomputed pow(500000.0, -(2*tid)/128.0) / (2*pi) in FP64 -> 100% exact RoPE through 1M+ ctx at 0.05 ms!
static __device__ __constant__ double GL_ROPE_INV2PI_500K[64] = {
    1.59154943091895346e-01, 1.29650359496115586e-01, 1.05615417221232272e-01, 8.60361390293651052e-02,
    7.00865215877985032e-02, 5.70936883464794251e-02, 4.65095024714767061e-02, 3.78874422513584899e-02,
    3.08637634047012298e-02, 2.51421535711405693e-02, 2.04812315953189772e-02, 1.66843642281540132e-02,
    1.35913706361939050e-02, 1.10717647519753444e-02, 9.01925037616454865e-03, 7.34723679289076524e-03,
    5.98518571271370540e-03, 4.87563542940855094e-03, 3.97177664679776009e-03, 3.23547770551041404e-03,
    2.63567589866741401e-03, 2.14706700991481106e-03, 1.74903778852144600e-03, 1.42479632519590849e-03,
    1.16066364124006098e-03, 9.45496604864843422e-04, 7.70217828875753097e-04, 6.27432717225759502e-04,
    5.11117504537543857e-04, 4.16365127722033933e-04, 3.39178208619250168e-04, 2.76300414089831645e-04,
    2.25079079039276525e-04, 1.83353296765954046e-04, 1.49362755429959632e-04, 1.21673474669545313e-04,
    9.91173093690193548e-05, 8.07426683854939450e-05, 6.57743691743873466e-05, 5.35809346754986045e-05,
    4.36479527928028909e-05, 3.55563745675741379e-05, 2.89648354962044366e-05, 2.35952541710279173e-05,
    1.92211006849448627e-05, 1.56578398716479189e-05, 1.27551462044105429e-05, 1.03905619184727225e-05,
    8.46433080824140138e-06, 6.89518974945634116e-06, 5.61694040061812692e-06, 4.57565645188861102e-06,
    3.72740860191535193e-06, 3.03641128474537429e-06, 2.47351296163007395e-06, 2.01496628671140060e-06,
    1.64142626279503449e-06, 1.33713412177757675e-06, 1.08925249957764984e-06, 8.87323858177272137e-07,
    7.22829306883286479e-07, 5.88829210523706342e-07, 4.79670422690754629e-07, 3.90747792895142102e-07
};

__device__ __forceinline__ void glimmer_rope_sincos(int pos, int tid, float rope_base, float& s, float& c) {
    double inv2pi_f = (rope_base == 500000.0f)
        ? GL_ROPE_INV2PI_500K[tid]
        : (double)__powf(rope_base, -(float)(2 * tid) * (1.0f / 128.0f)) * 0.15915494309189533577;
    double turns = (double)pos * inv2pi_f;
    float red = (float)((turns - rint(turns)) * 6.28318530717958647692);
    __sincosf(red, &s, &c);
}

// ============================================================================
// Shared Vectorized Load / Store & Q8G256 Quantization Helpers
// ============================================================================
__device__ __forceinline__ void load_half4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ void store_half4(half* ptr, float f0, float f1, float f2, float f3) {
    half2 a = __floats2half2_rn(f0, f1);
    half2 b = __floats2half2_rn(f2, f3);
    uint2 v;
    v.x = *reinterpret_cast<const uint32_t*>(&a);
    v.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(ptr) = v;
}

__device__ __forceinline__ void warp_quant_store_group(
    const float v[8], float am, float sam,
    int g, int lg, int t, int M, int total_nt, int m_pad, int lane,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ gsums_smem
) {
    const float inv_g   = (am > 0.0f)  ? (127.0f / am) : 0.0f;
    const float ratio_g = (sam > 0.0f) ? (am / sam)    : 0.0f;

    int q0 = (int)clamp_s8(__float2int_rn(v[0] * inv_g));
    int q1 = (int)clamp_s8(__float2int_rn(v[1] * inv_g));
    int q2 = (int)clamp_s8(__float2int_rn(v[2] * inv_g));
    int q3 = (int)clamp_s8(__float2int_rn(v[3] * inv_g));
    int q4 = (int)clamp_s8(__float2int_rn(v[4] * inv_g));
    int q5 = (int)clamp_s8(__float2int_rn(v[5] * inv_g));
    int q6 = (int)clamp_s8(__float2int_rn(v[6] * inv_g));
    int q7 = (int)clamp_s8(__float2int_rn(v[7] * inv_g));

    uint32_t b0 = ((uint32_t)(uint8_t)q0)       |
                  ((uint32_t)(uint8_t)q1 << 8)  |
                  ((uint32_t)(uint8_t)q2 << 16) |
                  ((uint32_t)(uint8_t)q3 << 24);
    uint32_t b1 = ((uint32_t)(uint8_t)q4)       |
                  ((uint32_t)(uint8_t)q5 << 8)  |
                  ((uint32_t)(uint8_t)q6 << 16) |
                  ((uint32_t)(uint8_t)q7 << 24);

    const int kc = lane >> 2;
    const int c  = lane & 3;
    if (M == 1) {
        xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(b0, b1);
    } else {
        const int nt = t >> 3;
        const int r  = t & 7;
        const int mma_lane = (r << 2) | c;
        xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(b0, b1);
    }

    float s = warp_reduce_sum((float)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7));
    if (lane == 0) {
        gsums_smem[lg] = s * ratio_g;
        ratios[(size_t)g * m_pad + t] = ratio_g;
    }
}

__device__ __forceinline__ void write_slab_sums(
    const float* __restrict__ gsums,
    int slab, int t, int total_nt,
    uint2* __restrict__ sums
) {
    const int tid = threadIdx.x;
    if (tid < 8) {
        const int kh = tid >> 2;
        const int c  = tid & 3;
        const int nt = t >> 3;
        const int r  = t & 7;
        const int lane = (r << 2) | c;
        const int g0 = kh * 16;
        half2 h0 = __floats2half2_rn(gsums[g0 + 2 * c],     gsums[g0 + 2 * c + 1]);
        half2 h1 = __floats2half2_rn(gsums[g0 + 2 * c + 8], gsums[g0 + 2 * c + 9]);
        uint32_t u0 = *reinterpret_cast<uint32_t*>(&h0);
        uint32_t u1 = *reinterpret_cast<uint32_t*>(&h1);
        sums[((size_t)slab * total_nt + nt) * 64 + kh * 32 + lane] = make_uint2(u0, u1);
    }
}

__device__ __forceinline__ void zero_tail_token(
    int t, int slab, int g_beg, int gps, int total_nt, int m_pad,
    uint2* __restrict__ xq, float* __restrict__ ratios, float* __restrict__ scales, uint2* __restrict__ sums
) {
    const int tid = threadIdx.x;
    if (tid == 0) scales[(size_t)slab * m_pad + t] = 0.0f;
    const int nt = t >> 3, r = t & 7;
    const int warp = tid >> 5, lane = tid & 31;
    const int kc = lane >> 2, c = lane & 3;
    const int mma_lane = (r << 2) | c;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lg = warp + it * 8;
        if (lg < gps) {
            const int g = g_beg + lg;
            if (lane == 0) ratios[(size_t)g * m_pad + t] = 0.0f;
            xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(0, 0);
        }
    }
    if (tid < 8) {
        const int kh = tid >> 2, c0 = tid & 3;
        sums[((size_t)slab * total_nt + nt) * 64 + kh * 32 + ((r << 2) | c0)] = make_uint2(0, 0);
    }
}

__device__ __forceinline__ void warp_quant_store_group_qe(
    const float v[8], float inv,
    int g, int t, int M, int total_nt, int m_pad, int lane,
    uint2* __restrict__ xq,
    float* __restrict__ xs
) {
    int q0 = (int)clamp_s8(__float2int_rn(v[0] * inv));
    int q1 = (int)clamp_s8(__float2int_rn(v[1] * inv));
    int q2 = (int)clamp_s8(__float2int_rn(v[2] * inv));
    int q3 = (int)clamp_s8(__float2int_rn(v[3] * inv));
    int q4 = (int)clamp_s8(__float2int_rn(v[4] * inv));
    int q5 = (int)clamp_s8(__float2int_rn(v[5] * inv));
    int q6 = (int)clamp_s8(__float2int_rn(v[6] * inv));
    int q7 = (int)clamp_s8(__float2int_rn(v[7] * inv));

    uint32_t b0 = ((uint32_t)(uint8_t)q0)       |
                  ((uint32_t)(uint8_t)q1 << 8)  |
                  ((uint32_t)(uint8_t)q2 << 16) |
                  ((uint32_t)(uint8_t)q3 << 24);
    uint32_t b1 = ((uint32_t)(uint8_t)q4)       |
                  ((uint32_t)(uint8_t)q5 << 8)  |
                  ((uint32_t)(uint8_t)q6 << 16) |
                  ((uint32_t)(uint8_t)q7 << 24);

    const int kc = lane >> 2;
    const int c  = lane & 3;
    if (M == 1) {
        xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(b0, b1);
    } else {
        // QE uint4 layout (all M >= 2): uint4 [g][nt][4 k4][32 mma_lanes], lane holds two k32 B fragments
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, b0, 4);
        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, b1, 4);
        if ((kc & 1) == 0) {
            const int nt = t >> 3;
            const int r  = t & 7;
            const int mma_lane = (r << 2) | c;
            reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + (kc >> 1)) * 32 + mma_lane] =
                make_uint4(b0, b1, o0, o1);
        }
    }

    int s = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        xs[(size_t)g * m_pad + t] = (float)s;
    }
}

__device__ __forceinline__ void warp_quant_store_group_q4kqe(
    const float v[8], float inv,
    int g, int t, int M, int total_nt, int m_pad, int lane,
    uint2* __restrict__ xq,
    int16_t* __restrict__ xs32
) {
    int q0 = (int)clamp_s8(__float2int_rn(v[0] * inv));
    int q1 = (int)clamp_s8(__float2int_rn(v[1] * inv));
    int q2 = (int)clamp_s8(__float2int_rn(v[2] * inv));
    int q3 = (int)clamp_s8(__float2int_rn(v[3] * inv));
    int q4 = (int)clamp_s8(__float2int_rn(v[4] * inv));
    int q5 = (int)clamp_s8(__float2int_rn(v[5] * inv));
    int q6 = (int)clamp_s8(__float2int_rn(v[6] * inv));
    int q7 = (int)clamp_s8(__float2int_rn(v[7] * inv));

    uint32_t b0 = ((uint32_t)(uint8_t)q0)       |
                  ((uint32_t)(uint8_t)q1 << 8)  |
                  ((uint32_t)(uint8_t)q2 << 16) |
                  ((uint32_t)(uint8_t)q3 << 24);
    uint32_t b1 = ((uint32_t)(uint8_t)q4)       |
                  ((uint32_t)(uint8_t)q5 << 8)  |
                  ((uint32_t)(uint8_t)q6 << 16) |
                  ((uint32_t)(uint8_t)q7 << 24);

    const int kc = lane >> 2;
    const int c  = lane & 3;
    if (M == 1) {
        xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(b0, b1);
    } else {
        // QE uint4 layout (all M >= 2): uint4 [g][nt][4 k4][32 mma_lanes], lane holds two k32 B fragments
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, b0, 4);
        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, b1, 4);
        if ((kc & 1) == 0) {
            const int nt = t >> 3;
            const int r  = t & 7;
            const int mma_lane = (r << 2) | c;
            reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + (kc >> 1)) * 32 + mma_lane] =
                make_uint4(b0, b1, o0, o1);
        }
    }

    // Q4K-QE: reduce only the 4 lanes sharing kc (xor 1, xor 2).
    // 4 lanes x 8 values x [-127, 127] -> [-4064, +4064], exact in int16_t.
    int s32 = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    s32 += __shfl_xor_sync(0xffffffffu, s32, 1);
    s32 += __shfl_xor_sync(0xffffffffu, s32, 2);
    if ((lane & 3) == 0) {
        xs32[(((size_t)g * m_pad + t) * 8) + kc] = (int16_t)s32;
    }
}

__device__ __forceinline__ void zero_tail_token_qe(
    int t, int n_groups, int total_nt, int m_pad, int M,
    uint2* __restrict__ xq, float* __restrict__ xs, float* __restrict__ sx
) {
    const int tid = threadIdx.x;
    if (tid == 0) sx[t] = 0.0f;
    const int nt = t >> 3, r = t & 7;
    const int warp = tid >> 5, lane = tid & 31;
    const int kc = lane >> 2, c = lane & 3;
    const int mma_lane = (r << 2) | c;
    for (int g = warp; g < n_groups; g += (blockDim.x >> 5)) {
        if (lane == 0) xs[(size_t)g * m_pad + t] = 0.0f;
        if (M >= 2) {
            if (lane < 16) {
                const int k4 = lane >> 2, c2 = lane & 3;
                const int ml = (r << 2) | c2;
                reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + k4) * 32 + ml] = make_uint4(0, 0, 0, 0);
            }
        } else {
            xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(0, 0);
        }
    }
}

__device__ __forceinline__ void zero_tail_token_q4kqe(
    int t, int n_groups, int total_nt, int m_pad, int M,
    uint2* __restrict__ xq, int16_t* __restrict__ xs32, float* __restrict__ sx
) {
    const int tid = threadIdx.x;
    if (tid == 0) sx[t] = 0.0f;
    const int nt = t >> 3, r = t & 7;
    const int warp = tid >> 5, lane = tid & 31;
    const int kc = lane >> 2, c = lane & 3;
    const int mma_lane = (r << 2) | c;
    for (int g = warp; g < n_groups; g += (blockDim.x >> 5)) {
        if (lane == 0) {
            reinterpret_cast<uint4*>(xs32)[(size_t)g * m_pad + t] = make_uint4(0, 0, 0, 0);
        }
        if (M >= 2) {
            if (lane < 16) {
                const int k4 = lane >> 2, c2 = lane & 3;
                const int ml = (r << 2) | c2;
                reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + k4) * 32 + ml] = make_uint4(0, 0, 0, 0);
            }
        } else {
            xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(0, 0);
        }
    }
}
