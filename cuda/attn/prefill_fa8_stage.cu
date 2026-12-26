#include "common.cuh"

// FA8 K8/V8 staging: paged-global, v2, and SWA prepare kernels (moved
// verbatim from cuda/glimmer_attn.cu).

// Single-launch K8 + V8 preparation from paged Q4_1 global KV pool for 1 chunk (<= 16384 keys)!
// Grid: (n_tiles * 2, 2 kv_heads), Block: 256 threads (8 warps, each warp decodes 4 of the 32 keys).
__global__ void __launch_bounds__(256)
fa8_prepare_paged_kv_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off,
    int chunk_beg,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,          // kq_scale * FA8_LOG2E
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV
) {
    const int blk32 = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tile  = blk32 >> 1;
    const int ks    = blk32 & 1; // 0 = keys 0..31 of tile, 1 = keys 32..63
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;  // 0..7
    const int lane  = tid & 31;  // 0..31

    __shared__ int8_t s_K[32][132];
    __shared__ int8_t s_V[32][132];

    const int local_k0 = blk32 * 32;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int kl = warp + it * 8; // 0..31
        const int lk = local_k0 + kl;
        const int k  = chunk_beg + lk;
        if (lk < chunk_len) {
            const int lp  = k / KV_GLOBAL_PAGE;
            const int off = k % KV_GLOBAL_PAGE;
            const int pp  = page_tbl[page_off + lp];
            const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                            + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
            const uint8_t* kqs = kv_pool + hb + off * 64;
            const uint8_t* vqs = kv_pool + hb + 8192 + off * 64;
            const half2*   kdm = (const half2*)(kv_pool + hb + 16384) + off * 4;
            const half2*   vdm = (const half2*)(kv_pool + hb + 16384 + 2048) + off * 4;

            float kf[4], vf[4];
            float kam = 0.0f, vam = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float2 kdf = __half22float2(kdm[g]);
                const float2 vdf = __half22float2(vdm[g]);
                const uint8_t bk = kqs[g * 16 + (lane & 15)];
                const uint8_t bv = vqs[g * 16 + (lane & 15)];
                const int qk = (lane < 16) ? (bk & 0x0F) : (bk >> 4);
                const int qv = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
                kf[g] = fmaf(kdf.x, (float)qk, kdf.y);
                vf[g] = fmaf(vdf.x, (float)qv, vdf.y);
                kam = fmaxf(kam, fabsf(kf[g]));
                vam = fmaxf(vam, fabsf(vf[g]));
            }
            kam = warp_reduce_max(kam);
            vam = warp_reduce_max(vam);
            const float k_inv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            if (lane == 0) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (kam * (1.0f / 127.0f)) * k_mul;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) ;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = clamp_s8(__float2int_rn(kf[g] * k_inv));
                s_V[kl][g * 32 + lane] = clamp_s8(__float2int_rn(vf[g] * v_inv));
            }
        } else {
            if (lane == 0 && lk < n_tiles * FA8_TILE) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = 0;
                s_V[kl][g * 32 + lane] = 0;
            }
        }
    }
    __syncthreads();

    // Pack K8 into QK MMA B-fragment order (zero shuffles between QK & PV!) + V8 into PV B-fragment order!
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256; // 0..511
        // K8 packing
        {
            const int g_off = idx >> 7;        // 0..3
            const int s     = (idx >> 5) & 3;  // 0..3
            const int ln    = idx & 31;        // 0..31
            const int rk    = ln >> 2;         // 0..7
            const int c     = ln & 3;          // 0..3
            const int h_loc = g_off >> 1;      // 0..1
            const int p_loc = g_off & 1;       // 0..1
            const int c_k   = rk >> 1;         // 0..3
            const int b_k   = rk & 1;          // 0..1
            const int key_l = h_loc * 16 + c_k * 4 + p_loc * 2 + b_k;
            const int d0    = s * 32 + c * 4;
            const int d1    = d0 + 16;
            uint32_t w0 = ((uint32_t)(uint8_t)s_K[key_l][d0 + 0])       |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 1] << 8)  |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 2] << 16) |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 3] << 24);
            uint32_t w1 = ((uint32_t)(uint8_t)s_K[key_l][d1 + 0])       |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 1] << 8)  |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 2] << 16) |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 3] << 24);
            const int g = ks * 4 + g_off;
            K8[(((size_t)hkv * n_tiles + tile) * 32 + g * 4 + s) * 32 + ln] = make_uint2(w0, w1);
        }
        // V8 packing
        {
            const int gd  = idx >> 5;          // 0..15
            const int ln  = idx & 31;          // 0..31
            const int r   = ln >> 2;           // 0..7
            const int c   = ln & 3;            // 0..3
            const int dim = gd * 8 + r;
            uint32_t w0 = ((uint32_t)(uint8_t)s_V[4 * c + 0][dim])       |
                          ((uint32_t)(uint8_t)s_V[4 * c + 1][dim] << 8)  |
                          ((uint32_t)(uint8_t)s_V[4 * c + 2][dim] << 16) |
                          ((uint32_t)(uint8_t)s_V[4 * c + 3][dim] << 24);
            uint32_t w1 = ((uint32_t)(uint8_t)s_V[16 + 4 * c + 0][dim])       |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 1][dim] << 8)  |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 2][dim] << 16) |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 3][dim] << 24);
            V8[(((size_t)hkv * n_tiles + tile) * 16 + gd) * 64 + ks * 32 + ln] = make_uint2(w0, w1);
        }
    }
}

__global__ void __launch_bounds__(256)
fa8_prepare_v2_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off,
    int chunk_beg,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV
) {
    const int tile  = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ int8_t s_K[64][132];
    __shared__ int8_t s_V[64][132];

    const int local_k0 = tile * 64;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int kl = warp + it * 8;
        const int lk = local_k0 + kl;
        const int k  = chunk_beg + lk;
        if (lk < chunk_len) {
            const int lp  = k / KV_GLOBAL_PAGE;
            const int off = k % KV_GLOBAL_PAGE;
            const int pp  = page_tbl[page_off + lp];
            const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                            + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
            const uint8_t* kqs = kv_pool + hb + off * 64;
            const uint8_t* vqs = kv_pool + hb + 8192 + off * 64;
            const half2*   kdm = (const half2*)(kv_pool + hb + 16384) + off * 4;
            const half2*   vdm = (const half2*)(kv_pool + hb + 16384 + 2048) + off * 4;

            float kf[4], vf[4];
            float kam = 0.0f, vam = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float2 kdf = __half22float2(kdm[g]);
                const float2 vdf = __half22float2(vdm[g]);
                const uint8_t bk = kqs[g * 16 + (lane & 15)];
                const uint8_t bv = vqs[g * 16 + (lane & 15)];
                const int qk = (lane < 16) ? (bk & 0x0F) : (bk >> 4);
                const int qv = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
                kf[g] = fmaf(kdf.x, (float)qk, kdf.y);
                vf[g] = fmaf(vdf.x, (float)qv, vdf.y);
                kam = fmaxf(kam, fabsf(kf[g]));
                vam = fmaxf(vam, fabsf(vf[g]));
            }
            kam = warp_reduce_max(kam);
            vam = warp_reduce_max(vam);
            const float k_inv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            if (lane == 0) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (kam * (1.0f / 127.0f)) * k_mul;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) * 256.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = clamp_s8(__float2int_rn(kf[g] * k_inv));
                s_V[kl][g * 32 + lane] = clamp_s8(__float2int_rn(vf[g] * v_inv));
            }
        } else {
            if (lane == 0 && lk < n_tiles * FA8_TILE) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = 0;
                s_V[kl][g * 32 + lane] = 0;
            }
        }
    }
    __syncthreads();

    // Coalesced 16-byte uint4 stores for K8 and V8!
    // Paired-fragment K8/V8 stores: K [16 (h,s) pairs][32 lanes] uint4, V [16 gd][32 lanes] uint4
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        {
            const int pidx = idx >> 5;       // h*4+s
            const int ln = idx & 31;
            const int h = pidx >> 2, s = pidx & 3;
            const int p_old = ln >> 1;
            const int half = ln & 1;
            const int rk = p_old >> 1;
            const int c_k = rk >> 1, b_k = rk & 1;
            const int c0 = (p_old & 1) * 2;
            const int d = s * 32 + c0 * 4 + half * 4;
            const int g_e = 2 * h, g_o = 2 * h + 1;
            const int key_e = (g_e >> 1) * 16 + (g_e & 1) * 2 + c_k * 4 + b_k;
            const int key_o = (g_o >> 1) * 16 + (g_o & 1) * 2 + c_k * 4 + b_k;
            const uint32_t e0 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d]);
            const uint32_t e1 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d + 16]);
            const uint32_t o0 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d]);
            const uint32_t o1 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d + 16]);
            uint4* kdst = reinterpret_cast<uint4*>(K8 + ((size_t)hkv * n_tiles + tile) * 1024);
            kdst[pidx * 32 + ln] = make_uint4(e0, e1, o0, o1);
        }
        {
            const int gd = idx >> 5;
            const int ln = idx & 31;
            const int p_old = ln >> 1;
            const int r = p_old >> 1;
            const int c_lane = (p_old & 1) * 2 + (ln & 1);
            const int dim = gd * 8 + r;
            uint32_t v0[2], v1[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbase = q * 32;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w0 |= (uint32_t)(uint8_t)s_V[kbase + 4 * c_lane + j][dim] << (8 * j);
                    w1 |= (uint32_t)(uint8_t)s_V[kbase + 16 + 4 * c_lane + j][dim] << (8 * j);
                }
                v0[q] = w0; v1[q] = w1;
            }
            uint4* vdst = reinterpret_cast<uint4*>(V8 + ((size_t)hkv * n_tiles + tile) * 1024);
            vdst[gd * 32 + ln] = make_uint4(v0[0], v1[0], v0[1], v1[1]);
        }
    }
}

// SWA counterpart of fa8_prepare_v2_kernel: converts Q8_0 SWA KV (staged current chunk + 33-page ring)
// into per-key-scaled INT8 K8/V8 MMA fragments + SK/SV log2 scales for a contiguous key range [base_key, base_key+chunk_len).
__global__ void __launch_bounds__(256)
fa8_prepare_swa_kernel(
    const uint8_t* __restrict__ swa_pool,
    const uint8_t* __restrict__ swa_stage,
    const TokenMeta* __restrict__ meta,
    int stage_pos0,
    int base_key,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV, int swa_q4
) {
    const int tile  = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ int8_t s_K[64][132];
    __shared__ int8_t s_V[64][132];

    const int swa_slot = meta[0].swa_slot;
    const int local_k0 = tile * 64;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int kl = warp + it * 8;
        const int lk = local_k0 + kl;
        if (lk < chunk_len) {
            const int k = base_key + lk;
            const uint8_t* head_base;
            int off;
            const int layer_bytes = swa_q4 ? KV_SWA_Q4_1_LAYER_BYTES : KV_SWA_LAYER_BYTES;
            const int head_bytes  = swa_q4 ? KV_SWA_Q4_1_HEAD_BYTES : KV_SWA_HEAD_BYTES;
            if (swa_stage != nullptr && k >= stage_pos0) {
                const int lk_stage = k - stage_pos0;
                const int sp = lk_stage / KV_SWA_PAGE;
                off = lk_stage % KV_SWA_PAGE;
                head_base = swa_stage
                          + (size_t)sp * layer_bytes
                          + (size_t)hkv * head_bytes;
            } else {
                const int ring_pos = k % (33 * KV_SWA_PAGE);
                const int p = ring_pos / KV_SWA_PAGE;
                off = ring_pos % KV_SWA_PAGE;
                head_base = swa_pool
                          + ((size_t)(swa_slot * 33 + p) * (size_t)n_layers + (size_t)layer_idx) * layer_bytes
                          + (size_t)hkv * head_bytes;
            }
            float kf[4], vf[4];
            float kam = 0.0f, vam = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int dim = g * 32 + lane;
                if (swa_q4) {
                    const uint8_t* kqs = head_base + off * 64;
                    const uint8_t* vqs = head_base + KV_SWA_Q4_1_PLANE_BYTES + off * 64;
                    const half2*   kdm = (const half2*)(head_base + KV_SWA_Q4_1_QS_BYTES) + off * 4;
                    const half2*   vdm = (const half2*)(head_base + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES) + off * 4;
                    const int sub = dim & 31;
                    const uint8_t kb = kqs[g * 16 + (sub & 15)];
                    const uint8_t vb = vqs[g * 16 + (sub & 15)];
                    const float2 kdf = __half22float2(kdm[g]);
                    const float2 vdf = __half22float2(vdm[g]);
                    kf[g] = fmaf(kdf.x, (float)((sub < 16) ? (kb & 0x0F) : (kb >> 4)), kdf.y);
                    vf[g] = fmaf(vdf.x, (float)((sub < 16) ? (vb & 0x0F) : (vb >> 4)), vdf.y);
                } else {
                    const int8_t* kqs = (const int8_t*)(head_base) + off * 128;
                    const int8_t* vqs = (const int8_t*)(head_base + 8192) + off * 128;
                    const half*   kd  = (const half*)(head_base + 16384) + off * 4;
                    const half*   vd  = (const half*)(head_base + 16384 + 512) + off * 4;
                    const float ksc = __half2float(kd[g]);
                    const float vsc = __half2float(vd[g]);
                    kf[g] = (float)kqs[dim] * ksc;
                    vf[g] = (float)vqs[dim] * vsc;
                }
                kam = fmaxf(kam, fabsf(kf[g]));
                vam = fmaxf(vam, fabsf(vf[g]));
            }
            kam = warp_reduce_max(kam);
            vam = warp_reduce_max(vam);
            const float k_inv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            if (lane == 0) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (kam * (1.0f / 127.0f)) * k_mul;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) * 256.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = clamp_s8(__float2int_rn(kf[g] * k_inv));
                s_V[kl][g * 32 + lane] = clamp_s8(__float2int_rn(vf[g] * v_inv));
            }
        } else {
            if (lane == 0 && lk < n_tiles * FA8_TILE) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = 0;
                s_V[kl][g * 32 + lane] = 0;
            }
        }
    }
    __syncthreads();

    // Identical INT8 MMA-fragment packing to fa8_prepare_v2_kernel
    // Paired-fragment K8/V8 stores: K [16 (h,s) pairs][32 lanes] uint4, V [16 gd][32 lanes] uint4
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        {
            const int pidx = idx >> 5;       // h*4+s
            const int ln = idx & 31;
            const int h = pidx >> 2, s = pidx & 3;
            const int p_old = ln >> 1;
            const int half = ln & 1;
            const int rk = p_old >> 1;
            const int c_k = rk >> 1, b_k = rk & 1;
            const int c0 = (p_old & 1) * 2;
            const int d = s * 32 + c0 * 4 + half * 4;
            const int g_e = 2 * h, g_o = 2 * h + 1;
            const int key_e = (g_e >> 1) * 16 + (g_e & 1) * 2 + c_k * 4 + b_k;
            const int key_o = (g_o >> 1) * 16 + (g_o & 1) * 2 + c_k * 4 + b_k;
            const uint32_t e0 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d]);
            const uint32_t e1 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d + 16]);
            const uint32_t o0 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d]);
            const uint32_t o1 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d + 16]);
            uint4* kdst = reinterpret_cast<uint4*>(K8 + ((size_t)hkv * n_tiles + tile) * 1024);
            kdst[pidx * 32 + ln] = make_uint4(e0, e1, o0, o1);
        }
        {
            const int gd = idx >> 5;
            const int ln = idx & 31;
            const int p_old = ln >> 1;
            const int r = p_old >> 1;
            const int c_lane = (p_old & 1) * 2 + (ln & 1);
            const int dim = gd * 8 + r;
            uint32_t v0[2], v1[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbase = q * 32;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w0 |= (uint32_t)(uint8_t)s_V[kbase + 4 * c_lane + j][dim] << (8 * j);
                    w1 |= (uint32_t)(uint8_t)s_V[kbase + 16 + 4 * c_lane + j][dim] << (8 * j);
                }
                v0[q] = w0; v1[q] = w1;
            }
            uint4* vdst = reinterpret_cast<uint4*>(V8 + ((size_t)hkv * n_tiles + tile) * 1024);
            vdst[gd * 32 + ln] = make_uint4(v0[0], v1[0], v0[1], v1[1]);
        }
    }
}
