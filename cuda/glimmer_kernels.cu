#include "glimmer_common.cuh"

// ============================================================================
// Vectorized Load / Store Helpers (4-half = 8B uint2, 4-float = 16B float4)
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

// Register-direct warp-per-group quantize & write (ZERO SMEM packing, ZERO barriers per group!)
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

// ============================================================================
// 1. Embedding Lookup (Text Q4 + Vision FP16) + Unit-Weight RMSNorm (eps = 1e-5)
//    When tokens[tok_idx] < 0 and vis_embds != nullptr: reads vis_embds[(-tok_id - 1) * 6656]!
// ============================================================================
__global__ void embd_lookup_rmsnorm_kernel(
    const uint8_t* __restrict__ qs,
    const uint32_t* __restrict__ sm,
    const int32_t* __restrict__ tokens,
    const half* __restrict__ vis_embds,
    half* __restrict__ out,
    int M, float eps
) {
    const int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    const int tid = threadIdx.x;
    const int tok_id = tokens[tok_idx];

    __shared__ float vals[GL_N_EMBD];
    __shared__ float s_sum[8];

    float ss = 0.0f;
    if (tok_id < 0 && vis_embds != nullptr) {
        const half* vrow = vis_embds + (size_t)(-tok_id - 1) * GL_N_EMBD;
        for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
            float2 vf = __half22float2(reinterpret_cast<const half2*>(vrow)[i]);
            vals[2 * i]     = vf.x;
            vals[2 * i + 1] = vf.y;
            ss = fmaf(vf.x, vf.x, fmaf(vf.y, vf.y, ss));
        }
    } else {
        const int safe_id = (tok_id >= 0 && tok_id < GL_N_VOCAB) ? tok_id : 0;
        const uint8_t* row_qs = qs + (size_t)safe_id * (GL_N_EMBD / 2);
        const uint32_t* row_sm = sm + (size_t)safe_id * (GL_N_EMBD / GL_GROUP);
        for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
            const int g = (i * 2) >> 8;
            const uint32_t sp = row_sm[g];
            const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
            const uint8_t b = row_qs[i];
            const float v0 = sf.x * (float)(b & 0x0F) - sf.y;
            const float v1 = sf.x * (float)(b >> 4)   - sf.y;
            vals[2 * i]     = v0;
            vals[2 * i + 1] = v1;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
    }

    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)GL_N_EMBD + eps);
    }
    __syncthreads();

    const float inv = s_sum[0];
    half* dst = out + (size_t)tok_idx * GL_N_EMBD;
    for (int i = tid; i < GL_N_EMBD; i += 256) {
        dst[i] = __float2half(vals[i] * inv);
    }
}

// ============================================================================
// 2. General Quantizer: half[M, K] -> Q8G256 (ZERO local memory spill!)
// ============================================================================
__global__ void quant_half_to_q8g256_kernel(
    const half* __restrict__ X,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int K, int n_slabs, int gps, int m_pad
) {
    const int t = blockIdx.x;
    const int slab = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    const int g_beg = slab * gps;

    if (t >= M) {
        zero_tail_token(t, slab, g_beg, gps, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* xt = X + (size_t)t * K;
    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[4][8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lg = warp + it * 8;
        if (lg < gps) {
            const int g = g_beg + lg;
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            load_half4(xt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            load_half4(xt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])), fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))),
                fmaxf(fmaxf(fabsf(v[it][4]), fabsf(v[it][5])), fmaxf(fabsf(v[it][6]), fabsf(v[it][7])))
            );
            am = warp_reduce_max(am);
            if (lane == 0) gamax[lg] = am;
        }
    }
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < gps) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[(size_t)slab * m_pad + t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lg = warp + it * 8;
        if (lg < gps) {
            warp_quant_store_group(v[it], gamax[lg], sam, g_beg + lg, lg, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
        }
    }
    __syncthreads();
    write_slab_sums(gsums, slab, t, total_nt, sums);
}

// ============================================================================
// 3. Fused RMSNorm -> Q8G256 (K = 6656, ZERO local memory spill!)
// ============================================================================
__global__ void rmsnorm_to_q8g256_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad, float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 26;

    if (t >= M) {
        zero_tail_token(t, 0, 0, GPS, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* xt = X + (size_t)t * GL_N_EMBD;
    __shared__ float s_sum[8];
    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[4][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            load_half4(xt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            load_half4(xt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss = fmaf(v[it][i], v[it][i], ss);
        }
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)GL_N_EMBD + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float4 w0 = *reinterpret_cast<const float4*>(weight + k0);
            float4 w1 = *reinterpret_cast<const float4*>(weight + k1);
            v[it][0] *= inv_rms * w0.x; v[it][1] *= inv_rms * w0.y;
            v[it][2] *= inv_rms * w0.z; v[it][3] *= inv_rms * w0.w;
            v[it][4] *= inv_rms * w1.x; v[it][5] *= inv_rms * w1.y;
            v[it][6] *= inv_rms * w1.z; v[it][7] *= inv_rms * w1.w;
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])), fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))),
                fmaxf(fmaxf(fabsf(v[it][4]), fabsf(v[it][5])), fmaxf(fabsf(v[it][6]), fabsf(v[it][7])))
            );
            am = warp_reduce_max(am);
            if (lane == 0) gamax[g] = am;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float m = (tid < GPS) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            warp_quant_store_group(v[it], gamax[g], sam, g, g, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
        }
    }
    __syncthreads();
    write_slab_sums(gsums, 0, t, total_nt, sums);
}

// ============================================================================
// 4A. Standalone Post-RMSNorm (eps=1e-8) + Residual Add (ZERO local memory spill!)
// ============================================================================
__global__ void post_norm_add_kernel(
    const half* __restrict__ delta,
    const float* __restrict__ post_w,
    half* __restrict__ residual,
    int M, float post_eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const half* dt = delta + (size_t)t * GL_N_EMBD;
    half* rt = residual + (size_t)t * GL_N_EMBD;

    __shared__ float s_sum[8];
    float d[4][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < 26) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            load_half4(dt + k0, d[it][0], d[it][1], d[it][2], d[it][3]);
            load_half4(dt + k1, d[it][4], d[it][5], d[it][6], d[it][7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss = fmaf(d[it][i], d[it][i], ss);
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)GL_N_EMBD + post_eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < 26) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float r0, r1, r2, r3, r4, r5, r6, r7;
            load_half4(rt + k0, r0, r1, r2, r3);
            load_half4(rt + k1, r4, r5, r6, r7);
            float4 pw0 = *reinterpret_cast<const float4*>(post_w + k0);
            float4 pw1 = *reinterpret_cast<const float4*>(post_w + k1);
            store_half4(rt + k0, r0 + d[it][0]*inv*pw0.x, r1 + d[it][1]*inv*pw0.y,
                                 r2 + d[it][2]*inv*pw0.z, r3 + d[it][3]*inv*pw0.w);
            store_half4(rt + k1, r4 + d[it][4]*inv*pw1.x, r5 + d[it][5]*inv*pw1.y,
                                 r6 + d[it][6]*inv*pw1.z, r7 + d[it][7]*inv*pw1.w);
        }
    }
}

// ============================================================================
// 4B. FUSED Sandwich: Post-RMSNorm(1e-8) + Residual Add (+ optional DFlash tap)
//                     + Next Pre-RMSNorm(1e-5) -> Q8G256 (ZERO local spill!)
// ============================================================================
__global__ void post_norm_add_rmsnorm_to_q8_kernel(
    const half* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    half* __restrict__ residual,
    half* __restrict__ tap_dst,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad, float post_eps, float pre_eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 26;

    if (t >= M) {
        zero_tail_token(t, 0, 0, GPS, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* dt = delta + (size_t)t * GL_N_EMBD;
    half* rt = residual + (size_t)t * GL_N_EMBD;
    // Tap destination has stride 5 * GL_N_EMBD (33280) so [t, tap_slot, 6656] is contiguous [M, 33280]!
    half* td = tap_dst ? (tap_dst + (size_t)t * (5 * GL_N_EMBD)) : nullptr;

    __shared__ float s_sum[8];
    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[4][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            load_half4(dt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            load_half4(dt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss = fmaf(v[it][i], v[it][i], ss);
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)GL_N_EMBD + post_eps);
    }
    __syncthreads();
    const float inv_post = s_sum[0];

    float ss2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float r0, r1, r2, r3, r4, r5, r6, r7;
            load_half4(rt + k0, r0, r1, r2, r3);
            load_half4(rt + k1, r4, r5, r6, r7);
            float4 pw0 = *reinterpret_cast<const float4*>(post_w + k0);
            float4 pw1 = *reinterpret_cast<const float4*>(post_w + k1);

            half2 h01 = __floats2half2_rn(r0 + v[it][0]*inv_post*pw0.x, r1 + v[it][1]*inv_post*pw0.y);
            half2 h23 = __floats2half2_rn(r2 + v[it][2]*inv_post*pw0.z, r3 + v[it][3]*inv_post*pw0.w);
            half2 h45 = __floats2half2_rn(r4 + v[it][4]*inv_post*pw1.x, r5 + v[it][5]*inv_post*pw1.y);
            half2 h67 = __floats2half2_rn(r6 + v[it][6]*inv_post*pw1.z, r7 + v[it][7]*inv_post*pw1.w);

            uint2 u0 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            uint2 u1 = make_uint2(*reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            *reinterpret_cast<uint2*>(rt + k0) = u0;
            *reinterpret_cast<uint2*>(rt + k1) = u1;
            if (td) {
                *reinterpret_cast<uint2*>(td + k0) = u0;
                *reinterpret_cast<uint2*>(td + k1) = u1;
            }

            float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            float2 f45 = __half22float2(h45), f67 = __half22float2(h67);
            v[it][0] = f01.x; v[it][1] = f01.y; v[it][2] = f23.x; v[it][3] = f23.y;
            v[it][4] = f45.x; v[it][5] = f45.y; v[it][6] = f67.x; v[it][7] = f67.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss2 = fmaf(v[it][i], v[it][i], ss2);
        }
    }
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) s_sum[warp] = ss2;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)GL_N_EMBD + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_sum[0];

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float4 nw0 = *reinterpret_cast<const float4*>(next_pre_w + k0);
            float4 nw1 = *reinterpret_cast<const float4*>(next_pre_w + k1);
            v[it][0] *= inv_pre * nw0.x; v[it][1] *= inv_pre * nw0.y;
            v[it][2] *= inv_pre * nw0.z; v[it][3] *= inv_pre * nw0.w;
            v[it][4] *= inv_pre * nw1.x; v[it][5] *= inv_pre * nw1.y;
            v[it][6] *= inv_pre * nw1.z; v[it][7] *= inv_pre * nw1.w;
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])), fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))),
                fmaxf(fmaxf(fabsf(v[it][4]), fabsf(v[it][5])), fmaxf(fabsf(v[it][6]), fabsf(v[it][7])))
            );
            am = warp_reduce_max(am);
            if (lane == 0) gamax[g] = am;
        }
    }
    __syncthreads();

    if (tid < 32) {
        float m = (tid < GPS) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            warp_quant_store_group(v[it], gamax[g], sam, g, g, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
        }
    }
    __syncthreads();
    write_slab_sums(gsums, 0, t, total_nt, sums);
}

// ============================================================================
// 5. Fused Attn Output Gate -> Q8G256 (K = 4096, 16 groups, ZERO local spill!)
// ============================================================================
__global__ void attn_gate_mul_to_q8_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 16;

    if (t >= M) {
        zero_tail_token(t, 0, 0, GPS, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* at = attn_out + (size_t)t * GL_Q_DIM;
    const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + 4608;

    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[2][8];
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        load_half4(at + k0, a0, a1, a2, a3);
        load_half4(at + k1, a4, a5, a6, a7);
        load_half4(gt + k0, g0, g1, g2, g3);
        load_half4(gt + k1, g4, g5, g6, g7);
        v[idx][0] = a0 / (1.0f + __expf(-g0));
        v[idx][1] = a1 / (1.0f + __expf(-g1));
        v[idx][2] = a2 / (1.0f + __expf(-g2));
        v[idx][3] = a3 / (1.0f + __expf(-g3));
        v[idx][4] = a4 / (1.0f + __expf(-g4));
        v[idx][5] = a5 / (1.0f + __expf(-g5));
        v[idx][6] = a6 / (1.0f + __expf(-g6));
        v[idx][7] = a7 / (1.0f + __expf(-g7));
        float am = fmaxf(
            fmaxf(fmaxf(fabsf(v[idx][0]), fabsf(v[idx][1])), fmaxf(fabsf(v[idx][2]), fabsf(v[idx][3]))),
            fmaxf(fmaxf(fabsf(v[idx][4]), fabsf(v[idx][5])), fmaxf(fabsf(v[idx][6]), fabsf(v[idx][7])))
        );
        am = warp_reduce_max(am);
        if (lane == 0) gamax[g] = am;
    }
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < GPS) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        warp_quant_store_group(v[idx], gamax[g], sam, g, g, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
    }
    __syncthreads();
    write_slab_sums(gsums, 0, t, total_nt, sums);
}

// ============================================================================
// 6. Fused SwiGLU -> Q8G256 (K = 19968, 3 slabs x 26 groups, ZERO local spill!)
// ============================================================================
__global__ void swiglu_to_q8g256_kernel(
    const half* __restrict__ gu,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    const int slab = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 26;
    const int g_beg = slab * GPS;

    if (t >= M) {
        zero_tail_token(t, slab, g_beg, GPS, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* g_ptr = gu + (size_t)t * GL_GU_DIM;
    const half* u_ptr = g_ptr + GL_N_FF;

    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[4][8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lg = warp + it * 8;
        if (lg < GPS) {
            const int k0 = (g_beg + lg) * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float g0, g1, g2, g3, g4, g5, g6, g7;
            float u0, u1, u2, u3, u4, u5, u6, u7;
            load_half4(g_ptr + k0, g0, g1, g2, g3);
            load_half4(g_ptr + k1, g4, g5, g6, g7);
            load_half4(u_ptr + k0, u0, u1, u2, u3);
            load_half4(u_ptr + k1, u4, u5, u6, u7);
            v[it][0] = (g0 / (1.0f + __expf(-g0))) * u0;
            v[it][1] = (g1 / (1.0f + __expf(-g1))) * u1;
            v[it][2] = (g2 / (1.0f + __expf(-g2))) * u2;
            v[it][3] = (g3 / (1.0f + __expf(-g3))) * u3;
            v[it][4] = (g4 / (1.0f + __expf(-g4))) * u4;
            v[it][5] = (g5 / (1.0f + __expf(-g5))) * u5;
            v[it][6] = (g6 / (1.0f + __expf(-g6))) * u6;
            v[it][7] = (g7 / (1.0f + __expf(-g7))) * u7;
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])), fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))),
                fmaxf(fmaxf(fabsf(v[it][4]), fabsf(v[it][5])), fmaxf(fabsf(v[it][6]), fabsf(v[it][7])))
            );
            am = warp_reduce_max(am);
            if (lane == 0) gamax[lg] = am;
        }
    }
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < GPS) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[(size_t)slab * m_pad + t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lg = warp + it * 8;
        if (lg < GPS) {
            warp_quant_store_group(v[it], gamax[lg], sam, g_beg + lg, lg, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
        }
    }
    __syncthreads();
    write_slab_sums(gsums, slab, t, total_nt, sums);
}

// ============================================================================
// 7. Fused QK-Norm + Interleaved NORM RoPE (SWA only) + Paged KV Store
// ============================================================================
__global__ void qk_norm_rope_kv_store_kernel(
    const half* __restrict__ qkvg,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const TokenMeta* __restrict__ meta,
    const int32_t* __restrict__ page_tbl,
    half* __restrict__ q_out,
    uint8_t* __restrict__ kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps
) {
    const int t = blockIdx.x;
    const int item = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= M) return;

    const int pos = meta[t].pos;
    const half* row = qkvg + (size_t)t * GL_QKVG_DIM;

    if (item < GL_N_HEAD) {
        const half2 h = reinterpret_cast<const half2*>(row + item * GL_HEAD_DIM)[tid];
        float2 xf = __half22float2(h);
        float x0 = xf.x, x1 = xf.y;
        float ss = x0 * x0 + x1 * x1;
        __shared__ float wsum[2];
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) wsum[tid >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
        float2 qw = reinterpret_cast<const float2*>(q_norm_w)[tid];
        x0 = x0 * inv * qw.x;
        x1 = x1 * inv * qw.y;

        if (is_swa) {
            float s, c;
            glimmer_rope_sincos(pos, tid, rope_base, s, c);
            float rx0 = x0 * c - x1 * s;
            float rx1 = x0 * s + x1 * c;
            x0 = rx0;
            x1 = rx1;
        }
        reinterpret_cast<half2*>(q_out + ((size_t)t * GL_N_HEAD + item) * GL_HEAD_DIM)[tid] =
            __floats2half2_rn(x0, x1);
    } else {
        const int hkv = item - GL_N_HEAD;
        const half2 kh = reinterpret_cast<const half2*>(row + 4096 + hkv * GL_HEAD_DIM)[tid];
        const half2 vh = reinterpret_cast<const half2*>(row + 4352 + hkv * GL_HEAD_DIM)[tid];
        float2 kf = __half22float2(kh);
        float2 vf = __half22float2(vh);
        float k0 = kf.x, k1 = kf.y;
        float ss = k0 * k0 + k1 * k1;
        __shared__ float wsum[2];
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) wsum[tid >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
        float2 kw = reinterpret_cast<const float2*>(k_norm_w)[tid];
        k0 = k0 * inv * kw.x;
        k1 = k1 * inv * kw.y;

        if (is_swa) {
            float s, c;
            glimmer_rope_sincos(pos, tid, rope_base, s, c);
            float rk0 = k0 * c - k1 * s;
            float rk1 = k0 * s + k1 * c;
            k0 = rk0;
            k1 = rk1;
        }

        __shared__ float sk[128];
        __shared__ float sv[128];
        sk[2 * tid]     = k0;
        sk[2 * tid + 1] = k1;
        sv[2 * tid]     = vf.x;
        sv[2 * tid + 1] = vf.y;
        __syncthreads();

        const int kv_pos = meta[t].kv_pos;
        if (is_swa == 2) {
            // Exact SWA Prefill Staging Mode: write token `t` to contiguous single-layer staging buffer
            // so persistent 2112-slot SWA ring is NEVER overwritten before attention reads prior context!
            const int page_in_stage = t / KV_SWA_PAGE;
            const int off_in_page   = t % KV_SWA_PAGE;
            const size_t head_base  = (size_t)page_in_stage * KV_SWA_LAYER_BYTES
                                    + (size_t)hkv * KV_SWA_HEAD_BYTES;
            int8_t* k_qs = (int8_t*)(kv_pool + head_base);
            int8_t* v_qs = (int8_t*)(kv_pool + head_base + 8192);
            half*   k_d  = (half*)(kv_pool + head_base + 16384);
            half*   v_d  = (half*)(kv_pool + head_base + 16384 + 512);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            int8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            half*   dst_d  = (w == 0) ? k_d  : v_d;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float val = src_arr[g * 32 + l];
                float am = warp_reduce_max(fabsf(val));
                float d = am * (1.0f / 127.0f);
                float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                dst_qs[off_in_page * 128 + g * 32 + l] = clamp_s8(__float2int_rn(val * inv_d));
                if (l == 0) dst_d[off_in_page * 4 + g] = __float2half(d);
            }
        } else if (is_swa == 1) {
            const int swa_slot = meta[t].swa_slot;
            if (swa_slot < 0) return;
            const int ring_pos = kv_pos % (33 * KV_SWA_PAGE);
            const int page_in_slot = ring_pos / KV_SWA_PAGE;
            const int off_in_page  = ring_pos % KV_SWA_PAGE;
            const size_t head_base = ((size_t)(swa_slot * 33 + page_in_slot) * n_layers_in_pool + layer_idx_in_pool) * KV_SWA_LAYER_BYTES
                                   + (size_t)hkv * KV_SWA_HEAD_BYTES;
            int8_t* k_qs = (int8_t*)(kv_pool + head_base);
            int8_t* v_qs = (int8_t*)(kv_pool + head_base + 8192);
            half*   k_d  = (half*)(kv_pool + head_base + 16384);
            half*   v_d  = (half*)(kv_pool + head_base + 16384 + 512);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            int8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            half*   dst_d  = (w == 0) ? k_d  : v_d;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float val = src_arr[g * 32 + l];
                float am = warp_reduce_max(fabsf(val));
                float d = am * (1.0f / 127.0f);
                float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                dst_qs[off_in_page * 128 + g * 32 + l] = clamp_s8(__float2int_rn(val * inv_d));
                if (l == 0) dst_d[off_in_page * 4 + g] = __float2half(d);
            }
        } else {
            const int logical_page = kv_pos / KV_GLOBAL_PAGE;
            const int off_in_page  = kv_pos % KV_GLOBAL_PAGE;
            const int phys_page = page_tbl[meta[t].page_off + logical_page];
            if (phys_page < 0) return;

            const size_t head_base = ((size_t)phys_page * n_layers_in_pool + layer_idx_in_pool) * KV_GLOBAL_LAYER_BYTES
                                   + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
            uint8_t* k_qs = kv_pool + head_base;
            uint8_t* v_qs = kv_pool + head_base + 8192;
            half2*   k_dm = (half2*)(kv_pool + head_base + 16384);
            half2*   v_dm = (half2*)(kv_pool + head_base + 16384 + 2048);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            uint8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            half2*   dst_dm = (w == 0) ? k_dm : v_dm;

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
    }
}

// ============================================================================
// 8. Ultra-Fast 2-Stage Parallel Bitonic Exact Logit Softcap + Top-64 (<0.05 ms!)
// ============================================================================
// Parallel 512-element descending bitonic sort using all 256 threads in SMEM (~2 us!).
__device__ __forceinline__ bool kv_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void bitonic_sort_512_desc(float* s_val, int* s_id, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Each of 256 threads handles one compare-swap pair (lo, hi) with hi = lo + j!
            int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int hi = lo + j;
            bool desc = ((lo & k) == 0);
            float va = s_val[lo], vb = s_val[hi];
            int   ia = s_id[lo],  ib = s_id[hi];
            bool swap = desc ? kv_better(vb, ib, va, ia) : kv_better(va, ia, vb, ib);
            if (swap) {
                s_val[lo] = vb; s_id[lo] = ib;
                s_val[hi] = va; s_id[hi] = ia;
            }
            __syncthreads();
        }
    }
}

static constexpr int TOPK_CHUNKS = 64;

__global__ void logit_topk_stage1_kernel(
    const half* __restrict__ raw_logits,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals,
    int M, int n_vocab, int k_out, float logit_scale, float softcap
) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256

    const int chunk_sz = (n_vocab + TOPK_CHUNKS - 1) / TOPK_CHUNKS;
    const int beg = chunk * chunk_sz;
    const int end = (beg + chunk_sz < n_vocab) ? (beg + chunk_sz) : n_vocab;

    const half* src = raw_logits + (size_t)row * n_vocab;
    const float inv_cap = (softcap > 0.0f) ? (logit_scale / softcap) : logit_scale;

    float b0 = -1e30f, b1 = -1e30f, b2_max = -1e30f;
    int   i0 = beg, i1 = beg;
    for (int i = beg + tid; i < end; i += 256) {
        float v = __half2float(src[i]);
        v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
        if (v > b0) { b2_max = fmaxf(b2_max, b1); b1 = b0; i1 = i0; b0 = v; i0 = i; }
        else if (v > b1) { b2_max = fmaxf(b2_max, b1); b1 = v; i1 = i; }
        else if (v > b2_max) { b2_max = v; }
    }

    __shared__ float s_val[512];
    __shared__ int   s_id[512];
    __shared__ int   s_cnt;
    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    // 99.999% exact 1-pass shortcut: if no thread's 3rd-best >= 64th largest, top-k_out is ALREADY exact!
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0;
        __syncthreads();
        for (int i = beg + tid; i < end; i += 256) {
            float v = __half2float(src[i]);
            v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
            if (v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p < 512) { s_val[p] = v; s_id[p] = i; }
            }
        }
        __syncthreads();
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    const size_t out_base = ((size_t)row * TOPK_CHUNKS + chunk) * k_out;
    if (tid < k_out) {
        tmp_ids[out_base + tid]  = s_id[tid];
        tmp_vals[out_base + tid] = s_val[tid];
    }
}

__global__ void logit_topk_stage2_kernel(
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_vals,
    int M, int k_out
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256
    const int total = TOPK_CHUNKS * k_out; // 4096
    const int32_t* ids_in  = tmp_ids  + (size_t)row * total;
    const float*   vals_in = tmp_vals + (size_t)row * total;

    float b0 = -1e30f, b1 = -1e30f, b2_max = -1e30f;
    int   i0 = 0, i1 = 0;
    for (int i = tid; i < total; i += 256) {
        float v = vals_in[i];
        int   id = ids_in[i];
        if (v > b0) { b2_max = fmaxf(b2_max, b1); b1 = b0; i1 = i0; b0 = v; i0 = id; }
        else if (v > b1) { b2_max = fmaxf(b2_max, b1); b1 = v; i1 = id; }
        else if (v > b2_max) { b2_max = v; }
    }

    __shared__ float s_val[512];
    __shared__ int   s_id[512];
    __shared__ int   s_cnt;
    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0;
        __syncthreads();
        for (int i = tid; i < total; i += 256) {
            float v = vals_in[i];
            if (v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p < 512) { s_val[p] = v; s_id[p] = ids_in[i]; }
            }
        }
        __syncthreads();
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    if (tid < k_out) {
        topk_ids[(size_t)row * k_out + tid]  = s_id[tid];
        topk_vals[(size_t)row * k_out + tid] = s_val[tid];
    }
}

// ============================================================================
// C FFI Entry Points
// ============================================================================
extern "C" void glimmer_embd_lookup_rmsnorm(
    const void* qs, const void* sm, const int32_t* tokens, const void* vis_embds, void* out,
    int M, float eps, cudaStream_t stream
) {
    embd_lookup_rmsnorm_kernel<<<M, 256, 0, stream>>>(
        (const uint8_t*)qs, (const uint32_t*)sm, tokens, (const half*)vis_embds, (half*)out, M, eps
    );
}

extern "C" void glimmer_quant_half_to_q8(
    const void* X, void* xq, float* ratios, float* scales, void* sums,
    int M, int K, int n_slabs, int gps, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dim3 grid(gx, n_slabs);
    quant_half_to_q8g256_kernel<<<grid, 256, 0, stream>>>(
        (const half*)X, (uint2*)xq, ratios, scales, (uint2*)sums, M, K, n_slabs, gps, m_pad
    );
}

extern "C" void glimmer_rmsnorm_to_q8(
    const void* X, const float* weight,
    void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, float eps, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    rmsnorm_to_q8g256_kernel<<<gx, 256, 0, stream>>>(
        (const half*)X, weight, (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad, eps
    );
}

extern "C" void glimmer_post_norm_add(
    const void* delta, const float* post_w, void* residual,
    int M, float post_eps, cudaStream_t stream
) {
    post_norm_add_kernel<<<M, 256, 0, stream>>>(
        (const half*)delta, post_w, (half*)residual, M, post_eps
    );
}

extern "C" void glimmer_post_norm_add_rmsnorm_to_q8(
    const void* delta, const float* post_w, const float* next_pre_w,
    void* residual, void* tap_dst,
    void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, float post_eps, float pre_eps, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    post_norm_add_rmsnorm_to_q8_kernel<<<gx, 256, 0, stream>>>(
        (const half*)delta, post_w, next_pre_w, (half*)residual, (half*)tap_dst,
        (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad, post_eps, pre_eps
    );
}

extern "C" void glimmer_attn_gate_to_q8(
    const void* attn_out, const void* qkvg,
    void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    attn_gate_mul_to_q8_kernel<<<gx, 256, 0, stream>>>(
        (const half*)attn_out, (const half*)qkvg, (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad
    );
}

extern "C" void glimmer_swiglu_to_q8(
    const void* gu, void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dim3 grid(gx, 3);
    swiglu_to_q8g256_kernel<<<grid, 256, 0, stream>>>(
        (const half*)gu, (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad
    );
}

extern "C" void glimmer_qk_norm_rope_kv_store(
    const void* qkvg, const float* q_norm_w, const float* k_norm_w,
    const void* meta, const int32_t* page_tbl,
    void* q_out, void* kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 grid(M, GL_N_HEAD + GL_N_HEAD_KV);
    qk_norm_rope_kv_store_kernel<<<grid, 64, 0, stream>>>(
        (const half*)qkvg, q_norm_w, k_norm_w, (const TokenMeta*)meta, page_tbl,
        (half*)q_out, (uint8_t*)kv_pool,
        M, is_swa, layer_idx_in_pool, n_layers_in_pool, rope_base, rms_eps
    );
}

// Commit trailing min(M, GL_SWA_WINDOW) tokens from contiguous SWA prefill staging buffer
// into persistent 33-page (2112-slot) SWA ring AFTER SWA prefill attention completes!
__global__ void swa_commit_stage_kernel(
    const uint8_t* __restrict__ swa_stage,
    uint8_t* __restrict__ swa_pool,
    const TokenMeta* __restrict__ meta,
    int M, int t_start, int layer_idx, int n_layers
) {
    const int t = t_start + blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (t >= M) return;
    const int swa_slot = meta[t].swa_slot;
    if (swa_slot < 0) return;

    const int sp = t / KV_SWA_PAGE;
    const int soff = t % KV_SWA_PAGE;
    const size_t sbase = (size_t)sp * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;

    const int kv_pos = meta[t].kv_pos;
    const int ring_pos = kv_pos % (33 * KV_SWA_PAGE);
    const int dp = ring_pos / KV_SWA_PAGE;
    const int doff = ring_pos % KV_SWA_PAGE;
    const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                       + (size_t)hkv * KV_SWA_HEAD_BYTES;

    swa_pool[dbase + doff * 128 + tid]        = swa_stage[sbase + soff * 128 + tid];
    swa_pool[dbase + 8192 + doff * 128 + tid] = swa_stage[sbase + 8192 + soff * 128 + tid];
    if (tid < 4) {
        ((half*)(swa_pool + dbase + 16384))[doff * 4 + tid]       = ((const half*)(swa_stage + sbase + 16384))[soff * 4 + tid];
        ((half*)(swa_pool + dbase + 16384 + 512))[doff * 4 + tid] = ((const half*)(swa_stage + sbase + 16384 + 512))[soff * 4 + tid];
    }
}

extern "C" void glimmer_swa_commit_stage(
    const void* swa_stage, void* swa_pool, const void* meta,
    int M, int layer_idx, int n_layers, cudaStream_t stream
) {
    const int n_copy = (M > GL_SWA_WINDOW) ? GL_SWA_WINDOW : M;
    const int t_start = M - n_copy;
    dim3 grid(n_copy, GL_N_HEAD_KV);
    swa_commit_stage_kernel<<<grid, 128, 0, stream>>>(
        (const uint8_t*)swa_stage, (uint8_t*)swa_pool, (const TokenMeta*)meta,
        M, t_start, layer_idx, n_layers
    );
}

extern "C" void glimmer_logit_softcap_topk(
    const void* raw_logits,
    int32_t* tmp_ids, float* tmp_vals,
    int32_t* topk_ids, float* topk_vals,
    int M, int n_vocab, int k_out, float logit_scale, float softcap, cudaStream_t stream
) {
    dim3 g1(TOPK_CHUNKS, M);
    logit_topk_stage1_kernel<<<g1, 256, 0, stream>>>(
        (const half*)raw_logits, tmp_ids, tmp_vals, M, n_vocab, k_out, logit_scale, softcap
    );
    logit_topk_stage2_kernel<<<M, 256, 0, stream>>>(
        tmp_ids, tmp_vals, topk_ids, topk_vals, M, k_out
    );
}
