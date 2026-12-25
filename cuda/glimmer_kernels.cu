#include "glimmer_common.cuh"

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
            load_half4_cs(dt + k0, d[it][0], d[it][1], d[it][2], d[it][3]);
            load_half4_cs(dt + k1, d[it][4], d[it][5], d[it][6], d[it][7]);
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
            load_half4_cs(rt + k0, r0, r1, r2, r3);
            load_half4_cs(rt + k1, r4, r5, r6, r7);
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
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0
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
    // Tap destination has stride 5 * GL_N_EMBD; only rows t >= tap_t0 are compacted into
    // rows [0, taps_rows) so the ring-cap-sized tap buffer never overflows on large chunks.
    half* td = (tap_dst && t >= tap_t0) ? (tap_dst + (size_t)(t - tap_t0) * (5 * GL_N_EMBD)) : nullptr;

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
            load_half4_cs(dt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            load_half4_cs(dt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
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
            load_half4_cs(rt + k0, r0, r1, r2, r3);
            load_half4_cs(rt + k1, r4, r5, r6, r7);
            float4 pw0 = *reinterpret_cast<const float4*>(post_w + k0);
            float4 pw1 = *reinterpret_cast<const float4*>(post_w + k1);

            half2 h01 = __floats2half2_rn(r0 + v[it][0]*inv_post*pw0.x, r1 + v[it][1]*inv_post*pw0.y);
            half2 h23 = __floats2half2_rn(r2 + v[it][2]*inv_post*pw0.z, r3 + v[it][3]*inv_post*pw0.w);
            half2 h45 = __floats2half2_rn(r4 + v[it][4]*inv_post*pw1.x, r5 + v[it][5]*inv_post*pw1.y);
            half2 h67 = __floats2half2_rn(r6 + v[it][6]*inv_post*pw1.z, r7 + v[it][7]*inv_post*pw1.w);

            uint2 u0 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            uint2 u1 = make_uint2(*reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            stg_cs_u2(rt + k0, u0);
            stg_cs_u2(rt + k1, u1);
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
        load_half4_cs(at + k0, a0, a1, a2, a3);
        load_half4_cs(at + k1, a4, a5, a6, a7);
        load_half4_cs(gt + k0, g0, g1, g2, g3);
        load_half4_cs(gt + k1, g4, g5, g6, g7);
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
            load_half4_cs(g_ptr + k0, g0, g1, g2, g3);
            load_half4_cs(g_ptr + k1, g4, g5, g6, g7);
            load_half4_cs(u_ptr + k0, u0, u1, u2, u3);
            load_half4_cs(u_ptr + k1, u4, u5, u6, u7);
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
// Fast Q path: one warp per Q head (2 half2 pairs per lane), no shared memory / barriers.
// 8 warps (8 heads) per CTA -> grid (M, 4) instead of 32 separate 64-thread CTAs per token.
__global__ void __launch_bounds__(256)
qk_norm_rope_q_fast_kernel(
    const half* __restrict__ qkvg,
    const float* __restrict__ q_norm_w,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ q_out,
    int M, int is_swa, float rope_base, float rms_eps, const float2* __restrict__ rope_tab
) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= M) return;
    // Each warp owns 4 consecutive Q heads; norm weights & per-token RoPE are loaded once.
    const float4 w = reinterpret_cast<const float4*>(q_norm_w)[lane];
    float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
    if (is_swa) {
        if (rope_tab) {
            const float4 sc = reinterpret_cast<const float4*>(rope_tab + (size_t)t * 64)[lane];
            s0 = sc.x; c0 = sc.y; s1 = sc.z; c1 = sc.w;
        } else {
            const int pos = meta[t].pos;
            glimmer_rope_sincos(pos, 2 * lane, rope_base, s0, c0);
            glimmer_rope_sincos(pos, 2 * lane + 1, rope_base, s1, c1);
        }
    }
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        const int head = warp * 4 + hh;
        const half* row = qkvg + (size_t)t * GL_QKVG_DIM + (size_t)head * GL_HEAD_DIM;
        const uint2 raw = reinterpret_cast<const uint2*>(row)[lane];
        const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = warp_reduce_sum(ss);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
        x0 = x0 * inv * w.x;
        x1 = x1 * inv * w.y;
        x2 = x2 * inv * w.z;
        x3 = x3 * inv * w.w;

        if (is_swa) {
            const float rx0 = x0 * c0 - x1 * s0;
            const float rx1 = x0 * s0 + x1 * c0;
            const float rx2 = x2 * c1 - x3 * s1;
            const float rx3 = x2 * s1 + x3 * c1;
            x0 = rx0; x1 = rx1; x2 = rx2; x3 = rx3;
        }
        const half2 h01 = __floats2half2_rn(x0, x1);
        const half2 h23 = __floats2half2_rn(x2, x3);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(q_out + ((size_t)t * GL_N_HEAD + head) * GL_HEAD_DIM)[lane] = out;
    }
}

__global__ void qk_norm_rope_kv_store_kernel(
    const half* __restrict__ qkvg,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const TokenMeta* __restrict__ meta,
    const int32_t* __restrict__ page_tbl,
    half* __restrict__ q_out,
    uint8_t* __restrict__ kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, const float2* __restrict__ rope_tab,
    int item_off
) {
    const int t = blockIdx.x;
    const int item = blockIdx.y + item_off;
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
            if (rope_tab) {
                const float2 sc = rope_tab[(size_t)t * 64 + tid];
                s = sc.x; c = sc.y;
            } else {
                glimmer_rope_sincos(pos, tid, rope_base, s, c);
            }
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
            if (rope_tab) {
                const float2 sc = rope_tab[(size_t)t * 64 + tid];
                s = sc.x; c = sc.y;
            } else {
                glimmer_rope_sincos(pos, tid, rope_base, s, c);
            }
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

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t make_kv_key(float v, int id) {
    return ((uint64_t)float_to_ordered_u32(v) << 32) | (uint64_t)((uint32_t)(~id));
}

__device__ __forceinline__ double warp_reduce_max_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_xor_sync(0xffffffffu, v, off);
        v = fmax(v, o);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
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

template <bool DO_LSE>
__global__ void logit_topk_stage1_kernel(
    const half* __restrict__ raw_logits,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals,
    float* __restrict__ lse_tmp_max,
    float* __restrict__ lse_tmp_sum,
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
    [[maybe_unused]] double t_max = -1e30, t_sum = 0.0;
    int   i0 = 0x7fffffff, i1 = 0x7fffffff;
    for (int i = beg + tid; i < end; i += 256) {
        float v = __half2float(src[i]);
        v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
        if (!isfinite(v)) continue;
        if constexpr (DO_LSE) {
            const double dv = (double)v;
            if (dv > t_max) {
                t_sum = (t_max > -1e20) ? (t_sum * exp(t_max - dv) + 1.0) : 1.0;
                t_max = dv;
            } else {
                t_sum += exp(dv - t_max);
            }
        }
        if (kv_better(v, i, b0, i0)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = b0; i1 = i0; b0 = v; i0 = i;
        } else if (kv_better(v, i, b1, i1)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = v; i1 = i;
        } else if (v > b2_max) {
            b2_max = v;
        }
    }

    __shared__ float  s_val[512];
    __shared__ int    s_id[512];
    __shared__ int    s_cnt;
    [[maybe_unused]] __shared__ double s_lse_w[8];
    [[maybe_unused]] __shared__ float  s_chunk_max_f;
    __shared__ int    s_red_i[8];
    __shared__ int    s_tot_ge;

    if constexpr (DO_LSE) {
        double wmax = warp_reduce_max_f64(t_max);
        if ((tid & 31) == 0) s_lse_w[tid >> 5] = wmax;
        __syncthreads();
        if (tid < 32) {
            double m = (tid < 8) ? s_lse_w[tid] : -1e30;
            m = warp_reduce_max_f64(m);
            if (tid == 0) s_chunk_max_f = (m > -1e20) ? (float)m : -1e30f;
        }
        __syncthreads();
        const float cmax_f = s_chunk_max_f;
        const double cmax = (double)cmax_f;
        double adj = (t_max > -1e20 && cmax_f > -1e20f) ? (t_sum * exp(t_max - cmax)) : 0.0;
        double wsum = warp_reduce_sum_f64(adj);
        if ((tid & 31) == 0) s_lse_w[tid >> 5] = wsum;
        __syncthreads();
        if (tid < 32) {
            double s = (tid < 8) ? s_lse_w[tid] : 0.0;
            s = warp_reduce_sum_f64(s);
            if (tid == 0) {
                const size_t lidx = (size_t)row * TOPK_CHUNKS + chunk;
                lse_tmp_max[lidx] = cmax_f;
                lse_tmp_sum[lidx] = (float)s;
            }
        }
        __syncthreads();
    }

    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    const float row_v_max = s_val[0];
    // 99.999% exact 1-pass shortcut: if no thread's 3rd-best >= 64th largest, top-k_out is ALREADY exact!
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
        __syncthreads();
        for (int i = beg + tid; i < end; i += 256) {
            float v = __half2float(src[i]);
            v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
            if (isfinite(v) && v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p >= 512) continue; // overflow detected via s_cnt; exact key selection below
                s_val[p] = v; s_id[p] = i;
            }
        }
        __syncthreads();
        if (s_cnt > 512) {
            // P0-3: Exact deterministic order-statistic threshold selection when >512 candidates >= thresh!
            const int chunk_avail = (end > beg) ? (end - beg) : 0;
            const int target_k = (k_out < chunk_avail) ? k_out : chunk_avail;
            uint64_t lo = (uint64_t)float_to_ordered_u32(thresh) << 32;
            uint64_t hi = ((uint64_t)float_to_ordered_u32(row_v_max) << 32) | 0xFFFFFFFFULL;
            while (lo < hi) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
                int lge = 0;
                for (int i = beg + tid; i < end; i += 256) {
                    float v = __half2float(src[i]);
                    v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
                    if (isfinite(v) && make_kv_key(v, i) >= mid) {
                        lge++;
                    }
                }
                int wge = warp_reduce_sum_i32(lge);
                if ((tid & 31) == 0) s_red_i[tid >> 5] = wge;
                __syncthreads();
                if (tid < 32) {
                    int tot = (tid < 8) ? s_red_i[tid] : 0;
                    tot = warp_reduce_sum_i32(tot);
                    if (tid == 0) s_tot_ge = tot;
                }
                __syncthreads();
                if (s_tot_ge >= target_k) lo = mid;
                else                      hi = mid - 1ULL;
            }
            const uint64_t k_cut = lo;
            if (tid == 0) s_cnt = 0;
            s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
            s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
            __syncthreads();
            for (int i = beg + tid; i < end; i += 256) {
                float v = __half2float(src[i]);
                v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
                if (isfinite(v) && make_kv_key(v, i) >= k_cut) {
                    int p = atomicAdd(&s_cnt, 1);
                    if (p >= 512) __trap(); // exact k_cut guarantees <= k_out <= 64 entries
                    s_val[p] = v; s_id[p] = i;
                }
            }
            __syncthreads();
        }
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    const size_t out_base = ((size_t)row * TOPK_CHUNKS + chunk) * k_out;
    if (tid < k_out) {
        tmp_ids[out_base + tid]  = s_id[tid];
        tmp_vals[out_base + tid] = s_val[tid];
    }
}

template <bool DO_LSE>
__global__ void logit_topk_stage2_kernel(
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    const float* __restrict__ lse_tmp_max,
    const float* __restrict__ lse_tmp_sum,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_vals,
    float* __restrict__ row_lse,
    int M, int k_out
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256
    const int total = TOPK_CHUNKS * k_out; // 4096
    const int32_t* ids_in  = tmp_ids  + (size_t)row * total;
    const float*   vals_in = tmp_vals + (size_t)row * total;

    float b0 = -1e30f, b1 = -1e30f, b2_max = -1e30f;
    int   i0 = 0x7fffffff, i1 = 0x7fffffff;
    for (int i = tid; i < total; i += 256) {
        float v = vals_in[i];
        int   id = ids_in[i];
        if (!isfinite(v) || v <= -1e29f || id < 0 || id == 0x7fffffff) continue;
        if (kv_better(v, id, b0, i0)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = b0; i1 = i0; b0 = v; i0 = id;
        } else if (kv_better(v, id, b1, i1)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = v; i1 = id;
        } else if (v > b2_max) {
            b2_max = v;
        }
    }

    __shared__ float  s_val[512];
    __shared__ int    s_id[512];
    __shared__ int    s_cnt;
    [[maybe_unused]] __shared__ double s_lse_w[2];
    [[maybe_unused]] __shared__ double s_row_max;
    __shared__ int    s_red_i[8];
    __shared__ int    s_tot_ge;

    if constexpr (DO_LSE) {
        double cmax = -1e30, csum = 0.0;
        if (tid < TOPK_CHUNKS) {
            const size_t lidx = (size_t)row * TOPK_CHUNKS + tid;
            float cm = lse_tmp_max[lidx];
            float cs = lse_tmp_sum[lidx];
            if (isfinite(cm) && isfinite(cs) && cm > -1e20f) {
                cmax = (double)cm;
                csum = (double)cs;
            }
        }
        double wmax = warp_reduce_max_f64(cmax);
        if (tid == 0) s_lse_w[0] = wmax;
        if (tid == 32) s_lse_w[1] = wmax;
        __syncthreads();
        if (tid == 0) s_row_max = fmax(s_lse_w[0], s_lse_w[1]);
        __syncthreads();
        const double rmax = s_row_max;
        double adj = (tid < TOPK_CHUNKS && cmax > -1e20 && rmax > -1e20) ? (csum * exp(cmax - rmax)) : 0.0;
        double wsum = warp_reduce_sum_f64(adj);
        if (tid == 0) s_lse_w[0] = wsum;
        if (tid == 32) s_lse_w[1] = wsum;
        __syncthreads();
        if (tid == 0) {
            double tot = s_lse_w[0] + s_lse_w[1];
            row_lse[row] = (tot > 0.0) ? (float)(rmax + log(tot)) : -1e30f;
        }
        __syncthreads();
    }

    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    const float row_v_max = s_val[0];
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
        __syncthreads();
        for (int i = tid; i < total; i += 256) {
            float v = vals_in[i];
            int id = ids_in[i];
            if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p >= 512) continue; // overflow detected via s_cnt; exact key selection below
                s_val[p] = v; s_id[p] = id;
            }
        }
        __syncthreads();
        if (s_cnt > 512) {
            int lvalid = 0;
            for (int i = tid; i < total; i += 256) {
                float v = vals_in[i];
                int id = ids_in[i];
                if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff) lvalid++;
            }
            int wvalid = warp_reduce_sum_i32(lvalid);
            if ((tid & 31) == 0) s_red_i[tid >> 5] = wvalid;
            __syncthreads();
            if (tid < 32) {
                int tot = (tid < 8) ? s_red_i[tid] : 0;
                tot = warp_reduce_sum_i32(tot);
                if (tid == 0) s_tot_ge = tot;
            }
            __syncthreads();
            const int target_k = (k_out < s_tot_ge) ? k_out : s_tot_ge;
            uint64_t lo = (uint64_t)float_to_ordered_u32(thresh) << 32;
            uint64_t hi = ((uint64_t)float_to_ordered_u32(row_v_max) << 32) | 0xFFFFFFFFULL;
            while (lo < hi) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
                int lge = 0;
                for (int i = tid; i < total; i += 256) {
                    float v = vals_in[i];
                    int id = ids_in[i];
                    if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && make_kv_key(v, id) >= mid) {
                        lge++;
                    }
                }
                int wge = warp_reduce_sum_i32(lge);
                if ((tid & 31) == 0) s_red_i[tid >> 5] = wge;
                __syncthreads();
                if (tid < 32) {
                    int tot = (tid < 8) ? s_red_i[tid] : 0;
                    tot = warp_reduce_sum_i32(tot);
                    if (tid == 0) s_tot_ge = tot;
                }
                __syncthreads();
                if (s_tot_ge >= target_k) lo = mid;
                else                      hi = mid - 1ULL;
            }
            const uint64_t k_cut = lo;
            if (tid == 0) s_cnt = 0;
            s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
            s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
            __syncthreads();
            for (int i = tid; i < total; i += 256) {
                float v = vals_in[i];
                int id = ids_in[i];
                if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && make_kv_key(v, id) >= k_cut) {
                    int p = atomicAdd(&s_cnt, 1);
                    if (p >= 512) __trap(); // exact k_cut guarantees <= k_out <= 64 entries
                    s_val[p] = v; s_id[p] = id;
                }
            }
            __syncthreads();
        }
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    if (tid < k_out) {
        const int   out_id  = (s_id[tid] == 0x7fffffff) ? -1 : s_id[tid];
        const float out_val = (out_id < 0) ? -1e30f : s_val[tid];
        topk_ids[(size_t)row * k_out + tid]  = out_id;
        topk_vals[(size_t)row * k_out + tid] = out_val;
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
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    post_norm_add_rmsnorm_to_q8_kernel<<<gx, 256, 0, stream>>>(
        (const half*)delta, post_w, next_pre_w, (half*)residual, (half*)tap_dst,
        (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad, post_eps, pre_eps, tap_t0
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

// ============================================================================
// QE Format Quantizers (single per-token sx, exact int32 xs[g][t])
// ============================================================================
__global__ void quant_half_to_qe_kernel(
    const half* __restrict__ X,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int K, int m_pad
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    const int n_groups = K >> 8;

    if (t >= M) {
        zero_tail_token_qe(t, n_groups, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* xt = X + (size_t)t * K;
    __shared__ float s_max[8];
    __shared__ float s_inv;

    if (n_groups <= 32) {
        float v[4][8];
        float am = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = warp + it * 8;
            if (g < n_groups) {
                const int k0 = g * 256 + kc * 32 + c * 4;
                const int k1 = k0 + 16;
                load_half4(xt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
                load_half4(xt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[it][i]));
            }
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_max[warp] = am;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < 8) ? s_max[tid] : 0.0f;
            m = warp_reduce_max(m);
            if (tid == 0) {
                sx[t] = m * (1.0f / 127.0f);
                s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
            }
        }
        __syncthreads();
        const float inv = s_inv;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = warp + it * 8;
            if (g < n_groups) {
                warp_quant_store_group_qe(v[it], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
            }
        }
    } else {
        float am = 0.0f;
        for (int g = warp; g < n_groups; g += 8) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float v[8];
            load_half4(xt + k0, v[0], v[1], v[2], v[3]);
            load_half4(xt + k1, v[4], v[5], v[6], v[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
        }
        am = warp_reduce_max(am);
        if (lane == 0) s_max[warp] = am;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < 8) ? s_max[tid] : 0.0f;
            m = warp_reduce_max(m);
            if (tid == 0) {
                sx[t] = m * (1.0f / 127.0f);
                s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
            }
        }
        __syncthreads();
        const float inv = s_inv;
        for (int g = warp; g < n_groups; g += 8) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float v[8];
            load_half4(xt + k0, v[0], v[1], v[2], v[3]);
            load_half4(xt + k1, v[4], v[5], v[6], v[7]);
            warp_quant_store_group_qe(v, inv, g, t, M, total_nt, m_pad, lane, xq, xs);
        }
    }
}

__global__ void rmsnorm_to_qe_kernel(
    const half* __restrict__ X,
    const half* __restrict__ weight_f16,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* xt = X + (size_t)t * GL_N_EMBD;
    __shared__ float s_sum[8];
    __shared__ float s_inv;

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
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_inv = rsqrtf(tot / (float)GL_N_EMBD + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv;

    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float w0, w1, w2, w3, w4, w5, w6, w7;
            load_half4(weight_f16 + k0, w0, w1, w2, w3);
            load_half4(weight_f16 + k1, w4, w5, w6, w7);
            v[it][0] *= inv_rms * w0; v[it][1] *= inv_rms * w1;
            v[it][2] *= inv_rms * w2; v[it][3] *= inv_rms * w3;
            v[it][4] *= inv_rms * w4; v[it][5] *= inv_rms * w5;
            v[it][6] *= inv_rms * w6; v[it][7] *= inv_rms * w7;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[it][i]));
        }
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_sum[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_sum[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            warp_quant_store_group_qe(v[it], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
        }
    }
}

__global__ void post_norm_add_rmsnorm_to_qe_kernel(
    const half* __restrict__ delta,
    const half* __restrict__ post_w_f16,
    const half* __restrict__ next_pre_w_f16,
    half* __restrict__ residual,
    half* __restrict__ tap_dst,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* dt = delta + (size_t)t * GL_N_EMBD;
    half* rt = residual + (size_t)t * GL_N_EMBD;
    half* td = (tap_dst && t >= tap_t0) ? (tap_dst + (size_t)(t - tap_t0) * (5 * GL_N_EMBD)) : nullptr;

    __shared__ float s_sum[8];
    __shared__ float s_inv;

    float v[4][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            load_half4_cs(dt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            load_half4_cs(dt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ss = fmaf(v[it][i], v[it][i], ss);
        }
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_inv = rsqrtf(tot / (float)GL_N_EMBD + post_eps);
    }
    __syncthreads();
    const float inv_post = s_inv;

    float ss2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float r0, r1, r2, r3, r4, r5, r6, r7;
            float pw0, pw1, pw2, pw3, pw4, pw5, pw6, pw7;
            load_half4_cs(rt + k0, r0, r1, r2, r3);
            load_half4_cs(rt + k1, r4, r5, r6, r7);
            load_half4(post_w_f16 + k0, pw0, pw1, pw2, pw3);
            load_half4(post_w_f16 + k1, pw4, pw5, pw6, pw7);

            half2 h01 = __floats2half2_rn(r0 + v[it][0] * inv_post * pw0, r1 + v[it][1] * inv_post * pw1);
            half2 h23 = __floats2half2_rn(r2 + v[it][2] * inv_post * pw2, r3 + v[it][3] * inv_post * pw3);
            half2 h45 = __floats2half2_rn(r4 + v[it][4] * inv_post * pw4, r5 + v[it][5] * inv_post * pw5);
            half2 h67 = __floats2half2_rn(r6 + v[it][6] * inv_post * pw6, r7 + v[it][7] * inv_post * pw7);

            uint2 u0 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            uint2 u1 = make_uint2(*reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            stg_cs_u2(rt + k0, u0);
            stg_cs_u2(rt + k1, u1);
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
        if (tid == 0) s_inv = rsqrtf(tot / (float)GL_N_EMBD + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_inv;

    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7;
            load_half4(next_pre_w_f16 + k0, nw0, nw1, nw2, nw3);
            load_half4(next_pre_w_f16 + k1, nw4, nw5, nw6, nw7);
            v[it][0] *= inv_pre * nw0; v[it][1] *= inv_pre * nw1;
            v[it][2] *= inv_pre * nw2; v[it][3] *= inv_pre * nw3;
            v[it][4] *= inv_pre * nw4; v[it][5] *= inv_pre * nw5;
            v[it][6] *= inv_pre * nw6; v[it][7] *= inv_pre * nw7;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[it][i]));
        }
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_sum[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_sum[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            warp_quant_store_group_qe(v[it], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
        }
    }
}

__global__ void attn_gate_mul_to_qe_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* at = attn_out + (size_t)t * GL_Q_DIM;
    const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + 4608;

    __shared__ float s_max[8];
    __shared__ float s_inv;

    float v[2][8];
    float am = 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        load_half4_cs(at + k0, a0, a1, a2, a3);
        load_half4_cs(at + k1, a4, a5, a6, a7);
        load_half4_cs(gt + k0, g0, g1, g2, g3);
        load_half4_cs(gt + k1, g4, g5, g6, g7);
        v[idx][0] = a0 / (1.0f + __expf(-g0));
        v[idx][1] = a1 / (1.0f + __expf(-g1));
        v[idx][2] = a2 / (1.0f + __expf(-g2));
        v[idx][3] = a3 / (1.0f + __expf(-g3));
        v[idx][4] = a4 / (1.0f + __expf(-g4));
        v[idx][5] = a5 / (1.0f + __expf(-g5));
        v[idx][6] = a6 / (1.0f + __expf(-g6));
        v[idx][7] = a7 / (1.0f + __expf(-g7));
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[idx][i]));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        warp_quant_store_group_qe(v[idx], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
    }
}

__global__ void swiglu_to_qe_kernel(
    const half* __restrict__ gu,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 78;

    if (t >= M) {
        if (tid < 256) zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    extern __shared__ half s_swiglu[];
    __shared__ float s_max[16];
    __shared__ float s_inv;

    const half* g_ptr = gu + (size_t)t * GL_GU_DIM;
    const half* u_ptr = g_ptr + GL_N_FF;

    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        load_half4_cs(g_ptr + k0, g0, g1, g2, g3);
        load_half4_cs(g_ptr + k1, g4, g5, g6, g7);
        load_half4_cs(u_ptr + k0, u0, u1, u2, u3);
        load_half4_cs(u_ptr + k1, u4, u5, u6, u7);
        float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
        float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
        float y2 = (g2 / (1.0f + __expf(-g2))) * u2;
        float y3 = (g3 / (1.0f + __expf(-g3))) * u3;
        float y4 = (g4 / (1.0f + __expf(-g4))) * u4;
        float y5 = (g5 / (1.0f + __expf(-g5))) * u5;
        float y6 = (g6 / (1.0f + __expf(-g6))) * u6;
        float y7 = (g7 / (1.0f + __expf(-g7))) * u7;
        store_half4(s_swiglu + k0, y0, y1, y2, y3);
        store_half4(s_swiglu + k1, y4, y5, y6, y7);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 16) ? s_max[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float v[8];
        load_half4(s_swiglu + k0, v[0], v[1], v[2], v[3]);
        load_half4(s_swiglu + k1, v[4], v[5], v[6], v[7]);
        warp_quant_store_group_qe(v, inv, g, t, M, total_nt, m_pad, lane, xq, xs);
    }
}

__global__ void gated_to_qe_kernel(
    const half* __restrict__ gated,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 78;

    if (t >= M) {
        if (tid < 256) zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    extern __shared__ half s_gated[];
    __shared__ float s_max[16];
    __shared__ float s_inv;

    const half* g_ptr = gated + (size_t)t * GL_N_FF;
    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float y0, y1, y2, y3, y4, y5, y6, y7;
        load_half4_cs(g_ptr + k0, y0, y1, y2, y3);
        load_half4_cs(g_ptr + k1, y4, y5, y6, y7);
        store_half4(s_gated + k0, y0, y1, y2, y3);
        store_half4(s_gated + k1, y4, y5, y6, y7);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 16) ? s_max[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float v[8];
        load_half4(s_gated + k0, v[0], v[1], v[2], v[3]);
        load_half4(s_gated + k1, v[4], v[5], v[6], v[7]);
        warp_quant_store_group_qe(v, inv, g, t, M, total_nt, m_pad, lane, xq, xs);
    }
}

extern "C" void glimmer_swiglu_gated_to_qe(
    const void* gated, void* xq, void* xs, float* sx,
    int M, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    const size_t smem = (size_t)GL_N_FF * sizeof(half);
    gated_to_qe_kernel<<<gx, 512, smem, stream>>>(
        (const half*)gated, (uint2*)xq, (float*)xs, sx, M, m_pad
    );
}

extern "C" void glimmer_quant_half_to_qe(
    const void* x, void* xq, void* xs, float* sx,
    int M, int K, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    quant_half_to_qe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)x, (uint2*)xq, (float*)xs, sx, M, K, m_pad
    );
}

extern "C" void glimmer_rmsnorm_to_qe(
    const void* x, const void* weight_f16, void* xq, void* xs, float* sx,
    int M, int m_pad, float eps, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    rmsnorm_to_qe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)x, (const half*)weight_f16, (uint2*)xq, (float*)xs, sx, M, m_pad, eps
    );
}

extern "C" void glimmer_post_norm_add_rmsnorm_to_qe(
    const void* delta, const void* post_w_f16, const void* next_pre_w_f16,
    void* residual, void* tap_dst,
    void* xq, void* xs, float* sx,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    post_norm_add_rmsnorm_to_qe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)delta, (const half*)post_w_f16, (const half*)next_pre_w_f16,
        (half*)residual, (half*)tap_dst, (uint2*)xq, (float*)xs, sx,
        M, m_pad, post_eps, pre_eps, tap_t0
    );
}

extern "C" void glimmer_attn_gate_to_qe(
    const void* attn_out, const void* qkvg,
    void* xq, void* xs, float* sx,
    int M, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    attn_gate_mul_to_qe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)attn_out, (const half*)qkvg, (uint2*)xq, (float*)xs, sx, M, m_pad
    );
}

extern "C" void glimmer_swiglu_to_qe(
    const void* gu, void* xq, void* xs, float* sx,
    int M, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    const size_t smem = (size_t)GL_N_FF * sizeof(half);
    swiglu_to_qe_kernel<<<gx, 512, smem, stream>>>(
        (const half*)gu, (uint2*)xq, (float*)xs, sx, M, m_pad
    );
}

extern "C" void glimmer_qk_norm_rope_kv_store(
    const void* qkvg, const float* q_norm_w, const float* k_norm_w,
    const void* meta, const int32_t* page_tbl,
    void* q_out, void* kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 qgrid(M);
    qk_norm_rope_q_fast_kernel<<<qgrid, 256, 0, stream>>>(
        (const half*)qkvg, q_norm_w, (const TokenMeta*)meta, (half*)q_out,
        M, is_swa, rope_base, rms_eps, nullptr
    );
    dim3 grid(M, GL_N_HEAD_KV);
    qk_norm_rope_kv_store_kernel<<<grid, 64, 0, stream>>>(
        (const half*)qkvg, q_norm_w, k_norm_w, (const TokenMeta*)meta, page_tbl,
        (half*)q_out, (uint8_t*)kv_pool,
        M, is_swa, layer_idx_in_pool, n_layers_in_pool, rope_base, rms_eps, nullptr, GL_N_HEAD
    );
}

extern "C" void glimmer_qk_norm_rope_kv_store_tab(
    const void* qkvg, const float* q_norm_w, const float* k_norm_w,
    const void* meta, const int32_t* page_tbl, void* q_out, void* kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, const void* rope_tab, cudaStream_t stream
) {
    dim3 qgrid(M);
    qk_norm_rope_q_fast_kernel<<<qgrid, 256, 0, stream>>>(
        (const half*)qkvg, q_norm_w, (const TokenMeta*)meta, (half*)q_out,
        M, is_swa, rope_base, rms_eps, (const float2*)rope_tab
    );
    dim3 grid(M, GL_N_HEAD_KV);
    qk_norm_rope_kv_store_kernel<<<grid, 64, 0, stream>>>(
        (const half*)qkvg, q_norm_w, k_norm_w, (const TokenMeta*)meta, page_tbl,
        (half*)q_out, (uint8_t*)kv_pool,
        M, is_swa, layer_idx_in_pool, n_layers_in_pool, rope_base, rms_eps, (const float2*)rope_tab, GL_N_HEAD
    );
}

__global__ void precompute_rope_kernel(
    const TokenMeta* __restrict__ meta,
    float2* __restrict__ rope_tab,
    int M, float rope_base
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 64) return;
    const int t = idx >> 6;
    const int pair = idx & 63;
    float s, c;
    glimmer_rope_sincos(meta[t].pos, pair, rope_base, s, c);
    rope_tab[idx] = make_float2(s, c);
}

extern "C" void glimmer_precompute_rope(
    const void* meta, void* rope_tab, int M, float rope_base, cudaStream_t stream
) {
    const int total = M * 64;
    const int grid = (total + 255) / 256;
    precompute_rope_kernel<<<grid, 256, 0, stream>>>(
        (const TokenMeta*)meta, (float2*)rope_tab, M, rope_base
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
    float* lse_tmp_max, float* lse_tmp_sum,
    int32_t* topk_ids, float* topk_vals, float* row_lse,
    int M, int n_vocab, int k_out, float logit_scale, float softcap, cudaStream_t stream
) {
    dim3 g1(TOPK_CHUNKS, M);
    if (lse_tmp_max && lse_tmp_sum && row_lse) {
        logit_topk_stage1_kernel<true><<<g1, 256, 0, stream>>>(
            (const half*)raw_logits, tmp_ids, tmp_vals, lse_tmp_max, lse_tmp_sum, M, n_vocab, k_out, logit_scale, softcap
        );
        logit_topk_stage2_kernel<true><<<M, 256, 0, stream>>>(
            tmp_ids, tmp_vals, lse_tmp_max, lse_tmp_sum, topk_ids, topk_vals, row_lse, M, k_out
        );
    } else {
        logit_topk_stage1_kernel<false><<<g1, 256, 0, stream>>>(
            (const half*)raw_logits, tmp_ids, tmp_vals, nullptr, nullptr, M, n_vocab, k_out, logit_scale, softcap
        );
        logit_topk_stage2_kernel<false><<<M, 256, 0, stream>>>(
            tmp_ids, tmp_vals, nullptr, nullptr, topk_ids, topk_vals, nullptr, M, k_out
        );
    }
}

// ============================================================================
// 10. Runtime LoRA Epilogue Kernels (F16 low-rank y += scale * B(Ax), graph-safe)
// ============================================================================
__global__ void lora_rmsnorm_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int M, int cols, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)t * cols;
    half* dst = out + (size_t)t * cols;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < cols; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid * 2; i < cols; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

__global__ void lora_attn_gate_f16_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ qkvg,
    half* __restrict__ out,
    int M
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* a_src = attn_out + (size_t)t * GL_Q_DIM;
    const half* g_src = qkvg + (size_t)t * GL_QKVG_DIM + 4608;
    half* dst = out + (size_t)t * GL_Q_DIM;

    for (int i = tid * 2; i < GL_Q_DIM; i += 512) {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(a_src + i));
        float2 g = __half22float2(*reinterpret_cast<const half2*>(g_src + i));
        float s0 = 1.0f / (1.0f + __expf(-g.x));
        float s1 = 1.0f / (1.0f + __expf(-g.y));
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(a.x * s0, a.y * s1);
    }
}

__global__ void lora_swiglu_f16_kernel(
    const half* __restrict__ gu,
    half* __restrict__ out,
    int M, int n_ff
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* g_src = gu + (size_t)t * (2 * n_ff);
    const half* u_src = g_src + n_ff;
    half* dst = out + (size_t)t * n_ff;

    for (int i = tid * 2; i < n_ff; i += 512) {
        float2 g = __half22float2(*reinterpret_cast<const half2*>(g_src + i));
        float2 u = __half22float2(*reinterpret_cast<const half2*>(u_src + i));
        float v0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
        float v1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v0, v1);
    }
}

template <int TM>
__global__ void lora_a_proj_kernel(
    const half* __restrict__ A, // [R, K]
    const half* __restrict__ X, // [M, K]
    float* __restrict__ H,      // [M, R]
    int M, int R, int K
) {
    const int r = blockIdx.x;
    const int t_base = blockIdx.y * TM;
    if (r >= R || t_base >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const half* a_row = A + (size_t)r * K;
    float acc[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

    for (int k = tid * 4; k < K; k += 256 * 4) {
        float a0, a1, a2, a3;
        load_half4(a_row + k, a0, a1, a2, a3);
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const int t = t_base + tm;
            if (t < M) {
                float x0, x1, x2, x3;
                load_half4(X + (size_t)t * K + k, x0, x1, x2, x3);
                acc[tm] = fmaf(a0, x0, fmaf(a1, x1, fmaf(a2, x2, fmaf(a3, x3, acc[tm]))));
            }
        }
    }

    __shared__ float s_sum[TM][8];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        float w = warp_reduce_sum(acc[tm]);
        if (lane == 0) s_sum[tm][warp] = w;
    }
    __syncthreads();

    if (tid < TM * 32) {
        const int tm = tid >> 5;
        const int l = tid & 31;
        float v = (l < 8) ? s_sum[tm][l] : 0.0f;
        v = warp_reduce_sum(v);
        if (l == 0 && (t_base + tm) < M) {
            H[(size_t)(t_base + tm) * R + r] = v;
        }
    }
}

__global__ void lora_b_add_kernel(
    const half* __restrict__ B, // [N_slice, R]
    const float* __restrict__ H,// [M, R]
    half* __restrict__ Y,       // [M, Y_stride]
    int M, int N_slice, int R, int Y_stride, int out_offset, float eff_scale
) {
    const int n = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= M) return;

    __shared__ float s_H[256];
    const float* h_row = H + (size_t)t * R;
    for (int i = threadIdx.x; i < R && i < 256; i += 128) {
        s_H[i] = h_row[i];
    }
    __syncthreads();

    if (n >= N_slice) return;
    const half* b_row = B + (size_t)n * R;
    float dot = 0.0f;
    if (R <= 256) {
        int i = 0;
        for (; i + 1 < R; i += 2) {
            float2 b2 = __half22float2(*reinterpret_cast<const half2*>(b_row + i));
            dot = fmaf(b2.x, s_H[i], fmaf(b2.y, s_H[i + 1], dot));
        }
        if (i < R) {
            dot = fmaf(__half2float(b_row[i]), s_H[i], dot);
        }
    } else {
        for (int i = 0; i < R; ++i) {
            dot = fmaf(__half2float(b_row[i]), h_row[i], dot);
        }
    }
    half* y_ptr = Y + (size_t)t * Y_stride + out_offset + n;
    *y_ptr = __float2half(__half2float(*y_ptr) + eff_scale * dot);
}

extern "C" void glimmer_rmsnorm_f16(
    const void* x, const float* weight, void* out,
    int m, int cols, float eps, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_rmsnorm_f16_kernel<<<m, 256, 0, stream>>>((const half*)x, weight, (half*)out, m, cols, eps);
}

extern "C" void glimmer_attn_gate_f16(
    const void* attn_out, const void* qkvg, void* out, int m, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_attn_gate_f16_kernel<<<m, 256, 0, stream>>>((const half*)attn_out, (const half*)qkvg, (half*)out, m);
}

extern "C" void glimmer_swiglu_f16(
    const void* gu, void* out, int m, int n_ff, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_swiglu_f16_kernel<<<m, 256, 0, stream>>>((const half*)gu, (half*)out, m, n_ff);
}

extern "C" void glimmer_lora_a_proj(
    const void* a_f16, const void* x_f16, float* h_f32,
    int m, int rank, int k, cudaStream_t stream
) {
    if (m <= 0 || rank <= 0) return;
    if (m >= 4) {
        dim3 grid(rank, (m + 3) / 4);
        lora_a_proj_kernel<4><<<grid, 256, 0, stream>>>((const half*)a_f16, (const half*)x_f16, h_f32, m, rank, k);
    } else {
        dim3 grid(rank, m);
        lora_a_proj_kernel<1><<<grid, 256, 0, stream>>>((const half*)a_f16, (const half*)x_f16, h_f32, m, rank, k);
    }
}

extern "C" void glimmer_lora_b_add(
    const void* b_f16, const float* h_f32, void* y_f16,
    int m, int n_slice, int rank, int y_stride, int out_offset, float eff_scale, cudaStream_t stream
) {
    if (m <= 0 || n_slice <= 0 || rank <= 0) return;
    dim3 grid((n_slice + 127) / 128, m);
    lora_b_add_kernel<<<grid, 128, 0, stream>>>(
        (const half*)b_f16, h_f32, (half*)y_f16, m, n_slice, rank, y_stride, out_offset, eff_scale
    );
}
