#include "glimmer_common.cuh"

// Embedding lookup, quant and RMSNorm kernels (Q8G256 and QE), with
// their extern "C" entry points (moved verbatim from cuda/glimmer_kernels.cu).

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

__global__ void quant_half_to_q4kqe_kernel(
    const half* __restrict__ X,
    uint2* __restrict__ xq,
    int16_t* __restrict__ xs32,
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
        zero_tail_token_q4kqe(t, n_groups, total_nt, m_pad, M, xq, xs32, sx);
        return;
    }

    const half* xt = X + (size_t)t * K;
    __shared__ float s_max[8];
    __shared__ float s_inv;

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
        warp_quant_store_group_q4kqe(v, inv, g, t, M, total_nt, m_pad, lane, xq, xs32);
    }
}

// WRITE_LORA_X (Slice 2.2b): when true, also store the normalized F16
// values to lora_x_out [M, GL_N_EMBD] (tight row stride) from registers,
// right before QE quantization, so LoRA A-projections read the same values
// without a redundant rmsnorm_f16 pass. When false (lora_x_out == nullptr,
// Profile 1) the `if constexpr` block is compiled out entirely: bit-identical
// kernel, no extra instructions or registers.
template <bool WRITE_LORA_X>
__global__ void rmsnorm_to_qe_kernel(
    const half* __restrict__ X,
    const half* __restrict__ weight_f16,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, float eps,
    half* __restrict__ lora_x_out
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
            if constexpr (WRITE_LORA_X) {
                half* xo = lora_x_out + (size_t)t * GL_N_EMBD;
                store_half4(xo + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
                store_half4(xo + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            }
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

// WRITE_LORA_X (Slice 2.2b): Q4K-QE mirror of rmsnorm_to_qe_kernel.
template <bool WRITE_LORA_X>
__global__ void rmsnorm_to_q4kqe_kernel(
    const half* __restrict__ X,
    const half* __restrict__ weight_f16,
    uint2* __restrict__ xq,
    int16_t* __restrict__ xs32,
    float* __restrict__ sx,
    int M, int m_pad, float eps,
    half* __restrict__ lora_x_out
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
        zero_tail_token_q4kqe(t, GPS, total_nt, m_pad, M, xq, xs32, sx);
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
            if constexpr (WRITE_LORA_X) {
                half* xo = lora_x_out + (size_t)t * GL_N_EMBD;
                store_half4(xo + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
                store_half4(xo + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
            }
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
            warp_quant_store_group_q4kqe(v[it], inv, g, t, M, total_nt, m_pad, lane, xq, xs32);
        }
    }
}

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
    int M, int m_pad, float eps, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    if (lora_x_out != nullptr) {
        rmsnorm_to_qe_kernel<true><<<gx, 256, 0, stream>>>(
            (const half*)x, (const half*)weight_f16, (uint2*)xq, (float*)xs, sx, M, m_pad, eps,
            (half*)lora_x_out
        );
    } else {
        rmsnorm_to_qe_kernel<false><<<gx, 256, 0, stream>>>(
            (const half*)x, (const half*)weight_f16, (uint2*)xq, (float*)xs, sx, M, m_pad, eps,
            nullptr
        );
    }
}

extern "C" void glimmer_quant_half_to_q4kqe(
    const void* x, void* xq, int16_t* xs32, float* sx,
    int M, int K, int m_pad, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    quant_half_to_q4kqe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)x, (uint2*)xq, xs32, sx, M, K, m_pad
    );
}

extern "C" void glimmer_rmsnorm_to_q4kqe(
    const void* x, const void* weight_f16, void* xq, int16_t* xs32, float* sx,
    int M, int m_pad, float eps, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    if (lora_x_out != nullptr) {
        rmsnorm_to_q4kqe_kernel<true><<<gx, 256, 0, stream>>>(
            (const half*)x, (const half*)weight_f16, (uint2*)xq, xs32, sx, M, m_pad, eps, (half*)lora_x_out);
    } else {
        rmsnorm_to_q4kqe_kernel<false><<<gx, 256, 0, stream>>>(
            (const half*)x, (const half*)weight_f16, (uint2*)xq, xs32, sx, M, m_pad, eps, nullptr);
    }
}
