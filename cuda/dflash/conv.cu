#include "dflash/common.cuh"

// Fused DFlash dynamic grouped conv kernels (side 0 -> Q8G256 / QE / IQ8,
// and side 1 + residual add). Merged from conv_norm.cu and conv_qe.cu.

__device__ __forceinline__ void df_load_half4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ float df_dyn_load(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float df_dyn_load(const half* p, int i) { return __half2float(p[i]); }

template <typename DynT>
__device__ __forceinline__ void df_eval_conv_side0_group(
    const half* __restrict__ h0,
    const half* __restrict__ h1,
    const DynT* __restrict__ d0,
    const DynT* __restrict__ d1,
    const float* __restrict__ b0,
    const float* __restrict__ b1,
    int g, int kc, int c,
    float out[8]
) {
    const int k0 = g * 256 + kc * 32 + c * 4;
    const int k1 = k0 + 16;
    const int cg0 = k0 >> 4;
    const int cg1 = k1 >> 4;

    float x0, x1, x2, x3, x4, x5, x6, x7;
    df_load_half4(h0 + k0, x0, x1, x2, x3);
    df_load_half4(h0 + k1, x4, x5, x6, x7);
    float4 bw0 = *reinterpret_cast<const float4*>(b0 + k0);
    float4 bw1 = *reinterpret_cast<const float4*>(b0 + k1);
    const float dw0 = df_dyn_load(d0, cg0);
    const float dw1 = df_dyn_load(d0, cg1);

    out[0] = (bw0.x + dw0) * x0; out[1] = (bw0.y + dw0) * x1;
    out[2] = (bw0.z + dw0) * x2; out[3] = (bw0.w + dw0) * x3;
    out[4] = (bw1.x + dw1) * x4; out[5] = (bw1.y + dw1) * x5;
    out[6] = (bw1.z + dw1) * x6; out[7] = (bw1.w + dw1) * x7;

    if (h1) {
        float p0, p1, p2, p3, p4, p5, p6, p7;
        df_load_half4(h1 + k0, p0, p1, p2, p3);
        df_load_half4(h1 + k1, p4, p5, p6, p7);
        float4 pb0 = *reinterpret_cast<const float4*>(b1 + k0);
        float4 pb1 = *reinterpret_cast<const float4*>(b1 + k1);
        const float pd0 = df_dyn_load(d1, cg0);
        const float pd1 = df_dyn_load(d1, cg1);
        out[0] = fmaf(pb0.x + pd0, p0, out[0]);
        out[1] = fmaf(pb0.y + pd0, p1, out[1]);
        out[2] = fmaf(pb0.z + pd0, p2, out[2]);
        out[3] = fmaf(pb0.w + pd0, p3, out[3]);
        out[4] = fmaf(pb1.x + pd1, p4, out[4]);
        out[5] = fmaf(pb1.y + pd1, p5, out[5]);
        out[6] = fmaf(pb1.z + pd1, p6, out[6]);
        out[7] = fmaf(pb1.w + pd1, p7, out[7]);
    }
}

__global__ void dflash_conv_side0_to_q8_kernel(
    const half* __restrict__ h_in,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad, int block_len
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
        if (tid == 0) scales[t] = 0.0f;
        const int nt = t >> 3, r = t & 7, mma_lane = (r << 2) | c;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = warp + it * 8;
            if (g < GPS) {
                if (lane == 0) ratios[(size_t)g * m_pad + t] = 0.0f;
                xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(0, 0);
            }
        }
        if (tid < 8) {
            const int kh = tid >> 2, c0 = tid & 3;
            sums[(size_t)nt * 64 + kh * 32 + ((r << 2) | c0)] = make_uint2(0, 0);
        }
        return;
    }

    const int blk_pos = t % block_len;
    const half* h0 = h_in + (size_t)t * GL_N_EMBD;
    const half* h1 = (blk_pos >= 1) ? (h_in + (size_t)(t - 1) * GL_N_EMBD) : nullptr;
    const float* d0 = dyn + (size_t)t * DF_CONV_DYN;
    const float* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base;
    const float* b1 = base + GL_N_EMBD;

    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[4][8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            df_eval_conv_side0_group(h0, h1, d0, d1, b0, b1, g, kc, c, v[it]);
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])), fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))),
                fmaxf(fmaxf(fabsf(v[it][4]), fabsf(v[it][5])), fmaxf(fabsf(v[it][6]), fabsf(v[it][7])))
            );
            am = warp_reduce_max(am);
            if (lane == 0) gamax[g] = am;
        }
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
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const float am = gamax[g];
            const float inv_g   = (am > 0.0f)  ? (127.0f / am) : 0.0f;
            const float ratio_g = (sam > 0.0f) ? (am / sam)    : 0.0f;
            int q0 = (int)clamp_s8(__float2int_rn(v[it][0] * inv_g));
            int q1 = (int)clamp_s8(__float2int_rn(v[it][1] * inv_g));
            int q2 = (int)clamp_s8(__float2int_rn(v[it][2] * inv_g));
            int q3 = (int)clamp_s8(__float2int_rn(v[it][3] * inv_g));
            int q4 = (int)clamp_s8(__float2int_rn(v[it][4] * inv_g));
            int q5 = (int)clamp_s8(__float2int_rn(v[it][5] * inv_g));
            int q6 = (int)clamp_s8(__float2int_rn(v[it][6] * inv_g));
            int q7 = (int)clamp_s8(__float2int_rn(v[it][7] * inv_g));
            uint32_t u0 = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                          ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
            uint32_t u1 = ((uint32_t)(uint8_t)q4)       | ((uint32_t)(uint8_t)q5 << 8)  |
                          ((uint32_t)(uint8_t)q6 << 16) | ((uint32_t)(uint8_t)q7 << 24);
            if (M == 1) {
                xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(u0, u1);
            } else {
                const int nt = t >> 3, r = t & 7, mma_lane = (r << 2) | c;
                xq[((size_t)g * total_nt + nt) * 256 + kc * 32 + mma_lane] = make_uint2(u0, u1);
            }
            float s = warp_reduce_sum((float)(q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7));
            if (lane == 0) {
                gsums[g] = s * ratio_g;
                ratios[(size_t)g * m_pad + t] = ratio_g;
            }
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int kh = tid >> 2, c0 = tid & 3;
        const int nt = t >> 3, r = t & 7;
        const int g0 = kh * 16;
        half2 h0p = __floats2half2_rn(gsums[g0 + 2 * c0],     gsums[g0 + 2 * c0 + 1]);
        half2 h1p = __floats2half2_rn(gsums[g0 + 2 * c0 + 8], gsums[g0 + 2 * c0 + 9]);
        sums[(size_t)nt * 64 + kh * 32 + ((r << 2) | c0)] = make_uint2(
            *reinterpret_cast<uint32_t*>(&h0p), *reinterpret_cast<uint32_t*>(&h1p)
        );
    }
}

template <typename DynT>
__global__ void dflash_conv_side0_to_qe_kernel(
    const half* __restrict__ h_in,
    const DynT* __restrict__ dyn,
    const float* __restrict__ base,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, int block_len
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

    const int blk_pos = t % block_len;
    const half* h0 = h_in + (size_t)t * GL_N_EMBD;
    const half* h1 = (blk_pos >= 1) ? (h_in + (size_t)(t - 1) * GL_N_EMBD) : nullptr;
    const DynT* d0 = dyn + (size_t)t * DF_CONV_DYN;
    const DynT* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base;
    const float* b1 = base + GL_N_EMBD;

    __shared__ float gamax[32];
    __shared__ float s_inv;

    float v[4][8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            df_eval_conv_side0_group(h0, h1, d0, d1, b0, b1, g, kc, c, v[it]);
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

__device__ __forceinline__ void df_quantize_32_to_iq8(
    const float v[8], int g, int tok, int M, int m_pad,
    uint2* __restrict__ xq, float* __restrict__ sx32, short4* __restrict__ xsum16
) {
    const int lane = threadIdx.x & 31;
    const int kc = lane >> 2;
    const int c = lane & 3;
    const int g32 = g * 8 + kc;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float sx = amax * (1.0f / 127.0f);
    const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = (int)clamp_s8(__float2int_rn(v[0] * inv_sx));
    const int q1 = (int)clamp_s8(__float2int_rn(v[1] * inv_sx));
    const int q2 = (int)clamp_s8(__float2int_rn(v[2] * inv_sx));
    const int q3 = (int)clamp_s8(__float2int_rn(v[3] * inv_sx));
    const int q4 = (int)clamp_s8(__float2int_rn(v[4] * inv_sx));
    const int q5 = (int)clamp_s8(__float2int_rn(v[5] * inv_sx));
    const int q6 = (int)clamp_s8(__float2int_rn(v[6] * inv_sx));
    const int q7 = (int)clamp_s8(__float2int_rn(v[7] * inv_sx));

    const uint32_t b0 = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                        ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
    const uint32_t b1 = ((uint32_t)(uint8_t)q4)       | ((uint32_t)(uint8_t)q5 << 8)  |
                        ((uint32_t)(uint8_t)q6 << 16) | ((uint32_t)(uint8_t)q7 << 24);

    const int sum_lo4 = q0 + q1 + q2 + q3;
    const int sum_hi4 = q4 + q5 + q6 + q7;
    const int sum_lo8 = sum_lo4 + __shfl_xor_sync(0xFFFFFFFFu, sum_lo4, 1);
    const int sum_hi8 = sum_hi4 + __shfl_xor_sync(0xFFFFFFFFu, sum_hi4, 1);
    const int s1 = __shfl_xor_sync(0xFFFFFFFFu, sum_lo8, 2);
    const int s3 = __shfl_xor_sync(0xFFFFFFFFu, sum_hi8, 2);

    if (M == 1) {
        xq[(size_t)g32 * 4 + c] = make_uint2(b0, b1);
    } else {
        const int total_nt = (m_pad + 7) >> 3;
        const int nt = tok >> 3;
        const int ti = tok & 7;
        xq[((size_t)g32 * total_nt + nt) * 32 + ((ti << 2) | c)] = make_uint2(b0, b1);
    }
    if (c == 0) {
        sx32[(size_t)g32 * m_pad + tok] = sx;
        xsum16[(size_t)g32 * m_pad + tok] = make_short4(
            static_cast<short>(sum_lo8), static_cast<short>(s1),
            static_cast<short>(sum_hi8), static_cast<short>(s3));
    }
}

template <typename DynT>
__global__ void dflash_conv_side0_to_iq8_kernel(
    const half* __restrict__ h_in,
    const DynT* __restrict__ dyn,
    const float* __restrict__ base,
    uint2* __restrict__ xq,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int m_pad, int block_len
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 26;

    if (t >= M) {
        const int nt = t >> 3, r = t & 7;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int g = warp + it * 8;
            if (g < GPS) {
                const int g32 = g * 8 + kc;
                if (lane == 0) {
                    sx32[(size_t)g32 * m_pad + t] = 0.0f;
                    xsum16[(size_t)g32 * m_pad + t] = make_short4(0, 0, 0, 0);
                }
                if (M == 1) xq[(size_t)g32 * 4 + c] = make_uint2(0, 0);
                else xq[((size_t)g32 * total_nt + nt) * 32 + ((r << 2) | c)] = make_uint2(0, 0);
            }
        }
        return;
    }

    const int blk_pos = t % block_len;
    const half* h0 = h_in + (size_t)t * GL_N_EMBD;
    const half* h1 = (blk_pos >= 1) ? (h_in + (size_t)(t - 1) * GL_N_EMBD) : nullptr;
    const DynT* d0 = dyn + (size_t)t * DF_CONV_DYN;
    const DynT* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base;
    const float* b1 = base + GL_N_EMBD;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            float v[8];
            df_eval_conv_side0_group(h0, h1, d0, d1, b0, b1, g, kc, c, v);
            // Match unfused f16 rounding before IQ8 quantization.
            float2 r0 = __half22float2(__floats2half2_rn(v[0], v[1]));
            float2 r1 = __half22float2(__floats2half2_rn(v[2], v[3]));
            float2 r2 = __half22float2(__floats2half2_rn(v[4], v[5]));
            float2 r3 = __half22float2(__floats2half2_rn(v[6], v[7]));
            v[0] = r0.x; v[1] = r0.y; v[2] = r1.x; v[3] = r1.y;
            v[4] = r2.x; v[5] = r2.y; v[6] = r3.x; v[7] = r3.y;
            df_quantize_32_to_iq8(v, g, t, M, m_pad, xq, sx32, xsum16);
        }
    }
}

template <typename DynT>
__global__ void dflash_conv_side1_add_kernel(
    const half* __restrict__ delta,
    const DynT* __restrict__ dyn,
    const float* __restrict__ base,
    half* __restrict__ residual,
    int M, int block_len
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int blk_pos = t % block_len;

    const half* h0 = delta + (size_t)t * GL_N_EMBD;
    const half* h1 = (blk_pos >= 1) ? (delta + (size_t)(t - 1) * GL_N_EMBD) : nullptr;
    const DynT* d0 = dyn + (size_t)t * DF_CONV_DYN + 2 * DF_CONV_NGRP;
    const DynT* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base + 2 * GL_N_EMBD;
    const float* b1 = base + 3 * GL_N_EMBD;
    half* dst = residual + (size_t)t * GL_N_EMBD;

    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        const int cg = i >> 4;
        float2 x = __half22float2(*reinterpret_cast<const half2*>(h0 + i));
        float2 bw = *reinterpret_cast<const float2*>(b0 + i);
        const float dw = df_dyn_load(d0, cg);
        float v0 = (bw.x + dw) * x.x;
        float v1 = (bw.y + dw) * x.y;
        if (h1) {
            float2 p = __half22float2(*reinterpret_cast<const half2*>(h1 + i));
            float2 pb = *reinterpret_cast<const float2*>(b1 + i);
            const float pd = df_dyn_load(d1, cg);
            v0 = fmaf(pb.x + pd, p.x, v0);
            v1 = fmaf(pb.y + pd, p.y, v1);
        }
        float2 r = __half22float2(*reinterpret_cast<const half2*>(dst + i));
        // Saturate: an FP16 overflow to inf would turn the whole draft row into NaN.
        const float o0 = fminf(fmaxf(r.x + v0, -65504.0f), 65504.0f);
        const float o1 = fminf(fmaxf(r.y + v1, -65504.0f), 65504.0f);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(o0, o1);
    }
}

extern "C" void glimmer_dflash_conv_side0_to_q8(
    const void* h_in, const float* dyn, const float* base,
    void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_q8_kernel<<<gx, 256, 0, stream>>>(
        (const half*)h_in, dyn, base, (uint2*)xq, ratios, scales, (uint2*)sums, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side0_to_qe(
    const void* h_in, const float* dyn, const float* base,
    void* xq, void* xs, float* sx,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_qe_kernel<float><<<gx, 256, 0, stream>>>(
        (const half*)h_in, dyn, base, (uint2*)xq, (float*)xs, sx, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side0_to_qe_h(
    const void* h_in, const void* dyn_h, const float* base,
    void* xq, void* xs, float* sx,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_qe_kernel<half><<<gx, 256, 0, stream>>>(
        (const half*)h_in, (const half*)dyn_h, base, (uint2*)xq, (float*)xs, sx, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side0_to_iq8(
    const void* h_in, const float* dyn, const float* base,
    void* xq, float* sx32, void* xsum16,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_iq8_kernel<float><<<gx, 256, 0, stream>>>(
        (const half*)h_in, dyn, base, (uint2*)xq, sx32, (short4*)xsum16, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side0_to_iq8_h(
    const void* h_in, const void* dyn_h, const float* base,
    void* xq, float* sx32, void* xsum16,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_iq8_kernel<half><<<gx, 256, 0, stream>>>(
        (const half*)h_in, (const half*)dyn_h, base, (uint2*)xq, sx32, (short4*)xsum16, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side1_add(
    const void* delta, const float* dyn, const float* base, void* residual,
    int M, int block_len, cudaStream_t stream
) {
    dflash_conv_side1_add_kernel<float><<<M, 256, 0, stream>>>(
        (const half*)delta, dyn, base, (half*)residual, M, block_len
    );
}

extern "C" void glimmer_dflash_conv_side1_add_h(
    const void* delta, const void* dyn_h, const float* base, void* residual,
    int M, int block_len, cudaStream_t stream
) {
    dflash_conv_side1_add_kernel<half><<<M, 256, 0, stream>>>(
        (const half*)delta, (const half*)dyn_h, base, (half*)residual, M, block_len
    );
}
