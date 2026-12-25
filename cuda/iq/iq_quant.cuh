// iq_quant.cuh - Fused IQ8 activation quantizers (xq_iq8 + sx32 + xsum16 short4) and activation kernels.
#pragma once
#include "iq_tables.cuh"

// ============================================================================
// Activation Quantizers (Fused to IQ8: xq_iq8 + sx32 + xsum16 short4)
// ============================================================================
static __device__ __forceinline__ uint32_t pack_s8x4(int q0, int q1, int q2, int q3) {
    return (uint32_t)(uint8_t)q0 |
           ((uint32_t)(uint8_t)q1 << 8) |
           ((uint32_t)(uint8_t)q2 << 16) |
           ((uint32_t)(uint8_t)q3 << 24);
}

static __device__ __forceinline__ void quantize_group256_to_iq8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    int g, int tok, int M, int m_pad,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16
) {
    const int lane = threadIdx.x & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int g32  = g * 8 + kc;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float sx     = amax * (1.0f / 127.0f);
    const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = clamp_s8(__float2int_rn(v0 * inv_sx));
    const int q1 = clamp_s8(__float2int_rn(v1 * inv_sx));
    const int q2 = clamp_s8(__float2int_rn(v2 * inv_sx));
    const int q3 = clamp_s8(__float2int_rn(v3 * inv_sx));
    const int q4 = clamp_s8(__float2int_rn(v4 * inv_sx));
    const int q5 = clamp_s8(__float2int_rn(v5 * inv_sx));
    const int q6 = clamp_s8(__float2int_rn(v6 * inv_sx));
    const int q7 = clamp_s8(__float2int_rn(v7 * inv_sx));

    const uint32_t b0 = pack_s8x4(q0, q1, q2, q3);
    const uint32_t b1 = pack_s8x4(q4, q5, q6, q7);

    const int sum_lo4 = q0 + q1 + q2 + q3;
    const int sum_hi4 = q4 + q5 + q6 + q7;
    const int sum_lo8 = sum_lo4 + __shfl_xor_sync(0xFFFFFFFFu, sum_lo4, 1);
    const int sum_hi8 = sum_hi4 + __shfl_xor_sync(0xFFFFFFFFu, sum_hi4, 1);
    const int s1      = __shfl_xor_sync(0xFFFFFFFFu, sum_lo8, 2);
    const int s3      = __shfl_xor_sync(0xFFFFFFFFu, sum_hi8, 2);

    if (M == 1) {
        xq_u2[(size_t)g32 * 4 + c] = make_uint2(b0, b1);
    } else {
        const int total_nt = (m_pad + 7) >> 3;
        const int nt       = tok >> 3;
        const int ti       = tok & 7;
        xq_u2[((size_t)g32 * total_nt + nt) * 32 + ((ti << 2) | c)] = make_uint2(b0, b1);
    }
    if (c == 0) {
        sx32[(size_t)g32 * m_pad + tok] = sx;
        xsum16[(size_t)g32 * m_pad + tok] = make_short4(
            static_cast<short>(sum_lo8),
            static_cast<short>(s1),
            static_cast<short>(sum_hi8),
            static_cast<short>(s3)
        );
    }
}

static __device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ float4 iq_load_half4(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ void iq_store_half4(__half* p, float4 v) {
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(p) = u;
}

__global__ void embd_lookup_bf16_host_rmsnorm_kernel(
    const uint16_t* __restrict__ bf16_embd_uva,
    const int32_t* __restrict__ tokens,
    const __half* __restrict__ vis_embds,
    const float* __restrict__ norm_w,
    __half* __restrict__ residual_out,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int m_pad, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;

    __shared__ float s_x[GL_N_EMBD];
    __shared__ float s_warp[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;

    const int32_t tok_id = tokens[t];
    const bool use_vis = (tok_id < 0 && vis_embds != nullptr);
    const size_t row_off = use_vis
        ? static_cast<size_t>(-1 - tok_id) * GL_N_EMBD
        : static_cast<size_t>(tok_id) * GL_N_EMBD;

    const int n_groups = GL_N_EMBD / 256; // 26
    float ss = 0.0f;

    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (use_vis) {
            const float4 a = iq_load_half4(vis_embds + row_off + col0);
            const float4 b = iq_load_half4(vis_embds + row_off + col1);
            v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
            v4 = b.x; v5 = b.y; v6 = b.z; v7 = b.w;
        } else {
            const ushort4 a = *reinterpret_cast<const ushort4*>(bf16_embd_uva + row_off + col0);
            const ushort4 b = *reinterpret_cast<const ushort4*>(bf16_embd_uva + row_off + col1);
            v0 = bf16_bits_to_float(a.x);
            v1 = bf16_bits_to_float(a.y);
            v2 = bf16_bits_to_float(a.z);
            v3 = bf16_bits_to_float(a.w);
            v4 = bf16_bits_to_float(b.x);
            v5 = bf16_bits_to_float(b.y);
            v6 = bf16_bits_to_float(b.z);
            v7 = bf16_bits_to_float(b.w);
        }

        *reinterpret_cast<float4*>(s_x + col0) = make_float4(v0, v1, v2, v3);
        *reinterpret_cast<float4*>(s_x + col1) = make_float4(v4, v5, v6, v7);

        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 +
              v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + eps);
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    const size_t res_base = static_cast<size_t>(t) * GL_N_EMBD;
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 x1 = *reinterpret_cast<const float4*>(s_x + col1);
        // Residual stream starts as unit-RMSNormed embedding (matches Profile 1 embd_lookup_rmsnorm).
        iq_store_half4(
            residual_out + res_base + col0,
            make_float4(x0.x * inv_rms, x0.y * inv_rms, x0.z * inv_rms, x0.w * inv_rms)
        );
        iq_store_half4(
            residual_out + res_base + col1,
            make_float4(x1.x * inv_rms, x1.y * inv_rms, x1.z * inv_rms, x1.w * inv_rms)
        );
        const float4 w0 = *reinterpret_cast<const float4*>(norm_w + col0);
        const float4 w1 = *reinterpret_cast<const float4*>(norm_w + col1);
        quantize_group256_to_iq8(
            x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y, x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w,
            x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y, x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w,
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}

__global__ void post_norm_add_rmsnorm_to_iq8_kernel(
    const __half* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    __half* __restrict__ residual,
    __half* __restrict__ tap_dst,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0
) {
    const int t = blockIdx.x;
    if (t >= M) return;

    __shared__ float s_x[GL_N_EMBD];
    __shared__ float s_warp[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int n_groups = GL_N_EMBD / 256;
    const size_t base = static_cast<size_t>(t) * GL_N_EMBD;

    float ss_d = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 d0 = iq_load_half4(delta + base + col0);
        const float4 d1 = iq_load_half4(delta + base + col1);
        *reinterpret_cast<float4*>(s_x + col0) = d0;
        *reinterpret_cast<float4*>(s_x + col1) = d1;
        ss_d += d0.x * d0.x + d0.y * d0.y + d0.z * d0.z + d0.w * d0.w +
                d1.x * d1.x + d1.y * d1.y + d1.z * d1.z + d1.w * d1.w;
    }
    ss_d = warp_reduce_sum(ss_d);
    if (lane == 0) s_warp[wid] = ss_d;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + post_eps);
    }
    __syncthreads();

    const float inv_post = s_warp[0];
    float ss_r = 0.0f;

    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 d0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 d1 = *reinterpret_cast<const float4*>(s_x + col1);
        const float4 pw0 = *reinterpret_cast<const float4*>(post_w + col0);
        const float4 pw1 = *reinterpret_cast<const float4*>(post_w + col1);
        const float4 r0  = iq_load_half4(residual + base + col0);
        const float4 r1  = iq_load_half4(residual + base + col1);

        const float4 n0 = make_float4(
            r0.x + d0.x * inv_post * pw0.x,
            r0.y + d0.y * inv_post * pw0.y,
            r0.z + d0.z * inv_post * pw0.z,
            r0.w + d0.w * inv_post * pw0.w
        );
        const float4 n1 = make_float4(
            r1.x + d1.x * inv_post * pw1.x,
            r1.y + d1.y * inv_post * pw1.y,
            r1.z + d1.z * inv_post * pw1.z,
            r1.w + d1.w * inv_post * pw1.w
        );

        iq_store_half4(residual + base + col0, n0);
        iq_store_half4(residual + base + col1, n1);
        const int t = blockIdx.x;
        if (t >= M) return;

        if (tap_dst != nullptr && t >= tap_t0) {
            const size_t tap_base = static_cast<size_t>(t - tap_t0) * (5 * GL_N_EMBD);
            iq_store_half4(tap_dst + tap_base + col0, n0);
            iq_store_half4(tap_dst + tap_base + col1, n1);
        }

        if (next_pre_w != nullptr) {
            *reinterpret_cast<float4*>(s_x + col0) = n0;
            *reinterpret_cast<float4*>(s_x + col1) = n1;
            ss_r += n0.x * n0.x + n0.y * n0.y + n0.z * n0.z + n0.w * n0.w +
                    n1.x * n1.x + n1.y * n1.y + n1.z * n1.z + n1.w * n1.w;
        }
    }

    if (next_pre_w == nullptr) return;

    ss_r = warp_reduce_sum(ss_r);
    if (lane == 0) s_warp[wid] = ss_r;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + pre_eps);
    }
    __syncthreads();

    const float inv_pre = s_warp[0];
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 x1 = *reinterpret_cast<const float4*>(s_x + col1);
        const float4 w0 = *reinterpret_cast<const float4*>(next_pre_w + col0);
        const float4 w1 = *reinterpret_cast<const float4*>(next_pre_w + col1);
        quantize_group256_to_iq8(
            x0.x * inv_pre * w0.x, x0.y * inv_pre * w0.y, x0.z * inv_pre * w0.z, x0.w * inv_pre * w0.w,
            x1.x * inv_pre * w1.x, x1.y * inv_pre * w1.y, x1.z * inv_pre * w1.z, x1.w * inv_pre * w1.w,
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}

__global__ void rmsnorm_to_iq8_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ weight,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int cols, int m_pad, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;

    extern __shared__ float s_x[];
    __shared__ float s_warp[8];

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int kc       = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const size_t base  = static_cast<size_t>(t) * cols;

    float ss = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 a = iq_load_half4(x + base + col0);
        const float4 b = iq_load_half4(x + base + col1);
        *reinterpret_cast<float4*>(s_x + col0) = a;
        *reinterpret_cast<float4*>(s_x + col1) = b;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w +
              b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_warp[i];
        s_warp[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    const float inv_rms = s_warp[0];
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 x1 = *reinterpret_cast<const float4*>(s_x + col1);
        const float4 w0 = *reinterpret_cast<const float4*>(weight + col0);
        const float4 w1 = *reinterpret_cast<const float4*>(weight + col1);
        quantize_group256_to_iq8(
            x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y, x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w,
            x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y, x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w,
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}

__global__ void quant_half_to_iq8_kernel(
    const __half* __restrict__ x,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int cols, int m_pad
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int n_groups = cols >> 8;
    const size_t base = static_cast<size_t>(t) * cols;
    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 x0 = iq_load_half4(x + base + col0);
        const float4 x1 = iq_load_half4(x + base + col1);
        quantize_group256_to_iq8(
            x0.x, x0.y, x0.z, x0.w,
            x1.x, x1.y, x1.z, x1.w,
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}

__global__ void attn_gate_to_iq8_kernel(
    const __half* __restrict__ attn_out,
    const __half* __restrict__ qkvg,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    if (t >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int n_groups = GL_Q_DIM / 256; // 16

    const size_t a_base = static_cast<size_t>(t) * GL_Q_DIM;
    const size_t g_base = static_cast<size_t>(t) * GL_QKVG_DIM + (GL_Q_DIM + 2 * GL_KV_DIM);

    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 a0 = iq_load_half4(attn_out + a_base + col0);
        const float4 a1 = iq_load_half4(attn_out + a_base + col1);
        const float4 z0 = iq_load_half4(qkvg + g_base + col0);
        const float4 z1 = iq_load_half4(qkvg + g_base + col1);

        quantize_group256_to_iq8(
            a0.x / (1.0f + __expf(-z0.x)),
            a0.y / (1.0f + __expf(-z0.y)),
            a0.z / (1.0f + __expf(-z0.z)),
            a0.w / (1.0f + __expf(-z0.w)),
            a1.x / (1.0f + __expf(-z1.x)),
            a1.y / (1.0f + __expf(-z1.y)),
            a1.z / (1.0f + __expf(-z1.z)),
            a1.w / (1.0f + __expf(-z1.w)),
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}

__global__ void swiglu_to_iq8_kernel(
    const __half* __restrict__ gu,
    uint2* __restrict__ xq_u2,
    float* __restrict__ sx32,
    short4* __restrict__ xsum16,
    int M, int m_pad
) {
    const int t = blockIdx.x;
    if (t >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int n_groups = GL_N_FF / 256; // 78

    const size_t gate_base = static_cast<size_t>(t) * GL_GU_DIM;
    const size_t up_base   = gate_base + GL_N_FF;

    for (int g = wid; g < n_groups; g += 8) {
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 g0 = iq_load_half4(gu + gate_base + col0);
        const float4 g1 = iq_load_half4(gu + gate_base + col1);
        const float4 u0 = iq_load_half4(gu + up_base + col0);
        const float4 u1 = iq_load_half4(gu + up_base + col1);

        quantize_group256_to_iq8(
            (g0.x / (1.0f + __expf(-g0.x))) * u0.x,
            (g0.y / (1.0f + __expf(-g0.y))) * u0.y,
            (g0.z / (1.0f + __expf(-g0.z))) * u0.z,
            (g0.w / (1.0f + __expf(-g0.w))) * u0.w,
            (g1.x / (1.0f + __expf(-g1.x))) * u1.x,
            (g1.y / (1.0f + __expf(-g1.y))) * u1.y,
            (g1.z / (1.0f + __expf(-g1.z))) * u1.z,
            (g1.w / (1.0f + __expf(-g1.w))) * u1.w,
            g, t, M, m_pad, xq_u2, sx32, xsum16
        );
    }
}
