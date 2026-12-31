#include "glimmer_common.cuh"

// Post-norm residual-add kernels (Q8G256 and QE), with their extern
// "C" entry points (moved verbatim from cuda/glimmer_kernels.cu).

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

// WRITE_LORA_X (Slice 2.2b): when true, also store the next-pre-norm F16
// values (ffn_norm for post-attn, next attn_norm for post-ffn) to
// lora_x_out [M, GL_N_EMBD] (tight row stride) from registers, right before
// QE quantization, so LoRA A-projections skip the redundant rmsnorm_f16
// pass. When false (lora_x_out == nullptr, Profile 1) the `if constexpr`
// block is compiled out entirely: bit-identical kernel.
//
// PROJECT: when true, the new residual x is replaced by x - dose * (x . dir) * dir
// (unit dir, FP32) before it is stored, tapped and normed. The dot product
// is taken over the half2-rounded x -- exactly the rounding the non-PROJECT
// branch applies before ss2/QE norming -- never over unrounded FP32 values.
// When false the `if constexpr` blocks are compiled out.
template <bool WRITE_LORA_X, bool PROJECT>
__global__ void post_norm_add_rmsnorm_to_qe_kernel(
    const half* __restrict__ delta,
    const half* __restrict__ post_w_f16,
    const half* __restrict__ next_pre_w_f16,
    half* __restrict__ residual,
    half* __restrict__ tap_dst,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0,
    half* __restrict__ lora_x_out,
    const float* __restrict__ dir, float dose
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 26;
    constexpr int NWARPS = 13; // exact 2 groups/warp (0 branches, 2x less regs vs 8 warps!)

    if (t >= M) {
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* dt = delta + (size_t)t * GL_N_EMBD;
    half* rt = residual + (size_t)t * GL_N_EMBD;
    half* td = (tap_dst && t >= tap_t0) ? (tap_dst + (size_t)(t - tap_t0) * (5 * GL_N_EMBD)) : nullptr;

    __shared__ float s_sum[NWARPS];
    __shared__ float s_inv;

    float v[2][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = warp + it * NWARPS;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        load_half4(dt + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
        load_half4(dt + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(v[it][i], v[it][i], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < NWARPS) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_inv = rsqrtf(tot / (float)GL_N_EMBD + post_eps);
    }
    __syncthreads();
    const float inv_post = s_inv;

    float proj = 0.0f;
    if constexpr (PROJECT) {
        float dp = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g = warp + it * NWARPS;
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float r[8], pw[8];
            load_half4(rt + k0, r[0], r[1], r[2], r[3]);
            load_half4(rt + k1, r[4], r[5], r[6], r[7]);
            load_half4(post_w_f16 + k0, pw[0], pw[1], pw[2], pw[3]);
            load_half4(post_w_f16 + k1, pw[4], pw[5], pw[6], pw[7]);
            const float4 d0 = *reinterpret_cast<const float4*>(dir + k0);
            const float4 d1 = *reinterpret_cast<const float4*>(dir + k1);
            const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[it][i] = r[i] + v[it][i] * inv_post * pw[i];
            }
            // Round to FP16 (half2, round-to-nearest-even) exactly as the
            // non-PROJECT branch does before its ss2/QE norming, and take
            // the dot product over the rounded values -- not the unrounded
            // FP32 intermediates above.
            half2 h01 = __floats2half2_rn(v[it][0], v[it][1]);
            half2 h23 = __floats2half2_rn(v[it][2], v[it][3]);
            half2 h45 = __floats2half2_rn(v[it][4], v[it][5]);
            half2 h67 = __floats2half2_rn(v[it][6], v[it][7]);
            float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            float2 f45 = __half22float2(h45), f67 = __half22float2(h67);
            v[it][0] = f01.x; v[it][1] = f01.y; v[it][2] = f23.x; v[it][3] = f23.y;
            v[it][4] = f45.x; v[it][5] = f45.y; v[it][6] = f67.x; v[it][7] = f67.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dp = fmaf(v[it][i], d[i], dp);
            }
        }
        dp = warp_reduce_sum(dp);
        if (lane == 0) s_sum[warp] = dp;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < NWARPS) ? s_sum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) s_inv = tot * dose;
        }
        __syncthreads();
        proj = s_inv;
    }

    float ss2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = warp + it * NWARPS;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        half2 h01, h23, h45, h67;
        if constexpr (PROJECT) {
            const float4 d0 = *reinterpret_cast<const float4*>(dir + k0);
            const float4 d1 = *reinterpret_cast<const float4*>(dir + k1);
            h01 = __floats2half2_rn(fmaf(-proj, d0.x, v[it][0]), fmaf(-proj, d0.y, v[it][1]));
            h23 = __floats2half2_rn(fmaf(-proj, d0.z, v[it][2]), fmaf(-proj, d0.w, v[it][3]));
            h45 = __floats2half2_rn(fmaf(-proj, d1.x, v[it][4]), fmaf(-proj, d1.y, v[it][5]));
            h67 = __floats2half2_rn(fmaf(-proj, d1.z, v[it][6]), fmaf(-proj, d1.w, v[it][7]));
        } else {
            float r0, r1, r2, r3, r4, r5, r6, r7;
            float pw0, pw1, pw2, pw3, pw4, pw5, pw6, pw7;
            load_half4(rt + k0, r0, r1, r2, r3);
            load_half4(rt + k1, r4, r5, r6, r7);
            load_half4(post_w_f16 + k0, pw0, pw1, pw2, pw3);
            load_half4(post_w_f16 + k1, pw4, pw5, pw6, pw7);
            h01 = __floats2half2_rn(r0 + v[it][0] * inv_post * pw0, r1 + v[it][1] * inv_post * pw1);
            h23 = __floats2half2_rn(r2 + v[it][2] * inv_post * pw2, r3 + v[it][3] * inv_post * pw3);
            h45 = __floats2half2_rn(r4 + v[it][4] * inv_post * pw4, r5 + v[it][5] * inv_post * pw5);
            h67 = __floats2half2_rn(r6 + v[it][6] * inv_post * pw6, r7 + v[it][7] * inv_post * pw7);
        }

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
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) s_sum[warp] = ss2;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < NWARPS) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_inv = rsqrtf(tot / (float)GL_N_EMBD + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_inv;

    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = warp + it * NWARPS;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7;
        load_half4(next_pre_w_f16 + k0, nw0, nw1, nw2, nw3);
        load_half4(next_pre_w_f16 + k1, nw4, nw5, nw6, nw7);
        v[it][0] *= inv_pre * nw0; v[it][1] *= inv_pre * nw1;
        v[it][2] *= inv_pre * nw2; v[it][3] *= inv_pre * nw3;
        v[it][4] *= inv_pre * nw4; v[it][5] *= inv_pre * nw5;
        v[it][6] *= inv_pre * nw6; v[it][7] *= inv_pre * nw7;
        if constexpr (WRITE_LORA_X) {
            half* xo = lora_x_out + (size_t)t * GL_N_EMBD;
            store_half4(xo + k0, v[it][0], v[it][1], v[it][2], v[it][3]);
            store_half4(xo + k1, v[it][4], v[it][5], v[it][6], v[it][7]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[it][i]));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_sum[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < NWARPS) ? s_sum[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = warp + it * NWARPS;
        warp_quant_store_group_qe(v[it], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
    }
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

extern "C" void glimmer_post_norm_add_rmsnorm_to_qe(
    const void* delta, const void* post_w_f16, const void* next_pre_w_f16,
    void* residual, void* tap_dst,
    void* xq, void* xs, float* sx,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, void* lora_x_out,
    cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    if (lora_x_out != nullptr) {
        post_norm_add_rmsnorm_to_qe_kernel<true, false><<<gx, 416, 0, stream>>>(
            (const half*)delta, (const half*)post_w_f16, (const half*)next_pre_w_f16,
            (half*)residual, (half*)tap_dst, (uint2*)xq, (float*)xs, sx,
            M, m_pad, post_eps, pre_eps, tap_t0, (half*)lora_x_out, nullptr, 0.0f
        );
    } else {
        post_norm_add_rmsnorm_to_qe_kernel<false, false><<<gx, 416, 0, stream>>>(
            (const half*)delta, (const half*)post_w_f16, (const half*)next_pre_w_f16,
            (half*)residual, (half*)tap_dst, (uint2*)xq, (float*)xs, sx,
            M, m_pad, post_eps, pre_eps, tap_t0, nullptr, nullptr, 0.0f
        );
    }
}

extern "C" void glimmer_post_norm_add_project_rmsnorm_to_qe(
    const void* delta, const void* post_w_f16, const void* next_pre_w_f16,
    void* residual, void* tap_dst,
    void* xq, void* xs, float* sx,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, void* lora_x_out,
    const float* dir, float dose, cudaStream_t stream
) {
    // Null direction is the plain kernel, regardless of `dose`: callers
    // pass a null dir with dose 0.0 for unprojected layers, and this guard
    // keeps that (and any future dose mismatch) from ever dereferencing
    // a null direction.
    if (dir == nullptr) {
        glimmer_post_norm_add_rmsnorm_to_qe(
            delta, post_w_f16, next_pre_w_f16, residual, tap_dst, xq, xs, sx,
            M, m_pad, post_eps, pre_eps, tap_t0, lora_x_out, stream
        );
        return;
    }
    const int gx = (M == 1) ? 1 : m_pad;
    if (lora_x_out != nullptr) {
        post_norm_add_rmsnorm_to_qe_kernel<true, true><<<gx, 416, 0, stream>>>(
            (const half*)delta, (const half*)post_w_f16, (const half*)next_pre_w_f16,
            (half*)residual, (half*)tap_dst, (uint2*)xq, (float*)xs, sx,
            M, m_pad, post_eps, pre_eps, tap_t0, (half*)lora_x_out, dir, dose
        );
    } else {
        post_norm_add_rmsnorm_to_qe_kernel<false, true><<<gx, 416, 0, stream>>>(
            (const half*)delta, (const half*)post_w_f16, (const half*)next_pre_w_f16,
            (half*)residual, (half*)tap_dst, (uint2*)xq, (float*)xs, sx,
            M, m_pad, post_eps, pre_eps, tap_t0, nullptr, dir, dose
        );
    }
}

// Standalone projection for a final-layer residual whose norm is not fused
// (prefill, where only the trailing rows reach the lm_head). Inputs are
// already FP16, so the dot product is over FP16 values exactly as stored;
// the projected result is rounded back to FP16 by store_half4.
__global__ void residual_project_kernel(
    half* __restrict__ residual, const float* __restrict__ dir, float dose
) {
    constexpr int NWARPS = 13; // 416 threads x 16 values = GL_N_EMBD
    const int tid = threadIdx.x;
    half* rt = residual + (size_t)blockIdx.x * GL_N_EMBD;
    __shared__ float s_sum[NWARPS];
    __shared__ float s_proj;

    float x[4][4];
    float dp = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k = (tid + it * 416) * 4;
        load_half4(rt + k, x[it][0], x[it][1], x[it][2], x[it][3]);
        const float4 d = *reinterpret_cast<const float4*>(dir + k);
        dp += x[it][0] * d.x + x[it][1] * d.y + x[it][2] * d.z + x[it][3] * d.w;
    }
    dp = warp_reduce_sum(dp);
    if ((tid & 31) == 0) s_sum[tid >> 5] = dp;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < NWARPS) ? s_sum[tid] : 0.0f);
        if (tid == 0) s_proj = tot * dose;
    }
    __syncthreads();
    const float proj = s_proj;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k = (tid + it * 416) * 4;
        const float4 d = *reinterpret_cast<const float4*>(dir + k);
        store_half4(rt + k, fmaf(-proj, d.x, x[it][0]), fmaf(-proj, d.y, x[it][1]),
                            fmaf(-proj, d.z, x[it][2]), fmaf(-proj, d.w, x[it][3]));
    }
}

extern "C" void glimmer_residual_project(
    void* residual, const float* dir, int M, float dose, cudaStream_t stream
) {
    // A null direction (or a zero dose) leaves the residual untouched:
    // never launch the kernel with a null `dir`.
    if (dir == nullptr || dose == 0.0f) return;
    residual_project_kernel<<<M, 416, 0, stream>>>((half*)residual, dir, dose);
}
