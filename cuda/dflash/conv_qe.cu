#include "dflash/common.cuh"

// Fused Dynamic Grouped Conv (side = 0) -> Directly Quantized to QE.
// Exact same conv math and lane mapping as `dflash_conv_side0_to_q8_kernel`
// in conv_norm.cu (base + dyn, previous-token side-1 tap, no f16 rounding),
// but quantized into the QE activation layout consumed by
// `glimmer_q4tcqe_matmul`: one per-token `sx` (single global amax over all
// 26 groups of 256) and exact int32 `xs[g][t]`, via the shared
// `warp_quant_store_group_qe` / `zero_tail_token_qe` helpers in
// glimmer_common.cuh. `act_ratios` is reused as `xs` and `act_scales` as
// `sx` (first `m_pad` entries), so no extra VRAM vs the Q8 path. DFlash
// M <= 64 < 128, so the QE decode xq layout applies (no uint4 prefill path).

__device__ __forceinline__ void dfq_load_half4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__global__ void dflash_conv_side0_to_qe_kernel(
    const half* __restrict__ h_in,
    const float* __restrict__ dyn,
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
    const float* d0 = dyn + (size_t)t * DF_CONV_DYN;
    const float* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base;
    const float* b1 = base + GL_N_EMBD;

    __shared__ float gamax[32];
    __shared__ float s_inv;

    float v[4][8];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            const int cg0 = k0 >> 4;
            const int cg1 = k1 >> 4;

            float x0, x1, x2, x3, x4, x5, x6, x7;
            dfq_load_half4(h0 + k0, x0, x1, x2, x3);
            dfq_load_half4(h0 + k1, x4, x5, x6, x7);
            float4 bw0 = *reinterpret_cast<const float4*>(b0 + k0);
            float4 bw1 = *reinterpret_cast<const float4*>(b0 + k1);
            const float dw0 = d0[cg0];
            const float dw1 = d0[cg1];

            v[it][0] = (bw0.x + dw0) * x0; v[it][1] = (bw0.y + dw0) * x1;
            v[it][2] = (bw0.z + dw0) * x2; v[it][3] = (bw0.w + dw0) * x3;
            v[it][4] = (bw1.x + dw1) * x4; v[it][5] = (bw1.y + dw1) * x5;
            v[it][6] = (bw1.z + dw1) * x6; v[it][7] = (bw1.w + dw1) * x7;

            if (h1) {
                float p0, p1, p2, p3, p4, p5, p6, p7;
                dfq_load_half4(h1 + k0, p0, p1, p2, p3);
                dfq_load_half4(h1 + k1, p4, p5, p6, p7);
                float4 pb0 = *reinterpret_cast<const float4*>(b1 + k0);
                float4 pb1 = *reinterpret_cast<const float4*>(b1 + k1);
                const float pd0 = d1[cg0];
                const float pd1 = d1[cg1];
                v[it][0] = fmaf(pb0.x + pd0, p0, v[it][0]);
                v[it][1] = fmaf(pb0.y + pd0, p1, v[it][1]);
                v[it][2] = fmaf(pb0.z + pd0, p2, v[it][2]);
                v[it][3] = fmaf(pb0.w + pd0, p3, v[it][3]);
                v[it][4] = fmaf(pb1.x + pd1, p4, v[it][4]);
                v[it][5] = fmaf(pb1.y + pd1, p5, v[it][5]);
                v[it][6] = fmaf(pb1.z + pd1, p6, v[it][6]);
                v[it][7] = fmaf(pb1.w + pd1, p7, v[it][7]);
            }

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

extern "C" void glimmer_dflash_conv_side0_to_qe(
    const void* h_in, const float* dyn, const float* base,
    void* xq, void* xs, float* sx,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_qe_kernel<<<gx, 256, 0, stream>>>(
        (const half*)h_in, dyn, base, (uint2*)xq, (float*)xs, sx, M, m_pad, block_len
    );
}
