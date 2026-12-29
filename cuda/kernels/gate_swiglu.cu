#include "glimmer_common.cuh"

// Attn-gate and SwiGLU quant kernels (Q8G256 and QE), with their
// extern "C" entry points (moved verbatim from cuda/glimmer_kernels.cu).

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

// WRITE_LORA_X (Slice 2.2b): single-split counterpart of
// gqa16_combine_gate_to_qe_kernel<WRITE_LORA_X>. When true, also store the
// gated output as F16 to lora_x_out [M, GL_Q_DIM] from registers, right
// before QE quantization. When false (lora_x_out == nullptr, Profile 1)
// the `if constexpr` block is compiled out entirely: bit-identical kernel.
template <bool WRITE_LORA_X>
__global__ void attn_gate_mul_to_qe_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad,
    half* __restrict__ lora_x_out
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
        if constexpr (WRITE_LORA_X) {
            half* xo = lora_x_out + (size_t)t * GL_Q_DIM;
            store_half4(xo + k0, v[idx][0], v[idx][1], v[idx][2], v[idx][3]);
            store_half4(xo + k1, v[idx][4], v[idx][5], v[idx][6], v[idx][7]);
        }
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

// WRITE_LORA_X: when true, also write the SwiGLU F16 output [M, GL_N_FF]
// directly from registers/SMEM so ffn_down LoRA skips the standalone
// glimmer_swiglu_f16 launch (52 launches/step eliminated).
template <bool WRITE_LORA_X>
__global__ void swiglu_to_qe_kernel(
    const half* __restrict__ gu,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad,
    half* __restrict__ lora_x_out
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    extern __shared__ half s_swiglu[];
    __shared__ float s_max[16];
    __shared__ float s_inv;

    const half* g_ptr = gu + (size_t)t * GL_GU_DIM;
    const half* u_ptr = g_ptr + GL_N_FF;
    half* xo = WRITE_LORA_X ? (lora_x_out + (size_t)t * GL_N_FF) : nullptr;

    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        load_half4(g_ptr + k0, g0, g1, g2, g3);
        load_half4(g_ptr + k1, g4, g5, g6, g7);
        load_half4(u_ptr + k0, u0, u1, u2, u3);
        load_half4(u_ptr + k1, u4, u5, u6, u7);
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
        if constexpr (WRITE_LORA_X) {
            store_half4(xo + k0, y0, y1, y2, y3);
            store_half4(xo + k1, y4, y5, y6, y7);
        }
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

// WRITE_LORA_X: Q4K-QE mirror of swiglu_to_qe_kernel.
template <bool WRITE_LORA_X>
__global__ void swiglu_to_q4kqe_kernel(
    const half* __restrict__ gu,
    uint2* __restrict__ xq,
    int16_t* __restrict__ xs32,
    float* __restrict__ sx,
    int M, int m_pad,
    half* __restrict__ lora_x_out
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
        zero_tail_token_q4kqe(t, GPS, total_nt, m_pad, M, xq, xs32, sx);
        return;
    }

    extern __shared__ half s_swiglu[];
    __shared__ float s_max[16];
    __shared__ float s_inv;

    const half* g_ptr = gu + (size_t)t * GL_GU_DIM;
    const half* u_ptr = g_ptr + GL_N_FF;
    half* xo = WRITE_LORA_X ? (lora_x_out + (size_t)t * GL_N_FF) : nullptr;

    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        load_half4(g_ptr + k0, g0, g1, g2, g3);
        load_half4(g_ptr + k1, g4, g5, g6, g7);
        load_half4(u_ptr + k0, u0, u1, u2, u3);
        load_half4(u_ptr + k1, u4, u5, u6, u7);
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
        if constexpr (WRITE_LORA_X) {
            store_half4(xo + k0, y0, y1, y2, y3);
            store_half4(xo + k1, y4, y5, y6, y7);
        }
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
        warp_quant_store_group_q4kqe(v, inv, g, t, M, total_nt, m_pad, lane, xq, xs32);
    }
}

template <bool WRITE_LORA_X>
__global__ void gated_to_qe_kernel(
    const half* __restrict__ gated,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad,
    half* __restrict__ lora_x_out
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    extern __shared__ half s_gated[];
    __shared__ float s_max[16];
    __shared__ float s_inv;

    const half* g_ptr = gated + (size_t)t * GL_N_FF;
    half* xo = WRITE_LORA_X ? (lora_x_out + (size_t)t * GL_N_FF) : nullptr;
    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float y0, y1, y2, y3, y4, y5, y6, y7;
        load_half4(g_ptr + k0, y0, y1, y2, y3);
        load_half4(g_ptr + k1, y4, y5, y6, y7);
        store_half4(s_gated + k0, y0, y1, y2, y3);
        store_half4(s_gated + k1, y4, y5, y6, y7);
        if constexpr (WRITE_LORA_X) {
            store_half4(xo + k0, y0, y1, y2, y3);
            store_half4(xo + k1, y4, y5, y6, y7);
        }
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

extern "C" void glimmer_attn_gate_to_qe(
    const void* attn_out, const void* qkvg,
    void* xq, void* xs, float* sx,
    int M, int m_pad, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    if (lora_x_out != nullptr) {
        attn_gate_mul_to_qe_kernel<true><<<gx, 256, 0, stream>>>(
            (const half*)attn_out, (const half*)qkvg, (uint2*)xq, (float*)xs, sx, M, m_pad,
            (half*)lora_x_out
        );
    } else {
        attn_gate_mul_to_qe_kernel<false><<<gx, 256, 0, stream>>>(
            (const half*)attn_out, (const half*)qkvg, (uint2*)xq, (float*)xs, sx, M, m_pad,
            nullptr
        );
    }
}

extern "C" void glimmer_swiglu_to_qe(
    const void* gu, void* xq, void* xs, float* sx,
    int M, int m_pad, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    const size_t smem = (size_t)GL_N_FF * sizeof(half);
    if (lora_x_out != nullptr) {
        swiglu_to_qe_kernel<true><<<gx, 512, smem, stream>>>(
            (const half*)gu, (uint2*)xq, (float*)xs, sx, M, m_pad, (half*)lora_x_out
        );
    } else {
        swiglu_to_qe_kernel<false><<<gx, 512, smem, stream>>>(
            (const half*)gu, (uint2*)xq, (float*)xs, sx, M, m_pad, nullptr
        );
    }
}

extern "C" void glimmer_swiglu_to_q4kqe(
    const void* gu, void* xq, int16_t* xs32, float* sx,
    int M, int m_pad, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    const size_t smem = (size_t)GL_N_FF * sizeof(half);
    if (lora_x_out != nullptr) {
        swiglu_to_q4kqe_kernel<true><<<gx, 512, smem, stream>>>(
            (const half*)gu, (uint2*)xq, xs32, sx, M, m_pad, (half*)lora_x_out
        );
    } else {
        swiglu_to_q4kqe_kernel<false><<<gx, 512, smem, stream>>>(
            (const half*)gu, (uint2*)xq, xs32, sx, M, m_pad, nullptr
        );
    }
}

extern "C" void glimmer_swiglu_gated_to_qe(
    const void* gated, void* xq, void* xs, float* sx,
    int M, int m_pad, void* lora_x_out, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    const size_t smem = (size_t)GL_N_FF * sizeof(half);
    if (lora_x_out != nullptr) {
        gated_to_qe_kernel<true><<<gx, 512, smem, stream>>>(
            (const half*)gated, (uint2*)xq, (float*)xs, sx, M, m_pad, (half*)lora_x_out
        );
    } else {
        gated_to_qe_kernel<false><<<gx, 512, smem, stream>>>(
            (const half*)gated, (uint2*)xq, (float*)xs, sx, M, m_pad, nullptr
        );
    }
}
