#include "dflash/common.cuh"

// DFlash embedding, RMSNorm, FP16 GEMM, grouped conv, and all-5-layer
// context KV store kernels, with their extern "C" entry points
// (moved verbatim from cuda/glimmer_dflash.cu).

// ----------------------------------------------------------------------------
// 1. Raw Embedding Lookup (NO unit RMSNorm!) from Target's Q4RowMatrix
// ----------------------------------------------------------------------------
__global__ void dflash_embd_lookup_raw_kernel(
    const uint8_t* __restrict__ qs,
    const uint32_t* __restrict__ sm,
    const int32_t* __restrict__ tokens,
    half* __restrict__ out,
    int M
) {
    const int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    const int tid = threadIdx.x;
    const int raw_id = tokens[tok_idx];
    const int tok_id = (raw_id >= 0 && raw_id < GL_N_VOCAB) ? raw_id : 0;

    const uint8_t* row_qs = qs + (size_t)tok_id * (GL_N_EMBD / 2);
    const uint32_t* row_sm = sm + (size_t)tok_id * (GL_N_EMBD / GL_GROUP);
    half* dst = out + (size_t)tok_idx * GL_N_EMBD;

    for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
        const int g = (i * 2) >> 8;
        const uint32_t sp = row_sm[g];
        const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
        const uint8_t b = row_qs[i];
        const float v0 = sf.x * (float)(b & 0x0F) - sf.y;
        const float v1 = sf.x * (float)(b >> 4)   - sf.y;
        reinterpret_cast<half2*>(dst)[i] = __floats2half2_rn(v0, v1);
    }
}

// ----------------------------------------------------------------------------
// 2. Fast RMSNorm (half -> half, eps=1e-5, K=6656)
// ----------------------------------------------------------------------------
__global__ void dflash_rmsnorm_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int M, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)t * GL_N_EMBD;
    half* dst = out + (size_t)t * GL_N_EMBD;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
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
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

// ----------------------------------------------------------------------------
// 2B. Non-Anchor RMSNorm (half -> half, skips every anchor row `t % block_len == 0`!)
//     Saves 12.5%-25% of selector_hidden + lm_head + topk on all B >= 2!
// ----------------------------------------------------------------------------
__global__ void dflash_rmsnorm_non_anchor_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int batch_size, int block_len, float eps
) {
    const int out_idx = blockIdx.x;
    const int slots_per_seq = block_len - 1;
    if (out_idx >= batch_size * slots_per_seq) return;
    const int b = out_idx / slots_per_seq;
    const int e = out_idx % slots_per_seq;
    const int src_t = b * block_len + 1 + e;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)src_t * GL_N_EMBD;
    half* dst = out + (size_t)out_idx * GL_N_EMBD;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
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
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

// ----------------------------------------------------------------------------
// 3. Full-82-SM Tensor-Core FP16 GEMM for conv_proj [1664, 6656] & selector_hidden [256, 6656]!
//    Grid: (ceil(M / 16), ceil(rows / 16)), Block: 128 threads = 4 warps splitting K!
//    For conv_proj (1664 rows): 104 CTAs -> 100% of 82 SMs saturated!
//    Each warp processes K = warp*32, warp*32 + 128, ... then merges 4 warps in tiny SMEM!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
dflash_f16_tc_gemm_kernel(
    const half* __restrict__ W,
    const half* __restrict__ X,
    float* __restrict__ Y,
    int M, int rows, int cols
) {
    const int t_blk = blockIdx.x * 16;
    const int r_blk = blockIdx.y * 16;
    const int tid   = threadIdx.x; // 0..127
    const int warp  = tid >> 5;    // 0..3 -> splits K!
    const int lane  = tid & 31;
    const int r     = lane >> 2;   // 0..7
    const int c     = lane & 3;    // 0..3

    __shared__ half s_X[4][16][32 + 8];
    __shared__ half s_W[4][16][32 + 8];

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    for (int k_base = warp * 32; k_base < cols; k_base += 128) {
        // Each warp (32 lanes) loads 16x32 = 512 halfs = 128 uint2 -> 4 uint2/lane (ZERO __syncthreads()!)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane; // 0..127
            const int ri  = idx >> 3;       // 0..15
            const int ki  = (idx & 7) << 2; // 0..28
            const int gt  = t_blk + ri;
            const int gr  = r_blk + ri;
            *reinterpret_cast<uint2*>(&s_X[warp][ri][ki]) = (gt < M)
                ? *reinterpret_cast<const uint2*>(X + (size_t)gt * cols + k_base + ki)
                : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&s_W[warp][ri][ki]) = (gr < rows)
                ? *reinterpret_cast<const uint2*>(W + (size_t)gr * cols + k_base + ki)
                : make_uint2(0, 0);
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int dk = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r][dk + 2 * c]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r + 8][dk + 2 * c]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r][dk + 2 * c + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r + 8][dk + 2 * c + 8]);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r][dk + 2 * c]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r][dk + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
            );

            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r + 8][dk + 2 * c]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r + 8][dk + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
            );
        }
        __syncwarp();
    }

    // Reduce across 4 K-split warps ONCE in tiny 4 KB SMEM!
    __shared__ float s_out[4][16][16];
    s_out[warp][r][2 * c]         = d00;
    s_out[warp][r][2 * c + 1]     = d01;
    s_out[warp][r + 8][2 * c]     = d02;
    s_out[warp][r + 8][2 * c + 1] = d03;
    s_out[warp][r][8 + 2 * c]     = d10;
    s_out[warp][r][8 + 2 * c + 1] = d11;
    s_out[warp][r + 8][8 + 2 * c]     = d12;
    s_out[warp][r + 8][8 + 2 * c + 1] = d13;
    __syncthreads();

    // 128 threads write 256 outputs (2 outputs per thread)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 128 + tid;
        const int ri = idx >> 4; // 0..15
        const int ti = idx & 15; // 0..15
        const int gr = r_blk + ri;
        const int gt = t_blk + ti;
        if (gr < rows && gt < M) {
            Y[(size_t)gt * rows + gr] = s_out[0][ri][ti] + s_out[1][ri][ti] + s_out[2][ri][ti] + s_out[3][ri][ti];
        }
    }
}

// ----------------------------------------------------------------------------
// 4A. Fused Dynamic Grouped Conv (side = 0) -> Directly Quantized to Q8G256!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void df_load_half4(const half* ptr, float& f0, float& f1, float& f2, float& f3) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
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
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            const int cg0 = k0 >> 4;
            const int cg1 = k1 >> 4;

            float x0, x1, x2, x3, x4, x5, x6, x7;
            df_load_half4(h0 + k0, x0, x1, x2, x3);
            df_load_half4(h0 + k1, x4, x5, x6, x7);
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
                df_load_half4(h1 + k0, p0, p1, p2, p3);
                df_load_half4(h1 + k1, p4, p5, p6, p7);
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

// ----------------------------------------------------------------------------
// 4A2. Fused Dynamic Grouped Conv (side = 0) -> Directly Quantized to IQ8
//      (xq uint2 + sx32 f32 + xsum16 short4), for StdQ4K `glimmer_iq_matmul`.
//      Mirrors `dflash_conv_side0_to_q8_kernel`'s conv math and lane mapping,
//      then quantizes exactly like `quantize_group256_to_iq8` in
//      cuda/iq/iq_quant.cuh (per-32 amax via __shfl_xor 1/2, same xq/sx32/
//      xsum16 layouts). Each conv output is first rounded through f16 exactly
//      as `dflash_conv_side1_add_kernel` + `glimmer_iq_quant_half` do, so the
//      fused result is bit-exact with the unfused memset + conv_side1_add +
//      quant_half path while writing no intermediate f16 buffer.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void df_quantize_32_to_iq8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    int g, int tok, int M, int m_pad,
    uint2* __restrict__ xq, float* __restrict__ sx32, short4* __restrict__ xsum16
) {
    const int lane = threadIdx.x & 31;
    const int kc = lane >> 2;
    const int c = lane & 3;
    const int g32 = g * 8 + kc;

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float sx = amax * (1.0f / 127.0f);
    const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = (int)clamp_s8(__float2int_rn(v0 * inv_sx));
    const int q1 = (int)clamp_s8(__float2int_rn(v1 * inv_sx));
    const int q2 = (int)clamp_s8(__float2int_rn(v2 * inv_sx));
    const int q3 = (int)clamp_s8(__float2int_rn(v3 * inv_sx));
    const int q4 = (int)clamp_s8(__float2int_rn(v4 * inv_sx));
    const int q5 = (int)clamp_s8(__float2int_rn(v5 * inv_sx));
    const int q6 = (int)clamp_s8(__float2int_rn(v6 * inv_sx));
    const int q7 = (int)clamp_s8(__float2int_rn(v7 * inv_sx));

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

__global__ void dflash_conv_side0_to_iq8_kernel(
    const half* __restrict__ h_in,
    const float* __restrict__ dyn,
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
                if (M == 1) {
                    xq[(size_t)g32 * 4 + c] = make_uint2(0, 0);
                } else {
                    xq[((size_t)g32 * total_nt + nt) * 32 + ((r << 2) | c)] = make_uint2(0, 0);
                }
            }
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
            df_load_half4(h0 + k0, x0, x1, x2, x3);
            df_load_half4(h0 + k1, x4, x5, x6, x7);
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
                df_load_half4(h1 + k0, p0, p1, p2, p3);
                df_load_half4(h1 + k1, p4, p5, p6, p7);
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

            // Preserve the unfused path's f16 intermediate rounding (what
            // conv_side1_add stored before quant_half read it back).
            float2 r0 = __half22float2(__floats2half2_rn(v[it][0], v[it][1]));
            float2 r1 = __half22float2(__floats2half2_rn(v[it][2], v[it][3]));
            float2 r2 = __half22float2(__floats2half2_rn(v[it][4], v[it][5]));
            float2 r3 = __half22float2(__floats2half2_rn(v[it][6], v[it][7]));
            v[it][0] = r0.x; v[it][1] = r0.y; v[it][2] = r1.x; v[it][3] = r1.y;
            v[it][4] = r2.x; v[it][5] = r2.y; v[it][6] = r3.x; v[it][7] = r3.y;
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            df_quantize_32_to_iq8(
                v[it][0], v[it][1], v[it][2], v[it][3],
                v[it][4], v[it][5], v[it][6], v[it][7],
                g, t, M, m_pad, xq, sx32, xsum16);
        }
    }
}

// ----------------------------------------------------------------------------
// 4B. Fused Dynamic Grouped Conv (side = 1) + Residual Add into residual[M, 6656]!
// (4A2 conv_side0_to_iq8 is inserted above this section.)
// ----------------------------------------------------------------------------
__global__ void dflash_conv_side1_add_kernel(
    const half* __restrict__ delta,
    const float* __restrict__ dyn,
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
    const float* d0 = dyn + (size_t)t * DF_CONV_DYN + 2 * DF_CONV_NGRP;
    const float* d1 = d0 + DF_CONV_NGRP;
    const float* b0 = base + 2 * GL_N_EMBD;
    const float* b1 = base + 3 * GL_N_EMBD;
    half* dst = residual + (size_t)t * GL_N_EMBD;

    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        const int cg = i >> 4;
        float2 x = __half22float2(*reinterpret_cast<const half2*>(h0 + i));
        float2 bw = *reinterpret_cast<const float2*>(b0 + i);
        const float dw = d0[cg];
        float v0 = (bw.x + dw) * x.x;
        float v1 = (bw.y + dw) * x.y;
        if (h1) {
            float2 p = __half22float2(*reinterpret_cast<const half2*>(h1 + i));
            float2 pb = *reinterpret_cast<const float2*>(b1 + i);
            const float pd = d1[cg];
            v0 = fmaf(pb.x + pd, p.x, v0);
            v1 = fmaf(pb.y + pd, p.y, v1);
        }
        float2 r = __half22float2(*reinterpret_cast<const half2*>(dst + i));
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(r.x + v0, r.y + v1);
    }
}

// ----------------------------------------------------------------------------
// 5. FUSED ALL-5-LAYERS Context KV Injection Store (1 kernel for all 5 layers!)
//    kv_all5: [M, 5 * 2048 = 10240] half, k_norms_all5: [5, 128] f32
// ----------------------------------------------------------------------------
__global__ void dflash_ctx_kv_store_all5_kernel(
    const half* __restrict__ kv_all5,      // [M, 10240]
    const float* __restrict__ k_norms_all5,// [5, 128]
    const int32_t* __restrict__ pos_a,
    const int32_t* __restrict__ slot_a,
    half* __restrict__ ring_k,
    half* __restrict__ ring_v,
    int M, float rope_base, float rms_eps
) {
    // Grid: (M, 5 * 8 = 40), Block: 64 threads (NeoX pair (tid, tid+64))
    const int t    = blockIdx.x;
    const int item = blockIdx.y; // 0..39
    const int il   = item >> 3;  // 0..4
    const int hkv  = item & 7;   // 0..7
    const int tid  = threadIdx.x;
    if (t >= M) return;

    const int slot = slot_a[t];
    if (slot < 0) return;
    const int pos = pos_a[t];
    const int rpos = pos % DF_RING_CAP;

    const half* row = kv_all5 + (size_t)t * 10240 + (size_t)il * 2048;
    const half* k_src = row + hkv * 128;
    const half* v_src = row + 1024 + hkv * 128;
    const float* kn = k_norms_all5 + il * 128;

    float k0 = __half2float(k_src[tid]);
    float k1 = __half2float(k_src[tid + 64]);
    float ss = k0 * k0 + k1 * k1;
    __shared__ float wsum[2];
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
    k0 = k0 * inv * kn[tid];
    k1 = k1 * inv * kn[tid + 64];

    float s, c;
    glimmer_rope_sincos(pos, tid, rope_base, s, c);

    const size_t dst_off = (((size_t)slot * DF_N_LAYER + il) * DF_RING_CAP + rpos) * DF_KV_DIM + hkv * 128;
    ring_k[dst_off + tid]      = __float2half(k0 * c - k1 * s);
    ring_k[dst_off + tid + 64] = __float2half(k0 * s + k1 * c);
    ring_v[dst_off + tid]      = v_src[tid];
    ring_v[dst_off + tid + 64] = v_src[tid + 64];
}

extern "C" void glimmer_dflash_embd_raw(
    const void* qs, const void* sm, const int32_t* tokens, void* out, int M, cudaStream_t stream
) {
    dflash_embd_lookup_raw_kernel<<<M, 256, 0, stream>>>(
        (const uint8_t*)qs, (const uint32_t*)sm, tokens, (half*)out, M
    );
}

extern "C" void glimmer_dflash_rmsnorm_f16(
    const void* X, const float* weight, void* out, int M, float eps, cudaStream_t stream
) {
    dflash_rmsnorm_f16_kernel<<<M, 256, 0, stream>>>((const half*)X, weight, (half*)out, M, eps);
}

extern "C" void glimmer_dflash_rmsnorm_non_anchor_f16(
    const void* X, const float* weight, void* out, int batch_size, int block_len, float eps, cudaStream_t stream
) {
    const int out_rows = batch_size * (block_len - 1);
    dflash_rmsnorm_non_anchor_f16_kernel<<<out_rows, 256, 0, stream>>>(
        (const half*)X, weight, (half*)out, batch_size, block_len, eps
    );
}

extern "C" void glimmer_dflash_f16_gemm(
    const void* W, const void* X, float* Y, int M, int rows, int cols, cudaStream_t stream
) {
    dim3 grid((M + 15) / 16, (rows + 15) / 16);
    dflash_f16_tc_gemm_kernel<<<grid, 128, 0, stream>>>((const half*)W, (const half*)X, Y, M, rows, cols);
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

extern "C" void glimmer_dflash_conv_side0_to_iq8(
    const void* h_in, const float* dyn, const float* base,
    void* xq, float* sx32, void* xsum16,
    int M, int m_pad, int block_len, cudaStream_t stream
) {
    const int gx = (M == 1) ? 1 : m_pad;
    dflash_conv_side0_to_iq8_kernel<<<gx, 256, 0, stream>>>(
        (const half*)h_in, dyn, base, (uint2*)xq, sx32, (short4*)xsum16, M, m_pad, block_len
    );
}

extern "C" void glimmer_dflash_conv_side1_add(
    const void* delta, const float* dyn, const float* base, void* residual,
    int M, int block_len, cudaStream_t stream
) {
    dflash_conv_side1_add_kernel<<<M, 256, 0, stream>>>(
        (const half*)delta, dyn, base, (half*)residual, M, block_len
    );
}

extern "C" void glimmer_dflash_ctx_kv_store_all5(
    const void* kv_all5, const float* k_norms_all5, const int32_t* pos_a, const int32_t* slot_a,
    void* ring_k, void* ring_v, int M, float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 grid(M, DF_N_LAYER * DF_N_HEAD_KV);
    dflash_ctx_kv_store_all5_kernel<<<grid, 64, 0, stream>>>(
        (const half*)kv_all5, k_norms_all5, pos_a, slot_a, (half*)ring_k, (half*)ring_v, M, rope_base, rms_eps
    );
}
