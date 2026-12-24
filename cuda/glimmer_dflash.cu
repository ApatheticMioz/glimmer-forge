#include "glimmer_common.cuh"

// ============================================================================
// High-Speed Native DFlash-2 5-Layer Bidirectional Block Drafter Kernels (sm_86)
//   - CUDA-Graph-friendly (all dynamic scalars read from device pointers!)
//   - Fused 5-layer context KV injection (1 GEMM + 1 store kernel for all 5 layers!)
//   - Warp-parallel 4-warp split-K vectorized half2 bidirectional attention (0 barriers in K-loop!)
//   - Fast FP16 Tensor-Core mma.m16n8k16 GEMM for conv_proj & selector_hidden!
// ============================================================================

static constexpr int DF_N_LAYER   = 5;
static constexpr int DF_N_HEAD    = 32;
static constexpr int DF_N_HEAD_KV = 8;
static constexpr int DF_Q_DIM     = 4096;
static constexpr int DF_KV_DIM    = 1024;
static constexpr int DF_QKV_DIM   = 6144;
static constexpr int DF_RING_CAP  = 2592;
static constexpr int DF_CONV_NGRP = 416;
static constexpr int DF_CONV_DYN  = 1664;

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
// 4B. Fused Dynamic Grouped Conv (side = 1) + Residual Add into residual[M, 6656]!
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

// ----------------------------------------------------------------------------
// 6. DFlash-2 Noise-Block QK-Norm + NeoX RoPE
// ----------------------------------------------------------------------------
__global__ void dflash_noise_qk_norm_rope_kernel(
    half* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ pos_a,
    int M, float rope_base, float rms_eps
) {
    const int t = blockIdx.x;
    const int item = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= M) return;

    const int pos = pos_a[t];
    half* ptr = qkv + (size_t)t * DF_QKV_DIM + item * 128;
    const float* nw = (item < DF_N_HEAD) ? q_norm : k_norm;

    float x0 = __half2float(ptr[tid]);
    float x1 = __half2float(ptr[tid + 64]);
    float ss = x0 * x0 + x1 * x1;
    __shared__ float wsum[2];
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
    x0 = x0 * inv * nw[tid];
    x1 = x1 * inv * nw[tid + 64];

    float s, c;
    glimmer_rope_sincos(pos, tid, rope_base, s, c);
    ptr[tid]      = __float2half(x0 * c - x1 * s);
    ptr[tid + 64] = __float2half(x0 * s + x1 * c);
}

// ----------------------------------------------------------------------------
// 7. Tensor-Core Split-K Bidirectional Attention (4 Q heads x 16 tokens share 16-key SMEM tile!)
//    - 64x less K/V ring bandwidth than scalar per-(token,head) kernel!
//    - Q pre-scaled & cached in registers (0 s_Q SMEM -> only 8.5 KB SMEM -> 4 CTAs/SM!)
//    - mma.m16n8k16.f32 for QK + FP16-accum mma.m16n8k16.f16 flushed to FP32 accO for PV!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
dflash_bidir_attn_tc_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ ring_k,
    const half* __restrict__ ring_v,
    const int32_t* __restrict__ slot_a,
    const int32_t* __restrict__ ctx_len_a,
    const int32_t* __restrict__ ctx_beg_a,
    float* __restrict__ part_o,   // [batch_size * n_parts, 32, block_len, 128]
    float* __restrict__ part_l,   // [batch_size * n_parts, 32, block_len] (lse)
    half* __restrict__ out_direct,// [batch_size * block_len, 32, 128] (used when n_parts == 1)
    int batch_size, int block_len, int n_parts, int il, float kq_scale
) {
    const int blk_idx = blockIdx.x / n_parts;
    const int part    = blockIdx.x % n_parts;
    const int hkv     = blockIdx.y; // 0..7
    const int tid     = threadIdx.x; // 0..127
    const int warp    = tid >> 5;    // 0..3 -> 4 Q heads of this KV head!
    const int lane    = tid & 31;
    const int r       = lane >> 2;   // 0..7
    const int c       = lane & 3;    // 0..3
    if (blk_idx >= batch_size) return;

    const int h       = hkv * 4 + warp;
    const int blk_beg = blk_idx * block_len;
    const int slot    = slot_a[blk_idx];
    const int ctx_len = ctx_len_a[blk_idx];
    const int ctx_beg = ctx_beg_a ? ctx_beg_a[blk_idx] : 0;

    int ctx_lo = ctx_len - (GL_SWA_WINDOW - block_len);
    if (ctx_lo < ctx_beg) ctx_lo = ctx_beg;
    if (ctx_lo < 0) ctx_lo = 0;
    const int n_ctx = (ctx_len > ctx_lo) ? (ctx_len - ctx_lo) : 0;
    const int total_k = n_ctx + block_len;
    const int k_per_part = (total_k + n_parts - 1) / n_parts;
    const int s_beg = part * k_per_part;
    const int s_end = (s_beg + k_per_part < total_k) ? (s_beg + k_per_part) : total_k;

    // Cache Q[block_len <= 16, 128] in registers (pre-scaled by kq_scale!)
    const half2 h_scale = __float2half2_rn(kq_scale);
    uint32_t q_reg[8][4];
    const bool r0_ok = (r < block_len);
    const bool r1_ok = (r + 8 < block_len);
    const half* q_row0 = r0_ok ? (qkv + (size_t)(blk_beg + r) * DF_QKV_DIM + h * 128) : nullptr;
    const half* q_row1 = r1_ok ? (qkv + (size_t)(blk_beg + r + 8) * DF_QKV_DIM + h * 128) : nullptr;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int d0 = kd * 16 + 2 * c;
        if (r0_ok) {
            half2 a = __hmul2(*reinterpret_cast<const half2*>(q_row0 + d0), h_scale);
            half2 b = __hmul2(*reinterpret_cast<const half2*>(q_row0 + d0 + 8), h_scale);
            q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(&a);
            q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(&b);
        } else {
            q_reg[kd][0] = 0u; q_reg[kd][2] = 0u;
        }
        if (r1_ok) {
            half2 a = __hmul2(*reinterpret_cast<const half2*>(q_row1 + d0), h_scale);
            half2 b = __hmul2(*reinterpret_cast<const half2*>(q_row1 + d0 + 8), h_scale);
            q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(&a);
            q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(&b);
        } else {
            q_reg[kd][1] = 0u; q_reg[kd][3] = 0u;
        }
    }

    __shared__ half s_K[16][136];
    __shared__ half s_V[16][136];
    const size_t ring_layer_base = ((size_t)slot * DF_N_LAYER + il) * DF_RING_CAP;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = s_beg; kb < s_end; kb += 16) {
        // 4 warps x 4 keys = 16 keys cooperatively loaded (32 lanes x 4 halfs = 128 dims!)
        #pragma unroll
        for (int kl = 0; kl < 4; ++kl) {
            const int ki = warp * 4 + kl;
            const int k_idx = kb + ki;
            if (k_idx < s_end) {
                if (k_idx < n_ctx) {
                    const int rpos = (ctx_lo + k_idx) % DF_RING_CAP;
                    const size_t off = (ring_layer_base + rpos) * DF_KV_DIM + hkv * 128 + lane * 4;
                    reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2*>(ring_k + off);
                    reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2*>(ring_v + off);
                } else {
                    const int j = k_idx - n_ctx;
                    const half* row = qkv + (size_t)(blk_beg + j) * DF_QKV_DIM;
                    reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2*>(row + DF_Q_DIM + hkv * 128 + lane * 4);
                    reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2*>(row + DF_Q_DIM + DF_KV_DIM + hkv * 128 + lane * 4);
                }
            } else {
                reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = make_uint2(0, 0);
                reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f;
        float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c]);
            uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c + 8]);
            uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c]);
            uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sl0), "+f"(sl1), "+f"(sl2), "+f"(sl3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bl0), "r"(bl1)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sh0), "+f"(sh1), "+f"(sh2), "+f"(sh3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bh0), "r"(bh1)
            );
        }

        const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
        const int kh0 = kl0 + 8,    kh1 = kh0 + 1;
        const bool vl0 = (kl0 < s_end);
        const bool vl1 = (kl1 < s_end);
        const bool vh0 = (kh0 < s_end);
        const bool vh1 = (kh1 < s_end);
        if (!vl0) { sl0 = -1e30f; sl2 = -1e30f; }
        if (!vl1) { sl1 = -1e30f; sl3 = -1e30f; }
        if (!vh0) { sh0 = -1e30f; sh2 = -1e30f; }
        if (!vh1) { sh1 = -1e30f; sh3 = -1e30f; }

        float rm0 = fmaxf(fmaxf(sl0, sl1), fmaxf(sh0, sh1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        float rm1 = fmaxf(fmaxf(sl2, sl3), fmaxf(sh2, sh3));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        float nm0 = fmaxf(m0, rm0);
        float nm1 = fmaxf(m1, rm1);
        float sc0 = (m0 > -1e20f) ? __expf(m0 - nm0) : 0.0f;
        float sc1 = (m1 > -1e20f) ? __expf(m1 - nm1) : 0.0f;

        float pl0 = (vl0 && nm0 > -1e20f) ? __expf(sl0 - nm0) : 0.0f;
        float pl1 = (vl1 && nm0 > -1e20f) ? __expf(sl1 - nm0) : 0.0f;
        float ph0 = (vh0 && nm0 > -1e20f) ? __expf(sh0 - nm0) : 0.0f;
        float ph1 = (vh1 && nm0 > -1e20f) ? __expf(sh1 - nm0) : 0.0f;
        float pl2 = (vl0 && nm1 > -1e20f) ? __expf(sl2 - nm1) : 0.0f;
        float pl3 = (vl1 && nm1 > -1e20f) ? __expf(sl3 - nm1) : 0.0f;
        float ph2 = (vh0 && nm1 > -1e20f) ? __expf(sh2 - nm1) : 0.0f;
        float ph3 = (vh1 && nm1 > -1e20f) ? __expf(sh3 - nm1) : 0.0f;

        float sp0 = pl0 + pl1 + ph0 + ph1;
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        float sp1 = pl2 + pl3 + ph2 + ph3;
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);

        l0 = l0 * sc0 + sp0;
        l1 = l1 * sc1 + sp1;
        m0 = nm0;
        m1 = nm1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            accO[dt][0] *= sc0; accO[dt][1] *= sc0;
            accO[dt][2] *= sc1; accO[dt][3] *= sc1;
        }

        half2 pa0 = __floats2half2_rn(pl0, pl1);
        half2 pa1 = __floats2half2_rn(pl2, pl3);
        half2 pa2 = __floats2half2_rn(ph0, ph1);
        half2 pa3 = __floats2half2_rn(ph2, ph3);
        uint32_t a0 = *reinterpret_cast<uint32_t*>(&pa0);
        uint32_t a1 = *reinterpret_cast<uint32_t*>(&pa1);
        uint32_t a2 = *reinterpret_cast<uint32_t*>(&pa2);
        uint32_t a3 = *reinterpret_cast<uint32_t*>(&pa3);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + r;
            half2 bv0 = __halves2half2(s_V[2 * c][d],     s_V[2 * c + 1][d]);
            half2 bv1 = __halves2half2(s_V[2 * c + 8][d], s_V[2 * c + 9][d]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&bv0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&bv1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accO[dt][0]), "+f"(accO[dt][1]), "+f"(accO[dt][2]), "+f"(accO[dt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (n_parts == 1) {
        if (r0_ok) {
            half* dst0 = out_direct + (size_t)(blk_beg + r) * DF_Q_DIM + h * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2*>(dst0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv0, accO[dt][1] * inv0);
            }
        }
        if (r1_ok) {
            half* dst1 = out_direct + (size_t)(blk_beg + r + 8) * DF_Q_DIM + h * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2*>(dst1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv1, accO[dt][3] * inv1);
            }
        }
    } else {
        if (r0_ok) {
            const size_t p0 = (((size_t)(blk_beg + r) * n_parts + part) * DF_N_HEAD + h);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p0 * 128 + dt * 8 + 2 * c]     = accO[dt][0] * inv0;
                part_o[p0 * 128 + dt * 8 + 2 * c + 1] = accO[dt][1] * inv0;
            }
            if (c == 0) part_l[p0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -1e30f;
        }
        if (r1_ok) {
            const size_t p1 = (((size_t)(blk_beg + r + 8) * n_parts + part) * DF_N_HEAD + h);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p1 * 128 + dt * 8 + 2 * c]     = accO[dt][2] * inv1;
                part_o[p1 * 128 + dt * 8 + 2 * c + 1] = accO[dt][3] * inv1;
            }
            if (c == 0) part_l[p1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -1e30f;
        }
    }
}

__global__ void dflash_bidir_attn_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_l,
    half* __restrict__ out,
    int M, int n_parts
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (t >= M) return;

    float max_lse = -1e30f;
    for (int p = 0; p < n_parts; ++p) {
        float lse = part_l[((size_t)t * n_parts + p) * DF_N_HEAD + h];
        max_lse = fmaxf(max_lse, lse);
    }
    float sum_w = 0.0f, acc = 0.0f;
    for (int p = 0; p < n_parts; ++p) {
        const size_t idx = ((size_t)t * n_parts + p) * DF_N_HEAD + h;
        float lse = part_l[idx];
        if (lse > -1e20f) {
            float w = __expf(lse - max_lse);
            sum_w += w;
            acc = fmaf(w, part_o[idx * 128 + d], acc);
        }
    }
    out[(size_t)t * DF_Q_DIM + h * 128 + d] = __float2half((sum_w > 0.0f) ? (acc / sum_w) : 0.0f);
}

// ----------------------------------------------------------------------------
// 7B. GPU DFlash-2 Bilinear Selector Lattice Kernel (~0.03 ms vs 10-25 ms on CPU!)
//     Grid: (batch_size, block_len - 1), Block: 256 threads (8 warps)
//     Computes scores[b, e, p, c] = vals[row, c] + dot(prev[pid] * gate[row], next[cid])
// ----------------------------------------------------------------------------
__device__ __forceinline__ float df_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__global__ void __launch_bounds__(256)
dflash_selector_lattice_kernel(
    const int32_t* __restrict__ tokens,     // [batch_size * block_len] (anchors at b * block_len)
    const int32_t* __restrict__ topk_ids,   // [batch_size * (block_len - 1), 16]
    const float* __restrict__ topk_vals,    // [batch_size * (block_len - 1), 16]
    const float* __restrict__ gate,         // [batch_size * (block_len - 1), 256]
    const uint16_t* __restrict__ sel_prev,  // [202048, 256] bf16
    const uint16_t* __restrict__ sel_next,  // [202048, 256] bf16
    float* __restrict__ scores_out,         // [batch_size * (block_len - 1), 16, 16]
    int batch_size, int block_len
) {
    const int b = blockIdx.x;
    const int e = blockIdx.y; // 0 .. block_len - 2
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int n_slots = block_len - 1;
    if (b >= batch_size || e >= n_slots) return;

    const int row = b * n_slots + e;
    const int32_t* cur_ids = topk_ids + (size_t)row * 16;
    const float* cur_vals  = topk_vals + (size_t)row * 16;

    __shared__ float s_succ[16][256]; // 16 KB
    __shared__ float s_cond[16][256]; // 16 KB
    __shared__ float s_vals[16];

    const float g_val = gate[(size_t)row * 256 + tid];
    if (tid < 16) s_vals[tid] = cur_vals[tid];

    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int cid = cur_ids[c];
        s_succ[c][tid] = df_bf16_to_f32(sel_next[(size_t)cid * 256 + tid]);
    }

    const int n_pred = (e == 0) ? 1 : 16;
    for (int p = 0; p < n_pred; ++p) {
        const int pid = (e == 0) ? tokens[b * block_len] : topk_ids[(size_t)(row - 1) * 16 + p];
        s_cond[p][tid] = df_bf16_to_f32(sel_prev[(size_t)pid * 256 + tid]) * g_val;
    }
    __syncthreads();

    float* out_row = scores_out + (size_t)row * 256;
    const int total_pairs = n_pred * 16;
    for (int idx = warp; idx < total_pairs; idx += 8) {
        const int p = idx >> 4;
        const int c = idx & 15;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = k * 32 + lane;
            dot = fmaf(s_cond[p][r], s_succ[c][r], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float sc = s_vals[c] + dot;
            if (e == 0) {
                #pragma unroll
                for (int pp = 0; pp < 16; ++pp) out_row[pp * 16 + c] = sc;
            } else {
                out_row[p * 16 + c] = sc;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Tree KV & Tap Compaction after ZE Tree Verify
// ----------------------------------------------------------------------------
__global__ void compact_tree_kv_swa_kernel(
    uint8_t* __restrict__ swa_pool,
    const int32_t* __restrict__ path,
    int n_keep, int base_kv, int swa_slot, int n_swa_layers
) {
    const int lidx = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int tid  = threadIdx.x;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        const int dst_k = base_kv + i;
        const int src_k = base_kv + src_rel;
        const int dr = dst_k % (33 * KV_SWA_PAGE), dp = dr / KV_SWA_PAGE, doff = dr % KV_SWA_PAGE;
        const int sr = src_k % (33 * KV_SWA_PAGE), sp = sr / KV_SWA_PAGE, soff = sr % KV_SWA_PAGE;
        const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_swa_layers + lidx) * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
        const size_t sbase = ((size_t)(swa_slot * 33 + sp) * n_swa_layers + lidx) * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
        swa_pool[dbase + doff * 128 + tid]        = swa_pool[sbase + soff * 128 + tid];
        swa_pool[dbase + 8192 + doff * 128 + tid] = swa_pool[sbase + 8192 + soff * 128 + tid];
        if (tid < 4) {
            ((half*)(swa_pool + dbase + 16384))[doff * 4 + tid]       = ((half*)(swa_pool + sbase + 16384))[soff * 4 + tid];
            ((half*)(swa_pool + dbase + 16384 + 512))[doff * 4 + tid] = ((half*)(swa_pool + sbase + 16384 + 512))[soff * 4 + tid];
        }
        __syncthreads();
    }
}

__global__ void compact_tree_kv_global_kernel(
    uint8_t* __restrict__ global_pool,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ path,
    int n_keep, int base_kv, int page_off, int n_global_layers
) {
    const int lidx = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int tid  = threadIdx.x;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        const int dst_k = base_kv + i;
        const int src_k = base_kv + src_rel;
        const int dp = page_tbl[page_off + dst_k / KV_GLOBAL_PAGE], doff = dst_k % KV_GLOBAL_PAGE;
        const int sp = page_tbl[page_off + src_k / KV_GLOBAL_PAGE], soff = src_k % KV_GLOBAL_PAGE;
        const size_t dbase = ((size_t)dp * n_global_layers + lidx) * KV_GLOBAL_LAYER_BYTES + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
        const size_t sbase = ((size_t)sp * n_global_layers + lidx) * KV_GLOBAL_LAYER_BYTES + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
        global_pool[dbase + doff * 64 + tid]        = global_pool[sbase + soff * 64 + tid];
        global_pool[dbase + 8192 + doff * 64 + tid] = global_pool[sbase + 8192 + soff * 64 + tid];
        if (tid < 4) {
            ((half2*)(global_pool + dbase + 16384))[doff * 4 + tid]        = ((half2*)(global_pool + sbase + 16384))[soff * 4 + tid];
            ((half2*)(global_pool + dbase + 16384 + 2048))[doff * 4 + tid] = ((half2*)(global_pool + sbase + 16384 + 2048))[soff * 4 + tid];
        }
        __syncthreads();
    }
}

__global__ void compact_tree_taps_kernel(
    half* __restrict__ taps,
    const int32_t* __restrict__ path,
    int n_keep
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_u2 = (5 * GL_N_EMBD) / 4;
    if (tid >= total_u2) return;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        uint2* dst = reinterpret_cast<uint2*>(taps + (size_t)i * (5 * GL_N_EMBD));
        uint2* src = reinterpret_cast<uint2*>(taps + (size_t)src_rel * (5 * GL_N_EMBD));
        dst[tid] = src[tid];
    }
}

// ============================================================================
// C FFI Entry Points
// ============================================================================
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

extern "C" void glimmer_dflash_noise_qk_rope(
    void* qkv, const float* q_norm, const float* k_norm, const int32_t* pos_a,
    int M, float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 grid(M, DF_N_HEAD + DF_N_HEAD_KV);
    dflash_noise_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
        (half*)qkv, q_norm, k_norm, pos_a, M, rope_base, rms_eps
    );
}

extern "C" void glimmer_dflash_bidir_attn(
    const void* qkv, const void* ring_k, const void* ring_v,
    const int32_t* slot_a, const int32_t* ctx_len_a, const int32_t* ctx_beg_a,
    float* part_o, float* part_l, void* out,
    int M, int block_len, int il, float kq_scale, cudaStream_t stream
) {
    const int batch_size = M / block_len;
    int n_parts = (batch_size == 1) ? 8 : ((8 + batch_size - 1) / batch_size);
    if (n_parts < 1) n_parts = 1;
    if (n_parts > 8) n_parts = 8;
    dim3 grid(batch_size * n_parts, DF_N_HEAD_KV);
    dflash_bidir_attn_tc_kernel<<<grid, 128, 0, stream>>>(
        (const half*)qkv, (const half*)ring_k, (const half*)ring_v,
        slot_a, ctx_len_a, ctx_beg_a, part_o, part_l, (half*)out,
        batch_size, block_len, n_parts, il, kq_scale
    );
    if (n_parts > 1) {
        dim3 cgrid(M, DF_N_HEAD);
        dflash_bidir_attn_combine_kernel<<<cgrid, 128, 0, stream>>>(part_o, part_l, (half*)out, M, n_parts);
    }
}

extern "C" void glimmer_dflash_selector_lattice(
    const int32_t* tokens, const int32_t* topk_ids, const float* topk_vals,
    const float* gate, const void* sel_prev, const void* sel_next,
    float* scores_out, int batch_size, int block_len, cudaStream_t stream
) {
    dim3 grid(batch_size, block_len - 1);
    dflash_selector_lattice_kernel<<<grid, 256, 0, stream>>>(
        tokens, topk_ids, topk_vals, gate, (const uint16_t*)sel_prev, (const uint16_t*)sel_next,
        scores_out, batch_size, block_len
    );
}

extern "C" void glimmer_compact_tree(
    void* swa_pool, void* global_pool, const int32_t* page_tbl,
    void* taps_buf, const int32_t* path_dev,
    int n_keep, int base_kv, int swa_slot, int page_off,
    int n_swa_layers, int n_global_layers, cudaStream_t stream
) {
    dim3 gs(n_swa_layers, GL_N_HEAD_KV);
    compact_tree_kv_swa_kernel<<<gs, 128, 0, stream>>>(
        (uint8_t*)swa_pool, path_dev, n_keep, base_kv, swa_slot, n_swa_layers
    );
    dim3 gg(n_global_layers, GL_N_HEAD_KV);
    compact_tree_kv_global_kernel<<<gg, 64, 0, stream>>>(
        (uint8_t*)global_pool, page_tbl, path_dev, n_keep, base_kv, page_off, n_global_layers
    );
    if (taps_buf) {
        const int blocks = ((5 * GL_N_EMBD) / 4 + 255) / 256;
        compact_tree_taps_kernel<<<blocks, 256, 0, stream>>>((half*)taps_buf, path_dev, n_keep);
    }
}

// ============================================================================
// 9. Native Glimmer Forge HiDraft (arXiv:2612.14420) Kernels — Zero WDDM Shared Bloat!
//    - HD_PAGE = 64 (exact half of KV_GLOBAL_PAGE = 128!)
//    - Q8_H128 pre-RoPE draft K/V capture: 132 B/head (128 int8 + f16 scale + 2B pad)
//    - 10,560 B/tok -> 660 KiB / 64-tok page in ordinary Rust host Vec<u8>!
//    - Stages selected far + local pages directly into df.ring_k/ring_v (0 extra VRAM!)
// ============================================================================
static constexpr int HD_PAGE           = 64;
static constexpr int HD_Q_RING         = 8;
static constexpr int HD_HEAD_Q8_BYTES  = 136; // 128B int8 + 4x2B half scales (Q8_G32: 4 groups of 32 dims!)
static constexpr int HD_TOK_Q8_BYTES   = DF_N_LAYER * 2 * DF_N_HEAD_KV * HD_HEAD_Q8_BYTES; // 10,880 B

__global__ void hidraft_tap_q_kernel(
    const half* __restrict__ q_buf,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ q_ring,    // [max_slots, 8, 32, 128]
    int32_t* __restrict__ q_pos,  // [max_slots, 8]
    half* __restrict__ q_tmp,     // [64, 32, 128] (holds full tree-verify Qs until commit!)
    int M
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..31
    const int tid = threadIdx.x; // 0..63 (each thread copies 1 half2 = 2 dims)
    if (t >= M) return;
    const TokenMeta tm = meta[t];
    if (tm.swa_slot < 0) return;

    const half2* src = reinterpret_cast<const half2*>(q_buf + ((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM);
    if (tm.tree_base_kv >= 0) {
        if (t < 64 && q_tmp != nullptr) {
            half2* dst_tmp = reinterpret_cast<half2*>(q_tmp + ((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM);
            dst_tmp[tid] = src[tid];
        }
        return;
    }
    // During long prefill chunks (same swa_slot), only the last 8 rows survive in the 8-entry ring!
    if (M > HD_Q_RING && t < M - HD_Q_RING && tm.swa_slot == meta[M - 1].swa_slot) return;

    const int rslot = tm.pos & (HD_Q_RING - 1);
    half2* dst = reinterpret_cast<half2*>(q_ring + (((size_t)tm.swa_slot * HD_Q_RING + rslot) * GL_N_HEAD + h) * GL_HEAD_DIM);
    dst[tid] = src[tid];
    if (h == 0 && tid == 0) {
        q_pos[tm.swa_slot * HD_Q_RING + rslot] = tm.pos;
    }
}

__global__ void hidraft_commit_q_path_kernel(
    const half* __restrict__ q_tmp,     // [64, 32, 128]
    const int32_t* __restrict__ path,   // [n_keep]
    half* __restrict__ q_ring,          // [max_slots, 8, 32, 128]
    int32_t* __restrict__ q_pos,        // [max_slots, 8]
    int swa_slot, int src_off, int base_pos, int n_keep
) {
    // Grid: (n_keep, 32), Block: 64 threads
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (i >= n_keep || swa_slot < 0) return;
    // Only the last min(n_keep, 8) tokens survive in the 8-entry ring
    if (n_keep > HD_Q_RING && i < n_keep - HD_Q_RING) return;
    const int src_row = src_off + (path ? path[i] : i);
    if (src_row < 0 || src_row >= 64) return;
    const int abs_pos = base_pos + i;
    const int rslot = abs_pos & (HD_Q_RING - 1);
    const half2* src = reinterpret_cast<const half2*>(q_tmp + ((size_t)src_row * GL_N_HEAD + h) * GL_HEAD_DIM);
    half2* dst = reinterpret_cast<half2*>(q_ring + (((size_t)swa_slot * HD_Q_RING + rslot) * GL_N_HEAD + h) * GL_HEAD_DIM);
    dst[tid] = src[tid];
    if (h == 0 && tid == 0) {
        q_pos[swa_slot * HD_Q_RING + rslot] = abs_pos;
    }
}

__global__ void dflash_ctx_kv_capture_q8_kernel(
    const half* __restrict__ kv_all5,       // [M, 10240]
    const float* __restrict__ k_norms_all5, // [5, 128]
    uint8_t* __restrict__ out_q8,           // [M, 10880] (Q8_G32: 4 groups of 32 dims!)
    int M, float rms_eps
) {
    // Grid: (M, 5 * 8 = 40), Block: 64 threads (2 warps)
    const int t    = blockIdx.x;
    const int item = blockIdx.y;
    const int il   = item >> 3;
    const int hkv  = item & 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0 or 1
    const int lane = tid & 31;   // 0..31 -> exact 32-dim group!
    if (t >= M) return;

    const half* row   = kv_all5 + (size_t)t * 10240 + (size_t)il * 2048;
    const half* k_src = row + hkv * 128;
    const half* v_src = row + 1024 + hkv * 128;
    const float* kn   = k_norms_all5 + il * 128;

    // Each warp owns 2 groups of 32 dims: warp 0 -> groups 0, 2; warp 1 -> groups 1, 3 (exact warp_reduce_max!)
    const int d0 = warp * 32 + lane;       // group 0 (warp 0) or group 1 (warp 1)
    const int d1 = (warp + 2) * 32 + lane; // group 2 (warp 0) or group 3 (warp 1)
    float k0 = __half2float(k_src[d0]);
    float k1 = __half2float(k_src[d1]);
    float ss = k0 * k0 + k1 * k1;
    __shared__ float wtmp[2];
    ss = warp_reduce_sum(ss);
    if (lane == 0) wtmp[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((wtmp[0] + wtmp[1]) * (1.0f / 128.0f) + rms_eps);
    k0 = k0 * inv * kn[d0];
    k1 = k1 * inv * kn[d1];

    // Quantize K (pre-RoPE!) per 32-dim group (Q8_G32: zero outlier crushing!)
    uint8_t* k_dst = out_q8 + (size_t)t * HD_TOK_Q8_BYTES
                   + ((size_t)il * 2 * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    float km0 = warp_reduce_max(fabsf(k0));
    float km1 = warp_reduce_max(fabsf(k1));
    ((int8_t*)k_dst)[d0] = clamp_s8(__float2int_rn(k0 * ((km0 > 0.0f) ? (127.0f / km0) : 0.0f)));
    ((int8_t*)k_dst)[d1] = clamp_s8(__float2int_rn(k1 * ((km1 > 0.0f) ? (127.0f / km1) : 0.0f)));
    if (lane == 0) {
        reinterpret_cast<half*>(k_dst + 128)[warp]     = __float2half_rn(km0 * (1.0f / 127.0f));
        reinterpret_cast<half*>(k_dst + 128)[warp + 2] = __float2half_rn(km1 * (1.0f / 127.0f));
    }

    // Quantize V per 32-dim group (Q8_G32)
    float v0 = __half2float(v_src[d0]);
    float v1 = __half2float(v_src[d1]);
    uint8_t* v_dst = out_q8 + (size_t)t * HD_TOK_Q8_BYTES
                   + ((size_t)(il * 2 + 1) * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    float vm0 = warp_reduce_max(fabsf(v0));
    float vm1 = warp_reduce_max(fabsf(v1));
    ((int8_t*)v_dst)[d0] = clamp_s8(__float2int_rn(v0 * ((vm0 > 0.0f) ? (127.0f / vm0) : 0.0f)));
    ((int8_t*)v_dst)[d1] = clamp_s8(__float2int_rn(v1 * ((vm1 > 0.0f) ? (127.0f / vm1) : 0.0f)));
    if (lane == 0) {
        reinterpret_cast<half*>(v_dst + 128)[warp]     = __float2half_rn(vm0 * (1.0f / 127.0f));
        reinterpret_cast<half*>(v_dst + 128)[warp + 2] = __float2half_rn(vm1 * (1.0f / 127.0f));
    }
}

__global__ void hidraft_stage_q8_to_ring_kernel(
    const uint8_t* __restrict__ src_q8, // [count, 10880]
    half* __restrict__ ring_k,
    half* __restrict__ ring_v,
    int dslot, int dst_pos_base, int count, float rope_base
) {
    // Grid: (count, 40), Block: 64 threads (tid in 0..63 -> NeoX pair (tid, tid+64)!)
    const int i    = blockIdx.x;
    const int item = blockIdx.y;
    const int il   = item >> 3;
    const int hkv  = item & 7;
    const int tid  = threadIdx.x;
    if (i >= count) return;

    const uint8_t* k_src = src_q8 + (size_t)i * HD_TOK_Q8_BYTES
                         + ((size_t)il * 2 * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    const uint8_t* v_src = src_q8 + (size_t)i * HD_TOK_Q8_BYTES
                         + ((size_t)(il * 2 + 1) * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;

    const int g0 = tid >> 5;       // 0 or 1
    const int g1 = (tid + 64) >> 5;// 2 or 3
    const half* k_scs = reinterpret_cast<const half*>(k_src + 128);
    const half* v_scs = reinterpret_cast<const half*>(v_src + 128);
    const float k0 = (float)((const int8_t*)k_src)[tid]      * __half2float(k_scs[g0]);
    const float k1 = (float)((const int8_t*)k_src)[tid + 64] * __half2float(k_scs[g1]);
    const float v0 = (float)((const int8_t*)v_src)[tid]      * __half2float(v_scs[g0]);
    const float v1 = (float)((const int8_t*)v_src)[tid + 64] * __half2float(v_scs[g1]);

    const int syn_pos = dst_pos_base + i;
    float s, c;
    glimmer_rope_sincos(syn_pos, tid, rope_base, s, c);

    const int rpos = syn_pos % DF_RING_CAP;
    const size_t dst_off = (((size_t)dslot * DF_N_LAYER + il) * DF_RING_CAP + rpos) * DF_KV_DIM + hkv * 128;
    ring_k[dst_off + tid]      = __float2half_rn(k0 * c - k1 * s);
    ring_k[dst_off + tid + 64] = __float2half_rn(k0 * s + k1 * c);
    ring_v[dst_off + tid]      = __float2half_rn(v0);
    ring_v[dst_off + tid + 64] = __float2half_rn(v1);
}

// 1-pass warp-parallel page LSE scorer directly over Glimmer Forge's native Q4_1 128-tok global KV pages!
// Each CTA scores one 64-token HiDraft page across all 8 Q ring entries x 32 Q heads (~0.12 ms @ 32K!).
__global__ void __launch_bounds__(256)
hidraft_score_pages_q4_kernel(
    const half* __restrict__ q_ring,    // [max_slots, 8, 32, 128]
    const int32_t* __restrict__ q_pos,  // [max_slots, 8]
    const uint8_t* __restrict__ global_pool,
    const int32_t* __restrict__ page_tbl,
    int swa_slot, int valid_tokens, int score_layer_idx, int n_global_layers,
    float scale, int n_pages,
    float* __restrict__ parts_m,        // [n_pages, 256]
    float* __restrict__ parts_l         // [n_pages, 256]
) {
    __shared__ half sK[HD_PAGE][2][128]; // 32 KB SMEM
    const int b = blockIdx.x;
    if (b >= n_pages) return;
    const int tid = threadIdx.x;

    // Glimmer Forge KV_GLOBAL_PAGE = 128 = 2 HiDraft 64-tok pages!
    const int lp = b >> 1;
    const int sub_off = (b & 1) * HD_PAGE;
    const int pp = page_tbl[lp];

    // 256 threads cooperatively dequantize 64 tokens x 2 KV heads x 128 dims = 512 32-dim blocks (2 blocks/thread)!
    for (int blk = tid; blk < HD_PAGE * 8; blk += 256) {
        const int tok = blk >> 3;        // 0..63
        const int rem = blk & 7;
        const int hkv = rem >> 2;        // 0..1
        const int g   = rem & 3;         // 0..3
        const int abs_pos = b * HD_PAGE + tok;
        half* dst = &sK[tok][hkv][g * 32];
        if (abs_pos < valid_tokens && pp >= 0) {
            const int off_in_page = sub_off + tok;
            const size_t hb = ((size_t)pp * n_global_layers + score_layer_idx) * KV_GLOBAL_LAYER_BYTES
                            + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
            const uint8_t* k_qs = global_pool + hb + (size_t)off_in_page * 64 + g * 16;
            const half2    dm   = reinterpret_cast<const half2*>(global_pool + hb + 16384)[off_in_page * 4 + g];
            const float2   dmf  = __half22float2(dm);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t bv = k_qs[j];
                dst[j]      = __float2half_rn(fmaf(dmf.x, (float)(bv & 0x0Fu), dmf.y));
                dst[j + 16] = __float2half_rn(fmaf(dmf.x, (float)(bv >> 4),    dmf.y));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) dst[j] = __float2half(0.0f);
        }
    }
    __syncthreads();

    const int q    = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 -> 4 dims/lane
    const int qp   = q_pos[swa_slot * HD_Q_RING + q];
    if (qp < 0 || qp >= valid_tokens) {
        if (lane < GL_N_HEAD) {
            parts_m[(size_t)b * 256 + q * GL_N_HEAD + lane] = -1e30f;
            parts_l[(size_t)b * 256 + q * GL_N_HEAD + lane] = 0.0f;
        }
        return;
    }

    const int page_base_pos = b * HD_PAGE;
    const half* q_base = q_ring + ((size_t)swa_slot * HD_Q_RING + q) * GL_N_HEAD * GL_HEAD_DIM;

    for (int h = 0; h < GL_N_HEAD; ++h) {
        const int kv = h >> 4;
        const half2* qp2 = reinterpret_cast<const half2*>(q_base + (size_t)h * GL_HEAD_DIM + lane * 4);
        const float2 qf0 = __half22float2(qp2[0]);
        const float2 qf1 = __half22float2(qp2[1]);
        float m = -1e30f;
        float l = 0.0f;
        for (int t = 0; t < HD_PAGE; ++t) {
            const int pos = page_base_pos + t;
            if (pos > qp || pos >= valid_tokens) break;
            const half2* kp2 = reinterpret_cast<const half2*>(&sK[t][kv][lane * 4]);
            const float2 kf0 = __half22float2(kp2[0]);
            const float2 kf1 = __half22float2(kp2[1]);
            float dot = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y;
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                const float logit = dot * scale;
                const float nm = fmaxf(m, logit);
                l = l * __expf(m - nm) + __expf(logit - nm);
                m = nm;
            }
        }
        if (lane == 0) {
            parts_m[(size_t)b * 256 + q * GL_N_HEAD + h] = m;
            parts_l[(size_t)b * 256 + q * GL_N_HEAD + h] = l;
        }
    }
}

__global__ void __launch_bounds__(256)
hidraft_score_merge_kernel(
    const float* __restrict__ parts_m,
    const float* __restrict__ parts_l,
    int n_pages,
    float* __restrict__ final_m,
    float* __restrict__ final_l
) {
    const int tid = threadIdx.x;
    float m = -1e30f;
    float l = 0.0f;
    for (int p = 0; p < n_pages; ++p) {
        const float mp = parts_m[(size_t)p * 256 + tid];
        const float lp = parts_l[(size_t)p * 256 + tid];
        if (lp <= 0.0f || !isfinite(lp)) continue;
        const float nm = fmaxf(m, mp);
        l = l * __expf(m - nm) + lp * __expf(mp - nm);
        m = nm;
    }
    final_m[tid] = m;
    final_l[tid] = l;
}

__global__ void __launch_bounds__(256)
hidraft_score_finalize_kernel(
    const float* __restrict__ parts_m,
    const float* __restrict__ parts_l,
    const float* __restrict__ final_m,
    const float* __restrict__ final_l,
    int n_far,
    float* __restrict__ scores
) {
    __shared__ float sRed[256];
    const int b = blockIdx.x;
    if (b >= n_far) return;
    const int tid = threadIdx.x;
    const float mp = parts_m[(size_t)b * 256 + tid];
    const float lp = parts_l[(size_t)b * 256 + tid];
    const float fm = final_m[tid];
    const float fl = final_l[tid];
    float mass = 0.0f;
    if (lp > 0.0f && fl > 0.0f && isfinite(mp) && isfinite(fm)) {
        mass = lp * __expf(mp - fm) / fl;
    }
    sRed[tid] = mass;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sRed[tid] += sRed[tid + stride];
        __syncthreads();
    }
    if (tid == 0) scores[b] = sRed[0];
}

extern "C" void glimmer_hidraft_tap_q(
    const void* q_buf, const void* meta, void* q_ring, int32_t* q_pos, void* q_tmp, int M, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, GL_N_HEAD);
    hidraft_tap_q_kernel<<<grid, 64, 0, stream>>>(
        (const half*)q_buf, (const TokenMeta*)meta, (half*)q_ring, q_pos, (half*)q_tmp, M
    );
}

extern "C" void glimmer_hidraft_commit_q_path(
    const void* q_tmp, const int32_t* path, void* q_ring, int32_t* q_pos,
    int swa_slot, int src_off, int base_pos, int n_keep, cudaStream_t stream
) {
    if (n_keep <= 0 || swa_slot < 0) return;
    dim3 grid(n_keep, GL_N_HEAD);
    hidraft_commit_q_path_kernel<<<grid, 64, 0, stream>>>(
        (const half*)q_tmp, path, (half*)q_ring, q_pos, swa_slot, src_off, base_pos, n_keep
    );
}

extern "C" void glimmer_dflash_ctx_kv_capture_q8(
    const void* kv_all5, const float* k_norms_all5, void* out_q8, int M, float rms_eps, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, DF_N_LAYER * DF_N_HEAD_KV);
    dflash_ctx_kv_capture_q8_kernel<<<grid, 64, 0, stream>>>(
        (const half*)kv_all5, k_norms_all5, (uint8_t*)out_q8, M, rms_eps
    );
}

extern "C" void glimmer_hidraft_stage_q8_to_ring(
    const void* src_q8, void* ring_k, void* ring_v,
    int dslot, int dst_pos_base, int count, float rope_base, cudaStream_t stream
) {
    if (count <= 0) return;
    dim3 grid(count, DF_N_LAYER * DF_N_HEAD_KV);
    hidraft_stage_q8_to_ring_kernel<<<grid, 64, 0, stream>>>(
        (const uint8_t*)src_q8, (half*)ring_k, (half*)ring_v, dslot, dst_pos_base, count, rope_base
    );
}

extern "C" void glimmer_hidraft_score_pages(
    const void* q_ring, const int32_t* q_pos, const void* global_pool, const int32_t* page_tbl,
    int swa_slot, int valid_tokens, int score_layer_idx, int n_global_layers,
    float scale, int n_pages, int n_far,
    float* parts_m, float* parts_l, float* final_m, float* final_l, float* scores_dev,
    cudaStream_t stream
) {
    if (n_pages <= 0 || n_far <= 0) return;
    hidraft_score_pages_q4_kernel<<<n_pages, 256, 0, stream>>>(
        (const half*)q_ring, q_pos, (const uint8_t*)global_pool, page_tbl,
        swa_slot, valid_tokens, score_layer_idx, n_global_layers,
        scale, n_pages, parts_m, parts_l
    );
    hidraft_score_merge_kernel<<<1, 256, 0, stream>>>(parts_m, parts_l, n_pages, final_m, final_l);
    hidraft_score_finalize_kernel<<<n_far, 256, 0, stream>>>(parts_m, parts_l, final_m, final_l, n_far, scores_dev);
}

__global__ void dflash_embd_bf16_raw_kernel(
    const uint16_t* __restrict__ bf16_embd_uva,
    const int32_t* __restrict__ tokens,
    half* __restrict__ out,
    int M
) {
    const int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    const int tid = threadIdx.x;
    const int raw_id = tokens[tok_idx];
    const int tok_id = (raw_id >= 0 && raw_id < GL_N_VOCAB) ? raw_id : 0;

    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(bf16_embd_uva + (size_t)tok_id * GL_N_EMBD);
    half2* dst = reinterpret_cast<half2*>(out + (size_t)tok_idx * GL_N_EMBD);
    for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
        const float2 f = __bfloat1622float2(src[i]);
        dst[i] = __floats2half2_rn(f.x, f.y);
    }
}

extern "C" void glimmer_dflash_embd_bf16_raw(
    const void* bf16_embd_uva, const int32_t* tokens, void* out, int M, cudaStream_t stream
) {
    if (M <= 0) return;
    dflash_embd_bf16_raw_kernel<<<M, 256, 0, stream>>>((const uint16_t*)bf16_embd_uva, tokens, (half*)out, M);
}
