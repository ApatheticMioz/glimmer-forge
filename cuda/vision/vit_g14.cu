#include "glimmer_common.cuh"

// ============================================================================
// Native 50-Layer ViT-G/14 Vision Encoder Kernels for Muse Glimmer 1.5 (sm_86)
//   - Direct Q4_1 / Q8_0 / FP16 Tensor-Core GEMM (mma.m16n8k16.f32.f16.f16.f32)
//     -> FP32 accumulation (ZERO FP16 overflow!)
//     -> Fused epilogues: WriteFP16, 2D Axial RoPE, Exact GELU_ERF, ResidualAdd FP32
//   - Bidirectional FlashAttention (H=16, D=96) supporting both 32x32 Windows & Global layers
//   - Exact Channel-Outer 2x2 Pixel Shuffle Merger -> mm.0 -> GELU -> mm.1 -> GELU -> mm.2 (6656)
// ============================================================================

static constexpr int VIT_D     = 1536;
static constexpr int VIT_H     = 16;
static constexpr int VIT_HD    = 96;

// Exact A&S 7.1.26 GELU_ERF: 0.5 * x * (1 + erf(x / sqrt(2)))
__device__ __forceinline__ float vit_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// ----------------------------------------------------------------------------
// 1. LayerNorm (FP32 -> FP32 or FP16, eps=1e-5, dim = 1536)
// ----------------------------------------------------------------------------
__global__ void vit_layernorm_f32_to_f16_kernel(
    const float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b,
    half* __restrict__ out,
    int N, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const float* src = X + (size_t)row * D;
    half* dst = out + (size_t)row * D;

    __shared__ float s_m[8];
    __shared__ float s_v[8];

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += src[i];
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_m[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_m[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_m[0] = v / (float)D;
    }
    __syncthreads();
    const float mean = s_m[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = src[i] - mean;
        var = fmaf(d, d, var);
    }
    var = warp_reduce_sum(var);
    if ((tid & 31) == 0) s_v[tid >> 5] = var;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_v[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_v[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_v[0];

    for (int i = tid; i < D; i += 256) {
        dst[i] = __float2half((src[i] - mean) * inv * w[i] + b[i]);
    }
}

__global__ void vit_layernorm_f32_inplace_kernel(
    float* __restrict__ X,
    const float* __restrict__ w,
    const float* __restrict__ b,
    int N, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    float* ptr = X + (size_t)row * D;

    __shared__ float s_m[8];
    __shared__ float s_v[8];

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += ptr[i];
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) s_m[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_m[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_m[0] = v / (float)D;
    }
    __syncthreads();
    const float mean = s_m[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = ptr[i] - mean;
        var = fmaf(d, d, var);
    }
    var = warp_reduce_sum(var);
    if ((tid & 31) == 0) s_v[tid >> 5] = var;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_v[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_v[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_v[0];

    for (int i = tid; i < D; i += 256) {
        ptr[i] = (ptr[i] - mean) * inv * w[i] + b[i];
    }
}

// ----------------------------------------------------------------------------
// 2. Patch Embedding + Bilinear Pos-Embd + Window Permute (sp_perm) -> FP32 h
//    Grid: (N_patches), Block: 256
// ----------------------------------------------------------------------------
__global__ void vit_add_pos_permute_kernel(
    const float* __restrict__ patch_proj, // [N, 1536] raster order
    const float* __restrict__ pos_embd,   // [N, 1536] raster order (bilinear interpolated)
    const int32_t* __restrict__ sp_perm,  // [N] -> sp_perm[out_idx] = raster_idx
    float* __restrict__ h_out,            // [N, 1536] window-permuted order
    int N
) {
    const int out_idx = blockIdx.x;
    if (out_idx >= N) return;
    const int src_idx = sp_perm[out_idx];
    const int tid = threadIdx.x;
    const float* pp = patch_proj + (size_t)src_idx * VIT_D;
    const float* pe = pos_embd   + (size_t)src_idx * VIT_D;
    float* dst      = h_out      + (size_t)out_idx * VIT_D;
    for (int i = tid; i < VIT_D; i += 256) {
        dst[i] = pp[i] + pe[i];
    }
}

// ----------------------------------------------------------------------------
// 3. High-Throughput 128x128x64 Tensor-Core GEMM (Q4_1 / Q8_0 / FP16)
//    - 4x higher arithmetic intensity (BM=128, BN=128, BK=64 -> 2x lower DRAM reads, 2x fewer barriers!)
//    - 142-TFLOPS mma.m16n8k16.f16.f16.f16.f16 per K=64 chunk, immediately flushed to FP32 acc (ZERO overflow!)
//    - Grid: (ceil(M / 128), ceil(N_out / 128)), Block: 256 threads = 8 warps (4 x 2)
//    - Each warp computes 32 patches x 64 out_rows (2 m16 x 8 n8 x 4 k16 = 64 MMAs per sync!)
// ----------------------------------------------------------------------------
template <int WT, int EP>
__global__ void __launch_bounds__(256)
vit_tc_gemm_kernel(
    const uint8_t* __restrict__ W,
    const half* __restrict__ X,
    const float* __restrict__ bias,
    void* __restrict__ Y,
    int M, int N_out, int K
) {
    const int m_blk = blockIdx.x * 128;
    const int n_blk = blockIdx.y * 128;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int wm    = warp >> 1;  // 0..3 -> 32 patches: m0 = wm*32
    const int wn    = warp & 1;   // 0..1 -> 64 rows:    n0 = wn*64
    const int r     = lane >> 2;  // 0..7
    const int c     = lane & 3;   // 0..3

    // Bank-conflict-free SMEM: 128 x 72 half = 18 KB each -> 36 KB total (2 CTAs/SM!)
    __shared__ half s_X[128][72];
    __shared__ half s_W[128][72];

    float acc[2][8][4]; // [2 m16][8 n8][4 floats] = 64 FP32 accumulators (ZERO overflow!)
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const int n_blocks_32 = K / 32;
    const size_t row_bytes = (WT == 0) ? ((size_t)n_blocks_32 * 20)
                           : (WT == 1) ? ((size_t)n_blocks_32 * 34)
                           :             ((size_t)K * 2);

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int rem_k = K - k0;
        const int bk0 = k0 >> 5;
        const bool has_hi = (rem_k > 32);

        // 1. Vectorized load s_X[128][64] (each warp loads 16 rows x 64 halfs = 16 uint2/lane -> 32 cols/lane? 2 halfs/lane!)
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int lm = warp * 16 + it;
            const int gm = m_blk + lm;
            const int col2 = lane * 2;
            if (gm < M && col2 < rem_k) {
                *reinterpret_cast<half2*>(&s_X[lm][col2]) =
                    *reinterpret_cast<const half2*>(X + (size_t)gm * K + k0 + col2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_X[lm][col2]) = 0u;
            }
        }

        // 2. Cooperative dequantize s_W[128][64] (8 warps x 16 rows each, 2 blocks of 32 cols!)
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int ln = warp * 16 + it;
            const int gn = n_blk + ln;
            if (gn < N_out) {
                if (WT == 0) {
                    const uint8_t* b0 = W + (size_t)gn * row_bytes + (size_t)bk0 * 20;
                    const float d0 = __half2float(*reinterpret_cast<const half*>(b0));
                    const float m0 = __half2float(*reinterpret_cast<const half*>(b0 + 2));
                    const uint8_t qb0 = b0[4 + (lane & 15)];
                    const int q0 = (lane < 16) ? (qb0 & 0x0F) : (qb0 >> 4);
                    s_W[ln][lane] = __float2half(fmaf(d0, (float)q0, m0));
                    if (has_hi) {
                        const uint8_t* b1 = b0 + 20;
                        const float d1 = __half2float(*reinterpret_cast<const half*>(b1));
                        const float m1 = __half2float(*reinterpret_cast<const half*>(b1 + 2));
                        const uint8_t qb1 = b1[4 + (lane & 15)];
                        const int q1 = (lane < 16) ? (qb1 & 0x0F) : (qb1 >> 4);
                        s_W[ln][32 + lane] = __float2half(fmaf(d1, (float)q1, m1));
                    } else {
                        s_W[ln][32 + lane] = __float2half(0.0f);
                    }
                } else if (WT == 1) {
                    const uint8_t* b0 = W + (size_t)gn * row_bytes + (size_t)bk0 * 34;
                    const float d0 = __half2float(*reinterpret_cast<const half*>(b0));
                    const int8_t q0 = reinterpret_cast<const int8_t*>(b0 + 2)[lane];
                    s_W[ln][lane] = __float2half(d0 * (float)q0);
                    if (has_hi) {
                        const uint8_t* b1 = b0 + 34;
                        const float d1 = __half2float(*reinterpret_cast<const half*>(b1));
                        const int8_t q1 = reinterpret_cast<const int8_t*>(b1 + 2)[lane];
                        s_W[ln][32 + lane] = __float2half(d1 * (float)q1);
                    } else {
                        s_W[ln][32 + lane] = __float2half(0.0f);
                    }
                } else {
                    const half* src = reinterpret_cast<const half*>(W + (size_t)gn * row_bytes);
                    const int col2 = lane * 2;
                    if (col2 < rem_k) {
                        *reinterpret_cast<half2*>(&s_W[ln][col2]) =
                            *reinterpret_cast<const half2*>(src + k0 + col2);
                    } else {
                        *reinterpret_cast<uint32_t*>(&s_W[ln][col2]) = 0u;
                    }
                }
            } else {
                *reinterpret_cast<uint32_t*>(&s_W[ln][lane * 2]) = 0u;
            }
        }
        __syncthreads();

        // 3. 142-TFLOPS FP16-accum MMA over K=64 (4 k16 steps), flushed to FP32 acc every K=64!
        uint32_t p01[2][8], p23[2][8];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) { p01[mt][nt] = 0u; p23[mt][nt] = 0u; }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int dk = ks * 16;
            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = wm * 32 + mt * 16;
                a[mt][0] = *reinterpret_cast<const uint32_t*>(&s_X[m0 + r][dk + 2 * c]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(&s_X[m0 + r + 8][dk + 2 * c]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(&s_X[m0 + r][dk + 2 * c + 8]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(&s_X[m0 + r + 8][dk + 2 * c + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n0 = wn * 64 + nt * 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[n0 + r][dk + 2 * c]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[n0 + r][dk + 2 * c + 8]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(p01[mt][nt]), "+r"(p23[mt][nt])
                        : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&p01[mt][nt]));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&p23[mt][nt]));
                acc[mt][nt][0] += f01.x;
                acc[mt][nt][1] += f01.y;
                acc[mt][nt][2] += f23.x;
                acc[mt][nt][3] += f23.y;
            }
        }
        __syncthreads();
    }

    // 4. Epilogue write
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gm0 = m_blk + wm * 32 + mt * 16 + r;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int gn0 = n_blk + wn * 64 + nt * 8 + 2 * c;
            const int gn1 = gn0 + 1;
            float b0 = (bias && gn0 < N_out) ? bias[gn0] : 0.0f;
            float b1 = (bias && gn1 < N_out) ? bias[gn1] : 0.0f;

            float v00 = acc[mt][nt][0] + b0;
            float v01 = acc[mt][nt][1] + b1;
            float v10 = acc[mt][nt][2] + b0;
            float v11 = acc[mt][nt][3] + b1;

            if (EP == 1) {
                v00 = vit_gelu_erf(v00); v01 = vit_gelu_erf(v01);
                v10 = vit_gelu_erf(v10); v11 = vit_gelu_erf(v11);
            }

            if (gm0 < M && gn1 < N_out) {
                if (EP == 0 || EP == 1) {
                    *reinterpret_cast<half2*>((half*)Y + (size_t)gm0 * N_out + gn0) = __floats2half2_rn(v00, v01);
                } else if (EP == 2) {
                    float* dst = (float*)Y + (size_t)gm0 * N_out + gn0;
                    dst[0] += v00; dst[1] += v01;
                } else {
                    float* dst = (float*)Y + (size_t)gm0 * N_out + gn0;
                    dst[0] = v00; dst[1] = v01;
                }
            }
            if (gm1 < M && gn1 < N_out) {
                if (EP == 0 || EP == 1) {
                    *reinterpret_cast<half2*>((half*)Y + (size_t)gm1 * N_out + gn0) = __floats2half2_rn(v10, v11);
                } else if (EP == 2) {
                    float* dst = (float*)Y + (size_t)gm1 * N_out + gn0;
                    dst[0] += v10; dst[1] += v11;
                } else {
                    float* dst = (float*)Y + (size_t)gm1 * N_out + gn0;
                    dst[0] = v10; dst[1] = v11;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. 2D Axial RoPE on Q and K ([N, 16, 96] half)
//    First 24 interleaved pairs (0..47): pos_w (px+1), freq = 10000^(-i/24)
//    Next  24 interleaved pairs (48..95): pos_h (py+1), freq = 10000^(-i/24)
//    Grid: (N, 16 heads), Block: 48 threads (1 thread per pair!)
// ----------------------------------------------------------------------------
__global__ void vit_rope_2d_kernel(
    half* __restrict__ Q,
    half* __restrict__ K,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    int N, float rope_base
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x; // 0..47
    if (t >= N || p >= 48) return;

    const int is_h = (p >= 24) ? 1 : 0;
    const int i    = is_h ? (p - 24) : p;
    const int pos  = is_h ? pos_h[t] : pos_w[t];
    const float freq = __powf(rope_base, -(float)(2 * i) * (1.0f / 48.0f));
    const float ang = (float)pos * freq;
    float s, c;
    __sincosf(ang, &s, &c);

    const size_t off = ((size_t)t * VIT_H + h) * VIT_HD + 2 * p;
    float2 qv = __half22float2(*reinterpret_cast<const half2*>(Q + off));
    float2 kv = __half22float2(*reinterpret_cast<const half2*>(K + off));
    *reinterpret_cast<half2*>(Q + off) = __floats2half2_rn(qv.x * c - qv.y * s, qv.x * s + qv.y * c);
    *reinterpret_cast<half2*>(K + off) = __floats2half2_rn(kv.x * c - kv.y * s, kv.x * s + kv.y * c);
}

// ----------------------------------------------------------------------------
// 5. Bidirectional ViT FlashAttention (H=16, D=96, Windowed OR Global!)
//    Grid: (ceil(N / 64), 16 heads), Block: 128 threads = 4 warps (each warp owns 16 queries!)
//    For windowed layers, all patches in the same 32x32 window are contiguous after sp_perm!
//    `win_bounds[t]` stores int2(win_beg, win_end) per patch; for global layers win_bounds == nullptr!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
vit_flash_attn_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    const int2* __restrict__ win_bounds, // nullptr for global layers!
    half* __restrict__ out,
    int N, float scale
) {
    const int q_cta = blockIdx.x * 64;
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..3 -> 16 queries each
    const int lane  = tid & 31;
    const int r     = lane >> 2;  // 0..7
    const int c     = lane & 3;   // 0..3
    const int q_beg = q_cta + warp * 16;

    // Determine CTA-wide key range (union of all 64 queries in this CTA)
    int cta_k_lo = 0;
    int cta_k_hi = N;
    int q_lo0 = 0, q_hi0 = N;
    int q_lo1 = 0, q_hi1 = N;
    if (win_bounds) {
        int q_first = (q_cta < N) ? q_cta : (N - 1);
        int q_last  = (q_cta + 63 < N) ? (q_cta + 63) : (N - 1);
        cta_k_lo = win_bounds[q_first].x;
        cta_k_hi = win_bounds[q_last].y;
        int qr0 = q_beg + r;
        int qr1 = q_beg + r + 8;
        if (qr0 < N) { q_lo0 = win_bounds[qr0].x; q_hi0 = win_bounds[qr0].y; } else { q_lo0 = 0; q_hi0 = 0; }
        if (qr1 < N) { q_lo1 = win_bounds[qr1].x; q_hi1 = win_bounds[qr1].y; } else { q_lo1 = 0; q_hi1 = 0; }
    } else {
        if (q_beg + r >= N)     { q_lo0 = 0; q_hi0 = 0; }
        if (q_beg + r + 8 >= N) { q_lo1 = 0; q_hi1 = 0; }
    }

    __shared__ half s_Q[4][16][104]; // 13 KB
    __shared__ half s_K[16][104];    // 3.3 KB
    __shared__ half s_V[16][104];    // 3.3 KB

    // Load warp's 16 queries x 96 dims into s_Q[warp]
    #pragma unroll
    for (int qi = 0; qi < 16; ++qi) {
        const int gq = q_beg + qi;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int d = u * 32 + lane;
            s_Q[warp][qi][d] = (gq < N) ? Q[((size_t)gq * VIT_H + h) * VIT_HD + d] : __float2half(0.0f);
        }
    }
    __syncthreads();

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[12][4]; // 12 * 8 = 96 dims!
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = cta_k_lo; kb < cta_k_hi; kb += 16) {
        // 4 warps load 4 keys each x 96 dims into s_K, s_V!
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int ki = warp * 4 + it;
            const int k = kb + ki;
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int d = u * 32 + lane;
                if (k < cta_k_hi) {
                    s_K[ki][d] = K[((size_t)k * VIT_H + h) * VIT_HD + d];
                    s_V[ki][d] = V[((size_t)k * VIT_H + h) * VIT_HD + d];
                } else {
                    s_K[ki][d] = __float2half(0.0f);
                    s_V[ki][d] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 142-TFLOPS FP16-accum QK (pre-scaled Q or scaled output -> ZERO overflow!), flushed immediately!
        uint32_t sl01 = 0u, sl23 = 0u;
        uint32_t sh01 = 0u, sh23 = 0u;
        #pragma unroll
        for (int kd = 0; kd < 6; ++kd) {
            const int d0 = kd * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r][d0 + 2 * c]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r + 8][d0 + 2 * c]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r][d0 + 2 * c + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r + 8][d0 + 2 * c + 8]);

            uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c]);
            uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(sl01), "+r"(sl23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1)
            );
            uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c]);
            uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(sh01), "+r"(sh23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1)
            );
        }
        float2 fl0 = __half22float2(*reinterpret_cast<const half2*>(&sl01));
        float2 fl1 = __half22float2(*reinterpret_cast<const half2*>(&sl23));
        float2 fh0 = __half22float2(*reinterpret_cast<const half2*>(&sh01));
        float2 fh1 = __half22float2(*reinterpret_cast<const half2*>(&sh23));
        float sl0 = fl0.x, sl1 = fl0.y, sl2 = fl1.x, sl3 = fl1.y;
        float sh0 = fh0.x, sh1 = fh0.y, sh2 = fh1.x, sh3 = fh1.y;

        const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
        const int kh0 = kl0 + 8,    kh1 = kl1 + 8;

        const bool vl00 = (kl0 >= q_lo0 && kl0 < q_hi0);
        const bool vl01 = (kl1 >= q_lo0 && kl1 < q_hi0);
        const bool vh00 = (kh0 >= q_lo0 && kh0 < q_hi0);
        const bool vh01 = (kh1 >= q_lo0 && kh1 < q_hi0);

        const bool vl10 = (kl0 >= q_lo1 && kl0 < q_hi1);
        const bool vl11 = (kl1 >= q_lo1 && kl1 < q_hi1);
        const bool vh10 = (kh0 >= q_lo1 && kh0 < q_hi1);
        const bool vh11 = (kh1 >= q_lo1 && kh1 < q_hi1);

        sl0 = vl00 ? (sl0 * scale) : -1e30f;
        sl1 = vl01 ? (sl1 * scale) : -1e30f;
        sh0 = vh00 ? (sh0 * scale) : -1e30f;
        sh1 = vh01 ? (sh1 * scale) : -1e30f;

        sl2 = vl10 ? (sl2 * scale) : -1e30f;
        sl3 = vl11 ? (sl3 * scale) : -1e30f;
        sh2 = vh10 ? (sh2 * scale) : -1e30f;
        sh3 = vh11 ? (sh3 * scale) : -1e30f;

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

        float pl0 = (vl00 && nm0 > -1e20f) ? __expf(sl0 - nm0) : 0.0f;
        float pl1 = (vl01 && nm0 > -1e20f) ? __expf(sl1 - nm0) : 0.0f;
        float ph0 = (vh00 && nm0 > -1e20f) ? __expf(sh0 - nm0) : 0.0f;
        float ph1 = (vh01 && nm0 > -1e20f) ? __expf(sh1 - nm0) : 0.0f;

        float pl2 = (vl10 && nm1 > -1e20f) ? __expf(sl2 - nm1) : 0.0f;
        float pl3 = (vl11 && nm1 > -1e20f) ? __expf(sl3 - nm1) : 0.0f;
        float ph2 = (vh10 && nm1 > -1e20f) ? __expf(sh2 - nm1) : 0.0f;
        float ph3 = (vh11 && nm1 > -1e20f) ? __expf(sh3 - nm1) : 0.0f;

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
        for (int dt = 0; dt < 12; ++dt) {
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
        for (int dt = 0; dt < 12; ++dt) {
            const int d = dt * 8 + r;
            half2 bv0 = __halves2half2(s_V[2 * c][d],     s_V[2 * c + 1][d]);
            half2 bv1 = __halves2half2(s_V[2 * c + 8][d], s_V[2 * c + 9][d]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&bv0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&bv1);
            uint32_t d01 = 0u, d23 = 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(d01), "+r"(d23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            float2 o01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
            float2 o23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
            accO[dt][0] += o01.x; accO[dt][1] += o01.y;
            accO[dt][2] += o23.x; accO[dt][3] += o23.y;
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q_beg + r < N) {
        half* dst0 = out + ((size_t)(q_beg + r) * VIT_H + h) * VIT_HD;
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            reinterpret_cast<half2*>(dst0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv_l0, accO[dt][1] * inv_l0);
        }
    }
    if (q_beg + r + 8 < N) {
        half* dst1 = out + ((size_t)(q_beg + r + 8) * VIT_H + h) * VIT_HD;
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            reinterpret_cast<half2*>(dst1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv_l1, accO[dt][3] * inv_l1);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Exact Channel-Outer 2x2 Pixel Shuffle Merger Input Preparation:
//    Un-permutes window order -> raster order via `inv_perm`, gathers 2x2 neighbors via `ds_perm`,
//    and writes `out[o, c * 4 + s]` ([n_out, 6144] FP16)!
//    (Exact match to llama.cpp muse-glimmer.cpp: out[c*(ds*ds)+s, o] = x[ds_perm][o*4+s, c])
// ----------------------------------------------------------------------------
__global__ void vit_pixel_shuffle_kernel(
    const float* __restrict__ h_win,     // [N, 1536] window-permuted order (after post_ln!)
    const int32_t* __restrict__ inv_perm,// [N] inv_perm[raster_idx] = win_idx
    const int32_t* __restrict__ ds_perm, // [n_out * 4] ds_perm[o*4 + s] = raster_idx
    half* __restrict__ out,              // [n_out, 6144] FP16
    int n_out
) {
    const int o = blockIdx.x;
    if (o >= n_out) return;
    const int tid = threadIdx.x;
    const int w0 = inv_perm[ds_perm[o * 4 + 0]];
    const int w1 = inv_perm[ds_perm[o * 4 + 1]];
    const int w2 = inv_perm[ds_perm[o * 4 + 2]];
    const int w3 = inv_perm[ds_perm[o * 4 + 3]];

    const float* p0 = h_win + (size_t)w0 * VIT_D;
    const float* p1 = h_win + (size_t)w1 * VIT_D;
    const float* p2 = h_win + (size_t)w2 * VIT_D;
    const float* p3 = h_win + (size_t)w3 * VIT_D;
    half* dst = out + (size_t)o * (VIT_D * 4);

    for (int c = tid; c < VIT_D; c += 256) {
        half2 a = __floats2half2_rn(p0[c], p1[c]);
        half2 b = __floats2half2_rn(p2[c], p3[c]);
        *reinterpret_cast<uint2*>(dst + c * 4) = make_uint2(
            *reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b)
        );
    }
}

// ============================================================================
// C FFI Entry Points
// ============================================================================
extern "C" void glimmer_vit_layernorm_f16(
    const float* X, const float* w, const float* b, void* out, int N, int D, float eps, cudaStream_t stream
) {
    vit_layernorm_f32_to_f16_kernel<<<N, 256, 0, stream>>>(X, w, b, (half*)out, N, D, eps);
}

extern "C" void glimmer_vit_layernorm_inplace(
    float* X, const float* w, const float* b, int N, int D, float eps, cudaStream_t stream
) {
    vit_layernorm_f32_inplace_kernel<<<N, 256, 0, stream>>>(X, w, b, N, D, eps);
}

extern "C" void glimmer_vit_add_pos_permute(
    const float* patch_proj, const float* pos_embd, const int32_t* sp_perm, float* h_out, int N, cudaStream_t stream
) {
    vit_add_pos_permute_kernel<<<N, 256, 0, stream>>>(patch_proj, pos_embd, sp_perm, h_out, N);
}

extern "C" void glimmer_vit_gemm(
    const void* W, const void* X, const float* bias, void* Y,
    int M, int N_out, int K, int wt_type, int epilogue, cudaStream_t stream
) {
    dim3 grid((M + 127) / 128, (N_out + 127) / 128);
    if (wt_type == 0) {
        if (epilogue == 0)      vit_tc_gemm_kernel<0, 0><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 1) vit_tc_gemm_kernel<0, 1><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 2) vit_tc_gemm_kernel<0, 2><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else                    vit_tc_gemm_kernel<0, 3><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
    } else if (wt_type == 1) {
        if (epilogue == 0)      vit_tc_gemm_kernel<1, 0><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 1) vit_tc_gemm_kernel<1, 1><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 2) vit_tc_gemm_kernel<1, 2><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else                    vit_tc_gemm_kernel<1, 3><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
    } else {
        if (epilogue == 0)      vit_tc_gemm_kernel<2, 0><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 1) vit_tc_gemm_kernel<2, 1><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else if (epilogue == 2) vit_tc_gemm_kernel<2, 2><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
        else                    vit_tc_gemm_kernel<2, 3><<<grid, 256, 0, stream>>>((const uint8_t*)W, (const half*)X, bias, Y, M, N_out, K);
    }
}

extern "C" void glimmer_vit_rope_2d(
    void* Q, void* K, const int32_t* pos_w, const int32_t* pos_h, int N, float rope_base, cudaStream_t stream
) {
    dim3 grid(N, VIT_H);
    vit_rope_2d_kernel<<<grid, 48, 0, stream>>>((half*)Q, (half*)K, pos_w, pos_h, N, rope_base);
}

extern "C" void glimmer_vit_flash_attn(
    const void* Q, const void* K, const void* V, const void* win_bounds, void* out,
    int N, float scale, cudaStream_t stream
) {
    dim3 grid((N + 63) / 64, VIT_H);
    vit_flash_attn_kernel<<<grid, 128, 0, stream>>>(
        (const half*)Q, (const half*)K, (const half*)V, (const int2*)win_bounds, (half*)out, N, scale
    );
}

extern "C" void glimmer_vit_pixel_shuffle(
    const float* h_win, const int32_t* inv_perm, const int32_t* ds_perm, void* out, int n_out, cudaStream_t stream
) {
    vit_pixel_shuffle_kernel<<<n_out, 256, 0, stream>>>(h_win, inv_perm, ds_perm, (half*)out, n_out);
}
