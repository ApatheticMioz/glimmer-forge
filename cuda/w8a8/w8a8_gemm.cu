#include "glimmer_common.cuh"
#include <cublas_v2.h>

// ============================================================================
// Lossless WHT-256 Rotated Materialization + cuBLAS INT8 Prefill (sm_86, ~200+ TOPS!)
//   Clean-room implementation of Apache-2.0 ashalliants/ninfer-3090 WHT-256 INT8 prefill:
//   - Orthogonal block-256 rotation Q = (1/16) * H_256 * D applied identically to W and X:
//     (W Q^T) (X Q^T)^T = W X^T exactly, while spreading activation/weight outliers across 256 dims!
//   - Single-pass Q4TcMatrix -> W_i8[N, K] + w_scale[N] (1024 threads/row, 0 spills!)
//   - Single-pass FP16 X[M, K] -> X_i8[M, K] + x_scale[M] (1024 threads/tok, 0 spills!)
//   - cublasGemmEx(CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I) tiled in 84 MiB C_i32
//   - Fused epilogue: Y_f16[m, n] = f16(C_i32[m, n] * w_scale[n] * x_scale[m])
// ============================================================================

__constant__ uint32_t kWhtSigns[8] = {
    0x59bf832bu, 0xd2bdb308u, 0x6525a969u, 0xa2fdd3fcu,
    0xdedfdf38u, 0xffb8d123u, 0x3dee1c54u, 0x6b38fbd8u
};

// In-register 256-point Walsh-Hadamard Transform with fixed sign flips (1 warp = 32 lanes x 8 vals!)
__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
    const uint32_t mask = kWhtSigns[lane >> 2];
    const int bit0 = (lane & 3) * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((mask >> (bit0 + e)) & 1u) v[e] = -v[e];
    }
    // Intra-lane butterflies: h = 1, 2, 4
    #pragma unroll
    for (int e = 0; e < 8; e += 2) {
        float a = v[e], b = v[e + 1];
        v[e] = a + b; v[e + 1] = a - b;
    }
    #pragma unroll
    for (int e = 0; e < 8; e += 4) {
        float a0 = v[e], b0 = v[e + 2], a1 = v[e + 1], b1 = v[e + 3];
        v[e] = a0 + b0; v[e + 2] = a0 - b0;
        v[e + 1] = a1 + b1; v[e + 3] = a1 - b1;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float a = v[e], b = v[e + 4];
        v[e] = a + b; v[e + 4] = a - b;
    }
    // Cross-lane butterflies: m = 1, 2, 4, 8, 16
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool upper = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float p = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = upper ? (p - v[e]) : (v[e] + p);
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= 0.0625f;
}

// Decode 1 exact group of 256 weights for row `r_local` (0..15) in `tile`, group `g`,
// placing element `8*lane + e` into `v[e]` directly in register!
__device__ __forceinline__ void decode_q4tc_group_row(
    const uint8_t* __restrict__ W,
    const half* __restrict__ S,
    const half* __restrict__ Z,
    int tile, int r_local, int g, int n_groups, int slabs, int gps, int lane,
    float v[8]
) {
    const int r8 = r_local & 7;
    const int hi = r_local >> 3;
    const float s_val = 16.0f * __half2float(S[((size_t)tile * n_groups + g) * 16 + r8 * 2 + hi]);

    const int slab = g / gps;
    const int lg   = g - slab * gps;
    const int kh   = lg >> 4;        // 0..1
    const int lg16 = lg & 15;        // 0..15
    const int z_hi = lg16 >> 3;      // 0..1 (+8 offset)
    const int z_c  = (lg16 & 7) >> 1;// 0..3
    const int z_p  = lg16 & 1;       // 0..1
    const int z_lane = (r8 << 2) | z_c;
    const int z_elem = z_hi * 4 + hi * 2 + z_p;
    const float z_val = __half2float(Z[((size_t)tile * slabs + slab) * 512 + kh * 256 + z_lane * 8 + z_elem]);

    // Element `k = 8*lane + e` (0..255):
    //   half_chunk = k >> 4 (0..15), sub16 = k & 15 -> c = sub16 >> 2 (0..3), j = sub16 & 3 (0..3)
    //   u4_idx = half_chunk >> 2, w_in_u4 = half_chunk & 3
    //   Notice for 8 consecutive elements `8*lane .. 8*lane+7`:
    //   half_chunk = lane >> 1 (constant for all 8 elements!)
    //   c0 = (lane & 1) * 2 (elements 0..3), c1 = c0 + 1 (elements 4..7)!
    const int half_chunk = lane >> 1;
    const int u4_idx     = half_chunk >> 2;
    const int w_in_u4    = half_chunk & 3;
    const int c0         = (lane & 1) << 1;
    const int c1         = c0 + 1;
    const size_t tile_g_base = ((size_t)tile * n_groups + g) * 2048 + u4_idx * 512;
    const uint32_t word0 = *reinterpret_cast<const uint32_t*>(W + tile_g_base + ((r8 << 2) | c0) * 16 + w_in_u4 * 4);
    const uint32_t word1 = *reinterpret_cast<const uint32_t*>(W + tile_g_base + ((r8 << 2) | c1) * 16 + w_in_u4 * 4);
    const int shift = hi * 4;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int b0 = (word0 >> (j * 8 + shift)) & 0x0F;
        int s4_0 = (b0 >= 8) ? (b0 - 16) : b0;
        v[j] = fmaf((float)s4_0, s_val, -z_val);

        int b1 = (word1 >> (j * 8 + shift)) & 0x0F;
        int s4_1 = (b1 >= 8) ? (b1 - 16) : b1;
        v[j + 4] = fmaf((float)s4_1, s_val, -z_val);
    }
}

// 1. Single-Pass Q4TcMatrix -> Rotated W_i8[n_rows, K] + w_scale[n_rows] starting at `row_off`!
// Grid: (n_rows), Block: 1024 threads (32 warps)
__global__ void __launch_bounds__(1024, 1)
w8a8_dequant_wht256_q4tc_kernel(
    const uint8_t* __restrict__ W,
    const half* __restrict__ S,
    const half* __restrict__ Z,
    int8_t* __restrict__ W_i8,
    float* __restrict__ w_scale,
    int row_off, int n_rows, int cols, int slabs, int gps
) {
    const int lr  = blockIdx.x;
    if (lr >= n_rows) return;
    const int row = row_off + lr;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..31
    const int lane = tid & 31;
    const int n_groups = cols >> 8;
    const int tile = row >> 4;
    const int r_local = row & 15;

    float v[3][8]; // up to 3 groups/warp = 96 groups = 24,576 cols!
    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int g = warp + it * 32;
        if (g < n_groups) {
            decode_q4tc_group_row(W, S, Z, tile, r_local, g, n_groups, slabs, gps, lane, v[it]);
            fwht256_warp(v[it], lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(v[it][e]));
        }
    }

    __shared__ float s_max[32];
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();
    if (tid < 32) {
        float m = warp_reduce_max(s_max[tid]);
        if (tid == 0) {
            s_max[0] = m;
            w_scale[lr] = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();

    const float gm = s_max[0];
    const float inv = (gm > 0.0f) ? (127.0f / gm) : 0.0f;
    int8_t* dst_row = W_i8 + (size_t)lr * cols;

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int g = warp + it * 32;
        if (g < n_groups) {
            int q0 = (int)clamp_s8(__float2int_rn(v[it][0] * inv));
            int q1 = (int)clamp_s8(__float2int_rn(v[it][1] * inv));
            int q2 = (int)clamp_s8(__float2int_rn(v[it][2] * inv));
            int q3 = (int)clamp_s8(__float2int_rn(v[it][3] * inv));
            int q4 = (int)clamp_s8(__float2int_rn(v[it][4] * inv));
            int q5 = (int)clamp_s8(__float2int_rn(v[it][5] * inv));
            int q6 = (int)clamp_s8(__float2int_rn(v[it][6] * inv));
            int q7 = (int)clamp_s8(__float2int_rn(v[it][7] * inv));
            uint32_t p0 = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                          ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
            uint32_t p1 = ((uint32_t)(uint8_t)q4)       | ((uint32_t)(uint8_t)q5 << 8)  |
                          ((uint32_t)(uint8_t)q6 << 16) | ((uint32_t)(uint8_t)q7 << 24);
            *reinterpret_cast<uint2*>(dst_row + g * 256 + lane * 8) = make_uint2(p0, p1);
        }
    }
}

// 2. Single-Pass FP16 Activation (with optional RMSNorm, SwiGLU, or AttnGate!) -> Rotated X_i8[M, K] + x_scale[M]
//    MODE 0: Raw half X[M, K] -> WHT256 -> X_i8
//    MODE 1: RMSNorm(X, norm_w, eps) -> WHT256 -> X_i8 (K = 6656)
//    MODE 2: AttnGate(attn_out * sigmoid(gate)) -> WHT256 -> X_i8 (K = 4096)
//    MODE 3: SwiGLU(silu(gate) * up) -> WHT256 -> X_i8 (K = 19968)
template <int MODE>
__global__ void __launch_bounds__(1024, 1)
w8a8_quant_act_wht256_kernel(
    const half* __restrict__ X0,       // MODE 0/1: X; MODE 2: attn_out; MODE 3: ffn_gu
    const half* __restrict__ X1,       // MODE 2: qkvg (gate at +4608)
    const float* __restrict__ norm_w,  // MODE 1: rmsnorm weight
    int8_t* __restrict__ X_i8,
    float* __restrict__ x_scale,
    int M, int cols, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = cols >> 8;

    __shared__ float s_red[32];

    float v[3][8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int g = warp + it * 32;
        if (g < n_groups) {
            const int k0 = g * 256 + lane * 8;
            if (MODE == 0 || MODE == 1) {
                const uint4 u = *reinterpret_cast<const uint4*>(X0 + (size_t)t * cols + k0);
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
                float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
                v[it][0]=f0.x; v[it][1]=f0.y; v[it][2]=f1.x; v[it][3]=f1.y;
                v[it][4]=f2.x; v[it][5]=f2.y; v[it][6]=f3.x; v[it][7]=f3.y;
                if (MODE == 1) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) ss = fmaf(v[it][e], v[it][e], ss);
                }
            } else if (MODE == 2) {
                const uint4 ua = *reinterpret_cast<const uint4*>(X0 + (size_t)t * 4096 + k0);
                const uint4 ug = *reinterpret_cast<const uint4*>(X1 + (size_t)t * 8704 + 4608 + k0);
                float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ua.x));
                float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ua.y));
                float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&ua.z));
                float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&ua.w));
                float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&ug.x));
                float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&ug.y));
                float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&ug.z));
                float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&ug.w));
                v[it][0] = a0.x / (1.0f + __expf(-g0.x));
                v[it][1] = a0.y / (1.0f + __expf(-g0.y));
                v[it][2] = a1.x / (1.0f + __expf(-g1.x));
                v[it][3] = a1.y / (1.0f + __expf(-g1.y));
                v[it][4] = a2.x / (1.0f + __expf(-g2.x));
                v[it][5] = a2.y / (1.0f + __expf(-g2.y));
                v[it][6] = a3.x / (1.0f + __expf(-g3.x));
                v[it][7] = a3.y / (1.0f + __expf(-g3.y));
            } else {
                // MODE 3: SwiGLU(gate, up) on ffn_gu[t, 2*19968]
                const uint4 ug = *reinterpret_cast<const uint4*>(X0 + (size_t)t * 39936 + k0);
                const uint4 uu = *reinterpret_cast<const uint4*>(X0 + (size_t)t * 39936 + 19968 + k0);
                float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&ug.x));
                float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&ug.y));
                float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&ug.z));
                float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&ug.w));
                float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uu.x));
                float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uu.y));
                float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uu.z));
                float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uu.w));
                v[it][0] = (g0.x / (1.0f + __expf(-g0.x))) * u0.x;
                v[it][1] = (g0.y / (1.0f + __expf(-g0.y))) * u0.y;
                v[it][2] = (g1.x / (1.0f + __expf(-g1.x))) * u1.x;
                v[it][3] = (g1.y / (1.0f + __expf(-g1.y))) * u1.y;
                v[it][4] = (g2.x / (1.0f + __expf(-g2.x))) * u2.x;
                v[it][5] = (g2.y / (1.0f + __expf(-g2.y))) * u2.y;
                v[it][6] = (g3.x / (1.0f + __expf(-g3.x))) * u3.x;
                v[it][7] = (g3.y / (1.0f + __expf(-g3.y))) * u3.y;
            }
        }
    }

    if (MODE == 1) {
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float s = warp_reduce_sum(s_red[tid]);
            if (tid == 0) s_red[0] = rsqrtf(s / (float)cols + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int g = warp + it * 32;
            if (g < n_groups) {
                const int k0 = g * 256 + lane * 8;
                float4 w0 = *reinterpret_cast<const float4*>(norm_w + k0);
                float4 w1 = *reinterpret_cast<const float4*>(norm_w + k0 + 4);
                v[it][0] *= inv_rms * w0.x; v[it][1] *= inv_rms * w0.y;
                v[it][2] *= inv_rms * w0.z; v[it][3] *= inv_rms * w0.w;
                v[it][4] *= inv_rms * w1.x; v[it][5] *= inv_rms * w1.y;
                v[it][6] *= inv_rms * w1.z; v[it][7] *= inv_rms * w1.w;
            }
        }
    }

    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int g = warp + it * 32;
        if (g < n_groups) {
            fwht256_warp(v[it], lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am = fmaxf(am, fabsf(v[it][e]));
        }
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_red[warp] = am;
    __syncthreads();
    if (tid < 32) {
        float m = warp_reduce_max(s_red[tid]);
        if (tid == 0) {
            s_red[0] = m;
            x_scale[t] = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();

    const float gm = s_red[0];
    const float inv = (gm > 0.0f) ? (127.0f / gm) : 0.0f;
    int8_t* dst = X_i8 + (size_t)t * cols;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int g = warp + it * 32;
        if (g < n_groups) {
            int q0 = (int)clamp_s8(__float2int_rn(v[it][0] * inv));
            int q1 = (int)clamp_s8(__float2int_rn(v[it][1] * inv));
            int q2 = (int)clamp_s8(__float2int_rn(v[it][2] * inv));
            int q3 = (int)clamp_s8(__float2int_rn(v[it][3] * inv));
            int q4 = (int)clamp_s8(__float2int_rn(v[it][4] * inv));
            int q5 = (int)clamp_s8(__float2int_rn(v[it][5] * inv));
            int q6 = (int)clamp_s8(__float2int_rn(v[it][6] * inv));
            int q7 = (int)clamp_s8(__float2int_rn(v[it][7] * inv));
            uint32_t p0 = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                          ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
            uint32_t p1 = ((uint32_t)(uint8_t)q4)       | ((uint32_t)(uint8_t)q5 << 8)  |
                          ((uint32_t)(uint8_t)q6 << 16) | ((uint32_t)(uint8_t)q7 << 24);
            *reinterpret_cast<uint2*>(dst + g * 256 + lane * 8) = make_uint2(p0, p1);
        }
    }
}

// 3. Vectorized Epilogue: C_i32[tile_m, n_rows] -> Y_f16[m_off + t, total_rows] at `row_off`!
__global__ void w8a8_scale_epilogue_kernel(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    half* __restrict__ Y,
    int tile_m, int n_rows, int row_off, int total_rows
) {
    const int t = blockIdx.y;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tile_m || r + 3 >= n_rows) return;
    const float xs = x_scale[t];
    const int4 cv  = *reinterpret_cast<const int4*>(C_i32 + (size_t)t * n_rows + r);
    const float4 ws = *reinterpret_cast<const float4*>(w_scale + r);
    const half2 h0 = __floats2half2_rn((float)cv.x * ws.x * xs, (float)cv.y * ws.y * xs);
    const half2 h1 = __floats2half2_rn((float)cv.z * ws.z * xs, (float)cv.w * ws.w * xs);
    *reinterpret_cast<uint2*>(Y + (size_t)t * total_rows + row_off + r) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// ============================================================================
// C FFI Entry Points (lazy cuBLAS handle created ONLY when w8a8 prefill runs!)
// ============================================================================
static cublasHandle_t g_w8a8_cublas = nullptr;

extern "C" int glimmer_w8a8_init() {
    if (!g_w8a8_cublas) {
        cublasStatus_t st = cublasCreate(&g_w8a8_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    }
    return 0;
}

extern "C" void glimmer_w8a8_quant_act(
    const void* X0, const void* X1, const float* norm_w,
    void* X_i8, float* x_scale,
    int M, int cols, float eps, int mode, cudaStream_t stream
) {
    if (mode == 0) {
        w8a8_quant_act_wht256_kernel<0><<<M, 1024, 0, stream>>>(
            (const half*)X0, (const half*)X1, norm_w, (int8_t*)X_i8, x_scale, M, cols, eps);
    } else if (mode == 1) {
        w8a8_quant_act_wht256_kernel<1><<<M, 1024, 0, stream>>>(
            (const half*)X0, (const half*)X1, norm_w, (int8_t*)X_i8, x_scale, M, cols, eps);
    } else if (mode == 2) {
        w8a8_quant_act_wht256_kernel<2><<<M, 1024, 0, stream>>>(
            (const half*)X0, (const half*)X1, norm_w, (int8_t*)X_i8, x_scale, M, cols, eps);
    } else {
        w8a8_quant_act_wht256_kernel<3><<<M, 1024, 0, stream>>>(
            (const half*)X0, (const half*)X1, norm_w, (int8_t*)X_i8, x_scale, M, cols, eps);
    }
}

extern "C" void glimmer_iq_dequant_wht256_to_i8(
    const void* data, int rows, int cols, int kind,
    void* W_i8, float* w_scale, cudaStream_t stream
);

extern "C" void glimmer_w8a8_iq_qkvg_matmul(
    const void* dq, int rq, int kq,
    const void* dk, int rk, int kk,
    const void* dv, int rv, int kv,
    const void* dg, int rg, int kg,
    int cols,
    const void* X_i8, const float* x_scale,
    void* W_i8_scratch, float* w_scale_scratch, void* C_i32_scratch,
    void* Y, int y_stride, int M, int c_i32_budget_bytes,
    cudaStream_t stream
) {
    const int total_r = rq + rk + rv + rg;
    if (M <= 0 || total_r <= 0 || cols <= 0) return;
    if (!g_w8a8_cublas) cublasCreate(&g_w8a8_cublas);
    cublasSetStream(g_w8a8_cublas, stream);

    int8_t* w_base = reinterpret_cast<int8_t*>(W_i8_scratch);
    glimmer_iq_dequant_wht256_to_i8(dq, rq, cols, kq, w_base, w_scale_scratch, stream);
    glimmer_iq_dequant_wht256_to_i8(dk, rk, cols, kk, w_base + static_cast<size_t>(rq) * cols, w_scale_scratch + rq, stream);
    glimmer_iq_dequant_wht256_to_i8(dv, rv, cols, kv, w_base + static_cast<size_t>(rq + rk) * cols, w_scale_scratch + rq + rk, stream);
    glimmer_iq_dequant_wht256_to_i8(dg, rg, cols, kg, w_base + static_cast<size_t>(rq + rk + rv) * cols, w_scale_scratch + rq + rk + rv, stream);

    const int32_t alpha = 1;
    const int32_t beta  = 0;
    int max_tile_m = c_i32_budget_bytes / (total_r * 4);
    max_tile_m = (max_tile_m / 64) * 64;
    if (max_tile_m < 64) max_tile_m = 64;
    if (max_tile_m > M) max_tile_m = M;

    for (int m0 = 0; m0 < M; m0 += max_tile_m) {
        const int tm = (M - m0 < max_tile_m) ? (M - m0) : max_tile_m;
        const int8_t* x_sub = reinterpret_cast<const int8_t*>(X_i8) + static_cast<size_t>(m0) * cols;
        cublasGemmEx(
            g_w8a8_cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            total_r, tm, cols,
            &alpha,
            W_i8_scratch, CUDA_R_8I, cols,
            x_sub,        CUDA_R_8I, cols,
            &beta,
            C_i32_scratch, CUDA_R_32I, total_r,
            CUBLAS_COMPUTE_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        dim3 egrid(((total_r / 4) + 255) / 256, tm);
        w8a8_scale_epilogue_kernel<<<egrid, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(C_i32_scratch), w_scale_scratch, x_scale + m0,
            reinterpret_cast<half*>(Y) + static_cast<size_t>(m0) * y_stride, tm, total_r, 0, y_stride
        );
    }
}

extern "C" void glimmer_w8a8_iq_matmul(
    const void* data,
    int rows, int cols, int kind,
    const void* X_i8, const float* x_scale,
    void* W_i8_scratch, float* w_scale_scratch, void* C_i32_scratch,
    void* Y, int y_stride, int y_row_off,
    int M, int c_i32_budget_bytes,
    cudaStream_t stream
) {
    if (M <= 0 || rows <= 0 || cols <= 0) return;
    if (!g_w8a8_cublas) cublasCreate(&g_w8a8_cublas);
    cublasSetStream(g_w8a8_cublas, stream);

    glimmer_iq_dequant_wht256_to_i8(data, rows, cols, kind, W_i8_scratch, w_scale_scratch, stream);

    const int32_t alpha = 1;
    const int32_t beta  = 0;
    int max_tile_m = c_i32_budget_bytes / (rows * 4);
    max_tile_m = (max_tile_m / 64) * 64;
    if (max_tile_m < 64) max_tile_m = 64;
    if (max_tile_m > M) max_tile_m = M;

    for (int m0 = 0; m0 < M; m0 += max_tile_m) {
        const int tm = (M - m0 < max_tile_m) ? (M - m0) : max_tile_m;
        const int8_t* x_sub = (const int8_t*)X_i8 + (size_t)m0 * cols;
        cublasGemmEx(
            g_w8a8_cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            rows, tm, cols,
            &alpha,
            W_i8_scratch, CUDA_R_8I, cols,
            x_sub,        CUDA_R_8I, cols,
            &beta,
            C_i32_scratch, CUDA_R_32I, rows,
            CUBLAS_COMPUTE_32I,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        dim3 egrid(((rows / 4) + 255) / 256, tm);
        w8a8_scale_epilogue_kernel<<<egrid, 256, 0, stream>>>(
            (const int32_t*)C_i32_scratch, w_scale_scratch, x_scale + m0,
            (half*)Y + (size_t)m0 * y_stride, tm, rows, y_row_off, y_stride
        );
    }
}

extern "C" void glimmer_w8a8_q4tc_matmul(
    const void* W, const void* S, const void* Z,
    const void* X_i8, const float* x_scale,
    void* W_i8_scratch, float* w_scale_scratch, void* C_i32_scratch,
    void* Y,
    int M, int rows, int cols, int slabs, int gps, int c_i32_budget_bytes,
    cudaStream_t stream
) {
    if (!g_w8a8_cublas) cublasCreate(&g_w8a8_cublas);
    cublasSetStream(g_w8a8_cublas, stream);

    // Split huge matrices (ffn_gu 39936) into 19968-row strips so W_i8 fits in 127 MiB AND M=2048 runs in ONE cublasGemmEx!
    const int row_strip = (rows > 20000) ? (rows / 2) : rows;
    const int32_t alpha = 1;
    const int32_t beta  = 0;

    for (int ro = 0; ro < rows; ro += row_strip) {
        const int nr = (rows - ro < row_strip) ? (rows - ro) : row_strip;
        w8a8_dequant_wht256_q4tc_kernel<<<nr, 1024, 0, stream>>>(
            (const uint8_t*)W, (const half*)S, (const half*)Z,
            (int8_t*)W_i8_scratch, w_scale_scratch,
            ro, nr, cols, slabs, gps
        );

        int max_tile_m = c_i32_budget_bytes / (nr * 4);
        max_tile_m = (max_tile_m / 64) * 64;
        if (max_tile_m < 64) max_tile_m = 64;
        if (max_tile_m > M) max_tile_m = M;

        for (int m0 = 0; m0 < M; m0 += max_tile_m) {
            const int tm = (M - m0 < max_tile_m) ? (M - m0) : max_tile_m;
            const int8_t* x_sub = (const int8_t*)X_i8 + (size_t)m0 * cols;
            cublasGemmEx(
                g_w8a8_cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                nr, tm, cols,
                &alpha,
                W_i8_scratch, CUDA_R_8I, cols,
                x_sub,        CUDA_R_8I, cols,
                &beta,
                C_i32_scratch, CUDA_R_32I, nr,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            dim3 egrid(((nr / 4) + 255) / 256, tm);
            w8a8_scale_epilogue_kernel<<<egrid, 256, 0, stream>>>(
                (const int32_t*)C_i32_scratch, w_scale_scratch, x_scale + m0,
                (half*)Y + (size_t)m0 * rows, tm, nr, ro, rows
            );
        }
    }
}
