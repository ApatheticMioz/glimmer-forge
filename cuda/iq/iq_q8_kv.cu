#include "common.cuh"

// Fused Q8_0 K+V pair kernels and their extern "C" entry points
// (moved verbatim from cuda/glimmer_iq.cu). The extern "C" functions
// launch the kernels defined above in this same translation unit.

// Fused Q8_0 K+V pair GEMV for M == 1 (1 launch, 32 CTAs on 82 SMs, 8-way split-K/tile).
// ISTA GSQ-RCO IQ3_XXS uses Q8_0 for attn_k and attn_v on all 52 layers.
__global__ void __launch_bounds__(256, 4)
gemv_q8_kv_pair_m1_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    int kv_rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    __half* __restrict__ Yk,
    __half* __restrict__ Yv,
    int m_pad
) {
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int is_v         = (blockIdx.x >= n_tiles_each) ? 1 : 0;
    const int tile         = is_v ? (blockIdx.x - n_tiles_each) : blockIdx.x;
    const uint8_t* W       = is_v ? Wv : Wk;
    __half* Y              = is_v ? Yv : Yk;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;

    float acc_r = 0.0f, acc_r8 = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
        const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(slab + 4096);
        #pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint2 q0 = __ldg(&qs[(k32 * 2 + 0) * 32 + lane]);
            const uint2 q1 = __ldg(&qs[(k32 * 2 + 1) * 32 + lane]);
            const uint32_t d_pair = __ldg(&d_ptr[k32 * 8 + r]);
            float s0_r, s0_hi;
            half2_to_floats(d_pair, s0_r, s0_hi);
            const int g32 = g * 8 + k32;
            const uint2 xv = __ldg(&xq_u2[static_cast<size_t>(g32) * 4 + c]);
            const float sx = __ldg(&sx32[static_cast<size_t>(g32) * m_pad]);
            int dot_r  = __dp4a(static_cast<int>(q0.x), static_cast<int>(xv.x),
                                __dp4a(static_cast<int>(q1.x), static_cast<int>(xv.y), 0));
            int dot_r8 = __dp4a(static_cast<int>(q0.y), static_cast<int>(xv.x),
                                __dp4a(static_cast<int>(q1.y), static_cast<int>(xv.y), 0));
            dot_r  += iq_shfl_xor_i32_fast(dot_r, 1);
            dot_r  += iq_shfl_xor_i32_fast(dot_r, 2);
            dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 1);
            dot_r8 += iq_shfl_xor_i32_fast(dot_r8, 2);
            acc_r  += sx * s0_r  * static_cast<float>(dot_r);
            acc_r8 += sx * s0_hi * static_cast<float>(dot_r8);
        }
    }

    __shared__ float s_red[8][16];
    if (c == 0) {
        s_red[wid][r]     = acc_r;
        s_red[wid][r + 8] = acc_r8;
    }
    __syncthreads();

    if (tid < 16) {
        const int row = tile * 16 + tid;
        if (row < kv_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
            Y[row] = __float2half(sum);
        }
    }
}

template <int TN>
__global__ void __launch_bounds__(256, 2)
gemv_q8_kv_pair_mma_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    int kv_rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    __half* __restrict__ Yk,
    __half* __restrict__ Yv,
    int y_stride, int M, int m_pad
) {
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int pair_blocks  = n_tiles_each * 2;
    const int mb           = blockIdx.x / pair_blocks;
    const int rem_b        = blockIdx.x - mb * pair_blocks;
    const int is_v         = (rem_b >= n_tiles_each) ? 1 : 0;
    const int tile         = is_v ? (rem_b - n_tiles_each) : rem_b;
    const uint8_t* W       = is_v ? Wv : Wk;
    __half* Y              = is_v ? Yv : Yk;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int nt_base  = mb * TN;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab   = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs       = reinterpret_cast<const uint2*>(slab);
        const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(slab + 4096);
        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            const uint2 q0 = __ldg(&qs[(k32 * 2 + 0) * 32 + lane]);
            const uint2 q1 = __ldg(&qs[(k32 * 2 + 1) * 32 + lane]);
            float s0_r, s0_hi;
            half2_to_floats(__ldg(&d_ptr[k32 * 8 + r]), s0_r, s0_hi);
            const int g32 = g * 8 + k32;
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                const int g_nt = nt_base + nt;
                if (g_nt < total_nt) {
                    const uint2 xv = __ldg(&xq_u2[(static_cast<size_t>(g32) * total_nt + g_nt) * 32 + lane]);
                    const int t0 = g_nt * 8 + 2 * c;
                    const int t1 = t0 + 1;
                    const float sx0 = (t0 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t0]) : 0.0f;
                    const float sx1 = (t1 < M) ? __ldg(&sx32[static_cast<size_t>(g32) * m_pad + t1]) : 0.0f;
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, q0.x, q0.y, q1.x, q1.y, xv.x, xv.y);
                    acc[nt][0] += sx0 * s0_r  * static_cast<float>(d0);
                    acc[nt][1] += sx1 * s0_r  * static_cast<float>(d1);
                    acc[nt][2] += sx0 * s0_hi * static_cast<float>(d2);
                    acc[nt][3] += sx1 * s0_hi * static_cast<float>(d3);
                }
            }
        }
    }

    __shared__ float s_red[8][16][TN * 8];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        const int t0 = nt * 8 + 2 * c;
        s_red[wid][r][t0]         = acc[nt][0];
        s_red[wid][r][t0 + 1]     = acc[nt][1];
        s_red[wid][r + 8][t0]     = acc[nt][2];
        s_red[wid][r + 8][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int nm = TN * 8;
    for (int idx = tid; idx < 16 * nm; idx += 256) {
        const int ri    = idx / nm;
        const int tok_l = idx - ri * nm;
        const int tok   = nt_base * 8 + tok_l;
        const int row   = tile * 16 + ri;
        if (tok < M && row < kv_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][tok_l];
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
        }
    }
}

extern "C" {

void glimmer_iq_q8_kv_pair_mma(
    const void* data_k,
    const void* data_v,
    int kv_rows, int cols,
    const void* xq, const float* sx32,
    void* Yk, void* Yv,
    int y_stride, int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0 || kv_rows <= 0 || cols <= 0) return;
    const int n_tiles_each = (kv_rows + 15) >> 4;
    const int pair_blocks  = n_tiles_each * 2;
    const int total_nt     = (m_pad + 7) >> 3;
    const uint8_t* Wk = reinterpret_cast<const uint8_t*>(data_k);
    const uint8_t* Wv = reinterpret_cast<const uint8_t*>(data_v);
    const uint2*   xq_u = reinterpret_cast<const uint2*>(xq);
    __half*        Ykh = reinterpret_cast<__half*>(Yk);
    __half*        Yvh = reinterpret_cast<__half*>(Yv);
    if (M <= 8) {
        gemv_q8_kv_pair_mma_kernel<1><<<pair_blocks, 256, 0, stream>>>(
            Wk, Wv, kv_rows, cols, xq_u, sx32, Ykh, Yvh, y_stride, M, m_pad);
    } else {
        // TN=2 with n_mb = ceil(total_nt / 2) doubles the CTA count vs
        // TN=4 at M = 17..32 (1 -> 2 m-blocks) and M = 33..64 (2 -> 3..4),
        // saturating all 82 SMs for narrow kv_rows (pair_blocks = 32..64).
        // The kernel bounds-checks g_nt < total_nt per token block.
        const int n_mb = (total_nt + 1) >> 1;
        gemv_q8_kv_pair_mma_kernel<2><<<pair_blocks * n_mb, 256, 0, stream>>>(
            Wk, Wv, kv_rows, cols, xq_u, sx32, Ykh, Yvh, y_stride, M, m_pad);
    }
}

void glimmer_iq_q8_kv_pair_m1(
    const void* data_k,
    const void* data_v,
    int kv_rows, int cols,
    const void* xq, const float* sx32,
    void* Yk, void* Yv,
    int m_pad, cudaStream_t stream
) {
    if (kv_rows <= 0 || cols <= 0) return;
    const int n_tiles_each = (kv_rows + 15) >> 4;
    gemv_q8_kv_pair_m1_kernel<<<n_tiles_each * 2, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(data_k),
        reinterpret_cast<const uint8_t*>(data_v),
        kv_rows, cols,
        reinterpret_cast<const uint2*>(xq),
        sx32,
        reinterpret_cast<__half*>(Yk),
        reinterpret_cast<__half*>(Yv),
        m_pad
    );
}

} // extern "C"
