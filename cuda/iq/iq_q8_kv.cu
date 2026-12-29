#include "common.cuh"
#include <mutex>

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

// ============================================================================
// Split-K Q8_0 MMA for narrow matrices (M > 8, n_tiles <= 32)
// ============================================================================
// The generic warpsplit/chunk paths launch 2-8 CTAs for narrow Q8_0
// matrices (e.g. attn_k/attn_v [256, 6656], n_tiles = 16) at M = 17..64.
// These kernels split the n_groups (256-column) dimension across CTAs
// instead, reaching >= 128 CTAs on 82 SMs, and reduce fp32 partials in
// split order. The per-k32 math is copied verbatim from
// gemv_q8_kv_pair_mma_kernel above -- the same formula used by
// decode_k32_codes<Q8_0> (iq_decode.cuh:216-223) and mma_accum_k32
// (iq_decode.cuh:615-620): mma_m16n8k32_s8 over the raw Q8_0 int8 codes,
// scaled per k32 by sx * half2 scale (low for d0/d1, high for d2/d3).
// xsum16 plays no role for Q8_0 (no mean term). Only the fp32 summation
// order across split boundaries differs from a non-split launch; the
// integer MMA dots and every per-k32 product are identical. Y is __half
// in both entry points, so partials go to a cached fp32 scratch buffer
// (never atomicAdd into the fp16 output) and a reduce kernel performs
// the single __float2half conversion per output element.
// ============================================================================

// Split-K single-matrix kernel: grid ((mb * n_tiles) + tile) * n_splits + split.
// Partials layout: [((split * n_mb + mb) * n_tiles + tile) * 16 + ri] * M + tok.
template <int TN>
__global__ void __launch_bounds__(256, 2)
q8_0_splitk_mma_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    float* __restrict__ partials,
    int n_tiles, int n_mb, int n_splits, int M, int m_pad
) {
    const int split = blockIdx.x % n_splits;
    const int rem = blockIdx.x / n_splits;
    const int tile = rem % n_tiles;
    const int mb = rem / n_tiles;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int nt_base = mb * TN;
    // This CTA owns only [g_begin, g_end) of the 256-column groups; the
    // remaining splits cover the rest, so every group is processed once.
    const int g_begin = (split * n_groups) / n_splits;
    const int g_end = ((split + 1) * n_groups) / n_splits;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int g = wid + g_begin; g < g_end; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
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
                    acc[nt][0] += sx0 * s0_r * static_cast<float>(d0);
                    acc[nt][1] += sx1 * s0_r * static_cast<float>(d1);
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
        s_red[wid][r][t0] = acc[nt][0];
        s_red[wid][r][t0 + 1] = acc[nt][1];
        s_red[wid][r + 8][t0] = acc[nt][2];
        s_red[wid][r + 8][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int nm = TN * 8;
    const size_t partial_base = static_cast<size_t>(((split * n_mb + mb) * n_tiles + tile) * 16) * static_cast<size_t>(M);
    for (int idx = tid; idx < 16 * nm; idx += 256) {
        const int ri = idx / nm;
        const int tok_l = idx - ri * nm;
        const int tok = nt_base * 8 + tok_l;
        const int row = tile * 16 + ri;
        if (tok < M && row < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][tok_l];
            partials[partial_base + ri * M + tok] = sum;
        }
    }
}

// Reduces q8_0_splitk_mma_kernel partials into __half Y in split order.
// Grid: n_tiles * n_mb (one CTA per (mb, tile)). A CTA handles only its
// mb's token window [mb * TN * 8, min((mb + 1) * TN * 8, M)) -- the same
// window the split kernel wrote partials for -- so no output element is
// written by more than one reduce CTA.
template <int TN>
__global__ void __launch_bounds__(256)
q8_0_splitk_reduce_kernel(
    const float* __restrict__ partials,
    __half* __restrict__ Y,
    int rows, int n_tiles, int n_mb, int n_splits, int y_stride, int M
) {
    const int tile = blockIdx.x % n_tiles;
    const int mb = blockIdx.x / n_tiles;
    const int tok_begin = mb * TN * 8;
    const int nm = TN * 8;
    for (int idx = threadIdx.x; idx < 16 * nm; idx += 256) {
        const int ri = idx / nm;
        const int tok = tok_begin + (idx - ri * nm);
        if (tok >= M) continue;
        const int row = tile * 16 + ri;
        if (row >= rows) continue;
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            sum += partials[static_cast<size_t>(((s * n_mb + mb) * n_tiles + tile) * 16 + ri) * static_cast<size_t>(M) + static_cast<size_t>(tok)];
        }
        Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
    }
}

// Split-K K+V pair kernel: grid ((mb * pair_blocks) + rem_b) * n_splits + split,
// rem_b in [0, pair_blocks) selects tile and K/V exactly as in
// gemv_q8_kv_pair_mma_kernel. Partials layout:
// [((split * n_mb + mb) * pair_blocks + rem_b) * 16 + ri] * M + tok.
template <int TN>
__global__ void __launch_bounds__(256, 2)
gemv_q8_kv_pair_splitk_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    int kv_rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    float* __restrict__ partials,
    int pair_blocks, int n_mb, int n_splits, int M, int m_pad
) {
    const int split = blockIdx.x % n_splits;
    const int rem = blockIdx.x / n_splits;
    const int mb = rem / pair_blocks;
    const int rem_b = rem - mb * pair_blocks;
    const int n_tiles_each = pair_blocks / 2;
    const int is_v = (rem_b >= n_tiles_each) ? 1 : 0;
    const int tile = is_v ? (rem_b - n_tiles_each) : rem_b;
    const uint8_t* W = is_v ? Wv : Wk;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    const int nt_base = mb * TN;
    const int g_begin = (split * n_groups) / n_splits;
    const int g_end = ((split + 1) * n_groups) / n_splits;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int g = wid + g_begin; g < g_end; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * 4352;
        const uint2* qs = reinterpret_cast<const uint2*>(slab);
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
                    acc[nt][0] += sx0 * s0_r * static_cast<float>(d0);
                    acc[nt][1] += sx1 * s0_r * static_cast<float>(d1);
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
        s_red[wid][r][t0] = acc[nt][0];
        s_red[wid][r][t0 + 1] = acc[nt][1];
        s_red[wid][r + 8][t0] = acc[nt][2];
        s_red[wid][r + 8][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int nm = TN * 8;
    const size_t partial_base = static_cast<size_t>(((split * n_mb + mb) * pair_blocks + rem_b) * 16) * static_cast<size_t>(M);
    for (int idx = tid; idx < 16 * nm; idx += 256) {
        const int ri = idx / nm;
        const int tok_l = idx - ri * nm;
        const int tok = nt_base * 8 + tok_l;
        const int row = tile * 16 + ri;
        if (tok < M && row < kv_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][ri][tok_l];
            partials[partial_base + ri * M + tok] = sum;
        }
    }
}

// Reduces gemv_q8_kv_pair_splitk_kernel partials into __half Yk/Yv in
// split order. Grid: pair_blocks * n_mb (one CTA per (mb, rem_b)). As in
// q8_0_splitk_reduce_kernel, a CTA handles only its mb's token window.
template <int TN>
__global__ void __launch_bounds__(256)
q8_kv_pair_reduce_kernel(
    const float* __restrict__ partials,
    __half* __restrict__ Yk, __half* __restrict__ Yv,
    int kv_rows, int n_tiles_each, int n_mb, int n_splits, int y_stride, int M
) {
    const int pair_blocks = n_tiles_each * 2;
    const int rem_b = blockIdx.x % pair_blocks;
    const int mb = blockIdx.x / pair_blocks;
    const int is_v = (rem_b >= n_tiles_each) ? 1 : 0;
    const int tile = is_v ? (rem_b - n_tiles_each) : rem_b;
    __half* Y = is_v ? Yv : Yk;
    const int tok_begin = mb * TN * 8;
    const int nm = TN * 8;
    for (int idx = threadIdx.x; idx < 16 * nm; idx += 256) {
        const int ri = idx / nm;
        const int tok = tok_begin + (idx - ri * nm);
        if (tok >= M) continue;
        const int row = tile * 16 + ri;
        if (row >= kv_rows) continue;
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            sum += partials[static_cast<size_t>(((s * n_mb + mb) * pair_blocks + rem_b) * 16 + ri) * static_cast<size_t>(M) + static_cast<size_t>(tok)];
        }
        Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
    }
}

// Smallest split factor in {1, 2, 4, 8} (never above n_groups) that lifts
// base_ctas to >= 128, i.e. at least one full wave over 82 SMs. Returns 1
// when no split is needed.
static int q8_splitk_splits(int base_ctas, int n_groups) {
    if (n_groups < 2) return 1;
    int splits = 1;
    while (splits * 2 <= 8 && splits * 2 <= n_groups && base_ctas * splits < 128) splits *= 2;
    return splits;
}

// Fixed, preallocated fp32 partial scratch shared by the split-K
// launches below. The buffer is allocated once at its worst-case size
// (Q8_SPLITK_MAX_ELEMS floats = 2.0 MiB), is NEVER resized and NEVER
// cudaFree'd, so no cudaMalloc/cudaFree can happen during CUDA Graph
// capture and a captured graph cannot use-after-free a reallocated
// buffer. Partials are fully overwritten by every launch (every
// (split, mb, tile, ri, tok < M) slot is written once), so no zeroing
// is needed. Requests above Q8_SPLITK_MAX_ELEMS return nullptr and the
// caller falls through to a direct kernel instead of resizing.
static constexpr size_t Q8_SPLITK_MAX_ELEMS = 2ULL * 8ULL * 512ULL * 64ULL;  // 524,288 floats
static float* g_q8_splitk_partials = nullptr;
static std::mutex g_q8_splitk_partials_mutex;

extern "C" void glimmer_q8_splitk_init(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_q8_splitk_partials_mutex);
    if (g_q8_splitk_partials != nullptr) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    float* p = nullptr;
    if (cudaMalloc(&p, Q8_SPLITK_MAX_ELEMS * sizeof(float)) == cudaSuccess) {
        g_q8_splitk_partials = p;
    }
}

static float* q8_splitk_get_partials(size_t elems, cudaStream_t stream) {
    if (elems > Q8_SPLITK_MAX_ELEMS) return nullptr;
    if (g_q8_splitk_partials != nullptr) return g_q8_splitk_partials;
    std::lock_guard<std::mutex> lock(g_q8_splitk_partials_mutex);
    if (g_q8_splitk_partials != nullptr) return g_q8_splitk_partials;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
    float* p = nullptr;
    if (cudaMalloc(&p, Q8_SPLITK_MAX_ELEMS * sizeof(float)) == cudaSuccess) {
        g_q8_splitk_partials = p;
        return p;
    }
    return nullptr;
}

// Q8_0 narrow-matrix matmul for 8 < M <= 64 (TN = 2, split-K over
// n_groups). Called from iq_dispatch.cu when kind == IQ_KIND_Q8_0,
// n_tiles <= 32, and cols >= 256 (n_groups >= 1). Returns false when
// split-K is not applicable (M out of range, splits <= 1, or no
// partials buffer) so the caller falls through to the direct kernel;
// returns true only after launching the split-K and reduce kernels.
// xsum16 is unused: Q8_0 has no mean term (iq_decode.cuh:615-620).
bool launch_q8_0_narrow_splitk(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_tiles = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    const int total_nt = (m_pad + 7) >> 3;
    if (M <= 8 || M > 64 || n_tiles <= 0 || n_groups < 1 || total_nt < 1) return false;
    const int n_mb = (total_nt + 1) >> 1;
    const int splits = q8_splitk_splits(n_tiles * n_mb, n_groups);
    if (splits <= 1) return false;
    float* partials = q8_splitk_get_partials(
        static_cast<size_t>(splits) * static_cast<size_t>(n_mb) * static_cast<size_t>(n_tiles) * 16U * static_cast<size_t>(M), stream);
    if (partials == nullptr) return false;
    q8_0_splitk_mma_kernel<2><<<n_tiles * n_mb * splits, 256, 0, stream>>>(
        W, rows, cols, xq_u2, sx32, partials, n_tiles, n_mb, splits, M, m_pad);
    q8_0_splitk_reduce_kernel<2><<<n_tiles * n_mb, 256, 0, stream>>>(
        partials, Y, rows, n_tiles, n_mb, splits, y_stride, M);
    return true;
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
        // TN=4 at M = 17..32 (1 -> 2 m-blocks) and M = 33..64 (2 -> 3..4).
        // At M = 17..32 that is still only 64 CTAs for kv_rows = 256
        // (pair_blocks = 32, n_mb = 2), below the 82 SMs; split-K over
        // n_groups lifts it to >= 128 CTAs. The M >= 49 launches already
        // reach 128 CTAs unsplit (n_mb = 4) and keep the direct kernel.
        const int n_mb = (total_nt + 1) >> 1;
        const int splits = q8_splitk_splits(pair_blocks * n_mb, cols >> 8);
        if (splits > 1) {
            float* partials = q8_splitk_get_partials(
                static_cast<size_t>(splits) * static_cast<size_t>(n_mb) * static_cast<size_t>(pair_blocks) * 16U * static_cast<size_t>(M), stream);
            if (partials != nullptr) {
                gemv_q8_kv_pair_splitk_kernel<2><<<pair_blocks * n_mb * splits, 256, 0, stream>>>(
                    Wk, Wv, kv_rows, cols, xq_u, sx32, partials,
                    pair_blocks, n_mb, splits, M, m_pad);
                q8_kv_pair_reduce_kernel<2><<<pair_blocks * n_mb, 256, 0, stream>>>(
                    partials, Ykh, Yvh, kv_rows, n_tiles_each, n_mb, splits, y_stride, M);
                return;
            }
            // No fixed partials buffer (oversized request, capture, or
            // OOM): fall through to the direct TN=2 launch, which
            // computes the same result without split-K.
        }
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
