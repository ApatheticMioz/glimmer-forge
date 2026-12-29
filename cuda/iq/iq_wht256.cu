#include "common.cuh"

// WHT-256 IQ dequant-to-i8 kernels and entry point (moved verbatim
// from cuda/glimmer_iq.cu).

// ============================================================================
// WHT-256 IQ Dequant -> W_i8[rows, cols] + w_scale[rows] (Single-Pass SMEM)
//   Reused by glimmer_w8a8_iq_matmul for 284-TOPS INT8 Tensor Core prefill (M >= 128).
// ============================================================================
__device__ __forceinline__ int8_t iq_clamp_s8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ void iq_fwht256_warp(float v[8], int lane) {
    constexpr uint32_t kWhtSignsIq[8] = {
        0x59bf832bu, 0xd2bdb308u, 0x6525a969u, 0xa2fdd3fcu,
        0xdedfdf38u, 0xffb8d123u, 0x3dee1c54u, 0x6b38fbd8u
    };
    const uint32_t mask = kWhtSignsIq[lane >> 2];
    const int bit0 = (lane & 3) * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((mask >> (bit0 + e)) & 1u) v[e] = -v[e];
    }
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
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool upper = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float p = iq_shfl_xor_f32_fast(v[e], m);
            v[e] = upper ? (p - v[e]) : (v[e] + p);
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= 0.0625f;
}

template <int KIND>
__global__ void __launch_bounds__(256, 3)
iq_dequant_wht256_to_i8_kernel(
    const uint8_t* __restrict__ W,
    int8_t* __restrict__ W_i8,
    float* __restrict__ w_scale,
    int rows, int cols
) {
    extern __shared__ uint8_t dyn_smem[];
    __half* const s_row0 = reinterpret_cast<__half*>(dyn_smem);
    __half* const s_row1 = s_row0 + cols;
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 :
        (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) ? 16384 : 0;
    // Keep IQ1_* tables on __ldg() when K > 10000 so total dynamic SMEM stays <= 99 KiB.
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0 && TBL_BYTES <= 8192);
    uint8_t* const s_grid = reinterpret_cast<uint8_t*>(s_row1 + cols);

    const int pair_idx = blockIdx.x;
    const int tile     = pair_idx >> 3;
    const int r        = pair_idx & 7;
    const int row0     = tile * 16 + r;
    const int row1     = row0 + 8;
    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int k32      = lane >> 2;
    const int c        = lane & 3;
    const int q_lane   = (r << 2) | c;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);

    if constexpr (USE_SMEM_TBL) {
        const void* tbl_src = nullptr;
        if constexpr (KIND == IQ_KIND_IQ3_XXS) tbl_src = c_iq3xxs_grid;
        else if constexpr (KIND == IQ_KIND_IQ3_S) tbl_src = c_iq3s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_S) tbl_src = c_iq2s_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XS) tbl_src = c_iq2xs_grid;
        else if constexpr (KIND == IQ_KIND_IQ2_XXS) tbl_src = c_iq2xxs_grid;
        constexpr int N16 = TBL_BYTES / 16;
        for (int i = tid; i < N16; i += 256) {
            reinterpret_cast<uint4*>(s_grid)[i] = reinterpret_cast<const uint4*>(tbl_src)[i];
        }
        __syncthreads();
    }

    constexpr bool SPLIT_SCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                                  KIND == IQ_KIND_IQ1_M);

    // Pass A: single global read of IQ slabs -> exact decoded halfs in s_row0/s_row1
    for (int g = wid; g < n_groups; g += 8) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        const IqDecodedK32<KIND> dec =
            decode_k32_codes<KIND, USE_SMEM_TBL>(slab, k32, q_lane, r, c, s_grid);

        const float sr0 = dec.s0_r;
        const float sr1 = SPLIT_SCALE ? dec.s1_r : dec.s0_r;
        const float sh0 = dec.s0_hi;
        const float sh1 = SPLIT_SCALE ? dec.s1_hi : dec.s0_hi;

        const float mr0 = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K) ? dec.m0_r
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s0_r * ((c < 2) ? dec.dlt0_r : dec.dlt1_r))
                        : 0.0f;
        const float mr1 = (KIND == IQ_KIND_Q4K) ? dec.m0_r
                        : (KIND == IQ_KIND_Q2K) ? dec.m1_r
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s1_r * ((c < 2) ? dec.dlt2_r : dec.dlt3_r))
                        : 0.0f;
        const float mh0 = (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K) ? dec.m0_hi
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s0_hi * ((c < 2) ? dec.dlt0_hi : dec.dlt1_hi))
                        : 0.0f;
        const float mh1 = (KIND == IQ_KIND_Q4K) ? dec.m0_hi
                        : (KIND == IQ_KIND_Q2K) ? dec.m1_hi
                        : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                        : (KIND == IQ_KIND_IQ1_M) ? (dec.s1_hi * ((c < 2) ? dec.dlt2_hi : dec.dlt3_hi))
                        : 0.0f;

        const int base0 = g * 256 + k32 * 32 + c * 4;
        const int base1 = base0 + 16;
        auto pack_h4 = [](uint32_t u, float s, float m) -> uint2 {
            float f0 = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), s, m);
            float f1 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), s, m);
            float f2 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), s, m);
            float f3 = fmaf(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), s, m);
            half2 h0 = __floats2half2_rn(f0, f1);
            half2 h1 = __floats2half2_rn(f2, f3);
            return make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        };
        if (row0 < rows) {
            *reinterpret_cast<uint2*>(s_row0 + base0) = pack_h4(dec.a0, sr0, mr0);
            *reinterpret_cast<uint2*>(s_row0 + base1) = pack_h4(dec.a2, sr1, mr1);
        }
        if (row1 < rows) {
            *reinterpret_cast<uint2*>(s_row1 + base0) = pack_h4(dec.a1, sh0, mh0);
            *reinterpret_cast<uint2*>(s_row1 + base1) = pack_h4(dec.a3, sh1, mh1);
        }
    }
    __syncthreads();

    // Pass B: in-place WHT-256 on s_row0/s_row1 + per-row amax
    float am0 = 0.0f, am1 = 0.0f;
    for (int g = wid; g < n_groups; g += 8) {
        const int off = g * 256 + lane * 8;
        if (row0 < rows) {
            const uint4 u = *reinterpret_cast<const uint4*>(s_row0 + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            iq_fwht256_warp(v, lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am0 = fmaxf(am0, fabsf(v[e]));
            half2 h0 = __floats2half2_rn(v[0], v[1]);
            half2 h1 = __floats2half2_rn(v[2], v[3]);
            half2 h2 = __floats2half2_rn(v[4], v[5]);
            half2 h3 = __floats2half2_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(s_row0 + off) = make_uint4(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        }
        if (row1 < rows) {
            const uint4 u = *reinterpret_cast<const uint4*>(s_row1 + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            iq_fwht256_warp(v, lane);
            #pragma unroll
            for (int e = 0; e < 8; ++e) am1 = fmaxf(am1, fabsf(v[e]));
            half2 h0 = __floats2half2_rn(v[0], v[1]);
            half2 h1 = __floats2half2_rn(v[2], v[3]);
            half2 h2 = __floats2half2_rn(v[4], v[5]);
            half2 h3 = __floats2half2_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(s_row1 + off) = make_uint4(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        }
    }

    __shared__ float s_max0[8], s_max1[8];
    am0 = warp_reduce_max(am0);
    am1 = warp_reduce_max(am1);
    if (lane == 0) {
        s_max0[wid] = am0;
        s_max1[wid] = am1;
    }
    __syncthreads();
    if (tid == 0) {
        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m0 = fmaxf(m0, s_max0[w]);
            m1 = fmaxf(m1, s_max1[w]);
        }
        s_max0[0] = m0;
        s_max1[0] = m1;
        if (row0 < rows) w_scale[row0] = (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
        if (row1 < rows) w_scale[row1] = (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
    }
    __syncthreads();

    // Pass C: uint2 stores to W_i8.  Small outputs stay cacheable
    // for the following cublasGemmEx; large outputs stream
    // (bypass L2 pollute so IQ slabs stay hot!).
    const float inv0 = (s_max0[0] > 0.0f) ? (127.0f / s_max0[0]) : 0.0f;
    const float inv1 = (s_max1[0] > 0.0f) ? (127.0f / s_max1[0]) : 0.0f;
    const bool cacheable_store =
        (static_cast<size_t>(rows) * static_cast<size_t>(cols) <= 4ULL * 1024 * 1024);
    for (int g = wid; g < n_groups; g += 8) {
        const int off = g * 256 + lane * 8;
        auto write_row = [&](const __half* src, int row, float inv) {
            const uint4 u = *reinterpret_cast<const uint4*>(src + off);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
            uint32_t p0 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.x * inv)))))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.y * inv)))) << 8)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.x * inv)))) << 16)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.y * inv)))) << 24);
            uint32_t p1 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.x * inv)))))
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.y * inv)))) << 8)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.x * inv)))) << 16)
                        | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.y * inv)))) << 24);
            uint2* dst = reinterpret_cast<uint2*>(W_i8 + static_cast<size_t>(row) * cols + off);
            if (cacheable_store) {
                *dst = make_uint2(p0, p1);
            } else {
                __stcs(dst, make_uint2(p0, p1));
            }
        };
        if (row0 < rows) write_row(s_row0, row0, inv0);
        if (row1 < rows) write_row(s_row1, row1, inv1);
    }
}

__device__ __forceinline__ void iq_transpose_c4_to_contig8(
    uint32_t lo, uint32_t hi, int c, uint32_t& o0, uint32_t& o1
) {
    const bool is_hi  = (c & 2) != 0;
    const bool is_odd = (c & 1) != 0;
    const uint32_t r1 = __shfl_xor_sync(0xffffffffu, is_hi ? lo : hi, 2);
    const uint32_t m1 = is_hi ? hi : lo;
    const uint32_t x  = is_hi ? r1 : m1;
    const uint32_t y  = is_hi ? m1 : r1;
    const uint32_t r2 = __shfl_xor_sync(0xffffffffu, is_odd ? x : y, 1);
    o0 = is_odd ? r2 : x;
    o1 = is_odd ? y : r2;
}

// Scalar form throughout: a float v[8] local array inside this helper
// (and float v[8] caller arrays) was placed in local memory for the
// IQ3_XXS <26, 3, 1> instantiation -- exactly the 32 B stack frame with
// 0 register spills. Eight scalars keep the working set in registers;
// the butterfly stages below are the same operations, in the same order.
__device__ __forceinline__ void iq_fwht256_to_h2(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    int lane, half2 h[4]
) {
    // Constant-select instead of a kWhtSignsIq[8] array: indexing that
    // array by (lane >> 2) made ptxas materialize the table in local
    // memory (the 32 B stack frame above, with 0 register spills).
    const uint32_t mask =
        (lane >> 2) == 0 ? 0x59bf832bu :
        (lane >> 2) == 1 ? 0xd2bdb308u :
        (lane >> 2) == 2 ? 0x6525a969u :
        (lane >> 2) == 3 ? 0xa2fdd3fcu :
        (lane >> 2) == 4 ? 0xdedfdf38u :
        (lane >> 2) == 5 ? 0xffb8d123u :
        (lane >> 2) == 6 ? 0x3dee1c54u : 0x6b38fbd8u;
    const int bit0 = (lane & 3) * 8;
    if ((mask >> (bit0 + 0)) & 1u) v0 = -v0;
    if ((mask >> (bit0 + 1)) & 1u) v1 = -v1;
    if ((mask >> (bit0 + 2)) & 1u) v2 = -v2;
    if ((mask >> (bit0 + 3)) & 1u) v3 = -v3;
    if ((mask >> (bit0 + 4)) & 1u) v4 = -v4;
    if ((mask >> (bit0 + 5)) & 1u) v5 = -v5;
    if ((mask >> (bit0 + 6)) & 1u) v6 = -v6;
    if ((mask >> (bit0 + 7)) & 1u) v7 = -v7;
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v4, b = v5; v4 = a + b; v5 = a - b; }
    { float a = v6, b = v7; v6 = a + b; v7 = a - b; }
    { float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
      v0 = a0 + b0; v2 = a0 - b0; v1 = a1 + b1; v3 = a1 - b1; }
    { float a0 = v4, b0 = v6, a1 = v5, b1 = v7;
      v4 = a0 + b0; v6 = a0 - b0; v5 = a1 + b1; v7 = a1 - b1; }
    { float a = v0, b = v4; v0 = a + b; v4 = a - b; }
    { float a = v1, b = v5; v1 = a + b; v5 = a - b; }
    { float a = v2, b = v6; v2 = a + b; v6 = a - b; }
    { float a = v3, b = v7; v3 = a + b; v7 = a - b; }
    h[0] = __floats2half2_rn(v0, v1);
    h[1] = __floats2half2_rn(v2, v3);
    h[2] = __floats2half2_rn(v4, v5);
    h[3] = __floats2half2_rn(v6, v7);
    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool upper = (lane & m) != 0;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t raw  = *reinterpret_cast<uint32_t*>(&h[e]);
            uint32_t praw = __shfl_xor_sync(0xffffffffu, raw, m);
            half2 p = *reinterpret_cast<half2*>(&praw);
            h[e] = upper ? __hsub2(p, h[e]) : __hadd2(h[e], p);
        }
    }
    const half2 sc = __float2half2_rn(0.0625f);
    #pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc);
}

// Register-resident half2 WHT-256 dequant (zero s_row0/s_row1 SMEM!).
// Single-pass, holding MAX_IT groups live per warp in h0/h1:
//   13 warps x 2 groups, MIN_BLK=3, covers cols <= 6656.
//   13 warps x 3 groups, MIN_BLK=2, covers 27..39 groups.
//   26 warps x 3 groups, MIN_BLK=1, covers 40..78 groups
//   (including cols == 19968 at ffn_down).
// Every group index is clamped to g_last before decode so all warp
// shuffles and FWHT butterflies run unconditionally; only the final
// global W_i8 store is guarded by g < n_groups.  A clamped duplicate
// of the last group re-produces identical half2 values, so its
// contribution to the per-row amax (fmax) is idempotent.
template <int KIND, int N_WARPS, int MAX_IT, int MIN_BLK>
__global__ void __launch_bounds__(N_WARPS * 32, MIN_BLK)
iq_dequant_wht256_h2_reg_kernel(
    const uint8_t* __restrict__ W,
    int8_t* __restrict__ W_i8,
    float* __restrict__ w_scale,
    int rows, int cols
) {
    constexpr int TBL_BYTES = iq_tbl_bytes_of(KIND);
    constexpr bool DO_SMEM  = iq_use_smem_tbl_full(KIND);
    __shared__ uint8_t s_grid[DO_SMEM ? TBL_BYTES : 16];
    const int tid = threadIdx.x;
    if constexpr (DO_SMEM) {
        iq_load_sgrid<KIND>(s_grid, tid, N_WARPS * 32);
    }

    const int pair_idx = blockIdx.x;
    const int tile     = pair_idx >> 3;
    const int r        = pair_idx & 7;
    const int row0     = tile * 16 + r;
    const int row1     = row0 + 8;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int k32      = lane >> 2;
    const int c        = lane & 3;
    const int q_lane   = (r << 2) | c;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    constexpr bool SPLIT_SCALE = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                                  KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                                  KIND == IQ_KIND_IQ1_M);

    // cols < 256 has no complete WHT-256 group; preserve the original
    // no-store, zero-scale behaviour without clamping to a group -1.
    if (n_groups <= 0) {
        if (tid == 0) {
            if (row0 < rows) w_scale[row0] = 0.0f;
            if (row1 < rows) w_scale[row1] = 0.0f;
        }
        return;
    }
    // Clamp every load to the last real group so decode, transpose and
    // FWHT run unconditionally for all 32 lanes (no __shfl_xor_sync
    // inside a g < n_groups branch).  Duplicate last-group results are
    // identical, hence fmax amax accumulation is unaffected.
    const int g_last = n_groups - 1;
    // Small outputs fit in L2 and are re-read by cublasGemmEx; keep
    // them cacheable instead of streaming (STG.E.EF.64) them past L2.
    const bool cacheable_store =
        (static_cast<size_t>(rows) * static_cast<size_t>(cols) <= 4ULL * 1024 * 1024);

    // Decode one slab group and run both row FWHTs into caller buffers.
    // All shuffles inside iq_transpose_c4_to_contig8 / iq_fwht256_to_h2
    // execute for every lane on every call.
    auto decode_fwht = [&](int g_load, half2 (&h0_out)[4], half2 (&h1_out)[4]) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g_load) * slab_b;
        const IqDecodedK32<KIND> dec =
            decode_k32_codes<KIND, DO_SMEM>(slab, k32, q_lane, r, c, s_grid);

        uint32_t a0, a1, b0, b1;
        iq_transpose_c4_to_contig8(dec.a0, dec.a2, c, a0, a1);
        iq_transpose_c4_to_contig8(dec.a1, dec.a3, c, b0, b1);

        const bool hi_half = (c >= 2);
        const float sr = (SPLIT_SCALE && hi_half) ? dec.s1_r : dec.s0_r;
        const float sh = (SPLIT_SCALE && hi_half) ? dec.s1_hi : dec.s0_hi;
        const float mr = (KIND == IQ_KIND_Q4K) ? dec.m0_r
                       : (KIND == IQ_KIND_Q2K) ? (hi_half ? dec.m1_r : dec.m0_r)
                       : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_r * dec.m0_r)
                       : (KIND == IQ_KIND_IQ1_M) ? (sr * (c == 0 ? dec.dlt0_r : c == 1 ? dec.dlt1_r : c == 2 ? dec.dlt2_r : dec.dlt3_r))
                       : 0.0f;
        const float mh = (KIND == IQ_KIND_Q4K) ? dec.m0_hi
                       : (KIND == IQ_KIND_Q2K) ? (hi_half ? dec.m1_hi : dec.m0_hi)
                       : (KIND == IQ_KIND_IQ1_S) ? (dec.s0_hi * dec.m0_hi)
                       : (KIND == IQ_KIND_IQ1_M) ? (sh * (c == 0 ? dec.dlt0_hi : c == 1 ? dec.dlt1_hi : c == 2 ? dec.dlt2_hi : dec.dlt3_hi))
                       : 0.0f;

        // Scalar working sets (no float[8] locals): each element is
        // the same fmaf as the former v0[e]/v1[e] loop, in the same
        // order (a0 bytes 0..3, then a1 bytes 0..3; b0, then b1).
        iq_fwht256_to_h2(
            fmaf(static_cast<float>(static_cast<int8_t>((a0 >> 0) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a0 >> 8) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a0 >> 16) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a0 >> 24) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a1 >> 0) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a1 >> 8) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a1 >> 16) & 0xFFu)), sr, mr),
            fmaf(static_cast<float>(static_cast<int8_t>((a1 >> 24) & 0xFFu)), sr, mr),
            lane, h0_out);
        iq_fwht256_to_h2(
            fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 0) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 8) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 16) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 24) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 0) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 8) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 16) & 0xFFu)), sh, mh),
            fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 24) & 0xFFu)), sh, mh),
            lane, h1_out);
    };

    half2 h0[MAX_IT][4], h1[MAX_IT][4];
    half2 am0 = __float2half2_rn(0.0f), am1 = __float2half2_rn(0.0f);

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int g = wid + it * N_WARPS;
        decode_fwht(min(g, g_last), h0[it], h1[it]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            am0 = __hmax2(am0, __habs2(h0[it][e]));
            am1 = __hmax2(am1, __habs2(h1[it][e]));
        }
    }

    // Per-row amax across all groups/warps: warp_reduce_max, then one
    // s_max*[N_WARPS] reduction by tid 0.  Sizing by N_WARPS (13 or 26
    // in the live instantiations) covers every warp; no group is
    // dropped by the g clamp above.
    float fm0 = warp_reduce_max(fmaxf(__low2float(am0), __high2float(am0)));
    float fm1 = warp_reduce_max(fmaxf(__low2float(am1), __high2float(am1)));
    __shared__ float s_max0[N_WARPS], s_max1[N_WARPS];
    if (lane == 0) { s_max0[wid] = fm0; s_max1[wid] = fm1; }
    __syncthreads();
    if (tid == 0) {
        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            m0 = fmaxf(m0, s_max0[w]);
            m1 = fmaxf(m1, s_max1[w]);
        }
        s_max0[0] = m0; s_max1[0] = m1;
        if (row0 < rows) w_scale[row0] = (m0 > 0.0f) ? (m0 * (1.0f / 127.0f)) : 0.0f;
        if (row1 < rows) w_scale[row1] = (m1 > 0.0f) ? (m1 * (1.0f / 127.0f)) : 0.0f;
    }
    __syncthreads();

    const float inv0 = (s_max0[0] > 0.0f) ? (127.0f / s_max0[0]) : 0.0f;
    const float inv1 = (s_max1[0] > 0.0f) ? (127.0f / s_max1[0]) : 0.0f;
    auto wr_row = [&](const half2 h[4], int row, float inv, int off) {
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
        uint32_t p0 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.x * inv)))))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f0.y * inv)))) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.x * inv)))) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f1.y * inv)))) << 24);
        uint32_t p1 = (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.x * inv)))))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f2.y * inv)))) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.x * inv)))) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(iq_clamp_s8(__float2int_rn(f3.y * inv)))) << 24);
        uint2* dst = reinterpret_cast<uint2*>(W_i8 + static_cast<size_t>(row) * cols + off);
        if (cacheable_store) {
            *dst = make_uint2(p0, p1);
        } else {
            __stcs(dst, make_uint2(p0, p1));
        }
    };
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int g = wid + it * N_WARPS;
        if (g < n_groups) {
            const int off = g * 256 + lane * 8;
            if (row0 < rows) wr_row(h0[it], row0, inv0, off);
            if (row1 < rows) wr_row(h1[it], row1, inv1, off);
        }
    }
}

template <int KIND>
static void launch_iq_dequant_wht256_kind(
    const uint8_t* W, int8_t* W_i8, float* w_scale, int rows, int cols, cudaStream_t stream
) {
    const int n_tiles  = (rows + 15) >> 4;
    const int n_groups = cols >> 8;
    if (n_groups <= 26) {
        iq_dequant_wht256_h2_reg_kernel<KIND, 13, 2, 3><<<n_tiles * 8, 13 * 32, 0, stream>>>(
            W, W_i8, w_scale, rows, cols);
        return;
    }
    if (n_groups <= 39) {
        // 27..39 groups: 13 warps x 3 groups/warp (416 threads), zero
        // recompute, MIN_BLK=2 (>= 2 blocks/SM).
        iq_dequant_wht256_h2_reg_kernel<KIND, 13, 3, 2><<<n_tiles * 8, 13 * 32, 0, stream>>>(
            W, W_i8, w_scale, rows, cols);
        return;
    }
    if (n_groups <= 78) {
        // 40..78 groups, including cols == 19968 (n_groups == 78,
        // ffn_down): 26 warps x 3 groups/warp, single-pass, MIN_BLK=1.
        // No recompute: re-running decode+FWHT twice regressed P2
        // M=1024 (465 ms -> 486 ms); holding 3 groups live is the
        // register-resident path used by the 13x2 / 13x3 launches.
        iq_dequant_wht256_h2_reg_kernel<KIND, 26, 3, 1><<<n_tiles * 8, 26 * 32, 0, stream>>>(
            W, W_i8, w_scale, rows, cols);
        return;
    }
    constexpr int TBL_BYTES =
        (KIND == IQ_KIND_IQ3_XXS) ? 1024 :
        (KIND == IQ_KIND_IQ3_S)   ? 2048 :
        (KIND == IQ_KIND_IQ2_S)   ? 8192 :
        (KIND == IQ_KIND_IQ2_XS)  ? 4096 :
        (KIND == IQ_KIND_IQ2_XXS) ? 2048 : 0;
    constexpr bool USE_SMEM_TBL = (TBL_BYTES > 0 && TBL_BYTES <= 8192);
    const size_t smem = static_cast<size_t>(2 * cols) * sizeof(__half) + (USE_SMEM_TBL ? TBL_BYTES : 0);
    static size_t s_max_smem = 0;
    if (smem > s_max_smem) {
        cudaFuncSetAttribute(
            iq_dequant_wht256_to_i8_kernel<KIND>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        if (smem > s_max_smem) s_max_smem = smem;
    }
    iq_dequant_wht256_to_i8_kernel<KIND><<<n_tiles * 8, 256, smem, stream>>>(W, W_i8, w_scale, rows, cols);
}

extern "C" void glimmer_iq_dequant_wht256_to_i8(
    const void* data, int rows, int cols, int kind,
    void* W_i8, float* w_scale, cudaStream_t stream
) {
    const uint8_t* W = reinterpret_cast<const uint8_t*>(data);
    int8_t* O = reinterpret_cast<int8_t*>(W_i8);
    switch (kind) {
        case IQ_KIND_Q8_0:    launch_iq_dequant_wht256_kind<IQ_KIND_Q8_0>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q2_0:    launch_iq_dequant_wht256_kind<IQ_KIND_Q2_0>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q4K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q4K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ4_XS:  launch_iq_dequant_wht256_kind<IQ_KIND_IQ4_XS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_XXS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ3_XXS: launch_iq_dequant_wht256_kind<IQ_KIND_IQ3_XXS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ3_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ3_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ1_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ1_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q2K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q2K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_Q3K:     launch_iq_dequant_wht256_kind<IQ_KIND_Q3K>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_XS:  launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_XS>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ2_S:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ2_S>(W, O, w_scale, rows, cols, stream); break;
        case IQ_KIND_IQ1_M:   launch_iq_dequant_wht256_kind<IQ_KIND_IQ1_M>(W, O, w_scale, rows, cols, stream); break;
        default: break;
    }
}
