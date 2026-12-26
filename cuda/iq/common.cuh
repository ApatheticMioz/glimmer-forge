#pragma once
// cuda/iq/common.cuh -- shared IQ device helpers and cross-TU launch_*
// declarations for cuda/iq/*.cu (moved verbatim from cuda/glimmer_iq.cu).
//
// Device helpers are `static __device__ __forceinline__` so each translation
// unit gets its own internal-linkage copy (no duplicate-symbol link errors).
// launch_* wrappers are non-templated and defined beside their kernels in
// the defining .cu, so iq_dispatch.cu needs no kernel template definitions
// (and no cross-TU template host stubs) to launch them.

#include "glimmer_common.cuh"
#include <stdint.h>
#include <stddef.h>
#include "iq_tables.cuh"
#include "iq_decode.cuh"
#include "iq_decode_full.cuh"

// ============================================================================
// Shared device helpers (moved verbatim from cuda/glimmer_iq.cu)
// ============================================================================

static __device__ __forceinline__ int iq_shfl_xor_i32_fast(int v, int lane_mask) {
    int out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(out) : "r"(v), "r"(lane_mask));
    return out;
}

static __device__ __forceinline__ float iq_shfl_xor_f32_fast(float v, int lane_mask) {
    float out;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(v), "r"(lane_mask));
    return out;
}

// ============================================================================
// Exact int8 pre-scaled helpers for Q2_K ([0..45]) and IQ1_M ([-15..15]).
// Cuts mma.m16n8k32 count in half with zero rounding error.
// ============================================================================
static __device__ __forceinline__ uint32_t iq_mul_u8x4_s(uint32_t u, uint32_t s) {
    return u * s;
}

static __device__ __forceinline__ uint32_t iq_mul_s8x4_s(uint32_t u, int s) {
    const int8_t b0 = static_cast<int8_t>(static_cast<int8_t>(u & 0xFFu) * s);
    const int8_t b1 = static_cast<int8_t>(static_cast<int8_t>((u >> 8) & 0xFFu) * s);
    const int8_t b2 = static_cast<int8_t>(static_cast<int8_t>((u >> 16) & 0xFFu) * s);
    const int8_t b3 = static_cast<int8_t>(static_cast<int8_t>((u >> 24) & 0xFFu) * s);
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// ============================================================================
// Internal non-templated launch_* declarations (definitions in defining .cu)
// ============================================================================

// iq_gemv_m1.cu
void launch_gemv_iq_full_k32(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind,
    cudaStream_t stream);
void launch_gemv_iq_m1(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int m_pad, int kind, cudaStream_t stream);

// iq_gemv_warpsplit.cu
void launch_q4k_fast_warpsplit(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int tn, cudaStream_t stream);
void launch_k_iq_warpsplit(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn,
    cudaStream_t stream);

// iq_mma_batch.cu
void launch_iq_1wt_ldg_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn,
    bool set_carveout, cudaStream_t stream);
void launch_iq_4ws_full_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int tn,
    bool split_m, bool set_carveout, cudaStream_t stream);

// iq_mma_chunk.cu
void launch_iq_chunk_full_mma(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int cta_nt,
    int n_ctas, bool set_carveout, cudaStream_t stream);
void launch_k_iq_chunk(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, int kind, int cta_nt,
    int n_ctas, cudaStream_t stream);
