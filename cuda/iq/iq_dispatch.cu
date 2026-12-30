#include "common.cuh"
#include "../gemm/common.cuh"  // q4tc_check_cuda (fail-loud guard)

// Typed dispatch and the glimmer_iq_matmul entry point (moved from
// cuda/glimmer_iq.cu). M = 1..4 only: the legacy M >= 5 IQ MMA paths
// (the legacy batched/chunk MMA units, and the Q8_0 narrow-matrix
// split-K launcher) were removed once every BlockKind runs natively
// on IQ-QE for M >= 5 (glimmer_iq_qe_matmul). M = 1..4 stays on the
// GEMV kernels in iq_gemv_m1.cu / iq_gemv_warpsplit.cu, launched via
// the non-templated launch_* wrappers declared in common.cuh, so
// this unit needs no kernel template definitions.

template <int KIND>
static void dispatch_iq_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    constexpr bool IS_FULL_K32 = (KIND != IQ_KIND_Q8_0 && KIND != IQ_KIND_Q4K && KIND != IQ_KIND_IQ4_XS);
    if (M == 1) {
        if constexpr (IS_FULL_K32) {
            launch_gemv_iq_full_k32(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, stream);
        } else {
            launch_gemv_iq_m1(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, KIND, stream);
        }
    } else if (M <= 4) {
        // IS_FULL_K32: decode each slab once across M = 2..4 tokens
        // (TOK_MAX tracks M in launch_gemv_iq_full_k32). Non-full
        // kinds keep their warpsplit TN=1 paths.
        if constexpr (IS_FULL_K32) {
            launch_gemv_iq_full_k32(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, stream);
        } else if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 1, stream);
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 1, stream);
        }
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_matmul: M >= 5 removed, use glimmer_iq_qe_matmul");
    }
}

extern "C" {

void glimmer_iq_matmul(
    const void* data,
    int rows, int cols, int kind,
    const void* xq, const float* sx32, const void* xsum16,
    void* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0 || rows <= 0 || cols <= 0) return;
    const uint8_t* W    = reinterpret_cast<const uint8_t*>(data);
    const uint2*   xq_u = reinterpret_cast<const uint2*>(xq);
    const short4*  xs_p = reinterpret_cast<const short4*>(xsum16);
    __half*        Y_h  = reinterpret_cast<__half*>(Y);

    switch (kind) {
        case IQ_KIND_Q8_0:    dispatch_iq_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2_0:    dispatch_iq_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q4K:     dispatch_iq_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ4_XS:  dispatch_iq_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XXS: dispatch_iq_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_XXS: dispatch_iq_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_S:   dispatch_iq_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_S:   dispatch_iq_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2K:     dispatch_iq_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q3K:     dispatch_iq_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XS:  dispatch_iq_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_S:   dispatch_iq_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_M:   dispatch_iq_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        default: break;
    }
}

} // extern "C"
