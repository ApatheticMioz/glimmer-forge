#include "common.cuh"
#include "iq_qe_other.cuh"

// Dispatch helpers for the six single-MMA IQ-QE kinds (see
// iq_qe_other.cuh). IQ4_XS / IQ2_XXS route through the 64-row RM4
// Ora kernel first for M = 2..64 (TN 1..8; see iq_qe_ora.cu), the
// persistent kernel only as fallback for rows % 64 != 0 / kp < 2 /
// workspace overflow at TN 5..8, and otherwise to the 2D-grid
// warpsplit kernel (TN = min(total_nt, 4), mb = blockIdx.y).

void iq_qe_other_register_all() {
    static bool attr = false;
    if (attr) return;
    // Static SMEM only (no dynamic SMEM): record the 101376 B ceiling
    // via cudaFuncSetAttribute. 22528 B is the IQ2_XXS upper bound
    // (IQ4_XS is 16392 B); the kernel static_asserts the same bound.
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_other_persistent_kernel<IQ_KIND_IQ4_XS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 22528), "iq4xs_persistent SMEM attr");
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_other_persistent_kernel<IQ_KIND_IQ2_XXS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 22528), "iq2xxs_persistent SMEM attr");
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_other_persistent_kernel<IQ_KIND_IQ4_XS>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100), "iq4xs_persistent carveout");
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_other_persistent_kernel<IQ_KIND_IQ2_XXS>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100), "iq2xxs_persistent carveout");
    attr = true;
}

bool iq_qe_other_dispatch(const void* W, int kind, const void* xq,
                          const void* xs8, const float* sx, void* Y_f16,
                          int rows, int cols, int M, int m_pad,
                          int y_stride, cudaStream_t stream) {
    if (kind != IQ_KIND_IQ4_XS && kind != IQ_KIND_Q2K &&
        kind != IQ_KIND_IQ2_XXS && kind != IQ_KIND_IQ1_S &&
        kind != IQ_KIND_IQ1_M && kind != IQ_KIND_Q2_0)
        return false;
    if (!W || !xq || !sx || !Y_f16)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_other_dispatch: null pointer");
    if (M < 2 || rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % 256) != 0 ||
        m_pad < 8 || (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_other_dispatch: invalid shape");
    if ((kind == IQ_KIND_IQ1_S || kind == IQ_KIND_Q2K || kind == IQ_KIND_IQ1_M) && !xs8)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_other_dispatch: xs8 required for IQ1_S/Q2K/IQ1_M");
    // 64-row RM4 Ora kernel first (IQ4_XS / IQ2_XXS only, M = 2..64);
    // false for rows % 64 != 0 / kp < 2 / workspace overflow.
    if ((kind == IQ_KIND_IQ4_XS || kind == IQ_KIND_IQ2_XXS) &&
        iq_qe_ora_try_launch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream)) {
        q4tc_check_cuda(cudaGetLastError(), "iq_qe_other_dispatch launch");
        return true;
    }
    // Persistent fallback M=33..64 (total_nt 5..8) for IQ4_XS / IQ2_XXS.
    const int total_nt = m_pad >> 3;
    if ((kind == IQ_KIND_IQ4_XS || kind == IQ_KIND_IQ2_XXS) &&
        total_nt >= 5 && total_nt <= 8) {
        if (kind == IQ_KIND_IQ4_XS)
            launch_iq_qe_other_persistent<IQ_KIND_IQ4_XS>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else
            launch_iq_qe_other_persistent<IQ_KIND_IQ2_XXS>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        q4tc_check_cuda(cudaGetLastError(), "iq_qe_other_dispatch persistent launch");
        return true;
    }
    switch (kind) {
        case IQ_KIND_IQ4_XS:  launch_iq_qe_other_warpsplit<IQ_KIND_IQ4_XS>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
        case IQ_KIND_IQ2_XXS: launch_iq_qe_other_warpsplit<IQ_KIND_IQ2_XXS>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
        case IQ_KIND_IQ1_S:   launch_iq_qe_other_warpsplit<IQ_KIND_IQ1_S>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
        case IQ_KIND_Q2K:     launch_iq_qe_other_warpsplit<IQ_KIND_Q2K>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
        case IQ_KIND_IQ1_M:   launch_iq_qe_other_warpsplit<IQ_KIND_IQ1_M>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
        default:              launch_iq_qe_other_warpsplit<IQ_KIND_Q2_0>(W, xq, xs8, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream); break;
    }
    q4tc_check_cuda(cudaGetLastError(), "iq_qe_other_dispatch launch");
    return true;
}

#define IQ_QE_OTHER_WSINST(KIND, TN) \
    template __global__ void gemm_iq_qe_other_warpsplit_kernel<KIND, TN>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const short4* __restrict__ xs8, const float* __restrict__ sx, \
        half* __restrict__ Y, int M, int rows, int n_groups, int m_pad, int y_stride)
#define IQ_QE_OTHER_ORA_WSINST(KIND, TN) \
    template __global__ void gemm_iq_qe_other_ora_warpsplit_kernel<KIND, TN>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride)
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ4_XS, 1);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ4_XS, 2);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ4_XS, 3);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ4_XS, 4);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ2_XXS, 1);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ2_XXS, 2);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ2_XXS, 3);
IQ_QE_OTHER_ORA_WSINST(IQ_KIND_IQ2_XXS, 4);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_S, 1);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_S, 2);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_S, 3);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_S, 4);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2K, 1);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2K, 2);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2K, 3);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2K, 4);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_M, 1);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_M, 2);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_M, 3);
IQ_QE_OTHER_WSINST(IQ_KIND_IQ1_M, 4);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2_0, 1);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2_0, 2);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2_0, 3);
IQ_QE_OTHER_WSINST(IQ_KIND_Q2_0, 4);
#define IQ_QE_OTHER_PERSIST_INST(KIND) \
    template __global__ void gemm_iq_qe_other_persistent_kernel<KIND>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride, \
        unsigned* __restrict__ ticket, int n_tiles)
IQ_QE_OTHER_PERSIST_INST(IQ_KIND_IQ4_XS);
IQ_QE_OTHER_PERSIST_INST(IQ_KIND_IQ2_XXS);
#undef IQ_QE_OTHER_PERSIST_INST
#undef IQ_QE_OTHER_WSINST
#undef IQ_QE_OTHER_ORA_WSINST
