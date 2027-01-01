#include "common.cuh"
#include "iq_qe_ora.cuh"

// Ora 3.1bpw 64-row RM4 launcher (kernel in iq_qe_ora.cuh). Called by the
// iq_qe_iq3.cu / iq_qe_split.cu / iq_qe_other.cu dispatchers for the six
// Ora kinds when rows % 64 == 0 and rows / 64 >= 164 (two waves of 128
// CTAs at 4 CTAs/SM on 82 SMs; e.g. rows = 19968 and output rows = 202048).
// Below that threshold the function returns false and the caller keeps the
// 16-row warpsplit kernels: microbenchmarks show the 16-row warpsplit
// topology wins on the rows = 4096 / 6656 shapes (more independent 4-warp
// CTAs per SM, no CTA-wide barriers) while RM4 wins above the threshold.
// The 16-row Ora warpsplit kernels for IQ2_S / IQ4_XS / IQ2_XXS use the
// shared codec in iq_qe_ora_codec.cuh; IQ3_S / IQ3_XXS keep their own
// kernel in iq_qe_warpsplit.cuh.

template <int KIND>
static void iq_qe_ora_launch_tn(
    const uint8_t* W, const uint4* xq, const float* sx, half* Y,
    int M, int rows, int n_groups, int m_pad, int y_stride, int total_nt,
    cudaStream_t stream) {
    const dim3 grid(rows >> 6);
    #define IQ_QE_ORA_LAUNCH(TN) \
        gemm_iq_qe_ora_kernel<KIND, TN, 4><<<grid, 128, 0, stream>>>( \
            W, xq, sx, Y, M, rows, n_groups, m_pad, y_stride)
    switch (total_nt) {
        case 1: IQ_QE_ORA_LAUNCH(1); break;
        case 2: IQ_QE_ORA_LAUNCH(2); break;
        case 3: IQ_QE_ORA_LAUNCH(3); break;
        case 4: IQ_QE_ORA_LAUNCH(4); break;
        default:
            q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_ora_launch_tn: total_nt must be 1..4");
            break;
    }
    #undef IQ_QE_ORA_LAUNCH
}

bool iq_qe_ora_try_launch(const void* W, int kind, const void* xq, const float* sx,
                          void* Y, int rows, int cols, int M, int m_pad,
                          int y_stride, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_IQ3_S: case IQ_KIND_IQ3_XXS: case IQ_KIND_IQ2_S:
        case IQ_KIND_IQ2_XS: case IQ_KIND_IQ2_XXS: case IQ_KIND_IQ4_XS: break;
        default: return false;
    }
    if (rows <= 0 || (rows % 64) != 0 || (rows / 64) < 164) return false;
    if (M < 2 || M > 32 || cols <= 0 || (cols % 256) != 0 || m_pad < 8 || m_pad > 32 ||
        (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        return false;
    if (!W || !xq || !sx || !Y)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_ora_try_launch: null pointer");
    const uint8_t* W8 = reinterpret_cast<const uint8_t*>(W);
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    half* Yh = reinterpret_cast<half*>(Y);
    const int total_nt = m_pad >> 3, n_groups = cols / 256;
    switch (kind) {
        case IQ_KIND_IQ3_S:
            iq_qe_ora_launch_tn<IQ_KIND_IQ3_S>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
        case IQ_KIND_IQ3_XXS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ3_XXS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
        case IQ_KIND_IQ2_S:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_S>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
        case IQ_KIND_IQ2_XS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_XS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
        case IQ_KIND_IQ2_XXS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_XXS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
        default:  // IQ_KIND_IQ4_XS
            iq_qe_ora_launch_tn<IQ_KIND_IQ4_XS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, stream); break;
    }
    q4tc_check_cuda(cudaGetLastError(), "gemm_iq_qe_ora_kernel launch");
    return true;
}

#define IQ_QE_ORA_INST(KIND, TN) \
    template __global__ void gemm_iq_qe_ora_kernel<KIND, TN, 4>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride)
#define IQ_QE_ORA_INST_KIND(KIND) \
    IQ_QE_ORA_INST(KIND, 1); IQ_QE_ORA_INST(KIND, 2); \
    IQ_QE_ORA_INST(KIND, 3); IQ_QE_ORA_INST(KIND, 4)
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ3_S);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ3_XXS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_S);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_XS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_XXS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ4_XS);
#undef IQ_QE_ORA_INST_KIND
#undef IQ_QE_ORA_INST
