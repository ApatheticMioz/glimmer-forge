#include "common.cuh"
#include "iq_qe_ora.cuh"

// Ora 3.1bpw 64-row RM4 launcher (kernel in iq_qe_ora.cuh, TN=1..8).
// Called by the
// iq_qe_iq3.cu / iq_qe_split.cu / iq_qe_other.cu dispatchers for the six
// Ora kinds:
//   rows % 64 == 0 and rows / 64 >= 164      -> plain RM4 (one wave of
//     >= 164 CTAs at 4 CTAs/SM on 82 SMs; rows = 19968, output 202048).
//     M = 33..64 (total_nt 5..8) uses the same plain path, MINB = 3;
//     dispatchers try it before the persistent shapes, which are now
//     only a fallback for rows % 64 != 0 / kp < 2 / workspace overflow;
//   rows % 64 == 0, rows / 64 < 164, long K  -> RM4 with KSPLIT = true:
//     blockIdx.y selects one of kp equal n_groups slices, written as fp32
//     partials to a launcher workspace and summed by
//     iq_qe_ora_ks_reduce_kernel. kp = ceil(300 / tiles) capped at
//     n_groups / 16 (at least 16 groups per piece), at least 2; IQ3_S /
//     IQ3_XXS use it only for total_nt == 4 at TN <= 4 (their LB6
//     warpsplit kernel wins at total_nt 2/3); at TN 5..8 all six kinds
//     KSPLIT here. Microbench rows=6656 cols=19968 M=32:
//     IQ2_S +33%, IQ2_XS +32%, IQ4_XS +30%, IQ2_XXS +26%, IQ3_S +16%;
//     short-K shapes (n_groups < 32) keep the 16-row warpsplit kernels,
//     whose dispatch (IQ2_S split_ora, IQ4_XS/IQ2_XXS other_ora, LB6 rule)
//     stays unchanged;
//   anything else -> false, committed 16-row warpsplit dispatch.
// Workspace: g_ora_ws (8 MiB, allocated once by iq_qe_ora_register, called
// from glimmer_iq_qe_init before graph capture). KSPLIT returns false
// (persistent / warpsplit fallback) when kp*M*rows*4 exceeds it, so no
// partial write can overflow g_ora_ws at M = 64.

static float* g_ora_ws = nullptr;
static constexpr size_t IQ_QE_ORA_WS_BYTES = (size_t)8 << 20;

// Deterministic fp32 partial reduction: ws[k][tok * rows + row] -> half Y.
__global__ void iq_qe_ora_ks_reduce_kernel(
    const float* __restrict__ ws, const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int y_stride, int kp) {
    const size_t total = (size_t)M * (size_t)rows;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (size_t)gridDim.x * blockDim.x) {
        const int tok = (int)(e / (size_t)rows);
        const int row = (int)(e - (size_t)tok * (size_t)rows);
        float s = 0.0f;
        for (int k = 0; k < kp; ++k) s += ws[(size_t)k * total + e];
        Y[(size_t)tok * y_stride + row] = __float2half(s * sx[tok]);
    }
}

void iq_qe_ora_register(cudaStream_t stream) {
    if (g_ora_ws) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
    if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                        "iq_qe_ora_register must be called before CUDA graph capture");
    q4tc_check_cuda(cudaMalloc(&g_ora_ws, IQ_QE_ORA_WS_BYTES), "cudaMalloc(g_ora_ws)");
}

template <int KIND>
static void iq_qe_ora_launch_tn(
    const uint8_t* W, const uint4* xq, const float* sx, half* Y,
    int M, int rows, int n_groups, int m_pad, int y_stride, int total_nt,
    int kp, float* ws, cudaStream_t stream) {
    const int tiles = rows >> 6;
    const dim3 grid(tiles, kp);
    #define IQ_QE_ORA_LAUNCH(TN) \
        do { \
            if constexpr ((TN) >= 2) { \
                if (kp > 1) \
                    gemm_iq_qe_ora_kernel<KIND, TN, ((TN) <= 4 ? 4 : 3), true><<<grid, 128, 0, stream>>>( \
                        W, xq, sx, Y, M, rows, n_groups, m_pad, y_stride, kp, ws); \
                else \
                    gemm_iq_qe_ora_kernel<KIND, TN, ((TN) <= 4 ? 4 : 3), false><<<grid, 128, 0, stream>>>( \
                        W, xq, sx, Y, M, rows, n_groups, m_pad, y_stride, 1, nullptr); \
            } else { \
                q4tc_check_cuda(kp > 1 ? cudaErrorInvalidValue : cudaSuccess, \
                                "iq_qe_ora: KSPLIT requires total_nt >= 2"); \
                gemm_iq_qe_ora_kernel<KIND, TN, ((TN) <= 4 ? 4 : 3), false><<<grid, 128, 0, stream>>>( \
                    W, xq, sx, Y, M, rows, n_groups, m_pad, y_stride, 1, nullptr); \
            } \
        } while (0)
    switch (total_nt) {
        case 1: IQ_QE_ORA_LAUNCH(1); break;
        case 2: IQ_QE_ORA_LAUNCH(2); break;
        case 3: IQ_QE_ORA_LAUNCH(3); break;
        case 4: IQ_QE_ORA_LAUNCH(4); break;
        case 5: IQ_QE_ORA_LAUNCH(5); break;
        case 6: IQ_QE_ORA_LAUNCH(6); break;
        case 7: IQ_QE_ORA_LAUNCH(7); break;
        case 8: IQ_QE_ORA_LAUNCH(8); break;
        default:
            q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_ora_launch_tn: total_nt must be 1..8");
            break;
    }
    #undef IQ_QE_ORA_LAUNCH
    if (kp > 1) {
        const size_t total = (size_t)M * (size_t)rows;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 1024) blocks = 1024;
        iq_qe_ora_ks_reduce_kernel<<<blocks, 256, 0, stream>>>(ws, sx, Y, M, rows, y_stride, kp);
    }
}

bool iq_qe_ora_try_launch(const void* W, int kind, const void* xq, const float* sx,
                          void* Y, int rows, int cols, int M, int m_pad,
                          int y_stride, cudaStream_t stream) {
    switch (kind) {
        case IQ_KIND_IQ3_S: case IQ_KIND_IQ3_XXS: case IQ_KIND_IQ2_S:
        case IQ_KIND_IQ2_XS: case IQ_KIND_IQ2_XXS: case IQ_KIND_IQ4_XS: break;
        default: return false;
    }
    if (rows <= 0 || (rows % 64) != 0) return false;
    if (M < 2 || M > 64 || cols <= 0 || (cols % 256) != 0 || m_pad < 8 || m_pad > 64 ||
        (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        return false;
    if (!W || !xq || !sx || !Y)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_ora_try_launch: null pointer");
    const int total_nt = m_pad >> 3, n_groups = cols / 256, tiles = rows >> 6;
    int kp = 1;
    if (tiles < 164) {
        if (total_nt < 2) return false;
        if ((kind == IQ_KIND_IQ3_S || kind == IQ_KIND_IQ3_XXS) && total_nt <= 4 && total_nt != 4) return false;
        const int kp_t = (300 + tiles - 1) / tiles;
        kp = kp_t < (n_groups / 16) ? kp_t : (n_groups / 16);
        if (kp < 2) return false;
        if ((size_t)kp * (size_t)M * (size_t)rows * 4u > IQ_QE_ORA_WS_BYTES) return false;
        iq_qe_ora_register(stream);
    }
    const uint8_t* W8 = reinterpret_cast<const uint8_t*>(W);
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    half* Yh = reinterpret_cast<half*>(Y);
    float* ws = (kp > 1) ? g_ora_ws : nullptr;
    switch (kind) {
        case IQ_KIND_IQ3_S:
            iq_qe_ora_launch_tn<IQ_KIND_IQ3_S>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
        case IQ_KIND_IQ3_XXS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ3_XXS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
        case IQ_KIND_IQ2_S:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_S>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
        case IQ_KIND_IQ2_XS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_XS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
        case IQ_KIND_IQ2_XXS:
            iq_qe_ora_launch_tn<IQ_KIND_IQ2_XXS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
        default:  // IQ_KIND_IQ4_XS
            iq_qe_ora_launch_tn<IQ_KIND_IQ4_XS>(W8, xq4, sx, Yh, M, rows, n_groups, m_pad, y_stride, total_nt, kp, ws, stream); break;
    }
    q4tc_check_cuda(cudaGetLastError(), "gemm_iq_qe_ora launch");
    return true;
}

#define IQ_QE_ORA_INST(KIND, TN, KS) \
    template __global__ void gemm_iq_qe_ora_kernel<KIND, TN, ((TN) <= 4 ? 4 : 3), KS>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride, \
        int kp, float* __restrict__ ws)
#define IQ_QE_ORA_INST_KIND(KIND) \
    IQ_QE_ORA_INST(KIND, 1, false); IQ_QE_ORA_INST(KIND, 2, false); \
    IQ_QE_ORA_INST(KIND, 3, false); IQ_QE_ORA_INST(KIND, 4, false); \
    IQ_QE_ORA_INST(KIND, 2, true);  IQ_QE_ORA_INST(KIND, 3, true); \
    IQ_QE_ORA_INST(KIND, 4, true);  \
    IQ_QE_ORA_INST(KIND, 5, false); IQ_QE_ORA_INST(KIND, 6, false); \
    IQ_QE_ORA_INST(KIND, 7, false); IQ_QE_ORA_INST(KIND, 8, false); \
    IQ_QE_ORA_INST(KIND, 5, true);  IQ_QE_ORA_INST(KIND, 6, true); \
    IQ_QE_ORA_INST(KIND, 7, true);  IQ_QE_ORA_INST(KIND, 8, true)
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ3_S);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ3_XXS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_S);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_XS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ2_XXS);
IQ_QE_ORA_INST_KIND(IQ_KIND_IQ4_XS);
#undef IQ_QE_ORA_INST_KIND
#undef IQ_QE_ORA_INST
