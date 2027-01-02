#include "common.cuh"
#include "iq_qe_persistent.cuh"
#include "iq_qe_warpsplit.cuh"

// Cross-TU IQ-QE dispatchers (definitions in their own .cu units).
// The *_dispatch functions return true only after launching a kernel
// for their kinds and false for any other kind, so the matmul below
// can fall through in order and fail loudly on an unknown kind.
void iq_qe_split_register_all(cudaStream_t stream);
bool iq_qe_split_dispatch(const void* W, int kind, const void* xq,
                          const float* sx, void* Y_f16, int rows, int cols, int M,
                          int m_pad, int y_stride, cudaStream_t stream);
void iq_qe_other_register_all();
bool iq_qe_other_dispatch(const void* W, int kind, const void* xq, const void* xs8,
                          const float* sx, void* Y_f16, int rows, int cols, int M,
                          int m_pad, int y_stride, cudaStream_t stream);
void iq_qe_q8_q4_init(cudaStream_t stream);
bool iq_qe_q8_q4_dispatch(const void* W, int kind, const void* xq, const void* xs8,
                          const float* sx, void* Y_f16, int rows, int cols, int M,
                          int m_pad, int y_stride, cudaStream_t stream);

// IQ3_XXS-QE / IQ3_S-QE dispatch. M = 2..32 goes to the high-occupancy
// warpsplit kernel (cuda/iq/iq_qe_warpsplit.cuh, TN = total_nt in 1..4,
// one CTA per 16 rows, 128 threads). Persistent cp.async.cg + mbarrier
// shapes (256 threads, MIN_BLK=1), template <KIND, RW, TW, MR, NT, NS, MIN_BLK>:
//   128x64 TW1 NS=5 <8,1,1,8,5,1>  total_nt 5..8 (M=33..64): one warp per
//     16 rows, NT=8. One decode per k4 is reused for BOTH nt halves
//     (nt 0..3 and 4..7) instead of the old TW=2 <4,2,2,4> shape, where
//     the second token-warp re-decoded every weight and, at total_nt=5,
//     did 3/4 of its decodes/MMAs for invalid nt (the M=40 cliff:
//     65.8 ms vs 32.0 ms at M=32, flat to 71.7 ms at M=64). ROWS=128,
//     TOK=64, MR*NT=8 -- same SMEM and accumulator count as the old
//     128x64, so register pressure is unchanged; ntb=1 (NTC=8).
//   128x128 NS=4 <4,2,2,8,4,1>  total_nt > 8 (MR*NT == 16, K-split on)
// The legacy TW=2 128x64/256x64 shapes stay registered/instantiated
// but are no longer dispatched for total_nt 5..8 (see dispatch below).
// SMEM = NS*(WB + TOK*64) + 2*NS*8 + LUT_BYTES, with LUT_BYTES = 32768
// for both kinds (XXS: 256*32, IQ3_S: 512*16; no sign-table SMEM):
// XXS:   68,688 / 73,792 / 77,888 B
// IQ3_S: 69,968 / 75,840 / 78,912 B
// All <= 101,376 B. Workspace is shared with Q4TC/Q4K-QE:
// glimmer_q4tcqe_init allocates g_qe_ticket/g_qe_flags/g_qe_ws; this
// init only registers IQ-QE SMEM attrs. The warpsplit kernel needs no
// workspace, ticket, or SMEM attribute (static SMEM <= 10 KiB).

template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK>
static void iq_qe_register_persistent(const char* name) {
    constexpr int ROWS = RW * MR * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int WB = ROWS * (KIND == IQ_KIND_IQ3_XXS ? 25 : 26);
    constexpr int ST = WB + TOK * 64;
    constexpr int LUT_BYTES = (KIND == IQ_KIND_IQ3_XXS ? 256 : 512) *
                              (KIND == IQ_KIND_IQ3_XXS ? 32 : 16) * 4;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + LUT_BYTES;
    static_assert(SMEM_BYTES <= 101376, "IQ-QE SMEM over sm_86/89/120 opt-in limit");
    q4tc_check_cuda(cudaFuncSetAttribute(gemm_iq_qe_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES), name);
    q4tc_check_cuda(cudaFuncSetAttribute(gemm_iq_qe_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100), name);
}

extern "C" void glimmer_iq_qe_init(cudaStream_t stream) {
    static bool attr = false;
    if (attr) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
    if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                        "glimmer_iq_qe_init must be called before CUDA graph capture");
    }
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) glimmer_q4tcqe_init(stream);
    // Inside the capture guard: the check above aborts while capturing.
    iq_qe_split_register_all(stream);
    iq_qe_other_register_all();
    iq_qe_q8_q4_init(stream);
    iq_qe_ora_register(stream);
    iq_qe_register_persistent<IQ_KIND_IQ3_XXS, 8, 1, 1, 8, 5, 1>("iq3xxs_128x64_tw1");
    iq_qe_register_persistent<IQ_KIND_IQ3_XXS, 4, 2, 2, 4, 5, 1>("iq3xxs_128x64");
    iq_qe_register_persistent<IQ_KIND_IQ3_XXS, 4, 2, 4, 4, 4, 1>("iq3xxs_256x64");
    iq_qe_register_persistent<IQ_KIND_IQ3_XXS, 4, 2, 2, 8, 4, 1>("iq3xxs_128x128");
    iq_qe_register_persistent<IQ_KIND_IQ3_S, 8, 1, 1, 8, 5, 1>("iq3s_128x64_tw1");
    iq_qe_register_persistent<IQ_KIND_IQ3_S, 4, 2, 2, 4, 5, 1>("iq3s_128x64");
    iq_qe_register_persistent<IQ_KIND_IQ3_S, 4, 2, 4, 4, 4, 1>("iq3s_256x64");
    iq_qe_register_persistent<IQ_KIND_IQ3_S, 4, 2, 2, 8, 4, 1>("iq3s_128x128");
    attr = true;
}

extern "C" void glimmer_iq_qe_matmul(const void* W, int kind, const void* xq,
                                     const void* xs8, const float* sx, void* Y_f16,
                                     int rows, int cols, int M, int m_pad,
                                     int y_stride, cudaStream_t stream) {
    if (M < 2)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_matmul: M < 2");
    if (!W || !xq || !sx || !Y_f16)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_matmul: null pointer");
    if (rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % 256) != 0 ||
        m_pad < 8 || (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_matmul: invalid shape");
    if (kind != IQ_KIND_IQ3_XXS && kind != IQ_KIND_IQ3_S) {
        // IQ3 has no min/sum correction term; the other dispatchers
        // read xs8 themselves. Delegate in order, first hit wins.
        if (iq_qe_split_dispatch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream) ||
            iq_qe_other_dispatch(W, kind, xq, xs8, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream) ||
            iq_qe_q8_q4_dispatch(W, kind, xq, xs8, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream)) {
            q4tc_check_cuda(cudaGetLastError(), "glimmer_iq_qe_matmul dispatch launch");
            return;
        }
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_iq_qe_matmul: unsupported kind");
    }
    const int total_nt = m_pad >> 3;
    if (total_nt <= 4) {
        // M = 2..32: 64-row RM4 Ora kernel on large-row shapes (same TN
        // template 1..4); small-row shapes keep the high-occupancy 16-row
        // warpsplit kernel below.
        if (iq_qe_ora_try_launch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream))
            return;
        if (kind == IQ_KIND_IQ3_XXS)
            launch_iq_qe_warpsplit<IQ_KIND_IQ3_XXS>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else
            launch_iq_qe_warpsplit<IQ_KIND_IQ3_S>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    } else if (total_nt <= 8) {
        // M = 33..64 (TN 5..8): 64-row RM4 Ora first (128 thr, MINB=3,
        // plain for tiles >= 164 / KSPLIT below) -- one decode per k4,
        // MMA only for valid tn. Persistent TW1 <8,1,1,8,5,1> below is
        // only a fallback for rows % 64 != 0 / kp < 2 / workspace
        // overflow (it is 256 thr, 1 CTA/SM, fixed NT=8).
        if (iq_qe_ora_try_launch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream))
            return;
        if (kind == IQ_KIND_IQ3_XXS)
            launch_iq_qe_persistent_cfg<IQ_KIND_IQ3_XXS, 8, 1, 1, 8, 5, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else
            launch_iq_qe_persistent_cfg<IQ_KIND_IQ3_S, 8, 1, 1, 8, 5, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    } else {
        // M >= 65 (total_nt > 8): persistent 128x128 (MR=2, NT=8).
        if (kind == IQ_KIND_IQ3_XXS)
            launch_iq_qe_persistent_cfg<IQ_KIND_IQ3_XXS, 4, 2, 2, 8, 4, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else
            launch_iq_qe_persistent_cfg<IQ_KIND_IQ3_S, 4, 2, 2, 8, 4, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    }
    q4tc_check_cuda(cudaGetLastError(), "glimmer_iq_qe_matmul launch");
}

#define IQ_QE_INST(KIND, RW, TW, MR, NT, NS, MIN_BLK) \
    template __global__ void gemm_iq_qe_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>( \
        const uint4* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int n_tiles, \
        unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws, \
        int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int y_stride)
IQ_QE_INST(IQ_KIND_IQ3_XXS, 8, 1, 1, 8, 5, 1);
IQ_QE_INST(IQ_KIND_IQ3_XXS, 4, 2, 2, 4, 5, 1);
IQ_QE_INST(IQ_KIND_IQ3_XXS, 4, 2, 4, 4, 4, 1);
IQ_QE_INST(IQ_KIND_IQ3_XXS, 4, 2, 2, 8, 4, 1);
IQ_QE_INST(IQ_KIND_IQ3_S, 8, 1, 1, 8, 5, 1);
IQ_QE_INST(IQ_KIND_IQ3_S, 4, 2, 2, 4, 5, 1);
IQ_QE_INST(IQ_KIND_IQ3_S, 4, 2, 4, 4, 4, 1);
IQ_QE_INST(IQ_KIND_IQ3_S, 4, 2, 2, 8, 4, 1);
#undef IQ_QE_INST

#define IQ_QE_WS_INST(KIND, TN, MINB) \
    template __global__ void gemm_iq_qe_warpsplit_kernel<KIND, TN, MINB>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride)
#define IQ_QE_WS_INST_BOTH(KIND, TN) \
    IQ_QE_WS_INST(KIND, TN, 4); \
    IQ_QE_WS_INST(KIND, TN, 6)
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_XXS, 1);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_XXS, 2);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_XXS, 3);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_XXS, 4);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_S, 1);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_S, 2);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_S, 3);
IQ_QE_WS_INST_BOTH(IQ_KIND_IQ3_S, 4);
#undef IQ_QE_WS_INST_BOTH
#undef IQ_QE_WS_INST
