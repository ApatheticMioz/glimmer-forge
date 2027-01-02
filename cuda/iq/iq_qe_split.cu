#include "common.cuh"
#include "iq_qe_split.cuh"

// IQ2_S / Q3K / IQ2_XS IQ-QE dispatch for Worker 3 (iq_qe_iq3.cu).
// Persistent shapes (256 threads, MIN_BLK=1):
//   128x64 TW1 <8,1,1,8,5,1>  total_nt 5..8 (M=33..64): one warp per
//     16 rows, NT=8 -- one decode per k4 reused for both nt halves
//     (nt 0..3 and 4..7), instead of the TW=2 shapes where the second
//     token-warp re-decoded every weight and, at total_nt=5, wasted
//     3/4 of its decodes/MMAs on invalid nt. ROWS=128, TOK=64,
//     MR*NT=8 (same SMEM/accumulators as the old 128x64), ntb=1.
//   256x64 <4,2,4,4,4,1>  128x128 <4,2,2,8,4,1>  (legacy TW=2 shapes:
//     128x128 still serves total_nt > 8; 256x64 kept registered)
// SMEM = NS*(ROWS*TILE_U4 + TOK*64) + 2*NS*8 + LUT_BYTES, TILE_U4 = 20
// (IQ2_S) / 28 (Q3K k4 block) / 18 (IQ2_XS), LUT_BYTES = 32768 / 0 / 32768:
//   IQ2_S:  66,128 / 69,696 / 75,840 B    Q3K: 38,480 / 45,120 / 47,168 B
//   IQ2_XS: 64,848 / 67,648 / 74,816 B    All <= 101,376 B.
// Call iq_qe_split_register_all(stream) before CUDA graph capture (it may
// allocate the shared g_qe_* workspace via glimmer_q4tcqe_init).

template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK>
static void iq_qe_split_register_persistent(const char* name) {
    constexpr int ROWS = RW * MR * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int WB = ROWS * iq_qe_split_tile_u4(KIND);
    constexpr int SMEM_BYTES = NS * (WB + TOK * 64) + 2 * NS * 8 + iq_qe_split_lut_bytes(KIND);
    static_assert(SMEM_BYTES <= 101376, "split IQ-QE SMEM over sm_86/89/120 opt-in limit");
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_split_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES), name);
    q4tc_check_cuda(cudaFuncSetAttribute(
        gemm_iq_qe_split_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100), name);
}

void iq_qe_split_register_all(cudaStream_t stream) {
    static bool attr = false;
    if (attr) return;
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                            "glimmer_q4tcqe_init must be called before CUDA graph capture");
        }
        glimmer_q4tcqe_init(stream);
    }
    iq_qe_split_register_persistent<IQ_KIND_IQ2_S, 8, 1, 1, 8, 5, 1>("iq2s_128x64_tw1");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_S, 4, 2, 2, 4, 5, 1>("iq2s_128x64");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_S, 4, 2, 4, 4, 4, 1>("iq2s_256x64");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_S, 4, 2, 2, 8, 4, 1>("iq2s_128x128");
    iq_qe_split_register_persistent<IQ_KIND_Q3K, 8, 1, 1, 8, 5, 1>("q3k_128x64_tw1");
    iq_qe_split_register_persistent<IQ_KIND_Q3K, 4, 2, 2, 4, 5, 1>("q3k_128x64");
    iq_qe_split_register_persistent<IQ_KIND_Q3K, 4, 2, 4, 4, 4, 1>("q3k_256x64");
    iq_qe_split_register_persistent<IQ_KIND_Q3K, 4, 2, 2, 8, 4, 1>("q3k_128x128");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_XS, 8, 1, 1, 8, 5, 1>("iq2xs_128x64_tw1");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_XS, 4, 2, 2, 4, 5, 1>("iq2xs_128x64");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_XS, 4, 2, 4, 4, 4, 1>("iq2xs_256x64");
    iq_qe_split_register_persistent<IQ_KIND_IQ2_XS, 4, 2, 2, 8, 4, 1>("iq2xs_128x128");
    attr = true;
}

template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK = 1>
static void launch_iq_qe_split_persistent_cfg(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream) {
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                            "glimmer_q4tcqe_init must be called before CUDA graph capture");
        }
    }
    iq_qe_split_register_all(stream);
    const QeWorkspace qws = qe_workspace_get(stream);
    constexpr int CTA_TILES = RW * MR, ROWS = CTA_TILES * 16, TOK = TW * NT * 8, NTC = TOK / 8;
    constexpr int WB = ROWS * iq_qe_split_tile_u4(KIND), ST = WB + TOK * 64;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + iq_qe_split_lut_bytes(KIND);
    static_assert(SMEM_BYTES <= 101376, "split launch SMEM over sm_86/89/120 opt-in limit");
    const int n_groups = cols / GL_GROUP, n_tiles = rows / 16, total_nt = m_pad >> 3;
    const int ntb = (total_nt + NTC - 1) / NTC, nrb = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int n_units = nrb * ntb;
    const int max_k = ((n_groups / 2) < 16) ? (n_groups / 2) : 16;
    const int rem = (g_qe_sms > 0) ? (n_units % g_qe_sms) : 0;
    int k_q = 1;
    if (rem > 0 && max_k >= 2) {
        const int full_rounds = (n_units - rem) / g_qe_sms;
        const double full_cost = (double)full_rounds * (double)n_groups;
        double best_cost = full_cost + (double)n_groups;
        for (int k = 2; k <= max_k; ++k) {
            if (rem * k > 512) break;
            const int piece_waves = (rem * k + g_qe_sms - 1) / g_qe_sms;
            const double piece_groups = (double)((n_groups + k - 1) / k) + 2.0;
            const double cost = full_cost + (double)piece_waves * piece_groups;
            if (cost < best_cost - 1e-9) { best_cost = cost; k_q = k; }
        }
    }
    static int split_kq_env = -2, split_rgrp_env = -2;
    if (split_kq_env == -2) {
        const char* e = getenv("GLIMMER_IQ_QE_KQ"); split_kq_env = (e && e[0]) ? atoi(e) : -1;
        const char* r = getenv("GLIMMER_IQ_QE_RGRP"); split_rgrp_env = (r && r[0]) ? atoi(r) : -1;
    }
    if (split_kq_env > 0 && rem > 0 && split_kq_env <= 16) {
        k_q = split_kq_env;
        if (rem * k_q > 512) k_q = 512 / rem;
    }
    const int tail_cnt = (k_q > 1) ? rem : 0;
    const int full_units = n_units - tail_cnt;
    const int total_work = full_units + tail_cnt * k_q;
    const int max_grid = (g_qe_sms > 0) ? (g_qe_sms * MIN_BLK) : 1;
    const int grid = (total_work < max_grid) ? total_work : max_grid;
    int rgrp = (int)((3u << 20) / ((size_t)ROWS * (size_t)cols / 2));
    if (rgrp < 1) rgrp = 1;
    if (split_rgrp_env > 0) rgrp = split_rgrp_env;
    gemm_iq_qe_split_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK><<<grid, 256, SMEM_BYTES, stream>>>(
        (const uint4*)W, (const uint4*)xq, sx, (half*)Y,
        M, rows, n_groups, m_pad, n_tiles,
        qws.ticket, qws.flags, qws.ws,
        n_units, full_units, k_q, total_work, nrb, ntb, rgrp, y_stride);
    q4tc_check_cuda(cudaGetLastError(), "gemm_iq_qe_split_persistent_kernel launch");
}

bool iq_qe_split_dispatch(const void* W, int kind, const void* xq, const float* sx,
                          void* Y_f16, int rows, int cols, int M, int m_pad,
                          int y_stride, cudaStream_t stream) {
    if (kind != IQ_KIND_IQ2_S && kind != IQ_KIND_Q3K && kind != IQ_KIND_IQ2_XS) return false;
    if (M < 2 || !W || !xq || !sx || !Y_f16)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_split_dispatch: M < 2 or null pointer");
    if (rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % 256) != 0 ||
        m_pad < 8 || (m_pad % 8) != 0 || m_pad < ((M + 7) / 8) * 8 || y_stride < rows)
        q4tc_check_cuda(cudaErrorInvalidValue, "iq_qe_split_dispatch: invalid shape");
    const int total_nt = m_pad >> 3;
    if (total_nt <= 4) {  // M = 2..32: warpsplit TN = total_nt in 1..4
        // 64-row RM4 Ora kernel on large-row shapes for IQ2_S / IQ2_XS
        // (Q3_K stays on the committed warpsplit kernel).
        if ((kind == IQ_KIND_IQ2_S || kind == IQ_KIND_IQ2_XS) &&
            iq_qe_ora_try_launch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream)) {
            q4tc_check_cuda(cudaGetLastError(), "iq_qe_split_dispatch launch");
            return true;
        }
        if (kind == IQ_KIND_IQ2_S) launch_iq_qe_split_warpsplit<IQ_KIND_IQ2_S>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else if (kind == IQ_KIND_Q3K) launch_iq_qe_split_warpsplit<IQ_KIND_Q3K>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else launch_iq_qe_split_warpsplit<IQ_KIND_IQ2_XS>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    } else if (total_nt <= 8) {  // M = 33..64 (TN 5..8)
        // 64-row RM4 Ora first for IQ2_S / IQ2_XS (128 thr, MINB=3,
        // plain / KSPLIT as in iq_qe_ora.cu). Persistent TW1
        // <8,1,1,8,5,1> below is only a fallback for rows % 64 != 0 /
        // kp < 2 / workspace overflow; Q3_K has no Ora kind and stays
        // on the persistent shape.
        if ((kind == IQ_KIND_IQ2_S || kind == IQ_KIND_IQ2_XS) &&
            iq_qe_ora_try_launch(W, kind, xq, sx, Y_f16, rows, cols, M, m_pad, y_stride, stream)) {
            q4tc_check_cuda(cudaGetLastError(), "iq_qe_split_dispatch launch");
            return true;
        }
        if (kind == IQ_KIND_IQ2_S)
            launch_iq_qe_split_persistent_cfg<IQ_KIND_IQ2_S, 8, 1, 1, 8, 5, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else if (kind == IQ_KIND_Q3K)
            launch_iq_qe_split_persistent_cfg<IQ_KIND_Q3K, 8, 1, 1, 8, 5, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else
            launch_iq_qe_split_persistent_cfg<IQ_KIND_IQ2_XS, 8, 1, 1, 8, 5, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    } else {  // M >= 65: persistent 128x128
        if (kind == IQ_KIND_IQ2_S) launch_iq_qe_split_persistent_cfg<IQ_KIND_IQ2_S, 4, 2, 2, 8, 4, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else if (kind == IQ_KIND_Q3K) launch_iq_qe_split_persistent_cfg<IQ_KIND_Q3K, 4, 2, 2, 8, 4, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
        else launch_iq_qe_split_persistent_cfg<IQ_KIND_IQ2_XS, 4, 2, 2, 8, 4, 1>(W, xq, sx, Y_f16, M, rows, cols, m_pad, y_stride, stream);
    }
    q4tc_check_cuda(cudaGetLastError(), "iq_qe_split_dispatch launch");
    return true;
}

#define IQ_QE_SPLIT_P_INST(KIND, RW, TW, MR, NT, NS, MIN_BLK) \
    template __global__ void gemm_iq_qe_split_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK>( \
        const uint4* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int n_tiles, \
        unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws, \
        int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int y_stride)
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_S, 8, 1, 1, 8, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_S, 4, 2, 2, 4, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_S, 4, 2, 4, 4, 4, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_S, 4, 2, 2, 8, 4, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_Q3K, 8, 1, 1, 8, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_Q3K, 4, 2, 2, 4, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_Q3K, 4, 2, 4, 4, 4, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_Q3K, 4, 2, 2, 8, 4, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_XS, 8, 1, 1, 8, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_XS, 4, 2, 2, 4, 5, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_XS, 4, 2, 4, 4, 4, 1);
IQ_QE_SPLIT_P_INST(IQ_KIND_IQ2_XS, 4, 2, 2, 8, 4, 1);
#undef IQ_QE_SPLIT_P_INST

#define IQ_QE_SPLIT_WS_INST(KIND, TN) \
    template __global__ void gemm_iq_qe_split_warpsplit_kernel<KIND, TN>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride)
#define IQ_QE_SPLIT_ORA_WS_INST(KIND, TN) \
    template __global__ void gemm_iq_qe_split_ora_warpsplit_kernel<KIND, TN>( \
        const uint8_t* __restrict__ W, const uint4* __restrict__ xq4, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, int y_stride)
IQ_QE_SPLIT_WS_INST(IQ_KIND_Q3K, 1);
IQ_QE_SPLIT_WS_INST(IQ_KIND_Q3K, 2);
IQ_QE_SPLIT_WS_INST(IQ_KIND_Q3K, 3);
IQ_QE_SPLIT_WS_INST(IQ_KIND_Q3K, 4);
IQ_QE_SPLIT_WS_INST(IQ_KIND_IQ2_XS, 1);
IQ_QE_SPLIT_WS_INST(IQ_KIND_IQ2_XS, 2);
IQ_QE_SPLIT_WS_INST(IQ_KIND_IQ2_XS, 3);
IQ_QE_SPLIT_WS_INST(IQ_KIND_IQ2_XS, 4);
IQ_QE_SPLIT_ORA_WS_INST(IQ_KIND_IQ2_S, 1);
IQ_QE_SPLIT_ORA_WS_INST(IQ_KIND_IQ2_S, 2);
IQ_QE_SPLIT_ORA_WS_INST(IQ_KIND_IQ2_S, 3);
IQ_QE_SPLIT_ORA_WS_INST(IQ_KIND_IQ2_S, 4);
#undef IQ_QE_SPLIT_ORA_WS_INST
#undef IQ_QE_SPLIT_WS_INST
