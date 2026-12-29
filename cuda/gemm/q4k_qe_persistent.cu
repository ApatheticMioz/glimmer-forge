#include "q4k_qe_persistent.cuh"

// Q4K-QE persistent cp.async.cg + mbarrier specializations and init.
// Shapes (shape_tok sentinel mirrors q4tc_qe_decode_persistent.cu):
//   16 -> 256x16 <4,2,4,1,8>   32 -> 256x32 <4,2,4,2,8>
//   48 -> 256x48 <4,2,4,3,5>   348 -> 128x48 <4,2,2,3,8>
//   164 -> 256x64 <4,2,4,4,5>  64 -> 128x64 <4,2,2,4,8>
//   128 -> 128x128 <4,2,2,8,6> (NS=6: NS=7 needs 102,512 B > 101,376 B)
// Workspace (g_qe_ticket/flags/ws, defined in dispatch.cu) is shared with
// Q4TC-QE: g_qe_ticket is extern, not static, so glimmer_q4tcqe_init
// allocates it; this init only registers Q4K-QE SMEM attributes.

template <int RW, int TW, int MR, int NT, int NS>
static void q4kqe_register_persistent(const char* name) {
    constexpr int ROWS = RW * MR * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int ST = ROWS * 32 + TOK * 64;
    constexpr int RB = ROWS * 16 + TOK * 16;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
    q4tc_check_cuda(cudaFuncSetAttribute(gemm_q4kqe_persistent_kernel<RW, TW, MR, NT, NS>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES), name);
    q4tc_check_cuda(cudaFuncSetAttribute(gemm_q4kqe_persistent_kernel<RW, TW, MR, NT, NS>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100), name);
}

extern "C" void glimmer_q4kqe_init(cudaStream_t stream) {
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) glimmer_q4tcqe_init(stream);
    static bool attr = false;
    if (attr) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
    if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                        "glimmer_q4kqe_init must be called before CUDA graph capture");
    }
    q4kqe_register_persistent<4, 2, 4, 1, 8>("q4kqe_attr_256x16");
    q4kqe_register_persistent<4, 2, 4, 2, 8>("q4kqe_attr_256x32");
    q4kqe_register_persistent<4, 2, 4, 3, 5>("q4kqe_attr_256x48");
    q4kqe_register_persistent<4, 2, 2, 3, 8>("q4kqe_attr_128x48");
    q4kqe_register_persistent<4, 2, 4, 4, 5>("q4kqe_attr_256x64");
    q4kqe_register_persistent<4, 2, 2, 4, 8>("q4kqe_attr_128x64");
    q4kqe_register_persistent<4, 2, 2, 8, 6>("q4kqe_attr_128x128");
    attr = true;
}

void launch_gemm_q4kqe_decode_persistent(const void* W, const void* H,
    const void* xq, const int16_t* xs32, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    int shape_tok, int y_stride, cudaStream_t stream) {
    const double ks_ov = 2.0;
    if (shape_tok == 16) {
        launch_q4kqe_persistent_cfg<4, 2, 4, 1, 8>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 32) {
        launch_q4kqe_persistent_cfg<4, 2, 4, 2, 8>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 48) {
        launch_q4kqe_persistent_cfg<4, 2, 4, 3, 5>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 348) {
        launch_q4kqe_persistent_cfg<4, 2, 2, 3, 8>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 164) {
        launch_q4kqe_persistent_cfg<4, 2, 4, 4, 5>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 64) {
        launch_q4kqe_persistent_cfg<4, 2, 2, 4, 8>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else if (shape_tok == 128) {
        launch_q4kqe_persistent_cfg<4, 2, 2, 8, 6>(W, H, xq, xs32, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles, ks_ov, 1, y_stride, stream);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue,
                        "launch_gemm_q4kqe_decode_persistent: unsupported shape_tok");
    }
}

#define Q4KQE_INST(RW, TW, MR, NT, NS) \
    template __global__ void gemm_q4kqe_persistent_kernel<RW, TW, MR, NT, NS>( \
        const uint4* __restrict__ W, const uint4* __restrict__ H, \
        const uint4* __restrict__ xq4, const int16_t* __restrict__ xs32, \
        const float* __restrict__ sx, half* __restrict__ Y, \
        int M, int rows, int n_groups, int m_pad, \
        unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws, \
        int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int y_stride)
Q4KQE_INST(4, 2, 4, 1, 8);
Q4KQE_INST(4, 2, 4, 2, 8);
Q4KQE_INST(4, 2, 4, 3, 5);
Q4KQE_INST(4, 2, 2, 3, 8);
Q4KQE_INST(4, 2, 4, 4, 5);
Q4KQE_INST(4, 2, 2, 4, 8);
Q4KQE_INST(4, 2, 2, 8, 6);
#undef Q4KQE_INST
