#include "q4tc_qe_persistent.cuh"

// Q4TC-QE persistent cp.async.cg + mbarrier decode specializations (M = 9..64, rows % 128 == 0).
// Shapes:
//   M = 49..64:  128x64 (NS=8, 1 CTA/SM) for qkvg/wo; 256x64 (NS=5, 1 CTA/SM) for ffn_gu/ffn_down
//   M = 33..48:  128x48 (NS=8, 1 CTA/SM) for qkvg/wo; 256x48 (NS=5, 1 CTA/SM) for ffn_gu/ffn_down
//   M = 17..32:  256x32 (NS=8, 1 CTA/SM) for ffn_gu/ffn_down (qkvg/wo stay on warpsplit)
//   M =  9..16:  256x16 (NS=8, 1 CTA/SM) for ffn_gu (rows > 8704; ffn_down stays on warpsplit)

void launch_gemm_q4tcqe_decode_persistent(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    int shape_tok, int glu, cudaStream_t stream) {
    const double ks_ov = 2.0;
    if (shape_tok == 64) {
        launch_q4tcqe_persistent_cfg<4, 2, 2, 4, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 164) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 4, 5>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 48) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 3, 5>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 348) {
        launch_q4tcqe_persistent_cfg<4, 2, 2, 3, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 32) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 2, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 16) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 1, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4tcqe_decode_persistent: unsupported shape_tok");
    }
}

// Explicit instantiations for glimmer_q4tcqe_init (cudaFuncSetAttribute) in dispatch.cu.
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 4, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 4, 5>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 3, 5>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 3, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 2, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 1, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
