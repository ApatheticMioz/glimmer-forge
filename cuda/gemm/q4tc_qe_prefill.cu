#include "q4tc_qe_persistent.cuh"

// Q4TC-QE persistent prefill specializations (128x128 and 256x64, NS=7) and wrapper.
// SMEM guard: the launcher in q4tc_qe_persistent.cuh uses
// NS*ST + 2*NS*8 + 4*RB with ST = ROWS*32 + TOK*64 and RB = ROWS*4 + TOK*4
// (common.cuh qe_persistent_smem_bytes).
// 256x64: 7*12288 + 112 + 4*1280 = 91,248 B; 128x128: 7*12288 + 112 +
// 4*1024 = 90,224 B. Both are <= 101,376 B (1 CTA/SM) and both have
// MR*NT = 16, the maximum the K-split workspace and accumulator arrays
// support, so neither shape needs a different NS. 256x64 <4,2,4,4,7> is
// shared by prefill and decode, so it has its single explicit instantiation
// here.
static_assert(qe_persistent_smem_bytes(4, 2, 4, 4, 7) == 91248 &&
              qe_persistent_smem_bytes(4, 2, 4, 4, 7) <= 101376,
              "prefill 256x64 NS=7 SMEM must stay within the 101,376 B cap");
static_assert(qe_persistent_smem_bytes(4, 2, 2, 8, 7) == 90224 &&
              qe_persistent_smem_bytes(4, 2, 2, 8, 7) <= 101376,
              "prefill 128x128 NS=7 SMEM must stay within the 101,376 B cap");

void launch_gemm_q4tcqe_prefill(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    bool use256, int glu, cudaStream_t stream) {
    if (use256) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 4, 7>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, 4.0, 1, stream);
    } else {
        launch_q4tcqe_persistent_cfg<4, 2, 2, 8, 7>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, 4.0, 1, stream);
    }
}

// Explicit instantiations for glimmer_q4tcqe_init (cudaFuncSetAttribute) in dispatch.cu.
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 8, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 4, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
