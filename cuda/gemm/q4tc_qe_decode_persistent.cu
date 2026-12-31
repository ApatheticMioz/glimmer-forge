#include "q4tc_qe_persistent.cuh"

// Q4TC-QE persistent cp.async.cg + mbarrier decode specializations (M = 9..64, rows % 128 == 0).
// Shapes:
//   M = 49..64:  128x64 (NS=8, 1 CTA/SM) for qkvg/wo; 256x64 (NS=5, 1 CTA/SM) for ffn_gu/ffn_down
//   M = 33..40:  128x40 (NS=8, 1 CTA/SM) for qkvg/wo; 256x40 (NS=8, 1 CTA/SM) for ffn_gu/ffn_down
//   M = 41..48:  128x48 (NS=8, 1 CTA/SM) for qkvg/wo; 256x48 (NS=5, 1 CTA/SM) for ffn_gu/ffn_down
//   M = 17..32:  256x32 (NS=8, 1 CTA/SM) for ffn_gu/ffn_down (qkvg/wo stay on warpsplit)
//   M =  9..16:  256x16 (NS=8, 1 CTA/SM) for ffn_gu (rows > 8704; ffn_down stays on warpsplit)
//
// TOK=40 requires TW=1, NT=5 (TOK = TW*NT*8 = 40, 5 eight-token tiles),
// hence RW=8: 128x40 is <8,1,1,5,8> and 256x40 is <8,1,2,5,8>. Each warp
// covers MR row tiles x all 5 token chunks (tw is identically 0). SMEM
// (NS*ST + 2*NS*8 + 4*RB, ST = ROWS*32 + TOK*64, RB = ROWS*4 + TOK*4)
// is 56,064 B (128x40, NS=8) and 90,880 B (256x40, NS=8), both <= 101,376 B
// (sm_86 99 KiB); NS=9 for 256x40 would be 101,648 B and does not fit.
// The TOK=48 fallback for M=40 wasted 8/48 tile rows and forced NS=5 on
// 256x48; NS=8 on 256x40 is the decode NS cap already used by 256x32.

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
    } else if (shape_tok == 40) {
        launch_q4tcqe_persistent_cfg<8, 1, 2, 5, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 340) {
        launch_q4tcqe_persistent_cfg<8, 1, 1, 5, 8>(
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

// TOK=40 static checks: SMEM formula is NS*ST + 2*NS*8 + 4*RB with
// ST = ROWS*32 + TOK*64 and RB = ROWS*4 + TOK*4 (see
// q4tc_qe_persistent.cuh and qe_register_persistent in dispatch.cu).
//   256x40 NS=8: ST=10,752 RB=1,184 -> 90,880 B <= 101,376 B
//   128x40 NS=8: ST= 6,656 RB=  672 -> 56,064 B <= 101,376 B
// Kernel-side guards (RW*TW==8, MR*NT<=16, NRW+NRX<=256, NS<=11) are
// checked by the kernel itself; NRW = ROWS/4, NRX = TOK/4.
static_assert(8 * (256 * 32 + 40 * 64) + 2 * 8 * 8 + 4 * (256 * 4 + 40 * 4) == 90880,
              "256x40 NS=8 SMEM must be 90,880 B");
static_assert(8 * (256 * 32 + 40 * 64) + 2 * 8 * 8 + 4 * (256 * 4 + 40 * 4) <= 101376,
              "256x40 NS=8 SMEM exceeds sm_86 99 KiB (101,376 B)");
static_assert(8 * (128 * 32 + 40 * 64) + 2 * 8 * 8 + 4 * (128 * 4 + 40 * 4) == 56064,
              "128x40 NS=8 SMEM must be 56,064 B");
static_assert(8 * (128 * 32 + 40 * 64) + 2 * 8 * 8 + 4 * (128 * 4 + 40 * 4) <= 101376,
              "128x40 NS=8 SMEM exceeds sm_86 99 KiB (101,376 B)");
static_assert(8 * 1 == 8 && 2 * 5 <= 16 && 256 / 4 + 40 / 4 <= 256,
              "256x40 <8,1,2,5,8>: RW*TW, MR*NT and NRW+NRX guards");
static_assert(8 * 1 == 8 && 1 * 5 <= 16 && 128 / 4 + 40 / 4 <= 256,
              "128x40 <8,1,1,5,8>: RW*TW, MR*NT and NRW+NRX guards");

// Explicit instantiations for glimmer_q4tcqe_init (cudaFuncSetAttribute) in dispatch.cu.
template __global__ void gemm_q4tcqe_prefill_kernel<8, 1, 2, 5, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<8, 1, 1, 5, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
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
