#include "q4tc_qe_persistent.cuh"

// Q4TC-QE persistent cp.async.cg + mbarrier decode specializations (M = 9..64, rows % 128 == 0).
// Shapes (1 CTA/SM, NS = pipeline stages):
//   M = 49..64:  128x64 <4,2,2,4,11> for qkvg/wo; 256x64 <4,2,4,4,7> for ffn_gu/ffn_down
//   M = 41..48:  128x48 <4,2,2,3,11> for qkvg/wo; 256x48 <4,2,4,3,8> for ffn_gu/ffn_down
//   M = 33..40:  128x40 <8,1,1,5,11> for qkvg/wo; 256x40 <8,1,2,5,8> for ffn_gu/ffn_down
//   M = 17..32:  256x32 <4,2,4,2,9> for ffn_gu/ffn_down (qkvg/wo stay on warpsplit)
//   M =  9..16:  256x16 <4,2,4,1,10> for ffn_gu (rows > 8704; ffn_down stays on warpsplit)
//
// 256x64 decode shares <4,2,4,4,7> with prefill; its single explicit
// instantiation lives in q4tc_qe_prefill.cu.
//
// TOK=40 requires TW=1, NT=5 (TOK = TW*NT*8 = 40, 5 eight-token tiles),
// hence RW=8: 128x40 is <8,1,1,5,11> and 256x40 is <8,1,2,5,8>. Each warp
// covers MR row tiles x all 5 token chunks (tw is identically 0). SMEM
// (NS*ST + 2*NS*8 + 4*RB, ST = ROWS*32 + TOK*64, RB = ROWS*4 + TOK*4)
// is 76,080 B (128x40, NS=11) and 90,880 B (256x40, NS=8), both <= 101,376 B
// (sm_86 99 KiB); NS=9 for 256x40 would be 101,648 B and does not fit.
// The TOK=48 fallback for M=40 wasted 8/48 tile rows; 256x40 NS=8 matches
// the 256x48 decode shape's NS=8.
//
// 256x64 <4,2,4,4,7> shares its single explicit definition with
// q4tc_qe_prefill.cu; the extern template keeps this TU from instantiating a
// second copy.
extern template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 4, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);

void launch_gemm_q4tcqe_decode_persistent(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    int shape_tok, int glu, cudaStream_t stream) {
    const double ks_ov = 2.0;
    if (shape_tok == 64) {
        launch_q4tcqe_persistent_cfg<4, 2, 2, 4, 11>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 164) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 4, 7>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 40) {
        launch_q4tcqe_persistent_cfg<8, 1, 2, 5, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 340) {
        launch_q4tcqe_persistent_cfg<8, 1, 1, 5, 11>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 48) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 3, 8>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 348) {
        launch_q4tcqe_persistent_cfg<4, 2, 2, 3, 11>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 32) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 2, 9>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else if (shape_tok == 16) {
        launch_q4tcqe_persistent_cfg<4, 2, 4, 1, 10>(
            W, OS, GRID, xq, xs, sx, Y,
            M, rows, cols, m_pad, total_nt, n_tiles,
            glu, ks_ov, 1, stream);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemm_q4tcqe_decode_persistent: unsupported shape_tok");
    }
}

// Decode persistent SMEM checks: SMEM = NS*ST + 2*NS*8 + 4*RB with
// ST = ROWS*32 + TOK*64 and RB = ROWS*4 + TOK*4 (see common.cuh
// qe_persistent_smem_bytes and QE_PERSISTENT_SHAPES).
//   128x64 <4,2,2,4,11>: ST= 8,192 RB=  768 -> 93,360 B
//   256x64 <4,2,4,4,7>:  ST=12,288 RB=1,280 -> 91,248 B (instantiated in q4tc_qe_prefill.cu)
//   256x48 <4,2,4,3,8>:  ST=11,264 RB=1,216 -> 95,104 B
//   128x48 <4,2,2,3,11>: ST= 7,168 RB=  704 -> 81,840 B
//   256x40 <8,1,2,5,8>:  ST=10,752 RB=1,184 -> 90,880 B
//   128x40 <8,1,1,5,11>: ST= 6,656 RB=  672 -> 76,080 B
//   256x32 <4,2,4,2,9>:  ST=10,240 RB=1,152 -> 96,912 B
//   256x16 <4,2,4,1,10>: ST= 9,216 RB=1,088 -> 96,672 B
// All <= 101,376 B (sm_86 99 KiB) and NS <= 11 (kernel static_assert).
static_assert(qe_persistent_smem_bytes(4, 2, 2, 4, 11) == 93360 &&
              qe_persistent_smem_bytes(4, 2, 2, 4, 11) <= 101376,
              "decode 128x64 NS=11 SMEM must be 93,360 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(4, 2, 4, 4, 7) == 91248 &&
              qe_persistent_smem_bytes(4, 2, 4, 4, 7) <= 101376,
              "decode/prefill 256x64 NS=7 SMEM must be 91,248 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(4, 2, 4, 3, 8) == 95104 &&
              qe_persistent_smem_bytes(4, 2, 4, 3, 8) <= 101376,
              "decode 256x48 NS=8 SMEM must be 95,104 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(4, 2, 2, 3, 11) == 81840 &&
              qe_persistent_smem_bytes(4, 2, 2, 3, 11) <= 101376,
              "decode 128x48 NS=11 SMEM must be 81,840 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(8, 1, 2, 5, 8) == 90880 &&
              qe_persistent_smem_bytes(8, 1, 2, 5, 8) <= 101376,
              "decode 256x40 NS=8 SMEM must be 90,880 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(8, 1, 1, 5, 11) == 76080 &&
              qe_persistent_smem_bytes(8, 1, 1, 5, 11) <= 101376,
              "decode 128x40 NS=11 SMEM must be 76,080 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(4, 2, 4, 2, 9) == 96912 &&
              qe_persistent_smem_bytes(4, 2, 4, 2, 9) <= 101376,
              "decode 256x32 NS=9 SMEM must be 96,912 B <= 101,376 B");
static_assert(qe_persistent_smem_bytes(4, 2, 4, 1, 10) == 96672 &&
              qe_persistent_smem_bytes(4, 2, 4, 1, 10) <= 101376,
              "decode 256x16 NS=10 SMEM must be 96,672 B <= 101,376 B");
static_assert(8 * 1 == 8 && 2 * 5 <= 16 && 256 / 4 + 40 / 4 <= 256,
              "256x40 <8,1,2,5,8>: RW*TW, MR*NT and NRW+NRX guards");
static_assert(8 * 1 == 8 && 1 * 5 <= 16 && 128 / 4 + 40 / 4 <= 256,
              "128x40 <8,1,1,5,11>: RW*TW, MR*NT and NRW+NRX guards");

// Explicit instantiations for glimmer_q4tcqe_init (cudaFuncSetAttribute) in dispatch.cu.
// 256x64 <4,2,4,4,7> is instantiated once in q4tc_qe_prefill.cu.
template __global__ void gemm_q4tcqe_prefill_kernel<8, 1, 2, 5, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<8, 1, 1, 5, 11>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 4, 11>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 3, 8>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 3, 11>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 2, 9>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 1, 10>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
