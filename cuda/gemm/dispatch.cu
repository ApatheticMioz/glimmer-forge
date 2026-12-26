#include "common.cuh"
#include <cstdio>
#include <cstdlib>

// extern "C" GEMM entry points and host dispatch (moved from cuda/glimmer_gemm.cu);
// state below is the sole definition for the `extern` declarations in common.cuh.

unsigned* g_q4tc_ticket = nullptr;
float*    g_q4tc_ws     = nullptr;
int       g_q4tc_sms    = 0;
unsigned* g_qe_ticket   = nullptr;
unsigned* g_qe_flags    = nullptr;
int32_t*  g_qe_ws       = nullptr;
int       g_qe_sms      = 0;

// ============================================================================
// C FFI Entry Point: Unified Full-82-SM Q4G256_TC Matmul Dispatch (M = 1..4096+)
// ============================================================================

extern "C" void glimmer_q4tc_matmul(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y,
    int M, int rows, int cols, int n_slabs, int gps, int m_pad,
    cudaStream_t stream
) {
    static int chunk_enabled = -1;
    static int chunk_multislab = -1;
    if (chunk_enabled < 0) {
        const char* e = getenv("GLIMMER_PREFILL_CHUNK");
        chunk_enabled = (e && e[0] == '0') ? 0 : 1;
        const char* m = getenv("GLIMMER_PREFILL_CHUNK_MULTISLAB");
        chunk_multislab = (m && m[0] == '1') ? 1 : 0;
    }

    const int n_groups = cols / GL_GROUP;
    const int n_tiles = rows / 16;

    if (M == 1) {
        if (n_tiles <= 600) {
            launch_gemv_q4g256_dp4a_warpsplit(W, S, Z, xq, ratios, scales, sums, Y,
                rows, n_groups, n_slabs, gps, m_pad, n_tiles, stream);
        } else {
            // ffn_gu (2496 tiles -> 312 CTAs) and lm_head (12628 tiles): WARPS=8 saturates GDDR6X!
            launch_gemv_q4g256_dp4a(W, S, Z, xq, ratios, scales, sums, Y,
                rows, n_groups, n_slabs, gps, m_pad, n_tiles, 8, stream);
        }
        return;
    }

    const int total_nt = m_pad / 8;
    if (total_nt == 1) {
        if (n_tiles <= 600) launch_gemm_q4g256_tc_warpsplit(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 1, stream);
        else                launch_gemm_q4g256_tc_smallm(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 1, stream);
    } else if (total_nt == 2) {
        if (n_tiles <= 600) launch_gemm_q4g256_tc_warpsplit(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 2, stream);
        else                launch_gemm_q4g256_tc_smallm(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 2, stream);
    } else if (total_nt <= 4) {
        if (total_nt == 4) {
            if (n_tiles <= 600) launch_gemm_q4g256_tc_warpsplit(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 4, stream);
            else                launch_gemm_q4g256_tc_smallm(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 4, stream);
        } else if (n_tiles <= 600) {
            launch_gemm_q4g256_tc_warpsplit(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 3, stream);
        } else {
            launch_gemm_q4g256_tc_smallm(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, n_tiles, 3, stream);
        }
    } else if (total_nt <= 12) {
        // M = 33..96 (M=64 bursts & N=40..64 batched decode!)
        if (n_slabs == 1) {
            if (n_tiles <= 600) {
                launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, 8, 4, true, true, 2, true, stream);
            } else {
                launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, 8, 8, true, true, 2, false, stream);
            }
        } else {
            launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, 4, 4, false, true, 3, true, stream);
        }
    } else {
        // M >= 97 (Prefill M=128..2048):
        //   A4 Persistent Chunk Kernel when M >= 128, rows % 128 == 0, and single-slab (ffn_gu 192.8 TOPS, qkvg, wo):
        //     - For n_slabs > 1 (ffn_down), A1 <4,8,false,false,2,true> at M >= 256 beats ROWS=128 multi-slab
        //       (55.52 ms vs 60.26 ms); multi-slab chunk remains explicitly selectable via GLIMMER_PREFILL_CHUNK_MULTISLAB=1.
        if (chunk_enabled && M >= 128 && (rows % 128 == 0) && (n_slabs == 1 || chunk_multislab)) {
            if ((rows % 256 == 0) && rows > 8704) {
                if (n_slabs == 1) {
                    launch_chunk_variant(W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, 256, false, false, stream);
                } else {
                    launch_chunk_variant(W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, 256, true, true, stream);
                }
            } else {
                if (n_slabs == 1) {
                    launch_chunk_variant(W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, 128, false, false, stream);
                } else {
                    launch_chunk_variant(W, S, Z, xq, ratios, scales, sums, Y,
                        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, 128, true, false, stream);
                }
            }
            return;
        }

        if (n_slabs == 1) {
            launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y,
                M, rows, n_groups, n_slabs, gps, m_pad, 8, 8, true, M < 768, 2, false, stream);
        } else if (M >= 256) {
            launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, 4, 8, false, false, 2, true, stream);
        } else {
            launch_gemm_q4g256_tc_fast(W, S, Z, xq, ratios, scales, sums, Y, M, rows, n_groups, n_slabs, gps, m_pad, 8, 4, false, false, 2, true, stream);
        }
    }
}
extern "C" void glimmer_q4tc_matmul_chunk_ws(
    const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y,
    int M, int rows, int cols, int n_slabs, int gps, int m_pad,
    cudaStream_t stream
) {
    const int n_groups = cols / GL_GROUP;
    const int n_tiles  = rows / 16;
    const int total_nt = m_pad / 8;
    launch_chunk_variant(W, S, Z, xq, ratios, scales, sums, Y,
        M, rows, cols, n_groups, n_slabs, gps, m_pad, total_nt, n_tiles, 256, true, true, stream);
}

static bool g_qe_attr = false;

extern "C" void glimmer_q4tcqe_init(cudaStream_t stream) {
    if (g_qe_sms == 0) {
        int dev = 0;
        q4tc_check_cuda(cudaGetDevice(&dev), "cudaGetDevice(q4tcqe)");
        int sms = 0;
        q4tc_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount(q4tcqe)");
        g_qe_sms = (sms > 0) ? sms : 82;
    }
    if (!g_qe_attr) {
        {
            constexpr int RW = 4, TW = 2, MR = 2, NT = 8, NS = 7;
            constexpr int CTA_TILES = RW * MR;
            constexpr int ROWS = CTA_TILES * 16;
            constexpr int TOK = TW * NT * 8;
            constexpr int ST = ROWS * 32 + TOK * 64;
            constexpr int RB = ROWS * 4 + TOK * 4;
            constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES),
                "cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel)"
            );
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
                "cudaFuncSetAttribute(carveout gemm_prefill)"
            );
            constexpr int RW2 = 4, TW2 = 2, MR2 = 4, NT2 = 4, NS2 = 7;
            constexpr int ROWS2 = RW2 * MR2 * 16;
            constexpr int TOK2 = TW2 * NT2 * 8;
            constexpr int ST2 = ROWS2 * 32 + TOK2 * 64;
            constexpr int RB2 = ROWS2 * 4 + TOK2 * 4;
            constexpr int SMEM2 = NS2 * ST2 + 2 * NS2 * 8 + 4 * RB2;
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW2, TW2, MR2, NT2, NS2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM2),
                "cudaFuncSetAttribute(prefill256)"
            );
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW2, TW2, MR2, NT2, NS2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
                "cudaFuncSetAttribute(carveout prefill256)"
            );
            // M=48..127 persistent path — 128-row x 64-token tile (RW=4,TW=2,MR=2,NT=4,
            // NS=7 -> ROWS=128, TOK=64, ntc_sel=8, 60,528 B dyn SMEM) for the M=64 decode verify.
            constexpr int RW3 = 4, TW3 = 2, MR3 = 2, NT3 = 4, NS3 = 7;
            constexpr int ROWS3 = RW3 * MR3 * 16;
            constexpr int TOK3 = TW3 * NT3 * 8;
            constexpr int ST3 = ROWS3 * 32 + TOK3 * 64;
            constexpr int RB3 = ROWS3 * 4 + TOK3 * 4;
            constexpr int SMEM3 = NS3 * ST3 + 2 * NS3 * 8 + 4 * RB3;
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW3, TW3, MR3, NT3, NS3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM3),
                "cudaFuncSetAttribute(prefill64)"
            );
            q4tc_check_cuda(
                cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW3, TW3, MR3, NT3, NS3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
                "cudaFuncSetAttribute(carveout prefill64)"
            );
        }
        g_qe_attr = true;
    }
    if (!g_qe_ticket) {
        q4tc_check_cuda(cudaMalloc(&g_qe_ticket, sizeof(unsigned)), "cudaMalloc(g_qe_ticket)");
        q4tc_check_cuda(cudaMemsetAsync(g_qe_ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_ticket)");
    }
    if (!g_qe_flags) {
        q4tc_check_cuda(cudaMalloc(&g_qe_flags, (size_t)g_qe_sms * sizeof(unsigned)), "cudaMalloc(g_qe_flags)");
        q4tc_check_cuda(cudaMemsetAsync(g_qe_flags, 0, (size_t)g_qe_sms * sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_flags)");
    }
    if (!g_qe_ws) {
        // 512 K-slice workspace slots (64 KB each = 32 MiB) so wave-tail splitting can cover rem*k <= 512
        const size_t ws_bytes = (size_t)512 * 256 * 64 * sizeof(int32_t);
        q4tc_check_cuda(cudaMalloc(&g_qe_ws, ws_bytes), "cudaMalloc(g_qe_ws)");
    }
}

static void q4tcqe_matmul_impl(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream, int glu
) {
    const int n_groups = cols / GL_GROUP;
    const int n_tiles  = rows / 16;

    if (M == 1) {
        if (n_tiles <= 600 && glu == 0) {
            launch_gemv_q4tcqe_dp4a_warpsplit(W, OS, GRID, xq, xs, sx, Y, rows, n_groups, m_pad, stream);
        } else {
            launch_gemv_q4tcqe_dp4a(W, OS, GRID, xq, xs, sx, Y, rows, n_groups, m_pad, 8, glu, stream);
        }
        q4tc_check_cuda(cudaGetLastError(), "gemv_q4tcqe launch");
        return;
    }

    const int total_nt = m_pad / 8;

    // Activation layout gate (must match every *_to_qe quantizer and tc_fast).
    const int prefill = qe_prefill_layout(M);

    static int qe_geom = -1;
    if (qe_geom < 0) {
        const char* e = getenv("GLIMMER_QE_GEOM");
        qe_geom = (e && e[0] == '2') ? 256 : 128;
    }
    const bool use_geom256 = (qe_geom == 256);

    // Persistent 7-stage cp.async TOK=64 tile (ROWS=128, MR=2, NT=4) for the M=48..127 decode/verify
    // range, gated by GLIMMER_QE_M64_PERSIST (default ON) via qe_prefill_layout. Set 0 to A/B the exact
    // same shapes against the stock gemm_q4tcqe_tc_warpsplit_kernel<4,8>.
    const bool persist_m64 = (prefill != 0) && (M < 128) && ((rows % 128) == 0);

    if (!prefill && total_nt <= 8 && (total_nt <= 4 || n_tiles <= 600)) {
        if (n_tiles <= 600) {
            if (total_nt == 1)      launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 1, glu, stream);
            else if (total_nt == 2) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 2, glu, stream);
            else if (total_nt == 3) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 3, glu, stream);
            else if (total_nt == 4) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, glu, stream);
            else if (total_nt == 5) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 5, glu, stream);
            else if (total_nt == 6) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 6, glu, stream);
            else if (total_nt == 7) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 7, glu, stream);
            else                    launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, glu, stream);
        } else {
            if (total_nt == 1)      { constexpr int W0=4,T0=1; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, W0, T0, glu, prefill, stream); }
            else if (total_nt == 2) { constexpr int W0=4,T0=2; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, W0, T0, glu, prefill, stream); }
            else if (total_nt == 3) { constexpr int W0=4,T0=3; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, W0, T0, glu, prefill, stream); }
            else                    { constexpr int W0=4,T0=4; dim3 g((total_nt+T0-1)/T0,(n_tiles+W0-1)/W0); launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, W0, T0, glu, prefill, stream); }
        }
        q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe smallm launch");
        return;
    }

    const bool use_chunk = persist_m64 || ((M >= 128) && ((rows % (use_geom256 ? 256 : 128)) == 0));
    if (use_chunk) {
        launch_gemm_q4tcqe_prefill(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, use_geom256, glu, stream);
        return;
    }

    if (total_nt <= 12) {
        if (n_tiles <= 600) {
            launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 4, glu, prefill, stream);
        } else {
            launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 8, glu, prefill, stream);
        }
    } else {
        launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 8, glu, prefill, stream);
    }
    q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe_tc_fast_kernel launch");
}

extern "C" void glimmer_q4tcqe_matmul(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 0);
}

extern "C" void glimmer_q4tcqe_matmul_glu(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 1);
}

// Deinterleaved split-GLU output (standard [M, 2*n_ff] layout) for LoRA-enabled ffn_gu.
extern "C" void glimmer_q4tcqe_matmul_glu_split(
    const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx,
    void* Y,
    int M, int rows, int cols, int m_pad,
    cudaStream_t stream
) {
    q4tcqe_matmul_impl(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, stream, 2);
}
