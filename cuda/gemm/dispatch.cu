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

template <int RW, int TW, int MR, int NT, int NS>
static void qe_register_persistent(const char* name) {
    constexpr int ROWS = RW * MR * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int ST = ROWS * 32 + TOK * 64;
    constexpr int RB = ROWS * 4 + TOK * 4;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
    static_assert(SMEM_BYTES <= 101376, "QE persistent SMEM exceeds sm_86 99 KiB (101,376 B) dynamic SMEM limit");
    q4tc_check_cuda(
        cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES),
        name
    );
    q4tc_check_cuda(
        cudaFuncSetAttribute(gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
        name
    );
}

extern "C" void glimmer_q4tcqe_init(cudaStream_t stream) {
    if (g_qe_sms == 0) {
        int dev = 0;
        q4tc_check_cuda(cudaGetDevice(&dev), "cudaGetDevice(q4tcqe)");
        int sms = 0;
        q4tc_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount(q4tcqe)");
        g_qe_sms = (sms > 0) ? sms : 82;
    }
    if (!g_qe_attr) {
        qe_register_persistent<4, 2, 2, 8, 7>("cudaFuncSetAttribute(prefill_128x128)");
        qe_register_persistent<4, 2, 4, 4, 7>("cudaFuncSetAttribute(prefill_256x64)");
        qe_register_persistent<4, 2, 2, 4, 8>("cudaFuncSetAttribute(decode_128x64)");
        qe_register_persistent<4, 2, 4, 4, 5>("cudaFuncSetAttribute(decode_256x64_ns5)");
        qe_register_persistent<4, 2, 4, 3, 5>("cudaFuncSetAttribute(decode_256x48_ns5)");
        qe_register_persistent<4, 2, 2, 3, 8>("cudaFuncSetAttribute(decode_128x48_ns8)");
        // TOK=40 (TW=1, NT=5): 256x40 NS=8 = 90,880 B; 128x40 NS=8 = 56,064 B.
        qe_register_persistent<8, 1, 2, 5, 8>("cudaFuncSetAttribute(decode_256x40_ns8)");
        qe_register_persistent<8, 1, 1, 5, 8>("cudaFuncSetAttribute(decode_128x40_ns8)");
        qe_register_persistent<4, 2, 4, 2, 8>("cudaFuncSetAttribute(decode_256x32)");
        qe_register_persistent<4, 2, 4, 1, 8>("cudaFuncSetAttribute(decode_256x16)");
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

    static int qe_ext_persist = -1;
    if (qe_ext_persist < 0) {
        const char* e = getenv("GLIMMER_QE_EXT_PERSIST");
        qe_ext_persist = (e && e[0] == '0') ? 0 : 1;
    }

    const int total_nt = m_pad / 8;
    const bool wide_gemm = (cols > 6656) || (rows > 8704);
    if (qe_ext_persist && total_nt == 2 && (rows % 256) == 0 && rows > 8704) {
        launch_gemm_q4tcqe_decode_persistent(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, 16, glu, stream);
        return;
    }
    if (total_nt >= 3 && total_nt <= 4 && (rows % 256) == 0 && wide_gemm) {
        launch_gemm_q4tcqe_decode_persistent(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, 32, glu, stream);
        return;
    }

    if (total_nt <= 4) {
        if (n_tiles <= 600) {
            if (total_nt == 1)      launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 1, glu, stream);
            else if (total_nt == 2) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 2, glu, stream);
            else if (total_nt == 3) launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 3, glu, stream);
            else                    launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, glu, stream);
        } else {
            if (total_nt == 1)      launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, 1, glu, stream);
            else if (total_nt == 2) launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, 2, glu, stream);
            else if (total_nt == 3) launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, 3, glu, stream);
            else                    launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 4, 4, glu, stream);
        }
        q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe smallm launch");
        return;
    }

    static int qe_geom = -1;
    if (qe_geom < 0) {
        const char* e = getenv("GLIMMER_QE_GEOM");
        qe_geom = (e && e[0] == '2') ? 256 : 128;
    }

    const bool rows256 = (rows % 256) == 0;
    if (total_nt == 5 && (rows % 128) == 0) {
        // m_pad == 40 (M = 33..40, the N=8 steady wave): native TOK=40 tiles
        // instead of the TOK=48 fallback, which wasted 8/48 tile rows and
        // forced NS=5 on 256x48. total_nt <= 4 and total_nt >= 6 are untouched.
        const int shape = (rows256 && (qe_geom == 256 || wide_gemm)) ? 40 : 340;
        launch_gemm_q4tcqe_decode_persistent(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, shape, glu, stream);
        return;
    }
    if (total_nt <= 6 && (rows % 128) == 0) {
        const int shape = (rows256 && (qe_geom == 256 || wide_gemm)) ? 48 : 348;
        launch_gemm_q4tcqe_decode_persistent(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, shape, glu, stream);
        return;
    }
    if (total_nt <= 8 && (rows % 128) == 0) {
        const int shape = (rows256 && (qe_geom == 256 || wide_gemm)) ? 164 : 64;
        launch_gemm_q4tcqe_decode_persistent(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, shape, glu, stream);
        return;
    }

    if (total_nt > 8 && (rows % 128) == 0) {
        // 128x128 tiles, unless the last one would be at most half full: M = 129..192 costs three
        // 256x64 tiles instead of the time of 256 rows.
        const bool use256 = rows256 && (qe_geom == 256 || (total_nt - 1) % 16 < 8);
        launch_gemm_q4tcqe_prefill(W, OS, GRID, xq, xs, sx, Y, M, rows, cols, m_pad, total_nt, n_tiles, use256, glu, stream);
        return;
    }

    if (total_nt <= 12) {
        if (n_tiles <= 600) {
            if (total_nt <= 8) {
                launch_gemm_q4tcqe_tc_warpsplit(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, total_nt, glu, stream);
            } else {
                launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 4, glu, stream);
            }
        } else {
            launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 8, glu, stream);
        }
    } else {
        launch_gemm_q4tcqe_tc_fast(W, OS, GRID, xq, xs, sx, Y, M, rows, n_groups, m_pad, 8, 8, glu, stream);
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
