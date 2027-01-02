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

// Per-owner QE workspaces: owner 0 target, owner 1 DFlash drafter. The legacy
// g_qe_* globals above mirror owner 0 for init guards.
static QeWorkspace g_qe_ws_owner[2] = { {nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr} };
static thread_local int t_qe_owner = 0;

// GLIMMER_QE_SPLIT_WS=0 disables the separate owner-1 (drafter) workspace,
// aliasing owner 1 onto owner 0's single 32 MiB allocation instead of paying
// for a second one. Default (unset or any value other than "0") is 1:
// per-owner isolation. Cached like GLIMMER_QE_EXT_PERSIST; the Rust
// QeOwnerGuard / drafter init apply the same rule.
static int qe_split_ws_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = getenv("GLIMMER_QE_SPLIT_WS");
        enabled = (e && e[0] == '0') ? 0 : 1;
    }
    return enabled;
}

extern "C" void glimmer_qe_set_owner(int owner) {
    if (owner != 0 && owner != 1) {
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_qe_set_owner: owner must be 0 or 1");
    }
    t_qe_owner = owner;
}

extern "C" int glimmer_qe_get_owner(void) { return t_qe_owner; }

static void qe_ensure_sms() {
    if (g_qe_sms == 0) {
        int dev = 0;
        q4tc_check_cuda(cudaGetDevice(&dev), "cudaGetDevice(q4tcqe)");
        int sms = 0;
        q4tc_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount(q4tcqe)");
        g_qe_sms = (sms > 0) ? sms : 82;
    }
}

static void qe_init_workspace_impl(int owner, cudaStream_t stream) {
    // Disabled split workspace: owner 1 shares owner 0's allocation, so
    // there is nothing to allocate (and no capture guard to trip on).
    if (owner == 1 && !qe_split_ws_enabled()) return;
    qe_ensure_sms();
    QeWorkspace& w = g_qe_ws_owner[owner];
    const bool need_ticket = !w.ticket, need_flags = !w.flags, need_ws = !w.ws;
    if (!need_ticket && !need_flags && !need_ws) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
    if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                        "glimmer_qe_init_workspace must be called before CUDA graph capture");
    }
    if (need_ticket) {
        q4tc_check_cuda(cudaMalloc(&w.ticket, sizeof(unsigned)), "cudaMalloc(g_qe_ticket)");
        q4tc_check_cuda(cudaMemsetAsync(w.ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_ticket)");
    }
    if (need_flags) {
        q4tc_check_cuda(cudaMalloc(&w.flags, (size_t)g_qe_sms * sizeof(unsigned)), "cudaMalloc(g_qe_flags)");
        q4tc_check_cuda(cudaMemsetAsync(w.flags, 0, (size_t)g_qe_sms * sizeof(unsigned), stream), "cudaMemsetAsync(g_qe_flags)");
    }
    if (need_ws) {
        // 32 MiB exactly. The persistent launcher caps K-slice pieces at
        // 8192/(MR*NT) so a piece (MR*NT*256 uint4) never overflows it
        // (341 pieces of 96 KiB at 256x96, 512 of 64 KiB at MR*NT=16);
        // the M=1 split-K GEMV checks its xq_tc + partials fit here too.
        const size_t ws_bytes = (size_t)512 * 256 * 64 * sizeof(int32_t);
        q4tc_check_cuda(cudaMalloc(&w.ws, ws_bytes), "cudaMalloc(g_qe_ws)");
    }
    if (owner == 0) {
        g_qe_ticket = w.ticket;
        g_qe_flags  = w.flags;
        g_qe_ws     = w.ws;
    }
}

extern "C" void glimmer_qe_init_workspace(int owner, cudaStream_t stream) {
    if (owner != 0 && owner != 1) {
        q4tc_check_cuda(cudaErrorInvalidValue, "glimmer_qe_init_workspace: owner must be 0 or 1");
    }
    qe_init_workspace_impl(owner, stream);
}

QeWorkspace qe_workspace_get(cudaStream_t stream) {
    const int owner = t_qe_owner;
    if (owner != 0 && owner != 1) {
        q4tc_check_cuda(cudaErrorInvalidValue, "qe_workspace_get: invalid owner");
    }
    if (owner == 1 && !qe_split_ws_enabled()) {
        qe_init_workspace_impl(0, stream);
        return g_qe_ws_owner[0];
    }
    qe_init_workspace_impl(owner, stream);
    return g_qe_ws_owner[owner];
}

// Launchers defined in q4tc_qe_decode.cu (declared locally so common.cuh and
// q4tc_qe_decode_persistent.cu stay untouched): TOK=96 persistent tiles and
// the M=1 split-K TC GEMV. Signatures must match those definitions exactly.
void launch_gemm_q4tcqe_decode_tok96(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    bool use256, int glu, cudaStream_t stream);
bool launch_gemv_q4tcqe_tc_splitk(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int rows, int n_groups, int m_pad, int glu, cudaStream_t stream);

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
    qe_ensure_sms();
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
        // TOK=96 (M=65..96): 256x96 NS=5 = 77,392 B; 128x96 NS=8 = 85,632 B.
        qe_register_persistent<4, 2, 4, 6, 5>("cudaFuncSetAttribute(decode_256x96_ns5)");
        qe_register_persistent<4, 2, 2, 6, 8>("cudaFuncSetAttribute(decode_128x96_ns8)");
        g_qe_attr = true;
    }
    qe_init_workspace_impl(0, stream);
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
        // INT8-TC split-K GEMV for the large rows (ffn_gu/ffn_down/lm_head);
        // DP4A is kept for n_tiles<=600, where it already wins. The
        // launcher returns false on any guard/workspace miss and the
        // DP4A paths below then run unchanged.
        if (rows > 8704 && n_tiles > 600 &&
            launch_gemv_q4tcqe_tc_splitk(W, OS, GRID, xq, xs, sx, Y,
                                          rows, n_groups, m_pad, glu, stream)) {
            q4tc_check_cuda(cudaGetLastError(), "gemv_q4tcqe_tc_splitk launch");
            return;
        }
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

    if (total_nt >= 9 && total_nt <= 12 && (rows % 128) == 0) {
        // M=65..96 (m_pad 72..96): native TOK=96 decode tiles, ks_ov=2.0,
        // instead of the prefill-tuned 128x128/256x64 path below. M>=97
        // (total_nt>=13) still uses prefill. Default to 128x96 (183 regs,
        // 0 spills): 256x96 has MR*NT=24 accumulators, which ptxas caps at
        // 255 regs with 152/340 B spills, so it is only selected when
        // GLIMMER_QE_GEOM=2 is set explicitly (rows256 && qe_geom==256).
        const bool use256 = rows256 && (qe_geom == 256);
        launch_gemm_q4tcqe_decode_tok96(W, OS, GRID, xq, xs, sx, Y,
                                         M, rows, cols, m_pad, total_nt, n_tiles,
                                         use256, glu, stream);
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
