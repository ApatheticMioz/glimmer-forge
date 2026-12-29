#include "common.cuh"

// Split-K Q8_0 narrow-matrix launcher, defined in cuda/iq/iq_q8_kv.cu.
// Declared here (not in common.cuh) to keep this change to the two
// owning files.
bool launch_q8_0_narrow_splitk(const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, __half* Y, int y_stride,
    int M, int m_pad, cudaStream_t stream);

// Typed dispatch and the glimmer_iq_matmul entry point (moved from
// cuda/glimmer_iq.cu). dispatch_iq_kind keeps its original template
// signature and M/kind decision tree, except the Q8_0 narrow-matrix
// carve-out (n_tiles <= 32, M > 8) at the top, which routes to the
// split-K launcher in iq_q8_kv.cu instead of warpsplit/chunk. Each
// kernel launch goes through the non-templated launch_* wrappers
// declared in common.cuh, so this unit needs no kernel template
// definitions.
// Carveout flags (set_carveout) are passed only on the branches that
// set the attribute in the original dispatch; the wrappers set it at
// most once per template instantiation.

template <int KIND>
static void dispatch_iq_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_tiles = (rows + 15) >> 4;
    // Q8_0 narrow matrices (attn_k/attn_v, rows <= 512): the generic paths
    // below launch 2-8 CTAs at M = 17..64 for n_tiles <= 32. Split-K over
    // n_groups fills >= 128 CTAs via launch_q8_0_narrow_splitk; when it
    // returns false (splits <= 1 or no partials buffer) fall through to
    // the existing direct paths below. M <= 8, M > 64, and wider
    // matrices keep their existing paths. cols >= 256 is required for
    // n_groups >= 1 (the Q8_0 slab covers 256 columns).
    if (KIND == IQ_KIND_Q8_0 && M > 8 && M <= 64 && n_tiles <= 32 && cols >= 256 && launch_q8_0_narrow_splitk(W, rows, cols, xq_u2, sx32, Y, y_stride, M, m_pad, stream)) return;
    constexpr bool IS_FULL_K32 = (KIND != IQ_KIND_Q8_0 && KIND != IQ_KIND_Q4K && KIND != IQ_KIND_IQ4_XS);
    constexpr bool IS_SIMPLE_FULL = (KIND == IQ_KIND_IQ3_S || KIND == IQ_KIND_IQ3_XXS ||
                                     KIND == IQ_KIND_IQ2_XXS || KIND == IQ_KIND_Q2_0);
    // Wide: >= 82 CTAs at 8 tiles/CTA (iq_1wt_ldg_mma). Narrow: 2 tiles/CTA
    // (iq_4ws_full_mma, 4 warps split-K) fills all 82 SMs instead.
    const bool wide_mat = (n_tiles >= 656);
    if (M == 1) {
        if constexpr (IS_FULL_K32) {
            launch_gemv_iq_full_k32(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, stream);
        } else {
            launch_gemv_iq_m1(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, m_pad, KIND, stream);
        }
    } else if (M <= 4) {
        // IS_FULL_K32: decode each slab once across M = 2..4 tokens
        // (TOK_MAX tracks M in launch_gemv_iq_full_k32) instead of the
        // warpsplit cliff. Non-full kinds keep their M <= 8 warpsplit paths.
        if constexpr (IS_FULL_K32) {
            launch_gemv_iq_full_k32(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, stream);
        } else if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 1, stream);
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 1, stream);
        }
    } else if (M <= 8) {
        // Original HEAD dispatch: Q4K fast warpsplit; every other kind
        // uses k_iq_warpsplit TN=1 (the former iq_hybrid_mma kinds
        // IQ2_S/Q2_0/Q2K take warpsplit here -- the hybrid kernel was
        // removed in the split, and iq_1wt/iq_4ws at M=5..8 regressed
        // decode). IS_FULL_K32 is retained for the M<=4 / M>=17 paths.
        if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 1, stream);
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 1, stream);
        }
    } else if (M <= 16) {
        // Original HEAD dispatch: only IS_SIMPLE_FULL on wide matrices
        // use iq_1wt_ldg_mma TN=2; narrow simple matrices and all
        // complex / non-full kinds use k_iq_warpsplit TN=2 (routing
        // narrow complex kinds to iq_4ws_full_mma regressed M=16).
        if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 2, stream);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                launch_iq_1wt_ldg_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 2, true, stream);
            } else {
                launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 2, stream);
            }
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 2, stream);
        }
    } else if (M <= 24) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 3, stream);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                launch_iq_1wt_ldg_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 3, true, stream);
            } else {
                launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 3, false, true, stream);
            }
        } else if constexpr (IS_FULL_K32) {
            launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 3, false, true, stream);
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 3, stream);
        }
    } else if (M <= 32) {
        if constexpr (KIND == IQ_KIND_Q4K) {
            launch_q4k_fast_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, 4, stream);
        } else if constexpr (IS_SIMPLE_FULL) {
            if (wide_mat) {
                launch_iq_1wt_ldg_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, true, stream);
            } else {
                launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, false, true, stream);
            }
        } else if constexpr (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) {
            if (wide_mat) {
                const int total_nt   = (m_pad + 7) >> 3;
                const int row_blocks = (n_tiles + 7) >> 3;
                const int m_blocks   = (total_nt + 3) >> 2;
                const int n_units    = row_blocks * m_blocks;
                const int n_ctas     = (n_units < 164) ? n_units : 164;
                if (n_ctas > 0) {
                    launch_iq_chunk_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, n_ctas, true, stream);
                }
            } else {
                launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, false, true, stream);
            }
        } else if constexpr (IS_FULL_K32) {
            launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, false, true, stream);
        } else {
            launch_k_iq_warpsplit(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, stream);
        }
    } else if (M <= 64) {
        if constexpr (IS_FULL_K32) {
            if (!wide_mat) {
                launch_iq_4ws_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, true, true, stream);
                return;
            }
            const int total_nt   = (m_pad + 7) >> 3;
            const int row_blocks = (n_tiles + 7) >> 3;
            const int m_blocks   = (total_nt + 7) >> 3;
            const int n_units    = row_blocks * m_blocks;
            const int n_ctas     = (n_units < 164) ? n_units : 164;
            if (n_ctas > 0) {
                launch_iq_chunk_full_mma(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 8, n_ctas, true, stream);
            }
            return;
        }
        const int total_nt   = (m_pad + 7) >> 3;
        const int row_blocks = (n_tiles + 7) >> 3;
        const int m_blocks   = (total_nt + 7) >> 3;
        const int n_units    = row_blocks * m_blocks;
        const int n_ctas     = (n_units < 164) ? n_units : 164;
        if (n_ctas > 0) {
            launch_k_iq_chunk(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 8, n_ctas, stream);
        }
    } else {
        const int total_nt   = (m_pad + 7) >> 3;
        const int row_blocks = (n_tiles + 7) >> 3;
        const int m_blocks   = (total_nt + 3) >> 2;
        const int n_units    = row_blocks * m_blocks;
        const int n_ctas     = (n_units < 164) ? n_units : 164;
        if (n_ctas > 0) {
            launch_k_iq_chunk(W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad, KIND, 4, n_ctas, stream);
        }
    }
}

extern "C" {

void glimmer_iq_matmul(
    const void* data,
    int rows, int cols, int kind,
    const void* xq, const float* sx32, const void* xsum16,
    void* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0 || rows <= 0 || cols <= 0) return;
    const uint8_t* W    = reinterpret_cast<const uint8_t*>(data);
    const uint2*   xq_u = reinterpret_cast<const uint2*>(xq);
    const short4*  xs_p = reinterpret_cast<const short4*>(xsum16);
    __half*        Y_h  = reinterpret_cast<__half*>(Y);

    switch (kind) {
        case IQ_KIND_Q8_0:    dispatch_iq_kind<IQ_KIND_Q8_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2_0:    dispatch_iq_kind<IQ_KIND_Q2_0>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q4K:     dispatch_iq_kind<IQ_KIND_Q4K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ4_XS:  dispatch_iq_kind<IQ_KIND_IQ4_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XXS: dispatch_iq_kind<IQ_KIND_IQ2_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_XXS: dispatch_iq_kind<IQ_KIND_IQ3_XXS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ3_S:   dispatch_iq_kind<IQ_KIND_IQ3_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_S:   dispatch_iq_kind<IQ_KIND_IQ1_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q2K:     dispatch_iq_kind<IQ_KIND_Q2K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_Q3K:     dispatch_iq_kind<IQ_KIND_Q3K>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_XS:  dispatch_iq_kind<IQ_KIND_IQ2_XS>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ2_S:   dispatch_iq_kind<IQ_KIND_IQ2_S>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        case IQ_KIND_IQ1_M:   dispatch_iq_kind<IQ_KIND_IQ1_M>(W, rows, cols, xq_u, sx32, xs_p, Y_h, y_stride, M, m_pad, stream); break;
        default: break;
    }
}

} // extern "C"
