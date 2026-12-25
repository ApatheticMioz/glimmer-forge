// glimmer_iq.cu - Profile 2 (2M Pool, ISTA-DASLab Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS)
// Standalone Mixed-IQ / K-Quant Tensor Core GEMM, Split-K GEMV, UVA BF16 Embd, and Fused IQ8 Activations.
//
// Copyright / conventions: matches glimmer_common.cuh & src/iq slab layouts.

#include "glimmer_common.cuh"
#include <stdint.h>
#include <stddef.h>
#include "iq/iq_tables.cuh"
#include "iq/iq_decode.cuh"
#include "iq/iq_quant.cuh"

// ============================================================================
// Tier 1: gemv_iq_kernel (M <= 4, 4-warp split-K, single 16-row tile per CTA)
// ============================================================================
template <int KIND>
__global__ void gemv_iq_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    const int tile = blockIdx.x;
    const int n_tiles = (rows + 15) >> 4;
    if (tile >= n_tiles) return;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int total_nt = (M == 1) ? 1 : ((m_pad + 7) >> 3);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int t0 = 2 * c;
    const int t1 = 2 * c + 1;

    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        for (int k32 = 0; k32 < 8; ++k32) {
            const IqDecodedK32<KIND> dec = decode_k32_codes<KIND>(slab, k32, lane, r, c);
            const int g32 = g * 8 + k32;

            uint2 xv = make_uint2(0u, 0u);
            if (M == 1) {
                if (r == 0) xv = xq_u2[static_cast<size_t>(g32) * 4 + c];
            } else {
                if (r < M) xv = xq_u2[(static_cast<size_t>(g32) * total_nt) * 32 + lane];
            }

            float sx0 = 0.0f, sx1 = 0.0f;
            short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
            if (t0 < M) {
                sx0 = sx32[static_cast<size_t>(g32) * m_pad + t0];
                xs0 = xsum16[static_cast<size_t>(g32) * m_pad + t0];
            }
            if (t1 < M) {
                sx1 = sx32[static_cast<size_t>(g32) * m_pad + t1];
                xs1 = xsum16[static_cast<size_t>(g32) * m_pad + t1];
            }

            mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1, acc0, acc1, acc2, acc3);
        }
    }

    __shared__ float s_red[4][16][4];
    if (c < 2) {
        if (t0 < M) {
            s_red[wid][r][t0]     = acc0;
            s_red[wid][r + 8][t0] = acc2;
        }
        if (t1 < M) {
            s_red[wid][r][t1]     = acc1;
            s_red[wid][r + 8][t1] = acc3;
        }
    }
    __syncthreads();

    if (tid < 16) {
        const int row = tile * 16 + tid;
        if (row < rows) {
            for (int t = 0; t < M; ++t) {
                const float sum = s_red[0][tid][t] + s_red[1][tid][t] + s_red[2][tid][t] + s_red[3][tid][t];
                Y[static_cast<size_t>(t) * y_stride + row] = __float2half(sum);
            }
        }
    }
}

// ============================================================================
// Tier 2: k_iq_warpsplit_kernel (M = 5..32, TN in {1, 2, 3, 4}, 4-warp split-K)
// ============================================================================
template <int KIND, int TN>
__global__ void k_iq_warpsplit_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    const int tile = blockIdx.x;
    const int n_tiles = (rows + 15) >> 4;
    if (tile >= n_tiles) return;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int r        = lane >> 2;
    const int c        = lane & 3;
    const int n_groups = cols >> 8;
    const int slab_b   = iq_slab_bytes(KIND);
    const int total_nt = (m_pad + 7) >> 3;

    float acc[TN][4];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int g = wid; g < n_groups; g += 4) {
        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
        for (int k32 = 0; k32 < 8; ++k32) {
            const IqDecodedK32<KIND> dec = decode_k32_codes<KIND>(slab, k32, lane, r, c);
            const int g32 = g * 8 + k32;

            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                const uint2 xv = xq_u2[(static_cast<size_t>(g32) * total_nt + nt) * 32 + lane];
                const int t0 = nt * 8 + 2 * c;
                const int t1 = t0 + 1;
                float sx0 = 0.0f, sx1 = 0.0f;
                short4 xs0 = make_short4(0, 0, 0, 0), xs1 = make_short4(0, 0, 0, 0);
                if (t0 < M) {
                    sx0 = sx32[static_cast<size_t>(g32) * m_pad + t0];
                    xs0 = xsum16[static_cast<size_t>(g32) * m_pad + t0];
                }
                if (t1 < M) {
                    sx1 = sx32[static_cast<size_t>(g32) * m_pad + t1];
                    xs1 = xsum16[static_cast<size_t>(g32) * m_pad + t1];
                }
                mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1,
                                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
    }

    __shared__ float s_red[4][16][TN * 8];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        const int t0 = nt * 8 + 2 * c;
        s_red[wid][r][t0]         = acc[nt][0];
        s_red[wid][r][t0 + 1]     = acc[nt][1];
        s_red[wid][r + 8][t0]     = acc[nt][2];
        s_red[wid][r + 8][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int n_cols_m = TN * 8;
    for (int idx = tid; idx < 16 * n_cols_m; idx += 128) {
        const int row_in_tile = idx / n_cols_m;
        const int tok         = idx % n_cols_m;
        const int row         = tile * 16 + row_in_tile;
        if (tok < M && row < rows) {
            const float sum = s_red[0][row_in_tile][tok] + s_red[1][row_in_tile][tok] +
                              s_red[2][row_in_tile][tok] + s_red[3][row_in_tile][tok];
            Y[static_cast<size_t>(tok) * y_stride + row] = __float2half(sum);
        }
    }
}

// ============================================================================
// Tier 3: k_iq_chunk_kernel (M >= 33, persistent 82-CTA SMEM double-buffered ring)
// ============================================================================
// CTA tile: 8 row-tiles (128 rows) x 4 token-chunks (32 tokens)
// 8 compute warps (RW=4, TW=2 -> MR=2 tiles, NT_W=2 chunks per warp) + 1 producer warp = 288 threads
// Static SMEM: NS=4 stages * (8192B xq + 1024B sx32 + 2048B xsum16) + 64B bars = 45,120 B (<= 48 KB)
template <int KIND>
__global__ void __launch_bounds__(288, 1) k_iq_chunk_kernel(
    const uint8_t* __restrict__ W,
    int rows, int cols,
    const uint2* __restrict__ xq_u2,
    const float* __restrict__ sx32,
    const short4* __restrict__ xsum16,
    __half* __restrict__ Y, int y_stride,
    int M, int m_pad
) {
    constexpr int NS = 4;
    constexpr int CTA_TILES = 8;
    constexpr int CTA_NT    = 4;

    struct StageSmem {
        uint2  xq[8][CTA_NT][32]; // 8192 B
        float  sx[8][32];         // 1024 B
        short4 xs[8][32];         // 2048 B
    };

    __shared__ StageSmem s_ring[NS];
    __shared__ uint64_t  s_bar_prod[NS];
    __shared__ uint64_t  s_bar_cons[NS];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int n_tiles    = (rows + 15) >> 4;
    const int n_groups   = cols >> 8;
    const int total_nt   = (m_pad + 7) >> 3;
    const int row_blocks = (n_tiles + CTA_TILES - 1) / CTA_TILES;
    const int m_blocks   = (total_nt + CTA_NT - 1) / CTA_NT;
    const int n_units    = row_blocks * m_blocks;
    const int slab_b     = iq_slab_bytes(KIND);

    // L2 stay-band ordering (~3.5 MB L2 budget per stay-band)
    const size_t rb_bytes = static_cast<size_t>(CTA_TILES) * n_groups * slab_b;
    const int fit_rb = static_cast<int>(3500000ULL / (rb_bytes > 0 ? rb_bytes : 1ULL));
    const int stay   = min(row_blocks, max(1, fit_rb));
    const int band_sz = stay * m_blocks;

    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
        const int band     = u / band_sz;
        const int rem      = u % band_sz;
        const int stay_cur = min(stay, row_blocks - band * stay);
        const int mb       = rem / stay_cur;
        const int rb       = band * stay + (rem % stay_cur);

        const int rb_tile_base = rb * CTA_TILES;
        const int mb_nt_base   = mb * CTA_NT;
        const int mb_tok_base  = mb_nt_base * 8;

        __syncthreads();
        if (tid < NS) {
            iq_bar_init(&s_bar_prod[tid], 32);
            iq_bar_init(&s_bar_cons[tid], 256);
        }
        __syncthreads();

        if (wid == 8) {
            // Producer warp: streams activations via cp.async.cg into NS=4 ring
            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                if (g >= NS) {
                    iq_bar_wait(&s_bar_cons[st], (cy - 1) & 1);
                }

                // 1) Copy xq: 8*4 = 32 rows of 256B = 512 uint4 -> 16 iterations of 32 threads
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    const int idx_u4 = it * 32 + lane; // 0..511
                    const int k32    = idx_u4 >> 6;     // 0..7 (64 u4 per k32)
                    const int rem64  = idx_u4 & 63;
                    const int nt     = rem64 >> 4;      // 0..3 (16 u4 per nt)
                    const int u4_in  = rem64 & 15;
                    const int g32    = g * 8 + k32;
                    const int g_nt   = mb_nt_base + nt;
                    const bool valid = (g_nt < total_nt);
                    const uint2* g_ptr = xq_u2 + (static_cast<size_t>(g32) * total_nt + (valid ? g_nt : 0)) * 32 + u4_in * 2;
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].xq[k32][nt][u4_in * 2]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 2) Copy sx32: 8 * 32 floats = 64 uint4 -> 2 iterations of 32 threads
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx_u4 = it * 32 + lane; // 0..63
                    const int k32    = idx_u4 >> 3;     // 0..7
                    const int t_off  = (idx_u4 & 7) * 4;
                    const int g32    = g * 8 + k32;
                    const int g_tok  = mb_tok_base + t_off;
                    const bool valid = (g_tok < m_pad);
                    const float* g_ptr = sx32 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].sx[k32][t_off]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                // 3) Copy xsum16: 8 * 32 short4 = 128 uint4 -> 4 iterations of 32 threads
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx_u4 = it * 32 + lane; // 0..127
                    const int k32    = idx_u4 >> 4;     // 0..7
                    const int t_off  = (idx_u4 & 15) * 2;
                    const int g32    = g * 8 + k32;
                    const int g_tok  = mb_tok_base + t_off;
                    const bool valid = (g_tok < m_pad);
                    const short4* g_ptr = xsum16 + static_cast<size_t>(g32) * m_pad + (valid ? g_tok : 0);
                    const uint32_t s_addr = iq_smem_addr(&s_ring[st].xs[k32][t_off]);
                    iq_cp16_pred(s_addr, g_ptr, valid);
                }

                iq_cp_async_bar_arrive(&s_bar_prod[st]);
            }
        } else {
            // 8 consumer warps (RW=4, TW=2 -> MR=2 tiles, NT_W=2 chunks)
            const int rw = wid >> 1; // 0..3
            const int tw = wid & 1;  // 0..1
            const int r  = lane >> 2;
            const int c  = lane & 3;
            const int tile0 = rb_tile_base + rw * 2;
            const int nt0   = tw * 2;
            const int tok_c_off = 2 * c;

            float acc[2][2][4];
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    acc[rr][nn][0] = 0.0f; acc[rr][nn][1] = 0.0f;
                    acc[rr][nn][2] = 0.0f; acc[rr][nn][3] = 0.0f;
                }
            }

            for (int g = 0; g < n_groups; ++g) {
                const int st = g % NS;
                const int cy = g / NS;
                iq_bar_wait(&s_bar_prod[st], cy & 1);

                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int tile = tile0 + rr;
                    if (tile < n_tiles) {
                        const uint8_t* slab = W + (static_cast<size_t>(tile) * n_groups + g) * slab_b;
                        for (int k32 = 0; k32 < 8; ++k32) {
                            const IqDecodedK32<KIND> dec = decode_k32_codes<KIND>(slab, k32, lane, r, c);
                            #pragma unroll
                            for (int nn = 0; nn < 2; ++nn) {
                                const int nt_smem = nt0 + nn;
                                const uint2 xv    = s_ring[st].xq[k32][nt_smem][lane];
                                const int t_smem  = nt_smem * 8 + tok_c_off;
                                const float sx0   = s_ring[st].sx[k32][t_smem];
                                const float sx1   = s_ring[st].sx[k32][t_smem + 1];
                                const short4 xs0  = s_ring[st].xs[k32][t_smem];
                                const short4 xs1  = s_ring[st].xs[k32][t_smem + 1];
                                mma_accum_k32<KIND>(dec, xv.x, xv.y, sx0, sx1, xs0, xs1,
                                                    acc[rr][nn][0], acc[rr][nn][1], acc[rr][nn][2], acc[rr][nn][3]);
                            }
                        }
                    }
                }

                iq_bar_arrive(&s_bar_cons[st]);
            }

            // Epilogue: register -> global Y (guarding rows & M)
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int tile = tile0 + rr;
                if (tile < n_tiles) {
                    const int row0 = tile * 16 + r;
                    const int row1 = row0 + 8;
                    #pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const int tok0 = mb_tok_base + (nt0 + nn) * 8 + tok_c_off;
                        const int tok1 = tok0 + 1;
                        if (tok0 < M) {
                            if (row0 < rows) Y[static_cast<size_t>(tok0) * y_stride + row0] = __float2half(acc[rr][nn][0]);
                            if (row1 < rows) Y[static_cast<size_t>(tok0) * y_stride + row1] = __float2half(acc[rr][nn][2]);
                        }
                        if (tok1 < M) {
                            if (row0 < rows) Y[static_cast<size_t>(tok1) * y_stride + row0] = __float2half(acc[rr][nn][1]);
                            if (row1 < rows) Y[static_cast<size_t>(tok1) * y_stride + row1] = __float2half(acc[rr][nn][3]);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Typed Dispatch Helpers
// ============================================================================
template <int KIND>
static void dispatch_iq_kind(
    const uint8_t* W, int rows, int cols,
    const uint2* xq_u2, const float* sx32, const short4* xsum16,
    __half* Y, int y_stride, int M, int m_pad, cudaStream_t stream
) {
    const int n_tiles = (rows + 15) >> 4;
    if (M <= 4) {
        gemv_iq_kernel<KIND><<<n_tiles, 128, 0, stream>>>(
            W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
    } else if (M <= 8) {
        k_iq_warpsplit_kernel<KIND, 1><<<n_tiles, 128, 0, stream>>>(
            W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
    } else if (M <= 16) {
        k_iq_warpsplit_kernel<KIND, 2><<<n_tiles, 128, 0, stream>>>(
            W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
    } else if (M <= 24) {
        k_iq_warpsplit_kernel<KIND, 3><<<n_tiles, 128, 0, stream>>>(
            W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
    } else if (M <= 32) {
        k_iq_warpsplit_kernel<KIND, 4><<<n_tiles, 128, 0, stream>>>(
            W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
    } else {
        const int total_nt   = (m_pad + 7) >> 3;
        const int row_blocks = (n_tiles + 7) >> 3;
        const int m_blocks   = (total_nt + 3) >> 2;
        const int n_units    = row_blocks * m_blocks;
        const int n_ctas     = (n_units < 82) ? n_units : 82;
        if (n_ctas > 0) {
            k_iq_chunk_kernel<KIND><<<n_ctas, 288, 0, stream>>>(
                W, rows, cols, xq_u2, sx32, xsum16, Y, y_stride, M, m_pad);
        }
    }
}

// ============================================================================
// Extern "C" Entry Points
// ============================================================================
extern "C" {

void glimmer_iq_embd_rmsnorm(
    const void* bf16_embd_uva,
    const int32_t* tokens,
    const void* vis_embds,
    const float* layer0_attn_norm,
    void* residual_out,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, float eps, cudaStream_t stream
) {
    if (M <= 0) return;
    embd_lookup_bf16_host_rmsnorm_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(bf16_embd_uva),
        tokens,
        reinterpret_cast<const __half*>(vis_embds),
        layer0_attn_norm,
        reinterpret_cast<__half*>(residual_out),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad, eps
    );
}

void glimmer_iq_post_norm_add(
    const void* delta,
    const float* post_w,
    const float* next_pre_w,
    void* residual,
    void* tap_dst,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, float post_eps, float pre_eps, int tap_t0, cudaStream_t stream
) {
    if (M <= 0) return;
    post_norm_add_rmsnorm_to_iq8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(delta),
        post_w,
        next_pre_w,
        reinterpret_cast<__half*>(residual),
        reinterpret_cast<__half*>(tap_dst),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad, post_eps, pre_eps, tap_t0
    );
}

void glimmer_iq_attn_gate(
    const void* attn_out,
    const void* qkvg,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    attn_gate_to_iq8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(attn_out),
        reinterpret_cast<const __half*>(qkvg),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad
    );
}

void glimmer_iq_swiglu(
    const void* gu,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    swiglu_to_iq8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(gu),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, m_pad
    );
}

void glimmer_iq_rmsnorm_only(
    const void* x,
    const float* weight,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int cols, int m_pad, float eps, cudaStream_t stream
) {
    if (M <= 0) return;
    const size_t smem = static_cast<size_t>(cols) * sizeof(float);
    rmsnorm_to_iq8_kernel<<<M, 256, smem, stream>>>(
        reinterpret_cast<const __half*>(x),
        weight,
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, cols, m_pad, eps
    );
}

void glimmer_iq_quant_half(
    const void* x,
    void* xq,
    float* sx32,
    void* xsum16,
    int M, int cols, int m_pad, cudaStream_t stream
) {
    if (M <= 0) return;
    quant_half_to_iq8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, cols, m_pad
    );
}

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
