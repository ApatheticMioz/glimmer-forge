#include "dflash/draft_screen.cuh"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
static inline bool ds_check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "draft_screen CUDA error in %s: %s (%d)\n", what, cudaGetErrorString(err), (int)err);
        return false;
    }
    return true;
}

static inline bool ds_check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "draft_screen cuBLAS error in %s: status=%d\n", what, (int)st);
        return false;
    }
    return true;
}

// ============================================================================
// 1. Dequantization of W_out chunk [rc, 6656] -> FP16 row-major
//    w_kind: 0 = WeightMat::Qe, 1 = WeightMat::Legacy, 2 + BlockKind = MixedIq
// ============================================================================

__global__ void ds_dequant_qe_chunk_kernel(
    const uint32_t* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    half* __restrict__ out,
    int tile0, int n_tiles_c
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tiles_c * DS_EMBD_GRP * 512;
    if (idx >= total) return;
    const int t_local = idx / (DS_EMBD_GRP * 512);
    const int rem1    = idx - t_local * (DS_EMBD_GRP * 512);
    const int g       = rem1 >> 9;
    const int off_u32 = rem1 & 511;
    const int u4_idx  = off_u32 >> 7;
    const int rem2    = off_u32 & 127;
    const int lane    = rem2 >> 2;
    const int w_in_u4 = rem2 & 3;
    const int r       = lane >> 2;
    const int c       = lane & 3;
    const int tile    = tile0 + t_local;
    const int hc      = (u4_idx << 2) | w_in_u4;
    const int col0    = (g << 8) + (hc << 4) + (c << 2);
    const uint32_t wv = W[((size_t)tile * DS_EMBD_GRP + g) * 512 + off_u32];
    const uint2 osv   = OS[((size_t)tile * DS_EMBD_GRP + g) * 8 + r];
    const float2 os0  = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
    const float2 os1  = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
    const float g0    = GRID[tile * 16 + r];
    const float g1    = GRID[tile * 16 + r + 8];
    const float s0    = os0.y * g0;
    const float o0    = os0.x;
    const float s1    = os1.y * 16.0f * g1;
    const float o1    = (os1.x - 128.0f) * 0.0625f;
    float lo[4], hi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (wv >> (j * 8)) & 0xFFu;
        lo[j] = ((float)(b & 0x0Fu) + o0) * s0;
        hi[j] = ((float)(((b >> 4) & 0x0Fu) ^ 8u) + o1) * s1;
    }
    store_half4(out + (size_t)(t_local * 16 + r) * GL_N_EMBD + col0, lo[0], lo[1], lo[2], lo[3]);
    store_half4(out + (size_t)(t_local * 16 + r + 8) * GL_N_EMBD + col0, hi[0], hi[1], hi[2], hi[3]);
}

__global__ void ds_dequant_legacy_chunk_kernel(
    const uint32_t* __restrict__ W,
    const half* __restrict__ S,
    const half* __restrict__ Z,
    half* __restrict__ out,
    int tile0, int n_tiles_c
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tiles_c * DS_EMBD_GRP * 512;
    if (idx >= total) return;
    const int t_local = idx / (DS_EMBD_GRP * 512);
    const int rem1    = idx - t_local * (DS_EMBD_GRP * 512);
    const int g       = rem1 >> 9;
    const int off_u32 = rem1 & 511;
    const int u4_idx  = off_u32 >> 7;
    const int rem2    = off_u32 & 127;
    const int lane    = rem2 >> 2;
    const int w_in_u4 = rem2 & 3;
    const int r       = lane >> 2;
    const int c       = lane & 3;
    const int tile    = tile0 + t_local;
    const int hc      = (u4_idx << 2) | w_in_u4;
    const int col0    = (g << 8) + (hc << 4) + (c << 2);
    const uint32_t wv = W[((size_t)tile * DS_EMBD_GRP + g) * 512 + off_u32];
    const float s0 = 16.0f * __half2float(S[((size_t)tile * DS_EMBD_GRP + g) * 16 + r * 2]);
    const float s1 = 16.0f * __half2float(S[((size_t)tile * DS_EMBD_GRP + g) * 16 + r * 2 + 1]);
    const float z0 = __half2float(Z[ds_legacy_z_idx(tile, g, r, 0)]);
    const float z1 = __half2float(Z[ds_legacy_z_idx(tile, g, r, 1)]);
    const float m0 = z0 + 8.0f * s0;
    const float m1 = z1 + 8.0f * s1;
    float lo[4], hi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (wv >> (j * 8)) & 0xFFu;
        lo[j] = s0 * (float)((b & 0x0Fu) ^ 8u) - m0;
        hi[j] = s1 * (float)(((b >> 4) & 0x0Fu) ^ 8u) - m1;
    }
    store_half4(out + (size_t)(t_local * 16 + r) * GL_N_EMBD + col0, lo[0], lo[1], lo[2], lo[3]);
    store_half4(out + (size_t)(t_local * 16 + r + 8) * GL_N_EMBD + col0, hi[0], hi[1], hi[2], hi[3]);
}

template <int KIND>
__device__ __forceinline__ void ds_iq_unpack4_store(
    const IqDecodedK32<KIND>& dec, int k32, int col_base, int r, int c,
    half* row_lo, half* row_hi
) {
    constexpr bool SPLIT = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                            KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                            KIND == IQ_KIND_IQ1_M);
    const float sr0 = dec.s0_r,  sh0 = dec.s0_hi;
    const float sr1 = SPLIT ? dec.s1_r  : dec.s0_r;
    const float sh1 = SPLIT ? dec.s1_hi : dec.s0_hi;
    const float mr0 = dec.m0_r,  mh0 = dec.m0_hi;
    const float mr1 = (KIND == IQ_KIND_Q2K) ? dec.m1_r  : dec.m0_r;
    const float mh1 = (KIND == IQ_KIND_Q2K) ? dec.m1_hi : dec.m0_hi;
    const float dr0 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? dec.dlt1_r  : dec.dlt0_r)  : dec.m0_r;
    const float dh0 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? dec.dlt1_hi : dec.dlt0_hi) : dec.m0_hi;
    const float dr1 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? dec.dlt3_r  : dec.dlt2_r)  : dec.m0_r;
    const float dh1 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? dec.dlt3_hi : dec.dlt2_hi) : dec.m0_hi;
    const int k0 = col_base + k32 * 32 + c * 4;
    const int k1 = k0 + 16;
    float v0[4], v1[4], v2[4], v3[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[j] = ds_iq_elem_val<KIND>(dec.a0, j, sr0, mr0, dr0);
        v1[j] = ds_iq_elem_val<KIND>(dec.a1, j, sh0, mh0, dh0);
        v2[j] = ds_iq_elem_val<KIND>(dec.a2, j, sr1, mr1, dr1);
        v3[j] = ds_iq_elem_val<KIND>(dec.a3, j, sh1, mh1, dh1);
    }
    store_half4(row_lo + k0, v0[0], v0[1], v0[2], v0[3]);
    store_half4(row_hi + k0, v1[0], v1[1], v1[2], v1[3]);
    store_half4(row_lo + k1, v2[0], v2[1], v2[2], v2[3]);
    store_half4(row_hi + k1, v3[0], v3[1], v3[2], v3[3]);
}

template <int KIND>
__global__ void ds_dequant_iq_chunk_kernel(
    const uint8_t* __restrict__ data, half* __restrict__ out,
    int tile0, int n_tiles_c
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_lanes = n_tiles_c * DS_EMBD_GRP * 8 * 32;
    if (tid >= total_lanes) return;
    const int lane    = tid & 31;
    const int rem0    = tid >> 5;
    const int k32     = rem0 & 7;
    const int rem1    = rem0 >> 3;
    const int g       = rem1 % DS_EMBD_GRP;
    const int t_local = rem1 / DS_EMBD_GRP;
    const int r       = lane >> 2;
    const int c       = lane & 3;
    const int tile    = tile0 + t_local;
    const int slab_b  = iq_slab_bytes(KIND);
    const uint8_t* slab = data + ((size_t)tile * DS_EMBD_GRP + g) * slab_b;
    const auto dec = decode_k32_codes<KIND, false>(slab, k32, lane, r, c, nullptr);
    half* row_lo = out + (size_t)(t_local * 16 + r) * GL_N_EMBD;
    half* row_hi = out + (size_t)(t_local * 16 + r + 8) * GL_N_EMBD;
    ds_iq_unpack4_store<KIND>(dec, k32, g * 256, r, c, row_lo, row_hi);
}

static void launch_dequant_chunk(
    int w_kind, const void* w0, const void* w1, const void* w2,
    half* out, int tile0, int n_tiles_c, cudaStream_t stream
) {
    if (w_kind == 0) {
        const int total = n_tiles_c * DS_EMBD_GRP * 512;
        ds_dequant_qe_chunk_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            (const uint32_t*)w0, (const uint2*)w1, (const float*)w2, out, tile0, n_tiles_c);
    } else if (w_kind == 1) {
        const int total = n_tiles_c * DS_EMBD_GRP * 512;
        ds_dequant_legacy_chunk_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            (const uint32_t*)w0, (const half*)w1, (const half*)w2, out, tile0, n_tiles_c);
    } else {
        const int iq_kind = w_kind - 2;
        const int total = n_tiles_c * DS_EMBD_GRP * 256;
        const int grid = (total + 255) / 256;
        const uint8_t* p = (const uint8_t*)w0;
        switch (iq_kind) {
            case IQ_KIND_Q8_0:    ds_dequant_iq_chunk_kernel<IQ_KIND_Q8_0><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_Q2_0:    ds_dequant_iq_chunk_kernel<IQ_KIND_Q2_0><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_Q4K:     ds_dequant_iq_chunk_kernel<IQ_KIND_Q4K><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ4_XS:  ds_dequant_iq_chunk_kernel<IQ_KIND_IQ4_XS><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ2_XXS: ds_dequant_iq_chunk_kernel<IQ_KIND_IQ2_XXS><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ3_XXS: ds_dequant_iq_chunk_kernel<IQ_KIND_IQ3_XXS><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ3_S:   ds_dequant_iq_chunk_kernel<IQ_KIND_IQ3_S><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ1_S:   ds_dequant_iq_chunk_kernel<IQ_KIND_IQ1_S><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_Q2K:     ds_dequant_iq_chunk_kernel<IQ_KIND_Q2K><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_Q3K:     ds_dequant_iq_chunk_kernel<IQ_KIND_Q3K><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ2_XS:  ds_dequant_iq_chunk_kernel<IQ_KIND_IQ2_XS><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ2_S:   ds_dequant_iq_chunk_kernel<IQ_KIND_IQ2_S><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            case IQ_KIND_IQ1_M:   ds_dequant_iq_chunk_kernel<IQ_KIND_IQ1_M><<<grid, 256, 0, stream>>>(p, out, tile0, n_tiles_c); break;
            default: break;
        }
    }
}

// ============================================================================
// 2. Startup Init Helpers: Rademacher, CholeskyQR2, FP32->FP16, QE Pack
// ============================================================================
__global__ void ds_init_rademacher_kernel(float* __restrict__ Q, size_t n, float scale) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t z = (uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    Q[idx] = (z & 1ULL) ? scale : -scale;
}

__global__ void __launch_bounds__(512)
ds_cholesky_kernel(float* __restrict__ C, int R) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_col[DS_RANK];
    __shared__ float s_eps;

    float local_max = 0.0f;
    for (int i = tid; i < R; i += 512) {
        local_max = fmaxf(local_max, fabsf(C[(size_t)i * R + i]));
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_col[warp] = local_max;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 16) ? s_col[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) s_eps = fmaxf(m * 1e-6f, 1e-12f);
    }
    __syncthreads();
    const float eps = s_eps;
    for (int i = tid; i < R; i += 512) C[(size_t)i * R + i] += eps;
    __syncthreads();

    for (int k = 0; k < R; ++k) {
        float* col_k = C + (size_t)k * R;
        float dk = col_k[k];
        if (!(dk > 0.0f)) dk = eps;
        const float inv_d = rsqrtf(dk);
        if (tid == 0) col_k[k] = sqrtf(dk);
        for (int i = k + 1 + tid; i < R; i += 512) {
            const float v = col_k[i] * inv_d;
            col_k[i] = v;
            s_col[i] = v;
        }
        __syncthreads();
        for (int j = k + 1 + warp; j < R; j += 16) {
            const float cj = s_col[j];
            float* col_j = C + (size_t)j * R;
            for (int i = j + lane; i < R; i += 32) {
                col_j[i] = fmaf(-s_col[i], cj, col_j[i]);
            }
        }
        __syncthreads();
    }
}

__global__ void ds_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

__global__ void __launch_bounds__(256)
ds_pack_proj_to_qe_kernel(
    const half* __restrict__ proj, uint8_t* __restrict__ W, uint16_t* __restrict__ OS,
    float* __restrict__ GRID, int tile0, int n_tiles_c
) {
    const int t_local = blockIdx.x;
    if (t_local >= n_tiles_c) return;
    const int tile = tile0 + t_local;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint8_t s_q[16][DS_N_GROUPS][256];
    __shared__ float   s_s[16][DS_N_GROUPS];
    __shared__ float   s_m[16][DS_N_GROUPS];
    __shared__ float   s_grid[16];

    for (int r = warp; r < 16; r += 8) {
        const half* row = proj + (size_t)(t_local * 16 + r) * DS_RANK;
        float top_row = 0.0f;
        for (int g = 0; g < DS_N_GROUPS; ++g) {
            float v[8];
            float mn = 1e30f, mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float f = __half2float(row[g * 256 + lane * 8 + j]);
                v[j] = f;
                mn = fminf(mn, f);
                mx = fmaxf(mx, f);
            }
            const float gmin = -warp_reduce_max(-mn);
            const float gmax = warp_reduce_max(mx);
            const float s = (gmax > gmin) ? ((gmax - gmin) * (1.0f / 15.0f)) : 0.0f;
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
            const float m = (s > 0.0f) ? (-gmin) : 0.0f;
            const float o = (s > 0.0f) ? (-m / s) : 0.0f;
            float sum_abs = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qi = (s > 0.0f) ? __float2int_rn((v[j] - gmin) * inv_s) : 0;
                qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
                s_q[r][g][lane * 8 + j] = (uint8_t)qi;
                sum_abs += fabsf((float)qi + o);
            }
            sum_abs = warp_reduce_sum(sum_abs);
            if (lane == 0) {
                s_s[r][g] = s;
                s_m[r][g] = m;
                if (s > 0.0f) {
                    const float gt = fmaxf(127.0f * s * sum_abs, 127.0f * s);
                    if (gt > top_row) top_row = gt;
                }
            }
        }
        if (lane == 0) {
            float gv = 1.0f;
            if (top_row > 0.0f) {
                const int exp = (int)ceilf(log2f(top_row * 1.0001f)) - 22;
                gv = ldexpf(1.0f, exp);
            }
            s_grid[r] = gv;
            GRID[tile * 16 + r] = gv;
        }
    }
    __syncthreads();

    for (int g = 0; g < DS_N_GROUPS; ++g) {
        if (tid < 8) {
            const int r8 = tid;
            const float sl = s_s[r8][g], ml = s_m[r8][g];
            const float sh = s_s[r8 + 8][g], mh = s_m[r8 + 8][g];
            const float ol_f = (sl > 0.0f) ? (-ml / sl) : 0.0f;
            const float sl_f = (sl > 0.0f) ? (sl / s_grid[r8]) : 0.0f;
            const float oh_f = (sh > 0.0f) ? (16.0f * (-mh / sh) + 128.0f) : 0.0f;
            const float sh_f = (sh > 0.0f) ? ((sh * 0.0625f) / s_grid[r8 + 8]) : 0.0f;
            uint16_t* od = OS + ((size_t)tile * DS_N_GROUPS + g) * 32 + r8 * 4;
            od[0] = __half_as_ushort(__float2half(ol_f));
            od[1] = __half_as_ushort(__float2half(sl_f));
            od[2] = __half_as_ushort(__float2half(oh_f));
            od[3] = __half_as_ushort(__float2half(sh_f));
        }
        uint8_t* wd = W + ((size_t)tile * DS_N_GROUPS + g) * 2048;
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int l = idx >> 4;
            const int hc = idx & 15;
            const int r = l >> 2;
            const int c = l & 3;
            const int k0 = hc * 16 + c * 4;
            const int w_off = (hc >> 2) * 512 + l * 16 + (hc & 3) * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t lo = s_q[r][g][k0 + j] & 0x0Fu;
                const uint8_t hi = (s_q[r + 8][g][k0 + j] ^ 8u) & 0x0Fu;
                wd[w_off + j] = (uint8_t)((hi << 4) | lo);
            }
        }
    }
}

static bool cholesky_qr(cublasHandle_t h, float* Q, float* C, int D, int R, int passes, cudaStream_t stream) {
    const float alpha = 1.0f, beta = 0.0f;
    for (int pass = 0; pass < passes; ++pass) {
        if (!ds_check_cublas(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, R, R, D, &alpha, Q, D, Q, D, &beta, C, R), "cholesky_qr sgemm")) return false;
        ds_cholesky_kernel<<<1, 512, 0, stream>>>(C, R);
        if (!ds_check_cuda(cudaGetLastError(), "ds_cholesky_kernel")) return false;
        if (!ds_check_cublas(cublasStrsm(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, D, R, &alpha, C, R, Q, D), "cholesky_qr strsm")) return false;
    }
    return true;
}

extern "C" int glimmer_dflash_screen_init(
    int w_kind, const void* w0, const void* w1, const void* w2,
    void* basis_f16, void* w_screen_w, void* w_screen_os, void* w_screen_grid,
    cudaStream_t stream
) {
    constexpr int V = GL_N_VOCAB;
    constexpr int D = GL_N_EMBD;
    constexpr int R = DS_RANK;
    float *G = nullptr, *Q = nullptr, *Z = nullptr, *C = nullptr;
    half *W_chunk = nullptr, *proj_f16 = nullptr;
    cublasHandle_t handle = nullptr;
    int rc = -1;

    do {
        if (!ds_check_cublas(cublasCreate(&handle), "cublasCreate")) break;
        if (!ds_check_cublas(cublasSetStream(handle, stream), "cublasSetStream")) break;
        if (!ds_check_cuda(cudaMalloc(&G, (size_t)D * D * sizeof(float)), "malloc G")) break;
        if (!ds_check_cuda(cudaMalloc(&W_chunk, (size_t)DS_CHUNK * D * sizeof(half)), "malloc W_chunk")) break;
        if (!ds_check_cuda(cudaMalloc(&Q, (size_t)D * R * sizeof(float)), "malloc Q")) break;
        if (!ds_check_cuda(cudaMalloc(&Z, (size_t)D * R * sizeof(float)), "malloc Z")) break;
        if (!ds_check_cuda(cudaMalloc(&C, (size_t)R * R * sizeof(float)), "malloc C")) break;
        if (!ds_check_cuda(cudaMalloc(&proj_f16, (size_t)DS_CHUNK * R * sizeof(half)), "malloc proj_f16")) break;
        if (!ds_check_cuda(cudaMemsetAsync(G, 0, (size_t)D * D * sizeof(float), stream), "zero G")) break;

        const float alpha = 1.0f, beta1 = 1.0f, beta0 = 0.0f;
        for (int r0 = 0; r0 < V; r0 += DS_CHUNK) {
            const int rc_rows = (r0 + DS_CHUNK <= V) ? DS_CHUNK : (V - r0);
            launch_dequant_chunk(w_kind, w0, w1, w2, W_chunk, r0 / 16, rc_rows / 16, stream);
            if (!ds_check_cublas(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_T, D, D, rc_rows,
                &alpha, W_chunk, CUDA_R_16F, D, W_chunk, CUDA_R_16F, D,
                &beta1, G, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "G += W^T W")) goto cleanup;
        }

        {
            const size_t nq = (size_t)D * R;
            ds_init_rademacher_kernel<<<(nq + 255) / 256, 256, 0, stream>>>(Q, nq, 1.0f / sqrtf((float)D));
            if (!cholesky_qr(handle, Q, C, D, R, 1, stream)) break;
            for (int it = 0; it < 3; ++it) {
                if (!ds_check_cublas(cublasGemmEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, D, R, D,
                    &alpha, G, CUDA_R_32F, D, Q, CUDA_R_32F, D,
                    &beta0, Z, CUDA_R_32F, D, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "Z = G Q")) goto cleanup;
                std::swap(Q, Z);
                if (!cholesky_qr(handle, Q, C, D, R, (it == 2) ? 2 : 1, stream)) goto cleanup;
            }
            ds_f32_to_f16_kernel<<<(nq + 255) / 256, 256, 0, stream>>>(Q, (half*)basis_f16, nq);
        }

        for (int r0 = 0; r0 < V; r0 += DS_CHUNK) {
            const int rc_rows = (r0 + DS_CHUNK <= V) ? DS_CHUNK : (V - r0);
            launch_dequant_chunk(w_kind, w0, w1, w2, W_chunk, r0 / 16, rc_rows / 16, stream);
            if (!ds_check_cublas(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, R, rc_rows, D,
                &alpha, basis_f16, CUDA_R_16F, D, W_chunk, CUDA_R_16F, D,
                &beta0, proj_f16, CUDA_R_16F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "proj = W B^T")) goto cleanup;
            ds_pack_proj_to_qe_kernel<<<rc_rows / 16, 256, 0, stream>>>(
                proj_f16, (uint8_t*)w_screen_w, (uint16_t*)w_screen_os, (float*)w_screen_grid, r0 / 16, rc_rows / 16);
        }
        if (!ds_check_cuda(cudaStreamSynchronize(stream), "sync init")) break;
        rc = 0;
    } while (0);

cleanup:
    if (G) cudaFree(G);
    if (W_chunk) cudaFree(W_chunk);
    if (Q) cudaFree(Q);
    if (Z) cudaFree(Z);
    if (C) cudaFree(C);
    if (proj_f16) cudaFree(proj_f16);
    if (handle) cublasDestroy(handle);
    return rc;
}
