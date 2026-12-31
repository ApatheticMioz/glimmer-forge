#include "glimmer_common.cuh"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

// LoRA epilogue kernels, with their extern "C" entry points
// (moved verbatim from cuda/glimmer_kernels.cu).

// ============================================================================
// 10. Runtime LoRA Epilogue Kernels (F16 low-rank y += scale * B(Ax), graph-safe)
// ============================================================================
__global__ void lora_rmsnorm_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int M, int cols, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)t * cols;
    half* dst = out + (size_t)t * cols;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < cols; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid * 2; i < cols; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

__global__ void lora_attn_gate_f16_kernel(
    const half* __restrict__ attn_out,
    const half* __restrict__ qkvg,
    half* __restrict__ out,
    int M
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* a_src = attn_out + (size_t)t * GL_Q_DIM;
    const half* g_src = qkvg + (size_t)t * GL_QKVG_DIM + 4608;
    half* dst = out + (size_t)t * GL_Q_DIM;

    for (int i = tid * 2; i < GL_Q_DIM; i += 512) {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(a_src + i));
        float2 g = __half22float2(*reinterpret_cast<const half2*>(g_src + i));
        float s0 = 1.0f / (1.0f + __expf(-g.x));
        float s1 = 1.0f / (1.0f + __expf(-g.y));
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(a.x * s0, a.y * s1);
    }
}

__global__ void lora_swiglu_f16_kernel(
    const half* __restrict__ gu,
    half* __restrict__ out,
    int M, int n_ff
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* g_src = gu + (size_t)t * (2 * n_ff);
    const half* u_src = g_src + n_ff;
    half* dst = out + (size_t)t * n_ff;

    for (int i = tid * 2; i < n_ff; i += 512) {
        float2 g = __half22float2(*reinterpret_cast<const half2*>(g_src + i));
        float2 u = __half22float2(*reinterpret_cast<const half2*>(u_src + i));
        float v0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
        float v1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v0, v1);
    }
}

// ============================================================================
// Stacked-group LoRA (Slice 2.2a).
//   Tensor-core regime (M >= 16 and a multiple of 16, all dims multiples
//   of 8 — see LoraGroup::use_tensor_core): one cuBLAS GEMM over the
//   stacked A (H_f16) plus one cuBLAS GEMM per slice (Y += B^T H),
//   FP32 accumulation (CUBLAS_COMPUTE_32F), graph-safe on the caller's stream.
//   All other M (including M = 72): vectorized tiled kernels into FP32 H:
//     lora_a_proj_tiled_kernel  - 4 ranks per CTA (uint4 loads), X is loaded
//       once per rank tile and reused across its 4 ranks (4x fewer X reads
//       than one rank per CTA). The uint4 path requires K % 8 == 0 and
//       16-byte-aligned A/X bases; otherwise the exact scalar __half2float
//       path is taken (same FP32 fmaf accumulation).
//     lora_b_add_tiled_kernel   - TM = min(M, 4) tokens per CTA, half2 loads
//       of B and half2 Y pair writes, reading h_f32 + rank_offset with stride
//       total_rank and accumulating into Y + out_offset in FP32 before the
//       F16 store. The half2 B path requires rank % 2 == 0 (an odd rank puts
//       the n0+1 row at an odd element index, i.e. 2-byte-aligned); the
//       half2 Y path requires even y_stride and out_offset. Otherwise the
//       exact scalar __half2float path is taken, in the same fmaf order.
// The cuBLAS handle is created eagerly by glimmer_lora_init() at load time;
// the GEMM entry points below never create it lazily (never in capture).
// ============================================================================
__device__ __forceinline__ void unpack_uint4(const uint4 v, float f[8]) {
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    float2 c = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    float2 d = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

// H[M, total_rank] (FP32) = X[M, K] @ A_stacked[total_rank, K]^T.
// CTA = 4 ranks x 4 tokens, 256 threads; K is strided by 256 chunks.
__global__ void lora_a_proj_tiled_kernel(
    const half* __restrict__ A, // [total_rank, K]
    const half* __restrict__ X, // [M, K]
    float* __restrict__ H,      // [M, total_rank]
    int M, int total_rank, int K
) {
    const int r0 = blockIdx.x * 4;
    const int t0 = blockIdx.y * 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) acc[r][tm] = 0.0f;

    const bool x_vec = (K % 8 == 0) &&
        (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(X)) & 15u) == 0);
    if (x_vec) {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            float xv[4][8];
            bool xok[4];
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int t = t0 + tm;
                xok[tm] = (t < M);
                if (xok[tm]) {
                    unpack_uint4(*reinterpret_cast<const uint4*>(X + (size_t)t * K + k),
                                 xv[tm]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rr = r0 + r;
                if (rr >= total_rank) continue;
                float av[8];
                unpack_uint4(*reinterpret_cast<const uint4*>(A + (size_t)rr * K + k), av);
                #pragma unroll
                for (int tm = 0; tm < 4; ++tm) {
                    if (xok[tm]) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[r][tm] = fmaf(av[j], xv[tm][j], acc[r][tm]);
                        }
                    }
                }
            }
        }
    } else {
        // Non-multiple-of-8 K: scalar fallback, still 4 ranks x 4 tokens/CTA.
        for (int k = tid; k < K; k += 256) {
            float av[4];
            bool rok[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rr = r0 + r;
                rok[r] = (rr < total_rank);
                if (rok[r]) av[r] = __half2float(A[(size_t)rr * K + k]);
            }
            #pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int t = t0 + tm;
                if (t < M) {
                    const float x = __half2float(X[(size_t)t * K + k]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (rok[r]) acc[r][tm] = fmaf(av[r], x, acc[r][tm]);
                    }
                }
            }
        }
    }

    __shared__ float s_sum[4][4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const float w = warp_reduce_sum(acc[r][tm]);
            if ((tid & 31) == 0) s_sum[r][tm][warp] = w;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int r = tid >> 2;
        const int tm = tid & 3;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += s_sum[r][tm][w];
        if (r0 + r < total_rank && t0 + tm < M) {
            // Round through F16 exactly as the M>=16 tensor-core regime
            // stores H_f16, so M<16 (this kernel) and M>=16 agree
            // bit-for-bit on the intermediate H precision.
            H[(size_t)(t0 + tm) * total_rank + (r0 + r)] = __half2float(__float2half(v));
        }
    }
}

// Y[M, y_stride] += eff_scale * H[M, total_rank] @ B[out_dim, rank]^T, where
// this slice reads H at column rank_offset. CTA = 256 output columns
// (128 threads x half2) x TM tokens.
template <int TM>
__global__ void lora_b_add_tiled_kernel(
    const half* __restrict__ B, // [out_dim, rank]
    const float* __restrict__ H, // [M, total_rank]
    half* __restrict__ Y,       // [M, y_stride]
    int M, int out_dim, int rank, int rank_offset, int total_rank,
    int y_stride, int out_offset, float eff_scale
) {
    const int n0 = blockIdx.x * 256 + threadIdx.x * 2;
    const int t0 = blockIdx.y * TM;
    if (n0 >= out_dim) return;
    const bool has_pair = (n0 + 1 < out_dim);

    // half2 loads of B require an even element index: n0 is even, but the
    // n0+1 row is at (n0+1)*rank + r, whose parity follows rank. The half2
    // Y pair write requires t*y_stride + out_offset + n0 even for every t,
    // i.e. even y_stride and out_offset. Both fall back to scalar
    // __half2float loads/stores with the same FP32 fmaf order below.
    const bool b_vec = (rank % 2 == 0) && ((reinterpret_cast<uintptr_t>(B) & 3u) == 0);
    const bool y_vec = (y_stride % 2 == 0) && (out_offset % 2 == 0) &&
        ((reinterpret_cast<uintptr_t>(Y) & 3u) == 0);

    #pragma unroll 1
    for (int tm = 0; tm < TM; ++tm) {
        const int t = t0 + tm;
        if (t >= M) return;
        float dot[2] = {0.0f, 0.0f};
        int r = 0;
        for (; r + 1 < rank; r += 2) {
            const float* hrow = H + (size_t)t * total_rank + rank_offset;
            if (b_vec) {
                float2 b0 = __half22float2(*reinterpret_cast<const half2*>(B + (size_t)n0 * rank + r));
                dot[0] = fmaf(b0.x, hrow[r], fmaf(b0.y, hrow[r + 1], dot[0]));
                if (has_pair) {
                    float2 b1 = __half22float2(*reinterpret_cast<const half2*>(B + (size_t)(n0 + 1) * rank + r));
                    dot[1] = fmaf(b1.x, hrow[r], fmaf(b1.y, hrow[r + 1], dot[1]));
                }
            } else {
                // Same fmaf order as the half2 path: r+1 term folded first.
                dot[0] = fmaf(__half2float(B[(size_t)n0 * rank + r + 1]), hrow[r + 1], dot[0]);
                dot[0] = fmaf(__half2float(B[(size_t)n0 * rank + r]), hrow[r], dot[0]);
                if (has_pair) {
                    dot[1] = fmaf(__half2float(B[(size_t)(n0 + 1) * rank + r + 1]), hrow[r + 1], dot[1]);
                    dot[1] = fmaf(__half2float(B[(size_t)(n0 + 1) * rank + r]), hrow[r], dot[1]);
                }
            }
        }
        if (r < rank) {
            const float* hrow = H + (size_t)t * total_rank + rank_offset;
            dot[0] = fmaf(__half2float(B[(size_t)n0 * rank + r]), hrow[r], dot[0]);
            if (has_pair) {
                dot[1] = fmaf(__half2float(B[(size_t)(n0 + 1) * rank + r]), hrow[r], dot[1]);
            }
        }
        half* y_ptr = Y + (size_t)t * y_stride + out_offset + n0;
        if (has_pair && y_vec) {
            float2 y = __half22float2(*reinterpret_cast<const half2*>(y_ptr));
            *reinterpret_cast<half2*>(y_ptr) = __floats2half2_rn(
                y.x + eff_scale * dot[0], y.y + eff_scale * dot[1]);
        } else {
            *y_ptr = __float2half(__half2float(*y_ptr) + eff_scale * dot[0]);
            if (has_pair) {
                half* y1 = y_ptr + 1;
                *y1 = __float2half(__half2float(*y1) + eff_scale * dot[1]);
            }
        }
    }
}

// ============================================================================
// Fast Low-Launch-Count Stacked LoRA Group Kernels (M = 1..64, zero cuBLAS!)
//   - A: grid = (total_rank, ceil(M / TM)), block = 128 (4 warps/rank).
//        Loads A[r] ONCE per CTA across TM tokens with uint4 coalesced loads,
//        accumulates in FP32, rounds H to F16 identically to TC/legacy regimes.
//   - B: ONE launch per LoraGroup (up to 4 slices via by-value descriptor).
//        4 lanes cooperate on 1 row of B (uint4 = 8 F16/lane -> 32-rank row
//        in a single coalesced 64B transaction!). H[TM, rank] cached in SMEM.
//        grid = (sum_s ceil(out_dim_s / 64), ceil(M / TM)), block = 256.
//        `total_n_tiles` in the descriptor must be the 64-row tile sum; the
//        launcher validates it instead of silently rewriting it.
//   - M routing: TM=1 (M=1), TM=4 (M=2..4), TM=8 (M=5..16), TM=16
//        (M=17..64, gated by GLIMMER_LORA_FAST_MAX_M, default 16).
// ============================================================================
struct LoraSliceDesc {
    const void* b;
    int out_dim;
    int rank;
    int rank_offset;
    int out_offset;
    float eff_scale;
};

struct LoraGroupDesc {
    int n_slices;
    int total_n_tiles; // sum_s ceil(out_dim_s / 64)
    LoraSliceDesc slices[4];
};

// Fused single-launch persistent A+B kernel (grid = g_lora_sms, block = 256).
// Phase 1 computes H_f16[M, total_rank] = X @ A_stacked^T (uint4 loads).
// Lock-free GPU-scope release/acquire uint64_t barrier waits for all SM CTAs
// (zero memset, zero reset, CUDA-graph safe, wrap-safe).
// Phase 2 reads hot-in-L2 H_f16 and applies ALL slices' B adds (BN = 64 rows/CTA,
// 4 lanes/row coalesced uint4 loads of B). Cuts LoRA launches from 312 -> 104!
static unsigned long long* g_lora_bar = nullptr;
static int g_lora_sms = 0;

template <int TM>
__global__ void __launch_bounds__(256, 1)
lora_group_fused_ab_kernel(
    const half* __restrict__ A,     // [total_rank, K]
    const half* __restrict__ X,     // [M, K]
    half* __restrict__ H_f16,       // [M, total_rank]
    half* __restrict__ Y,           // [M, y_stride]
    LoraGroupDesc desc,
    int M, int total_rank, int K, int y_stride,
    unsigned long long* __restrict__ bar
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gy = (M + TM - 1) / TM;
    const int n_a_work = total_rank * gy;

    // Phase 1: H_f16[M, total_rank] = X @ A_stacked^T
    __shared__ float s_sum[8][TM];
    for (int work = blockIdx.x; work < n_a_work; work += gridDim.x) {
        const int rr = work % total_rank;
        const int t0 = (work / total_rank) * TM;
        float acc[TM];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

        const half* a_row = A + (size_t)rr * K;
        for (int k = tid * 8; k < K; k += 256 * 8) {
            float av[8];
            unpack_uint4(*reinterpret_cast<const uint4*>(a_row + k), av);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const int t = t0 + tm;
                if (t < M) {
                    float xv[8];
                    unpack_uint4(*reinterpret_cast<const uint4*>(X + (size_t)t * K + k), xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[tm] = fmaf(av[j], xv[j], acc[tm]);
                }
            }
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            const float w = warp_reduce_sum(acc[tm]);
            if (lane == 0) s_sum[warp][tm] = w;
        }
        __syncthreads();
        if (tid < TM) {
            const int t = t0 + tid;
            if (t < M) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) v += s_sum[w][tid];
                H_f16[(size_t)t * total_rank + rr] = __float2half(v);
            }
        }
        __syncthreads();
    }

    // Inter-CTA GPU-scope release/acquire barrier (every launch has gridDim.x == g_lora_sms).
    if (tid == 0) {
        unsigned long long old;
        asm volatile("atom.global.release.gpu.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(bar) : "memory");
        const unsigned long long ncta = (unsigned long long)gridDim.x;
        const unsigned long long target = (old / ncta + 1ull) * ncta;
        unsigned long long cur;
        do {
            asm volatile("ld.global.acquire.gpu.u64 %0, [%1];" : "=l"(cur) : "l"(bar) : "memory");
        } while (cur < target);
    }
    __syncthreads();

    // Phase 2: Y += sum_s eff_scale_s * (H_s @ B_s^T), BN = 64 rows/CTA (8 warps x 8 rows)
    extern __shared__ float s_h[];
    const int n_b_work = desc.total_n_tiles * gy;
    const int row_in_warp = lane >> 2;
    const int sub = lane & 3;
    int cached_si = -1;
    int cached_t0 = -1;

    const int work_begin = (int)(((long long)blockIdx.x * n_b_work) / gridDim.x);
    const int work_end = (int)(((long long)(blockIdx.x + 1) * n_b_work) / gridDim.x);
    for (int work = work_begin; work < work_end; ++work) {
        const int gtile = work % desc.total_n_tiles;
        const int t0 = (work / desc.total_n_tiles) * TM;
        int si = 0;
        int tile_off = gtile;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= desc.n_slices) break;
            const int nt = (desc.slices[i].out_dim + 63) >> 6;
            if (tile_off < nt) { si = i; break; }
            tile_off -= nt;
        }
        const LoraSliceDesc s = desc.slices[si];
        if (si != cached_si || t0 != cached_t0) {
            __syncthreads();
            const int h_cnt = TM * s.rank;
            for (int idx = tid; idx < h_cnt; idx += 256) {
                const int tm = idx / s.rank;
                const int r = idx - tm * s.rank;
                const int t = t0 + tm;
                s_h[idx] = (t < M) ? __half2float(H_f16[(size_t)t * total_rank + s.rank_offset + r]) : 0.0f;
            }
            __syncthreads();
            cached_si = si;
            cached_t0 = t0;
        }

        const int n = tile_off * 64 + warp * 8 + row_in_warp;
        if (n < s.out_dim) {
            float dot[TM];
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) dot[tm] = 0.0f;

            const half* b_row = static_cast<const half*>(s.b) + (size_t)n * s.rank;
            for (int r = sub * 8; r < s.rank; r += 32) {
                float bf[8];
                unpack_uint4(*reinterpret_cast<const uint4*>(b_row + r), bf);
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (t0 + tm < M) {
                        const float* hr = s_h + tm * s.rank + r;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot[tm] = fmaf(bf[j], hr[j], dot[tm]);
                    }
                }
            }
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                dot[tm] += __shfl_xor_sync(0xffffffffu, dot[tm], 2);
                dot[tm] += __shfl_xor_sync(0xffffffffu, dot[tm], 1);
            }
            if (sub == 0) {
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const int t = t0 + tm;
                    if (t < M) {
                        half* yp = Y + (size_t)t * y_stride + s.out_offset + n;
                        *yp = __float2half(__half2float(*yp) + s.eff_scale * dot[tm]);
                    }
                }
            }
        }
    }
}

static int g_lora_fast_max_m = -1;

static int lora_fast_max_m() {
    if (g_lora_fast_max_m < 0) {
        const char* e = getenv("GLIMMER_LORA_FAST_MAX_M");
        g_lora_fast_max_m = (e && e[0]) ? atoi(e) : 16;
    }
    return g_lora_fast_max_m;
}

// Effective M ceiling for the fused fast path (default 16; overridable via
// GLIMMER_LORA_FAST_MAX_M before first use or at runtime from the selftest).
extern "C" int glimmer_lora_fast_max_m() {
    return lora_fast_max_m();
}

extern "C" void glimmer_lora_set_fast_max_m(int max_m) {
    g_lora_fast_max_m = max_m;
}

extern "C" int glimmer_lora_apply_group_fast(
    const void* a_stacked, const void* x_f16, void* h_f16, void* y_f16,
    int m, int total_rank, int in_dim, int y_stride,
    const LoraGroupDesc* desc, cudaStream_t stream
) {
    if (m <= 0 || m > lora_fast_max_m() || total_rank <= 0 || in_dim <= 0 || !desc) return 0;
    if (desc->n_slices <= 0 || desc->n_slices > 4) return 0;
    if ((in_dim & 7) != 0) return 0;
    if (((reinterpret_cast<uintptr_t>(a_stacked) | reinterpret_cast<uintptr_t>(x_f16)) & 15u) != 0) return 0;
    if (!g_lora_bar || g_lora_sms <= 0) return 0;

    int max_rank = 0;
    const LoraGroupDesc& d = *desc;
    int tiles64 = 0;
    for (int i = 0; i < d.n_slices; ++i) {
        const LoraSliceDesc& s = d.slices[i];
        if (s.rank <= 0 || s.rank > 128 || (s.rank & 7) != 0 || s.out_dim <= 0) return 0;
        if ((reinterpret_cast<uintptr_t>(s.b) & 15u) != 0) return 0;
        if (s.rank > max_rank) max_rank = s.rank;
        tiles64 += (s.out_dim + 63) >> 6;
    }
    if (tiles64 <= 0 || d.total_n_tiles != tiles64) return 0;

    auto launch = [&](auto tm_tag) {
        constexpr int TM = decltype(tm_tag)::value;
        const size_t smem = (size_t)TM * (size_t)max_rank * sizeof(float);
        lora_group_fused_ab_kernel<TM><<<g_lora_sms, 256, smem, stream>>>(
            (const half*)a_stacked, (const half*)x_f16, (half*)h_f16, (half*)y_f16,
            d, m, total_rank, in_dim, y_stride, g_lora_bar);
    };
    if (m == 1)       launch(std::integral_constant<int, 1>{});
    else if (m <= 4)  launch(std::integral_constant<int, 4>{});
    else if (m <= 16) launch(std::integral_constant<int, 8>{});
    else               launch(std::integral_constant<int, 16>{});
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FATAL CUDA error in glimmer_lora_apply_group_fast launch: %s (%d)\n",
                     cudaGetErrorString(err), (int)err);
        std::abort();
    }
    return 1;
}

static cublasHandle_t g_lora_cublas = nullptr;

// Fail loud on cuBLAS errors (zero silent fallbacks): a discarded
// cublasGemmEx status left H / Y stale from a previous group and surfaced
// only as a large M=72-vs-64 logit divergence. Abort with the status,
// matching the attn_check_cuda style in cuda/attn/dispatch.cu.
static inline void lora_check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "FATAL cuBLAS error in %s: cublasStatus_t=%d\n", what, (int)st);
        std::abort();
    }
}

// Eager cuBLAS + barrier init. Call once during TargetLora::load; never inside a
// CUDA Graph capture. Returns 0 on success, the cublasStatus_t otherwise.
extern "C" int glimmer_lora_init() {
    if (!g_lora_cublas) {
        const cublasStatus_t st = cublasCreate(&g_lora_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    }
    if (g_lora_sms == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return -1;
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -1;
        g_lora_sms = (sms > 0) ? sms : 82;
    }
    if (!g_lora_bar) {
        if (cudaMalloc(&g_lora_bar, sizeof(unsigned long long)) != cudaSuccess) return -2;
        if (cudaMemset(g_lora_bar, 0, sizeof(unsigned long long)) != cudaSuccess) return -3;
    }
    return 0;
}

extern "C" void glimmer_lora_a_stacked(
    const void* a_stacked, const void* x_f16, void* h_f16, float* h_f32,
    int m, int total_rank, int in_dim, int use_tc, cudaStream_t stream
) {
    if (m <= 0 || total_rank <= 0 || in_dim <= 0) return;
    if (use_tc) {
        if (!g_lora_cublas) { std::fprintf(stderr, "FATAL cuBLAS error in glimmer_lora_a_stacked: handle not created\n"); std::abort(); }
        lora_check_cublas(cublasSetStream(g_lora_cublas, stream), "glimmer_lora_a_stacked (cublasSetStream)");
        const float alpha = 1.0f;
        const float beta = 0.0f;
        lora_check_cublas(cublasGemmEx(
            g_lora_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            total_rank, m, in_dim,
            &alpha, (const half*)a_stacked, CUDA_R_16F, in_dim,
            (const half*)x_f16, CUDA_R_16F, in_dim,
            &beta, (half*)h_f16, CUDA_R_16F, total_rank,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "glimmer_lora_a_stacked");
    } else {
        dim3 grid((total_rank + 3) / 4, (m + 3) / 4);
        lora_a_proj_tiled_kernel<<<grid, 256, 0, stream>>>(
            (const half*)a_stacked, (const half*)x_f16, h_f32, m, total_rank, in_dim);
    }
}

extern "C" void glimmer_lora_b_add_slice(
    const void* b_f16, const void* h_f16, const float* h_f32, void* y_f16,
    int m, int out_dim, int rank, int rank_offset, int total_rank,
    int y_stride, int out_offset, float eff_scale, int use_tc, cudaStream_t stream
) {
    if (m <= 0 || out_dim <= 0 || rank <= 0) return;
    if (use_tc) {
        if (!g_lora_cublas) { std::fprintf(stderr, "FATAL cuBLAS error in glimmer_lora_b_add_slice: handle not created\n"); std::abort(); }
        lora_check_cublas(cublasSetStream(g_lora_cublas, stream), "glimmer_lora_b_add_slice (cublasSetStream)");
        const float alpha = eff_scale;
        const float beta = 1.0f;
        lora_check_cublas(cublasGemmEx(
            g_lora_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, m, rank,
            &alpha, (const half*)b_f16, CUDA_R_16F, rank,
            (const half*)h_f16 + rank_offset, CUDA_R_16F, total_rank,
            &beta, (half*)y_f16 + out_offset, CUDA_R_16F, y_stride,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "glimmer_lora_b_add_slice");
    } else if (m >= 4) {
        dim3 grid((out_dim + 255) / 256, (m + 3) / 4);
        lora_b_add_tiled_kernel<4><<<grid, 128, 0, stream>>>(
            (const half*)b_f16, h_f32, (half*)y_f16,
            m, out_dim, rank, rank_offset, total_rank, y_stride, out_offset, eff_scale);
    } else if (m == 1) {
        dim3 grid((out_dim + 255) / 256, 1);
        lora_b_add_tiled_kernel<1><<<grid, 128, 0, stream>>>(
            (const half*)b_f16, h_f32, (half*)y_f16,
            m, out_dim, rank, rank_offset, total_rank, y_stride, out_offset, eff_scale);
    } else if (m == 2) {
        dim3 grid((out_dim + 255) / 256, 1);
        lora_b_add_tiled_kernel<2><<<grid, 128, 0, stream>>>(
            (const half*)b_f16, h_f32, (half*)y_f16,
            m, out_dim, rank, rank_offset, total_rank, y_stride, out_offset, eff_scale);
    } else {
        dim3 grid((out_dim + 255) / 256, 1);
        lora_b_add_tiled_kernel<3><<<grid, 128, 0, stream>>>(
            (const half*)b_f16, h_f32, (half*)y_f16,
            m, out_dim, rank, rank_offset, total_rank, y_stride, out_offset, eff_scale);
    }
}

extern "C" void glimmer_rmsnorm_f16(
    const void* x, const float* weight, void* out,
    int m, int cols, float eps, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_rmsnorm_f16_kernel<<<m, 256, 0, stream>>>((const half*)x, weight, (half*)out, m, cols, eps);
}

extern "C" void glimmer_attn_gate_f16(
    const void* attn_out, const void* qkvg, void* out, int m, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_attn_gate_f16_kernel<<<m, 256, 0, stream>>>((const half*)attn_out, (const half*)qkvg, (half*)out, m);
}

extern "C" void glimmer_swiglu_f16(
    const void* gu, void* out, int m, int n_ff, cudaStream_t stream
) {
    if (m <= 0) return;
    lora_swiglu_f16_kernel<<<m, 256, 0, stream>>>((const half*)gu, (half*)out, m, n_ff);
}
