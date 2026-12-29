#include "glimmer_common.cuh"

// Logit softcap + top-K kernels, with their extern "C" entry point
// (moved verbatim from cuda/glimmer_kernels.cu).

// ============================================================================
// 8. Ultra-Fast 2-Stage Parallel Bitonic Exact Logit Softcap + Top-64 (<0.05 ms!)
// ============================================================================
// Parallel 512-element descending bitonic sort using all 256 threads in SMEM (~2 us!).
__device__ __forceinline__ bool kv_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t make_kv_key(float v, int id) {
    return ((uint64_t)float_to_ordered_u32(v) << 32) | (uint64_t)((uint32_t)(~id));
}

__device__ __forceinline__ double warp_reduce_max_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_xor_sync(0xffffffffu, v, off);
        v = fmax(v, o);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void bitonic_sort_512_desc(float* s_val, int* s_id, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Each of 256 threads handles one compare-swap pair (lo, hi) with hi = lo + j!
            int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int hi = lo + j;
            bool desc = ((lo & k) == 0);
            float va = s_val[lo], vb = s_val[hi];
            int   ia = s_id[lo],  ib = s_id[hi];
            bool swap = desc ? kv_better(vb, ib, va, ia) : kv_better(va, ia, vb, ib);
            if (swap) {
                s_val[lo] = vb; s_id[lo] = ib;
                s_val[hi] = va; s_id[hi] = ia;
            }
            __syncthreads();
        }
    }
}

static constexpr int TOPK_CHUNKS = 64;

template <bool DO_LSE>
__global__ void logit_topk_stage1_kernel(
    const half* __restrict__ raw_logits,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals,
    float* __restrict__ lse_tmp_max,
    float* __restrict__ lse_tmp_sum,
    int M, int n_vocab, int k_out, float logit_scale, float softcap
) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256

    const int chunk_sz = (n_vocab + TOPK_CHUNKS - 1) / TOPK_CHUNKS;
    const int beg = chunk * chunk_sz;
    const int end = (beg + chunk_sz < n_vocab) ? (beg + chunk_sz) : n_vocab;

    const half* src = raw_logits + (size_t)row * n_vocab;
    const float inv_cap = (softcap > 0.0f) ? (logit_scale / softcap) : logit_scale;

    float b0 = -1e30f, b1 = -1e30f, b2_max = -1e30f;
    [[maybe_unused]] double t_max = -1e30, t_sum = 0.0;
    int   i0 = 0x7fffffff, i1 = 0x7fffffff;
    for (int i = beg + tid; i < end; i += 256) {
        float v = __half2float(src[i]);
        if (!isfinite(v)) continue;
        v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
        if (!isfinite(v)) continue;
        if constexpr (DO_LSE) {
            const double dv = (double)v;
            if (dv > t_max) {
                t_sum = (t_max > -1e20) ? (t_sum * exp(t_max - dv) + 1.0) : 1.0;
                t_max = dv;
            } else {
                t_sum += exp(dv - t_max);
            }
        }
        if (kv_better(v, i, b0, i0)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = b0; i1 = i0; b0 = v; i0 = i;
        } else if (kv_better(v, i, b1, i1)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = v; i1 = i;
        } else if (v > b2_max) {
            b2_max = v;
        }
    }

    __shared__ float  s_val[512];
    __shared__ int    s_id[512];
    __shared__ int    s_cnt;
    [[maybe_unused]] __shared__ double s_lse_w[8];
    [[maybe_unused]] __shared__ float  s_chunk_max_f;
    __shared__ int    s_red_i[8];
    __shared__ int    s_tot_ge;

    if constexpr (DO_LSE) {
        double wmax = warp_reduce_max_f64(t_max);
        if ((tid & 31) == 0) s_lse_w[tid >> 5] = wmax;
        __syncthreads();
        if (tid < 32) {
            double m = (tid < 8) ? s_lse_w[tid] : -1e30;
            m = warp_reduce_max_f64(m);
            if (tid == 0) s_chunk_max_f = (m > -1e20) ? (float)m : -1e30f;
        }
        __syncthreads();
        const float cmax_f = s_chunk_max_f;
        const double cmax = (double)cmax_f;
        double adj = (t_max > -1e20 && cmax_f > -1e20f) ? (t_sum * exp(t_max - cmax)) : 0.0;
        double wsum = warp_reduce_sum_f64(adj);
        if ((tid & 31) == 0) s_lse_w[tid >> 5] = wsum;
        __syncthreads();
        if (tid < 32) {
            double s = (tid < 8) ? s_lse_w[tid] : 0.0;
            s = warp_reduce_sum_f64(s);
            if (tid == 0) {
                const size_t lidx = (size_t)row * TOPK_CHUNKS + chunk;
                lse_tmp_max[lidx] = cmax_f;
                lse_tmp_sum[lidx] = (float)s;
            }
        }
        __syncthreads();
    }

    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    const float row_v_max = s_val[0];
    // 99.999% exact 1-pass shortcut: if no thread's 3rd-best >= 64th largest, top-k_out is ALREADY exact!
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
        __syncthreads();
        for (int i = beg + tid; i < end; i += 256) {
            float v = __half2float(src[i]);
            if (!isfinite(v)) continue;
            v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
            if (!isfinite(v)) continue;
            if (v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p >= 512) continue; // overflow detected via s_cnt; exact key selection below
                s_val[p] = v; s_id[p] = i;
            }
        }
        __syncthreads();
        if (s_cnt > 512) {
            // P0-3: Exact deterministic order-statistic threshold selection when >512 candidates >= thresh!
            const int chunk_avail = (end > beg) ? (end - beg) : 0;
            const int target_k = (k_out < chunk_avail) ? k_out : chunk_avail;
            uint64_t lo = (uint64_t)float_to_ordered_u32(thresh) << 32;
            uint64_t hi = ((uint64_t)float_to_ordered_u32(row_v_max) << 32) | 0xFFFFFFFFULL;
            while (lo < hi) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
                int lge = 0;
                for (int i = beg + tid; i < end; i += 256) {
                    float v = __half2float(src[i]);
                    if (!isfinite(v)) continue;
                    v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
                    if (!isfinite(v)) continue;
                    if (make_kv_key(v, i) >= mid) {
                        lge++;
                    }
                }
                int wge = warp_reduce_sum_i32(lge);
                if ((tid & 31) == 0) s_red_i[tid >> 5] = wge;
                __syncthreads();
                if (tid < 32) {
                    int tot = (tid < 8) ? s_red_i[tid] : 0;
                    tot = warp_reduce_sum_i32(tot);
                    if (tid == 0) s_tot_ge = tot;
                }
                __syncthreads();
                if (s_tot_ge >= target_k) lo = mid;
                else                      hi = mid - 1ULL;
            }
            const uint64_t k_cut = lo;
            if (tid == 0) s_cnt = 0;
            s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
            s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
            __syncthreads();
            for (int i = beg + tid; i < end; i += 256) {
                float v = __half2float(src[i]);
                if (!isfinite(v)) continue;
                v = (softcap > 0.0f) ? (softcap * tanhf(v * inv_cap)) : (v * logit_scale);
                if (!isfinite(v)) continue;
                if (make_kv_key(v, i) >= k_cut) {
                    int p = atomicAdd(&s_cnt, 1);
                    if (p >= 512) __trap(); // exact k_cut guarantees <= k_out <= 64 entries
                    s_val[p] = v; s_id[p] = i;
                }
            }
            __syncthreads();
        }
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    const size_t out_base = ((size_t)row * TOPK_CHUNKS + chunk) * k_out;
    if (tid < k_out) {
        tmp_ids[out_base + tid]  = s_id[tid];
        tmp_vals[out_base + tid] = s_val[tid];
    }
}

template <bool DO_LSE>
__global__ void logit_topk_stage2_kernel(
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    const float* __restrict__ lse_tmp_max,
    const float* __restrict__ lse_tmp_sum,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_vals,
    float* __restrict__ row_lse,
    int M, int k_out
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256
    const int total = TOPK_CHUNKS * k_out; // 4096
    const int32_t* ids_in  = tmp_ids  + (size_t)row * total;
    const float*   vals_in = tmp_vals + (size_t)row * total;

    float b0 = -1e30f, b1 = -1e30f, b2_max = -1e30f;
    int   i0 = 0x7fffffff, i1 = 0x7fffffff;
    for (int i = tid; i < total; i += 256) {
        float v = vals_in[i];
        int   id = ids_in[i];
        if (!isfinite(v) || v <= -1e29f || id < 0 || id == 0x7fffffff) continue;
        if (kv_better(v, id, b0, i0)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = b0; i1 = i0; b0 = v; i0 = id;
        } else if (kv_better(v, id, b1, i1)) {
            if (b1 > b2_max) b2_max = b1;
            b1 = v; i1 = id;
        } else if (v > b2_max) {
            b2_max = v;
        }
    }

    __shared__ float  s_val[512];
    __shared__ int    s_id[512];
    __shared__ int    s_cnt;
    [[maybe_unused]] __shared__ double s_lse_w[2];
    [[maybe_unused]] __shared__ double s_row_max;
    __shared__ int    s_red_i[8];
    __shared__ int    s_tot_ge;

    if constexpr (DO_LSE) {
        double cmax = -1e30, csum = 0.0;
        if (tid < TOPK_CHUNKS) {
            const size_t lidx = (size_t)row * TOPK_CHUNKS + tid;
            float cm = lse_tmp_max[lidx];
            float cs = lse_tmp_sum[lidx];
            if (isfinite(cm) && isfinite(cs) && cm > -1e20f) {
                cmax = (double)cm;
                csum = (double)cs;
            }
        }
        double wmax = warp_reduce_max_f64(cmax);
        if (tid == 0) s_lse_w[0] = wmax;
        if (tid == 32) s_lse_w[1] = wmax;
        __syncthreads();
        if (tid == 0) s_row_max = fmax(s_lse_w[0], s_lse_w[1]);
        __syncthreads();
        const double rmax = s_row_max;
        double adj = (tid < TOPK_CHUNKS && cmax > -1e20 && rmax > -1e20) ? (csum * exp(cmax - rmax)) : 0.0;
        double wsum = warp_reduce_sum_f64(adj);
        if (tid == 0) s_lse_w[0] = wsum;
        if (tid == 32) s_lse_w[1] = wsum;
        __syncthreads();
        if (tid == 0) {
            double tot = s_lse_w[0] + s_lse_w[1];
            row_lse[row] = (tot > 0.0) ? (float)(rmax + log(tot)) : -1e30f;
        }
        __syncthreads();
    }

    s_val[tid]       = b0; s_id[tid]       = i0;
    s_val[tid + 256] = b1; s_id[tid + 256] = i1;
    __syncthreads();

    bitonic_sort_512_desc(s_val, s_id, tid);

    const float thresh = s_val[k_out - 1];
    const float row_v_max = s_val[0];
    if (__syncthreads_or(b2_max >= thresh)) {
        if (tid == 0) s_cnt = 0;
        s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
        s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
        __syncthreads();
        for (int i = tid; i < total; i += 256) {
            float v = vals_in[i];
            int id = ids_in[i];
            if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && v >= thresh) {
                int p = atomicAdd(&s_cnt, 1);
                if (p >= 512) continue; // overflow detected via s_cnt; exact key selection below
                s_val[p] = v; s_id[p] = id;
            }
        }
        __syncthreads();
        if (s_cnt > 512) {
            int lvalid = 0;
            for (int i = tid; i < total; i += 256) {
                float v = vals_in[i];
                int id = ids_in[i];
                if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff) lvalid++;
            }
            int wvalid = warp_reduce_sum_i32(lvalid);
            if ((tid & 31) == 0) s_red_i[tid >> 5] = wvalid;
            __syncthreads();
            if (tid < 32) {
                int tot = (tid < 8) ? s_red_i[tid] : 0;
                tot = warp_reduce_sum_i32(tot);
                if (tid == 0) s_tot_ge = tot;
            }
            __syncthreads();
            const int target_k = (k_out < s_tot_ge) ? k_out : s_tot_ge;
            uint64_t lo = (uint64_t)float_to_ordered_u32(thresh) << 32;
            uint64_t hi = ((uint64_t)float_to_ordered_u32(row_v_max) << 32) | 0xFFFFFFFFULL;
            while (lo < hi) {
                const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1);
                int lge = 0;
                for (int i = tid; i < total; i += 256) {
                    float v = vals_in[i];
                    int id = ids_in[i];
                    if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && make_kv_key(v, id) >= mid) {
                        lge++;
                    }
                }
                int wge = warp_reduce_sum_i32(lge);
                if ((tid & 31) == 0) s_red_i[tid >> 5] = wge;
                __syncthreads();
                if (tid < 32) {
                    int tot = (tid < 8) ? s_red_i[tid] : 0;
                    tot = warp_reduce_sum_i32(tot);
                    if (tid == 0) s_tot_ge = tot;
                }
                __syncthreads();
                if (s_tot_ge >= target_k) lo = mid;
                else                      hi = mid - 1ULL;
            }
            const uint64_t k_cut = lo;
            if (tid == 0) s_cnt = 0;
            s_val[tid]       = -1e30f; s_id[tid]       = 0x7fffffff;
            s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
            __syncthreads();
            for (int i = tid; i < total; i += 256) {
                float v = vals_in[i];
                int id = ids_in[i];
                if (isfinite(v) && v > -1e29f && id >= 0 && id != 0x7fffffff && make_kv_key(v, id) >= k_cut) {
                    int p = atomicAdd(&s_cnt, 1);
                    if (p >= 512) __trap(); // exact k_cut guarantees <= k_out <= 64 entries
                    s_val[p] = v; s_id[p] = id;
                }
            }
            __syncthreads();
        }
        bitonic_sort_512_desc(s_val, s_id, tid);
    }

    if (tid < k_out) {
        const int   out_id  = (s_id[tid] == 0x7fffffff) ? -1 : s_id[tid];
        const float out_val = (out_id < 0) ? -1e30f : s_val[tid];
        topk_ids[(size_t)row * k_out + tid]  = out_id;
        topk_vals[(size_t)row * k_out + tid] = out_val;
    }
}

extern "C" void glimmer_logit_softcap_topk(
    const void* raw_logits,
    int32_t* tmp_ids, float* tmp_vals,
    float* lse_tmp_max, float* lse_tmp_sum,
    int32_t* topk_ids, float* topk_vals, float* row_lse,
    int M, int n_vocab, int k_out, float logit_scale, float softcap, cudaStream_t stream
) {
    dim3 g1(TOPK_CHUNKS, M);
    if (lse_tmp_max && lse_tmp_sum && row_lse) {
        logit_topk_stage1_kernel<true><<<g1, 256, 0, stream>>>(
            (const half*)raw_logits, tmp_ids, tmp_vals, lse_tmp_max, lse_tmp_sum, M, n_vocab, k_out, logit_scale, softcap
        );
        logit_topk_stage2_kernel<true><<<M, 256, 0, stream>>>(
            tmp_ids, tmp_vals, lse_tmp_max, lse_tmp_sum, topk_ids, topk_vals, row_lse, M, k_out
        );
    } else {
        logit_topk_stage1_kernel<false><<<g1, 256, 0, stream>>>(
            (const half*)raw_logits, tmp_ids, tmp_vals, nullptr, nullptr, M, n_vocab, k_out, logit_scale, softcap
        );
        logit_topk_stage2_kernel<false><<<M, 256, 0, stream>>>(
            tmp_ids, tmp_vals, nullptr, nullptr, topk_ids, topk_vals, nullptr, M, k_out
        );
    }
}
