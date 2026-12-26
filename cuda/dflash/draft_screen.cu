#include "dflash/draft_screen.cuh"

extern "C" void glimmer_quant_half_to_qe(
    const void* x, void* xq, void* xs, float* sx,
    int m, int k, int m_pad, cudaStream_t stream
);
extern "C" void glimmer_q4tcqe_matmul(
    const void* w, const void* os, const void* grid,
    const void* xq, const void* xs, const float* sx,
    void* y, int m, int rows, int cols, int m_pad, cudaStream_t stream
);
// ============================================================================
// 3. CUDA-Graph-Safe Forward Pipeline (Proj -> Q4TC_QE -> Pick -> Exact Top-16)
// ============================================================================
__global__ void __launch_bounds__(128)
ds_f16_tc_gemm_half_kernel(
    const half* __restrict__ W, const half* __restrict__ X, half* __restrict__ Y,
    int M, int rows, int cols
) {
    const int t_blk = blockIdx.x * 16, r_blk = blockIdx.y * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, c = lane & 3;
    __shared__ half s_X[4][16][32 + 8], s_W[4][16][32 + 8];
    float d00 = 0, d01 = 0, d02 = 0, d03 = 0, d10 = 0, d11 = 0, d12 = 0, d13 = 0;

    for (int k_base = warp * 32; k_base < cols; k_base += 128) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 32 + lane, ri = idx >> 3, ki = (idx & 7) << 2;
            const int gt = t_blk + ri, gr = r_blk + ri;
            *reinterpret_cast<uint2*>(&s_X[warp][ri][ki]) = (gt < M)
                ? *reinterpret_cast<const uint2*>(X + (size_t)gt * cols + k_base + ki) : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&s_W[warp][ri][ki]) = (gr < rows)
                ? *reinterpret_cast<const uint2*>(W + (size_t)gr * cols + k_base + ki) : make_uint2(0, 0);
        }
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int dk = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r][dk + 2 * c]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r + 8][dk + 2 * c]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r][dk + 2 * c + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[warp][r + 8][dk + 2 * c + 8]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r][dk + 2 * c]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r][dk + 2 * c + 8]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r + 8][dk + 2 * c]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_X[warp][r + 8][dk + 2 * c + 8]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
        }
        __syncwarp();
    }
    __shared__ float s_out[4][16][16];
    s_out[warp][r][2*c] = d00; s_out[warp][r][2*c+1] = d01;
    s_out[warp][r+8][2*c] = d02; s_out[warp][r+8][2*c+1] = d03;
    s_out[warp][r][8+2*c] = d10; s_out[warp][r][8+2*c+1] = d11;
    s_out[warp][r+8][8+2*c] = d12; s_out[warp][r+8][8+2*c+1] = d13;
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 128 + tid, ri = idx >> 4, ti = idx & 15;
        const int gr = r_blk + ri, gt = t_blk + ti;
        if (gr < rows && gt < M)
            Y[(size_t)gt * rows + gr] = __float2half(s_out[0][ri][ti] + s_out[1][ri][ti] + s_out[2][ri][ti] + s_out[3][ri][ti]);
    }
}

__global__ void ds_pick_max_kernel(const half* __restrict__ Z, float2* __restrict__ gmx_part, int n_vocab) {
    const int row = blockIdx.x >> 2, part = blockIdx.x & 3, tid = threadIdx.x;
    const int csz = (n_vocab + 3) >> 2, beg = part * csz, end = min(beg + csz, n_vocab);
    const half* src = Z + (size_t)row * n_vocab;
    float mx = -1e30f, mn = 1e30f;
    for (int i = beg + tid; i < end; i += 256) {
        const float v = __half2float(src[i]);
        if (isfinite(v)) { mx = fmaxf(mx, v); mn = fminf(mn, v); }
    }
    __shared__ float s_mx[8], s_mn[8];
    mx = warp_reduce_max(mx);
    mn = -warp_reduce_max(-mn);
    if ((tid & 31) == 0) { s_mx[tid >> 5] = mx; s_mn[tid >> 5] = mn; }
    __syncthreads();
    if (tid < 32) {
        float bm = (tid < 8) ? s_mx[tid] : -1e30f;
        float bn = (tid < 8) ? s_mn[tid] : 1e30f;
        bm = warp_reduce_max(bm);
        bn = -warp_reduce_max(-bn);
        if (tid == 0) gmx_part[blockIdx.x] = make_float2(bm, bn);
    }
}

__global__ void ds_pick_list_kernel(
    const half* __restrict__ Z, const float2* __restrict__ gmx_part,
    int32_t* __restrict__ pick_list, int32_t* __restrict__ pick_count, int n_vocab
) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const half* src = Z + (size_t)row * n_vocab;
    __shared__ int s_hist[256];
    __shared__ int s_cnt, s_cut;
    __shared__ float s_mx, s_span;

    if (tid == 0) {
        float mx = -1e30f, mn = 1e30f;
        for (int p = 0; p < 4; ++p) {
            const float2 g = gmx_part[row * 4 + p];
            mx = fmaxf(mx, g.x);
            mn = fminf(mn, g.y);
        }
        s_mx = mx;
        s_span = 16.0f;
        s_cut = 255;
        s_cnt = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        s_hist[tid] = 0;
        __syncthreads();
        const float mx = s_mx, inv_bin = 255.0f / s_span;
        for (int i = tid; i < n_vocab; i += 256) {
            const float v = __half2float(src[i]);
            if (!isfinite(v)) continue;
            int b = (int)((mx - v) * inv_bin);
            b = b < 0 ? 0 : (b > 255 ? 255 : b);
            atomicAdd(&s_hist[b], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, cut = 255;
            for (int b = 0; b < 256; ++b) {
                acc += s_hist[b];
                if (acc >= DS_PICK_WANT) { cut = b; break; }
            }
            s_cut = cut;
            if (pass == 0 && cut == 255) {
                float mn = 1e30f;
                for (int p = 0; p < 4; ++p) mn = fminf(mn, gmx_part[row * 4 + p].y);
                s_span = fmaxf(s_mx - mn, 1e-3f);
            }
        }
        __syncthreads();
        if (s_cut < 255) break;
    }

    const float mx = s_mx, bin_w = s_span * (1.0f / 255.0f);
    const float strict_th = mx - (float)s_cut * bin_w;
    const float eq_th = mx - (float)(s_cut + 1) * bin_w;
    int32_t* out_ids = pick_list + (size_t)row * DS_PICK_MOST;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int i = tid; i < n_vocab; i += 256) {
        const float v = __half2float(src[i]);
        if (isfinite(v) && v >= strict_th) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < DS_PICK_MOST) out_ids[p] = i;
        }
    }
    __syncthreads();
    if (s_cnt < DS_PICK_WANT) {
        for (int i = tid; i < n_vocab; i += 256) {
            const float v = __half2float(src[i]);
            if (isfinite(v) && v < strict_th && v >= eq_th) {
                const int p = atomicAdd(&s_cnt, 1);
                if (p < DS_PICK_MOST) out_ids[p] = i;
            }
        }
        __syncthreads();
    }
    if (tid == 0) pick_count[row] = min(s_cnt, DS_PICK_MOST);
}

__device__ __forceinline__ void ds_bitonic_512_desc(float* s_val, int32_t* s_id, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int hi = lo + j;
            const bool desc = ((lo & k) == 0);
            const float va = s_val[lo], vb = s_val[hi];
            const int32_t ia = s_id[lo], ib = s_id[hi];
            const bool a_gt = (va > vb) || (va == vb && ia < ib);
            const bool b_gt = (vb > va) || (vb == va && ib < ia);
            if (desc ? b_gt : a_gt) {
                s_val[lo] = vb; s_id[lo] = ib; s_val[hi] = va; s_id[hi] = ia;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int ds_warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t ds_pack_s8x4(const float f[4], float inv) {
    int q0 = (int)clamp_s8(__float2int_rn(f[0] * inv));
    int q1 = (int)clamp_s8(__float2int_rn(f[1] * inv));
    int q2 = (int)clamp_s8(__float2int_rn(f[2] * inv));
    int q3 = (int)clamp_s8(__float2int_rn(f[3] * inv));
    return ((uint32_t)(uint8_t)q0) | ((uint32_t)(uint8_t)q1 << 8) |
           ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
}

__global__ void __launch_bounds__(256)
ds_exact_topk_q4_kernel(
    int w_kind, const uint32_t* __restrict__ W, const void* __restrict__ w1, const void* __restrict__ w2,
    const half* __restrict__ h_norm, const int32_t* __restrict__ pick_list, const int32_t* __restrict__ pick_count,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_vals
) {
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_xq[GL_N_EMBD / 4];
    __shared__ float s_xs[DS_EMBD_GRP];
    __shared__ float s_sx;
    __shared__ float s_val[DS_PICK_MOST];
    __shared__ int32_t s_id[DS_PICK_MOST];

    const half* xr = h_norm + (size_t)row * GL_N_EMBD;
    float am = 0.0f;
    for (int i = tid * 4; i < GL_N_EMBD; i += 256 * 4) {
        float f0, f1, f2, f3;
        load_half4(xr + i, f0, f1, f2, f3);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_xs[warp] = am;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? s_xs[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) s_sx = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float sx = s_sx, inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
    for (int g = warp; g < DS_EMBD_GRP; g += 8) {
        float f[4];
        const int base = g * 256 + lane * 8;
        load_half4(xr + base, f[0], f[1], f[2], f[3]);
        const uint32_t p0 = ds_pack_s8x4(f, inv);
        load_half4(xr + base + 4, f[0], f[1], f[2], f[3]);
        const uint32_t p1 = ds_pack_s8x4(f, inv);
        s_xq[g * 64 + lane * 2]     = p0;
        s_xq[g * 64 + lane * 2 + 1] = p1;
        int s = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) s += (int)(int8_t)(p0 >> (b * 8)) + (int)(int8_t)(p1 >> (b * 8));
        s = ds_warp_sum_i32(s);
        if (lane == 0) s_xs[g] = (float)s;
    }
    s_val[tid] = -1e30f; s_id[tid] = 0x7fffffff;
    s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
    __syncthreads();

    const int cnt = pick_count[row];
    const int32_t* plist = pick_list + (size_t)row * DS_PICK_MOST;
    const int u4_base = (lane >> 4) * 2, w_in_u4 = (lane >> 2) & 3, c = lane & 3;
    const int hc0 = u4_base * 4 + w_in_u4, hc1 = (u4_base + 1) * 4 + w_in_u4;
    const int xoff0 = hc0 * 4 + c, xoff1 = hc1 * 4 + c;

    for (int pi = warp; pi < cnt; pi += 8) {
        const int v = plist[pi];
        const int tile = v >> 4, r = v & 7, is_hi = (v >> 3) & 1;
        const uint32_t shift = is_hi ? 4u : 0u;
        const size_t w_tbase = (size_t)tile * DS_EMBD_GRP * 512 + (r * 4 + c) * 4 + w_in_u4;
        float acc = 0.0f;
        for (int g = 0; g < DS_EMBD_GRP; ++g) {
            const size_t wo = w_tbase + (size_t)g * 512;
            const uint32_t wv0 = W[wo + u4_base * 128];
            const uint32_t wv1 = W[wo + (u4_base + 1) * 128];
            uint32_t q0 = (wv0 >> shift) & 0x0F0F0F0Fu;
            uint32_t q1 = (wv1 >> shift) & 0x0F0F0F0Fu;
            if (w_kind == 1 || is_hi) { q0 ^= 0x08080808u; q1 ^= 0x08080808u; }
            int d = __dp4a((int)q0, (int)s_xq[g * 64 + xoff0], 0);
            d = __dp4a((int)q1, (int)s_xq[g * 64 + xoff1], d);
            d = ds_warp_sum_i32(d);
            if (lane == 0) {
                if (w_kind == 0) {
                    const uint2 osv = ((const uint2*)w1)[((size_t)tile * DS_EMBD_GRP + g) * 8 + r];
                    const float2 osf = __half22float2(*reinterpret_cast<const half2*>(is_hi ? &osv.y : &osv.x));
                    const float o = is_hi ? ((osf.x - 128.0f) * 0.0625f) : osf.x;
                    const float s = is_hi ? (osf.y * 16.0f) : osf.y;
                    acc = fmaf(fmaf(s_xs[g], o, (float)d), s, acc);
                } else {
                    const float s = 16.0f * __half2float(((const half*)w1)[((size_t)tile * DS_EMBD_GRP + g) * 16 + r * 2 + is_hi]);
                    const float z = __half2float(((const half*)w2)[ds_legacy_z_idx(tile, g, r, is_hi)]);
                    acc = fmaf(s, (float)d, fmaf(-(z + 8.0f * s), s_xs[g], acc));
                }
            }
        }
        if (lane == 0) {
            const float gscale = (w_kind == 0) ? ((const float*)w2)[v] : 1.0f;
            s_val[pi] = acc * (gscale * sx);
            s_id[pi]  = v;
        }
    }
    __syncthreads();
    ds_bitonic_512_desc(s_val, s_id, tid);
    if (tid < DS_TOP_K) {
        const int32_t oi = (s_id[tid] == 0x7fffffff) ? -1 : s_id[tid];
        topk_ids[(size_t)row * DS_TOP_K + tid]  = oi;
        topk_vals[(size_t)row * DS_TOP_K + tid] = (oi < 0) ? -1e30f : s_val[tid];
    }
}

template <int KIND>
__global__ void __launch_bounds__(256)
ds_exact_topk_iq_kernel(
    const uint8_t* __restrict__ data, const half* __restrict__ h_norm,
    const int32_t* __restrict__ pick_list, const int32_t* __restrict__ pick_count,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_vals
) {
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ half s_x[GL_N_EMBD];
    __shared__ float s_val[DS_PICK_MOST];
    __shared__ int32_t s_id[DS_PICK_MOST];

    const half* xr = h_norm + (size_t)row * GL_N_EMBD;
    for (int i = tid; i < GL_N_EMBD / 2; i += 256)
        reinterpret_cast<half2*>(s_x)[i] = reinterpret_cast<const half2*>(xr)[i];
    s_val[tid] = -1e30f; s_id[tid] = 0x7fffffff;
    s_val[tid + 256] = -1e30f; s_id[tid + 256] = 0x7fffffff;
    __syncthreads();

    const int cnt = pick_count[row], slab_b = iq_slab_bytes(KIND);
    const int32_t* plist = pick_list + (size_t)row * DS_PICK_MOST;
    const int k32 = lane >> 2, c = lane & 3;
    constexpr bool SPLIT = (KIND == IQ_KIND_Q2K || KIND == IQ_KIND_Q3K ||
                            KIND == IQ_KIND_IQ2_XS || KIND == IQ_KIND_IQ2_S ||
                            KIND == IQ_KIND_IQ1_M);

    for (int pi = warp; pi < cnt; pi += 8) {
        const int v = plist[pi];
        const int tile = v >> 4, r = v & 7, is_hi = (v >> 3) & 1;
        const int mma_lane = (r << 2) | c;
        float acc = 0.0f;
        for (int g = 0; g < DS_EMBD_GRP; ++g) {
            const uint8_t* slab = data + ((size_t)tile * DS_EMBD_GRP + g) * slab_b;
            const auto dec = decode_k32_codes<KIND, false>(slab, k32, mma_lane, r, c, nullptr);
            const uint32_t w0 = is_hi ? dec.a1 : dec.a0;
            const uint32_t w1 = is_hi ? dec.a3 : dec.a2;
            const float s0 = is_hi ? dec.s0_hi : dec.s0_r;
            const float s1 = SPLIT ? (is_hi ? dec.s1_hi : dec.s1_r) : s0;
            const float m0 = is_hi ? dec.m0_hi : dec.m0_r;
            const float m1 = (KIND == IQ_KIND_Q2K) ? (is_hi ? dec.m1_hi : dec.m1_r) : m0;
            const float d0 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? (is_hi ? dec.dlt1_hi : dec.dlt1_r) : (is_hi ? dec.dlt0_hi : dec.dlt0_r)) : m0;
            const float d1 = (KIND == IQ_KIND_IQ1_M) ? ((c & 2) ? (is_hi ? dec.dlt3_hi : dec.dlt3_r) : (is_hi ? dec.dlt2_hi : dec.dlt2_r)) : m0;
            const int col0 = g * 256 + k32 * 32 + c * 4, col1 = col0 + 16;
            float x0[4], x1[4];
            load_half4(s_x + col0, x0[0], x0[1], x0[2], x0[3]);
            load_half4(s_x + col1, x1[0], x1[1], x1[2], x1[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(ds_iq_elem_val<KIND>(w0, j, s0, m0, d0), x0[j], acc);
                acc = fmaf(ds_iq_elem_val<KIND>(w1, j, s1, m1, d1), x1[j], acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) { s_val[pi] = acc; s_id[pi] = v; }
    }
    __syncthreads();
    ds_bitonic_512_desc(s_val, s_id, tid);
    if (tid < DS_TOP_K) {
        const int32_t oi = (s_id[tid] == 0x7fffffff) ? -1 : s_id[tid];
        topk_ids[(size_t)row * DS_TOP_K + tid]  = oi;
        topk_vals[(size_t)row * DS_TOP_K + tid] = (oi < 0) ? -1e30f : s_val[tid];
    }
}

extern "C" void glimmer_dflash_screen_forward(
    int w_kind, const void* w0, const void* w1, const void* w2,
    const void* basis_f16, const void* w_screen_w, const void* w_screen_os, const void* w_screen_grid,
    const void* h_norm, void* x_low_f16, void* x_low_xq, void* x_low_xs, float* x_low_sx,
    void* logits_raw, void* gmx_part, int32_t* pick_list, int32_t* pick_count,
    int32_t* topk_ids, float* topk_vals, int out_rows, int out_pad, cudaStream_t stream
) {
    if (out_rows <= 0) return;
    dim3 g_proj((out_rows + 15) / 16, (DS_RANK + 15) / 16);
    ds_f16_tc_gemm_half_kernel<<<g_proj, 128, 0, stream>>>(
        (const half*)basis_f16, (const half*)h_norm, (half*)x_low_f16, out_rows, DS_RANK, GL_N_EMBD);
    glimmer_quant_half_to_qe(x_low_f16, x_low_xq, x_low_xs, x_low_sx, out_rows, DS_RANK, out_pad, stream);
    glimmer_q4tcqe_matmul(w_screen_w, w_screen_os, w_screen_grid,
        x_low_xq, x_low_xs, x_low_sx, logits_raw, out_rows, GL_N_VOCAB, DS_RANK, out_pad, stream);
    ds_pick_max_kernel<<<out_rows * 4, 256, 0, stream>>>((const half*)logits_raw, (float2*)gmx_part, GL_N_VOCAB);
    ds_pick_list_kernel<<<out_rows, 256, 0, stream>>>((const half*)logits_raw, (const float2*)gmx_part, pick_list, pick_count, GL_N_VOCAB);
    if (w_kind <= 1) {
        ds_exact_topk_q4_kernel<<<out_rows, 256, 0, stream>>>(
            w_kind, (const uint32_t*)w0, w1, w2, (const half*)h_norm, pick_list, pick_count, topk_ids, topk_vals);
    } else {
        const uint8_t* p = (const uint8_t*)w0;
        const half* hn = (const half*)h_norm;
        switch (w_kind - 2) {
            case IQ_KIND_Q8_0:    ds_exact_topk_iq_kernel<IQ_KIND_Q8_0><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_Q2_0:    ds_exact_topk_iq_kernel<IQ_KIND_Q2_0><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_Q4K:     ds_exact_topk_iq_kernel<IQ_KIND_Q4K><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ4_XS:  ds_exact_topk_iq_kernel<IQ_KIND_IQ4_XS><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ2_XXS: ds_exact_topk_iq_kernel<IQ_KIND_IQ2_XXS><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ3_XXS: ds_exact_topk_iq_kernel<IQ_KIND_IQ3_XXS><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ3_S:   ds_exact_topk_iq_kernel<IQ_KIND_IQ3_S><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ1_S:   ds_exact_topk_iq_kernel<IQ_KIND_IQ1_S><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_Q2K:     ds_exact_topk_iq_kernel<IQ_KIND_Q2K><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_Q3K:     ds_exact_topk_iq_kernel<IQ_KIND_Q3K><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ2_XS:  ds_exact_topk_iq_kernel<IQ_KIND_IQ2_XS><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ2_S:   ds_exact_topk_iq_kernel<IQ_KIND_IQ2_S><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            case IQ_KIND_IQ1_M:   ds_exact_topk_iq_kernel<IQ_KIND_IQ1_M><<<out_rows, 256, 0, stream>>>(p, hn, pick_list, pick_count, topk_ids, topk_vals); break;
            default: break;
        }
    }
}
