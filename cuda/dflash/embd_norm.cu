#include "dflash/common.cuh"

// DFlash embedding lookups (Q4 row-major & BF16 UVA) and RMSNorm kernels.

// ----------------------------------------------------------------------------
// 1. Raw Embedding Lookup (NO unit RMSNorm!) from Target's Q4RowMatrix
// ----------------------------------------------------------------------------
__global__ void dflash_embd_lookup_raw_kernel(
    const uint8_t* __restrict__ qs,
    const uint32_t* __restrict__ sm,
    const int32_t* __restrict__ tokens,
    half* __restrict__ out,
    int M
) {
    const int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    const int tid = threadIdx.x;
    const int raw_id = tokens[tok_idx];
    const int tok_id = (raw_id >= 0 && raw_id < GL_N_VOCAB) ? raw_id : 0;

    const uint8_t* row_qs = qs + (size_t)tok_id * (GL_N_EMBD / 2);
    const uint32_t* row_sm = sm + (size_t)tok_id * (GL_N_EMBD / GL_GROUP);
    half* dst = out + (size_t)tok_idx * GL_N_EMBD;

    for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
        const int g = (i * 2) >> 8;
        const uint32_t sp = row_sm[g];
        const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sp));
        const uint8_t b = row_qs[i];
        const float v0 = sf.x * (float)(b & 0x0F) - sf.y;
        const float v1 = sf.x * (float)(b >> 4)   - sf.y;
        reinterpret_cast<half2*>(dst)[i] = __floats2half2_rn(v0, v1);
    }
}

__global__ void dflash_embd_bf16_raw_kernel(
    const uint16_t* __restrict__ bf16_embd_uva,
    const int32_t* __restrict__ tokens,
    half* __restrict__ out,
    int M
) {
    const int tok_idx = blockIdx.x;
    if (tok_idx >= M) return;
    const int tid = threadIdx.x;
    const int raw_id = tokens[tok_idx];
    const int tok_id = (raw_id >= 0 && raw_id < GL_N_VOCAB) ? raw_id : 0;

    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(bf16_embd_uva + (size_t)tok_id * GL_N_EMBD);
    half2* dst = reinterpret_cast<half2*>(out + (size_t)tok_idx * GL_N_EMBD);
    for (int i = tid; i < GL_N_EMBD / 2; i += 256) {
        const float2 f = __bfloat1622float2(src[i]);
        dst[i] = __floats2half2_rn(f.x, f.y);
    }
}

// ----------------------------------------------------------------------------
// 2. Fast RMSNorm (half -> half, eps=1e-5, K=6656)
// ----------------------------------------------------------------------------
__global__ void dflash_rmsnorm_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int M, float eps
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)t * GL_N_EMBD;
    half* dst = out + (size_t)t * GL_N_EMBD;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)GL_N_EMBD + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

// ----------------------------------------------------------------------------
// 2B. Non-Anchor RMSNorm (half -> half, skips every anchor row `t % block_len == 0`!)
//     Saves 12.5%-25% of selector_hidden + lm_head + topk on all B >= 2!
// ----------------------------------------------------------------------------
__global__ void dflash_rmsnorm_non_anchor_f16_kernel(
    const half* __restrict__ X,
    const float* __restrict__ weight,
    half* __restrict__ out,
    int batch_size, int block_len, float eps
) {
    const int out_idx = blockIdx.x;
    const int slots_per_seq = block_len - 1;
    if (out_idx >= batch_size * slots_per_seq) return;
    const int b = out_idx / slots_per_seq;
    const int e = out_idx % slots_per_seq;
    const int src_t = b * block_len + 1 + e;
    const int tid = threadIdx.x;
    const half* src = X + (size_t)src_t * GL_N_EMBD;
    half* dst = out + (size_t)out_idx * GL_N_EMBD;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)GL_N_EMBD + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid * 2; i < GL_N_EMBD; i += 512) {
        float2 v = __half22float2(*reinterpret_cast<const half2*>(src + i));
        float2 w = *reinterpret_cast<const float2*>(weight + i);
        *reinterpret_cast<half2*>(dst + i) = __floats2half2_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

extern "C" void glimmer_dflash_embd_raw(
    const void* qs, const void* sm, const int32_t* tokens, void* out, int M, cudaStream_t stream
) {
    dflash_embd_lookup_raw_kernel<<<M, 256, 0, stream>>>(
        (const uint8_t*)qs, (const uint32_t*)sm, tokens, (half*)out, M
    );
}

extern "C" void glimmer_dflash_embd_bf16_raw(
    const void* bf16_embd_uva, const int32_t* tokens, void* out, int M, cudaStream_t stream
) {
    if (M <= 0) return;
    dflash_embd_bf16_raw_kernel<<<M, 256, 0, stream>>>((const uint16_t*)bf16_embd_uva, tokens, (half*)out, M);
}

extern "C" void glimmer_dflash_rmsnorm_f16(
    const void* X, const float* weight, void* out, int M, float eps, cudaStream_t stream
) {
    dflash_rmsnorm_f16_kernel<<<M, 256, 0, stream>>>((const half*)X, weight, (half*)out, M, eps);
}

extern "C" void glimmer_dflash_rmsnorm_non_anchor_f16(
    const void* X, const float* weight, void* out, int batch_size, int block_len, float eps, cudaStream_t stream
) {
    const int out_rows = batch_size * (block_len - 1);
    dflash_rmsnorm_non_anchor_f16_kernel<<<out_rows, 256, 0, stream>>>(
        (const half*)X, weight, (half*)out, batch_size, block_len, eps
    );
}
