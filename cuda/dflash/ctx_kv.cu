#include "dflash/common.cuh"

// Fused all-5-layers DFlash context KV injection store.
// kv_all5: [M, 5 * 2048 = 10240] half, k_norms_all5: [5, 128] f32.

__global__ void dflash_ctx_kv_store_all5_kernel(
    const half* __restrict__ kv_all5,      // [M, 10240]
    const float* __restrict__ k_norms_all5,// [5, 128]
    const int32_t* __restrict__ pos_a,
    const int32_t* __restrict__ slot_a,
    half* __restrict__ ring_k,
    half* __restrict__ ring_v,
    int M, float rope_base, float rms_eps
) {
    // Grid: (M, 5 * 8 = 40), Block: 64 threads (NeoX pair (tid, tid+64))
    const int t    = blockIdx.x;
    const int item = blockIdx.y; // 0..39
    const int il   = item >> 3;  // 0..4
    const int hkv  = item & 7;   // 0..7
    const int tid  = threadIdx.x;
    if (t >= M) return;

    const int slot = slot_a[t];
    if (slot < 0) return;
    const int pos = pos_a[t];
    const int rpos = pos % DF_RING_CAP;

    const half* row = kv_all5 + (size_t)t * 10240 + (size_t)il * 2048;
    const half* k_src = row + hkv * 128;
    const half* v_src = row + 1024 + hkv * 128;
    const float* kn = k_norms_all5 + il * 128;

    float k0 = __half2float(k_src[tid]);
    float k1 = __half2float(k_src[tid + 64]);
    float ss = k0 * k0 + k1 * k1;
    __shared__ float wsum[2];
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
    k0 = k0 * inv * kn[tid];
    k1 = k1 * inv * kn[tid + 64];

    float s, c;
    glimmer_rope_sincos(pos, tid, rope_base, s, c);

    const size_t dst_off = (((size_t)slot * DF_N_LAYER + il) * DF_RING_CAP + rpos) * DF_KV_DIM + hkv * 128;
    ring_k[dst_off + tid]      = __float2half(k0 * c - k1 * s);
    ring_k[dst_off + tid + 64] = __float2half(k0 * s + k1 * c);
    ring_v[dst_off + tid]      = v_src[tid];
    ring_v[dst_off + tid + 64] = v_src[tid + 64];
}

extern "C" void glimmer_dflash_ctx_kv_store_all5(
    const void* kv_all5, const float* k_norms_all5, const int32_t* pos_a, const int32_t* slot_a,
    void* ring_k, void* ring_v, int M, float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 grid(M, DF_N_LAYER * DF_N_HEAD_KV);
    dflash_ctx_kv_store_all5_kernel<<<grid, 64, 0, stream>>>(
        (const half*)kv_all5, k_norms_all5, pos_a, slot_a, (half*)ring_k, (half*)ring_v, M, rope_base, rms_eps
    );
}
