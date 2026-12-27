#include "dflash/common.cuh"

// Tree KV and tap compaction kernels, with their extern "C" entry
// point (moved verbatim from cuda/glimmer_dflash.cu).

// ----------------------------------------------------------------------------
// 8. Tree KV & Tap Compaction after ZE Tree Verify
// ----------------------------------------------------------------------------
__global__ void compact_tree_kv_swa_kernel(
    uint8_t* __restrict__ swa_pool,
    const int32_t* __restrict__ path,
    int n_keep, int base_kv, int swa_slot, int n_swa_layers, int swa_q4
) {
    const int lidx = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int tid  = threadIdx.x;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        const int dst_k = base_kv + i;
        const int src_k = base_kv + src_rel;
        const int dr = dst_k % (33 * KV_SWA_PAGE), dp = dr / KV_SWA_PAGE, doff = dr % KV_SWA_PAGE;
        const int sr = src_k % (33 * KV_SWA_PAGE), sp = sr / KV_SWA_PAGE, soff = sr % KV_SWA_PAGE;
        if (swa_q4) {
            // Q4_1: 64-byte qs rows per plane, half2(d, m) dm at
            // +KV_SWA_Q4_1_QS_BYTES within each plane (K: 4096, V: 9216).
            const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_swa_layers + lidx) * KV_SWA_Q4_1_LAYER_BYTES + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
            const size_t sbase = ((size_t)(swa_slot * 33 + sp) * n_swa_layers + lidx) * KV_SWA_Q4_1_LAYER_BYTES + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
            if (tid < 64) {
                swa_pool[dbase + doff * 64 + tid] = swa_pool[sbase + soff * 64 + tid];
                swa_pool[dbase + KV_SWA_Q4_1_PLANE_BYTES + doff * 64 + tid] =
                    swa_pool[sbase + KV_SWA_Q4_1_PLANE_BYTES + soff * 64 + tid];
            }
            if (tid < 4) {
                ((half2*)(swa_pool + dbase + KV_SWA_Q4_1_QS_BYTES))[doff * 4 + tid] =
                    ((half2*)(swa_pool + sbase + KV_SWA_Q4_1_QS_BYTES))[soff * 4 + tid];
                ((half2*)(swa_pool + dbase + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES))[doff * 4 + tid] =
                    ((half2*)(swa_pool + sbase + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES))[soff * 4 + tid];
            }
        } else {
        const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_swa_layers + lidx) * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
        const size_t sbase = ((size_t)(swa_slot * 33 + sp) * n_swa_layers + lidx) * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
        swa_pool[dbase + doff * 128 + tid]        = swa_pool[sbase + soff * 128 + tid];
        swa_pool[dbase + 8192 + doff * 128 + tid] = swa_pool[sbase + 8192 + soff * 128 + tid];
        if (tid < 4) {
            ((half*)(swa_pool + dbase + 16384))[doff * 4 + tid]       = ((half*)(swa_pool + sbase + 16384))[soff * 4 + tid];
            ((half*)(swa_pool + dbase + 16384 + 512))[doff * 4 + tid] = ((half*)(swa_pool + sbase + 16384 + 512))[soff * 4 + tid];
        }
        }
        __syncthreads();
    }
}

__global__ void compact_tree_kv_global_kernel(
    uint8_t* __restrict__ global_pool,
    const int32_t* __restrict__ page_tbl,
    const int32_t* __restrict__ path,
    int n_keep, int base_kv, int page_off, int n_global_layers
) {
    const int lidx = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int tid  = threadIdx.x;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        const int dst_k = base_kv + i;
        const int src_k = base_kv + src_rel;
        const int dp = page_tbl[page_off + dst_k / KV_GLOBAL_PAGE], doff = dst_k % KV_GLOBAL_PAGE;
        const int sp = page_tbl[page_off + src_k / KV_GLOBAL_PAGE], soff = src_k % KV_GLOBAL_PAGE;
        const size_t dbase = ((size_t)dp * n_global_layers + lidx) * KV_GLOBAL_LAYER_BYTES + (size_t)hkv * KV_GLOBAL_HEAD_BYTES + global_kv_tile_off(doff);
        const size_t sbase = ((size_t)sp * n_global_layers + lidx) * KV_GLOBAL_LAYER_BYTES + (size_t)hkv * KV_GLOBAL_HEAD_BYTES + global_kv_tile_off(soff);
        const int dtk = doff & 63, stk = soff & 63;
        global_pool[dbase + KV_GLOBAL_T_KQS_OFF + dtk * 64 + tid] = global_pool[sbase + KV_GLOBAL_T_KQS_OFF + stk * 64 + tid];
        global_pool[dbase + KV_GLOBAL_T_VQS_OFF + dtk * 64 + tid] = global_pool[sbase + KV_GLOBAL_T_VQS_OFF + stk * 64 + tid];
        if (tid < 4) {
            ((uint32_t*)(global_pool + dbase + KV_GLOBAL_T_KDM_OFF))[dtk * 4 + tid] = ((uint32_t*)(global_pool + sbase + KV_GLOBAL_T_KDM_OFF))[stk * 4 + tid];
            ((uint32_t*)(global_pool + dbase + KV_GLOBAL_T_VDM_OFF))[dtk * 4 + tid] = ((uint32_t*)(global_pool + sbase + KV_GLOBAL_T_VDM_OFF))[stk * 4 + tid];
        }
        __syncthreads();
    }
}

__global__ void compact_tree_taps_kernel(
    half* __restrict__ taps,
    const int32_t* __restrict__ path,
    int n_keep
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_u2 = (5 * GL_N_EMBD) / 4;
    if (tid >= total_u2) return;
    for (int i = 0; i < n_keep; ++i) {
        const int src_rel = path[i];
        if (src_rel == i) continue;
        uint2* dst = reinterpret_cast<uint2*>(taps + (size_t)i * (5 * GL_N_EMBD));
        uint2* src = reinterpret_cast<uint2*>(taps + (size_t)src_rel * (5 * GL_N_EMBD));
        dst[tid] = src[tid];
    }
}

extern "C" void glimmer_compact_tree(
    void* swa_pool, void* global_pool, const int32_t* page_tbl,
    void* taps_buf, const int32_t* path_dev,
    int n_keep, int base_kv, int swa_slot, int page_off,
    int n_swa_layers, int n_global_layers, int swa_q4, cudaStream_t stream
) {
    dim3 gs(n_swa_layers, GL_N_HEAD_KV);
    compact_tree_kv_swa_kernel<<<gs, 128, 0, stream>>>(
        (uint8_t*)swa_pool, path_dev, n_keep, base_kv, swa_slot, n_swa_layers, swa_q4
    );
    dim3 gg(n_global_layers, GL_N_HEAD_KV);
    compact_tree_kv_global_kernel<<<gg, 64, 0, stream>>>(
        (uint8_t*)global_pool, page_tbl, path_dev, n_keep, base_kv, page_off, n_global_layers
    );
    if (taps_buf) {
        const int blocks = ((5 * GL_N_EMBD) / 4 + 255) / 256;
        compact_tree_taps_kernel<<<blocks, 256, 0, stream>>>((half*)taps_buf, path_dev, n_keep);
    }
}
