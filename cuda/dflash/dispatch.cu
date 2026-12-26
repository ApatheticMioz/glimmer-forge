#include "dflash/common.cuh"

// Remaining DFlash entry point (moved verbatim from
// cuda/glimmer_dflash.cu); all other extern "C" entry points live
// beside their kernels in conv_norm.cu, bidir_attn.cu, and
// tree_compact.cu.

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

extern "C" void glimmer_dflash_embd_bf16_raw(
    const void* bf16_embd_uva, const int32_t* tokens, void* out, int M, cudaStream_t stream
) {
    if (M <= 0) return;
    dflash_embd_bf16_raw_kernel<<<M, 256, 0, stream>>>((const uint16_t*)bf16_embd_uva, tokens, (half*)out, M);
}
