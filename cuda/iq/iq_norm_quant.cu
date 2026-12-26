#include "common.cuh"
#include "iq_quant.cuh"

// Norm / activation-quant entry points (moved verbatim from
// cuda/glimmer_iq.cu). The six kernels they launch are defined in
// iq_quant.cuh; this translation unit is the sole includer of
// iq_quant.cuh, so those __global__ definitions are emitted once.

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
    embd_lookup_bf16_host_rmsnorm_kernel<<<M, 416, 0, stream>>>(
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
    post_norm_add_rmsnorm_to_iq8_kernel<<<M, 416, 0, stream>>>(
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
    attn_gate_to_iq8_kernel<<<dim3(GL_Q_DIM / 256, M), 32, 0, stream>>>(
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
    swiglu_to_iq8_kernel<<<dim3(GL_N_FF / 256, M), 32, 0, stream>>>(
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
    quant_half_to_iq8_kernel<<<dim3(cols >> 8, M), 32, 0, stream>>>(
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<uint2*>(xq),
        sx32,
        reinterpret_cast<short4*>(xsum16),
        M, cols, m_pad
    );
}

} // extern "C"
