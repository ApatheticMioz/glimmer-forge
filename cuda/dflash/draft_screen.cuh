#pragma once
#include "dflash/common.cuh"
#include "iq/common.cuh"

static constexpr int DS_RANK      = 768;
static constexpr int DS_N_GROUPS  = DS_RANK / GL_GROUP; // 3 whole QE groups
static constexpr int DS_EMBD_GRP  = GL_N_EMBD / GL_GROUP; // 26
static constexpr int DS_CHUNK     = 4096;
static constexpr int DS_PICK_WANT = 256;
static constexpr int DS_PICK_MOST = 512;
static constexpr int DS_TOP_K     = 16;

static __device__ __forceinline__ int ds_legacy_z_idx(int tile, int g, int r, int is_hi) {
    const int kh  = g >> 4;
    const int lg  = g & 15;
    const int hi8 = (lg >> 3) & 1;
    const int zc  = (lg & 7) >> 1;
    const int par = lg & 1;
    return (tile * 2 + kh) * 256 + (r * 4 + zc) * 8 + hi8 * 4 + is_hi * 2 + par;
}

template <int KIND>
static __device__ __forceinline__ float ds_iq_elem_val(uint32_t word, int j, float s, float m, float dlt) {
    if constexpr (KIND == IQ_KIND_Q4K || KIND == IQ_KIND_Q2K) {
        return s * (float)((word >> (j * 8)) & 0xFFu) + m;
    } else if constexpr (KIND == IQ_KIND_IQ1_S || KIND == IQ_KIND_IQ1_M) {
        const int8_t q = (int8_t)((word >> (j * 8)) & 0xFFu);
        return s * ((float)q + dlt);
    } else {
        const int8_t q = (int8_t)((word >> (j * 8)) & 0xFFu);
        return s * (float)q;
    }
}
