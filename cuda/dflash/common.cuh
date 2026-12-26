#pragma once
// cuda/dflash/common.cuh -- shared DFlash architecture constants for
// cuda/dflash/*.cu and cuda/kernels/hidraft.cu (moved verbatim from
// cuda/glimmer_dflash.cu).

#include "glimmer_common.cuh"

static constexpr int DF_N_LAYER   = 5;
static constexpr int DF_N_HEAD    = 32;
static constexpr int DF_N_HEAD_KV = 8;
static constexpr int DF_Q_DIM     = 4096;
static constexpr int DF_KV_DIM    = 1024;
static constexpr int DF_QKV_DIM   = 6144;
static constexpr int DF_RING_CAP  = 2592;
static constexpr int DF_CONV_NGRP = 416;
static constexpr int DF_CONV_DYN  = 1664;
