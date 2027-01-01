# cuda/CONTEXT.md — CUDA contract

Present-state contract for `cuda/` only. See `AGENTS.md` for global rules and
`src/CONTEXT.md` for the Rust side. Product truth: `README.md`.

## Shape

- `build.rs` recursively discovers every `cuda/**/*.cu` (sorted
  deterministically) and compiles stale units using a dynamic work-stealing
  `AtomicUsize` `nvcc` pool via `std::thread::scope` (default `4..=12` workers
  from `available_parallelism`, override via `GLIMMER_NVCC_JOBS`);
  it emits `cargo:rerun-if-changed` for every `.cu` and `.cuh` under `cuda/`.
  Adding a `.cu` under a new subdirectory needs no `build.rs` edit.
- All `.cu` translation units include `glimmer_common.cuh` (architectural
  constants, `struct TokenMeta`). `cuda/iq/` holds the IQ header-only units
  (`iq_tables.cuh`, `iq_decode.cuh`, `iq_decode_full.cuh`, `iq_quant.cuh`)
  included by `cuda/iq/*.cu` and each other, plus the IQ translation units
  (each including `iq/common.cuh`, which carries the shared
  `static __device__ __forceinline__` helpers and non-templated `launch_*`
  declarations): `iq_gemv_m1.cu` (full-`k32`/`DP4A` `M=1..4` GEMV),
  `iq_gemv_warpsplit.cu` (Q4_K / warpsplit `M=2..4` GEMV),
  `iq_q8_kv.cu` (fused Q8_0 K+V pair, `M=1` / `M=2..4` only),
  `iq_norm_quant.cu` (norm/quant
  `extern "C"` entry points over the `iq_quant.cuh` kernels, its sole
  includer), `iq_wht256.cu` (WHT-256 dequant-to-i8), and `iq_dispatch.cu`
  (`dispatch_iq_kind`, `glimmer_iq_matmul` — `M=1..4` GEMV only;
  `M >= 5` fails loudly and runs on IQ-QE via `glimmer_iq_qe_matmul`).
  The legacy `M >= 5` IQ MMA units and the Q8_0 narrow-matrix split-K
  launcher are removed; the unified 13-kind single-pass IQ-QE GEMMs for
  `M = 5..255` (direct-MMA-lane `warpsplit` + `persistent` + `Q8_0`/`Q4_K`
  + fused `Q8_0` KV-pair, all 13 `MixedIq` `BlockKind`s, 0 B extra VRAM
  and zero `s_w` SMEM transpose) live in `iq_qe_iq3.cu`, `iq_qe_other.cu`
  (`iq_qe_other.cuh`), `iq_qe_q8_q4.cu`, `iq_qe_quant.cu`,
  `iq_qe_split.cu` (`iq_qe_split.cuh`), and `iq_qe_ora.cu` (`iq_qe_ora.cuh`,
  64-row RM4 kernel; M=2..32 Ora kinds IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS/
  IQ4_XS, tried before the 16-row warpsplit kernels when rows % 64 == 0 and
  rows / 64 >= 164 for the plain kernel, or with KSPLIT = true (deterministic
  K-slice partials in an 8 MiB launcher workspace, `iq_qe_ora_register`,
  plus `iq_qe_ora_ks_reduce_kernel`) on long-K small-row shapes; the IQ2_S /
  IQ4_XS / IQ2_XXS 16-row Ora warpsplit kernels in `iq_qe_split.cuh` /
  `iq_qe_other.cuh` share the codec in `iq_qe_ora_codec.cuh`), with shared
  headers `iq_qe_persistent.cuh` and `iq_qe_warpsplit.cuh`.
- `cuda/attn/` holds the paged-attention units, each including
  `attn/common.cuh` (device helpers as `static __device__ __forceinline__`,
  FA8 constants, `extern` state, kernel declarations; state defined once in
  `attn/dispatch.cu`): `decode_gqa16.cu` (split-KV decode + FP16-accum
  prefill fallback), `decode_shared_kv.cu` (shared-KV `M=2/4/8/16`),
  `decode_shared_kv_i8.cuh` + `decode_shared_kv_i8.cu` (101 KB persistent INT8
  TC global `M=65..256`), `decode_global_i8_fast12.cu` (zero-spill 1-launch
  `TILE=64` INT8 TC global `Q4_1` decode for `M=1..12`), `kv_group_table.cuh`
  (host-built variable-group shared-KV plan staged after `TokenMeta`),
  `decode_global_i8_48k.cuh` + `decode_global_i8_48k.cu` (INT8 TC global `M=1..64`: `M=1..4` HEAD_MODE 47,104 B 2-CTA/SM, `M=5..8` 8-row 47,488 B 2-CTA/SM `lmem==0`, `M=9..64` 16-row 95,616 B 1-CTA/SM `lmem==0`),
  `prefill_fa8.cu` (`fa8_v2` chunk), `prefill_fa8_stage.cu` (K8/V8 prepare),
  `combine_ref.cu` (combine, gate-to-Q8/QE, FP32 reference), and `dispatch.cu`
  (`extern "C"` entry points plus `gqa16_combine_gate_to_qe_split_kernel`
  split-half combine for `m_pad` `32..=64`, grid `(m_pad, 2)`).
  `glimmer_swa_commit_stage` lives in `cuda/kernels/rope_kv.cu`.
- `cuda/gemm/` holds the Q4TC/Q4TC-QE GEMM units, each including
  `gemm/common.cuh` (`static __device__ __forceinline__` helpers, QE
  constants, `extern` state, non-templated `launch_*` declarations; state
  defined once in `gemm/dispatch.cu`): `q4tc_legacy.cu` (GEMV/small-M),
  `q4tc_legacy_fast.cu` (fast/warpsplit), `q4tc_legacy_chunk.cu` (chunk
  prefill), `q4tc_qe_decode.cu` (QE decode/fast-TC),
  `q4tc_qe_persistent.cuh` + `q4tc_qe_decode_persistent.cu` (shared
  persistent `cp.async.cg` + `mbarrier` template and `M=9..64` decode
  specializations, including native `TOK=40` `256x40`/`128x40` `NS=8` tiles
  for `m_pad == 40`), `q4tc_qe_glu.cu` (M==1 QE GEMV GLU epilogue),
  `q4tc_qe_prefill.cu` (QE persistent prefill), `q4k_qe.cu` + `q4k_qe_persistent.cuh` / `q4k_qe_persistent.cu`
  (native Q4K-QE non-uniform Tensor-Core DFlash drafter GEMMs, replacing
  the deleted legacy `StdQ4K` drafter fallback), and `dispatch.cu` (`extern "C"`
  entry points). The former `q4tc_legacy_gemm` prefill kernel had zero call
  sites and was deleted; do not resurrect it without a launch site.
- `cuda/kernels/` holds the general kernels (each including
  `glimmer_common.cuh` only; no shared helper header is needed, as device
  helpers are used within a single unit): `norm_quant.cu` (embedding lookup,
  quant, RMSNorm, Q8G256 + QE), `post_norm.cu` (post-norm residual add,
  Q8G256 + QE, plus the QE residual projection), `gate_swiglu.cu` (attn gate + SwiGLU, Q8G256 + QE),
  `rope_kv.cu` (QK-norm/RoPE + paged KV store, RoPE precompute, SWA commit),
  `sampling_topk.cu` (logit softcap + top-K + LSE), `hidraft.cu` (HiDraft
  Q-tap, commit Q path, page scoring; includes `dflash/common.cuh` for the
  `DF_*` constants), and `lora.cu` (LoRA RMSNorm/gate/SwiGLU F16 + stacked-group
  LoRA: cuBLAS tensor-core A/B for `M >= 32` a multiple of 16,
  `uint4`/`half2` tiled `lora_a_proj_tiled_kernel` /
  `lora_b_add_tiled_kernel` for all other `M` (incl. `M = 72`);
  fused `lora_group_fused_ab_kernel<TM>` fast path for `M <=
  GLIMMER_LORA_FAST_MAX_M` (default 16; `TM=1/4/8/16`, `M` ceiling also
  settable at runtime via `glimmer_lora_set_fast_max_m` for the selftest);
  `glimmer_lora_init()` must be called eagerly at load, never in capture).
- `cuda/dflash/` holds the DFlash-2 drafter units, each including
  `dflash/common.cuh` (`DF_*` architecture constants): `embd_norm.cu`
  (Q4/BF16 UVA embedding lookup + RMSNorm), `gemm_f16.cu` (double-buffered
  `cp.async` FP16 Tensor-Core GEMM for `conv_proj` / `selector_hidden`),
  `conv.cu` (fused dynamic grouped conv kernels), `ctx_kv.cu` (all-5-layer
  context KV injection store), `bidir_attn.cu` (noise QK-norm/RoPE,
  bidirectional attention + combine, selector lattice), `screen_head.cu`
  (two-stage 1-bit `bmma` vocabulary screen head), and `tree_compact.cu`
  (tree KV/tap compaction). All `extern "C"` entry points live beside their
  kernels.
- `cuda/w8a8/w8a8_gemm.cu` is the WHT-256 INT8 Tensor Core prefill unit
  and `cuda/vision/vit_g14.cu` is the 50-layer ViT-G/14 encoder unit;
  both include `glimmer_common.cuh` at `cuda/glimmer_common.cuh`.
- Rust calls kernels only through `src/ffi/mod.rs` `extern "C"` declarations;
  `TokenMeta` (32 bytes) must stay byte-identical on both sides.

## Build flags (build.rs, do not drift)

- Default arch `sm_86` (`GLIMMER_CUDA_ARCH` overrides); `-O3`,
  `--use_fast_math`, `-std=c++17`, `-Icuda` plus every `cuda/` subdirectory,
  `--expt-relaxed-constexpr`, `-Xptxas -v` (diagnostics to stdout/stderr).
- Files whose path contains `gemm` or `attn` also get
  `-Xptxas --register-usage-level=6`, except `decode_global_i8_fast12.cu`,
  which gets `--register-usage-level=5` (0 spills vs 16 B at 6). Today this
  covers every `cuda/attn/*.cu` and every `cuda/gemm/*.cu`; the path-based
  check is required so units like `cuda/attn/decode_gqa16.cu` are covered.
  Those units additionally get
  `-static-global-template-stub=false`, so explicit template
  instantiations in the defining units emit external-linkage host stubs
  for `dispatch.cu`. On normal builds, `build.rs` emits
  `cargo:warning=CUDA incremental build: <N> up-to-date, <M> compiling`.
- Editing `cuda/glimmer_common.cuh` invalidates all 41 `.cu` stamps and
  triggers a full CUDA rebuild.
- `GLIMMER_CHECK_ONLY=1` skips all `nvcc` work (still emits rerun directives).
- Zero register spills (`lmem == 0`) is the target on hot decode/attention
  kernels; `-Xptxas -v` output is the evidence. Do not trade spills for
  silent fallbacks or slower paths.

## Modularity

Single concern per file; soft target ~500 lines, warn > 700, hard fail > 1,000
unless waived below. Enforced by `python -I scripts/check_hygiene.py`.

## WAIVE — pre-existing monoliths (split, do not grow)

WAIVE: cuda/iq/iq_tables.cuh — pure static __device__ lookup tables (block-kind IDs and grid LUTs, no kernel logic); splitting would fragment table data only.

## Verification

```bash
python -I scripts/check_hygiene.py --cuda-only
cargo build --release
```

Verify kernel changes with `glimmer-forge selftest` on target hardware.
