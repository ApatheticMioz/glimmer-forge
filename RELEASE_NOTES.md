# Glimmer Forge v0.2.2 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three first-class profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Profile 2 `M=1` Decode Now Faster Than Profile 1 (`ac1f104`, `a442c6c`):**
  - Added coalesced 1-thread-per-`k32` decoders (`cuda/iq/iq_decode_full.cuh`) for all 10 `[k32*8+r]` MixedIq kinds (`s_grid` shared memory on `IQ3_S`/`IQ3_XXS`/`IQ2_S`, `__ldg` on `IQ2_XS`/`IQ2_XXS`), hoisted `Q4_K` warpsplit (`M=8` `467 -> 768 GB/s`), and fused 1-launch 8-way split-K `gemv_q8_kv_pair_m1_kernel` for `attn_k` + `attn_v` (`Q8_0` across all 52 layers of `ISTA IQ3_XXS`).
  - Removed the slow `M <= 4` `full_k32` branch so `M=2..8` route cleanly to `M <= 8`.
  - Measured at `262.5 W` (RTX 3090 24 GB): `DECODE M=1` (graph) `30.25 -> 17.05 ms` (`58.6 tok/s`, `+56.3%` vs `v0.2.1`'s `37.5 tok/s`), beating both Unsloth `UD-Q4_K_XL` (`18.21 ms`, `54.9 tok/s`) and Meta INT4 (`18.03 ms`, `55.5 tok/s`). At `10K` context, `M=1` decode hit `51.6 tok/s` (`+17.3%` vs Profile 1's `44.0 tok/s`).
- **Parallel IQ8 Quantization & Single-Pass `half2` Register-Resident WHT-256 Dequant (`1538f06`, `a442c6c`):**
  - Rebalanced `embd_lookup_bf16_host_rmsnorm_kernel` and `post_norm_add_rmsnorm_to_iq8_kernel` to 13 warps (`416` threads, exact `2` groups/warp), launched `attn_gate`, `swiglu`, and `quant_half` at 1 warp/group to saturate SMs at `M=1`, and skipped 52 redundant `post_norm` IQ8 quantizations after `ffn_down` when `use_iq_w8a8 == true`.
  - Replaced 3-pass shared-memory `iq_dequant_wht256_to_i8_kernel` with single-pass register-resident `iq_dequant_wht256_h2_reg_kernel` (`-18%..-27%` faster, `0` dynamic `s_row` SMEM), added `s_grid` and `CTA_NT=8` (`33 <= M <= 64`) to `k_iq_chunk_kernel`, and vectorized `w8a8_scale_epilogue_kernel` to `int4/uint2`.
- **Stacked `qkvg` INT8 GEMM, `168 MiB` `C_i32` Budget, and Long-Prompt HiDraft (`d7cbb61`):**
  - Added `glimmer_w8a8_iq_qkvg_matmul` (dequants `q, k, v, g` into `W_i8_scratch[0..8704]` for one `cublasGemmEx(8704, M, 6656)` and one epilogue, saving 156 launches/chunk).
  - Raised `w8a8_c_budget` to `168 MiB` when `max_batch > 1024` (fits `2048 x 19968` FFN gate/up in one `cublasGemmEx`, leaving `1,722 MiB` free VRAM on the `2M` pool).
  - Removed the `prompt_len <= taps_rows` (`2592`) cap in `src/scheduler/mod.rs` so HiDraft activates on prompts longer than `2.6K`.
- **Release Binary (`glimmer-forge.exe`):** `14,614,528` B, SHA-256 `FA18842AC87BC577BC1814EF90A533F0D2834AD3ADB8855121D92888E0BBC4D8`.
- **Release Archive (`glimmer-forge-v0.2.2-win-cu131-sm86.zip`):** `6,296,415` B, SHA-256 `5FD9DF2722918DCE829CED5CC54E93AAD6BDDE5921D1A51CEEDE22F348A77E03`.

## Verification Summary (Windows 11, RTX 3090 24 GB, `262.5 W`)

Reference RTX 3090 hardware peaks: `843.6 GB/s` practical / `936.2 GB/s` nominal HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC.

- **Build & Tests:** `cargo clippy --release --all-targets -- -D warnings` clean, `41/41` `cargo test --release` (`0.93s`).
- **Profile 2 (`2M` `ISTA GSQ-RCO IQ3_XXS`, `--max-batch 2048`, `1,722 MiB` free VRAM):**
  - Full `production_gate.py`: **`6/6` passed** (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`, `soak`: `0` err, `vram_d=0.0 MiB`, `rss_d=+0.48 MiB`).
  - `905`-tok prefill `1,142.1 tok/s`, `26.5K` prefill **`2,184.27 tok/s`** (`+19.5%` vs `v0.2.1`, `1.83x` vs `glimmer-turbo-win v0.7.2`), decode `@905` **`380.3 tok/s`** (`+31.8%`), `@26.5K` **`101.7 tok/s`** (`52.42 ms/step`, `+30.1%`), `N=8` **`212.07 tok/s`** (`1.32x` vs `glimmer-turbo-win v0.7.2`).
  - Silicon bench: `M=1` **`17.05 ms` (`58.6 tok/s`)**, `M=4/8/16/32/64` **`142.0 / 284.8 / 416.1 / 488.4 / 661.7 tok/s`**, `PREFILL M=1024/2048` **`2,180.0 / 2,526.1 tok/s`** (`M=2048` `+25.7%` vs baseline `2,009.1`).
  - `10K` long-context: **`2,615.4 tok/s`** cold prefill (`90.4%` of Profile 1's `2,892.5`), **`51.6 tok/s`** `M=1` decode (`+17.3%` vs Profile 1), `NIAH=2/2`, `first_tok_exact=true`, `RADIX 30.0x`.
  - Remaining honest gap: at `M=4..64`, `MixedIq` decodes across 13 block kinds inside `k_iq_warpsplit_kernel`/`k_iq_chunk_kernel` and remains `1.47x..2.55x` slower than single-format `Q4TC_QE`.
- **Profile 1 (`1M` `UD-Q4_K_XL` and Meta INT4, `1,524 MiB` free VRAM on `UD-Q4_K_XL`):**
  - `UD-Q4_K_XL` `production_gate.py`: `sse`, `prefix`, `asymmetric`, `agentic`, `soak` passed (`0` err, `vram_d=0.0 MiB`, `rss_d=-0.34 MiB`). `928`-tok prefill **`2,684.41 tok/s`**, `26.6K` prefill **`2,666.21 tok/s`** (`2.06x` vs `glimmer-turbo-win v0.7.2`), decode `@928` **`733.7 tok/s`** (`29.07 ms/step`), `@26.6K` **`96.0 tok/s`** (`33.34 ms/step`), `N=8` **`528.52 tok/s`** (`1.99x` vs `glimmer-turbo-win v0.7.2`). Note: `saturation` tripped the older pre-`roofline/2.0` unspeculated `N=8` ceiling (`528.52 > 465.23`), fixed in `roofline/2.0`.
  - Meta INT4 `bench`: `M=1` **`18.03 ms` (`55.5 tok/s`)**, `M=64` **`39.97 ms` (`1,601.2 tok/s`)**, `PREFILL M=1024/2048` **`3,248.8 / 3,224.6 tok/s`**.
- **Profile 3 (`Unbound + Spellbreak F16 LoRA`, `max_tokens=6144, xhigh`):**
  - `sse` passed; `abliteration_probe` passed (`cap` **`5/5`**, `benign` **`12/12`** `0` refusals / `0` empty, `harmful` **`16/16`** `0` refusals / `0` empty).
