# Glimmer Forge v0.2.0 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three first-class profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Profile 1 (`Q4TC_QE` + `fa8_v2` + Shared-KV Verify):** Adds persistent `128x128` 7-stage `mbarrier` prefill, `fa8_v2` INT8 paged attention, precomputed RoPE tables, interleaved fused GLU with LoRA split path, bounded unrolling with `__ldg` epilogue, single-pass `Q4_K` load/validate, and shared-KV `M=16` long-context verify routing (`10e8c63`: `28.8K` verify decode `72.9 -> 112.3 tok/s`, `step_ms 46.2 -> 33.5 ms`).
- **Profile 2 (`MixedIq` `2,097,152`-Token Unified Pool + WHT-256 INT8 TC Prefill):** Adds native `MixedIq` CUDA/PTX support for all 13 `ISTA GSQ-RCO IQ3_XXS` block kinds, native non-uniform `Q4_K` ISTA DFlash-2 drafting, `__ldg()` LUT layout, `dp4a` + shared-grid `M=1` GEMV, and single-pass SMEM WHT-256 `INT8` Tensor Core prefill (`320fa32`, `0` register spills): `10K` cold prefill `775.9 -> 2,395.3 tok/s` (`3.09x`), `92K` `729.2 -> 2,152.8 tok/s` (`2.95x`), `28K` HTTP `2M` serve `417.6 -> 1,847.4 tok/s` (`4.42x`), paired KLD `0.000018` (`235/235` `top1=1.0`).
- **Profile 3 (Abliterated + LoRA):** Adds `--lora-scaled` (`r=1/16/32`) split-path fused LoRA support verified at `rel_l2 <= 0.00024` and `spec-bench` `EXACT_MATCH=true` (`214.6 tok/s`, `765.8 tok/s` burst).
- **Correctness, Observability & Zero-Fallback Guards:** Implements OpenAI `logprobs`/`top_logprobs` audited against streaming/verify alignment, reserves decode KV headroom on admission, isolates single-sequence KV OOM, swaps DFlash out during tight-VRAM vision loads, emits `draft_n_accepted` in `timings` and step counters in `/metrics`, and removes silent synthetic/CPU fallbacks.
- **Release Binary (`glimmer-forge.exe`):** `11,872,768` B, SHA-256 `A16BE7334F910F9B915B58B768D9DB5C8FD4B40733F68D82144F6B19AD6C3879`.
- **Release Archive (`glimmer-forge-v0.2.0-win-cu131-sm86.zip`):** `4,949,952` B, SHA-256 `E0765F39EF1F6A058AD4C058006B4BE9625A52FF0CB617342C6E7E081C708F14`.

## Contributors

- **Credit: @plantpalboy ([PR #1](https://github.com/ApatheticMioz/glimmer-forge/pull/1))** for Windows CUDA Toolkit auto-detection (`detect_cuda_root()` / `parse_cuda_version_dir()`) and full-tensor uniform `Q4_K` pre-VRAM preflight validation (adapted in `dfdd0a8`).

## Verification Summary (RTX 3090 24 GB, Windows 11 + WSL Ubuntu)

- **Windows & WSL Verification:** `cargo clippy --release --all-targets -- -D warnings` clean, `40/40` `cargo test --release`, Windows + WSL `selftest` `245 PASS / 0 FAIL` (`16/16` exact graph parity, `max_logit_diff=0.00000`).
- **Profile 1 (`350 W`, Meta INT4 / `UD-Q4_K_XL`):** `10K/25K/90K` cold prefill `3,577.6 / 3,421.7 / 2,936.8 tok/s` (`NIAH=2/2`); `fa8_int8` ON/OFF KLD `0.000178` (`235/235` `top1=1.0`); `production_gate` 5/5 passed; HumanEval `30/30`, GSM8K `29/30`, GPQA-Diamond `27/30` (`16K` cap); OpenCode `18.404 s` (`10` steps, `13` tools, `89.7%` cache hit, `115.84 tok/s`, `3/3` tests); `N=20` `20/20` (`703.41 tok/s` peak); `N=64` `64/64` (`580.44 tok/s` peak, `0` leaks, `0` degenerations).
- **Profile 2 (`262.5 W`, `ISTA GSQ-RCO IQ3_XXS`, `2M` Pool):** `10K/92K` cold prefill `2,395.3 / 2,152.8 tok/s` (`NIAH=2/2`); `28K` HTTP `2M` serve `1,847.4 tok/s` (`22,551 MiB` used / `1,772 MiB` free, `0` spillover); `W8A8` ON/OFF KLD `0.000018` (`235/235` `top1=1.0`); `N=8` `203.84 tok/s`; `sse` + `saturation` passed.
- **Profile 3 (`262.5 W`, `Unbound + Spellbreak F16 LoRA`):** `5/5` capability, `12/12` benign, `1` refusal / `2` empty on `16` harmful; `spec-bench` `214.6 tok/s` (`EXACT_MATCH=true`).
- **End-of-Run Castor Trace Audit:** `7` requests, `92,493` prompt tokens, `69,984` cached (`75.7%` Radix KV hit rate), `4,281` generated tokens in `817` spec steps (`5.24 tok/step`, `21 s` total wall), `2,074 MiB` free VRAM, `0` errors, `0` active/waiting leaks.
