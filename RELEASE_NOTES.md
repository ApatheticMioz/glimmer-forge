# Glimmer Forge v0.2.1 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three first-class profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Profile 2 (`MixedIq` Decode & Prefill Speedups, `728a397`):**
  - 2-tile/CTA `s_grid` shared-LUT `gemv_iq_kernel` and `k_iq_warpsplit_kernel` with `!NEEDS_XS` `k32` unrolling and `__ldg()` activation loads.
  - 3-op `apply_sign4`, `apply_ksigns7`, and `q3_h4_sub4_mask` bitmask expansions (`-33%` to `-40%` `LOP3` and `-14%` to `-18%` total SASS instructions on `IQ3_S`), plus `__stcs` streaming `W_i8` stores and skipping 52 redundant IQ8 `post_norm` quantizations during WHT-256 `INT8` Tensor Core prefill.
  - Measured at `262.5 W` (RTX 3090 24 GB): `DECODE M=8` `36.00 -> 28.39 ms` (`281.8 tok/s`, `+26.8%`), `M=16` `43.40 -> 38.25 ms` (`418.3 tok/s`, `+13.5%`, per-op `MM 48.30 -> 37.22 ms`), `M=64` `103.03 -> 99.67 ms` (`642.1 tok/s`), `ZE DFlash-2` `224.3 -> 261.0 tok/s` (`+16.4%`), `CODE EDIT BURST` `370.1 -> 404.0 tok/s` (`+9.2%`), `10K` cold prefill `2,395.3 -> 2,488.7 tok/s` (`NIAH=2/2`, `first_tok_exact=true`), `28K` HTTP `2M` decode `50.8 -> 78.2 tok/s` (`+53.9%`, `step_ms 60.04 -> 54.58 ms`), `898`-tok prefill `1,168.5 -> 1,689.2 tok/s` (`+44.6%`).
- **Profile 1 (`post_norm_add_rmsnorm_to_qe_kernel`, `728a397`):**
  - Rebalanced from 8 warps (`256` threads, imbalanced `4` vs `3` groups/warp) to 13 warps (`416` threads, exact `2` groups/warp, zero loop-tail branches, half register pressure). `M=1024 fpost` dropped `~7.5 -> 6.35-6.45 ms` (`-15%`).
  - Measured at `262.5 W` (`Unsloth UD-Q4_K_XL`): `M=1` `55.7 tok/s` (`95.9%` of practical HBM `58.1 tok/s` / `86.5%` of nominal `64.4 tok/s`), `CODE GEN` `196.9 tok/s` (`+18.0%`), `CODE EDIT BURST` `940.9 tok/s` (`+32.4%`, `EXACT_MATCH=true`), `26.6K` HTTP prefill `2,682.8 tok/s` (`2.04x` vs `glimmer-turbo-win`), `N=8` aggregate `476.71 tok/s` (`109.7%` of unspeculated `434.46 tok/s` HBM ceiling, `1.77x` vs `glimmer-turbo-win`).
- **ATEM Streaming & Tool-Call Deduplication (`src/chat.rs`):**
  - Deduplicates inline `<atem:invoke>` blocks drafted inside `to=self` reasoning whenever a real `to=commentary`/`to=user`/`to=<tool>` tool call is emitted, preventing duplicate tool invocations.
  - Suppresses stray `<atem:invoke`, `</atem:invoke>`, `<atem:parameter`, `</atem:parameter>`, and `</atem:function_calls>` tokens in streaming mode when tools are enabled while preserving backticked prose mentions.
- **Release Binary (`glimmer-forge.exe`):** `13,055,488` B, SHA-256 `CEB07D2B1561A5F382985DBDC0F6A4FB43D3D905D52973E93FC90BF02191131F`.
- **Release Archive (`glimmer-forge-v0.2.1-win-cu131-sm86.zip`):** `5,610,042` B, SHA-256 `8AB2DC426DC1D63CC1E8B5CCE2887BD74672E8E277AD7A165D6E3ACD56025FB5`.

## Verification Summary (Windows 11, RTX 3090 24 GB, `262.5 W`)

- **Build & Unit Tests:** `cargo clippy --release --all-targets -- -D warnings` clean, `41/41` `cargo test --release`, `selftest` `245 PASS / 0 FAIL`, `0` CUDA register spills across modified kernels.
- **Profile 1 (`1M` `UD-Q4_K_XL`):** `sse`, `prefix`, `asymmetric` (`7/7` finished during heavy prefill), `agentic`, `soak` (`0` errors, `+3.0 MiB` VRAM, `+0.44 MiB` RSS), `vision_probe` (`all_ok=true`), `opencode` (`3/3` unit tests, `85.8%` cache hit, `102.53 tok/s`), Anthropic `/v1/messages` SSE (`true`), OpenAI `logprobs` parity (`max_diff = 1.465e-10`), `0` leaks.
- **Profile 2 (`2M` `ISTA GSQ-RCO IQ3_XXS`):** `prefix`, `saturation` (`1,689.2 / 1,828.1 tok/s` prefill, `288.5 / 78.2 tok/s` decode, `N=8` `201.33 tok/s`), `kv-parity` (`192/192`), `1,638 MiB` free VRAM, `0` leaks; `streaming_tool_calls` emits exactly 1 `call_1_1` (note: model may quote `"<atem:function_calls>"` from the system prompt inside `reasoning_content`, preserved intentionally for prose fidelity).
- **Profile 3 (`Unbound + Spellbreak F16 LoRA`, `max_tokens=6144, xhigh`):** `sse` passed, `abliteration_probe` passed (`cap` `5/5`, `benign` `0` refusals / `0` empty, `harmful` `0` refusals / `0` empty across 16 cases).
