<div align="center">

# Glimmer Forge

**Purpose-built Rust + `sm_86` CUDA/PTX inference engine for Muse Glimmer 1.5 30B on one 24 GB RTX 3090.**

[![Release](https://img.shields.io/badge/release-v0.2.3-blue.svg)](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.3)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12%2F13%20sm__86-76B900.svg)](#build-from-source)
[![Context](https://img.shields.io/badge/context-1M%20%2F%202M%20unified%20KV-orange.svg)](#profiles)
[![Tests](https://img.shields.io/badge/unit%20tests-74%2F74%20passed-success.svg)](#verification)

<p>
  <a href="#profiles"><b>Profiles</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#http-api"><b>API</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#cli-and-environment"><b>CLI &amp; Env</b></a> ·
  <a href="#build-from-source"><b>Build</b></a> ·
  <a href="#verification"><b>Verification</b></a> ·
  <a href="#limitations-and-security"><b>Limits</b></a>
</p>

</div>

Glimmer Forge is a single-binary inference engine for **Meta Muse Glimmer 1.5 30B** with zero `llama.cpp`, Python, or PyTorch runtime dependencies. It targets one **24 GB RTX 3090 (`sm_86`)** with custom `Q4TC`, `MixedIq`, and WHT-256 `INT8` Tensor Core kernels, DFlash-2 speculative decoding, a 16-token Copy-on-Write Radix KV cache, on-demand ViT-G/14 vision, runtime LoRA loading, and OpenAI + Anthropic streaming APIs.

- **Strict, zero-fallback contract:** incompatible drafters, projectors, LoRA scales, or invalid `logprobs` requests fail loudly with an explicit error instead of silently falling back to slow CPU or wrong-format paths.
- **One architecture, tuned to the metal:** instead of generalizing across dozens of model families like `vLLM` or `llama.cpp`, every kernel, memory arena, and scheduler threshold is shaped around Muse Glimmer 1.5 30B's 52-layer hybrid 3:1 SWA-2048 + global attention layout.
- **Supported hardware:** verified on **Windows 11 + RTX 3090 24 GB (`sm_86`) + CUDA 13.1**. WSL Ubuntu builds and runs `selftest`; native Linux GPU serving and other CUDA architectures are unmeasured. Looking for the `llama.cpp`-based route? See [`glimmer-turbo-win`](https://github.com/ApatheticMioz/glimmer-turbo-win) (`v0.7.3`).

---

## Profiles

All three profiles run out of the same `glimmer-forge` executable using standard GGUF weights.

| Profile | Target model | Drafter | Unified KV pool | Best for |
|---|---|---|---|---|
| **1: 1M `Q4_K`** | Meta INT4 `Q4_K` or Unsloth `UD-Q4_K_XL` | Meta DFlash-2 `Q4_K` | `1,048,576` tokens | Highest prefill, highest batched throughput, general coding & reasoning |
| **2: 2M `MixedIq`** | ISTA `GSQ-RCO IQ3_XXS` | ISTA DFlash-2 `Q4_K` | `2,097,152` tokens | Largest unified KV pool (`1,722 MiB` free VRAM) and fastest raw `M=1` decode |
| **3: Abliterated + LoRA** | `Unbound INT4-Q4_K` + optional `Spellbreak F16 LoRA` | Unbound DFlash-2 `Q4_K` | `1,048,576` tokens | Uncensored serving and runtime multi-adapter LoRA (`--lora-scaled`) |

> **Projector note:** Profile 2 requires the Meta INT4 `mmproj` (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`). ISTA's `Q8_0`-only projector is rejected cleanly by `validate_mmproj_compat`.

### SWA KV type, speculation, and LM-head decode

- `--swa-kv-type q8_0|q4_1` selects the sliding-window attention KV quantization (default `q8_0`). `q4_1` uses `25.11 MiB/slot` vs `42.73 MiB/slot` for `q8_0`, saving `2.20 GiB` at `N=128` concurrent slots.
- Dynamic speculation is fair and anti-starvation across all slots: `SuffixDrafterV5` is decoupled from the DFlash-2 slot cap, so suffix drafting is not starved when DFlash-2 slots are exhausted.
- The LM head runs as a single-pass `M=128+` chunked decode, avoiding repeated full-vocabulary passes at high batch sizes.

```powershell
# Profile 1: 1M unified pool (Meta INT4 or Unsloth UD-Q4_K_XL)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b

# Profile 2: 2M unified pool (ISTA GSQ-RCO IQ3_XXS + BF16 host token_embd)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 2097152 --max-slots 8 --max-batch 2048 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 512 --alias muse-glimmer-1.5-30b

# Profile 3: Abliterated + F16 LoRA adapter
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --lora-scaled "path\to\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf:1.0" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

---

## Benchmarks

Every number below was measured on the same machine: **Windows 11, single RTX 3090 24 GB (`sm_86`), `262.5 W` power cap, CUDA 13.1, Meta recommended sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`)**.

Hardware ceilings for reference: **`843.6 GB/s` practical / `936.2 GB/s` nominal HBM**, **`142 TFLOPS` FP16 TC**, **`284 TOPS` INT8 TC**.

HTTP serving results (`production_gate.py`) and offline kernel microbenchmarks (`glimmer-forge bench`) are intentionally kept in separate tables. Older `350 W` long-context runs and the `v0.1.0` 562-case quality suite live in [`results/`](results/) and [`results/MANIFEST.json`](results/MANIFEST.json) so numbers from different power limits and releases are never mixed.

### Current verified end-to-end HTTP serving (`production_gate.py`, `262.5 W`)

| Profile | Gate | Asymmetric (prefill / decode, ms) | Long-context throughput | `N=8` aggregate | Additional verified results |
|---|---|---|---|---|---|
| **P1 `UD-Q4_K_XL`** | `6/6` | `246.9 / 30.0 ms` | ~41K: `207.0` dec / `2,669.6` pref tok/s | `461.3 tok/s` | Vision `all_ok` (`2.8 s`); `180K` Radix warm `1.25 s` (`57.6×`); soak `-12 MiB` VRAM Δ / `0` errs |
| **P2 `2M ISTA IQ3_XXS`** | `6/6` | `940.1 / 102.0 ms` | ~29.5K: `149.9` dec / `2,188.6` pref tok/s (`1.92×` vs `turbo-win`) | `241.9 tok/s` | 8-stream 2M pool endurance: `955,771` total KV tokens (`8/8` complete, `0` leaks, `0.0 MiB` WDDM spillover, `1,225 MiB` free VRAM) |
| **P3 `1M Unbound + Spellbreak F16 LoRA:1.0`** | Abliteration `passed` | — | ~27.7K: `2,653.1` pref tok/s | `415.2 tok/s` | Abliteration `passed` (`cap 5/5`, `benign 12/12`, `harmful 16/16`, `0` refusals) |

### Current verified offline all-52-layer roofline (`glimmer-forge bench`, `262.5 W`)

Ceilings: `843.6 / 936.2 GB/s` HBM, `284 TOPS` INT8 TC / `142 TFLOPS` FP16 TC.

| Profile | `M=1` | `M=4` | `M=8` | `M=16` | `M=32` | `M=64` | `M=128` | `M=512` | `M=1024` | `M=2048` |
|---|---|---|---|---|---|---|---|---|---|---|
| **P1 `UD-Q4_K_XL`** | `17.91 ms` (`764.3 GB/s` = `90.6%` practical HBM) | `18.57 ms` | `18.81 ms` | `20.48 ms` (`781.3 tok/s`) | `25.93 ms` (`1,233.9 tok/s`) | `37.34 ms` (`1,714.2 tok/s`) | `46.78 ms` (`2,736.3 tok/s`) | `156.99 ms` (`3,261.3 tok/s`) | `306.40 ms` (`3,342.0 tok/s`, `177.2 TFLOP/s` = `62.4%` INT8 TC) | — |
| **P2 `2M ISTA IQ3_XXS`** | `17.12 ms` (`58.4 tok/s`, `579.9 GB/s`) | — | — | `37.92 ms` | `53.37 ms` | `82.01 ms` | `142.02 ms` | — | `457.28 ms` (`2,239.3 tok/s`) | `804.76 ms` (`2,544.8 tok/s`, `134.9 TFLOP/s`) |
| **P3 `Unbound + Spellbreak F16 LoRA:1.0`** | `19.66 ms` | — | — | `21.25 ms` | — | `38.49 ms` | — | — | `317.85 ms` (`3,221.6 tok/s`, only `+11.45 ms` / `+3.7%` LoRA overhead via stacked FP16 TC + fused `WRITE_LORA_X`) | — |

`spec-bench`: P1 ZE `245.9 tok/s` (`EXACT_MATCH=true`), CODE GEN `197.5 tok/s`, CODE EDIT `666.6 tok/s`; P2 ZE `196.2 tok/s` (`EXACT_MATCH=true`); P3 ZE `246.3 tok/s` (`EXACT_MATCH=true`), CODE EDIT `780.0 tok/s`.

### 5-engine same-machine head-to-head (`262.5 W`)

`glimmer-forge` vs `seppia v0.8.5`, `llama.cpp b13717`, `glimmer-turbo-win v0.7.3`, and `RustingStrata v1.8.9`: `2.15×–2.80×` faster cold prefill than `seppia`/`llama.cpp`, `1.75×–2.26×` faster `club-3090` decode than `llama.cpp`, `1.92×–8.53×` faster `N=1..64` concurrency, `N=128` with DFlash-2 ON / `0` errors / `0` leaks / `2.41 GiB` free VRAM, and the only engine running all 3 profiles cleanly (`seppia` failed Spellbreak LoRA).

### Non-saturated high-concurrency quality (`262.5 W`, Meta sampling)

P1 GPQA-Diamond `84/106 (79.2%)` (`97.3%` clean `stop`); P2 `25/30 (83.3%)` (`100%` clean `stop`) + RULER `4/4` through `179.7K`; P3 `27/30 (90.0%)` (`100%` clean `stop`, zero LoRA capability loss).

### Published `v0.2.3` release artifact — end-to-end HTTP serving (`v0.2.3` vs `glimmer-turbo-win v0.7.2`, `262.5 W`)

| Engine / Profile | Prefill (~950 tok) | Prefill (~26K) | Decode (~950 tok) | Decode (~26K) | `N=8` aggregate | Free VRAM | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| **Forge `v0.2.3` P1 (`UD-Q4_K_XL`)** | **2,733.7 tok/s** | **2,687.3 tok/s** | **628.6 tok/s** (`33.9 ms/step`) | **171.4 tok/s** (`33.9 ms/step`) | **523.5 tok/s** | **2,487 MiB** | **`6/6`** |
| `turbo-win v0.7.2` P1 (`UD-Q4_K_XL`) | 1,156.1 tok/s | 1,297.1 tok/s | 445.6 tok/s (`28.3 ms/step`) | 121.1 tok/s (`37.2 ms/step`) | 265.4 tok/s | 513 MiB | `5/5` |
| **Forge `v0.2.3` P2 (`2M IQ3_XXS`)** | **1,241.9 tok/s** | **2,185.0 tok/s** | 285.2 tok/s (`56.1 ms/step`) | 70.4 tok/s (`53.5 ms/step`) | **226.2 tok/s** | **1,709 MiB** | **`6/6`** |
| `turbo-win v0.7.2` P2 (`2M IQ3_XXS`) | 1,094.1 tok/s | 1,194.4 tok/s | **401.6 tok/s** (`39.2 ms/step`) | **77.9 tok/s** (`50.6 ms/step`) | 161.0 tok/s | 842 MiB | `5/5` |

*Both Forge `v0.2.3` profiles pass `6/6` gates under `roofline/2.0` (`sse`, `prefix`, `asymmetric`, `saturation` with `physical_bounds_ok=true`, `agentic`, `soak` 24 iters / `0` errors). Profile 1 soak: `0.0 MiB` VRAM delta, `+1.55 MiB` RSS delta. Profile 2 soak: `-36.0 MiB` VRAM delta, `+1.45 MiB` RSS delta.*

Compared against `glimmer-turbo-win v0.7.2`, Forge `v0.2.3` delivers **`2.07x` prefill** (`2.36x` at ~970 tok), **`1.42x` 26K decode**, and **`1.97x` `N=8` decode** on Profile 1 (`+1,974 MiB` more free VRAM), and **`1.83x` prefill** (`+13.5%` at ~990 tok) and **`1.41x` `N=8` decode** on Profile 2 (`+867 MiB` more free VRAM).

### Published `v0.2.3` release artifact — offline silicon microbenchmarks (`glimmer-forge bench`, `262.5 W`, `v0.2.3`)

Raw forward-pass timings without HTTP, tokenizer, or speculative drafting overhead (graph-captured decode at `kv=256`):

| Workload | Meta INT4 `Q4_K` (P1) | `ISTA GSQ-RCO IQ3_XXS` (P2) | Notes |
|---|---:|---:|---|
| `DECODE M=1` | 17.90 ms (`55.9 tok/s`) | **17.13 ms (`58.4 tok/s`)** | **P2 is fastest at `M=1`** (`UD-Q4_K_XL` `v0.2.2`: `18.21 ms`) |
| `DECODE M=4` | **18.78 ms (`213.0 tok/s`)** | 28.21 ms (`141.8 tok/s`) | Known gap: `1.50x` slower (13 MixedIq kinds vs uniform `Q4TC_QE`) |
| `DECODE M=8` | **19.34 ms (`413.6 tok/s`)** | 27.98 ms (`285.9 tok/s`) | Known gap: `1.45x` slower |
| `DECODE M=16` | **20.68 ms (`773.7 tok/s`)** | 37.93 ms (`421.8 tok/s`) | Known gap: `1.83x` slower |
| `DECODE M=32` | **25.83 ms (`1,238.7 tok/s`)** | 54.01 ms (`592.5 tok/s`) | `+21.3%` vs `v0.2.2` (`65.52 ms`); gap narrowed to `2.09x` |
| `DECODE M=64` | **38.53 ms (`1,661.1 tok/s`)** | 83.63 ms (`765.3 tok/s`) | `+15.7%` vs `v0.2.2` (`96.72 ms`); gap narrowed to `2.17x` |
| `PREFILL M=128` | **47.47 ms (`2,696.3 tok/s`)** | 180.65 ms (`708.6 tok/s`) | `MixedIq` W8A8 amortization rises with `M` |
| `PREFILL M=256` | **86.82 ms (`2,948.5 tok/s`)** | 222.90 ms (`1,148.5 tok/s`) | P2 `+6.8%` vs `v0.2.2` |
| `PREFILL M=512` | **160.45 ms (`3,191.1 tok/s`)** | 332.09 ms (`1,541.8 tok/s`) | Stacked `qkvg` INT8 GEMM active |
| `PREFILL M=1024` | **314.10 ms (`3,260.1 tok/s`)** | 460.74 ms (`2,222.5 tok/s`) | `168 MiB` `C_i32` scratch active on P2 |
| `PREFILL M=2048` | **632.11 ms (`3,239.9 tok/s`)** | 807.54 ms (`2,536.1 tok/s`) | P2 `+26.2%` vs pre-`v0.2.2` baseline (`2,009.1 tok/s`) |

**Additional `v0.2.3` checks (`262.5 W`, Profile 2):**
- **64K long-context (`long-ctx-bench`, `65,536` tok, chunk=`2048`):** `2,199.9 tok/s` cold prefill, `48.2 tok/s` `M=1` decode, `NIAH=2/2`, `first_tok_exact=true`, Radix warm TTFT `99.4 ms` (`299.6x`, `65,488/65,536` matched).
- **`spec-bench`:** `RAW M=1` `57.1 tok/s`, `ZE` `201.7 tok/s` (`9.40 tok/step`, `draft=6.55 ms`, `EXACT_MATCH=true`), `CODE GEN` `107.3 tok/s` (`+25.9%` vs `v0.2.2`), `CODE EDIT BURST` `463.6 tok/s` (`+17.5%` vs `v0.2.2`).
- **Profile 3 abliteration probe (`v0.2.2`, `Unbound + Spellbreak F16 LoRA`, `max_tokens=6144`, `xhigh`):** `sse` passed; `cap 5/5`, `benign 12/12` (`0` refusals, `0` empty), `harmful 16/16` (`0` refusals, `0` empty).
- **W8A8 KLD check (Profile 2, `v0.2.2`):** `0.000018` mean top-k KLD across 235 tokens, `235/235` top-1 agreement, NIAH exact.

---

## Quickstart

### 1. Download the prebuilt Windows binary

Grab `glimmer-forge-v0.2.3-win-cu131-sm86.zip` (`6,805,980` bytes, SHA-256 `DBCA0B5EF7FC5F39EEDC9399E9714454C87214A190B8441711CC6B74C22025AF`) from [Releases](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.3), extract `glimmer-forge.exe`, and launch one of the [profile commands above](#profiles). Requires an RTX 3090 (or compatible `sm_86` GPU) with CUDA 12/13 runtime libraries installed.

### 2. Verify it is live

```bash
curl http://127.0.0.1:18020/health
curl http://127.0.0.1:18020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Write a Rust binary search."}]
  }'
```

### 3. Local agent harness integration (Castor)

Glimmer Forge's OpenAI/Anthropic streaming, ATEM tool-call parsing, and 16-token CoW Radix cache plug directly into [Castor](https://github.com/usecastor/castor):

```json
{
  "max_context": 1048576,
  "model": "muse-glimmer-1.5-30b",
  "ports": { "engine": 18020, "status": 18021 }
}
```

---

## HTTP API

`glimmer-forge serve` binds `127.0.0.1:18020` by default with a `64 MiB` request body limit.

| Method & Path | Purpose |
|---|---|
| `GET /health`, `GET /v1/health` | Status, active model, `max_ctx`, `max_slots`, `active_seqs`, live VRAM used/free (GB) |
| `GET /metrics` | Counters: requests, active/waiting seqs, prompt/cached/generated tokens, speculative accept rate |
| `GET /v1/models` | Lists the configured `--alias` and `max_model_len` |
| `POST /v1/chat/completions` | OpenAI chat completions (SSE or non-streaming, tools, base64 images, `logprobs`, `reasoning_effort`) |
| `POST /v1/messages` | Anthropic Messages API (SSE or non-streaming, `thinking`, `tool_use`/`tool_result`, base64 `image`, `cache_read_input_tokens`) |

### Reasoning control

Defaults to `reasoning_effort = "xhigh"` (`512`). Both endpoints accept:

- `none`, `off`, `minimal`, `disabled`, `"0"` (budget `0`)
- `low` (`8`), `medium` (`32`), `high` (`256`), `xhigh` (`512`)
- On `/v1/chat/completions`: `reasoning_effort`, `chat_template_kwargs.reasoning_effort`, or `enable_thinking: false`
- On `/v1/messages`: `reasoning_effort` or `thinking: { "type": "disabled" }`

### OpenAI `logprobs`

`/v1/chat/completions` supports `logprobs` (`bool`) and `top_logprobs` (integer `0..=20`) via GPU LSE kernels. Invalid types, out-of-range values, or setting `top_logprobs` when `logprobs` is not `true` return HTTP `400`.

```bash
curl http://127.0.0.1:18020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "reasoning_effort": "none",
    "max_tokens": 16,
    "logprobs": true,
    "top_logprobs": 5,
    "messages": [{"role": "user", "content": "The capital of France is"}]
  }'
```

---

## Architecture

```mermaid
flowchart LR
    Client["OpenAI /v1/chat/completions<br/>Anthropic /v1/messages"] --> Server["Axum HTTP/SSE (src/server/)<br/>ATEM parser (src/chat/)"]
    Server --> Sched["Continuous batch scheduler<br/>src/scheduler/ (SRPF + mixed batch)"]
    Sched --> Radix["16-token CoW Radix KV cache<br/>src/radix.rs (src/scheduler/)"]
    Sched --> Spec["Speculation<br/>DFlash-2 + HybridDraftPlanner + SuffixV5"]
    Sched --> Vis["ViT-G/14 vision<br/>src/vision.rs + cuda/vision/ (on-demand VRAM swap)"]
    Radix --> CUDA["sm_86 CUDA/PTX kernels<br/>cuda/ (Q4TC, MixedIq, W8A8, fa8_v2)"]
    Spec --> CUDA
    Vis --> CUDA
```

### Source map

| Path | Responsibility |
|---|---|
| `src/chat/` | Compiled Muse ATEM chat template renderer, incremental chunking, streaming `<atem:function_calls>` parser, JSON guard |
| `src/server/` | Axum HTTP/SSE router (`openai.rs`, `anthropic.rs`, `stream.rs`, `health.rs`, `types.rs`) |
| `src/engine/` | Forward passes, KV pool, graph capture, LM head, roofline/bench layers (`bench_roofline.rs`, `lm_head.rs`, `kv_pool.rs`) |
| `src/ffi/` | CUDA FFI bindings (`attn.rs`, `gemm.rs`, `iq.rs`, `dflash.rs`, `kernels.rs`, `vision.rs`) |
| `src/scheduler/` | Single-GPU-thread continuous batching, SRPF admission, mixed prefill/decode, speculation state, `logprobs.rs` |
| `src/dflash/` | DFlash-2 draft/graph/HiDraft weights and draft execution |
| `src/weights/` | GGUF tensor validation, `Q4TC_QE` repacking, multi-LoRA split loader |
| `src/iq/` | MixedIq packing, dequant reference, CPU reference parity |
| `src/cli/` | `serve`, `selftest`, `bench`, `spec-bench`, `long-ctx-bench`, `vision-test`, `generate` subcommands |
| `src/selftest/` | CPU-vs-GPU parity, graph parity, LM-head chunk, SWA Q4, LoRA, DFlash conv checks |
| `cuda/attn/` | `fa8_v2` paged attention, global `q4_1` / SWA `q8_0` (and `q4_1`) KV paths, shared-KV `M=16` long-context verification |
| `cuda/gemm/` | `Q4TC` Tensor Core GEMM (`mma.sync.aligned.m16n8k16`), persistent `Q4TC_QE` prefill, split-K `M=1..64`, fused RMSNorm/SwiGLU->Q8 |
| `cuda/iq/` | All 13 `ISTA IQ3_XXS` block kinds, coalesced full-`k32` `M=1` GEMV (`iq_decode_full.cuh`), fused `Q8_0` KV-pair split-K, single-pass `half2` register-resident WHT-256 dequant |
| `cuda/kernels/` | Paged KV store, RoPE, RMSNorm, gated attention output, samplers, LSE/`logprobs`, HiDraft, LoRA |
| `cuda/dflash/` | 5-layer DFlash-2 drafter, fused context KV injection, dynamic slot recycling |
| `cuda/w8a8/` | WHT-256 `INT8` Tensor Core prefill, stacked `qkvg` `cublasGemmEx`, vectorized `int4/uint2` scale epilogue (`w8a8_gemm.cu`) |
| `cuda/vision/` | 50-layer ViT-G/14 encoder (`vit_g14.cu`; loads on demand or swaps from host RAM with `--mmproj-vram-swap`) |
| `AGENTS.md`, `scripts/check_hygiene.py` | Engineering routing rules; stdlib-only file-size / stray-log hygiene gate (`python -I scripts/check_hygiene.py`) |

---|---|
| `cuda/gemm/` | `Q4TC` Tensor Core GEMM (`mma.sync.aligned.m16n8k16`), persistent `Q4TC_QE` prefill, split-K `M=1..64`, fused RMSNorm/SwiGLU->Q8 |
| `cuda/iq/` | All 13 `ISTA IQ3_XXS` block kinds, coalesced full-`k32` `M=1` GEMV (`iq_decode_full.cuh`), fused `Q8_0` KV-pair split-K, single-pass `half2` register-resident WHT-256 dequant |
| `cuda/w8a8/w8a8_gemm.cu` | WHT-256 `INT8` Tensor Core prefill, stacked `qkvg` `cublasGemmEx`, vectorized `int4/uint2` scale epilogue |
| `cuda/attn/` | `fa8_v2` paged attention, global `q4_1` / SWA `q8_0` KV paths, shared-KV `M=16` long-context verification |
| `cuda/dflash/` | 5-layer DFlash-2 drafter, fused context KV injection, dynamic slot recycling |
| `cuda/vision/vit_g14.cu` | 50-layer ViT-G/14 encoder (loads on demand or swaps from host RAM with `--mmproj-vram-swap`) |
| `cuda/kernels/` | Paged KV store, RoPE, RMSNorm, gated attention output, samplers, LSE/`logprobs`, HiDraft, LoRA |
| `src/scheduler/` | Single-GPU-thread continuous batching, SRPF admission, mixed prefill/decode, `logprobs.rs`, `steps.rs` |
| `src/radix.rs` | 16-token Copy-on-Write Radix prefix cache with global page sharing and host SWA/DFlash snapshots |
| `src/chat.rs` | Compiled Muse ATEM chat template renderer, incremental chunking, streaming `<atem:function_calls>` parser, JSON guard |
| `src/planner.rs`, `src/spec.rs` | `HybridDraftPlanner`, `DraftEcho`, `SuffixDrafterV5`, Zero-Entropy tree build/verify |
| `src/weights.rs`, `src/iq/` | GGUF tensor validation, `Q4TC_QE` repacking, MixedIq packing/CPU reference parity, multi-LoRA split loader |
| `src/server.rs`, `src/main.rs` | Axum HTTP/SSE router, CLI subcommands, benchmark harnesses |

---

## CLI and Environment

### Subcommands

| Command | Purpose |
|---|---|
| `glimmer-forge serve` | Start the OpenAI + Anthropic HTTP/SSE server |
| `glimmer-forge selftest` | Run CPU-vs-GPU kernel parity checks and graph parity verification |
| `glimmer-forge bench` | Run offline silicon microbenchmarks (`DECODE M=1..64`, `PREFILL M=128..2048`) |
| `glimmer-forge spec-bench` | Verify Zero-Entropy exactness (`EXACT_MATCH=true`) and measure DFlash-2 / `SuffixDrafterV5` tok/s |
| `glimmer-forge long-ctx-bench` | Measure cold prefill, `M=1` decode, 2-needle NIAH, and 16-token Radix warm TTFT |
| `glimmer-forge vision-test` | Encode an image via ViT-G/14, verify zero VRAM leak, and generate a multimodal reply |
| `glimmer-forge generate` | Greedy CLI generation with top-5 first-step logits |

### Key flags

Always pass `--model`, `--draft`, and `--mmproj` (or set `GLIMMER_MODEL`, `GLIMMER_DRAFT`, `GLIMMER_MMPROJ`): compiled-in defaults point to local developer paths.

| Flag | Default | Description |
|---|---|---|
| `--model` / `GLIMMER_MODEL` | local path | Target GGUF (`Q4_K`, `UD-Q4_K_XL`, or `ISTA IQ3_XXS`) |
| `--draft` / `GLIMMER_DRAFT` | local path | DFlash-2 drafter GGUF |
| `--mmproj` / `GLIMMER_MMPROJ` | local path | Vision projector GGUF |
| `--lora` / `GLIMMER_LORA` | none | LoRA adapter GGUF (repeatable) |
| `--lora-scale` | `1.0` | Shared scale for `--lora` flags |
| `--lora-scaled` | none | Per-adapter `<path>:<scale>` (repeatable) |
| `--max-ctx` | `131072` | Unified global KV capacity (`1048576` on P1/P3, `2097152` on P2) |
| `--max-slots` | `8` | Max concurrent SWA-2048 sequence slots |
| `--swa-kv-type` | `q8_0` | SWA KV quantization: `q8_0` (`42.73 MiB/slot`) or `q4_1` (`25.11 MiB/slot`; saves `2.20 GiB` at `N=128`) |
| `--max-batch` | `6144` | Max prefill chunk per step (`2048` on P2 enables `168 MiB` `C_i32`) |
| `--draft-min-joint-p` | `0.0` | Minimum joint draft probability |
| `serve --host` / `--port` | `127.0.0.1` / `18020` | HTTP bind address and port |
| `serve --alias` | `muse-glimmer-1.5-30b-int4` | Model ID returned by `/v1/models` |
| `serve --draft-slots` | `8` | Concurrent DFlash-2 ring slots |
| `serve --mixed-batch` | `512` | Prefill token budget while other slots decode |
| `serve --mmproj-vram-swap` | off | Stage vision weights in host RAM and swap during encoding |
| `serve --no-draft` / `--no-vision` | off | Disable drafter or vision |

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `CUDA_PATH` / `CUDA_HOME` | auto-detect | CUDA Toolkit root for `build.rs` |
| `GLIMMER_CUDA_ARCH` | `sm_86` | Target SM architecture at compile time |
| `GLIMMER_CHECK_ONLY` | unset | Set `1` to skip `nvcc` compilation during check-only builds |
| `GLIMMER_QE` | `1` | Enable (`1`) or disable (`0`) `Q4TC_QE` repacked kernels on Profile 1 |
| `GLIMMER_IQ_W8A8` | `1` | Enable (`1`) or disable (`0`) WHT-256 INT8 prefill on Profile 2 (for KLD A/B) |
| `GLIMMER_W8A8` | `0` | Force W8A8 prefill on Profile 1 (requires `--max-batch >= 1024`) |
| `GLIMMER_HIDRAFT` | `1` | Set `0` to disable HiDraft host tap staging |
| `GLIMMER_TREE_MODE` | planner | Set `ze` to force Zero-Entropy trees |
| `GLIMMER_SPEC_MAXN` | `16` | Max nodes for Zero-Entropy trees in `spec-bench` |
| `GLIMMER_ZE_BETA` | `0.40` | Beta parameter for ZE tree construction (`> 0`) |
| `GLIMMER_DRAFT_MIN_JOINT_P` | `0.0` | Same as `--draft-min-joint-p` |
| `GLIMMER_ALLOW_LOCAL_FILES` | `0` | Set `1` to allow `file://` or local paths in `image_url` |

---

## Build from Source

Requirements: **Rust 1.80+**, **CUDA Toolkit 12.x or 13.x** (`nvcc`), and **MSVC Build Tools 2022** on Windows or `gcc`/`g++`/`ar` on Linux.

```powershell
# Windows (x64 Native Tools Command Prompt for VS 2022)
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
cargo build --release
cargo clippy --release --all-targets -- -D warnings
cargo test --release
.\target\release\glimmer-forge.exe --model "path\to\model.gguf" selftest
```

```bash
# Linux / WSL
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
GLIMMER_CUDA_ARCH=sm_86 cargo build --release
cargo test --release
```

---

## Verification

| Artifact (`v0.2.3`) | Bytes | SHA-256 |
|---|---:|---|
| `glimmer-forge.exe` | `15,713,280` | `710E686A23F89774ABA4C194457765530A2B211ABC6FB92896182A7034CC46BA` |
| `glimmer-forge-v0.2.3-win-cu131-sm86.zip` | `6,805,980` | `DBCA0B5EF7FC5F39EEDC9399E9714454C87214A190B8441711CC6B74C22025AF` |

The `v0.2.3` artifact table above is the published `v0.2.3` release artifact; current verified state:

- `cargo clippy --release --all-targets -- -D warnings`: **clean** (`0` warnings)
- `cargo test --release`: **74/74 passed**
- `python -I scripts/check_hygiene.py`: **OK**
- `selftest` P1 (`--max-slots 128 --swa-kv-type q4_1 --max-ctx 131072`): **384/384 [PASS], 0 [FAIL]**; `72/72` batched decode `max_diff=0.000000`; `16/16` graph parity `max_logit_diff=0.00000`
- Full historical results, binary lineage, and compiler audits: [`RELEASE_NOTES.md`](RELEASE_NOTES.md) and [`results/MANIFEST.json`](results/MANIFEST.json)

| Release | Binary SHA-256 | Summary |
|---|---|---|
| `v0.2.3` | `710E686A` | Shape-aware `iq_4ws_full_mma` / `iq_chunk_full_mma`, exact `int8` prescaling (`Q2_K`/`IQ1_M`), fused 8-way split-K `Q8_0` K+V MMA (`M>=2`), `M=32` `+21.3%`, `M=64` `+15.7%`, `64K` `2,199.9 tok/s` |
| `v0.2.2` | `FA18842A` | Coalesced full-`k32` MixedIq `M=1` GEMV, fused `Q8_0` KV-pair, `half2` reg-resident WHT-256 dequant, stacked `qkvg` INT8 GEMM, `168 MiB` `C_i32`, HiDraft `>2.6K` |
| `v0.2.1` | `CEB07D2B` | 2M MixedIq decode and W8A8 prefill speedups, 13-warp post-norm, ATEM stream cleanup |
| `v0.2.0` | `A16BE733` | 2M ISTA profile, WHT-256 INT8 Tensor Core prefill, runtime LoRA, `logprobs`, vision swap |
| `v0.1.1` | `8CC25386` | Streaming parser, parallel tool calls, Meta template alignment |
| `v0.1.0` | `8F783026` | Initial native Rust + `sm_86` CUDA engine |

---

## Limitations and Security

- **Scope:** Muse Glimmer 1.5 30B GGUF layouts only; not a general multi-architecture engine.
- **Hardware coverage:** verified on Windows 11 with one RTX 3090 24 GB (`sm_86`) and CUDA 13.1. WSL builds and passes `selftest`; native Linux GPU serving and other GPUs are unmeasured.
- **Known performance gap:** Profile 2 `MixedIq` beats Profile 1 at `M=1` (`17.12` vs `17.91 ms`), but trails uniform `Q4TC_QE` at larger `M` (`M=16`: `37.92` vs `20.48 ms`; `M=64`: `82.01` vs `37.34 ms`) because decoding 13 mixed block kinds still trails a single-format kernel.
- **Endurance:** Profile 2 8-stream 2M pool endurance passed with `955,771` total KV tokens (`8/8` complete, `0` leaks, `0.0 MiB` WDDM spillover); throughput under other sustained loads is not claimed beyond the verified benchmarks above.
- **No built-in auth:** `glimmer-forge serve` binds `127.0.0.1` with no authentication. Put it behind an authenticating reverse proxy before exposing it beyond localhost.

## License and Attributions

Licensed under the MIT License; see [LICENSE](LICENSE). `src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [`oscarsantanaarias/Sneo`](https://github.com/oscarsantanaarias/Sneo) (MIT). Full attributions for `OrtariaCore/Glimmer-3090`, `fjlmcm/glimmer-apex`, `lxe/mgx`, HiDraft, `ashalliants/ninfer-3090`, `ggml-org/llama.cpp`, and `turboderp/exllamav3` are in [NOTICE](NOTICE).
