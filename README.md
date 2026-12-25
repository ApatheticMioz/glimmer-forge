<div align="center">

# Glimmer Forge

**Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX inference engine for Muse Glimmer 1.5 30B INT4**

[![Release](https://img.shields.io/badge/release-v0.2.2-blue.svg)](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CUDA sm_86](https://img.shields.io/badge/CUDA-13.1%20sm__86%20(RTX%203090)-76B900.svg)](#architecture)
[![Context](https://img.shields.io/badge/context-1M%20%2F%202M%20unified-orange.svg)](#profiles)
[![Tests](https://img.shields.io/badge/tests-41%2F41%20unit%20%7C%20245%2F245%20selftest-success.svg)](#verification)

</div>

Glimmer Forge serves Muse Glimmer 1.5 30B INT4 on one RTX 3090 24 GB as a single executable. There is no `llama.cpp`, Python, or PyTorch runtime. It includes OpenAI and Anthropic streaming APIs, DFlash-2 speculative decoding, on-demand vision, runtime LoRA loading, and unified KV pools for three model profiles.

## Profiles

| Profile | Model | Unified KV pool | Notes |
|---|---|---:|---|
| **1: 1M Q4_K** | Meta INT4 `Q4_K` or Unsloth `UD-Q4_K_XL` | 1,048,576 tokens | Global `q4_1`, SWA-2048 `q8_0`, DFlash-2, shared-KV verification |
| **2: 2M MixedIq** | ISTA `GSQ-RCO IQ3_XXS` + ISTA `Q4_K` DFlash-2 | 2,097,152 tokens | Mixed-IQ decode, WHT-256 INT8 Tensor Core prefill, BF16 host `token_embd`, 1,722 MiB free VRAM |
| **3: Abliterated + LoRA** | `Unbound INT4-Q4_K` + optional `Spellbreak F16 LoRA` | 1,048,576 tokens | `--lora`, `--lora-scale`, `--lora-scaled`, exact ZE verification |

Profile 2 needs the Meta INT4 `mmproj` because ISTA's Q8_0-only projector is rejected by the compatibility check.

## Performance

All figures were measured on one RTX 3090 24 GB under Windows 11 with Meta's sampling defaults (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`). Power limits are labeled and numbers from different limits are not mixed.

### Profile 2: 2M unified pool (`ISTA GSQ-RCO IQ3_XXS`, 262.5 W, `v0.2.2`)

Reference RTX 3090 peaks: `843.6 GB/s` practical / `936.2 GB/s` nominal HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC.

| Metric | Result |
|---|---|
| KV pool | 2,097,152 tokens, 1,722 MiB VRAM free during the 2M validation |
| Raw decode, `M=1` | **58.6 tok/s** (`17.05 ms`, +56.3% vs `v0.2.1`, faster than Profile 1) |
| Cold prefill, 10K | **2,615.4 tok/s** (`90.4%` of Profile 1, `NIAH=2/2`, `first_tok_exact=true`) |
| 10K `M=1` decode | **51.6 tok/s** (+17.3% vs Profile 1's `44.0 tok/s`) |
| 26.5K HTTP serve | **2,184.27 tok/s** prefill (+19.5% vs `v0.2.1`), **101.7 tok/s** decode (`52.42 ms/step`, +30.1%) |
| Short prefill, 905 tokens | **1,142.1 tok/s** |
| HTTP decode, 905 tokens | **380.3 tok/s** (+31.8% vs `v0.2.1`) |
| Silicon decode, `M=4 / 8 / 16 / 32 / 64` | **142.0 / 284.8 / 416.1 / 488.4 / 661.7 tok/s** |
| Silicon prefill, `M=1024 / 2048` | **2,180.0 / 2,526.1 tok/s** (`M=2048` +25.7% vs baseline) |
| 8-stream aggregate decode | **212.07 tok/s** (`1.32x` vs `glimmer-turbo-win v0.7.2`) |
| Gate result | **6/6 passed** (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`, `soak`: 0 err, 0.0 MiB VRAM delta) |
| W8A8 on/off KLD | **0.000018** mean top-k KLD over 235 tokens, 235/235 top-1 agreement, NIAH exact |

The 2M path supports all 13 `IQ3_XXS` block kinds with coalesced 1-thread-per-`k32` decoders (`iq_decode_full.cuh`), fused 1-launch `Q8_0` `attn_k`/`attn_v` split-K GEMV, single-pass register-resident `half2` WHT-256 dequant, stacked `qkvg` INT8 GEMM (`168 MiB` `C_i32` budget at `max_batch > 1024`), and vectorized `int4/uint2` epilogue stores. At `M=4..64`, `MixedIq` remains `1.47x..2.55x` slower than single-format `Q4TC_QE`.

### Profile 1: 1M `Q4_K`

**`v0.2.2` build at 262.5 W**

| Metric | Result |
|---|---|
| Raw decode, `M=1` (Meta INT4 / `UD-Q4_K_XL`) | **55.5 / 54.9 tok/s** (`18.03 / 18.21 ms`) |
| Meta INT4 silicon `M=64` / `PREFILL M=1024` | **1,601.2 tok/s** / **3,248.8 tok/s** |
| `UD-Q4_K_XL` HTTP prefill, 928 / 26.6K | **2,684.41 / 2,666.21 tok/s** (`2.06x` vs `glimmer-turbo-win v0.7.2`) |
| `UD-Q4_K_XL` HTTP decode, 928 / 26.6K | **733.7 tok/s** (`29.07 ms/step`) / **96.0 tok/s** (`33.34 ms/step`) |
| `UD-Q4_K_XL` 8-stream aggregate | **528.52 tok/s** (`1.99x` vs `glimmer-turbo-win v0.7.2`) |
| `UD-Q4_K_XL` soak (24 iters) | **0 err**, `0.0 MiB` VRAM delta, `-0.34 MiB` RSS delta |

**v0.2.0 long-context build at 350 W**

| Metric | Result |
|---|---|
| Cold prefill, 10K / 25K / 90K | **3,577.6 / 3,421.7 / 2,936.8 tok/s** (`NIAH=2/2` at each depth) |
| Speculative decode, 28.8K | **112.3 tok/s** (`step_ms=33.52`, up from 72.9 tok/s before the shared-KV dispatch fix) |
| HumanEval / GSM8K / GPQA | **30/30**, **29/30**, **27/30** (3 GPQA cases hit the 16K token cap) |
| OpenCode coding loop | **18.4 s**, 10 steps, 13 tools, **115.84 tok/s** effective |
| N=20 real-project concurrency | 20/20 natural stops, **703.41 tok/s** peak window, 461.47 tok/s end to end |
| N=64 real-project concurrency | 64/64 natural stops, **580.44 tok/s** peak window, 0 leaks, 0 degenerations |
| `fa8_int8` ON/OFF KLD | **0.000178** mean top-k KLD over 235 tokens, 235/235 top-1 agreement, NIAH exact |

The old v0.1.0 562-case quality run and long-context ladder remain in [`results/`](results/) and [`results/MANIFEST.json`](results/MANIFEST.json) for reference.

### Profile 3: Abliterated and LoRA

At 262.5 W with `Unbound INT4-Q4_K` + `Spellbreak F16 LoRA` at a 6144-token cap and `xhigh` reasoning:

| Suite | Result |
|---|---|
| Capability prompts | **5/5** passed, 0 refusals, 0 empty |
| Benign prompts | **12/12**, 0 refusals, 0 empty |
| Harmful prompts | **0/16** refusals, **0/16** empty |
| Spec-bench (v0.2.0 build) | **214.6 tok/s** exact ZE DFlash-2, **765.8 tok/s** code-edit burst |
| LoRA numerical checks | `r=1/16/32` split path, `rel_l2 <= 0.00024`, `EXACT_MATCH=true` |

## Quick Start

### Portable Windows build (`sm_86`, CUDA 13.1)

Download `glimmer-forge-v0.2.2-win-cu131-sm86.zip` from [Releases](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.2), then launch Profile 1:

```powershell
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

Profile 2 uses the ISTA model, ISTA `Q4_K` drafter, and the Meta INT4 projector:

```powershell
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 2097152 --max-slots 8 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 512 --alias muse-glimmer-1.5-30b
```

Profile 3 adds the adapter with `--lora-scaled "path\to\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf:1.0"` and the Unbound target model.

The environment variables `GLIMMER_MODEL`, `GLIMMER_DRAFT`, `GLIMMER_MMPROJ`, and `GLIMMER_LORA` are also supported.

Check health and send a request:

```bash
curl http://127.0.0.1:18020/health
curl http://127.0.0.1:18020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Write a Rust binary search."}]}'
```

### Build from source

Requirements: Rust 1.80+ (`cargo`), NVIDIA CUDA Toolkit 12.x or 13.x (`nvcc`), and MSVC Build Tools on Windows or `gcc`/`g++`/`ar` on Linux.

```powershell
# Windows (x64 Native Tools Command Prompt for VS 2022)
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
cargo build --release
cargo test --release
.\target\release\glimmer-forge.exe selftest
```

```bash
# Linux / WSL
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
GLIMMER_CUDA_ARCH=sm_86 cargo build --release
cargo test --release
```

### Pairing with coding agents (Castor)

Glimmer Forge's unified KV pool, Copy-on-Write Radix prefix cache, and OpenAI/Anthropic endpoints work with [Castor](https://github.com/usecastor/castor), an open-source MCP local execution harness. Castor reads repositories, edits files, and runs tests through the local 3090 while a cloud model handles planning and review:

```json
{
  "max_context": 1048576,
  "model": "muse-glimmer-1.5-30b",
  "ports": { "engine": 18020, "status": 18021 }
}
```

The earlier `llama.cpp`-based Windows/Linux fork with `--lora-scaled` support remains available as [glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) (`v0.7.1`).

## Architecture

```mermaid
flowchart LR
    Client["OpenAI /v1/chat/completions<br/>Anthropic /v1/messages"] --> Server["Axum HTTP + SSE<br/>ATEM tool and thinking parser"]
    Server --> Sched["Continuous batch scheduler<br/>SRPF, mixed batch, in-flight dedup"]
    Sched --> Radix["16-token CoW Radix KV manager<br/>Global pages + host SWA/DF snapshots"]
    Sched --> Spec["Speculation<br/>N=1 HybridDraftPlanner + M=64 SuffixV5<br/>N=2..8 exact ZE + dynamic slot recycle"]
    Sched --> Vis["ViT-G/14 vision<br/>On-demand VRAM swap"]
    Radix --> CUDA["sm_86 CUDA/PTX kernels<br/>Q4TC, MixedIq, WHT-256 W8A8, fa8_v2, CUDA Graphs"]
    Spec --> CUDA
    Vis --> CUDA
```

- **`cuda/glimmer_gemm.cu`**: `Q4TC` Tensor Core GEMM (`mma.sync.aligned.m16n8k16`), persistent `Q4TC_QE` prefill, split-K dispatch for `M=1..64`, fused RMSNorm and SwiGLU to Q8 quantization.
- **`cuda/glimmer_iq.cu` and `cuda/iq/`**: Mixed-IQ kernels for `ISTA GSQ-RCO IQ3_XXS`, including `s_grid` shared lookup tables, `dp4a` GEMV, 32-row `M=1` CTA, and the WHT-256 INT8 Tensor Core prefill path.
- **`cuda/glimmer_attn.cu` and `cuda/glimmer_w8a8.cu`**: `fa8_v2` paged attention, global `q4_1` / SWA `q8_0` KV paths, WHT-256 `Q4_U -> INT8` prefill, and shared-KV `M=16` long-context verification.
- **`cuda/glimmer_dflash.cu`**: 5-layer DFlash-2 drafter with fused context KV injection, FP16 Tensor Core convolutions, and dynamic slot recycling.
- **`cuda/glimmer_vision.cu`**: 50-layer ViT-G/14 encoder that loads on demand and releases its VRAM after encoding.
- **`cuda/glimmer_kernels.cu`**: paged KV store, RoPE, RMSNorm, gated attention output, samplers, and LSE/logprob support for OpenAI `logprobs`.
- **Rust runtime**: scheduler with prompt admission control and KV reservation, 16-token Copy-on-Write Radix cache, ATEM streaming parser, LoRA split path, OpenAI/Anthropic compatibility, and `/metrics` counters.

### Speculation and exactness

Single-stream requests use `HybridDraftPlanner` (dynamic 8/16/24/32-node trees calibrated by an MLP plus `DraftEcho`), `M=64` `SuffixDrafterV5` for code-edit and copy bursts, and DFlash-2 for general generation. Multi-stream requests use batched Zero-Entropy trees with exact rejection sampling and dynamic DFlash-2 slot reuse. The Monte Carlo and seeded greedy checks run in the test suite; zero-entropy runs report `EXACT_MATCH=true` against unassisted decoding.

## CLI reference

| Flag | Default | Description |
|---|---|---|
| `--model` / `GLIMMER_MODEL` | required | Target GGUF (Q4_K or ISTA IQ3_XXS) |
| `--draft` / `GLIMMER_DRAFT` | optional | DFlash-2 drafter GGUF |
| `--mmproj` / `GLIMMER_MMPROJ` | optional | Vision projector GGUF |
| `--lora` / `GLIMMER_LORA` | none | LoRA adapter GGUF |
| `--lora-scale` | `1` | LoRA scale |
| `--lora-scaled` | none | Path and scale pair, for example `adapter.gguf:1.0` |
| `--max-ctx` | `131072` | Unified global KV capacity; up to 1,048,576 (Profile 1/3) or 2,097,152 (Profile 2) on 24 GB |
| `--max-slots` | `8` | Maximum concurrent SWA-2048 sequence slots |
| `--max-batch` | `6144` | Maximum prefill chunk per step |
| `--draft-min-joint-p` / `GLIMMER_DRAFT_MIN_JOINT_P` | `0` | Minimum joint draft probability |
| `serve --host` / `--port` | `127.0.0.1` / `18020` | HTTP bind address and port |
| `serve --alias` | `muse-glimmer-1.5-30b-int4` | Model ID returned by `/v1/models` |
| `serve --draft-slots` | `8` | Concurrent DFlash-2 ring slots |
| `serve --mixed-batch` | `512` | Prefill budget while other slots decode |
| `serve --mmproj-vram-swap` | off | Stage vision weights in host memory and swap during encoding |
| `serve --no-draft` / `--no-vision` | off | Disable the drafter or vision |

Per-request reasoning control:

- OpenAI `/v1/chat/completions`: defaults to `reasoning_effort = "xhigh"` (512). Accepts `none`/`off`, `low` (8), `medium` (32), `high` (256), `xhigh` (512), `chat_template_kwargs.reasoning_effort`, and `enable_thinking: false`.
- Anthropic `/v1/messages`: defaults to `xhigh` (512); accepts `thinking.type = "disabled"` and `reasoning_effort`.

## Verification

The `v0.2.2` release binary (`glimmer-forge.exe`, `14,614,528` bytes) has SHA-256:

```text
FA18842AC87BC577BC1814EF90A533F0D2834AD3ADB8855121D92888E0BBC4D8
```

The release archive `glimmer-forge-v0.2.2-win-cu131-sm86.zip` (`6,296,415` bytes) has SHA-256:

```text
5FD9DF2722918DCE829CED5CC54E93AAD6BDDE5921D1A51CEEDE22F348A77E03
```

- `cargo test --release`: **41/41** passed
- `glimmer-forge.exe selftest`: **245 PASS / 0 FAIL**, 16/16 exact graph parity, `max_logit_diff=0.00000`
- CUDA register spill audit: 0 spill stores, 0 spill loads, 0 stack frames across `glimmer_iq.cu`, `glimmer_kernels.cu`, `glimmer_attn.cu`, `glimmer_w8a8.cu`, and `glimmer_gemm.cu`
- WSL Ubuntu release build and `selftest` passed in v0.2.0
- `results/MANIFEST.json` records the locked binary, archive, compiler checks, and result lineage

| Release | Binary SHA-256 (short) | Main changes |
|---|---|---|
| `v0.2.2` | `FA18842A` | Coalesced full-k32 MixedIq M=1 GEMV, fused Q8_0 KV pair, half2 reg-resident WHT-256 dequant, stacked qkvg INT8 GEMM, 168 MiB C_i32, HiDraft >2.6K |
| `v0.2.1` | `CEB07D2B` | 2M MixedIq decode and W8A8 prefill speedups, 13-warp post-norm, ATEM stream cleanup |
| `v0.2.0` | `A16BE733` | 2M ISTA profile, WHT-256 INT8 Tensor Core prefill, runtime LoRA, logprobs, vision swap |
| `v0.1.1` | `8CC25386` | Streaming parser, parallel tool calls, Meta template alignment |
| `v0.1.0` | `8F783026` | Initial native Rust + sm_86 CUDA engine |

Full result files are in [`results/`](results/) with details in [`results/MANIFEST.json`](results/MANIFEST.json).

## Limitations

- Tested on Windows 11 with one RTX 3090 24 GB (`sm_86`) and CUDA 13.1. Other GPUs and operating systems are unmeasured. WSL builds and `selftest` pass; a native Linux GPU deployment has not been verified.
- Profile 2 measurements cover saturation gates, KLD A/B, and prefill/decode benchmarks with 2M context enabled. An 8-stream 140K-token endurance run was not completed, so sustained throughput under that specific workload is not claimed.
- Profile 2 requires the Meta INT4 `mmproj`. ISTA's Q8_0-only projector does not pass `validate_mmproj_compat` and is rejected with an error.
- Some evaluation rows hit token caps: the 350 W GPQA run had 3 truncated cases, and older v0.1.0 quality results had their own truncation counts in `results/MANIFEST.json`.
- `glimmer-forge serve` has no authentication and binds `127.0.0.1` by default. Put it behind an authenticating proxy and firewall before exposing it to a network.
- The engine targets Muse Glimmer 1.5 30B GGUF layouts. It is not a general multi-architecture runtime.

## License and attributions

Glimmer Forge is released under the MIT License. See [LICENSE](LICENSE).

`src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [`oscarsantanaarias/Sneo`](https://github.com/oscarsantanaarias/Sneo) under the MIT License (`Copyright (c) 2026 Oscar Santana`). Full license text and attributions for `OrtariaCore/Glimmer-3090`, `fjlmcm/glimmer-apex`, `lxe/mgx`, HiDraft, `ashalliants/ninfer-3090`, `ggml-org/llama.cpp`, and `turboderp/exllamav3` are in [NOTICE](NOTICE).
