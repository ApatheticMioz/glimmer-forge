<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="Glimmer Forge v0.2.5" src="docs/assets/banner-dark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ApatheticMioz/glimmer-forge/releases/latest"><img src="https://img.shields.io/badge/release-v0.2.5-blue.svg" alt="Release v0.2.5"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="#build-from-source"><img src="https://img.shields.io/badge/CUDA-12%2F13%20sm__86-76B900.svg" alt="CUDA 12/13 sm_86"></a>
  <a href="#profiles"><img src="https://img.shields.io/badge/KV-1M%20%2F%202M-orange.svg" alt="1M / 2M KV"></a>
  <a href="#verification"><img src="https://img.shields.io/badge/tests-96%2F96-success.svg" alt="96/96 tests"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/release-CI--attested-0969DA.svg" alt="CI-attested"></a>
</p>

<p align="center">
  <a href="#profiles">Profiles</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="#http-api">API</a> |
  <a href="#architecture">Architecture</a> |
  <a href="#cli-and-environment">CLI &amp; Env</a> |
  <a href="#build-from-source">Build</a> |
  <a href="#verification">Verification</a>
</p>

Glimmer Forge is the #1 best all-around and most resource-efficient engine for Meta Muse Glimmer 1.5 30B on a single RTX 3090. One native Rust + `sm_86` CUDA binary loads standard GGUF weights, runs 1M and 2M unified KV pools with native LoRA and ViT-G/14 vision, keeps WDDM shared GPU spillover flat at `102 MiB`, and serves OpenAI and Anthropic HTTP/SSE APIs.

---

## Profiles

All three profiles run from the same `glimmer-forge` executable with standard GGUF weights.

| Profile | Target model | Drafter | Unified KV pool | Best for |
|---|---|---|---|---|
| 1: 1M Q4_K | Meta INT4 Q4_K or Unsloth UD-Q4_K_XL | Meta DFlash-2 Q4_K | 1,048,576 tokens | General coding and reasoning, high prefill and batch throughput |
| 2: 2M MixedIq | ISTA GSQ-RCO IQ3_XXS | ISTA DFlash-2 Q4_K | 2,097,152 tokens | Largest unified KV pool and fastest raw M=1 decode |
| 3: Abliterated + LoRA | Unbound INT4-Q4_K + optional Spellbreak F16 LoRA | Unbound DFlash-2 Q4_K | 1,048,576 tokens | Abliterated serving and runtime multi-adapter LoRA |

Profile 2 requires the Meta INT4 `mmproj` file (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`). `validate_mmproj_compat` rejects the ISTA Q8_0-only projector with an error.

`--swa-kv-type q8_0|q4_1` selects the sliding-window attention KV quantization, with `q8_0` as the default. `q4_1` uses 25.11 MiB/slot and `q8_0` uses 42.73 MiB/slot, saving 2.20 GiB at N=128 concurrent slots. `SuffixDrafterV5` runs separately from the DFlash-2 slot cap. The LM head runs as a single-pass M=128+ chunked decode.

```powershell
# Profile 1: 1M unified pool (Meta INT4 or Unsloth UD-Q4_K_XL)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 64 --swa-kv-type q4_1 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b

# Profile 2: 2M unified pool (ISTA GSQ-RCO IQ3_XXS)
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

All numbers in this section use Windows 11, one RTX 3090 24 GB (sm_86), 32 GB system RAM, CUDA 13.1, and a 262.5 W power cap. Meta sampling is temperature=1.0, top_p=0.95, top_k=64, and min_p=0.0. RTX 3090 ceilings are 843.6 / 936.2 GB/s HBM, 284 TOPS INT8 TC, and 142 TFLOPS FP16 TC.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
    <img alt="glimmer-forge v0.2.5 RTX 3090 head-to-head and memory efficiency benchmarks" src="docs/assets/benchmarks-dark.svg" width="100%">
  </picture>
</p>

### Table 1: Offline All-52-Layer Roofline (`glimmer-forge bench` and `spec-bench`, 262.5 W)

Measured on `v0.2.5` (`cd2ba62` / `93e73f6`) with unified `uint4` `xq4`, persistent `Q4TC_QE` decode (`M=17..96`), and zero-spill `mbarrier` global `Q4_1` attention.

| Profile | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=512 | M=1024 | M=2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 UD-Q4_K_XL | 18.40 ms | 18.29 ms | 18.66 ms | 20.88 ms | **23.73 ms** (`1,348.8 tok/s`) | **30.45 ms** (`2,101.6 tok/s`) | 48.09 ms | 160.53 ms | 314.61 ms (`3,254.9 tok/s`) | - |
| P2 2M ISTA IQ3_XXS | 17.54 ms | 27.38 ms | 28.32 ms | 37.92 ms | 54.29 ms | 83.68 ms | 144.58 ms | 327.86 ms | 465.88 ms | 804.76 ms |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 19.93 ms | 22.48 ms | 22.61 ms | 21.25 ms | 25.10 ms | **31.57 ms** | 52.53 ms | 162.67 ms | 327.08 ms | - |

`v0.2.5` (`93e73f6`) further trims P1 `M=32`/`M=64` to `23.58` / `30.15 ms` and P3 `M=64` to `31.27 ms` (all-52-layer `glimmer-forge bench`). `M=4/8/16/512/2048` on P2 and `M=4/8/16/512` on P3 are unchanged from `v0.2.4`.

`spec-bench` checks Zero-Entropy exactness and measures draft speedup on `v0.2.5` (`cd2ba62` / `93e73f6`):

| Profile | ZE tok/s | Code Edit tok/s | EXACT_MATCH |
|---|---|---|---|
| P1 UD-Q4_K_XL | **261.2–305.3** | **938.6–1,108.8** | true |
| P2 2M ISTA IQ3_XXS | **199.2** | **487.3** | true |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | **175.7** | **845.3** | true |

### Table 2: Same-Box Head-to-Head (`v0.2.5`, RTX 3090 @ 262.5 W, Windows 11)

Direct measurements on the same machine, power cap, and real Rust/CUDA corpus. Both Forge wins and QEngine raw throughput leads are shown in full.

| Workload | `glimmer-forge v0.2.5` | `QEngine v2.7.0` | `seppia v0.8.5` | `llama.cpp b13717` | Notes |
|---|---:|---:|---:|---:|---|
| `club-3090` Narrative (sampled, Meta INT4) | **200.8 tok/s** | 151.7 tok/s | - | 90.3 tok/s* | Forge `+32%` vs QEngine; `UD` `180.8` / `192.3` greedy |
| `club-3090` Code (greedy / sampled) | 181.8 (UD) / 170.5 (Meta) | **214.3 / 227.0 tok/s** | - | 94.1 / 98.7 tok/s* | QEngine leads single-stream code burst |
| `43.6K` Repo Prefill Wall | **17.2 s** | - | 36.9 s (`2.1×`) | 40.1 s (`2.3×`) | Forge on `UD-Q4_K_XL` |
| `179.6K` Repo Prefill Wall | **88.9 s** | - | 211.1 s (`2.4×`) | 211.3 s (`2.4×`) | Forge on `UD-Q4_K_XL` |
| `480K` Warm Repeat TTFT | **53.3 ms** | 77.6 ms | - | - | Forge `-31%` TTFT |
| `480K` Cold / Warm Decode | 81.0 / 89.8 tok/s | **113.1 / 100.3 tok/s** | - | - | QEngine leads raw long-context decode |
| `900K` Cold / Warm Decode | 57.7 / 53.3 tok/s | **85.4 / 89.5 tok/s** | - | - | QEngine leads raw 900K decode |
| `Asymmetric` (`1×130K + 7×4K`) Short TPOT | **10.16 ms** | **9.95 ms** | - | - | Tied (`3.8×` faster than Forge `v0.2.4`) |
| `N=8` Multi-Project (`12K` budget) | **8/8 PASS** | 7/8 FAIL (1 empty) | - | - | Forge `514.5` vs QEngine **`837.7 tok/s`** steady |
| Active Slots @ `900K` | **64 slots** (`0.6–1.0 GiB` free) | 16 slots (from 32) | - | - | QEngine auto-drops 32 → 16 slots |
| WDDM Shared Spillover (`480K / 900K / N=8`) | **102 MiB flat** | 4,780–8,684 MiB | - | - | Forge `47–85×` less spillover |
| Host RAM RSS (`480K / 900K`) | **0.6–0.9 GiB** (`3.8` post-`N=8`) | 6.8–9.4 GiB | - | - | Forge `10–15×` less host RAM |
| Weight Format & Extras | **GGUF, 2M IQ3_XXS, F16 LoRA, ViT-G/14** | HF INT4 safetensors | GGUF (LoRA failed: 0/416) | GGUF | Single binary, OpenAI + Anthropic |

\* `llama.cpp b13717` `club-3090` figures measured on `UD-Q4_K_XL` (same box, 262.5 W).

### Table 3: Production HTTP Serving and Quality (262.5 W, Meta sampling)

Production HTTP serving from `production_gate.py` at 262.5 W with Meta sampling.

| Profile | production_gate.py | Asymmetric (prefill / decode, ms) | N=8 aggregate | Other results |
|---|---|---|---|---|
| P1 UD-Q4_K_XL | 6/6 | 246.9 / 30.0 ms (`v0.2.4`) → **315.2 / 10.16 ms (`v0.2.5`)** | **514.5 tok/s** (`v0.2.5`) | Vision 2.8 s; soak -12 MiB / 0 errs |
| P2 2M ISTA IQ3_XXS | 6/6 | 940.1 / 102.0 ms | 241.9 tok/s | 8-stream 2M pool 955.8K KV, 0 MiB spill |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 5/6 | 685.2 / 34.9 ms | 415.2 tok/s | Abliteration cap 5/5, benign 12/12, harmful 16/16, 0 refusals |

Concurrency at N=128 ran with 0 errors and 0 leaks. DFlash-2 stayed active, and free VRAM was 2.41 GiB with `--swa-kv-type q4_1`.

| Profile | GPQA-Diamond | LiveCodeBench | RULER |
|---|---|---|---|
| P1 UD-Q4_K_XL | 84/106 (79.2%, 97.3% clean stop) | 17.2% (5/29) | 179.7K exact |
| P2 2M ISTA IQ3_XXS | 25/30 (83.3%, 100% clean stop) | 30.0% | 179.7K exact |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 27/30 (90.0%, 100% clean stop) | 26.7% | - |

### Table 4: Other Custom RTX 3090 Engines (Author-Reported)

Author-reported figures for other custom RTX 3090 engines, measured under each project's OS, power cap, weight format, and prompt suite.

| Engine | Version | Reported speed | Format, context, slots, power, OS |
|---|---|---|---|
| [bpx03/QEngine](https://github.com/bpx03/QEngine) | v2.7 | 160 / 288 tok/s text / code | HF INT4; 16-32 slots |
| [fjlmcm/glimmer-apex](https://github.com/fjlmcm/glimmer-apex) | v0.6.0 | 247.6 peak / 126.9 code tok/s; 397.1 tok/s 16-slot batch | 350 W Linux |
| [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) | - | 162 / 253 tok/s chat / code | 262K context |
| [oscarsantanaarias/Sneo](https://github.com/oscarsantanaarias/Sneo) | - | 131 / 257 tok/s text / code; 1,922 prefill | - |
| [OrtariaCore/Glimmer-3090](https://github.com/OrtariaCore/Glimmer-3090) | - | 107.9-124.4 gen; 1,982-2,408 prefill | Linux |
| [skyline624/glimmer](https://github.com/skyline624/glimmer) | - | 78 / 413 / 717 tok/s at N=1 / 8 / 32; 2,260 prefill | 250 W Linux |
| [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) | - | 192 gen / 1,710 prefill | 365 W Linux |
| [lxe/mgx](https://github.com/lxe/mgx) | - | 220-246 ZE; 1,952-2,010 prefill | 2x RTX 3090; single-slot |

---

## Quickstart

Prebuilt Windows releases (`glimmer-forge-v0.2.5-win-x64-sm86.zip` + `SHA256SUMS.txt`) are built from source on GitHub Actions (`windows-latest`, CUDA 13.1, `sm_86`) and signed with GitHub build-provenance attestations via `actions/attest-build-provenance@v2`.

1. Download `glimmer-forge-v0.2.5-win-x64-sm86.zip` and `SHA256SUMS.txt` from [releases](https://github.com/ApatheticMioz/glimmer-forge/releases/latest) and verify provenance:

```bash
gh attestation verify glimmer-forge-v0.2.5-win-x64-sm86.zip --repo ApatheticMioz/glimmer-forge
```

2. Extract `glimmer-forge.exe` and run one of the profile commands under Profiles.
3. Check the server and send a request:

```bash
curl http://127.0.0.1:18020/health
curl http://127.0.0.1:18020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Write a Rust binary search."}]
  }'
```

The OpenAI and Anthropic streaming APIs, ATEM tool-call parsing, and the 16-token CoW Radix cache run in this single binary. The [Castor](https://github.com/usecastor/castor) agent harness reads the model, ports, and context from a config file with `engine` on port 18020.

---

## HTTP API

`glimmer-forge serve` binds 127.0.0.1:18020 by default with a 64 MiB request body limit.

| Method and Path | Purpose |
|---|---|
| GET /health, GET /v1/health | Status, active model, max_ctx, max_slots, active_seqs, live VRAM used / free (GB) |
| GET /metrics | Counters: requests, active / waiting seqs, prompt / cached / generated tokens, speculative accept rate |
| GET /v1/models | Lists the configured --alias and max_model_len |
| POST /v1/chat/completions | OpenAI chat completions (SSE or non-streaming, tools, base64 images, logprobs, reasoning_effort, `return_progress`) |
| POST /v1/messages | Anthropic Messages API (SSE or non-streaming, thinking, tool_use / tool_result, base64 image, cache_read_input_tokens) |

### Prompt Progress Streaming (`return_progress`)

Passing `"return_progress": true` on a streaming `POST /v1/chat/completions` request emits SSE chunks matching the `llama.cpp` `prompt_progress` shape during Radix lookup and chunked prefill:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion.chunk",
  "created": 1700000000,
  "model": "muse-glimmer-1.5-30b",
  "choices": [{ "index": 0, "delta": {}, "finish_reason": null }],
  "prompt_progress": {
    "total": 2278,
    "cache": 0,
    "processed": 1024,
    "time_ms": 334
  }
}
```

### Reasoning Control and Logprobs

Reasoning control defaults to `xhigh` (512). Both endpoints accept these effort values:

| Value | Budget |
|---|---|
| none, off, minimal, disabled, "0" | 0 |
| low | 8 |
| medium | 32 |
| high | 256 |
| xhigh | 512 |

On `/v1/chat/completions`, the server accepts `reasoning_effort`, `chat_template_kwargs.reasoning_effort`, or `enable_thinking: false`. On `/v1/messages`, the server accepts `reasoning_effort` or `thinking: { "type": "disabled" }`.

`/v1/chat/completions` supports `logprobs` (bool) and `top_logprobs` (integer 0..=20) through GPU LSE kernels. Invalid types, out-of-range values, or `top_logprobs` without `logprobs: true` return HTTP 400.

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
    Sched --> Radix["16-token CoW Radix KV cache<br/>src/radix.rs"]
    Sched --> Spec["Speculation<br/>DFlash-2 + HybridDraftPlanner + SuffixV5"]
    Sched --> Vis["ViT-G/14 vision<br/>src/vision.rs + cuda/vision/ (on-demand VRAM swap)"]
    Radix --> CUDA["sm_86 CUDA/PTX kernels<br/>cuda/ (Q4TC, MixedIq, W8A8, fa8_v2)"]
    Spec --> CUDA
    Vis --> CUDA
```

### Source map

| Path | Responsibility |
|---|---|
| src/chat/ | Compiled Muse ATEM chat template renderer, incremental chunking, streaming tool-call parser, JSON guard |
| src/server/ | Axum HTTP/SSE router (openai.rs, anthropic.rs, stream.rs, health.rs, types.rs) |
| src/engine/ | Forward passes, KV pool, graph capture, LM head, roofline / bench layers (bench_roofline.rs, lm_head.rs, kv_pool.rs) |
| src/ffi/ | CUDA FFI bindings (attn.rs, gemm.rs, iq.rs, dflash.rs, kernels.rs, vision.rs) |
| src/scheduler/ | Single-GPU-thread continuous batching, SRPF admission, mixed prefill / decode, piggybacking, speculation state, logprobs.rs |
| src/dflash/ | DFlash-2 draft / graph / HiDraft weights and draft execution |
| src/weights/ | GGUF tensor validation, Q4TC_QE repacking, multi-LoRA split loader |
| src/iq/ | MixedIq packing, dequant reference, CPU reference parity |
| src/cli/ | serve, selftest, bench, spec-bench, long-ctx-bench, vision-test, generate subcommands |
| src/selftest/ | CPU-vs-GPU parity, graph parity, LM-head chunk, SWA Q4, LoRA, DFlash conv, global INT8 attention checks |
| cuda/attn/ | fa8_v2 paged attention, 0-spill `mbarrier` global `Q4_1` / SWA `q8_0` (and `q4_1`) KV paths, INT8 TC shared-KV verification |
| cuda/gemm/ | Q4TC Tensor Core GEMM (mma.sync.aligned.m16n8k16), unified `uint4` `xq4` persistent `Q4TC_QE` decode/prefill, fused RMSNorm / SwiGLU -> Q8 |
| cuda/iq/ | All 13 ISTA IQ3_XXS block kinds, coalesced full-k32 M=1 GEMV (iq_decode_full.cuh), fused Q8_0 KV-pair split-K, single-pass half2 register-resident WHT-256 dequant |
| cuda/kernels/ | Paged KV store, RoPE, RMSNorm, gated attention output, samplers, LSE / logprobs, HiDraft, LoRA |
| cuda/dflash/ | 5-layer DFlash-2 drafter, fused context KV injection, dynamic slot recycling |
| cuda/w8a8/ | WHT-256 INT8 Tensor Core prefill, stacked qkvg cublasGemmEx, vectorized int4 / uint2 scale epilogue (w8a8_gemm.cu) |
| cuda/vision/ | 50-layer ViT-G/14 encoder (vit_g14.cu; loads on demand or swaps from host RAM with --mmproj-vram-swap) |
| AGENTS.md, scripts/check_hygiene.py | Engineering routing rules; stdlib-only file-size / stray-log hygiene gate (python -I scripts/check_hygiene.py) |

---

## CLI and Environment

Pass `--model`, `--draft`, and `--mmproj`, or set `GLIMMER_MODEL`, `GLIMMER_DRAFT`, and `GLIMMER_MMPROJ`. Compiled-in defaults point to local paths.

### Subcommands

| Command | Purpose |
|---|---|
| `glimmer-forge serve` | Start the OpenAI + Anthropic HTTP/SSE server |
| `glimmer-forge selftest` | Run CPU-vs-GPU kernel parity checks and graph parity verification |
| `glimmer-forge bench` | Run offline silicon microbenchmarks (DECODE M=1..64, PREFILL M=128..2048) |
| `glimmer-forge spec-bench` | Verify Zero-Entropy exactness (EXACT_MATCH=true) and measure DFlash-2 / SuffixDrafterV5 tok/s |
| `glimmer-forge long-ctx-bench` | Measure cold prefill, M=1 decode, 2-needle NIAH, and 16-token Radix warm TTFT |
| `glimmer-forge vision-test` | Encode an image via ViT-G/14, verify zero VRAM leak, and generate a multimodal reply |
| `glimmer-forge generate` | Greedy CLI generation with top-5 first-step logits |

### Key flags

| Flag | Default | Description |
|---|---|---|
| --model / GLIMMER_MODEL | local path | Target GGUF (Q4_K, UD-Q4_K_XL, or ISTA IQ3_XXS) |
| --draft / GLIMMER_DRAFT | local path | DFlash-2 drafter GGUF |
| --mmproj / GLIMMER_MMPROJ | local path | Vision projector GGUF |
| --lora / GLIMMER_LORA | none | LoRA adapter GGUF (repeatable) |
| --lora-scale | 1.0 | Shared scale for --lora flags |
| --lora-scaled | none | Per-adapter `<path>:<scale>` (repeatable) |
| --max-ctx | 131072 | Unified global KV capacity (1048576 on P1 / P3, 2097152 on P2) |
| --max-slots | 8 | Max concurrent SWA-2048 sequence slots |
| --swa-kv-type | q8_0 | SWA KV quantization: `q8_0|q4_1` (q8_0 = 42.73 MiB/slot; q4_1 = 25.11 MiB/slot; saves 2.20 GiB at N=128) |
| --max-batch | 6144 | Max prefill chunk per step (2048 on P2 enables 168 MiB C_i32) |
| --draft-min-joint-p | 0.0 | Minimum joint draft probability |
| serve --host / --port | 127.0.0.1 / 18020 | HTTP bind address and port |
| serve --alias | muse-glimmer-1.5-30b-int4 | Model ID returned by /v1/models |
| serve --draft-slots | 8 | Concurrent DFlash-2 ring slots |
| serve --mixed-batch | 512 | Prefill token budget while other slots decode |
| serve --mmproj-vram-swap | off | Stage vision weights in host RAM and swap during encoding |
| serve --no-draft / --no-vision | off | Disable drafter or vision |

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| CUDA_PATH / CUDA_HOME | auto-detect | CUDA Toolkit root for build.rs |
| GLIMMER_CUDA_ARCH | sm_86 | Target SM architecture at compile time |
| GLIMMER_CHECK_ONLY | unset | Set 1 to skip nvcc compilation during check-only builds |
| GLIMMER_QE | 1 | Enable (1) or disable (0) Q4TC_QE repacked kernels on Profile 1 |
| GLIMMER_IQ_W8A8 | 1 | Enable (1) or disable (0) WHT-256 INT8 prefill on Profile 2 (for KLD A/B) |
| GLIMMER_W8A8 | 0 | Force W8A8 prefill on Profile 1 (requires --max-batch >= 1024) |
| GLIMMER_HIDRAFT | 1 | Set 0 to disable HiDraft host tap staging |
| GLIMMER_TREE_MODE | planner | Set ze to force Zero-Entropy trees |
| GLIMMER_SPEC_MAXN | 16 | Max nodes for Zero-Entropy trees in spec-bench |
| GLIMMER_ZE_BETA | 0.40 | Beta parameter for ZE tree construction (> 0) |
| GLIMMER_DRAFT_MIN_JOINT_P | 0.0 | Same as --draft-min-joint-p |
| GLIMMER_ALLOW_LOCAL_FILES | 0 | Set 1 to allow file:// or local paths in image_url |

---

## Build from Source

Requirements: Rust 1.80+, CUDA Toolkit 12.x or 13.x (nvcc), and MSVC Build Tools 2022 on Windows or gcc / g++ / ar on Linux.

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

| Check | Result |
|---|---|
| `python -I scripts/check_hygiene.py` | OK |
| `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings` | 0 warnings |
| `cargo test --release` | 96/96 passed |
| `selftest` P1 (`93e73f6`) | `PASS`; `72/72` batched decode `max_diff=0.007049` (tol `0.15`); `16/16` graph parity `max_logit_diff=0.00000` |

Release history:

| Version | Commit / Binary | Summary |
|---|---|---|
| v0.2.5 | `948aa35` (CI-attested release) | Unified `uint4` `xq4` + persistent `Q4TC_QE` decode (`M=17..96`), `warpsplit tn=5..8`, INT8 TC shared-KV + 0-spill `mbarrier` global `Q4_1` attention, `grow_together`, prefill piggybacking, var-SWA, `return_progress` / `prompt_progress` SSE, multibyte UTF-8 stream buffering, P3 LoRA exact parity, `96/96` tests, GitHub Actions attested release |
| v0.2.4 | `C2D631C7` | Stacked FP16 TC + fused LoRA (7.4x lower overhead, +3.7% at M=1024), MixedIq/DFlash-2 speedups, fair dynamic speculation, `N=128` + `--swa-kv-type q4_1`, 52-layer roofline profiler, modular Rust/CUDA architecture |
| v0.2.3 | `710E686A` | Exact int8 prescaling (Q2_K/IQ1_M), shape-aware MixedIq MMA, fused 8-way split-K Q8_0 K+V MMA for M>=2 |
| v0.2.2 | `FA18842A` | Profile 2 M=1 faster than Profile 1, stacked qkvg INT8 GEMM, 168 MiB C_i32 budget, parallel IQ8 quantization, single-pass half2 WHT-256 dequant |
| v0.2.1 | `CEB07D2B` | MixedIq decode/prefill speedups (s_grid warpsplit, sign4 bitmask), Profile 1 post_norm 13-warp rebalance, ATEM streaming and tool-call deduplication |
| v0.2.0 | `A16BE733` | Three first-class profiles: MixedIq 2M unified pool with WHT-256 INT8 TC prefill, Q4TC_QE + fa8_v2, LoRA split path |
| v0.1.1 | `8CC25386` | Agentic streaming parser, parallel tool calls, GGUF template alignment, single-alias /v1/models |
| v0.1.0 | `8F783026` | Initial native Rust + sm_86 CUDA engine for Muse Glimmer 1.5 30B INT4 with DFlash-2 speculative decoding and ViT-G/14 vision |

Full historical results, binary lineage, and compiler audits are in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json).

---

## Scope and Security

| Area | Statement |
|---|---|
| Model scope | Muse Glimmer 1.5 30B GGUF layouts only. |
| Hardware | Verified on Windows 11 (RTX 3090 24 GB, `sm_86`, CUDA 13.1) and Linux/WSL2 (RTX 3090 Ti, CUDA 12.4, 131K context). |
| Auth | serve binds 127.0.0.1 with no authentication. Put it behind an authenticating reverse proxy before use beyond localhost. |

## License and Attributions

Licensed under the MIT License; see [LICENSE](LICENSE). `src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [oscarsantanaarias/Sneo](https://github.com/oscarsantanaarias/Sneo) (MIT). Full attributions for OrtariaCore/Glimmer-3090, fjlmcm/glimmer-apex, lxe/mgx, HiDraft, ashhalliants/ninfer-3090, ggml-org/llama.cpp, and turboderp/exllamav3 are in [NOTICE](NOTICE).
