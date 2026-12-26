<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="Glimmer Forge" src="docs/assets/banner-dark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ApatheticMioz/glimmer-forge/releases/latest"><img src="https://img.shields.io/badge/release-v0.2.4-blue.svg" alt="Release v0.2.4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="#build-from-source"><img src="https://img.shields.io/badge/CUDA-12%2F13%20sm__86-76B900.svg" alt="CUDA 12/13 sm_86"></a>
  <a href="#profiles"><img src="https://img.shields.io/badge/KV-1M%20%2F%202M-orange.svg" alt="1M / 2M KV"></a>
  <a href="#verification"><img src="https://img.shields.io/badge/tests-74%2F74-success.svg" alt="74/74 tests"></a>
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

Glimmer Forge is a single-binary inference engine for Meta Muse Glimmer 1.5 30B on one RTX 3090. It runs three profiles from one executable and serves OpenAI and Anthropic HTTP APIs.

---

## Profiles

All three profiles run from the same `glimmer-forge` executable with standard GGUF weights.

| Profile | Target model | Drafter | Unified KV pool | Best for |
|---|---|---|---|---|
| 1: 1M Q4_K | Meta INT4 Q4_K or Unsloth UD-Q4_K_XL | Meta DFlash-2 Q4_K | 1,048,576 tokens | General coding and reasoning, high prefill and batch throughput |
| 2: 2M MixedIq | ISTA GSQ-RCO IQ3_XXS | ISTA DFlash-2 Q4_K | 2,097,152 tokens | Largest unified KV pool and fastest raw M=1 decode |
| 3: Abliterated + LoRA | Unbound INT4-Q4_K + optional Spellbreak F16 LoRA | Unbound DFlash-2 Q4_K | 1,048,576 tokens | Abliterated serving and runtime multi-adapter LoRA |

Profile 2 requires the Meta INT4 `mmproj` file (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`). `validate_mmproj_compat` rejects the ISTA Q8_0-only projector with an error.

`--swa-kv-type q8_0|q4_1` selects the sliding-window attention KV quantization, with `q8_0` as the default. `q4_1` uses 25.11 MiB/slot and `q8_0` uses 42.73 MiB/slot, a saving of 2.20 GiB at N=128 concurrent slots. `SuffixDrafterV5` runs separately from the DFlash-2 slot cap. The LM head runs as a single-pass M=128+ chunked decode.

```powershell
# Profile 1: 1M unified pool (Meta INT4 or Unsloth UD-Q4_K_XL)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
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

All numbers in this section use Windows 11, one RTX 3090 24 GB (sm_86), CUDA 13.1, and a 262.5 W power cap. Meta sampling is temperature=1.0, top_p=0.95, top_k=64, and min_p=0.0. RTX 3090 ceilings are 843.6 / 936.2 GB/s HBM, 284 TOPS INT8 TC, and 142 TFLOPS FP16 TC.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
    <img alt="Benchmark chart" src="docs/assets/benchmarks-dark.svg" width="100%">
  </picture>
</p>

### Table 1: Offline All-52-Layer Roofline (`glimmer-forge bench` and `spec-bench`, 262.5 W)

Table 1 lists offline all-52-layer roofline times from `glimmer-forge bench`.

| Profile | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=512 | M=1024 | M=2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 UD-Q4_K_XL | 17.91 ms (764.3 GB/s = 90.6% practical HBM) | 18.57 ms | 18.81 ms | 20.48 ms (781.3 tok/s) | 25.93 ms (1,233.9 tok/s) | 37.34 ms (1,714.2 tok/s) | 46.78 ms (2,736.3 tok/s) | 156.99 ms (3,261.3 tok/s) | 306.40 ms (3,342.0 tok/s, 177.2 TFLOP/s = 62.4% INT8 TC) | - |
| P2 2M ISTA IQ3_XXS | 17.12 ms (58.4 tok/s, 579.9 GB/s) | 27.38 ms | 28.32 ms | 37.92 ms | 53.37 ms | 82.01 ms | 142.02 ms | 327.86 ms (1,561.6 tok/s) | 457.28 ms (2,239.3 tok/s) | 804.76 ms (2,544.8 tok/s, 134.9 TFLOP/s) |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 19.66 ms | 22.48 ms | 22.61 ms | 21.25 ms | 26.86 ms (1,191.6 tok/s) | 38.49 ms | 49.38 ms (2,591.9 tok/s) | 162.67 ms (3,147.5 tok/s) | 317.85 ms (3,221.6 tok/s, +11.45 ms / +3.7% LoRA overhead) | - |

`spec-bench` checks Zero-Entropy exactness and measures draft speedup.

| Profile | ZE tok/s | Code Edit tok/s | EXACT_MATCH |
|---|---|---|---|
| P1 UD-Q4_K_XL | 245.9 | 666.6 | true |
| P2 2M ISTA IQ3_XXS | 196.2 | 412.7 | true |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 246.3 | 780.0 | true |

### Table 2: Production HTTP Serving, Concurrency and Quality (262.5 W, Meta sampling)

Table 2 lists production HTTP serving from `production_gate.py` at 262.5 W with Meta sampling.

| Profile | production_gate.py | Asymmetric (prefill / decode, ms) | N=8 aggregate | Other results |
|---|---|---|---|---|
| P1 UD-Q4_K_XL | 6/6 | 246.9 / 30.0 ms | 461.3 tok/s | Vision 2.8 s; soak -12 MiB / 0 errs |
| P2 2M ISTA IQ3_XXS | 6/6 | 940.1 / 102.0 ms | 241.9 tok/s | soak -7 MiB / 0 errs |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | - | - | 415.2 tok/s | Abliteration cap 5/5, benign 12/12, harmful 16/16, 0 refusals |

Concurrency at N=128 ran with 0 errors and 0 leaks. DFlash-2 stayed active, and free VRAM was 2.41 GiB with `--swa-kv-type q4_1`.

| Profile | GPQA-Diamond | LiveCodeBench | RULER |
|---|---|---|---|
| P1 UD-Q4_K_XL | 84/106 (79.2%, 97.3% clean stop) | 17.2% (5/29) | 179.7K exact |
| P2 2M ISTA IQ3_XXS | 25/30 (83.3%, 100% clean stop) | 30.0% | 179.7K exact |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 27/30 (90.0%, 100% clean stop) | 26.7% | - |

### Table 3: Other Custom RTX 3090 Engines (Author-Reported)

Table 3 lists author-reported figures for other custom RTX 3090 engines.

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

These figures come from each project author, under that project's OS, power cap, weight format, and prompt suite.

---

## Quickstart

1. Download `glimmer-forge-v0.2.4-win-cu131-sm86.zip` from [v0.2.4 release](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.4) (`9,746,579` bytes, SHA-256 `8B39F0B2ADBD343FBB10D59243381F3EAA4CCA3C6FA20A0020A1F2BA138110FC`).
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
| POST /v1/chat/completions | OpenAI chat completions (SSE or non-streaming, tools, base64 images, logprobs, reasoning_effort) |
| POST /v1/messages | Anthropic Messages API (SSE or non-streaming, thinking, tool_use / tool_result, base64 image, cache_read_input_tokens) |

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
| src/scheduler/ | Single-GPU-thread continuous batching, SRPF admission, mixed prefill / decode, speculation state, logprobs.rs |
| src/dflash/ | DFlash-2 draft / graph / HiDraft weights and draft execution |
| src/weights/ | GGUF tensor validation, Q4TC_QE repacking, multi-LoRA split loader |
| src/iq/ | MixedIq packing, dequant reference, CPU reference parity |
| src/cli/ | serve, selftest, bench, spec-bench, long-ctx-bench, vision-test, generate subcommands |
| src/selftest/ | CPU-vs-GPU parity, graph parity, LM-head chunk, SWA Q4, LoRA, DFlash conv checks |
| cuda/attn/ | fa8_v2 paged attention, global q4_1 / SWA q8_0 (and q4_1) KV paths, shared-KV M=16 long-context verification |
| cuda/gemm/ | Q4TC Tensor Core GEMM (mma.sync.aligned.m16n8k16), persistent Q4TC_QE prefill, split-K M=1..64, fused RMSNorm / SwiGLU -> Q8 |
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
| `cargo clippy --release --all-targets -- -D warnings` | 0 warnings |
| `cargo test --release` | 74/74 passed |
| `selftest` P1 (`--max-slots 128 --swa-kv-type q4_1 --max-ctx 131072`) | `384/384 [PASS], 0 [FAIL]`; `72/72` batched decode `max_diff=0.000000`; `16/16` graph parity `max_logit_diff=0.00000` |

Prebuilt artifacts (v0.2.4):

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| glimmer-forge.exe | 22,813,696 | C2D631C7CF2C04D8195A239451D7821BF10F25A0F389F179DEA9BA7DD38A0688 |
| glimmer-forge-v0.2.4-win-cu131-sm86.zip | 9,746,579 | 8B39F0B2ADBD343FBB10D59243381F3EAA4CCA3C6FA20A0020A1F2BA138110FC |

Release history:

| Version | Binary SHA-256 | Summary |
|---|---|---|
| v0.2.4 | C2D631C7 | Stacked FP16 TC + fused LoRA 7.4x lower LoRA overhead (+3.7% at M=1024), MixedIq/DFlash-2 speedups, fair dynamic speculation, `N=128` + `--swa-kv-type q4_1`, 52-layer roofline profiler, modular Rust/CUDA architecture |
| v0.2.3 | 710E686A | Exact int8 prescaling (Q2_K/IQ1_M), shape-aware MixedIq MMA, fused 8-way split-K Q8_0 K+V MMA for M>=2 |
| v0.2.2 | FA18842A | Profile 2 M=1 faster than Profile 1, stacked qkvg INT8 GEMM, 168 MiB C_i32 budget, parallel IQ8 quantization, single-pass half2 WHT-256 dequant |
| v0.2.1 | CEB07D2B | MixedIq decode/prefill speedups (s_grid warpsplit, sign4 bitmask), Profile 1 post_norm 13-warp rebalance, ATEM streaming and tool-call deduplication |
| v0.2.0 | A16BE733 | Three first-class profiles: MixedIq 2M unified pool with WHT-256 INT8 TC prefill, Q4TC_QE + fa8_v2, LoRA split path |
| v0.1.1 | 8CC25386 | Agentic streaming parser, parallel tool calls, GGUF template alignment, single-alias /v1/models |
| v0.1.0 | 8F783026 | Initial native Rust + sm_86 CUDA engine for Muse Glimmer 1.5 30B INT4 with DFlash-2 speculative decoding and ViT-G/14 vision |

Full historical results, binary lineage, and compiler audits are in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json).

---

## Scope and Security

| Area | Statement |
|---|---|
| Model scope | Muse Glimmer 1.5 30B GGUF layouts only. |
| Hardware | Verified on Windows 11 with one RTX 3090 24 GB (sm_86) and CUDA 13.1; WSL builds and passes selftest. |
| Auth | serve binds 127.0.0.1 with no authentication. Put it behind an authenticating reverse proxy before use beyond localhost. |

## License and Attributions

Licensed under the MIT License; see [LICENSE](LICENSE). `src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [oscarsantanaarias/Sneo](https://github.com/oscarsantanaarias/Sneo) (MIT). Full attributions for OrtariaCore/Glimmer-3090, fjlmcm/glimmer-apex, lxe/mgx, HiDraft, ashhalliants/ninfer-3090, ggml-org/llama.cpp, and turboderp/exllamav3 are in [NOTICE](NOTICE).
