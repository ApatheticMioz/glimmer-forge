<div align="center">

# Glimmer Forge

**Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX inference engine for Meta Muse Glimmer 1.5 30B INT4**

*Unified 1,048,576-token context · DFlash-2 + Hybrid Tree + `M=64` Suffix Speculation · 50-Layer ViT-G/14 Vision · OpenAI & Anthropic Streaming APIs · Single RTX 3090 24 GB*

[![Version](https://img.shields.io/badge/release-v0.2.1-blue.svg)](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.1)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CUDA sm_86](https://img.shields.io/badge/CUDA-13.1%20sm__86%20(RTX%203090)-76B900.svg)](#architecture)
[![Context](https://img.shields.io/badge/context-1%2C048%2C576%20unified-orange.svg)](#long-context--multi-agent-workloads)
[![WDDM Shared GPU](https://img.shields.io/badge/WDDM%20Shared%20GPU-80%20MB%20(0%20spill)-brightgreen.svg)](#system-footprint--silicon-efficiency)
[![Tests](https://img.shields.io/badge/tests-11%2F11%20unit%20%7C%2024%2F24%20selftest-success.svg)](#quality--exactness-verification)

</div>

---

**Glimmer Forge** (`glimmer-forge`) is a purpose-built, single-binary Rust + CUDA/inline-PTX serving engine engineered specifically to saturate an **NVIDIA RTX 3090 24 GB** on **Meta Muse Glimmer 1.5 30B INT4 (`Q4_K`)** with **DFlash-2 2.8B speculative decoding** and **ViT-G/14 VRAM-swap vision**: without `llama.cpp`, PyTorch, Python, or external shared libraries at runtime.

Unlike general-purpose engines that pay heavy host-CPU, WDDM shared-memory, or multi-slot memory taxes on Windows 11, Glimmer Forge packs a **1,048,576-token unified paged KV pool** (`q4_1` global + `q8_0` SWA-2048), **8-slot dynamic DFlash-2**, **16-token sub-page Copy-on-Write (CoW) Radix prefix caching**, and **VRAM-swap Vision** inside **21.9 GiB VRAM**, **80 MB WDDM Shared GPU**, and **~1–2% of a single CPU core**.

### Key Highlights (`RTX 3090 24 GB`, `262.5 W`, Windows 11)

- **True `1,004,493`-Token Live HTTP Serving:** `542.1 tok/s` prefill · **`50.3 tok/s`** DFlash-2 decode (`xhigh` reasoning ON) · exact dual-needle recall · **`1,726.9 ms` warm restore (`1,073×` speedup, `1,004,464` tokens cached)**.
- **Multi-Developer / Multi-Agent `5×~192K` Simultaneous KV (`949,433` active tokens):** **`5/5`** independent workspaces hit CoW Radix cache (`99.76%` hit rate, `947,184` cached), completing all 5 simultaneous turns in **`10.20 s`** wall (**`138.2 tok/s`** simultaneous batched DFlash-2 decode, **`80 MB`** Shared GPU).
- **Speculative Decoding Without Quality Loss:** Distribution-exact Zero-Entropy (ZE) exponential-race trees (`EXACT_MATCH=true`, `first_diff=None`), MLP-calibrated dynamic 8–32-node `HybridDraftPlanner` + `DraftEcho` on `N=1`, and `M=64` `SuffixDrafterV5` code-edit bursts up to **`970.0 tok/s`** (`spec-bench`) / **`927.7 tok/s`** live HTTP (`no-think`) and **`489.8 tok/s`** (`xhigh`).
- **Full 562-Case `xhigh (512)` Quality Proof (`0` marker leaks, `0` errors):** HumanEval-164 **`98.17%`** (`161/164`) · GSM8K-200 **`99.00%`** (`198/200`) · GPQA-Diamond first-100 **`93.00%`** (`93/100`) / full 198 **`89.90%`** (`178/198`).
- **60× Lower WDDM Shared GPU & 30–90× Lower CPU vs `glimmer-turbo v0.6.0`:** **`80 MB`** WDDM Shared GPU (`vs 4,802 MB`), **`403 MB`** idle WorkingSet (`vs 6,254 MB`), **`0.008–0.022`** CPU cores (`vs 0.722`).
- **Drop-In Agentic APIs:** Native OpenAI (`/v1/chat/completions`, SSE, tools, `reasoning_content`, `reasoning_effort`, vision) and Anthropic (`/v1/messages`, SSE, `tool_use`, `thinking`) endpoints with Meta's official `reasoning_effort = "xhigh"` (`512`) and `T=1.0, top_p=0.95, top_k=64` defaults.

---

## Quick Start

### Option 1: Portable Windows Release (`sm_86`, CUDA 13.1)

Download `glimmer-forge-v0.2.1-win-cu131-sm86.zip` from [Releases](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.2.1) (portable x86-64 binary, `0` unguarded AVX-512 instructions), point it at the official Meta/Unsloth/ISTA Muse Glimmer 1.5 GGUFs, and start serving:

```powershell
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

Verify health and send a request (OpenAI or Anthropic format):

```bash
curl http://127.0.0.1:18020/health
curl http://127.0.0.1:18020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Write a Rust binary search."}]}'
```

*(Environment variables `GLIMMER_MODEL`, `GLIMMER_DRAFT`, and `GLIMMER_MMPROJ` are also supported.)*

### Option 2: Build from Source

**Requirements:** Rust 1.80+ (`cargo`), NVIDIA CUDA Toolkit 12.x/13.x (`nvcc`), and MSVC Build Tools (Windows) or `gcc`/`g++`/`ar` (Linux).

```powershell
# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
cargo build --release
cargo test --release
.\target\release\glimmer-forge.exe selftest
```

```bash
# Linux (configured in build.rs & src/gguf.rs; see Limitations: untested on live Linux GPU)
git clone https://github.com/ApatheticMioz/glimmer-forge.git
cd glimmer-forge
GLIMMER_CUDA_ARCH=sm_86 cargo build --release
cargo test --release
```

### Pairing With Coding Agents ([Castor](https://github.com/usecastor/castor))

Glimmer Forge's 1M unified paged KV pool, 16-token CoW Radix prefix cache, and OpenAI/Anthropic endpoints are built to drive local agentic workflows. Pair it with **[Castor](https://github.com/usecastor/castor)** ([usecastor.dev](https://usecastor.dev)): an open-source MCP local execution harness (`npx -y mcp-castor`) that delegates repository reading, edits, and test runs to your local 3090 while keeping cloud models focused on planning and review:

```json
{
  "max_context": 1048576,
  "model": "muse-glimmer-1.5-30b",
  "ports": { "engine": 18020, "status": 18021 }
}
```

*(Looking for the earlier `llama.cpp`-based Windows/Linux fork with `--lora-scaled` adapter support? See **[glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win)**.)*

---

## Benchmarks

> **Strict Sampling & Comparability Policy:** Every Meta production benchmark uses `temperature=1.0, top_p=0.95, top_k=64, min_p=0.0` on a single **RTX 3090 24 GB (`262.5 W` power limit, Windows 11, CUDA 13.1)**. **`xhigh` (Meta official default, `Reasoning strength: 512.`)** and **`no-think` (`enable_thinking: false`, direct answers)** are strictly separated below: never mixed. Exact binary provenance per benchmark is listed in [Provenance & Reproducibility](#provenance-reproducibility--known-limitations) and [`results/MANIFEST.json`](results/MANIFEST.json).

### 1. Head-to-Head Engine Comparison (`RTX 3090 24 GB`)

| Workload / Metric | Regime | **Glimmer Forge `v0.1.0`** | `glimmer-turbo v0.6.0` | `Sneo` (published) | `ExLlamaV3` | Stock `llama.cpp` |
|---|---|---:|---:|---:|---:|---:|
| **Raw Decode Floor (`M=1`, plain)** | No draft | **`53.6 tok/s`** (`18.7 ms`) | ~50 tok/s | `54 tok/s` | ~47 tok/s | ~44 tok/s |
| **8-Task Mixed Average** *(700 tok, `T=1`)* | **`no-think`** | **`221.5 tok/s`** *(up to `505` edits)* |: | `225 tok/s` |: |: |
| **8-Task Mixed Average** *(700 tok, `T=1`)* | **`xhigh` ON** | **`176.7 tok/s`** *(up to `341` edits)* |: | *(no-think only)* |: |: |
| **Code-Edit Burst (`M=64` live HTTP)** | **`no-think`** | **`927.7 tok/s`** *(srv) / `597` e2e* | `1,056.7` *(srv) / `578` e2e* | `563 tok/s` |: |: |
| **Code-Edit Burst (`M=64` live HTTP)** | **`xhigh` ON** | **`489.8 tok/s`** *(srv) / `441` e2e* |: |: |: |: |
| **Exact ZE Spec (`spec-bench`, `T=1`)** | `EXACT_MATCH` | **`279.1 tok/s`** (`6.71 tok/step`) |: |: |: |: |
| **Code-Edit Burst (`spec-bench`, `M=64`)** | `T=1` | **`970.0 tok/s`** (`31.83 tok/step`) |: |: |: |: |
| **Prefill @ 524K** | `xhigh` | **`820.8 tok/s`** | `775.0 tok/s` | *(no 1M)* | ~310 tok/s | OOM / swap |
| **Prefill @ 875K** | `xhigh` | **`599.6 tok/s`** | `537.7 tok/s` | *(no 1M)* | ~195 tok/s | OOM / swap |
| **True 1M (`1,004,493` tok) Live HTTP** | `xhigh` | **`542.1` pref / `50.3` dec / `1.73 s` warm** | *(tested to 875K)* | *(no 1M)* | `~11 tok/s` @ 904K | OOM |
| **Swarm `N=8` (16K shared prefix)** | `xhigh` | **`9.78 s`** (`7/8` cached) | `15.10 s` (`7/8` cached) | *(single slot)* |: | ~75 s |
| **High Concurrency (`N=8 / 32 / 64`)** | `xhigh` | **`589.9 / 1,201.5 / 1,316.1 tok/s`** | `407.5 / 1,069 / 1,140` | *(single slot)* |: | ~250–450 |
| **Vision 1M (`ViT-G/14` VRAM-swap)** | `xhigh` | **`1.47 s`** *(warm `37.9 ms`)* | `4.70 s` | *(text only)* | *(text only)* | OOM at 1M |
| **WDDM Shared GPU Memory (Win11)** | 1M active | **`80 MB`** (`0 MB` spill) | `4,802 MB` |: |: | >4,000 MB |
| **Normalized Host CPU Usage** | 1M active | **`0.008–0.022` cores** | `0.722` cores |: |: | ~1–4 cores |

### 2. Long-Context Ladder (`32K` → `1,004,493` Tokens, `xhigh=512`, Live HTTP)

| Context Point | Prompt Tokens | Cold Prefill | Cold DFlash-2 Decode | Dual-Needle Recall | Warm Cached Tokens | Warm Restore TTFT | Warm Speedup | WDDM Shared GPU |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| **32K** | `31,467` | `1,809.3 tok/s` | `191.1 tok/s` *(warm `221.9`)* | **PASS** | `31,440` (`99.91%`) | `458.0 ms` | **`38.0×`** | `80 MB` |
| **131K** | `130,107` | `1,453.8 tok/s` | `124.0 tok/s` | **PASS** | `130,080` (`99.98%`) | `645.8 ms` | **`138.6×`** | `80 MB` |
| **524K** | `516,405` | `820.8 tok/s` | `75.2 tok/s` | **PASS** | `516,384` (`99.996%`) | `1,100.1 ms` | **`571.9×`** | `80 MB` |
| **875K** | `860,130` | `599.6 tok/s` | `59.9 tok/s` | **PASS** | `860,112` (`99.998%`) | `1,504.3 ms` | **`953.6×`** | `80 MB` |
| **True 1M** | **`1,004,493`** | **`542.1 tok/s`** | **`50.3 tok/s`** | **PASS** *(cold)* | **`1,004,464`** (`99.997%`) | **`1,726.9 ms`** | **`1,073.0×`** | **`80 MB`** |

### 3. Real Multi-Agent & Multi-Developer Concurrency (`xhigh=512`)

Glimmer Forge is designed to serve multiple developers or coding agents sharing a harness (e.g., Castor / OpenCode with a shared 2.8K system + tool prompt) while working concurrently on diverging long-context repositories:

| Multi-Agent Benchmark | Active KV / Setup | Result | WDDM Shared GPU |
|---|---|---|---:|
| **`5×~192K` Cold Real Castor Agents** | `947,296` tok across 5 independent repos + Castor tools | **`166.7 tok/s`** agg decode · **`5/5` recalled** · `0` leaks · `714.8 s` wall | `80 MB` |
| **`5×~192K` Simultaneous Warm Follow-Up** | `949,433` active tok across all 5 repos at once | **`5/5` cached (`947,184` tok = `99.76%`!)** · **`10.20 s`** wall · **`138.2 tok/s`** simul decode (`94.1` wall tok/s) · `0` leaks | `80 MB` |
| **Asymmetric 8-Worker SRPF (`300K..4K`)** | `887,327` tok (`300K, 200K, 150K, 100K, 80K, 50K, 16K, 4K`) | `ASYM_4K` done in **`6.55 s`** (`2.83 s` TTFT) alongside `ASYM_300K` at **`120.8 tok/s`** (`8.3 ms` TPOT); `6/8` text recall *(2 workers emitted tool calls)* | `80 MB` |
| **Swarm `N=8` (16K shared prefix)** | 8 concurrent agents hitting 16,209-tok shared prompt | **`9.78 s`** wall · **`7/8`** workers cached `16,176` tok via in-flight prefix dedup | `80 MB` |
| **Dynamic DFlash-2 Slot Recycling** | `N=12` requests on `--draft-slots 8` | Slots 8–11 dynamically promoted when 0–7 finish (`256.6 tok/s` agg on late slots; `promoted_verified=true`) | `80 MB` |
| **High-Concurrency Plain Continuous Batch** | `N=16 / 32 / 64` concurrent streams | **`713.1 / 1,201.5 / 1,316.1 tok/s`** decode (`568.7 / 848.5 / 901.3 tok/s` e2e agg) | `80 MB` |

### 4. Silicon Microbenchmark (`glimmer-forge.exe bench`)

| Mode | Batch `M` | Latency | Plain Throughput | Equivalent w/ 5× Spec |
|---|---:|---:|---:|---:|
| CUDA-Graph Decode (`kv=256`) | `M=1` | `18.65 ms/step` | `53.6 tok/s` | `268.1 tok/s` |
| CUDA-Graph Decode (`kv=256`) | `M=8` | `19.01 ms/step` | `420.8 tok/s` | `2,104.1 tok/s` |
| CUDA-Graph Decode (`kv=256`) | `M=16` | `20.10 ms/step` | `796.1 tok/s` | `3,980.5 tok/s` |
| CUDA-Graph Decode (`kv=256`) | `M=32` | `23.37 ms/step` | `1,369.0 tok/s` | `6,845.2 tok/s` |
| CUDA-Graph Decode (`kv=256`) | `M=64` | `41.16 ms/step` | `1,555.0 tok/s` | `7,775.1 tok/s` |
| Chunked Prefill (`kv=512..1024`) | `M=512 / 1024` | `216.4 / 431.2 ms` | **`2,366.3 / 2,375.0 tok/s`** |: |

---

## Quality & Exactness Verification

All 562 quality evaluation tasks ran under Meta's official **`reasoning_effort = "xhigh"` (`512`)** and **`T=1.0, top_p=0.95, top_k=64`** (`2,424,624` generated tokens, `0` raw marker leaks, `0` HTTP/runtime errors, `80 MB` WDDM Shared GPU, `0.0224` CPU cores across 72.6 minutes):

| Benchmark | Coverage | Result | Notes |
|---|---|---|---|
| **HumanEval** | **164 / 164 (100%)** | **`161 / 164` (`98.17%`)** | `99.4%` of completed (`2` truncated @ `16K`), `N=32`, `647.0 tok/s` |
| **GSM8K** | **200** | **`198 / 200` (`99.00%`)** | `0` truncations (`8K` cap), `N=32`, `697.8 tok/s` *(beats `v0.6.0`'s `97.5%`)* |
| **GPQA-Diamond (first 100)** | **100** *(exact `v0.6.0` subset)* | **`93 / 100` (`93.00%`)** | Beats `v0.6.0` (`92%`) & A100 `q8_0` ref (`91%`) |
| **GPQA-Diamond (full)** | **198 / 198 (100%)** | **`178 / 198` (`89.90%`)** | `98.3%` of completed (`178/181`; `16K` + `32K` retry, `17` trunc), `N=24`, `538.4 tok/s` |
| **ZE Speculation Exactness** | `spec-bench` (`T=1, seed=42`) | **`EXACT_MATCH=true`** | `first_diff=None` vs raw `M=1` at `279.1 tok/s` (`6.71 tok/step`) |
| **Hybrid Tree Monte Carlo** | `cargo test` (`200,000` trials) | **PASS (`< 0.005` err)** | Verifies marginal distribution preservation on root rejection sampling |
| **Kernel Numerical Self-Test** | `glimmer-forge.exe selftest` | **24 / 24 `bad=None`** | GPU vs FP32 CPU reference; `NO-GRAPH == GRAPH` bit-identical |
| **Rust Unit Tests** | `cargo test --release` | **6 / 6 PASS (`0.16 s`)** | Covers ATEM parser, Meta template, Radix rebind, partial-snap shadowing, Monte Carlo |

---

## Architecture

```mermaid
flowchart LR
    Client["OpenAI /v1/chat/completions<br/>Anthropic /v1/messages"] --> Server["Axum HTTP + SSE<br/>ATEM Tool/Think Parser"]
    Server --> Sched["Continuous Batch Scheduler<br/>SRPF · Mixed-Batch 192 · In-Flight Dedup"]
    Sched --> Radix["16-Tok CoW Radix KV Manager<br/>8,192 Global Pages (1M) + Host SWA/DF Snaps"]
    Sched --> Spec["Speculation Engine<br/>N=1: HybridDraftPlanner + M=64 SuffixV5<br/>N=2..8: Batched Exact ZE + Dynamic Slot Recycle"]
    Sched --> Vis["ViT-G/14 Vision<br/>On-Demand VRAM Swap (0 Idle VRAM)"]
    Radix --> CUDA["6 sm_86 CUDA/PTX TUs (96/96 Zero Spill)<br/>Q4TC MMA · FA8 INT8 · CUDA Graphs · HiDraft"]
    Spec --> CUDA
    Vis --> CUDA
```

### Core Engineering Choices

- **Zero-Spill `sm_86` CUDA/PTX Kernels (`cuda/*.cu`):**
  - `glimmer_gemm.cu`: Split-K `mma.sync.aligned.m16n8k16` FP16-accumulate Q4_K Tensor-Core GEMM (`Q4TC`) with fused RMSNorm/SwiGLU->Q8 quantization and fast `M=1..64` CUDA-Graph dispatch.
  - `glimmer_attn.cu`: INT8 Tensor-Core FlashAttention (`fa8_int8`) with golden-ratio dithering, 128-token paged `q4_1` global KV (`4.06 GiB` for 1M tokens) + `q8_0` SWA-2048 ring, and HiDraft distant-page selection.
  - `glimmer_dflash.cu`: 5-layer DFlash-2 drafter with fused context KV injection, FP16 Tensor-Core convolutions, and dynamic slot recycling (`--draft-slots`).
  - `glimmer_vision.cu`: 50-layer ViT-G/14 encoder loaded on demand into temporary VRAM (`--mmproj`) and immediately released after image encoding so 1M text serving pays zero idle VRAM.
  - `glimmer_w8a8.cu`: Opt-in single-pass WHT-256 rotated INT8 prefill (`--w8a8-prefill`).
- **16-Token Sub-Page CoW Radix Cache (`src/radix.rs`):**
  - Refcounted 128-token physical pages with 16-token sub-page boundary snapshots stored in normal pageable host RAM (preventing WDDM Shared GPU bloat on Windows 11).
  - Rebinds stale duplicate physical pages (`active_refs == 0`) on insertion so cold misses near 1M never pin dead pages, and checks both full-page and partial sub-page snapshots during reverse walk so later full pages never shadow earlier turn checkpoints.
- **Hybrid `N=1` / Exact ZE `N=2..8` Speculation (`src/planner.rs`, `src/spec.rs`, `src/scheduler.rs`):**
  - Single-stream (`N=1`) uses `M=64` `SuffixDrafterV5` for code-edit/copy bursts and `HybridDraftPlanner` (dynamic 8/16/24/32-node MLP-calibrated rejection-sampling tree + `DraftEcho` bigram voter) for general generation.
  - Multi-stream (`N=2..8`) uses batched Exact ZE trees (`k_blk=4/8`) with dynamic slot recycling so late-arriving requests are promoted into freed DFlash-2 slots automatically.

---

## System Footprint & Silicon Efficiency

Measured via Windows PDH GPU counters (`\GPU Process Memory`) and `Get-Process` across 1M-context serving on Windows 11:

| Resource | **Glimmer Forge `v0.1.0`** | `glimmer-turbo v0.6.0` | Improvement |
|---|---:|---:|---:|
| **WDDM Shared GPU Memory** | **`80 MB`** *(flat through 1M & 72 min)* | `4,802 MB` | **`60×` lower** |
| **Idle Host RAM (`WorkingSet64`)** | **`403 MB`** | `6,254 MB` | **`15.5×` lower** |
| **Dedicated VRAM (1M, 8 slots, DF-8)** | **`21.3 GiB`** (`~2.1 GiB` free) | `~22.4 GiB` (`1.6 GiB` free) | `+0.5 GiB` headroom |
| **Normalized Host CPU (active)** | **`0.0078–0.0224` cores** | `0.722` cores | **`32–92×` lower** |
| **CUDA Kernel Stack / Spill (`ptxas -v`)** | **`0 bytes`** across `96/96` entry fns |: | Zero register spill |
| **CPU Instruction Portability** | **`0` unguarded AVX-512** *(26 CPUID-guarded in `crc32fast`)* | `0` AVX-512 | Runs on any x86-64 CPU |

---

## CLI & Server Configuration

| Flag | Default | Description |
|---|---|---|
| `--model` / `GLIMMER_MODEL` | *(required)* | Path to `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `--draft` / `GLIMMER_DRAFT` | *(optional)* | Path to `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `--mmproj` / `GLIMMER_MMPROJ` | *(optional)* | Path to `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (VRAM-swap) |
| `--max-ctx` | `131072` | Total unified paged global KV capacity (up to `1048576` on 24 GB) |
| `--max-slots` | `8` | Max concurrent active SWA-2048 sequence slots |
| `--max-batch` | `1024` | Max chunked prefill tokens per step |
| `serve --host` / `--port` | `127.0.0.1` / `18020` | HTTP bind address and port |
| `serve --draft-slots` | `8` | Concurrent DFlash-2 ring slots (dynamically recycled as slots finish) |
| `serve --mixed-batch` | `192` | Sarathi-Serve prefill chunk budget while other slots are decoding |
| `serve --alias` | `muse-glimmer-1.5-30b` | Model ID advertised by `/v1/models` and `/health` |

**Per-Request Reasoning Control:**
- OpenAI `/v1/chat/completions`: defaults to Meta's `reasoning_effort = "xhigh"` (`512`). Supports `"none"`/`"off"` (`0`), `"low"` (`8`), `"medium"` (`32`), `"high"` (`256`), `"xhigh"` (`512`), `chat_template_kwargs.reasoning_effort`, and `enable_thinking: false`.
- Anthropic `/v1/messages`: defaults to `xhigh` (`512`); supports `thinking.type = "disabled"` and `reasoning_effort`.

---

## Provenance, Reproducibility & Known Limitations

### Binary Provenance (`v0.2.1`)

Latest release binary **`glimmer-forge.exe` (`v0.2.1`)** SHA-256 (`13,055,488 B`):
```text
CEB07D2B1561A5F382985DBDC0F6A4FB43D3D905D52973E93FC90BF02191131F
```

Release archive **`glimmer-forge-v0.2.1-win-cu131-sm86.zip`** SHA-256 (`5,610,042 B`):
```text
8AB2DC426DC1D63CC1E8B5CCE2887BD74672E8E277AD7A165D6E3ACD56025FB5
```

`v0.2.1` adds 2-tile/CTA `s_grid` shared-LUT warpsplit with `!NEEDS_XS` `k32` unrolling, 3-op `apply_sign4`/`apply_ksigns7`/`q3_h4_sub4_mask` bitmasks (`-33%` to `-40%` `LOP3`), streaming `__stcs` `W_i8` stores, 13-warp balanced `post_norm_add_rmsnorm_to_qe_kernel`, skips 52 redundant W8A8 IQ8 post-norm passes, deduplicates drafted `to=self` inline ATEM tool calls when real tool calls exist, and suppresses stray `<atem:invoke`/`</atem:*>` tags in streaming.

Prior `v0.1.1` binary **`glimmer-forge.exe`** SHA-256:
```text
8CC2538696F11B9FDCD5BA7E5DB6C77CD117B168FD768B9145432486E30E0E67
```

| Build Snapshot | SHA-256 (short) | Suites Verified Directly on This Binary |
|---|---|---|
| **Latest Release `v0.2.1`** | **`CEB07D2B`** | `41/41` `cargo test --release`, `selftest` `245 PASS / 0 FAIL`, `0` spills; Profile 1 (`262.5 W`: `M=1` `55.7 tok/s` / `95.9%` prac HBM, `CODE GEN 196.9`, `BURST 940.9`, `26.6K` prefill `2,682.8`, `N=8` `476.71` / `109.7%` unspeculated HBM, `logprobs` `1.465e-10`, `vision` `all_ok`, `opencode` `3/3`, `soak` `0` err); Profile 2 (`262.5 W` `2M`: `M=8` `281.8` `+26.8%`, `M=16` `418.3` `+13.5%`, `ZE 261.0` `+16.4%`, `10K` prefill `2,488.7`, `28K` decode `78.2` `+53.9%`, `N=8` `201.33`, `1,638 MiB` free); Profile 3 (`Unbound + Spellbreak LoRA`, `6144` cap: `0/16` refusals, `0/16` empty) |
| Prior Release `v0.2.0` | `A16BE733` | `cargo clippy --release --all-targets -- -D warnings` clean, `40/40` `cargo test --release`, `selftest` `245 PASS / 0 FAIL` (`16/16` exact graph parity), WSL Ubuntu release build + `selftest` PASS, Profile 1 (`350 W`: `3,577.6` @10K, `3,421.7` @25K, `2,936.8` @90K, `fa8_int8` KLD `0.000178` / `top1=1.0`, `112.3 tok/s` @28.8K verify, `N=20` `20/20`, `N=64` `64/64`, OpenCode `18.4 s` `115.84 tok/s`, HE `30/30` / GSM8K `29/30` / GPQA `27/30`), Profile 2 (`262.5 W`: `2,395.3` @10K, `2,152.8` @92K, `1,847.4` @28K `2M` serve, `W8A8` KLD `0.000018` / `top1=1.0`, `2M` pool `1,772 MiB` free), Profile 3 (`Unbound + Spellbreak LoRA`, `EXACT_MATCH=true`), end-of-run Castor trace audit (`7` requests, `75.7%` KV cache hit, `5.24` tok/step, `0` leaks) |
| Release `v0.1.1` | `8CC25386` | `0` Rust warnings, `11/11` `cargo test --release`, `24/24` `selftest` (graph vs no-graph bit-exact), OpenAI & Anthropic SSE tool/prose/disconnect suite, `3x` live OpenCode + `2x` live Castor multi-turn parallel tool-calling & Radix cache verification (`0` `<atem:` leaks, `80 MB` WDDM Shared GPU), independent read-only adversarial audit (`AUDIT_SENTINEL: PASS`) |
| Release `v0.1.0` | `8F783026` | `0` Rust & `0` CUDA warnings, `96/96` `ptxas -v` zero-spill, `6/6` `cargo test`, `24/24` `selftest` (identical `7,220,224 B` binary size to `9906E753`; only two `[[maybe_unused]]` attributes added) |
| `v0.1.0` RC4 | `9906E753` | `bench`, `spec-bench` (`EXACT_MATCH=true`, `279.1` ZE, `970.0` burst), Core/Tools/Vision/Swarm/`N=1..8` (`suite1`, `1.47 s` Vision, `9.78 s` Swarm, `589.9 tok/s` `N=8`), `dumpbin` portability check |
| `v0.1.0` RC3 | `191B0409` | **`5×~192K` Cold + `5/5` Simultaneous Warm (`947,184` cached, `10.20 s`, `138.2 tok/s` simul decode)**, `6/6` `cargo test`, `24/24` `selftest`, `suite1` |
| `v0.1.0` RC2 | `0844328F` | `875K` Cold + Warm (`599.6` pref, `59.9` dec, `1,504.3 ms` warm, `860,112` cached), **True 1M (`1,004,493` tok)** live HTTP NIAH + `1,726.9 ms` warm restore, Asymmetric 8-worker SRPF (`887K`) |
| `v0.1.0` RC1 | `1EE2ED85` | **562-case `xhigh=512` Quality Gate** (512K profile: HE-164 `98.17%`, GSM8K-200 `99.00%`, GPQA-100 `93.00%` / GPQA-198 `89.90%`), `32K / 131K / 524K` Context Ladder, `Sneo` 8-task comparison (`no-think` vs `xhigh`), live HTTP Code-Edit Burst, `N=16/32/64` & Dynamic DFlash-2 recycle |

Full machine-readable summaries and per-suite provenance are in [`results/MANIFEST.json`](results/MANIFEST.json).

### Known Limitations & Disclaimers

1. **Hardware & OS Scope:** All benchmarks were measured on a single **NVIDIA RTX 3090 24 GB (`sm_86`, `262.5 W` power limit)** on **Windows 11** with CUDA 13.1 and MSVC 19.44. Other GPUs, power limits, and OSes are unmeasured.
2. **Linux Support Status:** Cross-platform Linux compilation (`nvcc`/`ar`, `-fPIC`, POSIX `pread`/`read_at`) is implemented in `build.rs` and `src/gguf.rs`, and `.github/workflows/ci.yml` verifies tree hygiene and `build.rs` syntax, but **Linux GPU builds and runtime have not yet been tested on live Linux hardware**.
3. **Evaluation Nuances:**
   - The 562-case quality gate ran on the `512K` `v0.1.0` RC1 server profile (`1EE2ED85`, identical kernels/sampling) and recorded `2` truncated cases on HumanEval (`16K` cap) and `17` truncated cases on GPQA-Diamond (`16K` + `32K` retry cap).
   - In the True 1M live HTTP run, dual-needle recall (`recalled_both_cold=true`) was verified on the cold 1M pass; the warm 1M follow-up verified `1,004,464 / 1,004,769` cached tokens and `1,726.9 ms` TTFT (`1,073×`) with a 96-token budget (truncated inside `<|thought|>` before final answer), so warm-turn needle recall was not separately asserted.
   - In the Asymmetric 8-worker SRPF run (`887K` active KV with Castor tools attached), `6/8` workers returned both needles in text while `2/8` (`ASYM_80K`, `ASYM_16K`) chose to invoke attached tools.
   - The `N=12` dynamic DFlash-2 recycling gate checks aggregate late-slot throughput (`64.2 tok/s` avg on 256-token slots 8–11 vs `46.0 tok/s` on 32-token slots 0–7) rather than per-slot telemetry counters.
4. **Security Disclaimer:** `glimmer-forge serve` is an **unauthenticated local inference server** bound to `127.0.0.1` by default. Do **not** bind it to `0.0.0.0` or expose it to untrusted networks without placing it behind an authenticating reverse proxy and firewall.
5. **Model-Specific Design:** `v0.1.0` targets **Meta Muse Glimmer 1.5 30B INT4 (`Q4_K`)** + DFlash-2 + ViT-G/14 GGUF layouts specifically and is not a general-purpose multi-architecture engine.

---

## License & Third-Party Attributions

Glimmer Forge is released under the **[MIT License](LICENSE)**.

`src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [`oscarsantanaarias/Sneo`](https://github.com/oscarsantanaarias/Sneo) under the MIT License (`Copyright (c) 2026 Oscar Santana`). Full license text and clean-room algorithmic attributions (`OrtariaCore/Glimmer-3090`, `fjlmcm/glimmer-apex`, `lxe/mgx`, HiDraft, `ashalliants/ninfer-3090`, `ggml-org/llama.cpp`, `turboderp/exllamav3`) are included in **[`NOTICE`](NOTICE)**.
