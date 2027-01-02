<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="Glimmer Forge v0.4.0" src="docs/assets/banner-dark.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ApatheticMioz/glimmer-forge/releases/latest"><img src="https://img.shields.io/badge/release-v0.4.0-blue.svg" alt="Release v0.4.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="#build-from-source"><img src="https://img.shields.io/badge/CUDA-12%2F13%20RTX%203090%20%2F%20Ampere%2B-76B900.svg" alt="CUDA 12/13 for RTX 3090 and Ampere+ NVIDIA GPUs"></a>
  <a href="#profiles"><img src="https://img.shields.io/badge/KV-1M%20%2F%202M-orange.svg" alt="1M / 2M KV"></a>
  <a href="#verification"><img src="https://img.shields.io/badge/tests-555%2F555-success.svg" alt="555/555 tests"></a>
</p>

<p align="center">
  <a href="#profiles">Profiles</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="#http-api">API</a> |
  <a href="#architecture">Architecture</a> |
  <a href="#cli-and-environment">CLI &amp; Env</a> |
  <a href="#build-from-source">Build</a> |
  <a href="#verification">Verification</a> |
  <a href="#contributors">Contributors</a>
</p>

Glimmer Forge is a native Rust + CUDA inference engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs, including a single 24 GB RTX 3090 (also field-tested on 20 GB RTX A4500, RTX 3090 Ti, and 16 GB Blackwell RTX 5060 Ti). One binary loads standard GGUF weights, runs 1M and 2M unified KV pools with native fused LoRA and ViT-G/14 vision, keeps Profile 1 WDDM shared GPU usage flat at `98-100 MiB` (`51x to 77x` lower than `QEngine v2.7.1`), and serves OpenAI and Anthropic HTTP/SSE APIs.

---

## Profiles

All three profiles run from the same `glimmer-forge` executable with standard GGUF weights.

| Profile | Target model | Drafter | Unified KV pool | Best for |
|---|---|---|---|---|
| 1: 1M Q4_K | Meta INT4 Q4_K or Unsloth UD-Q4_K_XL | Meta DFlash-2 Q4_K | 1,048,576 tokens | General coding and reasoning, high prefill and batch throughput |
| 2: 2M Ora 3.1bpw | Ora 3.1bpw (mixed-IQ; ISTA GSQ-RCO IQ3_XXS also loads) | Meta DFlash-2 Q4_K | 2,097,152 tokens | Largest unified KV pool and fastest raw M=1 decode |
| 3: Abliterated + LoRA | Unbound INT4-Q4_K + optional Spellbreak F16 LoRA | Unbound DFlash-2 Q4_K | 1,048,576 tokens | Abliterated serving and runtime multi-adapter LoRA |

Profile 2 (`Ora 3.1bpw` or `ISTA GSQ-RCO IQ3_XXS`) requires the Meta INT4 `mmproj` file (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`). `validate_mmproj_compat` rejects the ISTA Q8_0-only projector with an error.

`--swa-kv-type q8_0|q4_1` selects the sliding-window attention KV quantization, with `q8_0` as the default. `q4_1` uses 25.14 MiB/slot and `q8_0` uses 42.73 MiB/slot, saving 2.20 GiB at N=128 concurrent slots. `SuffixDrafterV5` runs separately from the DFlash-2 slot cap. The LM head runs as a single-pass M=128+ chunked decode.

Per-GPU maxima and recipes: [Serving profiles](docs/SERVING_PROFILES.md). `GLIMMER_SNAPSHOT_CACHE_MIB=2048`/`4096` is for multi-agent full-DFlash caching vs. the lean `384 MiB` default holding 8 Q8 / 15 Q4_1 snaps via DFlash-stripping.

```powershell
# Recommended presets (v0.4.0): --profile fills sizing, explicit flags win.
# Profile 1: 1M unified pool (Meta INT4 or Unsloth UD-Q4_K_XL)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --profile p1 `
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b

# Profile 2: 2M unified pool (Ora 3.1bpw)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --profile p2 `
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b

# Profile 3: Abliterated + Spellbreak F16 LoRA
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --lora "path\to\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf:1.0" `
  --profile p3 `
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b

# Explicit equivalents (same sizing as the presets above)
.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 1048576 --max-slots 64 --swa-kv-type q4_1 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b

.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --max-ctx 2097152 --max-slots 8 --swa-kv-type q4_1 --max-batch 2048 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 512 --alias muse-glimmer-1.5-30b

.\glimmer-forge.exe `
  --model  "path\to\Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf" `
  --draft  "path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --lora "path\to\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf:1.0" `
  --max-ctx 1048576 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 `
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

---

## Benchmarks

All numbers in this section use Windows 11, one RTX 3090 24 GB, 32 GB system RAM, CUDA 13.1, and a 262.5 W power cap. Meta sampling is temperature=1.0, top_p=0.95, top_k=64, and min_p=0.0. RTX 3090 ceilings are 843.6 / 936.2 GB/s HBM, 284 TOPS INT8 TC, and 142 TFLOPS FP16 TC.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
    <img alt="glimmer-forge RTX 3090 head-to-head and memory efficiency benchmarks" src="docs/assets/benchmarks-dark.svg" width="100%">
  </picture>
</p>

### Table 1: Offline All-52-Layer Roofline (`glimmer-forge bench` and `spec-bench`, 262.5 W)

Measured on `v0.2.5` (`cd2ba62` / `93e73f6`) with unified `uint4` `xq4`, persistent `Q4TC_QE` decode (`M=17..96`), and zero-spill `mbarrier` global `Q4_1` attention.

| Profile | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=512 | M=1024 | M=2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 UD-Q4_K_XL | 18.40 ms | 18.29 ms | 18.66 ms | 20.88 ms | **23.73 ms** (`1,348.8 tok/s`) | **30.45 ms** (`2,101.6 tok/s`) | 48.09 ms | 160.53 ms | 314.61 ms (`3,254.9 tok/s`) | - |
| P2 2M ISTA IQ3_XXS | 17.31 ms (`57.8 tok/s`) | 27.38 ms | 25.10 ms (`318.8 tok/s`) | 30.35 ms (`527.3 tok/s`) | 44.37 ms (`721.2 tok/s`) | 72.39 ms (`884.2 tok/s`) | 115.64 ms (`1106.8 tok/s`) | 326.18 ms (`1569.7 tok/s`) | 454.19 ms (`2254.6 tok/s`) | 804.76 ms |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | 19.93 ms | 22.48 ms | 22.61 ms | 21.25 ms | 25.10 ms | **31.57 ms** | 52.53 ms | 162.67 ms | 327.08 ms | - |

`v0.2.5` (`93e73f6`) further trims P1 `M=32`/`M=64` to `23.58` / `30.15 ms` and P3 `M=64` to `31.27 ms` (all-52-layer `glimmer-forge bench`). `M=4/8/16/512` on P3 are unchanged from `v0.2.4`.

Profile 2 (`ISTA IQ3_XXS`, 2M KV) refreshed for `v0.3.9` on an RTX 3090 at `262.5 W`: `M=1` `17.31 ms` (`57.8 tok/s`), `M=8` `25.10 ms` (`318.8 tok/s`), `M=16` `30.35 ms` (`527.3 tok/s`), `M=32` `44.37 ms` (`721.2 tok/s`), `M=64` `72.39 ms` (`884.2 tok/s`), `M=128` `115.64 ms` (`1106.8 tok/s`), `M=512` `326.18 ms` (`1569.7 tok/s`), and `M=1024` `454.19 ms` (`2254.6 tok/s`). The `M=4` and `M=2048` cells in the P2 row retain the `v0.2.5` values above.

`spec-bench` checks Zero-Entropy exactness and measures draft speedup (`v0.2.5` baseline; `v0.3.0` 82-SM fused LoRA lifts P3 ZE to **`261.0 tok/s`**, `+59.1%`; `v0.3.2` adds long-ctx, DFlash, and `N=8` kernel/scheduler updates summarized after Table 2):

| Profile | ZE tok/s | Code Edit tok/s | EXACT_MATCH |
|---|---|---|---|
| P1 UD-Q4_K_XL | **261.2-305.3** | **938.6-1,108.8** | true |
| P2 2M ISTA IQ3_XXS | **199.2** | **596.6** | true |
| P3 Unbound + Spellbreak F16 LoRA:1.0 | **261.0** (`v0.3.0`; `175.7` in `v0.2.5`) | **845.3** | true |

Profile 2 `CODE GEN` is `147.7 tok/s` in `v0.3.9`, with `CODE EDIT` at `596.6 tok/s` in the table above, and P2 draft latency of `4.07-4.18 ms`.

### Table 2: Same-Box Head-to-Head (`v0.3.10` vs `QEngine v2.7.1`, RTX 3090 @ 262.5 W, Windows 11)

Same-box measurements (`262.5 W` cap, Win11, 32 GB RAM, `--release --locked`) comparing `glimmer-forge v0.3.10` (P1 `UD-Q4_K_XL` + Meta DFlash-2, `2026-12-30` receipts) against **`QEngine v2.7.1`** (`6c62e6d`, Meta INT4 safetensors + assistant drafter). Both Forge wins and QEngine leads are shown in full.

| Workload | `glimmer-forge v0.3.10` (P1) | `QEngine v2.7.1` (`6c62e6d`) | Notes |
|---|---:|---:|---|
| `club-3090` Narrative (`greedy / T=0.6 / Meta T=1.0`) | **166.4 / 211.7 / 185.5 tok/s** | 161.8 / 153.4 / 141.1 tok/s | **Forge sweeps 3-0** (`TTFT 44.3-49.1 ms` vs `68.6-83.7 ms`) |
| `club-3090` Code (`greedy / T=0.6 / Meta T=1.0`) | 165.1 / 170.4 / 163.1 tok/s | **218.6 / 208.3 / 218.7 tok/s**\* | \*QEngine `QE_THINK_TAIL=auto` force-closes reasoning; Forge TTFT `30.6-50.9 ms` |
| Multi-turn Band B (`12K-20K`) Warm TTFT / Prev-Hit | **1,168.7 ms** / 99.94% | 1,209.9 ms / 100.00% | **Forge `-3.4%` TTFT**; Band A `402.5 ms` / `99.30%` prev-hit |
| `N=8` Multi-Project (`8192`) Wall / E2E Combined | **103.39 s** / 988.8 tok/s (`8/8` stop) | 109.95 s / **1,012.7 tok/s** | **Forge `-6.6 s` wall**, **peak 2s `811.0` vs `764.7`**, TTFT p50 **`14.0` vs `16.1 s`**; QEngine leads steady (`742.1` vs `586.5`) |
| Controlled `B=8` (`pt=9138`) `T=0 / T=1` | **801.6 / 747.1 tok/s** (`v0.3.2`) | 768.0 / 730.9 tok/s | **Forge leads both `T=0` (`+4.4%`) and `T=1` (`+2.2%`)** (`v0.3.2` receipt) |
| Free VRAM (`club / 480K / 900K / N=8`) | **1,892 / 1,948 / 1,863 / 1,931 MiB** | 325 / 293 / 285 / 320 MiB | **Forge `5.8x to 6.6x` more free VRAM** |
| WDDM `process_shared` (`480K / 900K / N=8`) | **100.0 MiB flat** (P1) | 5,124-7,748 MiB | **Forge `51x to 77x` less** (P2 maps `2,570 MiB` host `token_embd`, excess `93.8 MiB`) |
| Host RAM WorkingSet (post-`N=8`) | **2.45 GiB** (`2,508 MiB`) | 6.07-8.65 GiB (`6,219-8,858 MiB`) | **Forge `2.5x to 3.5x` less WorkingSet** (`v0.3.10` receipt) |
| Weight Format & Extras | **GGUF, 2M IQ3_XXS, F16 LoRA, ViT-G/14, MP4** | HF INT4 safetensors | Single binary, OpenAI + Anthropic, JSONL diagnostics, Prometheus `/metrics` |

Historical `480K` / `900K` decode receipts from `f9d8c5c` (`2026-12-30`, retained without re-run during the `v0.3.10` verification pass) are kept separate from Table 2 so they are not presented as `v0.3.10` measurements. Rows labeled `v0.3.2` keep that release's receipts; earlier `step_ms` and `v0.3.0` H2H receipts remain archived in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/](results/).

| Historical long-context workload (`f9d8c5c`, not re-run on `v0.3.10`) | `glimmer-forge` `f9d8c5c` (P1) | `QEngine v2.7.1` (`6c62e6d`) | Notes |
|---|---:|---:|---|
| `480K` Cold / Warm Decode (`tok/s`) | 75.0 / 73.8 tok/s | **82.7 / 85.2 tok/s** | `v0.3.2` `step_ms`: `28.26/28.87` vs QEngine `32.65/32.63`; QEngine leads warm TTFT (`92.3` vs `596.7 ms`) |
| `900K` Cold / Warm Decode (`tok/s`) | **66.5** / 59.9 tok/s | 64.5 / **74.2 tok/s** | `v0.3.2` `step_ms`: `34.28/37.25` vs QEngine `38.51/38.83`; QEngine leads warm TTFT (`352.5` vs `898.6 ms`) |

### v0.4.0 measurements (receipts on `1a05658`, tag `c7a4dc1` adds shutdown/test fixes; RTX 3090 @ 262.5 W, Windows 11)

I measured the profiles on one RTX 3090 (24 GB) at a 262.5 W cap and I keep the QEngine v2.7.1 comparison in the same table so I can see both the wins and the remaining gaps.

| Workload | v0.4.0 (P1 `UD-Q4_K_XL`, 1M) | QEngine v2.7.1 | Notes |
|---|---|---|---|
| Club `ms/step` | beats QEngine on 5/6 cases | 26.15-30.41 ms | Only Narrative `greedy_t0` loses, 26.76 vs 26.15 ms |
| Club TTFT | beats QEngine on 6/6 cases | 68.63-83.68 ms | v0.4.0 range 30.68-48.60 ms |
| Long context `ms/step` | beats QEngine on 4/4 phases | 32.63-38.83 ms | v0.4.0 range 30.60-36.28 ms |
| Long context decode | beats QEngine on 3/4 phases | 64.50-85.16 tok/s | 900K warm loses on draft acceptance, not step speed |
| Multi-project N=8 wall | **89.94 s** | 109.95 s | v0.4.0 steady 561.51 tok/s vs QEngine 742.12 tok/s |
| Multi-project N=16 steady / peak | **682.3 / 755.4 tok/s** | no N=16 receipt | v0.4.0 N=16 wall 181.79 s |

Profile 2 (`Ora 3.1bpw`, 2M, `--swa-kv-type q4_1`): Gate64 `c=8` 409.2 tok/s and Gate256 `c=8` 399.8 tok/s, Multiproj N=8 steady / peak 402.7 / 527.5 tok/s, and Club Code 161-171 tok/s. The published v0.4.0 CI run recorded `550` passed and `2` GPU-filtered tests; the current tree with post-release fixes passes `555/555` unit tests locally, P1/P2/P3 profile presets (`--profile p1/p2/p3`, `q4_1`) `selftest` PASS, `105/105` edge hammer, and `COLD`/`WARM`/`DISK` KV parity OK.

### Concurrent Coding Agents (Castor)

HTTP/SSE runs on `v0.3.3` (RTX 3090 @ `262.5 W`, Win11, 32 GB RAM) executing 8 and 16 concurrent multi-turn coding agents orchestrated via [Castor](https://github.com/usecastor/castor), with `0` radix evictions, `0` HiDraft strips, and `0` preemptions across all three runs. Full counters in [results/multiagent_v033.json](results/multiagent_v033.json).

| Profile (`GLIMMER_SNAPSHOT_CACHE_MIB`) | Sustained Decode | Prompt / Gen Tokens | Cache Hit | Spec `tok/step` (Cum.) | WDDM Shared / Free VRAM | Outcomes |
|---|---:|---:|---:|---:|---:|---|
| P1 `n=8` `UD-Q4_K_XL` (`4096 MiB`, `162` reqs, `16m 23s`) | **`680.0 tok/s`** (`85.0`/stream, `43.3 ms/step`) | `4.38M` / `240.0K` | **`96.32%`** | **`4.174`** (`3.682` win) | **`100.0 MiB`** flat / **`1.72 GiB`** | `8/8` (`298/298` tests) |
| P2 `n=8` `2M ISTA IQ3_XXS` (`2048 MiB`, `107` reqs, `18m 44s`) | **`256.3 to 261.3 tok/s`** (`32.7 to 33.4`/stream, `95.0 ms/step`) | `2.59M` / `230.7K` | **`95.19%`** | **`3.194`** (`3.177` mid) | `+95.8 MiB` excess\* / **`1.26 GiB`** | `8/8` (`296/296` tests) |
| P1 `n=16` `q4_1` `UD-Q4_K_XL` (`4096 MiB`, `279` reqs, `15m 31s`) | **`889.4 tok/s`** peak (`55.7`/stream, `44.4 ms/step`; `571.7` heavy prefill) | `8.15M` / `396.6K` | **`96.05%`** | **`2.974`** | **`100.0 MiB`** flat / **`1.23 GiB`** (`60.4%` KV) | `16/16` (`583/583` tests) |

\* P2 pins `2,570.24 MiB` host BF16 `token_embd` (`2,666.0 MiB` total WDDM shared, zero spillover). Snap eviction totals: P1 `n=8` had `0` during the `680.0 tok/s` window (`345` final); P2 `n=8` had `225` final; P1 `n=16` had `604` final (`56` CUDA graphs, `0` drops).

### Community Field Reports

Independent user reports across Windows and native Linux hardware (recorded verbatim from GitHub issues/PRs and `r/LocalLLaMA`):

| Reporter & Source | Hardware & OS | Setup | Reported Field Results |
|---|---|---|---|
| [@paciox](https://github.com/paciox) / `tracagnotto` ([Issue #12](https://github.com/ApatheticMioz/glimmer-forge/issues/12), `r/LocalLLaMA`) | **RTX A4500 20 GB**, Windows 11 | Meta INT4 `Q4_K` + DFlash-2, `500K` KV pool, `1` slot, `xhigh` in OpenCode | `136` turns Rust main agent: **`92 tok/s`** up to `271K` (`311K` compaction in `5m 18s`); `1,144` turns subagents: **`103 tok/s`** up to `273K` (`99.7%` cache hit, `~0.5 s` median TTFT); `87` turns C++: **`78 tok/s`** up to `211K`. (`v0.3.1` 58-request trace isolated the `v0.3.2` `SnapCache`/`HiDraft` fix; `v0.3.1`/`v0.3.3` `1M`-over-`500K` multi-session report at `86-121 tok/s` motivated `v0.3.5` `SnapCache` tiering and opt-in RAM/disk KV tiers. A `v0.3.5` disk-KV field report and on-disk header scan drove the `v0.3.6` disk-KV recovery fixes, and Windows RTX A4500 20 GiB disk-tier verification followed.) |
| [@mkjplayer](https://github.com/mkjplayer) ([Issue #12](https://github.com/ApatheticMioz/glimmer-forge/issues/12), [PR #16](https://github.com/ApatheticMioz/glimmer-forge/pull/16), [Issue #21](https://github.com/ApatheticMioz/glimmer-forge/issues/21)) | **RTX 3090 24 GB** (`280 W`), native Linux (Debian 12 PVE LXC, CUDA `13.2`); **RTX 5060 Ti 16 GiB** (Blackwell), native Linux eGPU | Unbound INT4 `Q4_K` + `mmproj`, `1M` pool (`-np 4`), `swa q4_1`; RTX 5060 Ti `512K` pool (`-np 2`) and `mbarrier.inval` work; Blackwell (RTX 50-series) / Ada (RTX 40-series) CUDA hardening and configurable `--min-free-vram-mib` in [Issue #21](https://github.com/ApatheticMioz/glimmer-forge/issues/21) | Cold prefill: `64K` **`2,741.4`**, `128K` **`2,424.9`**, `256K` **`1,940.6`**, `2x488.3K` (`976.6K`, `93.1%` pool) **`1,454-1,460 tok/s`** with **`99.99%`** concurrent warm resume (`791/947 ms` TTFT); `94K` warm decode **`304.0 tok/s`**; speculative JSON **`181.6-330.0 tok/s`**; post-1M 2-image PNG **`138.4 tok/s`** (`1,469 MiB` free). |
| [@ChriZzn](https://github.com/ChriZzn) ([PR #8](https://github.com/ApatheticMioz/glimmer-forge/pull/8), [PR #15](https://github.com/ApatheticMioz/glimmer-forge/pull/15)) | **RTX 3090 & RTX 3090 Ti 24 GB**, native Linux (Ubuntu 24.04, CUDA `13.3`) | Meta INT4 `Q4_K` + DFlash-2 | Full-pool 4-stream admission: `141 -> 351 tok/s` (`23.5 s -> 0.3 s` slowest TTFT); `8x32K` concurrent reuse: `4/8 -> 8/8` (`49.5 s -> 2.4 s` max TTFT); `6.4K` shared system prompt with short message: `1.91 s (0 cached) -> 0.35 s (6,448 cached)`. |

### Table 3: Production HTTP Serving and Quality (262.5 W, Meta sampling)

Production HTTP serving from `production_gate.py` (P1 refreshed for `v0.3.10`, P2 refreshed for `v0.3.9`, P3 from `v0.3.0` baseline; 262.5 W, Meta sampling): **all three profiles pass `6/6`** with `0` errors and `<= 144.1 MiB` soak RSS growth (`--snapshot-cache-mib` default `384 MiB`).

| Profile | production_gate.py | Asymmetric (TTFT / TPOT p50) | Sat `c=8` aggregate | Soak VRAM Δ / RSS Δ / WDDM Shared |
|---|---|---|---|---|
| P1 UD-Q4_K_XL (1M/8, `v0.3.10`) | **6/6** | **137.4 / 10.4 ms** | **573.4 tok/s** | `+67.0 MiB` / `+0.11 MiB` / **`100.0 MiB`** |
| P2 2M ISTA IQ3_XXS (2M/8, `v0.3.9`) | **6/6** | 332.6 / 21.8 ms | 358.5 tok/s | `0.0 MiB` / `+2.5 MiB` / `2,666.0 MiB`* |
| P3 Unbound + Spellbreak F16 LoRA:1.0 (1M/8, `v0.3.0`) | **6/6** | 330.1 / 12.5 ms | 356.2 tok/s | `-3.0 MiB` / `+144.1 MiB` / **`100.0 MiB`** |

\* P2 intentionally maps `2,570.24 MiB` host BF16 `token_embd` (`93.8 MiB` excess). Earlier `v0.2.5` P1 vision (`2.8 s`), P2 8-stream 2M endurance (`955.8K` KV, `0` leaks), and P3 abliteration (`5/5` cap, `12/12` benign, `16/16` harmful, `0` refusals) gates remain verified.

Profile 2 in `v0.3.9`: `production_gate` `6/6`, asymmetric short TTFT p50 `332.6 ms`, saturated `c=8` aggregate `358.5 tok/s`, and `0 B` VRAM growth.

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

Prebuilt Windows releases are built from source on GitHub Actions (`windows-2022`, CUDA 13.1, RTX 3090 / Ampere+ NVIDIA GPUs) and signed with GitHub build-provenance attestations via `actions/attest-build-provenance@v4`. Releases ship as two split archives plus `SHA256SUMS.txt`:

- `glimmer-forge-v0.4.0-win-x64-sm86.zip` (`~15.6 MB`): `glimmer-forge.exe` + `LICENSE`, `NOTICE`, `README.md` (sufficient on its own if CUDA Toolkit 13.1 is installed).
- `cuda131-runtime-dlls-win-x64.zip` (`~404 MB`, optional): `cublas64_13.dll`, `cublasLt64_13.dll`, and `cudart64_13.dll` for machines without a local CUDA 13.1 SDK install (download once and reuse across Forge releases).

1. Download `glimmer-forge-v0.4.0-win-x64-sm86.zip` (and `cuda131-runtime-dlls-win-x64.zip` if you do not have CUDA Toolkit 13.1 installed) plus `SHA256SUMS.txt` from [releases](https://github.com/ApatheticMioz/glimmer-forge/releases/latest) and verify provenance:

```bash
gh attestation verify glimmer-forge-v0.4.0-win-x64-sm86.zip --repo ApatheticMioz/glimmer-forge
# Optional, if you downloaded the CUDA 13.1 runtime pack:
gh attestation verify cuda131-runtime-dlls-win-x64.zip --repo ApatheticMioz/glimmer-forge
```

2. Extract `glimmer-forge.exe` (and, if needed, extract the three DLLs from `cuda131-runtime-dlls-win-x64.zip` into the same folder) and run one of the profile commands under Profiles.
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
| GET /metrics | Prometheus exposition (`vllm:*` + `forge_*` metrics, including `forge_kv_disk_dropped_total`, `forge_kv_disk_drops_by_reason_total{reason,kind}`, `forge_kv_disk_free_bytes`, and `forge_kv_disk_reserve_bytes`; `/metrics.json` removed in `v0.3.2`). Per-request restore diagnostics appear at `RUST_LOG=info,glimmer_forge::radix=debug` |
| GET /props | Server properties and active model alias (`llama.cpp` shape) |
| GET /slots | Active slot snapshots (`llama.cpp` shape) |
| POST /tokenize, POST /detokenize | Tokenize and detokenize endpoints |
| GET /v1/models | Lists the configured `--alias` with enriched model metadata |
| POST /v1/chat/completions | OpenAI chat completions (SSE or non-streaming, tools, base64 images, MP4 video via external `ffmpeg`/`ffprobe`, logprobs, reasoning_effort, `return_progress`, `stream_options.include_usage`, `ignore_eos`, `cache_prompt`) |
| POST /v1/messages | Anthropic Messages API (SSE or non-streaming, thinking, tool_use / tool_result, base64 image, cache_read_input_tokens) |
| POST /v1/messages/count_tokens | Anthropic token counting endpoint |

ATEM tool calls are validated against the declared `tools` list. Undeclared names are rejected (no tool call is emitted), duplicated names such as `bash.bash` or `read_file.read_file` canonicalize to the declared name, and namespace-qualified names (`ns.bash`) are accepted only when declared through a namespace tool entry. Requests without `tools` keep free-form parsing. Streaming emits complete tool calls when the turn ends rather than incremental `delta.tool_calls` chunks.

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

Reasoning control defaults to `xhigh` (512); set `GLIMMER_DEFAULT_REASONING_EFFORT` to change the default for requests that omit `reasoning_effort` (invalid values fail at startup). Both endpoints accept these effort values:

| Value | Budget |
|---|---|
| none, off, minimal, disabled, "0" | 0 |
| low | 8 |
| medium | 32 |
| high | 256 |
| xhigh | 512 |

On `/v1/chat/completions`, the server accepts `reasoning_effort`, `chat_template_kwargs.reasoning_effort`, or `enable_thinking: false`. On `/v1/messages`, the server accepts `reasoning_effort` or `thinking: { "type": "disabled" }`. While reasoning is active, `--thinking-answer-reserve` (env `GLIMMER_THINKING_ANSWER_RESERVE`, default `auto`) keeps output tokens for the answer and lets the model finish the answer instead of spending the whole budget inside `to=self`. The effective output cap is `min(max_tokens, max_ctx - prompt_tokens)`. `auto` keeps `min(max(512, cap/4), cap/2)` counted output tokens for `cap >= 256`; below 256 it disables itself so short requests keep normal speculative decode instead of running plain decode inside the forced-close burst window. It also disables itself when the reserve cannot fit alongside the injected close header (`<|eom|><|start|>assistant to=user<|message|>`) plus at least one reasoning token. If the model emits EOT immediately after the injected header with no answer or tool-call tokens, the server reports `finish_reason: "length"` (`max_tokens` on `/v1/messages`) instead of a silent empty `stop`. An explicit `--thinking-answer-reserve N` is honored exactly; `N` larger than the effective cap can fit is rejected with HTTP 400, and `0` disables the reserve. At `reasoning_limit` the server injects the Muse close header and then resumes normal sampling in `to=user`. The leading `<|eom|>` token is emitted to parsers/SSE but excluded from `completion_tokens` (matching other control tokens); the remaining injected header tokens count in `completion_tokens`, not `reasoning_tokens` or content. Stop strings are ignored inside the injected header and only scan answer output after it. Logprobs cover sampled tokens; injected protocol tokens are emitted without logprob entries. Forced close works with `ignore_eos`, `logprobs`, tools, and ATEM/JSON grammar guards (grammar guards are bypassed for injected protocol tokens only); with tools, the answer segment is still `to=user` and tool calls remain possible via normal ATEM emission. `response_format` JSON mode disables thinking and therefore does not use the reserve. Startup and request planning validate that the tokenizer defines `<|eom|>`, `<|start|>`, `<|message|>`, and `<|eot|>` as special tokens; missing or malformed Muse controls fail with an explicit error instead of panicking or emitting literal control text.

`/v1/chat/completions` supports `logprobs` (bool) and `top_logprobs` (integer 0..=20) through GPU LSE kernels. Invalid types, out-of-range values, or `top_logprobs` without `logprobs: true` return HTTP 400.

### Structured Output (`response_format`)

`POST /v1/chat/completions` accepts `response_format` with `json_object` or `json_schema`. `json_schema` uses a Draft 2020-12 schema supplied under `json_schema.schema`, and both types are enforced during generation by `llguidance` grammar masks. When the GPU top-64 candidates contain no token allowed by the grammar, the engine falls back to an automatic full-vocab scan of `logits_raw` under the same mask. Invalid or unsupported `response_format` values, including a non-object `json_schema.schema`, return HTTP 400, and a request that requires grammar enforcement but has no grammar engine available returns HTTP 503. When a fallback token is emitted, its `logprobs` are reported from the exact pre-mask full-vocab logit, so fallback tokens do not lose their logprob values.

By default, both `json_object` and `json_schema` requests get a 64-character bound on runs of inter-token JSON whitespace. The server adds this bound through `x-guidance` with the `JSON_WHITESPACE` pattern, and a user-supplied `x-guidance` value replaces the default. Validation is strict: `json_schema.strict` must be a bool when present, and `json_schema.name` must be a non-empty string when present. Bad values return HTTP 400. With `GLIMMER_ATEM_GRAMMAR=1`, a request with no usable tool names returns HTTP 400, and a request that needs grammar enforcement without a grammar engine returns HTTP 503. The full-vocab fallback also applies to ATEM grammar enforcement, not only to `json_object` and `json_schema`.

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
    Sched --> Radix["16-token CoW Radix KV cache<br/>src/radix/ (384 MiB SnapCache)"]
    Sched --> Spec["Speculation<br/>DFlash-2 + HybridDraftPlanner + SuffixV5"]
    Sched --> Vis["ViT-G/14 vision<br/>src/vision.rs + cuda/vision/ (on-demand VRAM swap)"]
    Radix --> CUDA["CUDA/PTX kernels<br/>cuda/ (Q4TC, MixedIq, W8A8, fa8_v2)"]
    Spec --> CUDA
    Vis --> CUDA
```

### Source map

| Path | Responsibility |
|---|---|
| [`src/chat/`](src/chat/) | Compiled Muse ATEM chat template renderer, incremental chunking, `quick-xml` tag parsing ([`atem_tags.rs`](src/chat/atem_tags.rs)), declared-tool-name-enforcing ATEM parser, stream-safe parser that suppresses tool blocks while streaming (complete tool calls emitted at turn end), `llguidance` structured outputs ([`json_guard.rs`](src/chat/json_guard.rs)), opt-in ATEM Lark grammar ([`atem_grammar.rs`](src/chat/atem_grammar.rs)) |
| [`src/server/`](src/server/) | Axum HTTP/SSE router ([`openai.rs`](src/server/openai.rs), [`anthropic.rs`](src/server/anthropic.rs), [`stream.rs`](src/server/stream.rs), [`health.rs`](src/server/health.rs), [`types.rs`](src/server/types.rs)) |
| [`src/engine/`](src/engine/) | Forward passes, KV pool, graph capture, LM head, roofline / bench layers ([`bench_roofline.rs`](src/engine/bench_roofline.rs), [`lm_head.rs`](src/engine/lm_head.rs), [`kv_pool.rs`](src/engine/kv_pool.rs)) |
| [`src/ffi/`](src/ffi/) | CUDA FFI bindings ([`attn.rs`](src/ffi/attn.rs), [`gemm.rs`](src/ffi/gemm.rs), [`iq.rs`](src/ffi/iq.rs), [`dflash.rs`](src/ffi/dflash.rs), [`kernels.rs`](src/ffi/kernels.rs), [`vision.rs`](src/ffi/vision.rs)) |
| [`src/scheduler/`](src/scheduler/) | Single-GPU-thread continuous batching, SRPF admission, mixed prefill / decode, piggybacking, speculation state, [`logprobs.rs`](src/scheduler/logprobs.rs) |
| [`src/dflash/`](src/dflash/) | DFlash-2 draft / graph / HiDraft weights and draft execution |
| [`src/weights/`](src/weights/) | GGUF tensor validation, Q4TC_QE repacking, [`q4k_qe.rs`](src/weights/q4k_qe.rs) Q4K-QE packer, multi-LoRA split loader |
| [`src/iq/`](src/iq/) | MixedIq packing, dequant reference, CPU reference parity |
| [`src/cli/`](src/cli/) | serve, selftest, bench, spec-bench, long-ctx-bench, vision-test, generate subcommands, and [`ui/`](src/cli/ui/) (Ready Card, live startup progress bar, per-request summary logs) |
| [`src/selftest/`](src/selftest/) | CPU-vs-GPU parity, graph parity, LM-head chunk, SWA Q4, LoRA, DFlash conv, global INT8 attention checks |
| [`cuda/attn/`](cuda/attn/) | fa8_v2 paged attention, 0-spill `mbarrier` global `Q4_1` / SWA `q8_0` (and `q4_1`) KV paths, INT8 TC shared-KV verification |
| [`cuda/gemm/`](cuda/gemm/) | Q4TC Tensor Core GEMM (`mma.sync.aligned.m16n8k16`), unified `uint4` `xq4` persistent `Q4TC_QE` decode/prefill, Q4K-QE non-uniform Tensor-Core drafter, fused RMSNorm / SwiGLU -> Q8 |
| [`cuda/iq/`](cuda/iq/) | All 13 ISTA IQ3_XXS block kinds, coalesced full-k32 M=1 GEMV ([`iq_decode_full.cuh`](cuda/iq/iq_decode_full.cuh)), fused Q8_0 KV-pair, single-pass half2 register-resident WHT-256 dequant, unified 13-kind single-pass IQ-QE Tensor-Core engine for `M = 5..255` |
| [`cuda/kernels/`](cuda/kernels/) | Paged KV store, RoPE, RMSNorm, gated attention output, samplers, LSE / logprobs, HiDraft, LoRA |
| [`cuda/dflash/`](cuda/dflash/) | 5-layer DFlash-2 drafter, fused context KV injection, dynamic slot recycling |
| [`cuda/w8a8/`](cuda/w8a8/) | WHT-256 INT8 Tensor Core prefill, stacked qkvg `cublasGemmEx`, vectorized int4 / uint2 scale epilogue ([`w8a8_gemm.cu`](cuda/w8a8/w8a8_gemm.cu)) |
| [`cuda/vision/`](cuda/vision/) | 50-layer ViT-G/14 encoder ([`vit_g14.cu`](cuda/vision/vit_g14.cu); loads on demand or swaps from host RAM with `--mmproj-vram-swap`) |
| [`AGENTS.md`](AGENTS.md), [`scripts/check_hygiene.py`](scripts/check_hygiene.py) | Engineering routing rules; stdlib-only file-size / anti-drift hygiene gate (`python -I scripts/check_hygiene.py`) |

---

## CLI and Environment

Pass `--model`, `--draft`, and `--mmproj`, or set `GLIMMER_MODEL`, `GLIMMER_DRAFT`, and `GLIMMER_MMPROJ` (no hardcoded local paths).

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
| --model / GLIMMER_MODEL | required | Target GGUF (Q4_K, UD-Q4_K_XL, Ora 3.1bpw, or ISTA IQ3_XXS) |
| --draft / GLIMMER_DRAFT | none | DFlash-2 drafter GGUF |
| --mmproj / GLIMMER_MMPROJ | none | Vision projector GGUF |
| --lora / GLIMMER_LORA | none | LoRA adapter GGUF (repeatable): `--lora <path>[:scale]`, default scale 1.0; `--lora-scaled` is a hidden alias. Profile 1/3 only and supports `output.weight` `lm_head` adapters and `alpha=0.0` fallback to `rank` with a startup warning ([#24](https://github.com/ApatheticMioz/glimmer-forge/issues/24)) |
| --control-vector-project / GLIMMER_CONTROL_VECTOR_PROJECT | none | Control-vector GGUF (`direction.<layer>` tensors) projected out of each layer's output, `x <- x - dose * (x . r) * r` with unit `r` (Profile 1, QE path); works together with `--lora` |
| --control-vector-project-dose | 1.0 | Projection dose in [0, 1]; `1` removes the direction entirely, `0` is a no-op |
| --max-ctx | 131072 | Unified global KV capacity (1048576 on P1 / P3, 2097152 on P2) |
| --max-slots | 8 | Max concurrent SWA-2048 sequence slots |
| --swa-kv-type | q8_0 | SWA KV quantization: `q8_0` or `q4_1` (q8_0 = 42.73 MiB/slot; q4_1 = 25.14 MiB/slot; saves 2.20 GiB at N=128) |
| --max-batch | 6144 | Max prefill chunk per step (2048 on P2 enables 168 MiB C_i32) |
| --draft-min-joint-p | 0.0 | Minimum joint draft probability |
| --min-free-vram-mib / GLIMMER_MIN_FREE_VRAM_MIB | 512 MiB (Windows) / 256 MiB (Linux) | Minimum free VRAM after weights, KV, and scratch allocation; `0` disables the check; the flag overrides the environment variable |
| serve --host / --port | 127.0.0.1 / 18020 | HTTP bind address and port |
| serve --alias | muse-glimmer-1.5-30b | Model ID returned by /v1/models |
| serve --api-key / GLIMMER_API_KEY | unset | Optional Bearer / `x-api-key` authentication |
| serve --thinking-answer-reserve / GLIMMER_THINKING_ANSWER_RESERVE | auto | Output tokens kept for the final answer while reasoning is active: `auto` = `min(max(512, cap/4), cap/2)` against `cap = min(max_tokens, max_ctx - prompt_tokens)` for `cap >= 256` (auto disables itself below 256 or when reserve + close header + 1 reasoning token does not fit), an exact token count (infeasible counts return HTTP 400), or `0` to disable |
| serve --video-ffmpeg-dir / GLIMMER_VIDEO_FFMPEG_DIR | unset | Optional directory with external `ffmpeg`/`ffprobe` for MP4 extraction |
| serve --max-video-frames | 16 | Maximum frames extracted per input video |
| serve --video-fps | 1.0 | Frame sampling rate (fps) for input video extraction |
| serve --draft-slots | 8 | Concurrent DFlash-2 ring slots |
| serve --mixed-batch | 512 | Prefill token budget while other slots decode |
| serve --mmproj-vram-swap | off | Alias for `--vision-mode parked`: park vision weights in pageable host RAM and copy them to the GPU only while images are encoded |
| serve --vision-mode | auto | Vision placement: `auto` (resident only when free VRAM is at least 4,300 MiB, about 4.20 GiB, otherwise host-first parked), `parked` (host-first `ParkedVision`), or `resident` (keep vision on GPU, falling back to parked below 3,000 MiB, about 2.93 GiB). Use with `--max-batch 1024` for the maxima in [Serving profiles](docs/SERVING_PROFILES.md) |
| serve --snapshot-cache-mib / GLIMMER_SNAPSHOT_CACHE_MIB | 384 | Host-RAM budget (MiB) for SWA+DFlash prefix-cache snapshots (use `2048-4096` for multiple alternating sessions) |
| serve --diagnostics | off | Opt-in structured JSONL diagnostics: `off`, `summary`, or `trace` (requires `--diagnostics-file`; export cleanly with `glimmer-forge diagnostics export --sanitize`) |
| serve --kv-ram-mib / GLIMMER_KV_RAM_MIB | 0 | Opt-in host-RAM KV tier budget (MiB) beyond VRAM |
| serve --kv-cache-dir / GLIMMER_KV_CACHE_DIR | unset | Opt-in disk KV tier directory |
| serve --kv-cache-disk-gib / GLIMMER_KV_CACHE_DISK_GIB | 0 | Opt-in disk KV tier cap (GiB); must be set together with serve --kv-cache-dir |
| serve --kv-cache-disk-min-free-gib | unset | Minimum free volume space (GiB) the disk KV tier defends; when unset, the reserve defaults to 1/16 of the volume, clamped to 8-32 GiB. `GLIMMER_KV_DISK_MIN_FREE_MIB` is the MiB env fallback when the flag is unset |
| serve --no-draft / --no-vision | off | Disable drafter or vision |

Disk KV format: `v0.3.8` writes header-authenticated format v2 files. On first start, older v1 files in the cache directory are purged automatically, and v1 files are not read.

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| CUDA_PATH / CUDA_HOME | auto-detect | CUDA Toolkit root for [`build.rs`](build.rs) |
| GLIMMER_CUDA_ARCH | sm_86 | Target GPU architecture at compile time: RTX 3090 / Ampere+ (default), RTX 40-series Ada, or RTX 50-series Blackwell |
| GLIMMER_MIN_FREE_VRAM_MIB | 512 (Windows) / 256 (Linux) | Minimum free VRAM in MiB after weights, KV, and scratch allocation; `0` disables the check; `--min-free-vram-mib` overrides this variable |
| GLIMMER_CHECK_ONLY | unset | Set 1 to skip nvcc compilation during check-only builds |
| GLIMMER_QE | 1 | Enable (1) or disable (0) Q4TC_QE repacked kernels on Profile 1 |
| GLIMMER_LORA_FAST_MAX_M | 16 | Maximum M for the fused stacked-LoRA fast path (`TM=1/4/8/16`; read on first use, raise above 16 to reach `TM=16`) |
| GLIMMER_IQ_W8A8 | 1 | Enable (1) or disable (0) WHT-256 INT8 prefill on Profile 2 (for KLD A/B) |
| GLIMMER_W8A8 | 0 | Force W8A8 prefill on Profile 1 (requires --max-batch >= 1024) |
| GLIMMER_HIDRAFT | 1 | Set 0 to disable HiDraft host tap staging |
| GLIMMER_HIDRAFT_SNAP_MIB | 1024 | Separate host-RAM budget (MiB) for cached HiDraft snapshots (LRU-stripped) |
| GLIMMER_SNAPSHOT_CACHE_MIB | 384 | Host-RAM budget (MiB) for SWA+DFlash prefix-cache snapshots (fails loud on invalid values) |
| GLIMMER_DEFAULT_REASONING_EFFORT | xhigh | Default effort for requests that omit `reasoning_effort` (fails loud on invalid values) |
| GLIMMER_THINKING_ANSWER_RESERVE | auto | Same as `--thinking-answer-reserve`: `auto`, an exact token count, or `0` to disable |
| GLIMMER_TREE_MODE | planner | Set ze to force Zero-Entropy trees |
| GLIMMER_SPEC_MAXN | 16 | Max nodes for Zero-Entropy trees in spec-bench |
| GLIMMER_ZE_BETA | 0.40 | Beta parameter for ZE tree construction (> 0) |
| GLIMMER_DRAFT_MIN_JOINT_P | 0.0 | Same as --draft-min-joint-p |
| GLIMMER_ALLOW_LOCAL_FILES | 0 | Set 1 to allow file:// or local paths in image_url |
| GLIMMER_FFMPEG_TIMEOUT_SECS | 30 | Timeout in seconds (`1..=600`) for external `ffmpeg`/`ffprobe` extraction |
| GLIMMER_ATEM_GRAMMAR | 0 | Set 1 to enforce opt-in `llguidance` Lark grammar on declared ATEM tool calls |
| GLIMMER_KV_DISK_MIN_FREE_MIB | unset | MiB env fallback for serve --kv-cache-disk-min-free-gib when the flag is unset |
| NO_COLOR / FORCE_COLOR | unset | Disable or force ANSI colors in stderr Ready Card, progress bar, and request summary logs |
| COLUMNS | auto | Override detected terminal width (clamped to `68..=104`) for Ready Card and progress bar layout |
| RUST_LOG | info | When set, switches stderr from compact TTY UX (Ready Card, live progress bar, request summary line) to plain `tracing` logs |

---

## Build from Source

Requirements: Rust 1.87+, CUDA Toolkit 12.x or 13.x (nvcc), and MSVC Build Tools 2022 on Windows or gcc / g++ / ar on Linux.

`GLIMMER_CUDA_ARCH` selects the target GPU architecture at compile time: RTX 3090 / Ampere+ (default), RTX 40-series Ada, or RTX 50-series Blackwell. Set `--min-free-vram-mib` or `GLIMMER_MIN_FREE_VRAM_MIB` to change the minimum free VRAM required after allocation (512 MiB on Windows, 256 MiB on Linux by default; `0` disables the check).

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
# Ada (RTX 40-series): GLIMMER_CUDA_ARCH=sm_89 cargo build --release
# Blackwell (RTX 50-series): GLIMMER_CUDA_ARCH=sm_120 cargo build --release
cargo test --release
```

---

## Verification

| Check | Result |
|---|---|
| `python -I` [`scripts/check_hygiene.py`](scripts/check_hygiene.py) | OK |
| `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings` | 0 warnings |
| `cargo test` (`v0.4.0` release CI) | `550` passed, `2` GPU-filtered out of `552`; current tree `555/555` passed locally (`0` failed) |
| `GLIMMER_CHECK_ONLY=1 RUSTFLAGS="-D warnings" cargo clippy --release --locked --all-targets --target-dir target\chk_v040` (`v0.4.0`) | 0 warnings |
| `selftest` (P1/P2/P3) & live GPU verification (`v0.4.0`) | P1/P2/P3 `selftest` PASS (including `--profile p1/p2/p3` with `q4_1` after post-release tolerance fix), `105/105` edge hammer, `COLD`/`WARM`/`DISK` KV parity OK; live v0.4.0 disk-persist test: 5760/5871 cached tokens restored after graceful restart |

Release history (full changelog and SHA-256 hashes in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json)):

| Version | Commit | Highlights |
|---|---|---|
| [v0.4.0](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.4.0) | `c7a4dc1` | Ora 3.1bpw + RM4, SQLite kvcore, `#31` launch-ring telemetry, `--profile` presets + unified `--lora`; `555/555` local tests, P1/P2/P3 `selftest` PASS, `105/105` edge hammer |
| [v0.3.11](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.3.11) | `61d3311` | Disk-KV startup, batched restore, burst backpressure; `eff_grp` fix ([#29](https://github.com/ApatheticMioz/glimmer-forge/pull/29)); projection ([#27](https://github.com/ApatheticMioz/glimmer-forge/pull/27)) |
| [v0.3.10](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.3.10) | `289d5ae` | [#22](https://github.com/ApatheticMioz/glimmer-forge/issues/22) radix; [#23](https://github.com/ApatheticMioz/glimmer-forge/issues/23) diag; [#24](https://github.com/ApatheticMioz/glimmer-forge/issues/24) LoRA; UI v2 |

Earlier releases (`v0.1.0-v0.3.9`), full historical results, binary lineage, and compiler audits are in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [results/MANIFEST.json](results/MANIFEST.json).

---

## Scope and Security

| Area | Statement |
|---|---|
| Model scope | Muse Glimmer 1.5 30B GGUF layouts only. |
| Hardware | Verified on Windows 11 (RTX 3090 24 GB, CUDA 13.1; RTX A4500 20 GB) and native Linux (Ubuntu 24.04 / Debian 12, RTX 3090 & RTX 3090 Ti, CUDA 13.2/13.3, up to `1M` pool; WSL2 CUDA 12.4; Blackwell RTX 5060 Ti 16 GiB eGPU `512K` / `-np 2`). |
| Auth | serve binds 127.0.0.1 with optional Bearer / `x-api-key` authentication (`--api-key` / `GLIMMER_API_KEY`). Configure an API key or authenticating reverse proxy before exposing beyond localhost. |

## Contributors

Full PR, issue, and hardware-test history lives in [CONTRIBUTORS.md](CONTRIBUTORS.md):

| Contributor | Focus |
|---|---|
| [@ChriZzn](https://github.com/ChriZzn) | KV admission, caches, `eff_grp` fix ([#29](https://github.com/ApatheticMioz/glimmer-forge/pull/29)), Linux 3090/3090 Ti testing |
| [@mkjplayer](https://github.com/mkjplayer) | Linux 3090 / Blackwell RTX 50-series testing and CUDA hardening ([#21](https://github.com/ApatheticMioz/glimmer-forge/issues/21)) |
| [@paciox](https://github.com/paciox) | RTX A4500 20 GB traces, `SnapCache` tiering, disk-KV startup/restore/backpressure, diagnostics spec, restore allocation stall |
| [@matheusbgodoi](https://github.com/matheusbgodoi) | Per-layer control-vector projection ([#27](https://github.com/ApatheticMioz/glimmer-forge/pull/27)) |
| [@Johnniedarkoo](https://github.com/Johnniedarkoo) | Turn checkpointing and `prompt_progress.processed` alignment, explicit KV persistence request |
| [@marvinhinz](https://github.com/marvinhinz) | Multibyte UTF-8 streaming and `Q4TC_QE` `warpsplit` / parity |
| [@plantpalboy](https://github.com/plantpalboy) | Uniform `Q4_K` load validation and Windows CUDA auto-detection |
| [@ShockWave2048](https://github.com/ShockWave2048) | Missing `cublas64_13.dll` report prompting the optional CUDA 13.1 runtime pack |
| [@Supio](https://github.com/Supio) | `alpha=0.0` LoRA fallback and `output.weight` `lm_head` LoRA spec |
| [@Systemcr](https://github.com/Systemcr) | Windows RTX 3090 control data and sticky-error analysis ([#31](https://github.com/ApatheticMioz/glimmer-forge/issues/31)) |
| [@ACGovSS](https://github.com/ACGovSS) | Windows RTX 3090 CUDA 700 report and `GLIMMER_QE=0` isolation ([#31](https://github.com/ApatheticMioz/glimmer-forge/issues/31)) |

## License and Attributions

Licensed under the MIT License; see [LICENSE](LICENSE). [`src/planner.rs`](src/planner.rs) adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [oscarsantanaarias/Sneo](https://github.com/oscarsantanaarias/Sneo) (MIT). Full attributions for [OrtariaCore/Glimmer-3090](https://github.com/OrtariaCore/Glimmer), [fjlmcm/glimmer-apex](https://github.com/fjlmcm/glimmer-apex), [lxe/mgx](https://github.com/lxe/mgx), HiDraft, [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090), [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), and [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) are in [NOTICE](NOTICE).
