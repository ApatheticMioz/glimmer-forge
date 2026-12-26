# Glimmer Forge v0.2.5 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## v0.2.5 (`948aa35`)

- **Contributor Improvements (thanks `@marvinhinz`!):**
  - Buffered incomplete multibyte UTF-8 sequences across streamed tokens (`c14cbc6`, from PR #3) with non-control sentinel (`u32::MAX`) flushing before `<|eom|>`/`<|eot|>` and full `MuseStreamParser` test coverage.
  - Extended `gemm_q4tcqe_tc_warpsplit_kernel` to `tn=5..8` (0 register spills) and added `M=48, 64, 96, 112` bitwise parity coverage (`948aa35`, from PR #4); independent Linux/WSL2 CUDA 12.4 verification on RTX 3090 Ti.

- **Unified `uint4` `xq4` + Persistent `Q4TC_QE` Decode (`cd2ba62`):**
  - Unified `uint4` `xq4` layout and persistent `Q4TC_QE` decode kernels for `M=17..96`.
  - P1 offline all-52-layer `glimmer-forge bench`: `M=32` `23.73 ms` (`23.58 ms` on `93e73f6`), `M=64` `30.45 ms` (`30.15 ms` on `93e73f6`); P3 `M=64` `31.57 ms` (`31.27 ms` on `93e73f6`).
- **INT8 TC Shared-KV + Zero-Spill `mbarrier` Global `Q4_1` Attention (`14c2ee3`, `93e73f6`):**
  - Added INT8 Tensor-Core `m16n8k32` global `Q4_1` shared-KV attention (no `grid_barrier`) and 0-spill `mbarrier` global attention kernels.
  - Restored P3 LoRA `EXACT_MATCH=true` parity (`175.7 tok/s` ZE, `845.3 tok/s` Code Edit).
- **Scheduler, Mixed-Batch & SSE Progress (`607244a`, `1a5b4dc`, `93e73f6`):**
  - Added `grow_together`, prefill piggybacking, variable-length SWA, and removed dead `draft_screen`.
  - Added `return_progress: true` / `prompt_progress` SSE chunks matching the `llama.cpp` JSON shape.
  - Asymmetric (`1×130K + 7×4K`) short TPOT dropped to `10.16 ms` (`3.8×` faster than `v0.2.4`, tied with `QEngine v2.7.0` `9.95 ms`).
- **CI-Built Attested Releases (`607244a`):**
  - Added `.github/workflows/release.yml` building `glimmer-forge-v0.2.5-win-x64-sm86.zip` + `SHA256SUMS.txt` on GitHub Actions `windows-latest` with `actions/attest-build-provenance@v2` (`gh attestation verify`).
- **Verified Same-Box Head-to-Head (`262.5 W` RTX 3090, 32 GB RAM, Win11):**
  - `club-3090` Narrative (Meta INT4 sampled): `200.8 tok/s` vs `QEngine v2.7.0` `151.7 tok/s` (`+32%`).
  - `480K` warm repeat TTFT: `53.3 ms` vs `QEngine v2.7.0` `77.6 ms` (`-31%`).
  - `179.6K` repo prefill wall: `88.9 s` vs `seppia v0.8.5` `211.1 s` (`2.4×`) vs `llama.cpp b13717` `211.3 s` (`2.4×`).
  - WDDM shared spillover (`480K / 900K / N=8`): `102 MiB` flat vs `QEngine v2.7.0` `4,780–8,684 MiB` (`47–85×` less).
  - Host RAM RSS (`480K / 900K`): `0.6–0.9 GiB` (`3.8 GiB` post-`N=8`) vs `QEngine v2.7.0` `6.8–9.4 GiB` (`10–15×` less).
  - Active slots @ `900K`: `64 slots` (`0.6–1.0 GiB` free VRAM) vs `QEngine v2.7.0` `16 slots` (auto-dropped from 32).
  - `N=8` multi-project (`12K` budget): `8/8 PASS` (`514.5 tok/s` steady) vs `QEngine v2.7.0` `7/8 FAIL` (`837.7 tok/s` steady, 1 empty).
  - QEngine raw throughput leads: `480K` cold/warm decode `113.1/100.3` vs `81.0/89.8`, `900K` decode `85.4/89.5` vs `57.7/53.3`, Code `227.0` vs `181.8` (`UD` greedy) / `170.5` (Meta sampled).
- **`spec-bench` (`EXACT_MATCH=true` on all 3 profiles):**
  - P1: ZE `261.2–305.3 tok/s`, Code Edit `938.6–1,108.8 tok/s`.
  - P2: ZE `199.2 tok/s`, Code Edit `487.3 tok/s`.
  - P3: ZE `175.7 tok/s`, Code Edit `845.3 tok/s`.
- **Docs & SVG Art:** refreshed `docs/assets/banner-{dark,light}.svg` (`v0.2.5`) and `docs/assets/benchmarks-{dark,light}.svg` showcasing real-world head-to-head and memory efficiency metrics.

## Verification (v0.2.5, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings`: clean.
- `cargo test --release`: `96/96 passed`.
- `python -I scripts/check_hygiene.py`: OK.
- `selftest` P1 (`93e73f6`): `PASS`; `72/72` batched decode `max_diff=0.007049` (tol `0.15`); `16/16` graph parity `max_logit_diff=0.00000`.

---

# Glimmer Forge v0.2.4 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## v0.2.4

- **Stacked FP16 Tensor-Core + Fused LoRA (`48281fc`):**
  - Load-time stacked `LoraGroup`, FP16 TC `cublasGemmEx` (`M >= 16`, `M % 16 == 0`), alignment-guarded tiled kernels with FP16-rounded `H` parity (`EXACT_MATCH=true`, `246.3 tok/s` ZE), and `<bool WRITE_LORA_X>` norm/gate fusion.
  - Cuts `M=1024` LoRA overhead `7.4x` (`+84.97 ms` -> `+11.45 ms` / `+3.7%`).
- **Profile 2 `MixedIq` & DFlash-2 (`48281fc`):**
  - `TOK_MAX=1..4` coalesced `k32` GEMV, `Q8_0` KV-pair `TN=2`, `IQ_W8A8_MIN_M=192` (`M=128` `+27.1%` to `142.02 ms`), scalarized `iq_wht256` (0 local-memory stack spills), and fused `glimmer_dflash_conv_side0_to_iq8` (`9.61 -> 6.56 ms` P2 draft, bit-exact).
- **Fair Dynamic Speculation & `N=128+` (`48281fc`):**
  - Anti-starvation score-based draft-slot grants with tenure hysteresis, decoupled `SuffixDrafterV5` across all decoding slots, single-pass `M=128+` chunked LM-head decode, and `--swa-kv-type q4_1` (`25.11 MiB/slot`, saving `2.20 GiB` at `N=128`).
- **True All-52-Layer Roofline Profiler (`48281fc`):** profiles all 52 layers individually on active W8A8/LoRA paths plus a 13-kind MixedIq aggregate breakdown against RTX 3090 ceilings (`843.6 / 936.2 GB/s`, `284 TOPS` INT8 TC / `142 TFLOPS` FP16 TC).
- **Modular Architecture & Hygiene (`7023654`, `48281fc`):**
  - Split all 10 Rust and 5 CUDA monoliths into focused modules, added `AGENTS.md`, `src/CONTEXT.md`, `cuda/CONTEXT.md`, `scripts/check_hygiene.py`, bounded parallel `nvcc` in `build.rs`, and `74/74` unit tests (`selftest` P1 `128` slots `q4_1` SWA: `384/384 [PASS], 0 [FAIL]`, `72/72` batched decode `0.000000`, `16/16` graph parity `0.00000`).
- **Docs & Assets (`303552c`):**
  - Dark/light SVG header banner and real-world benchmark chart in `docs/assets/`, unified `README.md`, crate bumped to `0.2.4`. Prebuilt release binary `glimmer-forge.exe`: `22,813,696` B, SHA-256 `C2D631C7CF2C04D8195A239451D7821BF10F25A0F389F179DEA9BA7DD38A0688`. Prebuilt archive `glimmer-forge-v0.2.4-win-cu131-sm86.zip`: `9,746,579` B, SHA-256 `8B39F0B2ADBD343FBB10D59243381F3EAA4CCA3C6FA20A0020A1F2BA138110FC`.

## Verification (v0.2.4, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `cargo clippy --release --all-targets -- -D warnings`: clean.
- `cargo test --release`: `74/74 passed`.
- `python -I scripts/check_hygiene.py`: OK.
- `selftest` P1 (`--max-slots 128 --swa-kv-type q4_1 --max-ctx 131072`): `384/384 [PASS], 0 [FAIL]`; `72/72` batched decode `max_diff=0.000000`; `16/16` graph parity `max_logit_diff=0.00000`.

---

# Glimmer Forge v0.2.3 Release Notes

Native Rust + NVIDIA Ampere (`sm_86`) CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B across three first-class profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Shape-Aware `MixedIq` MMA Kernels (`4cf31f9`):**
  - Added exact `int8` pre-scaling (`iq_mul_u8x4_s` for `Q2_K` `[0..45]`, `iq_mul_s8x4_s` for `IQ1_M` `[-15..15]`), cutting MMA count in half with zero rounding error.
  - Added `iq_1wt_ldg_mma_kernel` (`wide_mat` = `n_tiles >= 656`, `M=9..32`), `iq_4ws_full_mma_kernel<KIND, TN, SPLIT_M>` (4-way split-K, 2 tiles/CTA for `q/g/wo/dn` saturation; `SPLIT_M=true` for non-wide `M=33..64`), and `iq_chunk_full_mma_kernel<KIND, CTA_NT>` (`kh`-staged `NS=2` `s_ring`, compact `uint2 s_q1m` saving `6 KB` SMEM so `IQ1_M` fits `48 KB` static SMEM with `0` spills and 2 CTAs/SM).
- **Fused 8-Way Split-K `Q8_0` K+V MMA for `M >= 2` (`5dd340e`):**
  - Added `gemv_q8_kv_pair_mma_kernel<TN>` / `glimmer_iq_q8_kv_pair_mma` wired in `src/engine.rs` whenever `M >= 2` and `attn_k`/`attn_v` are both `Q8_0`, replacing two under-occupied 2-to-8-CTA launches (`9.47 ms` at `M=64`).
  - Routed `Q2_K`, `IQ1_S`, and `IQ1_M` `wide_mat` at `M=17..32` directly to `iq_chunk_full_mma_kernel<KIND, 4>`.
- **Profile 2 `M=32/64` & Code-Gen Gains (`262.5 W`, RTX 3090 24 GB):**
  - `DECODE M=32` (graph): `65.52 -> 54.01 ms` (`592.5 tok/s`, **`+21.3%`** vs `v0.2.2`).
  - `DECODE M=64` (graph): `96.72 -> 83.63 ms` (`765.3 tok/s`, **`+15.7%`** vs `v0.2.2`).
  - `spec-bench`: `CODE GEN` `85.2 -> 107.3 tok/s` (`+25.9%`), `CODE EDIT BURST` `394.7 -> 463.6 tok/s` (`+17.5%`).
  - `64K` `long-ctx-bench`: `2,199.9 tok/s` cold prefill, `48.2 tok/s` `M=1` decode, `NIAH=2/2`, Radix warm TTFT `99.4 ms` (`299.6x`, `first_tok_exact=true`).
- **Release Binary (`glimmer-forge.exe`):** `15,713,280` B, SHA-256 `710E686A23F89774ABA4C194457765530A2B211ABC6FB92896182A7034CC46BA`.
- **Release Archive (`glimmer-forge-v0.2.3-win-cu131-sm86.zip`):** `6,805,980` B, SHA-256 `DBCA0B5EF7FC5F39EEDC9399E9714454C87214A190B8441711CC6B74C22025AF`.

## Verification Summary (Windows 11, RTX 3090 24 GB, `262.5 W`)

Reference RTX 3090 hardware peaks: `843.6 GB/s` practical / `936.2 GB/s` nominal HBM, `142 TFLOPS` FP16 TC, `284 TOPS` INT8 TC.

- **Build & Tests:** `cargo clippy --release --all-targets -- -D warnings` clean, `41/41` `cargo test --release` (`0.94s`), Profile 2 `selftest` passed (`0` FAIL, `16/16` exact graph parity, `max_logit_diff=0.00000`).
- **Profile 2 (`2M` `ISTA GSQ-RCO IQ3_XXS`, `--max-batch 2048`, `1,709 MiB` free VRAM):**
  - Full `production_gate.py` (`roofline/2.0`): **`6/6` passed** (`sse`, `prefix`, `asymmetric`, `saturation`, `agentic`, `soak`: `24` iters, `0` err, `vram_d=-36.0 MiB`, `rss_d=+1.45 MiB`).
  - `994`-tok prefill `1,241.88 tok/s` (`+8.7%` vs `v0.2.2`), `25.4K` prefill **`2,184.96 tok/s`** (`1.83x` vs `glimmer-turbo-win v0.7.2`), `N=1` **`84.84 tok/s`**, `N=8` **`226.22 tok/s`** (`+6.7%` vs `v0.2.2`, `1.41x` vs `glimmer-turbo-win v0.7.2`).
  - Silicon `bench`: `M=1` **`17.13 ms` (`58.4 tok/s`)**, `M=4/8/16/32/64` **`141.8 / 285.9 / 421.8 / 592.5 / 765.3 tok/s`**, `PREFILL M=128/256/512/1024/2048` **`708.6 / 1,148.5 / 1,541.8 / 2,222.5 / 2,536.1 tok/s`**.
  - Remaining honest gap: at `M=4..64`, `MixedIq` remains `1.45x..2.17x` slower than uniform `Q4TC_QE` (narrowed from `1.44x..2.52x` in `v0.2.2`).
- **Profile 1 (`1M` `UD-Q4_K_XL` and Meta INT4, `2,487 MiB` free VRAM on `UD-Q4_K_XL`):**
  - `UD-Q4_K_XL` `production_gate.py` (`roofline/2.0`): **`6/6` passed** (`soak`: `24` iters, `0` err, `vram_d=0.0 MiB`, `rss_d=+1.55 MiB`). `971`-tok prefill **`2,733.67 tok/s`**, `25.7K` prefill **`2,687.28 tok/s`** (`2.07x` vs `glimmer-turbo-win v0.7.2`), decode `@971` **`628.6 tok/s`** (`33.9 ms/step`, `21.33 tok/step`), `@25.7K` **`171.4 tok/s`** (`33.9 ms/step`, `5.82 tok/step`), `N=8` **`523.51 tok/s`** (`1.97x` vs `glimmer-turbo-win v0.7.2`).
  - Meta INT4 regression `bench`: zero regression (`M=1` **`17.90 ms`**, `M=64` **`38.53 ms` / `1,661.1 tok/s`**, `PREFILL M=1024/2048` **`3,260.1 / 3,239.9 tok/s`**).
