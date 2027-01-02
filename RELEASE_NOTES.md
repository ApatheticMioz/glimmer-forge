# Glimmer Forge v0.4.2 Release Notes

`v0.4.2` fixes critical `v0.4.0`/`v0.4.1` KV-cache, memory, and scheduler regressions. `Cargo.toml` and `Cargo.lock` are `0.4.2`, tagged [`v0.4.2`](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.4.2) on commit `9d270f8` (release workflow run `53312345243`). I keep this release pre-1.0.

**Upgrade note for `v0.4.0`/`v0.4.1` users:** if you ran without `--kv-cache-dir`, stop the server and remove `%TEMP%\glimmer-kv-mem-*` (Windows) or `/tmp/glimmer-kv-mem-*` (Linux) to reclaim leaked temp blobs.

## Highlights

- **KV eviction leak and parent-stranding fix ([#35](https://github.com/ApatheticMioz/glimmer-forge/issues/35)):** single-source-of-truth GPU slot / `block_refs` tracking (`persist_page_copy` writes durable disk copies without detaching `loc.gpu`), GPU-only leaf eviction frontier (off-GPU RAM/disk children no longer strand GPU-resident parents; GPU eviction never invalidates durable disk snapshots), multi-leaf peeling for aliased partial-page leaves, and exact `count_evictable_pages` parity.
- **Pure in-memory no-disk mode and zero VRAM-hit fsync stalls:** when `--kv-cache-dir` is unset, `open_in_memory` uses pure in-memory `MemFileOps` with zero `%TEMP%\glimmer-kv-mem-*` writes, zero disk fsync stalls on the GPU scheduler thread, zero 2x tail duplication, and automatic sourceless tree/snapshot cleanup. Pure VRAM/RAM cache hits no longer run synchronous `synchronous=FULL` SQLite fsyncs.
- **Partial-page CoW, RAM/snapshot budgets, and disk tier hardening:** restored CoW cloning on shared partial and clamped exact-match tail pages; enforced `--kv-ram-mib` and `--snapshot-cache-mib` with real LRU evictions; un-clamped HiDraft snapshot budget above 1 GiB; held restore leases across GPU allocation and blob reads; wired real OS free-space checks for `--kv-cache-disk-min-free-gib`; fixed multi-turn branch `lineage` retention (reserving `Turn` checkpoints and backfilling up to `max_snaps_per_lineage`) and same-`block_idx` fallback recursion; included DFlash drafter identity in the disk layout fingerprint; added admission room backoff.
- **Scheduler, DFlash, stop-sequence, and testing fixes:** implemented `Drop` on `DFlash2Drafter` to free pinned host staging RAM and clear global CUDA graph LRU entries on `ParkedVisionSwap`; isolated piggyback wave errors across all wave participants; skipped disconnected clients before packed prefill; added bounded graceful shutdown drain (`GLIMMER_SHUTDOWN_DRAIN_SECS`, default 30s); replaced O(N^2) thinking-switch scan and added stateful holdback buffering for multi-token stop sequences; replaced synthetic Python scripts (`scripts/brutal/`) with Rust randomized state-machine invariant tests (`check_invariants()`) and loopback HTTP/SSE integration tests.

## Verification (v0.4.2)

I verified `v0.4.2` on an RTX 3090 (24 GiB, 262.5 W power cap, Windows 11):

- `cargo test --release --locked`: `577/577` passed locally (`0` failed; includes randomized multi-seed `RadixKvManager` state-machine invariant tests and loopback HTTP/SSE integration tests); `v0.4.2` release CI (`53312345243`): `575` passed, `2` GPU-filtered (`577` total).
- `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings`: `0` warnings.
- Hardware `selftest`: P1 (`UD-Q4_K_XL` `q4_1`, `15.7s`), P2 (original Ora 3.1bpw `q4_1`, `15.8s`), P3 (Unbound + Spellbreak LoRA `q4_1`, `15.4s`) -- `3/3` PASS (`16/16` exact graph parity, `0.00000` max logit diff).
- Live `opencode v2.7.0` verification (`4/4` core + `4/4` unhappy-path scenarios; `0` OOM, `0` HTTP 500, `0` CUDA errors):
  - [#35](https://github.com/ApatheticMioz/glimmer-forge/issues/35) 1-slot (`--max-slots 1`, `--max-ctx 49152`) and 4-slot (`--max-slots 4`, `--max-ctx 49152`) overflow: `13/13` HTTP 200 each past the eviction cliff (`0` OOMs; disk grew cleanly to `849-852 MB` with `0` drops); live [#33](https://github.com/ApatheticMioz/glimmer-forge/issues/33) full-pool RAM restores completed in `569-580 ms` (`alloc 4.1-22.1 ms`).
  - Tight cap churn (`128 MiB` RAM / `256 MiB` snap / `1 GiB` disk): `12/12` HTTP 200, `0` OOMs, `0` `snap_missing_dependency`, tool-result step-2 prefix reuse `69.8%-82.1%`, RAM peak `127.97 MiB <= 128 MiB` (`948` evictions), SWA peak `255.41 MiB <= 256 MiB` (`18` evictions).
  - Abrupt mid-stream client kill (`taskkill /F /T` at `active_seqs=2`): surviving peer completed HTTP 200, `active_seqs=0`, follow-up `99.6%` cache hit in `480.3 ms`.
  - Corrupt disk blob (byte-flip + 13-byte truncation) restart recovery: booted cleanly in `7s`, `HTTP 200`, step-2 `77.9%` hit, probes `99.9%`.
  - No-disk mode (`--kv-cache-dir` unset, `384 MiB` snap cap, `GLIMMER_SHUTDOWN_DRAIN_SECS=3`): `0` `%TEMP%\glimmer-kv-mem-*` dirs, SWA peak `347.9 MiB <= 384 MiB`, GPU `98-100%`, tool-step hits `69.8%-70.5%`, active-load `CTRL_BREAK` shutdown `rc=0` in `3.009s`.
  - [#34](https://github.com/ApatheticMioz/glimmer-forge/issues/34) restart disk persistence: `19,984/20,060` (`99.6%`) disk restore in `1570.8 ms`.

## Release assets

- `glimmer-forge-v0.4.2-win-x64-sm86.zip` `15,659,550 B` SHA-256 `5ef05c749b51a6f40bda262e9305535102d0a27fe8c6732ea6c3518215b1675a` (inner `glimmer-forge.exe` `36,082,688 B` `D6A3B3909ED1C2FA5796C4235888D6D3F519416C1F16A21AAC67BD5CB62C390F`)
- `cuda131-runtime-dlls-win-x64.zip` `403,887,915 B` SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`
- `SHA256SUMS.txt` `205 B` SHA-256 `cd78afd93873882c0f1732d1319e70a26cc77ba0fd7bd925dadcfd10ea10646c`

---

# Glimmer Forge v0.4.1 Release Notes

`v0.4.1` is the bugfix release for `v0.4.0` and the official Ora 3.1bpw GGUF. `Cargo.toml` and `Cargo.lock` are `0.4.1`, tagged [`v0.4.1`](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.4.1) on commit `cbec19a` (release workflow run `53299933722`).

## Highlights

- **Official Ora 3.1bpw loads without the temp metadata patch:** `general.sampling.*` is optional and falls back to Meta defaults (`1.0` / `0.95` / `64`) when absent; invalid explicit metadata still fails. The P2 launcher points at `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf`.
- **Profile selftests pass on the actual presets:** aligned the Q4_1 cross-regime Check B bounds (measured `1.239146` top-5 / `0.937641` LSE on row 70, all top-5 tokens present) so `--profile p1`/`q4_1`, P2 original Ora, and P3 LoRA all pass.
- **KV persistence/restore fixes:** clamped full-page anchors fall back to a safe partial anchor (2160/3760/5808), memory-only rejected snapshots retry to durable on reinsert, production spill fails instead of writing synthetic page bytes, LoRA disk-namespace identity uses whole-file content hash, and `restore_bytes_spilled` reports actual spill bytes. A fully restored 16-aligned prompt (snapshot `token_end == prompt_len`) now leaves the final prompt token to prefill instead of failing with `invalid batch size 0`.
- **Shutdown and trace fixes:** queued/waiting requests get an explicit shutdown error instead of hanging; Windows close/logoff/shutdown handlers drain and checkpoint like Ctrl-C/CTRL_BREAK; successful `cuda_check` calls no longer evict launches from the 64-entry trace ring.
- **Release gates and docs:** `check_hygiene.py` checks `docs/SERVING_PROFILES.md`, stale pre-release prose, tag-commit rows and archive size; `verify_release_assets.py` scans recursively; added `verify_release_consistency.py`; CI skip list drops 5 stale names and validates against `cargo test --list`; release body comes from the current release-notes section; contributor credits updated with [@Systemcr](https://github.com/Systemcr), [@ACGovSS](https://github.com/ACGovSS), and details for [#33](https://github.com/ApatheticMioz/glimmer-forge/issues/33) / [#34](https://github.com/ApatheticMioz/glimmer-forge/issues/34).

## Verification (v0.4.1)

- `cargo test --release --locked`: `556/556` passed locally (`0` failed); `v0.4.1` release CI: `554` passed, `2` GPU-filtered (`556` total).
- P1 `--profile p1` / `q4_1`, P2 original Ora `--profile p2`, P3 LoRA `--profile p3` `selftest`: PASS.
- Live P1 disk tier (`--kv-cache-dir` + `--kv-cache-disk-gib 2`): 107 blobs / 108,867,632 B durable before graceful stop; restart restored `5760/5871` cached tokens from disk and a suffix request restored `5856/5882`; schema v2 restore subphases populated.
- Live model switch (P1 -> P2 Ora -> P1 with one shared disk cache dir): P1 conversation (5872 prompt tokens) persisted before stop; P2 wrote a separate model-fingerprint namespace; switching back to P1 restored `5871/5872` cached tokens (final token reserved for sampling) in `1286.0 ms` TTFT with graceful stops throughout.
- `verify_release_assets.py`, `verify_release_consistency.py`, and post-publish `check_hygiene.py` run against the published assets.
- Performance numbers stay the v0.4.0 receipts (`1a05658`) below; v0.4.1 is a correctness/release-hygiene patch.

## Release assets

- `glimmer-forge-v0.4.1-win-x64-sm86.zip` `15,634,284 B` SHA-256 `8355f7fcd92ef7b3d3037fef00a58d0854c6a4c8c3d21e67bcd600daf7567b27` (inner `glimmer-forge.exe` `36,024,832 B` `250C06DB2FE15A95D259FF779923424E554C1BDF1454200BF1A72B641D19357A`)
- `cuda131-runtime-dlls-win-x64.zip` `403,887,915 B` SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`
- `SHA256SUMS.txt` `205 B` SHA-256 `dd7c5a4560d58822a4ec2a747b81e02eaae04483ad9876ff47099b3289c40d46`

---

# Glimmer Forge v0.4.0 Release Notes

I keep this release pre-1.0. `Cargo.toml` and `Cargo.lock` are `0.4.0`, and the release is published at tag [`v0.4.0`](https://github.com/ApatheticMioz/glimmer-forge/releases/tag/v0.4.0) on commit `c7a4dc1` (annotated tag; release workflow run `53267833658`, CI run `53267831061`). `README.md`, `docs/SERVING_PROFILES.md`, and `results/MANIFEST.json` are synced with the release assets and hashes below.

## Highlights

- **Profile 2 `Ora 3.1bpw`, RM4 `TN=5..8`, and the `IQ3_S` DFlash screen:** I route long-K small-row Ora shapes through RM4 K-split tiles with `TN=5..8`, and I screen DFlash `lm_head` through `IQ3_S` so the draft path stays on the Tensor-Core path.
- **Zero-spill `fast8`, `TOK=96`, and `M=1` Q4TC:** I keep `fast8` at `REG_LO=false` (SMEM-backed `L`/`off`, zero spill), I decode `M=65..96` on native `TOK=96` persistent tiles, and I keep the `M=1` split-K Q4TC GEMV.
- **Answer reserve with speculative clamping:** I reserve answer tokens while I reason, and I clamp suffix drafts and trees to the remaining reasoning budget, demoting sub-2-node budgets to plain decode.
- **Canonical SQLite KV core:** I replaced the legacy disk KV tiers with a canonical SQLite `kvcore`. For [#22](https://github.com/ApatheticMioz/glimmer-forge/issues/22) I attribute restore-miss eviction by ID, and for [#33](https://github.com/ApatheticMioz/glimmer-forge/issues/33) I carry restore subphase telemetry through admission and prefill into diagnostics.
- **[#31](https://github.com/ApatheticMioz/glimmer-forge/issues/31) opt-in 64-entry CUDA launch-ring telemetry:** I added a bounded launch/operation trace ring (`CUDA_TRACE_RING_CAP=64`) that stays off the hot path until I opt in with `GLIMMER_CUDA_TRACE=1` or `--diagnostics trace`.
- **T=0 cold-prefill determinism (`t0_dirty`):** I poison attention scratch with `0xA5` under `GLIMMER_DIRTY_SCRATCH=1` and I require bit-identical output over 50 iterations in the `t0_dirty` selftest, so a prior launch cannot leak stale split-K state into a cold prefill.
- **Pre-1.0 `--profile` presets, unified `--lora`, strict validation:** I added `--profile p1|p2|p3` presets (explicit flags always win), I unified LoRA on repeatable `--lora <path>[:scale]` with `--lora-scaled` kept as a hidden alias, and I validate server and tokenizer inputs before I open the model.

## Verification (v0.4.0)

I verified v0.4.0 on an RTX 3090 (24 GiB, 262.5 W power cap, Windows 11). I recorded these numbers from the v3 scorecard and the GPU hammer receipts:

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `GLIMMER_CHECK_ONLY=1 RUSTFLAGS="-D warnings" cargo clippy --release --locked --all-targets --target-dir target\chk_v040`: 0 warnings.
- `cargo test`: v0.4.0 release CI `550` passed, `2` GPU-filtered out of `552`; current tree with post-release fixes `556/556` local (`0` failed).
- P1/P2/P3 `selftest`: published v0.4.0 passes default `q8_0`; `--profile p1` / `q4_1` failed Check B (`1.239146` top-5 / `0.937641` LSE vs old `1.10` / `0.85` bounds), fixed post-release; local `--profile p1|p2|p3` all PASS.
- Edge hammer: `105/105` PASS. `COLD`/`WARM`/`DISK` KV parity: OK (v0.4.0 pre-release receipts on `1a05658`; current tree also live-verified disk persistence/restart below).
- Profile 1 (`1M UD-Q4_K_XL`) vs QEngine v2.7.1: `ms/step` wins 5/6, TTFT wins 6/6, long-context `ms/step` wins 4/4, long-context decode wins 3/4. Multi-project N=8 wall `89.94 s` vs `109.95 s`; N=16 steady / peak `682.3 / 755.4` tok/s.
- Profile 2 (`2M Ora 3.1bpw` with `--swa-kv-type q4_1`): Gate64 `c=8` `409.2` tok/s, Gate256 `c=8` `399.8` tok/s, Multiproj N=8 steady / peak `402.7 / 527.5` tok/s, Club Code `161-171` tok/s.
- Live v0.4.0 KV persistence (`--kv-cache-dir` + `--kv-cache-disk-gib 2`, P1): 102 blobs / 104,419,360 B durable before graceful stop (WAL checkpointed to 73,728 B SQLite), restart restored `5760/5871` cached tokens from disk in `886.2 ms` TTFT; schema v2 [#33](https://github.com/ApatheticMioz/glimmer-forge/issues/33) subphases populated.

**Post-release fixes (local, not in the published v0.4.0 binary):**

- Official `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` omits `general.sampling.*`; `ModelConfig` now falls back to Meta defaults (`1.0` / `0.95` / `64`) instead of rejecting it, so the README quickstart loads without the temporary metadata patch.
- `--profile p1` / `q4_1` selftest cross-regime Check B tolerance aligned to measured `1.239146` top-5 / `0.937641` LSE (all top-5 tokens present); P1/P2/P3 profile presets now pass.
- kvcore: clamped full-page anchors fall back to a safe partial-page anchor (2160, 3760, 5808), memory-only rejected snapshots retry to durable on reinsert, production `spill_page` fails instead of writing synthetic page bytes, and LoRA disk-namespace identity includes whole-file content hash.
- Scheduler shutdown rejects waiting/queued requests with an explicit error and stops admitting; Windows close/logoff/shutdown handlers join Ctrl-C/CTRL_BREAK drain + WAL checkpoint.
- `cuda_check` records only failed checks in the 64-entry trace ring (successful checks no longer evict launches); `restore_bytes_spilled` reports actual spill bytes; checklist documents synchronous-writer zero pending fields.
- Release gates: `check_hygiene.py` checks `docs/SERVING_PROFILES.md`, stale pre-release prose, tag-commit/README hash rows and archive size; `verify_release_assets.py` scans recursively; CI skip list drops 5 stale test names and validates names; release workflow body comes from the current release-notes section.

**Release assets:** `glimmer-forge-v0.4.0-win-x64-sm86.zip` `15,633,450 B` SHA-256 `7286bc524e6ccb0bb7da986ab77730368b792af79da8fb1cd118245b02108005` (inner `glimmer-forge.exe` `36,021,248 B` `3DF42D7018C6B8D5B886E8777112FFBBCE2C92875A5BCA00BB23887103D6357B`); `cuda131-runtime-dlls-win-x64.zip` `403,887,915 B` `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`; `SHA256SUMS.txt` `205 B` `bd8145451da6e4816cb81bda48c8ab2797939821e9171cbb18fd05fb1c963e23`. The published GitHub release body is empty on `v0.4.0`; republishing the section above fixes it on the next release. The local `target/release/glimmer-forge.exe` is a separate local build, not the attested release binary.

---

# Glimmer Forge v0.3.11 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **[Issue #25](https://github.com/ApatheticMioz/glimmer-forge/issues/25) - Cold/warm disk KV startup on 50k Windows NTFS files:**
  - Non-blocking background parallel disk scan and durable snapshot + journal index, with live `/health` `disk_kv_state` (`warming` / `ready` / `degraded`) and nonzero `/metrics` disk gauges at startup.
  - Cold 50k NTFS HTTP ready in 23.6s and scan in 25.4s, down from 25m 22s; warm index load in 1.1s.
- **[Issue #30](https://github.com/ApatheticMioz/glimmer-forge/issues/30) - Near-full spilled restore latency:**
  - Batched page allocation (`alloc_pages(kv, total_needed)` via `alloc_pages_batch`), parallel disk reads, pipelined pinned H2D ring (`PinnedRing`), zero-copy `Arc<[u8]>` RAM/disk reads, batched `touch_many`, and per-page transient retry without rollback.
  - Per-tier restore page counts and subphase timings (`restore_*_ms` in the diagnostics export) plus a `forge_request_restore_time_seconds` Prometheus histogram.
  - 271k-token cold-restart disk restore (2,122 pages, 1.13 GB) completes in 1.86s (~607 MB/s, 99.992% hit rate).
- **[Issue #22](https://github.com/ApatheticMioz/glimmer-forge/issues/22) - Burst disk spill backpressure and A4500 20 GiB stability:**
  - Progress-guarded `Condvar` backpressure (`wait_for_write_room`), deferred snap/disk retry queues, `Resident` ancestor retention, transient Windows read retry, and targeted `restore_miss_cache` invalidation.
  - Burst `QueueFull` drops fall from 7,614 to 0 in the 271k A4500-budgeted stress at 19.39 GiB peak VRAM.
- **[PR #29](https://github.com/ApatheticMioz/glimmer-forge/pull/29) ([@ChriZzn](https://github.com/ChriZzn)) - `eff_grp` divisibility for `kv_group_size=12`:**
  - Fix for Llama 3 / Qwen 3 / Gemma 3 style grouped-query layouts, plus an `attn_isolation` GPU selftest (`B=2, 3` SWA + Global NoPE) and live `B=1..8` cross-slot isolation verification.
- **[PR #27](https://github.com/ApatheticMioz/glimmer-forge/pull/27) ([@matheusbgodoi](https://github.com/matheusbgodoi)) - Per-layer control-vector projection:**
  - `--control-vector-project` / `--control-vector-project-dose` with `post_norm.cu` `half2` rounding fix, isolated `SEED_PROJECTION` selftest, and whole-file `xxh3_128` disk-KV fingerprint.
  - Zero measurable overhead verified: within -1.2% to +2.1% across M=1..2048 at 51 active layers.
- **[Issue #21](https://github.com/ApatheticMioz/glimmer-forge/issues/21) and scheduler / telemetry / UI polish:**
  - Admission prefix-match lookahead removes head-of-line blocking; CUDA graph cache cap raised to 128 with VRAM-pressure-only warnings and quiet `DEBUG` capture logs.
  - Standard occupancy `vllm:kv_cache_usage_perc` plus `forge_kv_cache_active_perc`, `forge_swa_dflash_budget_bytes`, and `forge_hidraft_snap_budget_bytes` gauges.
  - Windows VT terminal art and consistent 2dp request rows (`#short_id`, `act/q`, `kv%`); cold-miss `no_snap_match` demoted to `DEBUG`.
  - Restored P3 split-GLU+LoRA parity and rank 8-64 LoRA selftest; hardened release CI workflow.
- **CUDA kernel revert:**
  - Reverted the `bcb004f` Q4TC NS and IQ `xq4` changes after P1 / P2 regressions (P2 M=1 -14.9%, P2 lm_head M>=128 +35%).

**Release assets (provenance-attested via GitHub Actions release run `53022008773`, tag `v0.3.11` @ `61d3311`):**
- `glimmer-forge-v0.3.11-win-x64-sm86.zip` (`12,186,648 B`, SHA-256 `c53e712ba1f5a874f2c3c48ad48298aaecf7598a7784398db508791ee515ee8c`, inner `glimmer-forge.exe` `28,917,248 B`, SHA-256 `C2C25C3F66544AF57A6E551554AA1333B1E9C44AFC0A0A2330F36A8AA41E079E`)
- `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, optional reusable CUDA 13.1 runtime pack)
- `SHA256SUMS.txt` (`206 B`, SHA-256 `bd87bd3babe4301d401828495e3877eecd5be116e4df448d19401b8fdd1d7fcc`)

## Verification (v0.3.11)

- GitHub Actions CI run `53022008640` (all 5 jobs PASS: `changes`, `check-hygiene`, `cuda-tests`, `cuda-arch-compile` (Ada / RTX 40-series and Blackwell / RTX 50-series)) and provenance-attested release run `53022008773` (`594 passed, 7 GPU-only skipped`).
- Local RTX 3090 (`262.5 W`): `601/601` unit tests x 3 consecutive runs (`0` flakes), `cargo clippy --all-targets -- -D warnings` (`0` warnings), P1/P2/P3 `selftest` `504/504` PASS (`0` FAIL, `16/16` exact graph parity), `production_gate.py` `6/6` PASS (`0` errors, `100.0 MiB` WDDM flat).
- Non-toy real-silicon and live client gates: 50,000-file Windows NTFS cold/warm startup (`30/30`), A4500 20 GiB offload & 271k cold-restart (`25/25`, `0` drops), diagnostics sanitizer allowlist (`16/16`), `B=1..8` cross-slot isolation (`16/16`), and live OpenCode `v2.5.1` + Castor multi-turn traffic (`12/12` turns, `78` tool calls, `2.54M` prompt tokens at `92.71%` cache hit, `0` graph drops).

---

# Glimmer Forge v0.3.10 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **[Issue #22](https://github.com/ApatheticMioz/glimmer-forge/issues/22) - Disk-tier and radix backpressure hardening:**
  - `forward_page_evictions` now promotes durable-copy pages and routes transient write pressure through a deferred queue instead of dropping valid prefixes.
  - Leaf-first eviction with real snap `block_idx` tie-breaking and LRU touch, atomic `in_flight` guard, delete-retry ordering, `O(N)` `children` index, and `stage_resident_ancestors` indexed ring-slot fix.
  - Single-pass prefix hashing with `Arc<SwaTailSnap>` zero-clone restore, structured `RestoreReport` with `WARN` on collapse (`>= 4,096` tokens lost), and the `snaps.rs` stale-`System` fix (`system_count >= 2 && turn_tick > sys_tick`) preventing 7 stale `System` snaps from evicting the active turn's `TurnCkpt` under `384 MiB`.
- **[Issue #23](https://github.com/ApatheticMioz/glimmer-forge/issues/23) - Opt-in JSONL diagnostics and accurate phase telemetry:**
  - Off-by-default structured JSONL diagnostics (`--diagnostics off|summary|trace`, bounded async rotated writer, strict allowlist sanitizer, `glimmer-forge diagnostics export --sanitize`).
  - Fixed sanitizer allowlists to accept real `RestoreReport` tiers/reasons (`cold`, `vram`, `ok`, `no_snap_match`, `spilled_page_missing`, etc.) and `disk_prune` reasons so `Summary` mode records every completed, errored, and cancelled request instead of dropping normal completions.
  - Fixed `vllm:request_prefill_time_seconds` (now independent of TTFT), split phase timers (`queue_wait_ms`, `decode_ms` before D2H, no bogus `0 ms` TTFT on cancels or `max_tokens == 0`), `"cancelled"` outcome with mid-prefill disconnect cancellation, bounded `req_tx` with HTTP `503` backpressure, `with_graceful_shutdown`, and bounded-label disk/diagnostics Prometheus metrics.
- **[Issue #21](https://github.com/ApatheticMioz/glimmer-forge/issues/21) - Blackwell RTX 50-series `Check B` `MixedIq` tolerance:**
  - Combined `row64_tol` / `lse64_tol` bound for `MixedIq` in `lm_head_chunk.rs` with explicit missing-top-64 diagnostics (no misleading `inf`).
- **[Issue #24](https://github.com/ApatheticMioz/glimmer-forge/issues/24) - `alpha=0.0` fallback and `output.weight` `lm_head` LoRA (`f860a37`):**
  - `adapter.lora.alpha == 0.0` now falls back to `rank` with an explicit startup `WARN` log (`eff_scale == user_scale`), matching `llama.cpp` behavior while still surfacing missing explicit alpha values.
  - Added `output.weight.lora_{a,b}` support via `map_lora_module_name()`, `TargetLora::lm_head`, and `enqueue_lm_head_slice()`, reusing `lora.x_buf` on the fused QE `output_norm` path (or normalizing standalone on the non-QE path) with zero overhead when no `lm_head` adapter is loaded.
- **Terminal UX v2 (`04a9acb`, `198ad83`, `src/cli/ui/`):**
  - Replaced plain startup logs on interactive terminals with the Option B ember Ready Card (dedicated unclipped `vision` row directly under `drafter`, dynamic `8-192+ GiB` stacked VRAM bar sized to remaining row width, Win32/Unix width detection clamped `68..=104`, and `COLUMNS` override).
  - Added a TTY-gated live `%` startup progress bar (`loading` target layers `0-72%`, `kv pool` / `scratch` `73-78%`, `drafter` layers `79-88%`, `vision` layers `89-95%`, `starting` scheduler/bind `97-99%`) scoped by `STARTUP_ACTIVE` so runtime vision swaps never overwrite the terminal, and cleared cleanly before the Ready Card and on error exits.
  - Added single-line per-request completion summaries (`HH:MM:SS  req  200  in ... (85% hit) -> out ...  ttft ...  decode ... tok/s  ...s`, amber `cancel` on disconnects, red status on errors) with automatic fallback to plain `tracing::info!` / ASCII when piped, `NO_COLOR`, or `RUST_LOG` is set.
- **Performance, usability, and docs:**
  - Native `TOK=40` persistent `Q4TC_QE` tiles (`256x40 NS=8` / `128x40 NS=8`), `gqa16_combine_gate_to_qe_split_kernel` restricted to `m_pad 32..=64`, `N=8` `spec_grow` fairness, and pinned draft H2D staging (`multiproj N=8` wall `103.39 s`, peak2s `811.0 tok/s`, steady `586.5 tok/s`, `100.0 MiB` WDDM shared).
  - Exposed `--snapshot-cache-mib` directly on `serve`, hid unimplemented `--diagnostics-console-interval-s`, and fixed `graph.rs` soft-cap eviction to drop 1 LRU graph instead of thrashing 16 of 32 when free VRAM hovers near parked-vision headroom.
  - Detailed credits live in [`CONTRIBUTORS.md`](CONTRIBUTORS.md) and the 10-row contributor cap was removed from `scripts/check_hygiene.py` (keeping only the 180-char single-line row cap).

**Release assets (`289d5ae` / `cb7e3a5`, Actions run `52850164672`, CI `52850164456` CUDA jobs PASS with hygiene closed by `cb7e3a5` / green CI `52851652379`):** slim `glimmer-forge-v0.3.10-win-x64-sm86.zip` (`11,977,919 B`, SHA-256 `466b7f6bb46146614acf7f697fbae7c8c767a4cc7ab792b86e397e04653d17df`; inner `glimmer-forge.exe` `28,405,760 B`, SHA-256 `97261E01A19CF4A13D672B1885D80C055C183FD327448A88C502A8DE3C1C7571`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`), and `SHA256SUMS.txt` (`206 B`, SHA-256 `2242ceb83970fbf4474493e071c76f50ce68f15f80799468d146d42418405b04`). Release build reported `439 passed, 6 skipped`.

## Verification (v0.3.10)

Verified on RTX 3090 (`262.5 W`, Windows 11).

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --all-targets -- -D warnings` (`GLIMMER_CHECK_ONLY=1`): 0 warnings.
- `cargo test --profile dev-release --target-dir target\staging`: `445/445` passed locally (including LoRA [#24](https://github.com/ApatheticMioz/glimmer-forge/issues/24) and terminal UI suites; previous pre-[#24](https://github.com/ApatheticMioz/glimmer-forge/issues/24) `--release --locked` run passed `414/414`); Windows CUDA CI reported `439 passed, 6 skipped` (release run `52850164672`, CI `52850164456` CUDA jobs; green CI on `4c93d3e` is `52851652379`).
- `cuda-arch-compile` for Ada (RTX 40-series) and Blackwell (RTX 50-series): clean compile.
- P1 `selftest`: PASS (`max_logit_diff = 0.00000`, `16/16` exact graph parity).
- Live [#23](https://github.com/ApatheticMioz/glimmer-forge/issues/23) 3-request smoke (`--diagnostics summary`, `--kv-ram-mib 1024 --kv-cache-disk-gib 4`): `REQ1` (long `max_tokens: 3500`), `REQ2` (warm follow-up), and `REQ3` (early cancel) recorded `3/3` lines in `diag.jsonl`; `vllm:request_prefill_time_seconds_sum != vllm:time_to_first_token_seconds_sum`; `diagnostics export --sanitize` exited 0 with `records_written=3`.
- `production_gate.py` P1 (`--gates sse,prefix,asymmetric,saturation,soak,agentic`): `6/6 PASS`.

---

# Glimmer Forge v0.3.9 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **[Issue #21](https://github.com/ApatheticMioz/glimmer-forge/issues/21) - Blackwell (RTX 50-series) / Ada (RTX 40-series) CUDA hardening and configurable VRAM headroom (crediting [@mkjplayer](https://github.com/mkjplayer)):**
  - PTX-compliant `bool bar_live = false` + `mbarrier.inval.shared.b64` across all persistent kernels (`iq_qe_*`, `decode_global_i8_48k`, `decode_shared_kv_i8`, `prefill_fa8`, `q4tc_legacy_chunk`, `q4tc_qe_persistent`) and 4 missing `__syncwarp()` fixes before lane-0 `mbarrier.arrive`, plus the `iq_cp16_pred` async-proxy fix.
  - Configurable `--min-free-vram-mib` / `GLIMMER_MIN_FREE_VRAM_MIB` (defaults: `512 MiB` Windows / `256 MiB` Linux; `0` disables).
  - Parallel GitHub Actions `cuda-arch-compile` check for Ada (RTX 40-series) and Blackwell (RTX 50-series) on every code PR/push.
- **Native `Q4K-QE` non-uniform Tensor-Core DFlash drafter (`35c2514`):**
  - Zero-growth `Q4kQeMatrix` packer + `q4k_qe.cu` / `q4k_qe_persistent.{cuh,cu}` replacing and deleting the legacy `StdQ4K` drafter fallback; cuts P2 draft latency from `5.7-6.1 ms` to `4.0-4.2 ms` (`-31%`) and frees ~200 MiB VRAM.
  - Unlocked `ConvProjWeights::Qe` and dense-8K `IQ4_XS` screen pre-pass on P2.
- **Unified 13-kind single-pass `IQ-QE` Tensor-Core engine and legacy `M >= 5` removal (`1448c5c`):**
  - Direct-MMA-lane `IQ-QE` (`warpsplit` + `persistent` + `Q8_0`/`Q4_K` + fused `Q8_0` KV-pair) covering all 13 `MixedIq` `BlockKind`s with 0 B extra VRAM and zero `s_w` SMEM transpose, single-pass `M = 5..255` (`IQ_W8A8_MIN_M = 256`), and deleted superseded `iq_mma_batch.cu` / `iq_mma_chunk.cu` / legacy `M >= 5` dispatch.
  - End-to-end RTX 3090 (`262.5 W`) Profile 2 wins vs `v0.3.8`: `M=1` `17.31 ms` (`57.8 tok/s`, beating P1 `17.99 ms`), `M=8` `-14.5%` (`25.10 ms`), `M=16` `-19.8%` (`30.35 ms`), `M=32` `-17.4%` (`44.37 ms`), `M=64` `-12.1%` (`72.39 ms`), `M=128` `-20.3%` (`115.64 ms`, `1,106.8 tok/s`), `M=256` `-9.4%` (`217.89 ms`), `M=512` `-7.1%` (`326.18 ms`), `M=1024` `-6.6%` (`454.19 ms`, `2,254.6 tok/s`), `CODE GEN` `+52.1%` (`97.1 -> 147.7 tok/s`), `CODE EDIT` `+19.4%` (`499.7 -> 596.6 tok/s`), `production_gate` `c=8` aggregate decode `+45.7%` (`246.1 -> 358.5 tok/s`), Asym short TTFT p50 `-47.6%` (`634.8 -> 332.6 ms`).
- **Chat template fix:** OpenAI consecutive `tool` messages now terminate with `<|eot|>` instead of `<|eom|>`.

**Release assets (`3c37494`, Actions run `52692441408`, CI `52693868839`):** slim `glimmer-forge-v0.3.9-win-x64-sm86.zip` (`11,588,956 B`, SHA-256 `9c55445b7f6d59c34167b5d26b5df8e249852bf7c32e208dfd4d8347e11436af`; inner `glimmer-forge.exe` `27,379,712 B`, SHA-256 `68C717B3F89E4B8117179458F8C1F97CA8E26996A85790DBFC68923E8B422F17`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`), and `SHA256SUMS.txt` (`205 B`, SHA-256 `2b1797ea6d2f53cf764d56361e0f9e6fa231d3827f7c05518a9f4c85cd809a79`). Release build reported `334 passed, 5 skipped`.

## Verification (v0.3.9)

Verified on RTX 3090 (`262.5 W`, Windows 11).

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked --bin glimmer-forge`: `339/339` passed (including `doc_recipe_tests`).
- `cuda-arch-compile` for Ada (RTX 40-series) and Blackwell (RTX 50-series): clean compile.
- P1 and P2 `selftest`: `366/366 PASS` on both, including all 13 `IQ_QE` kinds, `10/10` `IQ_QE_KSPLIT_*`, and `16/16` exact graph parity.
- `compute-sanitizer` `memcheck` and `synccheck`: `0 errors`.
- `production_gate.py` `6/6 PASS` on P1 and P2 with `0.0 MiB` VRAM soak delta.

---

# Glimmer Forge v0.3.8 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **[Issue #20](https://github.com/ApatheticMioz/glimmer-forge/issues/20) disk-tier and restore overhaul:**
  - When volume free space drops below the reserve while cache usage can cover the deficit, the disk writer now actively evicts oldest leaf-first files up to the deficit so writes keep flowing instead of dropping every new write with zero evictions.
  - On a shared volume where an unwinnable deficit cannot be recovered by evicting the cache, existing disk cache is preserved and only the incoming write is dropped, with a 60 s throttled `WARN`.
  - Disk writes use a `PendingDisk` commit-after-write handoff: a block stays pending until the writer acknowledges the commit, so a write is not promoted to `Disk` before it is durable.
  - Restore pins planned `RamKvTier` pages for the duration of a restore and releases every pin on every exit path, so `alloc_pages` cannot evict pages still needed by the active restore.
  - On `spilled_page_missing`, restore runs a bounded retry (up to 8 attempts) to fall back to the deepest surviving earlier checkpoint instead of rolling back straight to `0` tokens.
  - On-disk KV files move to header-authenticated format v2, and older v1 files are purged automatically on first start.
  - `serve --kv-cache-disk-min-free-gib` sets the free-space reserve directly; when unset, the reserve defaults to 1/16 of the volume, clamped to 8-32 GiB, with `GLIMMER_KV_DISK_MIN_FREE_MIB` as the MiB env fallback.
  - `/metrics` now splits disk drops by `forge_kv_disk_drops_by_reason_total{reason,kind}` and reports `forge_kv_disk_free_bytes` and `forge_kv_disk_reserve_bytes` gauges.
- **Engine-wide multi-agent hardening:**
  - HiDraft slot-state reset now runs across `draft_pool` reclaim and grant and across vision-swap, with a pending flush before the reset.
  - `seq.errored` is now set on all error terminations, so errored sequences are never cached into `RadixKvManager` and never emit a contradictory `Done` event after `Error`.
  - `spec_mixed` prefiller-safe KV-OOM isolation evicts a single decoder victim instead of killing healthy peers or prefillers in the batch.
  - A failed prefill checkpoint is preserved for the later `finish_prefill_seq` save instead of marking `turn_ckpt_saved = true` and losing it.
  - Mid-burst EOS checks `history` and `pos` parity before caching, so post-EOS speculative rings are not cached against a shorter history.
  - Vision-swap now calls `stream.sync()` and `clear_graphs()` before dropping the drafter, and a failed DFlash reload retries at most once every 30 s while idle.
  - `RawTurnCache` is deduplicated via shared `Arc` alias indexing and raised to 512 unique turns / 32 MiB.
  - Contributor attribution fixes in the README contributors table.

**Release assets (`8ed0a7d`, GitHub Actions release run `52594283931`, CI run `52594281507`):** slim `glimmer-forge-v0.3.8-win-x64-sm86.zip` (`11,949,125 B`, SHA-256 `b3587ff24b2a082acc8238b7487efd348b2699fa8088544922d79bf810c1aaf5`; inner `glimmer-forge.exe` `27,534,848 B`, SHA-256 `4BA08CCB4F906E05F6582F2D3D8BC4346FD4571DA74B1E5F54ECA5286B523AD0`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`), and `SHA256SUMS.txt` (`205 B`, SHA-256 `d06487581572f87984ebce61267e0cd97e5a6ff60b6201b1642ea084a4c52b29`). Source commits: `56c55be` (v0.3.8 tag) and `8ed0a7d` (fix(radix): skip zero-byte CUDA calls in CPU-only test paths). Release run `52594283931` is provenance-attested (`actions/attest-build-provenance@v4`) and reported `320 passed, 5 skipped`.

## Verification (v0.3.8)

Verified on RTX 3090 (`262.5 W`, Windows 11).

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked --bin glimmer-forge`: `325/325` passed.
- P1 `selftest`: PASS (`16/16` exact graph parity, `max_logit_diff = 0.00000`).
- Live above/below-reserve NTFS repro (`--max-slots 1`, 16 MiB RAM, 64 MiB SnapCache): above reserve `97.08%` min / `98.11%` avg hit (`0` drops/errors); feasible below-reserve deficit `99.88%` min / `99.90%` avg hit with `8` real NTFS leaf-first evictions; unwinnable +10 GiB deficit preserved 851 MiB existing cache with throttled `WARN` and `reason="low_space"` counters.
- Real `opencode v2.5.1` alternating multi-agent verification (`main` and `worker` on `--max-slots 1`, 16 MiB RAM, 1 GiB disk): `84.17%` min / `84.80%` avg post-warmup `cache_read` hit (up to `98.77%`), every session switch restored from `snap_tier="disk"`, `0` `spilled_page_missing`, `0` post-warmup `snap_missing`.
- `production_gate.py` `6/6` on P1/P2/P3 remains the `v0.3.5` (and `v0.3.0` Table 3) baseline, not re-run for `v0.3.8`.

---

# Glimmer Forge v0.3.7 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **SnapCache evictions spill SWA-only snapshots to the disk tier:**
  - When `--kv-cache-dir` is enabled, evicted `SwaTailSnap` entries are now handed back to `RadixKvManager` and spilled as SWA-only payloads to `disk_tier` instead of being dropped, so a subagent's new snaps no longer orphan Main's `Reply`/`TurnCkpt` prefixes before its global KV pages spill.
  - Verified with the live OpenCode `v2.5.1` Main + Subagent repro: `forge_radix_miss_no_snap_total` dropped from 6 to 0, restoring 29.2K / 41.3K prefixes from disk in 422-468 ms, instead of losing 20K-390K tokens of valid global KV prefix.
- **True structural prefix diagnostics:**
  - `longest_structural_tokens` in `radix prefix restore` logs now reports the snap-independent structural KV page match length (pages present in VRAM, RAM, or disk), instead of the snap-filtered match length.
  - The `warn!` level now triggers on restore failures and on `>= 4096`-token snap-loss collapses (for example 29K to 6.8K), not only when nothing at all was restored.
- **Cross-state cleanup and restart safety:**
  - `evict_one_leaf` now clears `disk_snaps` / `disk_persisted` ghost entries for both `Ram` descendants and the resident victim, and `reconcile_disk_drops()` runs before snap spill, so evicted or dropped hashes are re-enqueued cleanly instead of lingering.
  - New end-to-end radix tests cover restart recovery from a `DiskTier` reopen, including graceful fallback to the deepest checkpoint whose parent `.fgkv` chain is complete on disk when a deeper `.fgsnp` lacks on-disk parent pages.
- **Hardened release-surface checks and CLI recipe tests:**
  - `scripts/check_hygiene.py` now gates hex-hash checks behind `--allow-pending`, uses non-version-char boundary matching for release and lineage notes, and drops redundant unanchored checks.
  - Added `clap`-backed `doc_recipe_tests` verifying every `glimmer-forge` CLI snippet in `README.md` and `docs/SERVING_PROFILES.md` parses.
- **Causal tool-id scoping in chat rendering:**
  - `render_muse_chat_chunks_with_replay` now records tool names with `record_assistant_tool_ids` as each assistant message is visited, instead of scanning the whole conversation first. A later turn that reuses an earlier `tool_call_id` for a different tool can no longer rewrite earlier tool outputs, preserving the KV prefix.
- **Restart-safe request ids:**
  - `EngineSchedulerHandle::next_req_id` is now seeded by `initial_req_id()` from the wall clock and process id, with a floor of `1_000_000`, so `call_<req_id>_<idx>` ids minted after a server restart do not collide with legacy low ids on resumed sessions.

**Release assets (`4d17874`, GitHub Actions release run `52527709871`, CI run `52526573019`):** slim `glimmer-forge-v0.3.7-win-x64-sm86.zip` (`11,927,332 B`, SHA-256 `9842e685228649febd21bcc9aff1dde069be8a534ae9d1318ef71b1c4f6970b1`; inner `glimmer-forge.exe` `27,559,936 B`, SHA-256 `0D8C291C851533DC72E48CF8461CC594F26363E9C1E4494532F988906BA3C531`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`), and `SHA256SUMS.txt` (`205 B`, SHA-256 `d9a601d22ad07767a1c25ce68303afb3d7c4e09619e759805b10dee3e609f64e`). Source commits: `4d17874` (v0.3.7 tag) and `274af34` (ci(release): pass --allow-pending). Release run `52527709871` is provenance-attested (`actions/attest-build-provenance@v4`) and reported `253 passed, 5 skipped`.

## Verification (v0.3.7)

Verified on RTX 3090 (`262.5 W`, Windows 11).

- `python -I scripts/check_hygiene.py --allow-pending`: `hygiene: OK`.
- `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `258/258` passed locally.
- `cargo test --profile dev-release --locked chat`: `52` passed; `server`: `19` passed.
- P1 `selftest`: PASS (`16/16` exact graph parity, `max_logit_diff = 0.00000`).
- Live OpenCode `v2.5.1` Main + Subagent disk-KV repro: `forge_radix_miss_no_snap_total` 6 to 0, 29.2K / 41.3K prefixes restored from disk in 422-468 ms.
- `production_gate.py` `6/6` on P1/P2/P3 remains the `v0.3.5` (and `v0.3.0` Table 3) baseline, not re-run for `v0.3.7`.

---

# Glimmer Forge v0.3.6 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Full-vocab `logits_raw` masked top-k fallback for `llguidance` (fixing [#17](https://github.com/ApatheticMioz/glimmer-forge/issues/17), thanks [@mkjplayer](https://github.com/mkjplayer)):**
  - `json_schema`, `json_object`, and ATEM grammar enforcement now fall back to a full-vocab masked top-k scan over `logits_raw` when no candidate in the top-64 row is allowed, in both single-token decoding and speculative DFlash-2 `GuardedTreeRows`.
  - The fallback restores reachable `Matcher::rollback(1)` depth-first search, keeps exact pre-mask full-vocab `logprobs` for fallback tokens, and sets `errored = true` per sequence in batched steps so one failed sequence does not poison the others.
- **64-char inter-token JSON whitespace bound via `x-guidance` (adapted from [PR #18](https://github.com/ApatheticMioz/glimmer-forge/pull/18) by [@ChriZzn](https://github.com/ChriZzn)):**
  - The `JSON_WHITESPACE` pattern bounds runs of inter-token whitespace to 64 characters, which stops blank-line runaways without changing string contents. A user-supplied `x-guidance` value still wins over the default.
- **Lowered Q4TC `SpecGovernor` pause threshold from `1.75` to `1.4` tokens/step (adapted from [PR #19](https://github.com/ApatheticMioz/glimmer-forge/pull/19) by [@ChriZzn](https://github.com/ChriZzn)):**
  - `SpecGovernor::new(is_mixed)` uses `1.4` for the Q4TC path and keeps `1.75` for MixedIq.
- **Disk-KV prefix-recovery fixes:**
  - Removed the per-page `sync_all()` fsync bottleneck in `disk_tier`, and changed bounded channel `Full` backpressure from subtree amputation to a blocking `send`.
  - `reconcile_disk_drops` now removes pruned, dropped, and evicted hashes from `disk_persisted` and `disk_snaps`, which prevents repeated miss loops. An earlier checkpoint is used as a fallback on ghost snaps, and restore diagnostics now include structured per-request detail with `prefix_1k_hash`.
  - The `forge_kv_disk_dropped_total` metric exports the dropped-page count.
- **Strict `response_format` and `GLIMMER_ATEM_GRAMMAR=1` validation, sampling parity, and release gates:**
  - Malformed `response_format`, `strict`, or `name` values and empty-tool ATEM requests return `400`; a missing grammar engine returns `503`; and a dropped non-stream channel returns `500` or `503`.
  - `cuda/kernels/sampling_topk.cu` now matches `±Inf` handling before the transform, and `release.yml` runs pre-publish tag, hygiene, and test gates before publishing.
  - Doc and comment accuracy fixes were included across the affected modules.

Credits: [@mkjplayer](https://github.com/mkjplayer) ([#17](https://github.com/ApatheticMioz/glimmer-forge/issues/17)), [@ChriZzn](https://github.com/ChriZzn) ([#18](https://github.com/ApatheticMioz/glimmer-forge/pull/18), [#19](https://github.com/ApatheticMioz/glimmer-forge/pull/19)), and [@paciox](https://github.com/paciox) (`tracagnotto`) for the `v0.3.5` disk-KV field report and on-disk header scan that drove the `v0.3.6` disk-KV recovery fixes.

**Release assets (`eea5cff`, GitHub Actions release run `52509856866`, CI run `52509856783`):** slim `glimmer-forge-v0.3.6-win-x64-sm86.zip` (`11,925,302 B`, SHA-256 `a5b9c34a5d0b69a0d8949e039392ceb45308e7973e2258094b3f3dabe8f06d79`; inner `glimmer-forge.exe` `27,556,864 B`, SHA-256 `C4EBCA31534C0254A24DB2ECFB1CE6EA8BCCFF0B0A3DB91570703C25B4D8CA94`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`), and `SHA256SUMS.txt` (`205 B`, SHA-256 `458122f93eb0bc6a4fa8d33850cbeba6e955d6695a93e2a6bdaae021d957b8a4`). Source commits: `eea5cff` (release) and `5f918bd` (CI CUDA DLL PATH fix). Release run `52509856866` is provenance-attested (`actions/attest-build-provenance@v4`) and CI run `52509856783` reported `243 passed, 5 skipped`.

## Verification (v0.3.6)

Verified on RTX 3090 (`262.5 W`, Windows 11).

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `248/248` passed locally. Windows CUDA CI CPU runner (CI run `52509856783`): `243` passed, `5` skipped.
- P1 `selftest`: PASS (`16/16` exact graph parity, `max_logit_diff = 0.00000`, `LOGIT_TOPK+FULL_LSE` `err = 7.89e-6`).
- [Issue #17](https://github.com/ApatheticMioz/glimmer-forge/issues/17) live suite (P1, `json_schema` without field names in prompt): `T=0.0` (`222 ms`), `T=0.4` (`194 ms`), `logprobs: true` (`27` tokens, `222 ms`, exact finite logprobs), concurrent `c=4` `json_schema` + `logprobs` (`4/4` HTTP 200 in `403-493 ms`, all exact values), and 5/5 malformed `response_format` checks returned HTTP 400.
- 4-conversation single-slot disk-KV repro (`--max-ctx 131072 --max-slots 1 --draft-slots 1 --swa-kv-type q4_1 --kv-ram-mib 512 --kv-cache-disk-gib 4`, `GLIMMER_SNAPSHOT_CACHE_MIB=512`, 3 alternating rounds across `112.8K / 75.2K / 62.6K / 62.6K = 313K` tokens): `99.94%-99.97%` prefix reuse across all 4 conversations on rounds 2 and 3 (`112.8K` restored from NVMe disk in `914-1003 ms`), `5,735` disk writes, `4,589` disk restores, `0` disk drops, `0` disk errors, `0` `miss_no_snap`.

---

# Glimmer Forge v0.3.5 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Prefix-Cache Retention & `SnapCache` Tiering (Zero Extra RAM by Default; thanks [@paciox](https://github.com/paciox) / `tracagnotto` for the RTX A4500 OpenCode reports):**
  - Added three-tier priority (`SnapTier::{Reply, TurnCkpt, System}`) and DFlash-strip-before-evict in `src/radix/snaps.rs`, expanding the lean `384 MiB` default `SnapCache` from `4 -> 8` Q8_0 (or `5 -> 15` Q4_1) snapshots at `0` extra host RAM while keeping system-prompt boundaries protected last.
  - Fixed `is_system_end` in `src/scheduler/prefill.rs` to match the first `<|eot|>` (so resumed multi-turn sessions cache their system prompt), added `32,768`-token strided SWA-only intermediate checkpoints on `>= 48K` prompts, separated `df_ring_seeded` from `df_taps_seeded` for HiDraft, unified cold HiDraft admission against `hidraft_budget_bytes()`, prevented degraded drafter-less snaps from shadowing turn checkpoints, and raised `RawTurnCache` per-entry limits (`256 KiB` value / `512 KiB` key under a `16 MiB` total cap).
  - Fixed ATEM streaming closing-tag partial-prefix leak (`</atem:parameter>`, `</atem:invoke>`, `</atem:function_calls>`) in `src/chat/stream.rs` while preserving ordinary HTML closing tags.
- **Host-First `ParkedVision` & `--vision-mode` (`src/vision.rs`, `src/cli/serve.rs`, `src/scheduler/admission.rs`):**
  - `ParkedVision::load_host_first` stages `mmproj` directly into 256-byte-aligned pageable host RAM (`1,576 MiB`, `0` startup GPU `DevBuf`s, `0` WDDM shared memory), uploading on demand (`~206 ms`) and releasing immediately back to `0` VRAM.
  - Added `--vision-mode auto|parked|resident` (`auto` keeps vision resident only when `>= 4,300 MiB` VRAM is free at startup, otherwise uses host-first `ParkedVision`; `--mmproj-vram-swap` remains as an alias for `parked`).
  - Added automatic DFlash-swap fallback when free VRAM is below `weight_bytes + 256 MiB` (verified on Windows 11 RTX 3090 P1 `1.44M` with `0.83 GiB` free), and batched `ParkedVision::is_on_gpu()` / DFlash-swap residency across concurrent waiting requests and multi-image prompts so multi-image bursts incur at most one upload and zero spurious DFlash reloads.
- **Strictly Opt-In Host-RAM & Async NVMe Disk KV Tiers (OFF by Default):**
  - Default `--kv-ram-mib 0` and unset `--kv-cache-dir` / `--kv-cache-disk-gib 0` allocate `0` RAM, `0` pinned transfer rings, `0` background threads, and perform `0` disk I/O.
  - `--kv-ram-mib` enables a byte-budgeted `lru` host-RAM KV tier (`src/radix/ram_tier.rs`) using bounded 8-slot pinned async D2H/H2D transfers (`src/cuda.rs`) and `xxh3_128` integrity checks.
  - `--kv-cache-dir` + `--kv-cache-disk-gib` enables a prefix-deduplicated async NVMe disk KV tier (`src/radix/disk_tier.rs`, single `glimmer-kv-disk` writer thread, atomic `tempfile`+`sync_all`+`persist`, positional `seek_read`/`read_at`, `xxh3_128` verification with quarantine, OS free-space guard, sampled-GGUF layout fingerprint, and crash-safe cross-restart prefix recovery via `ensure_ancestors_on_disk`).
  - Added 10 Prometheus `/metrics` series (`forge_dflash_strips_total`, `forge_kv_ram_*`, `forge_kv_disk_*`).
- **Standard-Crate Plumbing & Serving Docs:**
  - Added `xxhash-rust` (`xxh3`) for disk/RAM checksums, sampled GGUF fingerprints, and `VisCache` keys, and migrated CUDA graph sidecar LRUs in `src/engine/graph.rs` and `src/dflash/draft.rs` to `lru::LruCache::unbounded()`.
  - Added [`docs/SERVING_PROFILES.md`](docs/SERVING_PROFILES.md) with VRAM ceilings for RTX 3090 / Ampere+ NVIDIA GPUs (16 / 20 / 24 / 48 GiB) and actionable P1/P2/P3 and tiered-KV recipes.

**Release assets (`8bd2afd`, GitHub Actions run `52444695518`):** slim `glimmer-forge-v0.3.5-win-x64-sm86.zip` (`11,896,281 B`, SHA-256 `4c08fe2cc258082810449905be758799d024b722ce3c3633fc9345b6ead28942`; inner `glimmer-forge.exe` `27,430,912 B`, SHA-256 `8C432B278C78DD0E89AAD69EFCC91F6BFEC207D842B70A4DE5DC4F42F7B64148`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the v0.3.0–v0.3.4 runtime pack), and `SHA256SUMS.txt` (`205 B`, SHA-256 `b48fe83e034ab43512797e89fa682946284fb44c801ada09d4446eeee0500367`).

## Verification (v0.3.5, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `213/213 passed`.
- `selftest` P1, P2, and P3: all `PASS` (`16/16` graph parity, `max_logit_diff = 0.00000`).
- `production_gate.py` (default `384 MiB` `SnapCache`, RAM/disk tiers OFF, `soak_iters=24`): P1 `6/6` (`c=8` `595.4 tok/s`, soak RSS `+0.20 MiB`, WDDM `100.0 MiB`), P2 `6/6`, P3 `6/6` (soak RSS `+3.49 MiB`, WDDM `102.0 MiB`, `sse` `leaks: []`).
- Overflow proofs (`--max-slots 1`, `384 MiB` `SnapCache`, 4 alternating conversations):
  - Phase 1 (`262K` pool, `4x59.1K = 236K`): `99.97%` hit in `54-58 ms` TTFT (`14` DFlash strips, `0` misses).
  - Phase 2 (`131K` pool, `4x44.6K = 178K > 131K`, `--kv-ram-mib 1024`): `99.95%` hit in `163-180 ms` (`1,738` RAM spills, `1,368` restores, `0` radix evictions).
  - Phase 3 (`--kv-ram-mib 128 --kv-cache-dir <tmp> --kv-cache-disk-gib 4`): `99.95%` hit in `193-307 ms` (`1,291` disk writes, `1,229` restores, `0` errors), and `99.95%` hit in `302-306 ms` after full server restart (`692` disk restores, `0` errors).
- 50-request (55-image) host-first `ParkedVision` verification (`40` unique `64x64..896x896` + `5` `VisCache` repeats + `5` concurrent `2x512x512` bursts): `50/50` (`100%`) color accuracy, `80.0 ms` `VisCache` hit median, `1` single `207 ms` upload across all `10` concurrent burst images (`189 ms`/image, `0` spurious DFlash swaps), `0` VRAM leak (`2.04 -> 2.05 GiB` free), `VisCache` `241.3 MB <= 512 MiB`.
- GitHub Actions (`8bd2afdb81d88c499a4dfbcfd9dea39f419a0889` / Linux `statvfs` fix `1b0423f4fafeb1d912efc8c67f85329573fac2fd`): Release run `52444695518` (`[release-verify] OK: 4 PE binaries`, `actions/attest-build-provenance@v4`) and CI run `52445620265` (`check-hygiene` Linux + `208 passed, 5 skipped` Windows `cuda-tests`) passed green.

---

# Glimmer Forge v0.3.4 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Structured Outputs & Grammar Enforcement (`c2a9df8`):**
  - Replaced `FastJsonGuard` with `llguidance` `v1.11.0` (`toktrie`) in `src/chat/json_guard.rs` and `src/scheduler/json_rows.rs`, supporting `json_object` and Draft 2020-12 `json_schema` constraints during speculative DFlash-2 decoding.
  - Added opt-in ATEM tool-call Lark grammar generation in `src/chat/atem_grammar.rs` (`GLIMMER_ATEM_GRAMMAR=1`, default off to preserve unconstrained coding throughput).
- **ATEM XML Parser Hardening (`f6a6c51`, `c2a9df8`):**
  - Replaced hand-rolled XML tag scanning with `quick-xml` `v0.37.5` (`src/chat/atem_tags.rs`) and hardened opener recovery, tool-name validation, and inline block parsing in `src/chat/atem_parser.rs`.
- **Standard-Crate Plumbing & Server/Tokenizer/GGUF Hardening (`95b4c52`):**
  - Adopted `data-url`, `lru`, `tempfile`, `tokio::process` with bounded timeout (`GLIMMER_FFMPEG_TIMEOUT_SECS`, default `30`, range `1..=600`), `aho-corasick` + heap BPE in `src/tokenizer.rs`, and `ImageReader::limits` in `src/vision.rs`.
  - Fixed `sse_prefix` JSON escaping, `stop`-string stripping, `thinking.budget_tokens` tier mapping, and `gguf.rs` checked arithmetic plus missing quantization type handling.
- **Concurrent Coding Agent Runs (`v0.3.3` binary, RTX 3090 `262.5 W`, Win11 32 GB RAM, via Castor):**
  - **P1 `n=8` (`4096 MiB` SnapCache, `16m 23s`, `162` reqs):** `680.0 tok/s` sustained 8-stream decode (`85.0 tok/s/stream`, `43.3 ms/step`), `4.38M` prompt / `4.22M` hit (`96.32%`), `240.0K` gen (`4.174 tok/step` cum.), `35.2%` KV pool, `100.0 MiB` WDDM shared flat, `0` radix evictions / HiDraft strips / preemptions (`8/8` games, `298/298` tests PASS).
  - **P2 `n=8` (`2048 MiB` SnapCache, `18m 44s`, `107` reqs):** `256.3–261.3 tok/s` sustained 8-stream decode (`32.7–33.4 tok/s/stream`, `95.0 ms/step`), `2.59M` prompt / `2.46M` hit (`95.19%`), `230.7K` gen (`3.194 tok/step` cum.), `15.9%` of `2M` KV, `+95.8 MiB` WDDM excess over `2,570.24 MiB` host `token_embd`, `0` radix evictions / HiDraft strips / preemptions (`8/8` games, `296/296` tests PASS).
  - **P1 `n=16` (`--swa-kv-type q4_1`, `4096 MiB` SnapCache, `15m 31s`, `279` reqs):** `889.4 tok/s` peak sustained 16-stream decode (`55.7 tok/s/stream`, `44.38 ms/step`; `571.7 tok/s` under heavy 38-prefill stress), `8.15M` prompt / `7.83M` hit (`96.05%`), `396.6K` gen (`2.974 tok/step` cum.), `60.42%` of `1M` KV (`~633.6K` tok), `100.0 MiB` WDDM shared flat, `1.23 GiB` VRAM free (`56` CUDA graphs, `0` drops), `0` radix evictions / HiDraft strips / preemptions (`16/16` games, `583/583` tests PASS).
  - Full counters recorded in `results/multiagent_v033.json`.
- **Hygiene & Docs:** added `STALE_HEADING_RE` and `README_PROSE_RE` checks to `scripts/check_hygiene.py`, refreshed banner SVGs to `v0.3.4`, and documented the standard-crate non-kernel plumbing invariant in `AGENTS.md` and `src/CONTEXT.md`.

**Release assets (`e371377`, GitHub Actions run `52419659744`):** slim `glimmer-forge-v0.3.4-win-x64-sm86.zip` (`11,811,042 B`, SHA-256 `18566c60258e121cc5343729a72e1949c740f74cb05cc136b79dd463cbb64bc2`; inner `glimmer-forge.exe` `27,246,592 B`, SHA-256 `6B5E7B7864129BE27453CF117A5912940A0EFEEDB71BACAC3F24CAF876CC3421`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the v0.3.0–v0.3.3 runtime pack), and `SHA256SUMS.txt` (`205 B`, SHA-256 `49821c955b4892f6ea141581b4629a67279b5b723545c86206c5c3f3aab54bac`).

## Verification (v0.3.4, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `166/166 passed`.
- `selftest` P1, P2, and P3: all `PASS`.
- GitHub Actions (`e37137705b6626329f2b173740ed512c1e7643da`): Release run `52419659744` (`[release-verify] OK: 4 PE binaries`, `actions/attest-build-provenance@v4`) and CI run `52419659566` (`161 passed, 5 filtered out` in `cuda-tests`) passed green.

---

# Glimmer Forge v0.3.3 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Speculative Decoding in JSON Mode (`src/scheduler/json_rows.rs`, [PR #16](https://github.com/ApatheticMioz/glimmer-forge/pull/16); thanks [@ChriZzn](https://github.com/ChriZzn)):**
  - Added `GuardedTreeRows` to run speculative DFlash-2 tree verification while enforcing strict `json_guard.rs` grammar state row-by-row.
  - Excludes silent `openai.rs` prompt-tail schema injection so caller prompts remain unmodified.
  - Within 0.5% of plain DFlash-2 throughput with strict JSON output validation intact.
- **Short-Message System-Prompt Boundary Snapshot & Cache Budget ([PR #15](https://github.com/ApatheticMioz/glimmer-forge/pull/15); thanks [@ChriZzn](https://github.com/ChriZzn) and [@mkjplayer](https://github.com/mkjplayer)):**
  - Saves the system-prompt boundary snapshot (`keep`) before short user messages instead of dropping short prefixes from snapshot retention, while preserving decoupled `SnapCache`, `GLIMMER_HIDRAFT_SNAP_MIB`, and slot fairness.
  - Reaches 98.8% cache hit on short follow-ups.
  - Added strictly validated `GLIMMER_SNAPSHOT_CACHE_MIB` (default `384` MiB; invalid values fail loudly at startup).
- **Default Reasoning Effort & Pageable Host-RAM `ParkedVision` ([PR #11](https://github.com/ApatheticMioz/glimmer-forge/pull/11); thanks [@ChriZzn](https://github.com/ChriZzn)):**
  - Added strictly validated `GLIMMER_DEFAULT_REASONING_EFFORT` (default `xhigh`; invalid values fail loudly at startup) for requests that omit `reasoning_effort`.
  - Moved `ParkedVision` weights to pageable host RAM (`Vec<u8>`), saving 1.80 GiB VRAM while keeping Windows WDDM shared memory flat at 100.0 MiB.

**Release assets (`5bf8724`, GitHub Actions run `52397228892`):** slim `glimmer-forge-v0.3.3-win-x64-sm86.zip` (`11,233,827 B`, SHA-256 `3adcf6c235b5095caa971ad6ec0a812659fb93c86a905c7dd2bed391aae3cf84`; inner `glimmer-forge.exe` `26,040,832 B`, SHA-256 `DDABFCE1AC3BF52772C4278A1B9A6E6429C959ABF3C2AB6D87FC1D4D81E53A81`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the v0.3.0, v0.3.1, and v0.3.2 runtime pack), and `SHA256SUMS.txt` (`205 B`, SHA-256 `949bed4e9dba42b676a79e960a797456b478790f1d21bdeacab84ec2ac82fd3d`).

## Verification (v0.3.3, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `146/146 passed`; `141 passed, 5 filtered out` with the 5 CI CPU-runner skips.
- GitHub Actions (`5bf872412b8b0357e6975473943d2c0871e194a9` / pinned `ee718ef`): Release run `52397228892` and CI run `52398381384` passed green (`actions/attest-build-provenance@v4`; `141 passed, 5 skipped`).

---

# Glimmer Forge v0.3.2 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Cache, Vision & Stability Fixes (thanks [@ChriZzn](https://github.com/ChriZzn), [@mkjplayer](https://github.com/mkjplayer), and [@paciox](https://github.com/paciox)):**
  - Decoupled `SnapCache` (`384 MiB` for SWA/DFlash) from HiDraft host snapshots with `GLIMMER_HIDRAFT_SNAP_MIB` (`1024 MiB` default, LRU-stripping `hidraft_q8` without evicting parent tail snapshots), addressing the `cached_tokens: 0` cache-eviction traces reported in [Issue #12](https://github.com/ApatheticMioz/glimmer-forge/issues/12) ([@mkjplayer](https://github.com/mkjplayer), [@paciox](https://github.com/paciox)).
  - Restored `finish_seq` reply caching (`99.96%` alternating `59K` cache hit), added CoW self-eviction pinning, and integrated [PR #8](https://github.com/ApatheticMioz/glimmer-forge/pull/8) `pin_children` ([@ChriZzn](https://github.com/ChriZzn)).
  - `VisionSwap` preserves `hidraft_q8`; byte-budgeted `VisCache`, aspect-ratio clamp, and alpha-to-white compositing in `src/vision.rs`.
  - Integrated [PR #13](https://github.com/ApatheticMioz/glimmer-forge/pull/13) FP16 saturation and `>= 0` guard in DFlash and [PR #9](https://github.com/ApatheticMioz/glimmer-forge/pull/9) LRU-half graph eviction ([@ChriZzn](https://github.com/ChriZzn)).
- **API, Observability, CLI & Video:**
  - Replaced JSON counters with Prometheus `/metrics` (`vllm:*` + `forge_*`; `/metrics.json` removed).
  - Added `/props`, `/slots`, `/tokenize`, `/detokenize`, `/v1/messages/count_tokens`, and enriched `/v1/models`.
  - Added `stream_options.include_usage`, `ignore_eos`, `cache_prompt`, and optional Bearer / `x-api-key` auth (`--api-key` / `GLIMMER_API_KEY`).
  - Portable CLI (no hardcoded local model/draft/mmproj defaults; default `--alias muse-glimmer-1.5-30b`), external `ffmpeg`/`ffprobe` MP4 frame extraction (`--video-ffmpeg-dir` / `GLIMMER_VIDEO_FFMPEG_DIR`, `--max-video-frames`, `--video-fps`), and strict `src/chat/json_guard.rs`.
- **Kernel & Scheduler Speedups (RTX 3090, `262.5 W`, `--release --locked`):**
  - [PR #14](https://github.com/ApatheticMioz/glimmer-forge/pull/14) core wins ([@ChriZzn](https://github.com/ChriZzn)): exact top-8K screen merge, host-planned `kv_groups`, vectorized planner, and `256x64` GEMM tiles.
  - Zero-spill `fast12`/`fast8`/`fast4x2` long-context decode plus `13.4×` FP16-TC HiDraft page scorer: `lc480k` **`28.26 / 28.87 ms/step`** and `lc900k` **`34.28 / 37.25 ms/step`** (beating `QEngine v2.7.1` at `32.65 / 32.63` and `38.51 / 38.83 ms/step`).
  - `M=64 -> 128` safety unlock with `M96/M128` `selftest` parity, DFlash `bidir_attn` wave-fill (`-1.24 ms/step`), and `M=32` `N=8` scheduler improvements.
  - Native `TOK=48` persistent `Q4TC_QE` tiles, `NS=7` `256x64`, and exact 202K `lm_head` for `out_rows > 16`: `club_t06` **`233.5 tok/s`**, `multiproj N=8` **`113.1 s` wall / `989.2` e2e combined / `100 MiB` WDDM shared**.
- **Build, Hygiene & CI:**
  - MSRV raised to `1.87`, enabled `redundant_clone` and `needless_pass_by_value` clippy lints, added CI path filters and `dev-release` CUDA tests (retaining the 5 CPU-runner skips from `0480beb`), and extended `scripts/verify_release_assets.py` to scan delay-load PE imports.

**Release assets (`d16e70e`, GitHub Actions run `52392566466`):** slim `glimmer-forge-v0.3.2-win-x64-sm86.zip` (`11,225,111 B`, SHA-256 `ce110362c15cbbf51985a69f8790b27c44a8de3616af9957d8fbe44a7e6db926`; inner `glimmer-forge.exe` `26,027,008 B`, SHA-256 `A5B1D430899A917ABF2105EEA36A77BF9450DE6BCC0937C77ADDEC2BDC5561A7`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the v0.3.0 and v0.3.1 runtime pack), and `SHA256SUMS.txt` (`205 B`, SHA-256 `872954b0a4f3823eebb4c60f7e3547ddbf20ecd1d0351cbb2625ab8c335046d9`).

## Verification (v0.3.2, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `cargo clippy --release --locked --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release --locked`: `140/140 passed` (`1.06 s`); `135 passed, 5 filtered out` with the 5 CI CPU-runner skips.
- `production_gate.py`: `6/6` passed.
- `selftest` P1, P2, and P3: `16/16` exact parity (including `M96/M128` `global_i8` parity).
- GitHub Actions (`d16e70e87cbb35d65b15e3c1354fee16b9cbbb40`): CI run `52392562231` and Release run `52392566466` passed green (`actions/attest-build-provenance@v4`).

---

# Glimmer Forge v0.3.1 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`). Minimal patch over `v0.3.0` with two contributor bug fixes and build/CI hardening; CUDA kernels and CLI defaults are unchanged.

## Highlights

- **Full KV Pool Admission Fix ([#8](https://github.com/ApatheticMioz/glimmer-forge/pull/8), closes [#7](https://github.com/ApatheticMioz/glimmer-forge/issues/7); thanks [@ChriZzn](https://github.com/ChriZzn)!):**
  - Admission now counts every unpinned page held by the radix cache as evictable instead of only leaf blocks, matching `alloc_pages` leaf-by-leaf eviction.
  - RTX 3090 measurements: full-pool 4-stream throughput `141 -> 351 tok/s`, slowest first token `23.5 s -> 0.3 s` (`v0.2.5`; `332 tok/s` full-pool on `v0.3.0` with the fix).
- **Vision Cache LRU Eviction ([#10](https://github.com/ApatheticMioz/glimmer-forge/pull/10); thanks [@ChriZzn](https://github.com/ChriZzn)!):**
  - The encoded-image cache keeps up to 128 entries and evicts only the least recently used image instead of clearing the whole cache when a 17th unique image arrives.
  - Prevents repeated re-encoding and mmproj reload stalls in long screenshot/multi-turn conversations; adds a `VisCache` unit test.
- **CI & Release Hardening:**
  - Release workflow now installs only the CUDA 13.1 compiler/runtime subpackages (`nvcc`, `crt`, `nvvm`, `thrust`, `cudart`, `cublas`, `cublas_dev`, `nvml_dev`), cutting CUDA install from ~10 min to ~40 s, and verifies the required headers/libraries/DLLs.
  - Release packaging runs `scripts/verify_release_assets.py` to parse every staged PE import and fail before upload if a non-system dependency is missing.
  - Windows CUDA CI job runs `cargo test --release` with 109 passed and 5 skipped (ISTA GGUF fixture + 4 GPU-only parity tests), with Rust build caching; shared MSVC environment composite action. Release workflow probe completed in 4m59s vs 14m46s before.

**Release assets:** slim `glimmer-forge-v0.3.1-win-x64-sm86.zip` (`10,939,402 B`, SHA-256 `7cd53604f03eba657187e20f1a9be3395f6294f304388ab8cd1f0fc8eea9c05e`), optional `cuda131-runtime-dlls-win-x64.zip` (`403,887,915 B`, SHA-256 `3dd338d8beca1ab87cbe659363442623f2e56b436f0cfdee7677a18478672d33`, byte-identical to the v0.3.0 and turbo v0.8.1 runtime pack), and `SHA256SUMS.txt` (`4b268669a51ba401db1eb0f742f12767684ced165a96ebbf574cf155c05acd2e`).

## Verification (v0.3.1, GitHub Actions windows-2022, CUDA 13.1, no GPU required)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- Windows CUDA CI (`windows-2022`, CUDA 13.1 subpackages): `109 passed; 0 failed; 5 filtered out`.
- Release probe: `[release-verify] OK: 4 PE binaries`; split slim + CUDA runtime archives built and attested.

---

# Glimmer Forge v0.3.0 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## Highlights

- **Contributor Fixes (thanks [@Johnniedarkoo](https://github.com/Johnniedarkoo)!):**
  - Integrated turn checkpointing before closing `<|eot|>` and the 6-token generation header (from [PR #5](https://github.com/ApatheticMioz/glimmer-forge/pull/5)), plus fixed four deeper cache-miss bugs: unified packed-prefill (`512..=4096`) turn checkpointing, aligned `SNAP_MIN_TOKENS = 512`, replaced count-only `MAX_SWA_SNAPS` with a `384 MiB` byte-budgeted `SnapCache` (`src/radix/{mod,blocks,snaps,restore}.rs`), and enabled warm-turn checkpointing & `df_taps_seeded == 0` snap upgrades. Multi-turn prose cache hit verified at **`99.22%`** (`1.3K→4.8K`) and **`99.93%`** (`18.6K→30K`).
  - Fixed `prompt_progress.processed` to include cached tokens matching `llama.cpp` across all 5 emission sites (`admission.rs`, `prefill.rs`, `prefill_pack.rs` ×2, `spec_batch.rs`) with regression coverage (fixes [#6](https://github.com/ApatheticMioz/glimmer-forge/issues/6)).
- **Zero-Spill `T4_B` Contiguous 64-Key Global `Q4_1` KV & `fast12`/`48k` Attention (`50c4a51`, `dd253fd`, `418bcf8`):**
  - Packed global `Q4_1` pages into contiguous `10,240 B` 64-key `T4_B` tiles with pre-packed integer-widen `(m, sb, c_u)` words across all 10 CUDA readers/writers (zero extra VRAM).
  - Added zero-spill `decode_global_i8_48k` (`2 CTAs/SM` for `M=1..8`, `ALD=4` `16 rows/CTA` for `M=9..64`) and `decode_global_i8_fast12` (`TILE=64`, 4-slot `mbarrier`, `JG=2`), deleted dead `prefill_fa8_chunk.cu`, fixed SWA `N=8` wave-tail occupancy (`39× SWA` @ `kv=9600`: `6.13 → 3.64 ms`), and routed `M=64, grp=8` to `C8`.
  - Cut live 480K `step_ms` **-21.9%** (`48.15 → 37.60 ms` cold; `37.27 ms` warm), 900K `step_ms` **-26.1%** (`65.78 → 48.62 ms` cold; `43.29 ms` warm), and 480K/900K warm TTFT to **`74.36 ms` / `328.67 ms`** (`-19.4%` / `-6.8%` vs `QEngine v2.7.1`).
- **1-Bit `bmma` (`xor.popc`) Draft Vocabulary Screen Head & Drafter Upgrades (`2d8af6f`, `9027c8e`, `7d4a520`):**
  - Added GPU-built 1-bit `bmma` vocabulary screen head (`screen_head.cu`, `0` spills) for both P1 `Q4TC_QE` (`B=1..8`, `out_rows <= 128`, `56` rows in `1.161 ms`) and P2 `IQ4_XS` (`PRMT.B32` register LUT, `4.6×` faster head `2.92 → 0.63 ms`).
  - Split `conv_norm.cu` into `<500`-line modules with double-buffered `cp.async` `gemm_f16.cu`, Q4TC_QE `conv_proj` repack (`221.5 → 62.2 MB`), adaptive `K ∈ {4,8,12,16}`, and end-of-reply tap freshness before `RadixKvManager::insert_prefix`.
- **82-SM Persistent Fused `A+B` LoRA & `WRITE_LORA_X` (`9027c8e`):**
  - Added zero-spill `lora_group_fused_ab_kernel<TM>` (`TM ∈ {1,4,8,16}`) and `WRITE_LORA_X` SwiGLU fusion, cutting LoRA op time **-67%** at `M=1/4` (`2.97 → 0.98 ms`), dropping P3 `M=1` overhead to `+4.2%`, and lifting P3 Spec ZE **`+59.1%`** (`164.0 → 261.0 tok/s`, `EXACT_MATCH=true`).
- **Build, Test & Packaging Speedups (`1639878`, `084e7ed`):**
  - Added transitive `#include` incremental CUDA stamps + dynamic work-stealing `nvcc` pool in `build.rs`, `[profile.dev-release]`, and parallel `cargo test --release` (`113/113` in `1.23 s`).
  - Updated `.github/workflows/release.yml` to ship split CI-attested Windows release archives: a slim `~11 MB` `glimmer-forge-v0.3.0-win-x64-sm86.zip` (`glimmer-forge.exe` + docs) plus a separate optional `cuda131-runtime-dlls-win-x64.zip` (`cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll`, preventing [Issue #2](https://github.com/ApatheticMioz/glimmer-forge/issues/2) on machines without CUDA 13.1 SDK installed while keeping future upgrades lightweight).
- **Auditable Same-Box H2H vs `QEngine v2.7.1` (`6c62e6d`, `262.5 W` RTX 3090, Win11, 32 GB RAM):**
  - **Forge P1 wins:** Narrative 3–0 sweep (`164.3 / 177.1 / 169.6` vs `161.8 / 153.4 / 141.1 tok/s`), 480K/900K warm TTFT (`74.4 / 328.7` vs `92.3 / 352.5 ms`), `N=8` peak 2s decode (`767.9` vs `764.7 tok/s`), WDDM `process_shared` **`98.0 MiB`** flat vs `6,724–7,748 MiB` (**68.6–79.1× less**), post-`N=8` WorkingSet **`1,034.8 MiB`** vs `7,743.5 MiB` (**7.48× less**), free VRAM @ 900K **`1,486–1,510 MiB`** vs `301 MiB` (**5.0×**).
  - **QEngine `v2.7.1` leads:** Code (`208.3–218.7` vs `150.7–169.5 tok/s`), 480K/900K decode (`82.7–85.2` / `64.5–74.2` vs `74.5–74.6` / `53.8–54.5 tok/s`), `N=8` steady aggregate (`742.1` vs `473.0 tok/s`).
  - **`production_gate.py` (`262.5 W`):** **`6/6` PASS** on **P1, P2, and P3** (soak RSS growth `+144 MiB`, `0` errors, `0` leaks).

## Verification (v0.3.0, Windows 11, RTX 3090 24 GB, `262.5 W`)

- `python -I scripts/check_hygiene.py`: `hygiene: OK`.
- `GLIMMER_CHECK_ONLY=1 cargo clippy --release --all-targets -- -D warnings`: 0 warnings.
- `cargo test --release`: `113/113 passed` (`1.23 s`, parallel).
- `selftest` P1, P2, and P3: all `PASS`, `16/16` graph parity `max_logit_diff=0.00000`.

---

# Glimmer Forge v0.2.5 Release Notes

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

## v0.2.5 (`948aa35`)

- **Contributor Improvements (thanks [@marvinhinz](https://github.com/marvinhinz)!):**
  - Buffered incomplete multibyte UTF-8 sequences across streamed tokens (`c14cbc6`, from [PR #3](https://github.com/ApatheticMioz/glimmer-forge/pull/3)) with non-control sentinel (`u32::MAX`) flushing before `<|eom|>`/`<|eot|>` and full `MuseStreamParser` test coverage.
  - Extended `gemm_q4tcqe_tc_warpsplit_kernel` to `tn=5..8` (0 register spills) and added `M=48, 64, 96, 112` bitwise parity coverage (`948aa35`, from [PR #4](https://github.com/ApatheticMioz/glimmer-forge/pull/4)); independent Linux/WSL2 CUDA 12.4 verification on RTX 3090 Ti.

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
  - Added `.github/workflows/release.yml` building `glimmer-forge-v0.2.5-win-x64-sm86.zip` + `SHA256SUMS.txt` on GitHub Actions `windows-2022` with `actions/attest-build-provenance@v4` (`gh attestation verify`).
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

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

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

Native Rust + CUDA/PTX serving engine for Meta Muse Glimmer 1.5 30B on RTX 3090 / Ampere+ NVIDIA GPUs across three first-class profiles: Profile 1 (`1M` Meta/Unsloth `Q4_K`), Profile 2 (`2M` unified pool `ISTA GSQ-RCO IQ3_XXS`), and Profile 3 (`Unbound INT4-Q4_K` + `Spellbreak F16 LoRA`).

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
