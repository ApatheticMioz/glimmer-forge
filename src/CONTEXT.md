# src/CONTEXT.md — Rust crate contract

Present-state contract for `src/` only. See `AGENTS.md` for global rules and
`cuda/CONTEXT.md` for the CUDA boundary. Product truth: `README.md`.

## Shape

- Single binary crate: `src/main.rs` (thin entry point: `Cli`/`Cmd` clap
  structs, `parse_lora_scaled`, and `main()` subcommand dispatch) declares
  every top-level module (`main.rs`: `answer_reserve`, `chat`, `cli`, `config`,
  `cuda`, `diagnostics`, `dflash`, `engine`, `ffi`, `gguf`, `iq`, `planner`,
  `radix`, `scheduler`, `selftest`, `server`, `spec`, `spec_grow`, `tokenizer`,
  `video` (with `video_tests` as a child test module declared via `#[path]` in
  `video.rs`), `vision`, `weights`).
  Submodules live under `src/iq/`, `src/radix/`, `src/scheduler/`, `src/dflash/`,
  `src/diagnostics/`, `src/weights/`, `src/cli/`, `src/selftest/`, `src/chat/`,
  `src/server/`, `src/engine/`, and `src/ffi/`.
- `chat/` (via `src/chat/mod.rs` re-exports, so `crate::chat::*` is
  unchanged): `control` (control IDs, channel segmentation), `template`
  (ATEM rendering; `render_tools::record_assistant_tool_ids` is called as
  the render loop visits each assistant message, so tool-id scoping is
  causal and a later turn reusing an earlier `tool_call_id` for a
  different tool cannot rewrite earlier tool outputs), `render_tools`
  (tool-block rendering), `raw_turn_cache`,
  `schema`, `atem_tags` (`quick-xml` tag parsing), `atem_parser`,
  `atem_grammar` (opt-in `llguidance` Lark grammar via `GLIMMER_ATEM_GRAMMAR=1`),
  `stream` (emits only reasoning/content deltas and suppresses ATEM tool blocks;
  the server emits complete tool calls at turn end from the full token parse),
  `json_guard` (`llguidance`/`toktrie` structured output enforcement:
  cached `mask()` allowed-token mask, checked `try_advance_token`, and
  `rollback` for speculative-tree traversal; `JSON_WHITESPACE` bounds
  inter-token whitespace to 64 chars as the default `x-guidance`, and a
  user-supplied `x-guidance` overrides it),
  plus `tests*` test suites. `atem_tags::parse_invoke_header` enforces the
  declared tool-name set in both the normal and malformed-opener paths after
  `normalize_duplicated_tool_name`; when tools are declared, undeclared or
  malformed names are dropped instead of emitted. Crate-backed plumbing across `src/`:
  `llguidance`/`toktrie` (JSON Schema & Lark grammars), `quick-xml` (ATEM XML),
  `data-url` (image/video data URIs), `lru` (CUDA-graph caches in
  `engine/graph.rs` and `dflash/draft.rs`, `VisCache` in
  `scheduler/admission.rs`, `radix/ram_tier.rs`, `RawTurnCache` in
  `chat/raw_turn_cache.rs`, and the encode cache in `tokenizer.rs`),
  `xxhash-rust` (`xxh3`: disk record checksums and sampled-GGUF layout
  fingerprints in `radix/disk_tier.rs`, `xxh3_128` checksums in
  `radix/ram_tier.rs`),
  `tempfile` + `tokio::process` (timeout-bounded `ffmpeg` extraction),
  `aho-corasick` + heap BPE (`tokenizer.rs`), and `ImageReader::limits`
  (`vision.rs`).
- `server/` (via `src/server/mod.rs`): `types` (DTOs, strict validation,
  typed errors), `validation` (shared strict OpenAI/Anthropic sampling,
  stop-sequence, token-limit, and system-prompt validation), `openai`,
  `anthropic`, `stream` (SSE adapters), `health`
  (Prometheus `/metrics`, `/health`, `/v1/models`), `discovery` (`/props`,
  `/slots`, `/tokenize`, `/detokenize`, `/v1/messages/count_tokens`),
  `telemetry` (lock-free `PromHistogram`, `PromTelemetry`, `SlotSnapshot`;
  phase histograms observe only phases the scheduler actually reached, so
  cancelled/errored requests never fabricate zeroed queue/prefill/decode/TTFT
  samples),
  plus `tests`; the router, `auth_middleware`, `run_http_server_with_options`,
  `ServerOptions`, and `AppState` live in `mod.rs`. `openai` validates
  `response_format` strictly (`json_object` and Draft 2020-12 `json_schema`
  via `llguidance`), returning 400 for invalid/unsupported values and 503
  when the grammar engine is unavailable.
- `ffi/` (via `src/ffi/mod.rs` re-exports, so `crate::ffi::*` is unchanged)
  is the sole Rust/CUDA bridge: `extern "C"` declarations whose `TokenMeta`
  layout (`ffi/mod.rs:15-16`) is compile-time asserted to 32 bytes and must
  stay byte-identical to `struct TokenMeta` in `cuda/glimmer_common.cuh`.
  Do not change one side without the other. Submodules: `kernels`, `gemm`,
  `attn`, `iq`, `dflash`, `vision`.
- `vision.rs`: host-first `ParkedVision` (`load_host_first`) kept in
  pageable host RAM and uploaded per image; `--vision-mode
  auto|parked|resident` selects auto, parked, or resident placement.
- `answer_reserve.rs`: thinking answer-reserve policy and forced-close
  planning shared by `server/`, `cli/serve.rs`, and `scheduler/admission.rs`.
  `ReservePolicy` is `Auto` or `Fixed(N)` (no sentinel); `parse_thinking_answer_reserve`
  parses `auto`/`0`/integer and CLI validation rejects bad values before model
  load. Auto reserves `min(max(512, cap/4), cap/2)` only for `cap >=
  AUTO_RESERVE_MIN_CAP` (256; below that the reserve leaves at most `cap/2`
  reasoning tokens, entirely inside the 64-token forced-close burst window, so
  short requests keep normal speculative decode) and disables deterministically
  below 256 or when that reserve + injected close header + 1 reasoning token
  does not fit;
  `Fixed(N)` is honored exactly and rejected (HTTP 400, code
  `invalid_thinking_answer_reserve`, param `max_tokens`) when infeasible. The
  injected close is `<|eom|><|start|>assistant to=user<|message|>`; its leading
  `<|eom|>` is emitted to parsers/SSE but excluded from `completion_tokens`
  (existing control-token convention), while the remaining header tokens count
  in `completion_tokens` and not `reasoning_tokens`/content. `plan_reasoning_budget`
  validates required Muse control IDs exist, are special, and encode/decode the
  canonical close in order (clean 500 `thinking_answer_reserve_unavailable` on
  tokenizer/model mismatch, no panic). `effective_plan_for_request` re-plans
  against `min(max_tokens, max_ctx - prompt_len)` at admission; fixed budgets
  that no longer fit fail with an `exceeds max_ctx` error mapped to 400, never
  silently truncate. Scheduler forced-close state is per-sequence, routes only
  that sequence to plain decode within `SPEC_MAX_BURST` of its limit (derived
  from `SINGLE_SUFFIX_MAX_DRAFT`/`SPEC_BATCH_MAX_M`), enforces the boundary
  defensively inside spec emission, and ignores stop strings inside the forced
  header via `stop_floor`. A forced close that completes with zero sampled
  answer/tool-call tokens (`forced_answer_tokens == 0`) reports `length`
  (`max_tokens` on `/v1/messages`) instead of a silent empty `stop`.
- `engine/` (via `src/engine/mod.rs`, which holds `GlimmerEngine`,
  `ModelBackend`, the `KV_*`/`MAX_TOPK` constants, constructors, and
  `launch_*` helpers; `resolve_min_free_vram_mib` resolves
  `--min-free-vram-mib` / `GLIMMER_MIN_FREE_VRAM_MIB` with a platform
  default of `512 MiB` on Windows / `256 MiB` elsewhere, `0` disabling the
  check and the flag overriding the environment): `kv_pool`, `kv_groups` (host-built variable-group
  shared-KV plan), `scratch`, `forward_q4tc` (+ `q4tc_layers` per-layer loop),
  `forward_iq`, `lm_head` (chunked `lm_head` tail reusing
  `scratch.max_logit_rows` scratch, `output.weight` `lm_head` LoRA application
  (`#24`) reusing `lora.x_buf` from the fused QE `output_norm` write or
  normalizing standalone on the non-QE path, plus `masked_topk_row` full-vocab
  fallback over `logits_raw` under a `json_guard` mask when no top-64
  candidate is allowed),
  `graph` (forward entry points, CUDA graph capture/replay, and the shared
  `plan_cache_room` cap policy used by the target decode and DFlash draft
  caches: shrink under VRAM pressure, recover with hysteresis, INFO-level
  cap/capture/drop logs, and `forge_*graph_cache_*` Prometheus counters/gauges),
  `bench_ops`, `bench_layers` (per-layer launch helpers for the
  all-52-layer profiler), `bench_roofline` (all-52-layer per-op profiler + RTX
  3090 roofline accounting).
- `scheduler/` (via `src/scheduler/mod.rs`, which holds `spawn_scheduler`
  and the main loop): `state` (request/event/metrics types, `ActiveSeq`,
  scheduler handle; `next_req_id` is seeded by `initial_req_id()` from the
  wall clock and process id, floor `1_000_000`, so `call_<req_id>_<idx>`
  ids do not collide with legacy low ids after a restart), `admission` (`prepare_request`, queue admission with
  Radix prefix matching, retirement/cleanup), `prefill` (chunked and
  short-prompt batched prefill), `prefill_pack` (multi-sequence 16-aligned
  packed prefill for `128..=4096`-token prompts), `draft_pool` (fair value-aware dynamic
  draft-slot reclaim/aging/grant), `spec_single`, `spec_batch`, `spec_kblk`
  (draft block-length selection for batched verify waves), `spec_mixed`
  (mixed-step decode dispatch and HiDraft pending flush), `decode_plain`,
  `json_rows` (JSON-mode candidate filtering for single rows and draft trees so
  JSON requests speculate cleanly without silent prompt-tail schema injection,
  with full-vocab fallback when no top-64 candidate is allowed; each fallback
  increments `forge_json_guard_fallbacks_total` and logs at INFO), and
  `logprobs` (pre-mask full-vocab `row_lse` logprobs; `LogitRow.emitted_logit`
  carries the exact logit for a fallback token outside the top-`k` row).
- `dflash/` (via `src/dflash/mod.rs`, which holds `DFlash2Drafter` and the
  `DF_*`/`HD_*` constants): `weights` (GGUF loading, tensor validation,
  weight packing), `draft` (tap injection and `draft_block*`; its graph cache
  uses the same `plan_cache_room` policy and Prometheus metrics as
  `engine/graph.rs`), `graph`
  (CUDA graph capture/replay enqueue), and `hidraft` (HiDraft page
  scoring/staging).
- `weights/` (via `src/weights/mod.rs`, which holds `TargetWeights`,
  `LayerWeights`, `WeightMat`, `Q4TcMatrix`, `Q4TcQeMatrix`, `GROUP`,
  `num_slabs`): `q4tc` (Q4_K/Q4TC tensor loading & packing), `qe_repack`
  (`Q4TC_QE` repacking), `q4k_qe` (zero-growth `Q4kQeMatrix` non-uniform
  Q4_K-QE packer via `pack_q4k_qe_host` / `pack_q4k_qe_stacked`, with xs32
  sub-block scales for the DFlash drafter; the legacy `StdQ4K` drafter
  fallback is removed), `projection` (`ResidualProjection`: unit
  `direction.<layer>` vectors projected out of each layer's output by the
  fused QE post-FFN norm, dose in [0, 1], enabled via
  `GlimmerEngine::set_projection`), and `lora` (`LoraSpec`, `LoraSlice`, `LoraGroup`,
  `LayerLora`, `TargetLora` loading & validation; slices sharing an input
  are stacked at load into one `a_stacked` per group, `glimmer_lora_init()`
  runs eagerly in `TargetLora::load`; `alpha == 0.0` falls back to `rank`
  with a warning so `eff_scale == user_scale`, and `output.weight` maps to
  `TargetLora::lm_head` (`#24`)).
- `iq/` (via `src/iq/mod.rs`, which holds `BlockKind`, `MixedMatrix`,
  `MixedLayerWeights`, `MixedIqWeights`): `loader` (GGUF tensor loading,
  `MixedIqWeights::load`, validation), `pack`, `tables`, `dequant_ref`
  (cohesive CPU reference dequant, kept as one module), and `tests`.
- `cli/` (via `src/cli/mod.rs`, which holds `format_chat` and
  `run_spec_generate`): `generate` (`run_generate`), `spec_bench`
  (`run_spec_bench`), `long_ctx` (`run_long_ctx_bench`), `vision`
  (`run_vision_test`), `serve` (`run_serve`), `ui/` (directory module:
  `mod.rs` capability detection, Win32/Unix dynamic terminal width clamped
  `68..=104`, and compact TTY logging via `CompactFormat`; `card.rs` Option B
  ember Ready Card with dedicated unclipped `vision` row and adaptive stacked
  VRAM bar sized for `8-192+ GiB`; `progress.rs` TTY-gated live startup `%`
  progress bar with `STARTUP_ACTIVE` scoping and single-line per-request
  completion summaries via `record_diag_request_summary`, with pure-ASCII /
  `NO_COLOR` / `RUST_LOG` / piped fallback), plus `tests.rs` and `qe_tests.rs`
  parity suites and `doc_recipe_tests.rs` (clap parsing of all `README.md` and `docs/SERVING_PROFILES.md` CLI snippets). The `Bench` subcommand is a one-line `run_fast_roi_bench`
  dispatch in `main.rs`.
- `selftest/` (via `src/selftest/mod.rs`, which holds `run_selftest` and the
  shared helpers): `gemm_q4tc` (Q4TC/Q4TC_QE GEMM parity, sections 1A-1D),
  `gemm_iq` (MixedIq GEMM/fused activation parity, 1E-1F), `lora`
  (activation->matmul parity 2-3 and LoRA epilogue kernels, 4),
  `projection` (fused and standalone residual projection vs an FP16-exact
  CPU reference, isolated `SEED_PROJECTION` stream), and
  `attn_logprobs`.
- `diagnostics/` (via `src/diagnostics/mod.rs`): off-by-default structured JSONL
  diagnostics (schema v1, `--diagnostics off|summary|trace`) with
  `DiagnosticsSink` (`RING_CAPACITY = 128`, `CHANNEL_CAPACITY = 4096`),
  `sanitize` (strict allowlist sanitizer and run-local opaque `AliasTable`),
  `writer` (`BoundedWriter` bounded async rotated JSONL writer), `export`
  (`glimmer-forge diagnostics export --sanitize`), and `tests`.
- `radix/` (via `src/radix/mod.rs` re-exports: `hash_span`, `InFlightPrefix`,
  `RadixKvManager`, `SNAP_MIN_TOKENS`, `SNAP_SYSTEM_MIN_TOKENS` (`= 128`,
  the lower minimum for `SnapTier::System` checkpoints), `SnapTier`,
  `resolve_snap_budget_bytes`): `blocks`
  (refcounted 128-token global Q4_1 pages and 16-token sub-page radix blocks,
  with `PendingDisk` commit-after-write state while a tracked disk write is in
  flight, leaf-only `evict_one_leaf` LRU selection and leaf-only
  `prune_spilled_block` that never cascade-delete durable RAM/Disk descendants
  (a parent with structural children is kept until they are gone), startup
  chain validation that requires full-page ancestors while
  allowing a valid aligned sub-page leaf (`RADIX_SUB_ALIGN..=KV_GLOBAL_PAGE`,
  including sub-page root `block_idx == 0` and tail leaves) and synchronously
  prunes only orphans/cycles/orphan snaps, never valid partial records, so
  initial metrics are post-prune, plus `blocks_tests`),
  `snaps` (decoupled byte-budgeted LRU `SnapCache`: `SNAP_BUDGET_BYTES` /
  `GLIMMER_SNAPSHOT_CACHE_MIB` for SWA+DFlash separate from
  `GLIMMER_HIDRAFT_SNAP_MIB` HiDraft LRU-strip; `SnapCache` evictions spill SWA-only payloads to `disk_tier` when enabled, `SNAP_MIN_TOKENS = 512`, `keep`
  priority for turn checkpoints and system-prompt boundaries with fairness),
  `ram_tier` (byte-budgeted host-RAM tier: `lru` caches for KV pages and
  snaps, `xxh3_128` checksums; disabled at budget 0),
  `disk_tier` (disk tier for KV pages and SWA-only snaps, never DFlash
  K/V: header-authenticated format v2 (`KV_DISK_FORMAT_VERSION = 2`, header
  `hash` covered by the `xxh3_128` checksum over the header prefix plus the
  payload; files with a different header version are purged on scan, with no
  v1 shim), deficit-bounded leaf-first reserve eviction defending
  `serve --kv-cache-disk-min-free-gib` / `GLIMMER_KV_DISK_MIN_FREE_MIB` with
  a default reserve of 1/16 of the volume clamped to 8-32 GiB and
  shared-volume unwinnable-deficit preservation with 60 s throttled `WARN`,
  `PendingDisk` promotion to `Disk` only on writer commit ack, dropped
  hashes reconciled out of `disk_persisted`/`disk_snaps` via
  `reconcile_disk_drops`, with `disk_dropped()` counting drops, plus
  `disk_tier_tests`),
  `disk_index` / `disk_index_format` (persistent disk-KV namespace index:
  versioned, checksummed, fingerprint-scoped snapshot written atomically plus
  a checksummed append-only journal for add/remove/touch mutations, compacted
  when it exceeds `JOURNAL_COMPACT_BYTES` or `JOURNAL_COMPACT_RECORDS` (the
  byte threshold is reachable before the record threshold); warm starts load
  snapshot + journal and reconcile only by canonical lowercase record names,
  trusting indexed entries only when stored size and file mtime match and
  re-probing only changed files; corruption, truncation, or
  version/fingerprint mismatch falls back to the single-read header scan;
  truncated/invalid v2 records are skipped as invalid without blocking
  readiness, while any per-entry stat/open/read/purge error (or read_dir
  failure) makes the scan non-authoritative: valid entries are still returned
  in memory but the snapshot is never overwritten and the journal is never
  reset; missing files are dropped from the index; legacy/short files are
  purged only on successful unlink; journal write/compaction/header-reset
  failures are counted, logged as errors, and left recoverable rather than
  silently stopping future journaling; `namespace_lock` holds an OS exclusive
  lock on `.kv_index.lock` for the namespace lifetime so a second open
  (including another process) fails clearly; plus `disk_index_tests` /
  `disk_index_warm_tests`), and
  `restore` (`find_best_match`, CoW restore, `insert_prefix*`, DFlash
  upgrade, true snap-independent `structural_prefix_len`, restore-time
  `RamKvTier` pinning via `pin_page` / `unpin_page` with pins released on
  every exit path, and bounded checkpoint retry on `spilled_page_missing`
  (`MAX_RESTORE_RETRIES = 8`), plus `restore_tests`), and `tests`
  (end-to-end radix regression: interleaved SnapCache disk-spill, structural
  prefix diag, corrupt-snap fallback, `evict_one_leaf` cleanup, and restart
  recovery).
- `spec.rs`: `SpecGovernor::new(is_mixed)` pauses at `1.4` tokens/step for
  Q4TC and `1.75` for MixedIq.
- `cuda.rs` owns CUDA runtime/stream handling; `engine/` (`GlimmerEngine`)
  owns model execution; `scheduler/` owns request scheduling; `server/` owns
  the HTTP surface; `iq/` owns MixedIq packing/tables/reference dequant.

## Invariants

- **Radix eviction/prune is leaf-only:** `evict_one_leaf` and `prune_spilled_block` remove only a true leaf (no structural children in any tier, including RAM/Disk) and never cascade-delete durable descendants; forward/drop failures keep non-leaf parents. Startup chain validation remains the only orphan cleanup.
- **Cross-state index consistency:** any change that expands which block states can own an entry in `disk_snaps` or `disk_persisted` must audit every read, eviction, prune, and drop site (`evict_one_leaf`, `prune_spilled_block`, `reconcile_disk_drops`) in the same pass.
- **Custom code boundary:** hand-rolled code belongs strictly to CUDA kernels,
  paged KV/radix/`SnapCache`, and the speculative scheduler; non-kernel
  plumbing (grammars, XML, data URLs, LRU caches, tempfiles, subprocess
  timeouts, multi-pattern matching, image limits) uses standard Rust crates.
- Zero silent fallbacks: incompatible drafters, projectors, LoRA scales, or
  invalid `logprobs` requests fail loudly (see `README.md` strict contract).
  No silent CPU fallback or wrong-format acceptance.
- No dead code / bloat. `cargo clippy --release --all-targets -- -D warnings`
  is a gate.
- Comments cannot rot: never hardcode derived byte sizes, capacities, or counts
  in prose comments without backing them with a named `const` and a compile-time
  or unit-test assertion; point to the defining symbol instead.
- Single canonical flag/route/metric name per concept — no unrequested aliases
  or silent compat fallbacks.
- `GLIMMER_CHECK_ONLY=1` must type-check without a CUDA toolkit; real builds
  go through `build.rs` (parallel `nvcc`, see `cuda/CONTEXT.md`).

## Modularity

Single concern per file; soft target ~500 lines, warn > 700, hard fail > 1,000.
No WAIVEs: every `.rs` file is within the hard limit. Enforced by
`python -I scripts/check_hygiene.py`.

## Verification

```bash
python -I scripts/check_hygiene.py --rust-only
GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings
cargo test --release
```
