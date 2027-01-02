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
  `scheduler/admission.rs`, `RawTurnCache` in
  `chat/raw_turn_cache.rs`, and the encode cache in `tokenizer.rs`),
  `xxhash-rust` (`xxh3`: sampled-GGUF layout fingerprints in
  `radix/tier.rs`, `xxh3_128` chained page/tail/snapshot keys in
  `radix/kvcore/keys.rs`), `rusqlite` (bundled SQLite WAL metadata for
  `radix/kvcore/db.rs`),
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
  diagnostics (clean schema v2 only: older schemas are omitted/rejected by
  export, never shimmed; `--diagnostics off|summary|trace`) with
  `DiagnosticsSink` (`RING_CAPACITY = 128`, `CHANNEL_CAPACITY = 4096`),
  `RequestSummaryRecord`/`RestoreAnomalyRecord` (exact restore trace fields:
  `restore_first_unmatched_page_idx`, `restore_first_unmatched_token_pos`,
  `restore_deepest_matching_page_idx`, `restore_structural_stop_reason`,
  `restore_deepest_usable_page_idx`, `restore_deepest_usable_tokens`,
  `restore_eviction_id`), `CudaErrorRecord`/`CudaTraceEntry` (fatal CUDA-error
  bundle plus bounded launch/operation ring, written immediately via
  `record_cuda_error`/`flush_blocking`), `sanitize` (strict allowlist
  sanitizer, `CUDA_*` enum/label checks, and run-local opaque `AliasTable`),
  `writer` (`BoundedWriter` bounded async rotated JSONL writer), `export`
  (`glimmer-forge diagnostics export --sanitize`), and `tests`.
- `cuda.rs` CUDA error wrapper: `cuda_check` and the C++ `q4tc_check_cuda`/
  `attn_check_cuda` hooks call `glimmer_cuda_fatal_hook`/`report_fatal_cuda`
  to emit the structured fatal bundle to stderr and diagnostics before
  abort/return. Opt-in bounded launch trace ring (`CUDA_TRACE_RING_CAP = 64`)
  is enabled by `GLIMMER_CUDA_TRACE=1` or `--diagnostics trace`; disabled hot
  path does no allocation. `configure_runtime` stores sanitized runtime
  config and `/props` exposes GPU/driver/CUDA/build/trace info.
- `radix/` (via `src/radix/mod.rs` re-exports: `InFlightPrefix`,
  `RadixKvManager`, `RestoreOutcome`, `RestoreReport`, `SNAP_MIN_TOKENS`,
  `SNAP_SYSTEM_MIN_TOKENS` (`= 128`, the lower minimum for
  `SnapTier::System` checkpoints), `SnapTier`, `resolve_snap_budget_bytes`,
  `DiskKvTier`): `kvcore` is the single cache authority: `machine`
  (`CacheStateMachine` owns tree, snapshots, paged SWA/Draft/State tail
  blocks, pins/leases, graves, the byte ledger and the SQLite connection),
  `db` (rusqlite bundled WAL + `synchronous=FULL` metadata DB: durable rows,
  totals, eviction index, bounded graves, `snap_tail_deps`), `files`
  (temp->fsync->rename content-addressed blobs, CRC32 verify, orphan/temp
  sweep), `keys` (128-bit chained page/tail/snap namespace keys), `tree`
  (component-aware radix tree, leaf-LRU per component, Full cascade),
  `components` (Full/Swa/Draft/State model, window/Draft rules, sparse state
  checkpoint policy), `publish` (reserve/publish/complete, capacity plan,
  atomic DB+file publish, snapshot admission with durable closure),
  `retention` (dependency-closed eviction planning, lineage snapshot bound
  `max_snaps_per_lineage`, bounded snapshots per lineage), `tail` (reachable
  window tail blocks only; no whole-ring SWA blob), `leases` (restore leases
  pin snapshot + full closure across tiers; atomic corruption invalidation),
  `restore` (lease-validated deepest-first restore with exact attribution
  `never_cached`/`evicted_cap`/`evicted_low_space`/`corrupt`/`in_flight`/
  `invalid_closure`, no retry ladder or negative cache), `recovery` (startup:
  reset Writing rows, validate files/chains/tail deps/snapshot closure,
  delete-wins, sweep temps/orphans, reconcile totals, cap eviction, ready only
  after success), `metrics` (all telemetry derived from records/ledger,
  `check_invariants`), `adapter` (`CoreFacade` seam); `blocks` is the thin
  engine GPU-binding adapter (`RadixKvManager`: active refs, GPU slots,
  spill ring/stream, `insert_prefix*`/`put_snap_with_tails`/tail blocks,
  budget overrides), `restore` (GPU page binding, SWA/DFlash/State tail block
  H2D/D2H and legacy `RestoreReport` mapping), `tier` (namespace config,
  layout fingerprint, live `/metrics` telemetry shim over `CoreMetrics`), and
  `disk_fingerprint` (model-file layout sample hashing).
- `spec.rs`: `SpecGovernor::new(is_mixed)` pauses at `1.4` tokens/step for
  Q4TC and `1.75` for MixedIq.
- `cuda.rs` owns CUDA runtime/stream handling; `engine/` (`GlimmerEngine`)
  owns model execution; `scheduler/` owns request scheduling; `server/` owns
  the HTTP surface; `iq/` owns MixedIq packing/tables/reference dequant.

## Invariants

- **Single KV authority:** `radix::kvcore::CacheStateMachine` is the only
  authority for pages/snapshots/tail blocks, the byte ledger, pins/leases,
  graves and durable disk state; no parallel mirror maps/sets exist in
  `RadixKvManager` or elsewhere. Durable state is SQLite metadata plus
  content-addressed blobs (publish temp->fsync->rename, DB transaction, then
  best-effort unlink); startup recovery runs before the scheduler signals
  ready.
- **Snapshot closure and bounded retention:** a snapshot is durable only when
  its full ancestor page chain and every `tail_deps` tail block are durable;
  eviction is dependency-closed (never breaks a retained snapshot), leaf-LRU
  per component with Full cascade, and per-lineage snapshot count/byte bounds
  hold under cap pressure. SWA/DFlash/State state is paged reachable tail
  blocks, never a whole-ring snapshot blob; restore validates a lease over
  the complete closure before GPU allocation and reports exact attribution.
- **Custom code boundary:** restrict hand-rolled code to CUDA kernels,
  paged KV/radix/`SnapCache`, and the speculative scheduler; use maintained
  upstream crates for all HTTP/SSE/protocol/utility plumbing (Axum, grammars,
  XML, SQLite, hashing, data URLs, LRU caches, tempfiles, subprocess timeouts,
  multi-pattern matching, image limits).
- **Property-based state-machine testing:** stateful subsystems
  (`radix`/`kvcore`, `scheduler`, `spec`) require `proptest` / randomized
  operation-sequence tests checking `check_invariants()`, cross-tier state,
  ref counts, page conservation, and eviction completeness after every step,
  rather than mock-heavy example tests or synthetic HTTP harnesses. End-to-end
  validation runs against real OpenAI/Anthropic clients and
  `glimmer-forge selftest` on target hardware.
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

Run `glimmer-forge selftest` and real OpenAI/Anthropic client validation on
target hardware for CUDA, KV-cache, or scheduler changes.

## KV core / diagnostics / CUDA trace contracts (2027-01)

- `radix/kvcore` snapshot admission/attach/recovery persist a canonical
  `snap_closure_manifest` keyed by snapshot hash: exact expected tail keys and
  metadata (kind, anchor, range, token_end). Recovery/admission/restore fail
  closed on incomplete, extra, duplicate, re-keyed or cross-field-tampered
  closures (`invalid_closure` / reject), and pickup a dead closure instead of
  restoring `ok`.
- Adapter snapshots are anchored on full 128-token pages (partial trailing
  pages never anchor reusable checkpoints), carry anchor-distinct lineages so
  root-sharing prompts do not evict each other under the per-lineage bound,
  and retention keeps deepest+recent checkpoints. Cap-full planning evicts
  eligible retained snapshots one at a time (cold/old/extras first) while
  preserving a lone active closure, so new writes do not wedge.
- Restore diagnostics (`RestoreReport`, `RequestSummaryRecord`,
  `RestoreAnomalyRecord` schema v2, export allowlist/sanitizer) include
  ack-reconcile time/count, destination free/requested pages, bulk-reserve
  success/time/pages, lazy allocation count/time, eviction-selection
  time/count, pages freed/spilled, D2H/backpressure time, peak pending
  jobs/bytes (sampled via `pending_jobs_snapshot`, including reserved Writing
  rows), and first-failed-page idx + planned/current tier + eviction ID.
- Optional CUDA trace (`GLIMMER_CUDA_TRACE=1` / diagnostics trace) records a
  `launch` entry at every production kernel/FFI launch call site (engine,
  dflash draft/graph/hidraft, vision) plus checked ops, so a sticky CUDA 700
  names the prior unchecked kernel in `CudaErrorRecord.launch_ring`. Default
  overhead is one atomic flag check; ring allocation stays zero when off.

- T=0 cold-prefill residual (8.6K, not claimed fixed): CPU tracing finds no
  KV-cache/tail dependence in a truly cold prefill (`sample_with_guard` at
  `temperature<=1e-5` takes `dist[0].0` deterministically; tail blocks are
  only read on snapshot restore). Suspects needing live A/B evidence are GPU
  run-to-run reduction/scheduling nondeterminism in persistent/split kernels
  or DFlash speculative path logit row selection, plus any accidental warm
  prefix reuse. Reproduce with repeated identical `temperature=0` requests
  (draft on/off, fresh cache dir) capturing the first differing token and
  logprob; do not claim bit-exact until confirmed on target hardware.
