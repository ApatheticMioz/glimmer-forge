# Live verification checklist (KV core rewrite: L1/L2/#33/#31/#6)

Run on the GPU host against a fresh build (CPU-only workspace gate first):

1. CPU gates: `python -I scripts/check_hygiene.py`, `GLIMMER_CHECK_ONLY=1 cargo
   check --all-targets --locked` (0 warnings), release build, all
   radix/diagnostics/scheduler/server + `attack_tests4` + live_fixes tests.
2. Start P1 (`--kv-cache-dir kv_p1 --kv-cache-disk-gib 1 --snapshot-cache-mib
   2048 --draft ...`) and P2 (2M / 8 slots) on fresh cache dirs; verify
   `/v1/models`, `/props` (CUDA runtime, vision=false), `/metrics`.
3. **L1 warm shared prefix:** send a 5-8K prompt twice -> second response
   `cached_tokens` must be the full-page-aligned token count (~prompt length,
   never 128-only). Send A/B sharing a long prefix and A again -> A reuses the
   deep checkpoint (>= shared full-page boundary), not only 128. Send a
   partial-length 530-token prompt twice -> second caches >= 512. Kill/restart
   server, replay same prompt -> disk restore `tier=disk` with the same large
   `cached_tokens` and `restore_ms` bounded. Ensure `forge_swa_snaps_count`
   retains the deep/recent checkpoints, not just a shallow root.
4. **L2 cap-full:** fill the 1 GiB tier with unique tenants until near cap
   (use `live4/p1_capfill2.py` or equivalent). Continue new tenants: no
   permanent `cap_full` drop wall; `forge_kv_disk_evictions_by_reason_total{
   reason="cap_full",kind="snap"}` rises, old snapshots evacuate, new requests
   still cache/restore; `forge_kv_disk_drops_by_reason_total{reason="cap_full",
   kind="snap"}` only for genuinely oversize/infeasible closure; bytes stay
   <= cap and never frozen; restart recovers without orphans/errors. Replay
   recent tenant -> cache hit; replay oldest -> clean `evicted_cap`
   attribution with eviction_id (not silent `ok`).
5. **#33 diagnostics:** run with `--diagnostics trace --diagnostics-file <path>`
   and one warm disk restore; parse JSONL schema v2 (export round-trip) and confirm plausible
   `restore_bulk_reserve_ok`, `restore_destination_pages_requested`,
   `restore_free_pages_before/after`, `restore_scan_ms/snap_resolve_ms/alloc_ms/
   disk_ms/h2d_ms`, `restore_ack_reconcile_*` (already-GPU resident pre-filter count/time),
   `restore_lazy_alloc_*`, `restore_evict_select_*`, `restore_pages_freed/spilled`,
   `restore_bytes_spilled`, `restore_d2h_ms`, `restore_backpressure_ms` (disk spill write time).
   The v0.4 SQLite kvcore publishes disk writes synchronously (no producer/consumer
   queue), so `restore_peak_pending_jobs/bytes`, `restore_pages_pending_disk/deferred/dead`
   and `restore_ram_ms` are expected to be 0 in live runs; only the CPU fault-injected
   reservation test exercises nonzero pending. Force a first-page miss; confirm
   `restore_first_failed_page_idx/planned_tier/current_tier/eviction_id`
   correlate with drop ring/grave.
6. **#31 CUDA trace:** start with `--diagnostics trace` /
   `GLIMMER_CUDA_TRACE=1`, generate normal prefill/decode+draft traffic, confirm
   `/props` reports trace enabled and launch ring (if a real 700 can be induced
   safely, fatal schema v2 record names the prior unchecked kernel at a
   previously un-instrumented site: w8a8/glu/q8-kv-pair/dflash/vision). Default
   off mode has zero ring allocation and no trace overhead.
7. **#6 T=0 cold determinism:** run
   `python -I scripts/brutal/check_t0_determinism.py --base-url ... --tokens
   8600 --runs 3 --out t0.json` on fresh cache; repeat with `--no-draft`
   server and cache-disabled/fresh dir. Record bit-exact of token ids+logprobs;
   if non-exact, capture first diff and server flags (this is tracked residual,
   not claimed fixed).
8. Confirm zero leftover processes/ports, GPU idle baseline, power cap 262.5 W
   untouched, and no edits outside this worktree.
