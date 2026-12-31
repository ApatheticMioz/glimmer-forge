# AGENTS.md — glimmer-forge

Single-binary Rust + `sm_86` CUDA inference engine (see `README.md`).
Route by area; do not re-derive contracts from history — read the linked file first.

| Area | Contract |
|---|---|
| Rust crate (`src/`) | `src/CONTEXT.md` |
| CUDA kernels (`cuda/`) | `cuda/CONTEXT.md` |
| Product / profiles / benchmarks | `README.md` |

## Engineering rules

- **Zero silent fallbacks, zero dead code/bloat.** Fail loudly with an explicit
  error; never fall back to a slow, CPU, or wrong-format path. No unused code.
- **Standard crates for non-kernel plumbing:** hand-rolled code belongs to
  CUDA kernels, paged KV/radix/`SnapCache`, and the speculative scheduler; use
  maintained crates (`llguidance`, `quick-xml`, `data-url`, `lru`, `xxhash-rust`,
  `tempfile`, `aho-corasick`, `ImageReader::limits`) for everything else.
- **Calibrated modularity:** single concern per file; soft target ~500 lines,
  warn > 700 lines, hard fail > 1,000 lines unless explicitly waived with
  `WAIVE: <relpath> — <reason>` in `src/CONTEXT.md` or `cuda/CONTEXT.md`.
  Enforced by `python -I scripts/check_hygiene.py` (stdlib Python 3.12).
- **Register spills:** measure `lmem` and real RTX 3090 throughput together.
  Prefer `lmem == 0`, but never sacrifice verified ILP/throughput just to
  zero small spills (see `cuda/CONTEXT.md`).
- **Build/swap:** while a live server holds a Windows file lock on
  `target/release/glimmer-forge.exe`, build/test with
  `--target-dir target/staging`. Keep `target/staging` warm across iterations;
  once verified and the server is stopped, swap cleanly into
  `target/release/glimmer-forge.exe`.
- **Verification (Tier 0–3, stop on fail):**
  - Tier 0 (<5s): `python -I scripts/check_hygiene.py`; `GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings`.
  - Tier 1 (incremental): `cargo test --profile dev-release --target-dir target\staging <module_filter>` (Rust) or `cargo build --profile dev-release --target-dir target\staging` (CUDA).
  - Tier 2 (GPU smoke, ~1–2 min): single-profile `selftest`/repro when GPU is free and behavior changed.
  - Tier 3 (release gate only): `cargo clippy --release --locked --all-targets -- -D warnings`, `cargo test --release --locked`, full GPU `selftest`, and public docs read-back.
- **Git & PRs:** make clean, atomic commits after verified changes. Never
  force-push or rewrite published history. Never fold-and-close a shipped
  contributor PR: harden on the contributor's PR branch when maintainer edits
  are on and merge the PR directly into `main` (or `merge -s ours` if already
  folded) so GitHub marks the PR Merged and preserves true `Author:` credit,
  alongside `Co-authored-by:` and `CONTRIBUTORS.md` / `RELEASE_NOTES.md` entries.
- **Cross-state invariant audit:** when a change expands which states can own
  an entry in a tracked index or set (for example `disk_snaps`,
  `disk_persisted`, or `blocks`), audit every read, eviction, prune, and drop
  site of that collection in the same pass, and test affected CLI/flag modes
  (including `check_hygiene.py --allow-pending` and `doc_recipe_tests`).
- **Contributors table:** every qualifying contributor stays listed (entry bar = merged PR, `Co-authored-by:`, or verified report that shipped a fix; 1 row max per person, GitHub handle only, `<= 180` chars/row, full history in `CONTRIBUTORS.md`, per-release credits in `RELEASE_NOTES.md` & git trailers); once the `README.md` table grows past ~12 rows, wrap it in a `<details><summary>Contributors (N)</summary>` collapsible block instead of dropping anyone; enforced by `check_hygiene.py`.
- `build.rs` compiles `cuda/**/*.cu` in parallel; keep `GLIMMER_CHECK_ONLY=1` working without CUDA and delete stray `*.log` files.

## Release & Public-Facing Check
Before opening a release PR or tagging, read back `README.md`, `RELEASE_NOTES.md`, `results/MANIFEST.json`, and changed `.github/workflows/*.yml`. A release requires all 6 surfaces to match:
1. Version files (`Cargo.toml`, `Cargo.lock`, `results/MANIFEST.json`).
2. `README.md` + `RELEASE_NOTES.md`: valid links, verified units, plain prose, zero dev noise.
3. Prebuilt zip uploaded to the GitHub Release; 4. tag + `main` pushed; 5. repo description updated; 6. CI green.
