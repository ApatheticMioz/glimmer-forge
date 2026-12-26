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
- **Calibrated modularity:** single concern per file; soft target ~500 lines,
  warn > 700 lines, hard fail > 1,000 lines unless explicitly waived with
  `WAIVE: <relpath> — <reason>` in `src/CONTEXT.md` or `cuda/CONTEXT.md`.
  Enforced by `python -I scripts/check_hygiene.py` (stdlib Python 3.12).
- **Register spills:** measure `lmem` and real RTX 3090 throughput together.
  Prefer `lmem == 0`, but never sacrifice verified ILP/throughput just to
  zero small spills (see `cuda/CONTEXT.md`).
- `cargo clippy --release --all-targets -- -D warnings` must stay clean.
- **Build/swap:** while a live server holds a Windows file lock on
  `target/release/glimmer-forge.exe`, build/test with
  `--target-dir target/staging`. Once verified and the server is stopped,
  swap cleanly into `target/release/glimmer-forge.exe` and remove
  `target/staging` so no duplicate build bloat sits on disk.
- **Git:** make clean, atomic local commits after verified milestones —
  `cargo clippy`, `cargo test`, `python -I scripts/check_hygiene.py`, and
  GPU `selftest` when kernels/runtime change. Never `git push`, force-push,
  or rewrite published history without explicit user approval.
- `build.rs` compiles every `cuda/**/*.cu` (recursive, sorted) in parallel;
  `GLIMMER_CHECK_ONLY=1` must keep working without a CUDA toolkit.
- No stray `*.log` files (`*.log` is gitignored; delete strays, do not commit).
