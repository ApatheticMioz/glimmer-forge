# AGENTS.md - glimmer-forge

Single-binary Rust + CUDA (`sm_86` / `sm_89` / `sm_120`) inference engine for Meta Muse Glimmer 1.5 30B (see `README.md`).
Route by area and read the relevant contract file before editing.

| Area | Contract |
|---|---|
| Rust crate (`src/`) | `src/CONTEXT.md` |
| CUDA kernels (`cuda/`) | `cuda/CONTEXT.md` |
| Product / profiles / benchmarks | `README.md` |

## Codebase Rules

- **Zero silent fallbacks, zero dead code:** fail loudly with an explicit error; never fall back to a slow, CPU, or wrong-format path. Remove unused code rather than leaving dead paths behind.
- **Maintained crates for non-kernel plumbing:** use maintained upstream crates for all HTTP/SSE/protocol/utility plumbing (`axum`, `llguidance`, `quick-xml`, `data-url`, `lru`, `xxhash-rust`, `rusqlite`, `tempfile`, `aho-corasick`, `ImageReader::limits`); restrict hand-rolled code to CUDA kernels, paged KV/radix/`SnapCache`, and the speculative scheduler.
- **Property-based state-machine tests:** stateful subsystems (`radix`/`kvcore`, `scheduler`, `spec`) require randomized operation-sequence / `proptest` invariant tests checking cross-tier invariants, ref counts, page conservation, and eviction completeness after every step, rather than mock-heavy example tests or synthetic HTTP harnesses.
- **Real E2E validation:** validate end-to-end behavior against real OpenAI/Anthropic clients and `glimmer-forge selftest` on target hardware.
- **Modularity:** single concern per file; soft target ~500 lines, warn > 700 lines, hard fail > 1,000 lines unless explicitly waived with `WAIVE: <relpath> - <reason>` in `src/CONTEXT.md` or `cuda/CONTEXT.md`. Enforced by `python -I scripts/check_hygiene.py`.
- **Register spills:** measure `lmem` and real GPU throughput together. Prefer `lmem == 0`, but do not sacrifice verified ILP/throughput solely to zero minor spills (see `cuda/CONTEXT.md`).
- **Cross-state invariants:** when a change expands which states can own an entry in a tracked index or set (such as `disk_snaps`, `disk_persisted`, or `blocks`), audit every read, eviction, prune, and drop site of that collection together.
- **Check-only builds:** `build.rs` compiles `cuda/**/*.cu` in parallel; keep `GLIMMER_CHECK_ONLY=1` working without a CUDA toolkit and do not commit stray `*.log` files.

## Checks

```bash
python -I scripts/check_hygiene.py
GLIMMER_CHECK_ONLY=1 cargo clippy --all-targets -- -D warnings
cargo test --release
```

For CUDA, KV-cache, or scheduler changes, run `glimmer-forge selftest` and real OpenAI/Anthropic client validation on target hardware.
