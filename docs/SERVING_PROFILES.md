# Serving profiles

Profiles for `sm_86` GPUs. P1 is `UD-Q4_K_XL` or Meta-INT4 Q4_K, P2 is
`Ora 3.1bpw` (mixed-IQ; `ISTA GSQ-RCO IQ3_XXS` also loads), and P3 is the
`Unbound` + `Spellbreak` LoRA profile on a Q4_K base. Recipes use the
`--draft` DFlash-2 drafter and `--mmproj` unless a recipe states otherwise.
I recommend the `--profile` presets below: each preset fills the sizing
flags, and explicit flags always win over a preset.

## 1. VRAM and max context

Common settings for the table: `--max-batch 1024`, `--swa-kv-type q4_1`,
host-first `ParkedVision` with `--vision-mode auto`, and 8 slots unless a
note states otherwise.

| GPU | VRAM | P1 max `--max-ctx` | P2 max `--max-ctx` |
|---|---|---|---|
| RTX A4000 | 16 GiB | Does not fit with DFlash-2 (147K engine-only) | 772608 (772K) |
| RTX A4500 | 20 GiB | 848000 (848K) at 8 slots (~980K at 1 slot) | 1805056 (1.80M) |
| RTX 3090 / 3090 Ti / A5000 | 24 GiB | 1880448 (1.88M) | 2837376 (2.84M) |
| RTX A6000 / A40 | 48 GiB | 8.07M | 9.03M |

Notes:

- RTX A4000, P1: with DFlash-2 it does not fit. Engine-only
  `--no-draft --no-vision` fits up to `147K`. P2 `772608` (772K) fits with
  DFlash-2 and `ParkedVision`.
- RTX 3090 / 3090 Ti / A5000: P1 `1048576` (1M) is the standard
  multi-agent context and `1880448` (1.88M) is the dedicated-VRAM ceiling
  (~1.45M–1.5M on a Windows 11 desktop with ~1.2 GiB display overhead);
  P2 `2097152` (2M) is the standard context and `2837376` (2.84M) is the
  dedicated-VRAM ceiling.
- Table values use full card VRAM (`cudaMemGetInfo` total); subtract
  desktop/display usage at ~4,160 B/token (~258K tokens per GiB) when
  sharing the GPU with a GUI desktop.
- RTX A6000 / A40: P1 fits up to `8.07M`; with resident vision via
  `--vision-mode auto` it fits up to `7.2M+`. P2 fits up to `9.03M`.

With `--vision-mode auto`, vision loads resident only when at least
4,300 MiB of VRAM is free at startup; below that threshold it stays
host-first parked and copies to the GPU per image.

If startup reports a VRAM budget error, reduce `--max-ctx` first, then
`--max-slots`.

`--min-free-vram-mib` / `GLIMMER_MIN_FREE_VRAM_MIB` sets the minimum free
VRAM required after weights, KV, and scratch allocation (default `512 MiB`
on Windows, `256 MiB` on Linux; `0` disables the check; the flag overrides
the environment variable).

## 2. Serving recipes

### Recommended profiles (v0.4.2), 24 GiB

Preset form (same sizing as the explicit recipes below):

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --profile p1 serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b
```

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --profile p2 serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b
```

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --lora "<lora.gguf>:1.0" --profile p3 serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b
```

Explicit form:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 1048576 --max-slots 64 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 2097152 --max-slots 8 --swa-kv-type q4_1 --max-batch 2048 \
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 512 --alias muse-glimmer-1.5-30b
```

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --lora "<lora.gguf>:1.0" --max-ctx 1048576 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --draft-slots 8 --mixed-batch 192 --alias muse-glimmer-1.5-30b
```

### 24 GiB: RTX 3090 / A5000

P1, 1M, multi-agent:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 1048576 --max-slots 64 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --snapshot-cache-mib 4096 --alias muse-glimmer-1.5-30b
```

P1, 1.88M (1880448), max context:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 1880448 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b --vision-mode parked
```

At P1 `1.8M` (`1880448`), vision turns automatically use DFlash-swap when
free VRAM during vision encode falls below the parked-vision weight size
plus 256 MiB headroom, regardless of `--max-ctx`.

P2, 2M (standard):

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 2097152 --max-slots 8 --swa-kv-type q4_1 --max-batch 2048 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b
```

P2 maximum is `2837376` (2.84M).

P3, LoRA, 1M:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --lora "<lora.gguf>:1.0" \
  --max-ctx 1048576 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b
```

### 20 GiB: RTX A4500 (OpenCode multi-agent)

P1, 848K (848000) at 8 slots:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 848000 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --snapshot-cache-mib 2048 --alias muse-glimmer-1.5-30b --vision-mode parked
```

At P1 `848K`, vision turns automatically use DFlash-swap when free VRAM
during vision encode falls below the parked-vision weight size plus 256 MiB
headroom, regardless of `--max-ctx`. At 1 slot, P1 fits up to `~980K`.

Multi-slot on 20 GiB: `--max-slots 4 --draft-slots 4 --swa-kv-type q4_1`
uses about `17.6 GiB` (`18,019 MiB`) at 500K context (`+25.14 MiB` per
`q4_1` SWA slot and `+50.63 MiB` per DFlash slot; `--draft-slots 2` saves
`101 MiB` if desktop VRAM overhead is tight while sharing the two drafters
across all four slots).

P2, 1.80M (1805056):

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 1805056 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b --vision-mode parked
```

Opt-in host-RAM and disk KV tiers, when needed:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 524288 --max-slots 16 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b --kv-ram-mib 4096 --kv-cache-dir <dir> --kv-cache-disk-gib 32
```

### 16 GiB: RTX A4000

P2 (`Ora 3.1bpw`, also `IQ3_XXS`) with DFlash-2 and `ParkedVision`, up to 772K:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 772608 --max-slots 8 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b --vision-mode parked
```

P1 with DFlash-2 does not fit on 16 GiB. Engine-only
`--no-draft --no-vision` fits up to `147K`.

### 48 GiB: RTX A6000 / A40

Use resident vision and larger multi-slot pools:

```sh
./glimmer-forge.exe \
  --model <model.gguf> --draft <draft.gguf> --mmproj <mmproj.gguf> \
  --max-ctx 2097152 --max-slots 64 --swa-kv-type q4_1 --max-batch 1024 \
  serve --host 127.0.0.1 --port 18020 --alias muse-glimmer-1.5-30b --vision-mode auto
```

P1 maximum is `8.07M` (`7.2M+` with resident vision via
`--vision-mode auto`); P2 maximum is `9.03M`. Use `--vision-mode
resident` to keep vision on the GPU.

## 3. Snapshot cache and tiered KV

In v0.4.2 the RAM and disk KV tiers run on the canonical SQLite `kvcore`;
when `--kv-cache-dir` is unset, `open_in_memory` uses pure in-memory
`MemFileOps` with zero temp-file writes, and the `v0.4.2` verification pass
covers no-disk, tight-cap, overflow, corrupt-blob, and disk-persist cases.
The default `SnapCache` budget is 384 MiB of host RAM. Stripping the DFlash
K/V halves (~25.3 MiB each) from a snapshot leaves only the SWA part, so a
Q8_0 snapshot is about 42.7 MiB and a Q4_1 snapshot about 25.1 MiB. That
fits 8 Q8_0 snapshots (9 would exceed 384 MiB) or 15 Q4_1 snapshots, instead
of the 4 or 5 that unstripped snapshots would allow. Keep the default when
host RAM is limited or the working set is small. Raise `--snapshot-cache-mib` (`GLIMMER_SNAPSHOT_CACHE_MIB` env fallback) for
multi-agent serving with many distinct prefixes. Use `--kv-ram-mib` for a
host-RAM KV tier beyond VRAM, and `--kv-cache-dir` with
`--kv-cache-disk-gib` for a disk KV tier, checking `forge_kv_ram_*` and
`forge_kv_disk_*` in `/metrics` after enabling either.
Use `--diagnostics summary|trace --diagnostics-file <path>` for opt-in
sanitized JSONL diagnostics (off by default; offline export with
`glimmer-forge diagnostics export --sanitize`).
The disk tier also reports `forge_kv_disk_drops_by_reason_total{reason,kind}`,
`forge_kv_disk_free_bytes`, and `forge_kv_disk_reserve_bytes` in `/metrics`.
Set `serve --kv-cache-disk-min-free-gib` to defend a minimum free volume
space (GiB) on the disk tier; when unset, the reserve defaults to 1/16 of
the volume, clamped to 8-32 GiB, and `GLIMMER_KV_DISK_MIN_FREE_MIB` is the
MiB env fallback when the flag is unset.

| Opt-in | Use when |
|---|---|
| `--snapshot-cache-mib` / `GLIMMER_SNAPSHOT_CACHE_MIB` | Multi-agent use with many distinct prefixes and spare host RAM. |
| `--diagnostics` / `--diagnostics-file` | Opt-in JSONL request/restore/disk-prune diagnostics (off by default). |
| `--kv-ram-mib` | KV working set exceeds VRAM and host RAM is available. |
| `--kv-cache-dir` with `--kv-cache-disk-gib` | A disk-backed KV tier is needed beyond the host-RAM tier. |
| `--kv-cache-disk-min-free-gib` | A fixed free-space reserve (GiB) should be defended on the disk tier volume. |
| `--min-free-vram-mib` / `GLIMMER_MIN_FREE_VRAM_MIB` | Startup should require a minimum free VRAM headroom after weights, KV, and scratch allocation. |
