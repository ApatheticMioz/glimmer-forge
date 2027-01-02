#!/usr/bin/env python3
"""Verify results/MANIFEST.json against downloaded GitHub release assets.

Usage:
    python -I scripts/verify_release_consistency.py \
        --zip glimmer-forge-v0.4.0-win-x64-sm86.zip \
        --runtime-zip cuda131-runtime-dlls-win-x64.zip \
        --sums SHA256SUMS.txt

Checks asset hashes/sizes, the inner executable hash/size, SHA256SUMS content,
manifest locked_binary fields, and the manifest release commit against the git
tag. Run after downloading a published release (or in a post-publish check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--runtime-zip", required=True, type=Path)
    ap.add_argument("--sums", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    root = args.root
    manifest = json.loads((root / "results/MANIFEST.json").read_text(encoding="utf-8"))
    locked = manifest.get("locked_binary", {})
    version = manifest.get("version")
    tag = f"v{version}"
    errors: list[str] = []

    def expect(label: str, actual, expected) -> None:
        if actual != expected:
            errors.append(f"{label}: {actual!r} != {expected!r}")

    zip_hash = sha256(args.zip)
    runtime_hash = sha256(args.runtime_zip)
    sums_hash = sha256(args.sums)
    expect("archive file name", args.zip.name, locked.get("archive"))
    expect("archive_sha256", zip_hash, str(locked.get("archive_sha256", "")).lower())
    expect("archive_bytes", args.zip.stat().st_size, locked.get("archive_bytes"))
    expect("runtime archive name", args.runtime_zip.name, locked.get("cuda_runtime_archive"))
    expect(
        "cuda_runtime_archive_sha256",
        runtime_hash,
        str(locked.get("cuda_runtime_archive_sha256", "")).lower(),
    )
    expect("cuda_runtime_archive_bytes", args.runtime_zip.stat().st_size, locked.get("cuda_runtime_archive_bytes"))
    expect("sha256sums_sha256", sums_hash, str(locked.get("sha256sums_sha256", "")).lower())
    expect("sha256sums_bytes", args.sums.stat().st_size, locked.get("sha256sums_bytes"))

    sums = {}
    for line in args.sums.read_text(encoding="ascii").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            errors.append(f"bad SHA256SUMS line: {line!r}")
            continue
        sums[parts[1]] = parts[0].lower()
    expect("SHA256SUMS zip entry", sums.get(args.zip.name), zip_hash)
    expect("SHA256SUMS runtime entry", sums.get(args.runtime_zip.name), runtime_hash)

    with zipfile.ZipFile(args.zip) as zf:
        names = zf.namelist()
        exe_names = [n for n in names if n.lower().endswith("glimmer-forge.exe")]
        if len(exe_names) != 1:
            errors.append(f"archive must contain one glimmer-forge.exe, got {exe_names}")
        else:
            data = zf.read(exe_names[0])
            expect("inner exe sha256", hashlib.sha256(data).hexdigest(), str(locked.get("sha256", "")).lower())
            expect("inner exe size", len(data), locked.get("size_bytes"))

    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", f"{tag}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            src = str(manifest.get("release_source_commit", "")).lstrip()
            tag_commit = proc.stdout.strip().lower()
            if not tag_commit.startswith(src.split()[0].lower() if src else ""):
                errors.append(
                    f"release_source_commit {src!r} does not match {tag} commit {tag_commit[:7]}"
                )
    except OSError:
        pass

    if errors:
        for err in errors:
            print(f"[release-consistency] FAIL: {err}", file=sys.stderr)
        return 1
    print(
        f"[release-consistency] OK: {args.zip.name} {zip_hash[:12]}..., "
        f"inner exe {locked.get('sha256', '')[:12]}..., runtime {runtime_hash[:12]}..."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
