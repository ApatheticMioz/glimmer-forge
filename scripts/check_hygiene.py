#!/usr/bin/env python3
"""Hygiene gate: file-size calibration, stray log detection, public docs.

Stdlib only; run with `python -I` (isolated mode). Checks tracked and
untracked (non-ignored) source files for the calibrated line-count rule
(soft ~500, warn
> 700, hard fail > 1000 unless waived via a `WAIVE: <relpath> — <reason>`
line in src/CONTEXT.md or cuda/CONTEXT.md), fails on any stray *.log file
outside .git/ and target/, and checks public docs: every relative markdown
link in README.md, RELEASE_NOTES.md, AGENTS.md, src/CONTEXT.md, and
cuda/CONTEXT.md must resolve to an existing file, and README.md /
RELEASE_NOTES.md must contain no orphan table dividers, no internal dev
paths/noise, and no negative-multiplier syntax. Exits 0 on pass/warn,
1 on violations, 2 on usage/git errors.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
WARN_LINES = 700
HARD_LINES = 1000
RUST_EXTS = {".rs"}
CUDA_EXTS = {".cu", ".cuh"}
CONTEXT_FILES = ("src/CONTEXT.md", "cuda/CONTEXT.md")
WAIVE_RE = re.compile(r"^.*WAIVE:\s*(\S+)\s*—\s*(\S.*)$")
PUBLIC_DOCS = (
    "README.md",
    "RELEASE_NOTES.md",
    "AGENTS.md",
    "src/CONTEXT.md",
    "cuda/CONTEXT.md",
)
# Noise / orphan / negative-multiplier checks apply only to the two
# public-facing docs; internal docs (AGENTS.md, CONTEXT files) legitimately
# reference dev-workflow paths such as target/staging.
PUBLIC_NOISE_DOCS = ("README.md", "RELEASE_NOTES.md")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")
TABLE_DIVIDER_RE = re.compile(r"^\|?(?:\s*:?-{3,}:?\s*\|)+$")
NEGATIVE_MULTIPLIER_RE = re.compile(r"-\d+(?:\.\d+)?\s*[x×]")
FORBIDDEN_NOISE = ("target/staging", r"D:\LLM", r"C:\Users")


def _git_ls_files(args: list[str]) -> list[str] | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", *args],
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        print(f"error: failed to run git: {exc}", file=sys.stderr)
        return None
    if proc.returncode != 0:
        print(
            f"error: `git ls-files {' '.join(args)}` failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', 'replace').strip()}",
            file=sys.stderr,
        )
        return None
    raw = proc.stdout.decode("utf-8", "surrogateescape")
    return [p for p in raw.split("\0") if p]


def scanned_files() -> list[str] | None:
    """Tracked plus untracked (non-ignored) paths, or None on git failure.

    Untracked files are included so newly split modules are validated
    immediately, before `git add`. Ignored paths (e.g. `target/`, `*.log`)
    are excluded via `--exclude-standard`; paths deleted from the worktree
    (e.g. a file replaced by a directory split) are excluded via `--deleted`.
    """
    tracked = _git_ls_files([])
    if tracked is None:
        return None
    untracked = _git_ls_files(["--others", "--exclude-standard"])
    if untracked is None:
        return None
    deleted = _git_ls_files(["--deleted"])
    if deleted is None:
        return None
    return sorted((set(tracked) | set(untracked)) - set(deleted))


def load_waives() -> set[str]:
    """Collect waived relpaths (posix-normalized) from the CONTEXT files."""
    waives: set[str] = set()
    for rel in CONTEXT_FILES:
        path = ROOT / rel
        if not path.is_file():
            print(f"warning: missing {rel}; no waives loaded from it", file=sys.stderr)
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = WAIVE_RE.match(line)
            if match:
                waives.add(match.group(1).replace("\\", "/").removeprefix("./"))
    return waives


def stray_logs() -> list[str]:
    """Find *.log files anywhere except .git/ and target/ (build artifacts)."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in {".git", "target"})
        for name in sorted(filenames):
            if name.lower().endswith(".log"):
                found.append(
                    Path(dirpath, name).relative_to(ROOT).as_posix()
                )
    return sorted(found)


def _is_external_or_anchor(target: str) -> bool:
    lowered = target.lower()
    return (
        lowered.startswith("http://")
        or lowered.startswith("https://")
        or lowered.startswith("mailto:")
        or target.startswith("#")
    )


def check_public_docs() -> bool:
    """Check relative markdown links and public-doc hygiene. Returns failed."""
    failed = False
    for rel in PUBLIC_DOCS:
        path = ROOT / rel
        if not path.is_file():
            print(f"FAIL: missing public doc: {rel}", file=sys.stderr)
            failed = True
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        doc_failed = False
        for match in LINK_RE.finditer(text):
            raw = match.group(1).strip()
            if raw.startswith("<") and raw.endswith(">"):
                raw = raw[1:-1]
            if not raw or _is_external_or_anchor(raw):
                continue
            # Strip any fragment; a bare anchor was handled above.
            target = unquote(raw.split("#", 1)[0])
            if not target:
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                print(
                    f"FAIL: {rel}: broken relative link: {raw} "
                    f"(resolves to {resolved})",
                    file=sys.stderr,
                )
                doc_failed = True
        if rel in PUBLIC_NOISE_DOCS:
            for lineno, line in enumerate(lines, start=1):
                if (
                    0 < lineno - 1 < len(lines)
                    and lines[lineno - 2].strip() == ""
                    and TABLE_DIVIDER_RE.match(line.strip())
                ):
                    print(
                        f"FAIL: {rel}:{lineno}: orphan table divider "
                        f"preceded by a blank line: {line.strip()}",
                        file=sys.stderr,
                    )
                    doc_failed = True
            for needle in FORBIDDEN_NOISE:
                if needle in text:
                    print(
                        f"FAIL: {rel}: internal dev noise: {needle!r}",
                        file=sys.stderr,
                    )
                    doc_failed = True
            for match in NEGATIVE_MULTIPLIER_RE.finditer(text):
                print(
                    f"FAIL: {rel}: negative-multiplier syntax: "
                    f"{match.group(0)!r}",
                    file=sys.stderr,
                )
                doc_failed = True
        if doc_failed:
            failed = True
        else:
            print(f"OK: {rel}: public-doc checks clean")
    return failed


def count_lines(path: Path) -> int:
    data = path.read_bytes()
    if not data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rust-only", action="store_true", help="check only .rs files")
    group.add_argument("--cuda-only", action="store_true", help="check only .cu/.cuh files")
    args = parser.parse_args(argv)

    if args.rust_only:
        exts = RUST_EXTS
    elif args.cuda_only:
        exts = CUDA_EXTS
    else:
        exts = RUST_EXTS | CUDA_EXTS

    files = scanned_files()
    if files is None:
        return 2
    waives = load_waives()

    failed = False
    for rel in files:
        path = Path(rel)
        if path.suffix.lower() not in exts:
            continue
        full = ROOT / rel
        if not full.is_file():
            print(f"ERROR: scanned file missing on disk: {rel}", file=sys.stderr)
            failed = True
            continue
        lines = count_lines(full)
        posix = rel.replace("\\", "/")
        if lines > HARD_LINES and posix in waives:
            print(f"WAIVED: {posix}: {lines} lines")
        elif lines > HARD_LINES:
            print(f"FAIL: {posix}: {lines} lines (> {HARD_LINES}, unwaived)", file=sys.stderr)
            failed = True
        elif lines > WARN_LINES:
            print(f"WARN: {posix}: {lines} lines (> {WARN_LINES})")
        else:
            print(f"OK: {posix}: {lines} lines")

    logs = stray_logs()
    for log in logs:
        print(f"FAIL: stray log file: {log}", file=sys.stderr)
    if logs:
        failed = True

    if check_public_docs():
        failed = True

    if failed:
        print("hygiene: FAILED", file=sys.stderr)
        return 1
    print("hygiene: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
