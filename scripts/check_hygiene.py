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
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
WARN_LINES = 700
HARD_LINES = 1000
AGENTS_MAX_LINES = 70
RUST_EXTS = {".rs"}
CUDA_EXTS = {".cu", ".cuh"}
CONTEXT_FILES = ("src/CONTEXT.md", "cuda/CONTEXT.md")
WAIVE_RE = re.compile(r"^.*WAIVE:\s*(\S+)\s*—\s*(\S.*)$")
PUBLIC_DOCS = (
    "README.md",
    "RELEASE_NOTES.md",
    "docs/SERVING_PROFILES.md",
    "AGENTS.md",
    "src/CONTEXT.md",
    "cuda/CONTEXT.md",
)
# Noise / orphan / negative-multiplier checks apply only to the two
# public-facing docs; internal docs (AGENTS.md, CONTEXT files) legitimately
# reference dev-workflow paths such as target/staging.
PUBLIC_NOISE_DOCS = ("README.md", "RELEASE_NOTES.md")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")
HTML_LINK_RE = re.compile(r"""(?:href|src|srcset)=["']([^"']+)["']""", re.I)
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
UNLINKED_GH_REF_RE = re.compile(r"\b(?:Issue|PR)\s+#\d+\b")
BARE_ISSUE_RE = re.compile(r"(?<![A-Za-z0-9_&#])#\d+\b")
BARE_USER_RE = re.compile(r"(?<![A-Za-z0-9_.])@[A-Za-z][A-Za-z0-9-]*\b")
HEX_COLOR_RE = re.compile(r"(?<![A-Za-z0-9_])#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\b")
GH_REF_DOCS = ("README.md", "CONTRIBUTORS.md", "RELEASE_NOTES.md")
SPACED_SPECIAL_TOK_RE = re.compile(r"<\s+\\?\|(?:eot|eom)\\?\|>")
CI_ATTESTED_SPAM_RE = re.compile(r"ci-{1,2}attested", re.IGNORECASE)
RELEASE_HISTORY_MAX_ROWS = 3
RELEASE_HISTORY_MAX_ROW_CHARS = 320
CONTRIBUTORS_MAX_ROW_CHARS = 180
TABLE_DIVIDER_RE = re.compile(r"^\|?(?:\s*:?-{3,}:?\s*\|)+$")
NEGATIVE_MULTIPLIER_RE = re.compile(r"-\d+(?:\.\d+)?\s*[x×]")
FORBIDDEN_NOISE = ("target/staging", r"D:\LLM", r"C:\Users")
CARGO_VERSION_RE = re.compile(r'(?m)^version\s*=\s*"([^"]+)"\s*$')
STALE_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+Current\s+v(\d+\.\d+\.\d+)\b")
README_PROSE_RE = re.compile(
    r"\b(?:real-world|delve|seamless(?:ly)?|robust|comprehensive|streamlin(?:e|ed|ing)|"
    r"leverag(?:e|ed|ing)|cutting-edge|game-chang(?:er|ing)|next-gen(?:eration)?|"
    r"effortless(?:ly)?|revolutionar(?:y|ize)|empower(?:s|ed|ing)?|supercharg(?:e|ed|ing)|"
    r"groundbreaking|blazing(?:ly)?|battle-tested|rock-solid|world-class|production-grade)\b",
    re.IGNORECASE,
)
CUDA_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_*/.-])([A-Za-z0-9_./-]+\.(?:cu|cuh))(?![A-Za-z0-9_])"
)
MANIFEST_PLACEHOLDERS = ("pending-", "published-in-SHA256SUMS")
HISTORICAL_METRICS_WORDS = ("removed", "replaced", "deprecated", "no longer")
BANNER_SVGS = ("docs/assets/banner-dark.svg", "docs/assets/banner-light.svg")
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
EM_DASH = "\u2014"
STALE_RELEASE_PATTERNS = (
    re.compile(r"\blocal prep\b", re.I),
    re.compile(r"\bdid not tag\b", re.I),
    re.compile(r"\bnot tagged yet\b", re.I),
    re.compile(r"\bmust be replaced\b", re.I),
    re.compile(r"\bpre-tag\b", re.I),
    re.compile(r"\blast pinned v\d", re.I),
    re.compile(r"\bno v\d+\.\d+\.\d+ (?:release )?build\b", re.I),
)
LEADING_COMMIT_RE = re.compile(r"^\s*([0-9a-fA-F]{7,40})\b")


def _stale_release_hits(text: str) -> list[str]:
    hits: list[str] = []
    for pat in STALE_RELEASE_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
    return hits


def _git_tag_commit(tag: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", f"{tag}^{{commit}}"],
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().lower() or None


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


def _is_external(target: str) -> bool:
    lowered = target.lower()
    return (
        lowered.startswith("http://")
        or lowered.startswith("https://")
        or lowered.startswith("mailto:")
    )


def _github_heading_slug(heading_text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", heading_text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    slug = re.sub(r"[^\w\s-]", "", text.lower()).strip()
    return re.sub(r"\s+", "-", slug)


def _doc_heading_slugs(path: Path, cache: dict[Path, set[str]]) -> set[str]:
    key = path.resolve()
    if key in cache:
        return cache[key]
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    if key.is_file():
        in_fence = False
        for line in key.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = MD_HEADING_RE.match(line)
            if not m:
                continue
            base = _github_heading_slug(m.group(2))
            if not base:
                continue
            n = counts.get(base, 0)
            counts[base] = n + 1
            slugs.add(base if n == 0 else f"{base}-{n}")
    cache[key] = slugs
    return slugs


def check_public_docs() -> bool:
    """Check relative markdown/HTML links, #anchors, and public-doc hygiene."""
    failed = False
    slug_cache: dict[Path, set[str]] = {}
    for rel in PUBLIC_DOCS:
        path = ROOT / rel
        if not path.is_file():
            print(f"FAIL: missing public doc: {rel}", file=sys.stderr)
            failed = True
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        doc_failed = False
        in_fence = False
        for lineno, line in enumerate(lines, start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            raw_targets = [m.group(1).strip() for m in LINK_RE.finditer(line)]
            raw_targets.extend(m.group(1).strip() for m in HTML_LINK_RE.finditer(line))
            for raw in raw_targets:
                if raw.startswith("<") and raw.endswith(">"):
                    raw = raw[1:-1]
                if not raw or _is_external(raw):
                    continue
                target_path, _, frag = raw.partition("#")
                frag = unquote(frag).strip().lower()
                if not target_path:
                    if frag and frag not in _doc_heading_slugs(path, slug_cache):
                        print(
                            f"FAIL: {rel}:{lineno}: broken heading anchor #{frag}",
                            file=sys.stderr,
                        )
                        doc_failed = True
                    continue
                resolved = (path.parent / unquote(target_path)).resolve()
                if not resolved.exists():
                    print(
                        f"FAIL: {rel}:{lineno}: broken relative link: {raw} "
                        f"(resolves to {resolved})",
                        file=sys.stderr,
                    )
                    doc_failed = True
                elif frag and resolved.suffix.lower() == ".md":
                    if frag not in _doc_heading_slugs(resolved, slug_cache):
                        print(
                            f"FAIL: {rel}:{lineno}: broken heading anchor in {raw}",
                            file=sys.stderr,
                        )
                        doc_failed = True
            for m in SPACED_SPECIAL_TOK_RE.finditer(line):
                print(
                    f"FAIL: {rel}:{lineno}: spaced special token {m.group(0)!r}",
                    file=sys.stderr,
                )
                doc_failed = True
        in_fence = False
        exp_cols: int | None = None
        for lineno, line in enumerate(lines, start=1):
            s = line.strip()
            if s.startswith("```"):
                in_fence = not in_fence
                exp_cols = None
                continue
            if in_fence:
                continue
            if s.startswith("|") and s.endswith("|"):
                cols = len(re.findall(r"(?<!\\)\|", s)) - 1
                if exp_cols is None:
                    exp_cols = cols
                elif cols != exp_cols:
                    print(
                        f"FAIL: {rel}:{lineno}: GFM table column count {cols} != {exp_cols} "
                        f"(escape literal pipes inside cells as \\|)",
                        file=sys.stderr,
                    )
                    doc_failed = True
            else:
                exp_cols = None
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


def _walk_json_strings(value: object, prefix: str = "$") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(value, str):
        out.append((prefix, value))
    elif isinstance(value, dict):
        for k, v in value.items():
            out.extend(_walk_json_strings(v, f"{prefix}.{k}"))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.extend(_walk_json_strings(v, f"{prefix}[{i}]"))
    return out


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and HEX64_RE.match(value) is not None


def _strip_for_gh_ref_scan(line: str) -> str:
    """Strip fences, code spans, markdown links, HTML tags, URLs, and hex colors."""
    stripped = line.lstrip()
    if stripped.startswith("#"):
        line = re.sub(r"^\s*#+\s*", lambda m: " " * len(m.group(0)), line)
    out = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)
    out = re.sub(
        r"\[!\[[^\]]*\]\([^)]*(?:\([^)]*\)[^)]*)*\)\]\([^)]*\)",
        lambda m: " " * len(m.group(0)),
        out,
    )
    out = re.sub(r"\[[^\]]*\]\([^)]*\)", lambda m: " " * len(m.group(0)), out)
    out = re.sub(r"<[^>]+>", lambda m: " " * len(m.group(0)), out)
    out = re.sub(r"https?://\S+", lambda m: " " * len(m.group(0)), out)
    out = HEX_COLOR_RE.sub(lambda m: " " * len(m.group(0)), out)
    return out


def find_unlinked_gh_refs(text: str, rel: str) -> list[str]:
    """Return error strings for bare unlinked `#N` or `@username` references."""
    errors: list[str] = []
    in_fence = False
    fence_ch = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ch = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_ch = ch
            elif stripped.startswith(fence_ch):
                in_fence = False
            continue
        if in_fence:
            continue
        cleaned = _strip_for_gh_ref_scan(line)
        for m in BARE_ISSUE_RE.finditer(cleaned):
            errors.append(
                f"{rel}:{lineno}: bare unlinked issue/PR reference {m.group(0)!r} "
                "(GitHub does not autolink #N in public docs; link it explicitly)"
            )
        for m in BARE_USER_RE.finditer(cleaned):
            errors.append(
                f"{rel}:{lineno}: bare unlinked @username reference {m.group(0)!r} "
                "(link it to https://github.com/<user>)"
            )
    return errors


def check_unlinked_gh_refs() -> bool:
    """Reject bare `#N` and `@username` refs across public markdown docs."""
    targets: list[tuple[str, Path]] = []
    for rel in GH_REF_DOCS:
        p = ROOT / rel
        if p.is_file():
            targets.append((rel, p))
    docs_dir = ROOT / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.glob("*.md")):
            if p.is_file():
                targets.append((p.relative_to(ROOT).as_posix(), p))
    failed = False
    for rel, path in targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        errs = find_unlinked_gh_refs(text, rel)
        if errs:
            for err in errs:
                print(f"FAIL: {err}", file=sys.stderr)
            failed = True
        else:
            print(f"OK: {rel}: no bare unlinked #N or @user refs")
    return failed


def check_anti_drift(allow_pending: bool) -> bool:
    """Single-source version parity, manifest placeholders, AGENTS cap, stale refs."""
    failed = False

    cargo_path = ROOT / "Cargo.toml"
    cargo_text = cargo_path.read_text(encoding="utf-8", errors="replace")
    m_ver = CARGO_VERSION_RE.search(cargo_text)
    if not m_ver:
        print("FAIL: Cargo.toml: could not parse package version", file=sys.stderr)
        return True
    ver = m_ver.group(1)
    tag = f"v{ver}"
    zip_name_expected = f"glimmer-forge-{tag}-win-x64-sm86.zip"

    manifest_path = ROOT / "results/MANIFEST.json"
    if not manifest_path.is_file():
        print("FAIL: missing results/MANIFEST.json", file=sys.stderr)
        failed = True
        manifest: dict[str, object] = {}
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"FAIL: results/MANIFEST.json: invalid JSON: {exc}", file=sys.stderr)
            failed = True
            manifest = {}
        else:
            if not isinstance(manifest, dict):
                print(
                    "FAIL: results/MANIFEST.json: top-level JSON value is not an object",
                    file=sys.stderr,
                )
                failed = True
                manifest = {}
            else:
                if manifest.get("version") != ver:
                    print(
                        f"FAIL: results/MANIFEST.json version {manifest.get('version')!r} "
                        f"!= Cargo.toml {ver!r}",
                        file=sys.stderr,
                    )
                    failed = True
                locked = manifest.get("locked_binary")
                if not isinstance(locked, dict):
                    print(
                        "FAIL: results/MANIFEST.json: locked_binary is not an object",
                        file=sys.stderr,
                    )
                    failed = True
                else:
                    if locked.get("archive") != zip_name_expected:
                        print(
                            f"FAIL: results/MANIFEST.json locked_binary.archive "
                            f"{locked.get('archive')!r} != {zip_name_expected!r}",
                            file=sys.stderr,
                        )
                        failed = True
                    if not allow_pending:
                        if not _is_hex64(locked.get("sha256")):
                            print(
                                f"FAIL: results/MANIFEST.json locked_binary.sha256 "
                                f"{locked.get('sha256')!r} is not a 64-char hex string",
                                file=sys.stderr,
                            )
                            failed = True
                        if not _is_hex64(locked.get("archive_sha256")):
                            print(
                                f"FAIL: results/MANIFEST.json locked_binary.archive_sha256 "
                                f"{locked.get('archive_sha256')!r} is not a 64-char hex string",
                                file=sys.stderr,
                            )
                            failed = True
                release_note = manifest.get("release_archive_note")
                tag_re = rf"(?<![0-9A-Za-z.-]){re.escape(tag)}(?![0-9A-Za-z.-])"
                if not isinstance(release_note, str) or not re.search(tag_re, release_note):
                    print(
                        f"FAIL: results/MANIFEST.json release_archive_note "
                        f"{release_note!r} does not contain {tag!r}",
                        file=sys.stderr,
                    )
                    failed = True
                lineage_note = manifest.get("build_lineage_note")
                if not isinstance(lineage_note, str) or not re.search(tag_re, lineage_note[-200:]):
                    print(
                        f"FAIL: results/MANIFEST.json build_lineage_note does not "
                        f"contain {tag!r} near the end (last 200 chars)",
                        file=sys.stderr,
                    )
                    failed = True
            if not allow_pending:
                for path_str, val in _walk_json_strings(manifest):
                    for marker in MANIFEST_PLACEHOLDERS:
                        if marker in val:
                            print(
                                f"FAIL: results/MANIFEST.json {path_str}: placeholder "
                                f"{marker!r} in {val!r} (pass --allow-pending pre-tag)",
                                file=sys.stderr,
                            )
                            failed = True
                    stale = _stale_release_hits(val)
                    if stale:
                        print(
                            f"FAIL: results/MANIFEST.json {path_str}: stale pre-release "
                            f"prose {stale} in {val!r}",
                            file=sys.stderr,
                        )
                        failed = True
                tag_commit = _git_tag_commit(tag)
                if tag_commit:
                    src = manifest.get("release_source_commit")
                    m_src = LEADING_COMMIT_RE.match(src) if isinstance(src, str) else None
                    if not m_src or not tag_commit.startswith(m_src.group(1).lower()):
                        print(
                            f"FAIL: results/MANIFEST.json release_source_commit {src!r} "
                            f"does not match {tag} commit {tag_commit[:7]!r}",
                            file=sys.stderr,
                        )
                        failed = True
                locked_for_size = manifest.get("locked_binary")
                readme_path_early = ROOT / "README.md"
                readme_for_size = (
                    readme_path_early.read_text(encoding="utf-8", errors="replace")
                    if readme_path_early.is_file()
                    else ""
                )
                if isinstance(locked_for_size, dict) and readme_for_size:
                    archive_bytes = locked_for_size.get("archive_bytes")
                    m_mb = re.search(
                        re.escape(zip_name_expected) + r"`\s*\(`~?([0-9]+(?:\.[0-9]+)?)\s*MB`\)",
                        readme_for_size,
                    )
                    if not isinstance(archive_bytes, int) or archive_bytes <= 0:
                        print(
                            "FAIL: results/MANIFEST.json locked_binary.archive_bytes invalid",
                            file=sys.stderr,
                        )
                        failed = True
                    elif not m_mb:
                        print(
                            f"FAIL: README.md: missing Quickstart archive size for {zip_name_expected}",
                            file=sys.stderr,
                        )
                        failed = True
                    else:
                        claimed_mb = float(m_mb.group(1))
                        actual_mb = archive_bytes / 1_000_000.0
                        if abs(claimed_mb - actual_mb) > 0.5:
                            print(
                                f"FAIL: README.md: archive size ~{claimed_mb} MB != "
                                f"manifest archive_bytes {archive_bytes} ({actual_mb:.2f} MB)",
                                file=sys.stderr,
                            )
                            failed = True

    readme_path = ROOT / "README.md"
    if readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8", errors="replace")
        badge = f"badge/release-{tag}-"
        zip_name = f"glimmer-forge-{tag}-win-x64-sm86.zip"
        if badge not in readme:
            print(f"FAIL: README.md: missing release badge {badge!r}", file=sys.stderr)
            failed = True
        if zip_name not in readme:
            print(f"FAIL: README.md: missing zip filename {zip_name!r}", file=sys.stderr)
            failed = True
        readme_lines = readme.splitlines()
        quickstart: list[str] = []
        in_quickstart = False
        for line in readme_lines:
            if line.startswith("## "):
                if in_quickstart:
                    break
                if line.strip() == "## Quickstart":
                    in_quickstart = True
                continue
            if in_quickstart:
                quickstart.append(line)
        if not in_quickstart or zip_name not in "\n".join(quickstart):
            print(
                f"FAIL: README.md: Quickstart section missing archive {zip_name!r}",
                file=sys.stderr,
            )
            failed = True
        history_idx = next(
            (i for i, ln in enumerate(readme_lines) if ln.strip().startswith("Release history")),
            None,
        )
        history_rows: list[tuple[int, str]] = []
        if history_idx is not None:
            in_hist_table = False
            for off, ln in enumerate(readme_lines[history_idx + 1:], start=history_idx + 2):
                st = ln.lstrip()
                if st.startswith("|"):
                    in_hist_table = True
                    if re.match(r"^\|\s*(?:\[)?v\d+\.\d+\.\d+", st):
                        history_rows.append((off, ln))
                elif in_hist_table:
                    break
        first_row = history_rows[0][1] if history_rows else None
        tag_commit_row = _git_tag_commit(tag)
        if first_row and tag_commit_row and not allow_pending:
            m_row = re.search(r"`([0-9a-fA-F]{7,40})`", first_row)
            if not m_row or not tag_commit_row.startswith(m_row.group(1).lower()):
                print(
                    f"FAIL: README.md: release history row commit "
                    f"{m_row.group(1) if m_row else None!r} != {tag} commit "
                    f"{tag_commit_row[:7]!r}",
                    file=sys.stderr,
                )
                failed = True
        if first_row is None or not (
            first_row.lstrip().startswith(f"| {tag} |")
            or first_row.lstrip().startswith(f"| [{tag}](")
        ):
            print(
                f"FAIL: README.md: release history first data row {first_row!r} "
                f"does not start with '| {tag} |' or '| [{tag}]('",
                file=sys.stderr,
            )
            failed = True
        if len(history_rows) > RELEASE_HISTORY_MAX_ROWS:
            print(
                f"FAIL: README.md: release history has {len(history_rows)} rows "
                f"(max {RELEASE_HISTORY_MAX_ROWS}; full history belongs in RELEASE_NOTES.md)",
                file=sys.stderr,
            )
            failed = True
        for row_lineno, row_text in history_rows:
            if len(row_text) > RELEASE_HISTORY_MAX_ROW_CHARS:
                print(
                    f"FAIL: README.md:{row_lineno}: release history row is {len(row_text)} chars "
                    f"(max {RELEASE_HISTORY_MAX_ROW_CHARS}; keep full details in RELEASE_NOTES.md)",
                    file=sys.stderr,
                )
                failed = True
        contrib_idx = next(
            (i for i, ln in enumerate(readme_lines) if ln.strip() == "## Contributors"),
            None,
        )
        contrib_rows: list[tuple[int, str]] = []
        if contrib_idx is not None:
            in_contrib_table = False
            for off, ln in enumerate(readme_lines[contrib_idx + 1:], start=contrib_idx + 2):
                st = ln.lstrip()
                if st.startswith("## "):
                    break
                if st.startswith("|"):
                    if not in_contrib_table:
                        in_contrib_table = True
                        continue
                    if TABLE_DIVIDER_RE.match(st.strip()):
                        continue
                    contrib_rows.append((off, ln))
                elif in_contrib_table:
                    break
        for row_lineno, row_text in contrib_rows:
            if len(row_text) > CONTRIBUTORS_MAX_ROW_CHARS:
                print(
                    f"FAIL: README.md:{row_lineno}: Contributors row is {len(row_text)} chars "
                    f"(max {CONTRIBUTORS_MAX_ROW_CHARS}; keep full details in CONTRIBUTORS.md)",
                    file=sys.stderr,
                )
                failed = True
        for lineno, line in enumerate(readme_lines, start=1):
            if CI_ATTESTED_SPAM_RE.search(line):
                print(
                    f"FAIL: README.md:{lineno}: remove repetitive 'CI-attested' label "
                    f"(document `gh attestation verify` once in Quickstart)",
                    file=sys.stderr,
                )
                failed = True
        for lineno, line in enumerate(readme_lines, start=1):
            if EM_DASH in line:
                print(
                    f"FAIL: README.md:{lineno}: em-dash (U+2014) is not allowed: {line.strip()}",
                    file=sys.stderr,
                )
                failed = True
        for lineno, line in enumerate(readme.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("|") and "/metrics.json" in stripped:
                lower = stripped.lower()
                if not any(w in lower for w in HISTORICAL_METRICS_WORDS):
                    print(
                        f"FAIL: README.md:{lineno}: non-historical /metrics.json "
                        f"in API table: {stripped}",
                        file=sys.stderr,
                    )
                    failed = True
        in_fence = False
        for lineno, line in enumerate(readme.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in STALE_HEADING_RE.finditer(line):
                if m.group(1) != ver:
                    print(
                        f"FAIL: README.md:{lineno}: stale heading version v{m.group(1)} "
                        f"!= Cargo.toml {tag}",
                        file=sys.stderr,
                    )
                    failed = True
            for m in README_PROSE_RE.finditer(line):
                print(
                    f"FAIL: README.md:{lineno}: disallowed promotional prose {m.group(0)!r}",
                    file=sys.stderr,
                )
                failed = True

    notes_path = ROOT / "RELEASE_NOTES.md"
    if notes_path.is_file():
        notes_lines = notes_path.read_text(encoding="utf-8", errors="replace").splitlines()
        expected_h1 = f"# Glimmer Forge {tag} Release Notes"
        top_h1 = next((ln.strip() for ln in notes_lines if ln.strip()), "")
        if top_h1 != expected_h1:
            print(
                f"FAIL: RELEASE_NOTES.md: top heading {top_h1!r} != {expected_h1!r}",
                file=sys.stderr,
            )
            failed = True
        # First version-bearing `##` heading must carry the current tag.
        # Current RELEASE_NOTES.md writes this as `## Verification (vX.Y.Z)`
        # (its first version-bearing H2), not as a bare `## vX.Y.Z` heading;
        # accept either form, but the first such heading must be current.
        first_version_h2: str | None = None
        for line in notes_lines:
            if not line.startswith("## "):
                continue
            match = re.search(r"\b(v\d+\.\d+\.\d+)\b", line)
            if match:
                first_version_h2 = match.group(1)
                break
        if first_version_h2 != tag:
            print(
                f"FAIL: RELEASE_NOTES.md: first version-bearing '##' heading "
                f"version {first_version_h2!r} != {tag!r}",
                file=sys.stderr,
            )
            failed = True
        if not allow_pending:
            section: list[str] = []
            for line in notes_lines:
                if section and line.startswith("# Glimmer Forge v"):
                    break
                section.append(line)
            stale = _stale_release_hits("\n".join(section))
            if stale:
                print(
                    f"FAIL: RELEASE_NOTES.md current section: stale pre-release "
                    f"prose {stale}",
                    file=sys.stderr,
                )
                failed = True

    for rel in BANNER_SVGS:
        svg_path = ROOT / rel
        if not svg_path.is_file():
            print(f"FAIL: missing banner SVG: {rel}", file=sys.stderr)
            failed = True
            continue
        svg = svg_path.read_text(encoding="utf-8", errors="replace")
        pill = f">{tag}</text>"
        aria = f'aria-label="Glimmer Forge {tag}:'
        if pill not in svg:
            print(f"FAIL: {rel}: missing version pill {pill!r}", file=sys.stderr)
            failed = True
        if aria not in svg:
            print(f"FAIL: {rel}: missing {aria!r}", file=sys.stderr)
            failed = True

    agents_path = ROOT / "AGENTS.md"
    if agents_path.is_file():
        agents_lines = count_lines(agents_path)
        if agents_lines > AGENTS_MAX_LINES:
            print(
                f"FAIL: AGENTS.md: {agents_lines} lines (> {AGENTS_MAX_LINES})",
                file=sys.stderr,
            )
            failed = True

    for rel in PUBLIC_DOCS:
        doc_path = ROOT / rel
        if doc_path.is_file():
            doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
            if r"D:\LLM\models" in doc_text:
                print(
                    f"FAIL: {rel}: hardcoded local model path 'D:\\LLM\\models'",
                    file=sys.stderr,
                )
                failed = True

    for rel in CONTEXT_FILES:
        ctx_path = ROOT / rel
        if ctx_path.is_file():
            ctx_text = ctx_path.read_text(encoding="utf-8", errors="replace")
            if "src/ffi.rs" in ctx_text:
                print(
                    f"FAIL: {rel}: stale reference 'src/ffi.rs' (use 'src/ffi/mod.rs')",
                    file=sys.stderr,
                )
                failed = True

    cuda_ctx_path = ROOT / "cuda/CONTEXT.md"
    if cuda_ctx_path.is_file():
        cuda_dir = ROOT / "cuda"
        cuda_basenames = {
            p.name
            for p in cuda_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in CUDA_EXTS
        }
        cuda_ctx = cuda_ctx_path.read_text(encoding="utf-8", errors="replace")
        seen_missing: set[str] = set()
        for match in CUDA_REF_RE.finditer(cuda_ctx):
            ref = match.group(1)
            if ref.startswith(".") or "*" in ref:
                continue
            if "/" in ref:
                cand = (ROOT / ref) if ref.startswith("cuda/") else (cuda_dir / ref)
                exists = cand.is_file()
            else:
                exists = ref in cuda_basenames
            if not exists and ref not in seen_missing:
                seen_missing.add(ref)
                print(
                    f"FAIL: cuda/CONTEXT.md: referenced CUDA file does not exist on disk: {ref}",
                    file=sys.stderr,
                )
                failed = True

    if readme_path.is_file():
        repo_path_re = re.compile(
            r"(?:src|cuda|scripts|results|docs|\.github)/[A-Za-z0-9_.*-]*|"
            r"\b(?:AGENTS|RELEASE_NOTES|NOTICE|LICENSE)\.(?:md|cff)\b|"
            r"\b(?:Cargo\.toml|Cargo\.lock|build\.rs)\b"
        )
        in_fence = False
        for lineno, line in enumerate(readme.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            # Strip existing markdown links (including nested image badges), HTML tags, and multi-word shell commands.
            stripped = re.sub(r"\[!\[[^\]]*\]\([^)]*(?:\([^)]*\)[^)]*)*\)\]\([^)]*\)", "", line)
            stripped = re.sub(r"\[[^\]]*\]\([^\)]*\)", "", stripped)
            stripped = re.sub(r"<[^>]+>", "", stripped)
            stripped = re.sub(r"`[^`]*\s[^`]*`", "", stripped)
            for m in UNLINKED_GH_REF_RE.finditer(stripped):
                print(
                    f"FAIL: README.md:{lineno}: unlinked GitHub reference {m.group(0)!r} "
                    f"(GitHub does not autolink #N in README.md; link it explicitly)",
                    file=sys.stderr,
                )
                failed = True
            for m in repo_path_re.finditer(stripped):
                tok = m.group(0).rstrip(".,;:")
                if "*" in tok:
                    continue
                if (ROOT / tok.rstrip("/")).exists():
                    print(
                        f"FAIL: README.md:{lineno}: unlinked repo path {tok!r} (link it cleanly)",
                        file=sys.stderr,
                    )
                    failed = True

    if not failed:
        print(f"OK: anti-drift checks clean (version {tag})")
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
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="allow pre-tag pending placeholders in results/MANIFEST.json",
    )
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

    if check_unlinked_gh_refs():
        failed = True

    if check_anti_drift(allow_pending=args.allow_pending):
        failed = True

    if failed:
        print("hygiene: FAILED", file=sys.stderr)
        return 1
    print("hygiene: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
