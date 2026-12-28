#!/usr/bin/env python3
"""Verify split Windows release archives have no missing DLL dependencies.

Scans every tracked PE binary (``*.exe``/``*.dll``) in the slim and CUDA runtime
directories, parses its PE import table with the standard library only, and fails
if an imported DLL is neither staged in one of the two archives nor a standard
Windows / Visual C++ runtime DLL. This catches undeclared dependencies such as
``libssl-3-x64.dll`` / ``libcrypto-3-x64.dll`` before a release is published.

Usage:
    python -I scripts/verify_release_assets.py SLIM_DIR RUNTIME_DIR
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

# Windows system DLLs and the Visual C++ runtime that users already have (or
# receive with the OS / CUDA driver). Everything else must ship in a release zip.
SYSTEM_DLLS = {
    "advapi32.dll", "bcrypt.dll", "bcryptprimitives.dll", "crypt32.dll", "dbghelp.dll", "gdi32.dll",
    "iphlpapi.dll", "kernel32.dll", "kernelbase.dll", "ntdll.dll", "ole32.dll",
    "oleaut32.dll", "psapi.dll", "shell32.dll", "ucrtbase.dll", "user32.dll",
    "version.dll", "vcomp140.dll", "winhttp.dll", "winmm.dll", "ws2_32.dll",
}
VC_RUNTIME_RE = re.compile(r"^(?:msvcp140|vcruntime140)[a-z0-9_]*\.dll$", re.IGNORECASE)


def is_system_dll(name: str) -> bool:
    """Return True when *name* is a standard Windows or VC++ runtime DLL."""
    low = name.lower()
    if low in SYSTEM_DLLS:
        return True
    if low.startswith(("api-ms-win-", "ext-ms-")):
        return True
    return bool(VC_RUNTIME_RE.match(low))


def pe_imports(path: Path) -> list[str]:
    """Return the DLL names imported by a PE32/PE32+ file (pure stdlib)."""
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"not a PE file: {path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\0\0":
        raise ValueError(f"missing PE signature: {path}")
    coff = pe_off + 4
    _machine, nsects, _ts, _sym, _nsym, opt_size, _chars = struct.unpack_from(
        "<HHIIIHH", data, coff)
    opt = coff + 20
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic == 0x20B:
        dd_off = opt + 112
    elif magic == 0x10B:
        dd_off = opt + 96
    else:
        raise ValueError(f"unsupported optional header magic 0x{magic:04x}: {path}")
    imp_rva, imp_size = struct.unpack_from("<II", data, dd_off + 8)
    if not imp_rva or not imp_size:
        return []
    sections = []
    sec_off = opt + opt_size
    for i in range(nsects):
        raw = data[sec_off + i * 40: sec_off + (i + 1) * 40]
        vsize, vaddr, rawsize, rawptr = struct.unpack_from("<IIII", raw, 8)
        span = max(vsize, rawsize)
        sections.append((vaddr, span, rawptr, rawsize))

    def rva_to_off(rva: int) -> int:
        for vaddr, span, rawptr, rawsize in sections:
            if vaddr <= rva < vaddr + span and rva - vaddr < rawsize:
                return rawptr + (rva - vaddr)
        raise ValueError(f"RVA 0x{rva:x} not mapped in {path}")

    def read_cstr(rva: int) -> str:
        start = rva_to_off(rva)
        end = data.index(b"\0", start)
        return data[start:end].decode("ascii", errors="replace")

    imported: set[str] = set()
    desc = rva_to_off(imp_rva)
    while True:
        orig_thunk, _ts, _fwd, name_rva, _ft = struct.unpack_from("<IIIII", data, desc)
        if not any((orig_thunk, _ts, _fwd, name_rva, _ft)):
            break
        if name_rva:
            imported.add(read_cstr(name_rva))
        desc += 20
    return sorted(imported, key=str.lower)


def check_dirs(slim_dir: Path, runtime_dir: Path) -> list[str]:
    """Return missing-dependency error strings; empty list means OK."""
    errors: list[str] = []
    for label, path in (("slim", slim_dir), ("runtime", runtime_dir)):
        if not path.is_dir():
            return [f"{label} directory missing: {path}"]
    staged = {
        p.name.lower()
        for d in (slim_dir, runtime_dir)
        for p in d.iterdir()
        if p.is_file()
    }
    for d in (slim_dir, runtime_dir):
        for pe in sorted(p for p in d.iterdir()
                         if p.is_file() and p.suffix.lower() in {".exe", ".dll"}):
            try:
                imports = pe_imports(pe)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            for dll in imports:
                if is_system_dll(dll) or dll.lower() in staged:
                    continue
                errors.append(f"{pe.name}: missing dependency {dll}")
    return errors


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: verify_release_assets.py SLIM_DIR RUNTIME_DIR", file=sys.stderr)
        return 2
    slim, runtime = Path(args[0]), Path(args[1])
    errors = check_dirs(slim, runtime)
    if errors:
        for err in errors:
            print(f"[release-verify] FAIL: {err}", file=sys.stderr)
        return 1
    count = sum(1 for d in (slim, runtime) for p in d.iterdir()
                if p.is_file() and p.suffix.lower() in {".exe", ".dll"})
    print(f"[release-verify] OK: {count} PE binaries; all imports resolved in staged archives or system DLLs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
