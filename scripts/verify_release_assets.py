#!/usr/bin/env python3
"""Verify split Windows release archives have no missing DLL dependencies.

Scans every tracked PE binary (``*.exe``/``*.dll``) in the slim and CUDA runtime
directories, parses its PE import and delay-load import tables with the standard
library only, and fails if an imported DLL is neither staged in one of the two
archives nor a standard Windows / Visual C++ runtime DLL. This catches undeclared
dependencies such as ``libssl-3-x64.dll`` / ``libcrypto-3-x64.dll`` before a
release is published.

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
    """Return DLL names from standard and delay-load import tables (pure stdlib)."""
    data = path.read_bytes()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError(f"not a PE file: {path}")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b"PE\0\0":
        raise ValueError(f"missing PE signature: {path}")
    coff = pe_off + 4
    _machine, nsects, _ts, _sym, _nsym, opt_size, _chars = struct.unpack_from(
        "<HHIIIHH", data, coff)
    opt = coff + 20
    if opt + opt_size > len(data) or opt_size < 2:
        raise ValueError(f"truncated optional header: {path}")
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic == 0x20B:
        if opt_size < 112:
            raise ValueError(f"truncated PE32+ optional header: {path}")
        image_base = struct.unpack_from("<Q", data, opt + 24)[0]
        num_dd = struct.unpack_from("<I", data, opt + 108)[0]
        dd_off = opt + 112
    elif magic == 0x10B:
        if opt_size < 96:
            raise ValueError(f"truncated PE32 optional header: {path}")
        image_base = struct.unpack_from("<I", data, opt + 28)[0]
        num_dd = struct.unpack_from("<I", data, opt + 92)[0]
        dd_off = opt + 96
    else:
        raise ValueError(f"unsupported optional header magic 0x{magic:04x}: {path}")

    def read_data_dir(index: int) -> tuple[int, int]:
        if index >= num_dd:
            return 0, 0
        off = dd_off + index * 8
        if off + 8 > opt + opt_size or off + 8 > len(data):
            raise ValueError(f"truncated data directory entry {index}: {path}")
        return struct.unpack_from("<II", data, off)

    imp_rva, imp_size = read_data_dir(1)
    delay_rva, delay_size = read_data_dir(13)  # IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
    if (not imp_rva or not imp_size) and (not delay_rva or not delay_size):
        return []
    sections = []
    sec_off = opt + opt_size
    if sec_off + nsects * 40 > len(data):
        raise ValueError(f"truncated section table: {path}")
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
        end = data.find(b"\0", start)
        if end == -1:
            raise ValueError(f"unterminated DLL name at RVA 0x{rva:x} in {path}")
        return data[start:end].decode("ascii", errors="replace")

    imported: set[str] = set()
    if imp_rva and imp_size:
        desc = rva_to_off(imp_rva)
        while True:
            if desc + 20 > len(data):
                raise ValueError(f"truncated import directory in {path}")
            orig_thunk, _ts, _fwd, name_rva, _ft = struct.unpack_from("<IIIII", data, desc)
            if not any((orig_thunk, _ts, _fwd, name_rva, _ft)):
                break
            if name_rva:
                imported.add(read_cstr(name_rva))
            desc += 20

    if delay_rva and delay_size:
        if delay_size < 32:
            raise ValueError(f"truncated delay-load import directory (size {delay_size}) in {path}")
        delay_off = rva_to_off(delay_rva)
        desc = delay_off
        while True:
            if desc - delay_off + 32 > delay_size:
                break
            if desc + 32 > len(data):
                raise ValueError(f"truncated delay-load import descriptor in {path}")
            gr_attrs, dll_name_rva, _hmod, _iat, _int, _biat, _uiat, _ts = struct.unpack_from(
                "<IIIIIIII", data, desc)
            if not dll_name_rva:
                break
            if gr_attrs & 1:
                name_rva = dll_name_rva
            else:
                if dll_name_rva < image_base:
                    raise ValueError(
                        f"invalid delay-load DLL VA 0x{dll_name_rva:x} "
                        f"(< ImageBase 0x{image_base:x}) in {path}")
                name_rva = dll_name_rva - image_base
            imported.add(read_cstr(name_rva))
            desc += 32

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
