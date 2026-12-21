#!/usr/bin/env python3
"""Check that the GPU code shipped in Gufo binaries is compressed and has no DWARF.

Shipped builds compress each HIP offload bundle (--offload-compress) and
compile device code without debug information (GUFO_DEVICE_DEBUG_INFO=OFF).
Either regression adds tens of megabytes to every package without a visible
change, so packaging runs this check on the binaries it ships.

  check-device-code.py PATH... [--bundler CLANG_OFFLOAD_BUNDLER]

Each PATH is a file or a directory, searched recursively. Every ELF or PE
file with a HIP fat binary section (.hip_fatbin, or .hip_fat in a PE file) is
checked: each offload bundle must be compressed (CCOB), and no AMDGPU code
object in it may have a .debug_info section. Files without device code are
skipped, but at least one file must have device code. Exit status 1 on any
violation.

Compressed bundles need Python zstd (3.14+ or the zstandard package) or
clang-offload-bundler (--bundler, the HIP toolchain, or PATH).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import struct
import sys

_SPEC = importlib.util.spec_from_file_location(
    "kernel_resources", Path(__file__).resolve().with_name("check-kernel-resources.py"))
KR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(KR)


def pe_section(data, name: bytes):
    """Return (offset, size) of a PE/COFF section, or None. Names are at most 8 bytes."""
    if data[:2] != b"MZ":
        return None
    pe, = struct.unpack_from("<I", data, 0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        return None
    count, = struct.unpack_from("<H", data, pe + 6)
    optional, = struct.unpack_from("<H", data, pe + 20)
    table = pe + 24 + optional
    for i in range(count):
        entry = table + 40 * i
        if data[entry:entry + 8].rstrip(b"\0") == name:
            virtual_size, _, raw_size, raw_offset = struct.unpack_from("<IIII", data, entry + 8)
            return raw_offset, min(virtual_size, raw_size) if virtual_size else raw_size
    return None


def fatbin(data):
    """Return the bytes of the HIP fat binary section of an ELF or PE file, or None."""
    if data[:4] == b"\x7fELF":
        try:
            sections = KR.elf_sections(data)
        except (ValueError, struct.error, IndexError):
            return None
        if ".hip_fatbin" not in sections:
            return None
        _, off, size = sections[".hip_fatbin"]
        return data[off:off + size]
    found = pe_section(data, b".hip_fat")
    if found is None:
        return None
    off, size = found
    return data[off:off + size]


def check_file(path: Path, bundler: str | None) -> tuple[bool, list[str]]:
    """Return (has device code, problems) for one file."""
    with path.open("rb") as handle:
        magic = handle.read(4)
        if magic != b"\x7fELF" and magic[:2] != b"MZ":
            return False, []
        handle.seek(0)
        section = fatbin(handle.read())
    if section is None:
        return False, []
    problems = []
    bundles = uncompressed = objects = with_dwarf = 0
    for blob in KR.split_bundles(section):
        bundles += 1
        if blob.startswith(KR.CCOB_MAGIC):
            blob = KR.inflate_ccob(blob, bundler)
        else:
            uncompressed += 1
        for triple, payload in KR.bundle_entries(blob):
            if "amdgcn" not in triple or not payload:
                continue
            objects += 1
            if any(name.startswith(".debug_info") for name in KR.elf_sections(payload)):
                with_dwarf += 1
    if uncompressed:
        problems.append(f"{uncompressed} of {bundles} offload bundles are not compressed")
    if with_dwarf:
        problems.append(f"{with_dwarf} of {objects} GPU code objects have .debug_info")
    print(f"{path}: {bundles} bundles, {objects} GPU code objects"
          + ("" if problems else ", compressed, no DWARF"))
    return True, problems


def files(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        else:
            yield path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--bundler", default=None, help="path of clang-offload-bundler, for compressed bundles")
    args = ap.parse_args()
    for path in args.paths:
        if not path.exists():
            raise SystemExit(f"{path}: not found")
    bundler = KR.find_bundler(args.bundler)
    found = failed = 0
    for path in files(args.paths):
        has_device_code, problems = check_file(path, bundler)
        found += has_device_code
        for problem in problems:
            print(f"FAIL {path}: {problem}")
        failed += bool(problems)
    if not found:
        print("FAIL no file with HIP device code under " + " ".join(map(str, args.paths)))
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
