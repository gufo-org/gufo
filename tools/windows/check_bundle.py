#!/usr/bin/env python3
"""Reject Windows bundles that rely on non-system DLLs outside the bundle.

Checks normal and delay imports in every top-level EXE/DLL, including SDK
libraries that Gufo loads indirectly. Never resolves DLLs against the
inspection host's PATH or System32. Reads the PE import tables itself (Python
standard library only), so builds and packaging share one reader.
"""

import argparse
import mmap
from pathlib import Path
import struct

# Windows 11 inbox libraries, not development tools, CRT or GPU SDK runtimes.
SYSTEM_DLLS = frozenset(
    """advapi32.dll bcrypt.dll bcryptprimitives.dll cfgmgr32.dll crypt32.dll gdi32.dll
    iphlpapi.dll kernel32.dll ncrypt.dll ntdll.dll ole32.dll oleaut32.dll psapi.dll secur32.dll
    setupapi.dll shell32.dll shlwapi.dll user32.dll userenv.dll version.dll winmm.dll
    ws2_32.dll""".split()
)

# Installed by a device driver with plugins it loads from the driver's own
# folder: a bundled copy cannot find them. Gufo must delay-load these, so it
# starts without the driver, and the bundle must not ship them.
DRIVER_DLLS = frozenset({"xrt_coreutil.dll"})  # AMD NPU driver (XRT)


def is_system_dll(name):
    name = name.lower()
    return name in SYSTEM_DLLS or name.startswith(("api-ms-win-", "ext-ms-win-"))


class PEFormatError(ValueError):
    pass


def _imports(view, delayed_only):
    def read(fmt, offset):
        try:
            return struct.unpack_from(fmt, view, offset)
        except struct.error:
            raise PEFormatError("truncated PE image") from None

    if view[:2] != b"MZ":
        raise PEFormatError("not a PE image")
    (pe,) = read("<I", 0x3C)
    if view[pe:pe + 4] != b"PE\0\0":
        raise PEFormatError("not a PE image")
    machine, sections, _, _, _, optional_size, _ = read("<HHIIIHH", pe + 4)
    if machine != 0x8664:
        raise ValueError("expected an x86-64 PE image")
    optional = pe + 24
    if read("<H", optional)[0] != 0x20B:
        raise PEFormatError("expected a PE32+ image")
    (directories,) = read("<I", optional + 108)
    table = [read("<II", optional + 112 + 8 * index) for index in range(min(directories, 16))]
    headers = [read("<IIII", optional + optional_size + 40 * index + 8)
               for index in range(sections)]

    def offset(rva):
        for size, address, raw_size, raw in headers:
            if address <= rva < address + max(size, raw_size):
                return raw + rva - address
        raise PEFormatError(f"RVA {rva:#x} is outside every section")

    def name(rva):
        start = offset(rva)
        end = view.find(b"\0", start)
        return bytes(view[start:end]).decode("ascii").lower()

    found = set()
    # Data directory 1: import descriptors (20 bytes, name RVA at +12);
    # 13: delay-load descriptors (32 bytes, name RVA at +4).
    for index, size, name_at in ((13, 32, 4), *(() if delayed_only else ((1, 20, 12),))):
        if index >= len(table) or table[index][0] == 0:
            continue
        cursor = offset(table[index][0])
        while True:
            descriptor = bytes(view[cursor:cursor + size])
            if len(descriptor) < size or not any(descriptor):
                break
            found.add(name(struct.unpack_from("<I", descriptor, name_at)[0]))
            cursor += size
    return found


def imported_dlls(path, delayed_only=False):
    """Lower-case names of the DLLs path imports (normal and delay-load imports)."""
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as view:
        try:
            return _imports(view, delayed_only)
        except ValueError as error:
            raise type(error)(f"{Path(path).name}: {error}") from None


def check_bundle(directory):
    images = {
        path.name.lower(): path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in (".exe", ".dll")
    }
    if "gufo.exe" not in images:
        raise ValueError("bundle is missing gufo.exe")
    missing = []
    # Libraries Gufo opens itself do not appear in gufo.exe's import table.
    # stage_bundle.py lists those it bundled from the runtime library
    # registry; older releases list only the video libraries, or nothing.
    for manifest, label in (("runtime-libraries.txt", "runtime"),
                            ("gufo-video-libraries.txt", "video runtime")):
        manifest = directory / manifest
        if not manifest.is_file():
            continue
        names = manifest.read_text(encoding="utf-8").splitlines()
        if not names or any(not name.lower().endswith(".dll") or
                            "/" in name or "\\" in name for name in names):
            raise ValueError(f"invalid {label} library manifest")
        for name in names:
            if name.lower() not in images:
                missing.append(f"{label} requires unbundled {name.lower()}")

    for name in sorted(DRIVER_DLLS & images.keys()):
        missing.append(f"bundle ships {name}, which must come from its driver")

    for name, path in sorted(images.items()):
        for dependency in sorted(imported_dlls(path)):
            if dependency in DRIVER_DLLS:
                if dependency not in imported_dlls(path, delayed_only=True):
                    missing.append(f"{name} must delay-load driver library {dependency}")
            elif dependency not in images and not is_system_dll(dependency):
                missing.append(f"{name} requires unbundled {dependency}")

    # NPU dispatch libraries (npu/<design>/*_dispatch.dll; releases before
    # 0.42 named them .so) load by absolute path from their own folder: they
    # may import system DLLs only.
    for path in sorted(path for suffix in (".dll", ".so")
                       for path in directory.glob(f"npu/*/*_dispatch{suffix}")):
        name = path.relative_to(directory).as_posix()
        for dependency in sorted(imported_dlls(path)):
            if not is_system_dll(dependency):
                missing.append(f"{name} requires non-system {dependency}")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        missing = check_bundle(args.directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if missing:
        parser.exit(1, "\n".join(missing) + "\n")
    print("All imported non-system DLLs are bundled (including delay imports), "
          "except delay-loaded driver DLLs.")


if __name__ == "__main__":
    main()
