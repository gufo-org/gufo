#!/usr/bin/env python3
"""Check that shipped Gufo binaries carry no assertions or debug checks.

Test builds (BUILD_TESTING=ON) keep C++ assertions and compile Rust with the
`checked` profile. Users must get neither, and nothing else shows the
difference, so packaging runs this check on what it ships.

  check-release-build.py PATH...

Each PATH is an executable, or a directory whose files are all checked. A build
with assertions calls the C library's assertion handler by name, and one with
Rust debug assertions holds the message of its precondition checks. Exit status
1 when a file has either, or when no executable was found.
"""

from __future__ import annotations

from pathlib import Path
import sys

MARKERS = {
    b"_wassert": "C++ assertions (Windows)",
    b"__assert_fail": "C++ assertions (Linux)",
    b"unsafe precondition(s) violated": "Rust debug assertions (the `checked` profile)",
}


def findings(data: bytes) -> list[str]:
    return [what for marker, what in MARKERS.items() if marker in data]


def main(paths: list[str]) -> int:
    files = [f for p in map(Path, paths) for f in (sorted(p.rglob("*")) if p.is_dir() else [p]) if f.is_file()]
    checked = failed = 0
    for path in files:
        data = path.read_bytes()
        if data[:4] != b"\x7fELF" and data[:2] != b"MZ":
            continue
        checked += 1
        for what in findings(data):
            failed += 1
            print(f"::error::{path} was built with {what}; ship a BUILD_TESTING=OFF build")
    if not checked:
        print("::error::no executable to check")
        return 1
    print(f"{checked} executables checked, {failed} findings")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
