#!/usr/bin/env python3
"""The staged extension SDK exposes Gufo's internal headers only as gufo/ext/internal.

Run with the CMake binary directory whose `sdk/` was staged by
cmake/GufoExtensionSdk.cmake.
"""

import hashlib
import re
import sys
import unittest
from pathlib import Path

BUILD_DIR = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
ROOT = Path(__file__).resolve().parents[2]
SRC_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"src/', re.MULTILINE)


def surface():
    lines = (ROOT / "include/gufo/ext/SURFACE").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


class ExtensionSdkLayoutTest(unittest.TestCase):
    def setUp(self):
        if BUILD_DIR is None:
            self.skipTest("supply the CMake binary directory that staged sdk/")
        self.sdk = BUILD_DIR / "sdk"
        self.assertTrue((self.sdk / "include/gufo/ext").is_dir(), f"no staged SDK in {self.sdk}")

    def test_staged_headers_never_include_src_paths(self):
        offenders = [path.relative_to(self.sdk).as_posix()
                     for path in sorted((self.sdk / "include").rglob("*"))
                     if path.is_file() and SRC_INCLUDE.search(
                         path.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(offenders, [])

    def test_internal_headers_move_under_gufo_ext_internal_with_stubs(self):
        for header in (entry for entry in surface() if not entry.startswith("include/")):
            with self.subTest(header=header):
                internal = self.sdk / "include/gufo/ext/internal" / header.removeprefix("src/")
                self.assertTrue(internal.is_file(), f"missing {internal}")
                stub = (self.sdk / "public-include" / header).read_text(encoding="utf-8")
                self.assertTrue(stub.startswith(f'#error "{header} is internal to Gufo'), stub)
                self.assertIn("<gufo/ext/", stub)

    def test_public_include_holds_only_stubs(self):
        stubs = {path.relative_to(self.sdk / "public-include").as_posix()
                 for path in (self.sdk / "public-include").rglob("*") if path.is_file()}
        self.assertEqual(stubs, {entry for entry in surface() if not entry.startswith("include/")})

    def test_surface_digests_match_the_sources_and_the_host_identity(self):
        expected = "".join(
            f"{header}={hashlib.sha256((ROOT / header).read_bytes()).hexdigest()}\n"
            for header in surface())
        digests = (self.sdk / "surface-digests.txt").read_text(encoding="utf-8")
        self.assertEqual(digests, expected)
        host = (BUILD_DIR / "extension-build-id.txt").read_text(encoding="utf-8")
        self.assertIn(digests, host)


if __name__ == "__main__":
    unittest.main()
