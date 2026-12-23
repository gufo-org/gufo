#!/usr/bin/env python3
"""CPU-only regressions for the check that shipped binaries are release builds."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("check_release_build", ROOT / "tools/ci/check-release-build.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class ReleaseBuildTest(unittest.TestCase):
    def run_check(self, **files):
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in files.items():
                (Path(tmp) / name).write_bytes(data)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return CHECK.main([tmp]), out.getvalue()

    def test_a_release_binary_passes(self):
        self.assertEqual(self.run_check(gufo=b"\x7fELF code", notes=b"__assert_fail in a text file")[0], 0)

    def test_each_marker_fails(self):
        for data in (b"MZ _wassert", b"\x7fELF __assert_fail", b"MZ unsafe precondition(s) violated: x"):
            code, out = self.run_check(gufo=data)
            self.assertEqual(code, 1)
            self.assertIn("::error::", out)

    def test_nothing_to_check_fails(self):
        self.assertEqual(self.run_check(readme=b"text")[0], 1)


if __name__ == "__main__":
    sys.exit(unittest.main())
