#!/usr/bin/env python3
"""The vendored libdrm files are the pinned archive's, byte for byte."""

import hashlib
import sys
import unittest
from pathlib import Path

LIBDRM = Path(__file__).resolve().parents[2] / "src/models/loom/upstream/vendor/libdrm"


class LibdrmTest(unittest.TestCase):
    def test_files_match_the_recorded_hashes(self):
        recorded = dict(reversed(line.split()) for line in (LIBDRM / "SHA256SUMS").read_text().splitlines())
        actual = {path.relative_to(LIBDRM).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in LIBDRM.rglob("*") if path.is_file() and path.parent != LIBDRM}
        self.assertEqual(actual, recorded)
        self.assertEqual(len(recorded), 5)


if __name__ == "__main__":
    sys.exit(unittest.main())
