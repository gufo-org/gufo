#!/usr/bin/env python3
"""loom_libdrm.py replaces a pinned archive only with the same bytes."""

import contextlib
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ci"))
import loom_libdrm

COMMIT = "1" * 40
URL = f"https://gitlab.freedesktop.org/mesa/libdrm/-/archive/{COMMIT}/libdrm-{COMMIT}.tar.bz2"
OTHER = 'set(IREE_DEP_ZLIB_URLS\n  "https://github.com/a/b/archive/c.tar.gz"\n)\n'


class LoomLibdrmTest(unittest.TestCase):
    def run_with(self, archive, pinned=b"archive"):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            lock = source / "MODULE.cmake.lock"
            before = (f'{OTHER}set(IREE_DEP_LIBDRM_HEADERS_URLS\n  "{URL}"\n)\n'
                      f'set(IREE_DEP_LIBDRM_HEADERS_SHA256 "{hashlib.sha256(pinned).hexdigest()}")\n')
            lock.write_bytes(before.encode())
            output = io.StringIO()
            with unittest.mock.patch.object(loom_libdrm, "git_archive", side_effect=archive) as fetch, \
                    contextlib.redirect_stdout(output):
                replaced = loom_libdrm.localize(source, source / "out")
            fetch.assert_called_once_with("https://gitlab.freedesktop.org/mesa/libdrm.git", COMMIT, f"libdrm-{COMMIT}")
            local = source.resolve() / f"out/libdrm-{COMMIT}.tar.bz2"
            if replaced:
                self.assertEqual(local.read_bytes(), pinned)
            return replaced, before, lock.read_bytes().decode(), local.as_posix(), output.getvalue()

    def test_same_bytes_replace_the_url(self):
        replaced, before, after, local, _ = self.run_with([b"archive"])
        self.assertEqual(replaced, 1)
        self.assertEqual(after, before.replace(URL, local))

    def test_other_bytes_leave_the_download(self):
        replaced, before, after, _, output = self.run_with([b"different"])
        self.assertEqual((replaced, after), (0, before))
        self.assertIn("::warning::", output)
        self.assertIn("pins", output)

    def test_a_failed_fetch_leaves_the_download(self):
        replaced, before, after, _, output = self.run_with(subprocess.CalledProcessError(128, "git"))
        self.assertEqual((replaced, after), (0, before))
        self.assertIn("::warning::", output)

    def test_a_lock_file_without_the_archive_warns(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "MODULE.cmake.lock"
            lock.write_text(OTHER)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(loom_libdrm.localize(Path(directory), Path(directory) / "out"), 0)
            self.assertEqual(lock.read_text(), OTHER)
        self.assertIn("::warning::", output.getvalue())


if __name__ == "__main__":
    sys.exit(unittest.main())
