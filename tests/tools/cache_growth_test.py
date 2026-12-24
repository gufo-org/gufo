#!/usr/bin/env python3
"""CPU-only regressions for main's compiler cache save decision."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/ci"))
SPEC = importlib.util.spec_from_file_location(
    "cache_growth", ROOT / "tools/ci/cache_growth.py")
GROWTH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GROWTH)


class CacheGrowthTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "cache"
        self.state = Path(self.tmp.name) / "state" / "snapshot.json"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, size):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        return path

    def snapshot(self):
        self.assertEqual(GROWTH.main(["snapshot", str(self.root), str(self.state)]), 0)

    def test_touched_hits_do_not_count(self):
        hit = self.write("a/hit.o", 4096)
        self.snapshot()
        os.utime(hit, (1, 1))
        save, reason = GROWTH.decide(self.root, self.state, 1024)
        self.assertFalse(save, reason)

    def test_new_and_resized_files_count(self):
        self.write("a/manifest", 100)
        self.snapshot()
        self.write("a/manifest", 700)
        self.write("b/new.o", 600)
        self.assertEqual(GROWTH.growth(
            {"a/manifest": 100}, GROWTH.listing(self.root)), (2, 1300))
        self.assertTrue(GROWTH.decide(self.root, self.state, 1300)[0])
        self.assertFalse(GROWTH.decide(self.root, self.state, 1301)[0])

    def test_missing_snapshot_saves(self):
        self.assertTrue(GROWTH.decide(self.root, self.state, 1)[0])

    def test_cold_run_saves_what_it_compiled(self):
        self.snapshot()  # Empty: the restore found nothing.
        self.write("new.o", 2048)
        self.assertTrue(GROWTH.decide(self.root, self.state, 1024)[0])

    def test_cold_run_that_compiled_nothing_skips_the_save(self):
        # A run cancelled before compiling must not save an empty cache that
        # later restores pick as the newest entry.
        self.snapshot()
        self.write("stats", 12)
        self.assertFalse(GROWTH.decide(self.root, self.state, 1024)[0])

    def test_trim_drops_the_least_recently_used_entries(self):
        for age, name in enumerate(("hit.o", "recent.o", "old.o", "oldest.o", "complete")):
            os.utime(self.write(name, 10), (1000 - age, 1000 - age))
        GROWTH.trim(self.root, 30)
        self.assertEqual(set(GROWTH.listing(self.root)), {"hit.o", "recent.o", "complete"})
        GROWTH.trim(self.root, 30)
        self.assertEqual(len(GROWTH.listing(self.root)), 3)

    def test_check_trims_to_the_cap_before_a_save(self):
        self.snapshot()
        self.write("a.o", 60)
        self.write("b.o", 60)
        with mock.patch.dict(GROWTH.prune_caches.CAPS, {"gufo-ccache-v1-": 100}):
            GROWTH.main(["check", str(self.root), str(self.state), "--min-mib", "0", "--cap-for", "gufo-ccache-v1-"])
        self.assertEqual(len(GROWTH.listing(self.root)), 1)

    def test_a_cache_above_a_lowered_cap_is_saved_without_growth(self):
        for name in ("a.o", "b.o"):
            self.write(name, 60)
        self.snapshot()
        for expected in ("save=true", "save=false"):
            out = io.StringIO()
            with mock.patch.dict(GROWTH.prune_caches.CAPS, {"gufo-ccache-v1-": 100}), contextlib.redirect_stdout(out):
                GROWTH.main(["check", str(self.root), str(self.state), "--cap-for", "gufo-ccache-v1-"])
            self.assertEqual(out.getvalue().strip(), expected)
        self.assertEqual(len(GROWTH.listing(self.root)), 1)

    def test_a_build_that_outgrows_its_cap_warns(self):
        for used, warnings in ((("new.o",), 0), (("new.o", "old.o"), 1)):
            for name in ("old.o", "new.o"):
                os.utime(self.write(name, 60), (1, 1))
            self.snapshot()
            os.utime(self.state, (1000, 1000))
            for name in used:
                os.utime(self.root / name, (2000, 2000))
            err = io.StringIO()
            with mock.patch.dict(GROWTH.prune_caches.CAPS, {"gufo-ccache-v1-": 100}), contextlib.redirect_stderr(err):
                GROWTH.main(["check", str(self.root), str(self.state), "--cap-for", "gufo-ccache-v1-"])
            self.assertEqual(err.getvalue().count("::warning::"), warnings)

    def test_missing_cache_directory_is_empty(self):
        self.assertEqual(GROWTH.listing(self.root / "absent"), {})


if __name__ == "__main__":
    sys.exit(unittest.main())
