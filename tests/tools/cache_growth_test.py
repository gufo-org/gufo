#!/usr/bin/env python3
"""CPU-only regressions for the pull request compiler cache save decision."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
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

    def test_growth_must_reach_a_fraction_of_the_restored_size(self):
        self.write("restored.o", 10000)
        self.snapshot()
        self.write("new.o", 500)
        self.assertTrue(GROWTH.decide(self.root, self.state, 100)[0])
        self.assertFalse(GROWTH.decide(self.root, self.state, 100, 0.1)[0])
        self.write("more.o", 600)
        self.assertTrue(GROWTH.decide(self.root, self.state, 100, 0.1)[0])

    def test_the_fraction_never_lowers_the_floor(self):
        self.write("restored.o", 100)
        self.snapshot()
        self.write("new.o", 50)
        self.assertFalse(GROWTH.decide(self.root, self.state, 64, 0.1)[0])

    def test_missing_cache_directory_is_empty(self):
        self.assertEqual(GROWTH.listing(self.root / "absent"), {})


if __name__ == "__main__":
    sys.exit(unittest.main())
