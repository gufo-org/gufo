#!/usr/bin/env python3
"""Unit and repository coverage for tools/ci/check-source-layout.py."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_source_layout", ROOT / "tools/ci/check-source-layout.py")
LAYOUT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAYOUT)


def baseline(allowed=None, caps=None, limit=10):
    return {
        "duplicate_names": {"exclude": ["src/models/"], "allowed": allowed or {}},
        "file_size": {"limit": limit, "exclude": ["src/models/"], "caps": caps or {}},
    }


class SourceLayoutTest(unittest.TestCase):
    def tree(self, files):
        """Write `files` into a scratch tree (no Git, so the scan walks the files)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return root

    def test_language_mixing_flags_only_directories_with_both(self):
        root = self.tree({"src/a/lib.rs": "", "src/a/facade.cpp": "",
                          "src/b/lib.rs": "", "src/b/cpp/facade.cpp": ""})
        self.assertEqual(LAYOUT.language_mixing(LAYOUT.tracked_sources(root)), [
            "src/a/ holds both Rust and C++ sources. Put the C++ facade of a crate in a "
            "child directory (for example cpp/)."])

    def test_mirror_requires_a_source_directory(self):
        root = self.tree({"src/runtime/cache/store.hpp": "", "src/cli/main.cpp": "",
                          "tests/runtime/cache/store_test.cpp": "",  # mirrors
                          "tests/cli/main_test.cpp": "",             # layer root
                          "tests/runtime/gone/gone_test.cpp": "",    # no source
                          "tests/core/old_test.cpp": "",             # no layer
                          "tests/functional/run.py": "",             # shared harness
                          "src/models/m/tests/model_test.cpp": "",   # with the model
                          "tests/models/m/model_test.cpp": ""})      # retired tree
        tests = LAYOUT.tracked_files(root, "tests")
        self.assertEqual([v.split()[0] for v in LAYOUT.mirror_violations(root, tests)],
                         ["tests/core/", "tests/runtime/gone/", "tests/models/"])

    def test_duplicate_names_ratchet(self):
        root = self.tree({
            "src/runtime/cache/store.hpp": "", "src/cli/store.hpp": "",    # recorded
            "src/core/store.hpp": "",                              # new third copy
            "src/formats/json/error.rs": "", "src/formats/png/error.rs": "",  # Rust: exempt
            "src/models/a/provider.cpp": "", "src/models/b/provider.cpp": "",  # excluded
        })
        sources = set(LAYOUT.tracked_sources(root))
        rules = baseline(allowed={"store.hpp": ["src/runtime/cache/store.hpp", "src/cli/store.hpp"],
                                  "gone.hpp": ["src/x/gone.hpp", "src/y/gone.hpp"]})
        violations, notes = LAYOUT.duplicate_violations(sources, rules)
        self.assertEqual(len(violations), 1)
        self.assertTrue(violations[0].startswith(
            "src/core/store.hpp: the file name store.hpp is already used by"))
        self.assertEqual(len(notes), 2)  # stale entries never fail the check

    def test_file_size_ratchet(self):
        twelve, eight = "x\n" * 12, "x\n" * 8
        root = self.tree({
            "src/cli/big.cpp": twelve,          # capped at 11: grew
            "src/core/fine.cpp": twelve,        # capped at 12: unchanged
            "src/core/new.cpp": twelve,         # uncapped: over the limit
            "src/core/small.cpp": eight,
            "src/models/m/kernels.cpp": "x\n" * 50,  # excluded
            "src/models/m/tests/big_test.cpp": twelve,  # a model's test: counted
        })
        rules = baseline(caps={"src/cli/big.cpp": 11, "src/core/fine.cpp": 12,
                               "src/core/moved.cpp": 20})
        violations, notes = LAYOUT.size_violations(
            root, set(LAYOUT.tracked_sources(root)), rules)
        self.assertEqual([violation.split(":")[0] for violation in violations],
                         ["src/cli/big.cpp", "src/core/new.cpp",
                          "src/models/m/tests/big_test.cpp"])
        self.assertIn("its cap is 11 lines", violations[0])
        self.assertIn("new files must stay within 10 lines", violations[1])
        self.assertEqual(len(notes), 1)

    def test_file_size_covers_cpp_tests_but_not_vendored_code(self):
        root = self.tree({"tests/serving/big_test.cpp": "x\n" * 12,
                          "tests/support/vendor/lib/lib.h": "x\n" * 50,
                          "tests/tools/big_test.py": "x\n" * 50})
        sized = set(LAYOUT.tracked_test_sources(root))
        self.assertEqual(sized, {"tests/serving/big_test.cpp"})
        violations, _ = LAYOUT.size_violations(root, sized, baseline())
        self.assertEqual([violation.split(":")[0] for violation in violations],
                         ["tests/serving/big_test.cpp"])

    def test_tighten_lowers_caps_and_drops_stale_entries(self):
        root = self.tree({"src/a/big.cpp": "x\n" * 15, "src/b/shrunk.cpp": "x\n" * 5,
                          "src/a/store.hpp": "", "src/b/store.hpp": ""})
        rules = baseline(
            allowed={"store.hpp": ["src/a/store.hpp", "src/b/store.hpp", "src/c/store.hpp"],
                     "gone.hpp": ["src/x/gone.hpp", "src/y/gone.hpp"]},
            caps={"src/a/big.cpp": 30, "src/b/shrunk.cpp": 30, "src/c/gone.cpp": 30})
        sources = set(LAYOUT.tracked_sources(root))
        tightened = LAYOUT.tighten(root, sources, sources, rules)
        self.assertEqual(tightened["duplicate_names"]["allowed"],
                         {"store.hpp": ["src/a/store.hpp", "src/b/store.hpp"]})
        self.assertEqual(tightened["file_size"]["caps"], {"src/a/big.cpp": 15})

    def test_main_fails_on_a_violation(self):
        root = self.tree({"src/a/lib.rs": "", "src/a/facade.cpp": ""})
        path = root / "layout.json"
        path.write_text(json.dumps(baseline()))
        arguments = ["check", "--root", str(root), "--baseline", str(path)]
        with patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(LAYOUT.main(), 1)

    def test_repository_satisfies_the_source_layout(self):
        # If this fails, read the message: split a grown file, rename a new
        # file after its component, or move a C++ facade out of a crate root.
        rules = json.loads(LAYOUT.BASELINE.read_text(encoding="utf-8"))
        sources = LAYOUT.tracked_sources(ROOT)
        self.assertEqual(LAYOUT.language_mixing(sources), [])
        self.assertEqual(LAYOUT.mirror_violations(ROOT, LAYOUT.tracked_files(ROOT, "tests")), [])
        self.assertEqual(LAYOUT.duplicate_violations(set(sources), rules)[0], [])
        sized = set(sources) | set(LAYOUT.tracked_test_sources(ROOT))
        self.assertEqual(LAYOUT.size_violations(ROOT, sized, rules)[0], [])


if __name__ == "__main__":
    unittest.main()
