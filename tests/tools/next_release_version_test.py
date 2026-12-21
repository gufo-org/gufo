#!/usr/bin/env python3
"""CPU-only regressions for the Arch Linux package cache's version prediction."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/ci/next_release_version.py"
SPEC = importlib.util.spec_from_file_location("next_release_version", SCRIPT)
NEXT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NEXT)


class NextReleaseVersionTest(unittest.TestCase):
    def test_fixes_only_bump_the_patch(self):
        # v0.38.0..v0.38.1 held tests, refactors and one fix.
        messages = [
            "test(serve): pin the ASR and TTS WebSocket sequences (#1515)",
            "refactor(cli): give the extension store its final shape (#1513)",
            "fix(inkling2): end a forced single tool call cleanly (#1528) (#1529)",
        ]
        self.assertEqual(NEXT.next_version("0.38.0", messages), "0.38.1")

    def test_a_feature_bumps_the_minor(self):
        messages = ["fix(serve): count polls (#2280)", "feat(nemochonk): stream experts (#2267)"]
        self.assertEqual(NEXT.next_version("0.44.0", messages), "0.45.0")

    def test_breaking_changes_bump_the_minor_before_1_0(self):
        for message in ("fix(cli)!: drop an alias (#1)",
                        "refactor: rework\n\nBREAKING CHANGE: the flag is gone",
                        "fix: x\n\nBREAKING-CHANGE: y"):
            with self.subTest(message=message):
                self.assertEqual(NEXT.next_version("0.44.3", [message]), "0.45.0")

    def test_no_commits_predicts_a_minor_release(self):
        self.assertEqual(NEXT.next_version("0.44.0", []), "0.45.0")

    def test_similar_words_do_not_count(self):
        messages = ["fix: mention feat: in the body\n\nnot a BREAKING CHANGE: inline",
                    "feature(x): not a type", "chore(deps): update"]
        self.assertEqual(NEXT.next_version("0.44.0", messages), "0.44.1")

    def test_rejects_versions_outside_the_rule(self):
        for version in ("1.0.0", "0.44", "v0.44.0", "0.044.0"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                NEXT.next_version(version, [])

    def test_command_reads_nul_separated_messages(self):
        # gh --jq ends each message with a newline after its NUL.
        stdin = "chore: a\n\nbody\0\nfeat(x): b\0\n"
        result = subprocess.run([sys.executable, "-I", str(SCRIPT), "0.44.0"], input=stdin,
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, "0.45.0\n")


if __name__ == "__main__":
    unittest.main()
