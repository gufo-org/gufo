#!/usr/bin/env python3
"""Unit and repository coverage for tools/ci/check-devlab-rules.py."""

import contextlib
import importlib.util
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_devlab_rules", ROOT / "tools/ci/check-devlab-rules.py")
RULES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RULES)

DATA = {
    "models": {"flash": {"category": "llm"}, "speech": {"category": "asr"}},
    "rules": [
        {"id": "hosted-only", "priority": 5, "paths": ["tests/**"], "owners": []},
        {"id": "gpu-tests", "priority": 10, "paths": ["tests/gpu/**"], "owners": ["flash"],
         "gpu_tests_only": True},
        {"id": "text", "priority": 10, "paths": ["src/text/**"], "owners": ["llm"]},
        {"id": "flash", "priority": 20, "paths": ["src/text/flash*"], "owners": ["flash"]},
        {"id": "speech", "priority": 20, "paths": ["src/speech/**"], "owners": ["speech"]},
    ],
}
MANIFEST = {"suites": {"cache": {"escalate": ["src/text/cache.cpp"]}, "tools": {}},
            "rules": [{"id": "text", "priority": 10, "paths": ["src/text/**"]}]}
FILES = ["src/speech/a.cpp", "src/text/cache.cpp", "src/text/flash.cpp", "tests/a.cpp", "tests/gpu/b.cpp"]


class DevlabRulesTest(unittest.TestCase):
    def findings(self, files=FILES, data=DATA, manifest=MANIFEST):
        return list(RULES.check(files, data, manifest).values())

    def test_covered_files_pass(self):
        self.assertEqual(self.findings(), [[], [], []])

    def test_a_file_without_a_rule_is_named(self):
        self.assertEqual(self.findings([*FILES, "src/new/a.cpp"]), [["src/new/a.cpp"], [], []])

    def test_only_files_that_select_an_llm_need_a_suite_rule(self):
        # The category, a single LLM and nothing else: not speech, hosted or GPU-test files.
        self.assertEqual(self.findings(manifest={"suites": {}, "rules": []}),
                         [[], ["src/text/cache.cpp", "src/text/flash.cpp"], []])

    def test_stale_patterns_name_their_rule_or_suite(self):
        files = [path for path in FILES if path not in ("src/speech/a.cpp", "src/text/cache.cpp")]
        self.assertEqual(self.findings(files)[2], [
            'devlab.json rule "speech": src/speech/**',
            'impact.json suite "cache" escalate: src/text/cache.cpp'])

    def test_tracked_files_skip_untracked_and_deleted_ones(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("kept.txt", "deleted.txt", "dir/kept.txt"):
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text("")
            # Without a repository, as in the Nix build, every file counts. A link to
            # a directory is one tracked file.
            self.assertEqual(RULES.tracked_files(root), ["deleted.txt", "dir/kept.txt", "kept.txt"])
            try:
                (root / "link").symlink_to("dir", target_is_directory=True)
            except OSError:
                pass  # Windows needs a privilege to create links.
            else:
                self.assertEqual(RULES.tracked_files(root), ["deleted.txt", "dir/kept.txt", "kept.txt", "link"])
                (root / "link").unlink()
            try:
                subprocess.run(["git", "init", "-q", directory], check=True, capture_output=True)
                subprocess.run(["git", "-C", directory, "add", "."], check=True, capture_output=True)
            except OSError:
                self.skipTest("git is not installed")
            (root / "deleted.txt").unlink()
            (root / "untracked.txt").write_text("")
            self.assertEqual(RULES.tracked_files(root), ["dir/kept.txt", "kept.txt"])

    def test_failure_says_how_to_fix_it(self):
        output = io.StringIO()
        with patch.object(RULES, "tracked_files", return_value=["src/brand_new/a.cpp"]), \
                patch("sys.argv", ["check-devlab-rules.py"]), contextlib.redirect_stdout(output):
            self.assertEqual(RULES.main(), 1)
        for text in ("src/brand_new/a.cpp", "tests/functional/devlab.core.json", '"hosted-only"',
                     '"shared-infrastructure"', RULES.REGENERATE):
            self.assertIn(text, output.getvalue())

    def test_help_names_existing_rules(self):
        data = RULES.devlab_models.registry()
        self.assertLessEqual({"hosted-only", "shared-infrastructure"}, {rule["id"] for rule in data["rules"]})
        self.assertIn("shared-serving", {rule["id"] for rule in RULES.suite_manifest()["rules"]})

    def test_repository_files_have_rules(self):
        # The CPU build's source tree is a subset of the repository, so patterns
        # may match nothing here; the script itself checks them on the full tree.
        models, suites = RULES.unmapped(RULES.tracked_files(ROOT), RULES.devlab_models.registry(),
                                        RULES.suite_manifest())
        self.assertEqual((models, suites), ([], []))


if __name__ == "__main__":
    unittest.main()
