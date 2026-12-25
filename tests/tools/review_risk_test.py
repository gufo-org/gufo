#!/usr/bin/env python3
"""Unit and repository coverage for tools/ci/review-risk.py."""

import fnmatch
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("review_risk", ROOT / "tools/ci/review-risk.py")
RISK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RISK)


def source_components(root):
    """Every src/<layer>/<component>/ directory, plus src/cli/<command>/."""
    return sorted(path.relative_to(root).as_posix() for layer in (*RISK.LAYERS, "cli")
                  for path in (root / "src" / layer).glob("*/") if path.is_dir())


class ReviewRiskTest(unittest.TestCase):
    def test_component_of_a_path(self):
        self.assertEqual(RISK.component("src/runtime/cache/store.cpp"), "src/runtime/cache")
        self.assertEqual(RISK.component("src/cli/serve/serve.cpp"), "src/cli/serve")
        self.assertEqual(RISK.component("src/cli/main.cpp"), "src/cli")
        self.assertEqual(RISK.component("src/models/qwen/hip/x.hip"), "src/models/qwen")
        self.assertEqual(RISK.component("include/gufo/ext/registry.hpp"), "include/gufo/ext")
        self.assertIsNone(RISK.component("tests/runtime/cache/store_test.cpp"))

    def test_code_excludes_tests_and_test_registration(self):
        self.assertTrue(RISK.is_code("src/runtime/cache/CMakeLists.txt"))
        self.assertFalse(RISK.is_code("CMakeLists.txt"))
        self.assertFalse(RISK.is_code("tests/runtime/cache/store_test.cpp"))
        self.assertFalse(RISK.is_code("src/models/inkling2/tests/cache/cache_test.cpp"))
        self.assertFalse(RISK.is_code("docs/install/README.md"))

    def test_auc(self):
        self.assertEqual(RISK.auc([3, 2, 1], [True, False, False]), 1.0)
        self.assertEqual(RISK.auc([1, 2, 3], [True, False, False]), 0.0)
        self.assertEqual(RISK.auc([1, 1], [True, False]), 0.5)
        self.assertIsNone(RISK.auc([1, 2], [True, True]))

    def test_fit_ranks_the_informative_feature(self):
        rows = [{"lines": n, "prior_fixes": 0, "followed_by_fix": n > 100}
                for n in range(10, 400, 10)]
        score = RISK.fit(rows)
        self.assertGreater(score({"lines": 300, "prior_fixes": 0}),
                           score({"lines": 20, "prior_fixes": 0}))

    def test_every_source_component_has_reviewed_checks(self):
        # If this fails, add the new directory to tools/ci/review-checks.json:
        # name its risks, or list it without a check if its tests suffice.
        table = json.loads(RISK.CHECKS.read_text())
        missing = [name for name in source_components(ROOT)
                   if not any(fnmatch.fnmatchcase(name + "/x", glob)
                              for entry in table["checks"] for glob in entry["paths"])]
        self.assertEqual(missing, [])

    def test_mirrored_tests_are_found(self):
        tests = RISK.cmake_tests(ROOT)
        found = RISK.component_tests(["src/runtime/cache", "src/formats/json"], tests)
        self.assertIn("cache_ledger_test", found["src/runtime/cache"])
        self.assertIn("json_test", found["src/formats/json"])

    def test_model_tests_are_found(self):
        # A model's tests live in src/models/<model>/tests/, registered by the
        # root CMakeLists (host libraries) or by the model's extension.cmake.
        tests = RISK.cmake_tests(ROOT)
        found = RISK.component_tests(["src/models/minimax_h3", "src/models/inkling2"], tests)
        self.assertIn("minimax_h3_runtime_test", found["src/models/minimax_h3"])
        self.assertIn("inkling2.text_lora", found["src/models/inkling2"])
        self.assertIn("inkling2.probe", found["src/models/inkling2"])

    def test_the_guide_selects_whole_suites(self):
        pattern = re.compile(RISK.test_filter(["http_server_test", "json_test"]))
        for name in ("json_test", "http_server_test.keeps a connection"):
            self.assertTrue(pattern.search(name), name)
        for name in ("json_test_more", "old_json_test"):
            self.assertFalse(pattern.search(name), name)
        guide = RISK.markdown({
            "level": "low", "percentile": 0, "backtest_auc": None, "history_prs": 0, "lines": 1, "median_lines": 1,
            "prior_fixes": 0, "median_prior_fixes": 0, "components": [], "tests": {"c": ["a_test", "b_test"]},
            "gpu_tests": ["b_test"], "crates": [], "untested": [], "checks": [], "obligations": [],
            "functional": [], "hot_files": []})
        self.assertIn(r"--preset cpu-test -R '^(a_test)(\.|$)'`", guide)
        self.assertIn(r"--preset gpu-full -R '^(b_test)(\.|$)'`", guide)

    def test_crates_of_changed_paths(self):
        crates = RISK.touched_crates(["src/protocol/chat_request/src/lib.rs",
                                      "src/runtime/constraint/json_grammar/src/lib.rs",
                                      "src/runtime/cache/store.cpp"], ROOT)
        self.assertEqual(crates, {"src/protocol/chat_request": {"gufo-chat-request"},
                                  "src/runtime/constraint": {"gufo-json-grammar"}})

    def test_include_graph_reaches_models(self):
        users = RISK.include_graph(ROOT)["src/runtime/hip"]
        self.assertIn("src/serving/text", users)
        self.assertNotIn("src/runtime/cache", users)  # the cache is built without HIP
        self.assertTrue(any(user.startswith("src/models/") for user in users))


@unittest.skipUnless(shutil.which("git"), "needs git")
class HistoryTest(unittest.TestCase):
    """SZZ and rename tracking on a scratch repository."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.time = 1_800_000_000
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        env = {"GIT_AUTHOR_DATE": f"{self.time} +0000", "GIT_COMMITTER_DATE": f"{self.time} +0000",
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:" + str(Path(shutil.which("git")).parent)}
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              capture_output=True, text=True, env=env).stdout

    def commit(self, subject, files, days=1, moves=()):
        self.time += days * RISK.DAY
        for old, new in moves:
            (self.root / new).parent.mkdir(parents=True, exist_ok=True)
            self.git("mv", old, new)
        for path, text in files.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", subject)
        return self.git("rev-parse", "HEAD").strip()

    def test_fix_blames_the_introducing_commit_after_a_move(self):
        body = "".join(f"int v{i} = {i};\n" for i in range(20))
        self.commit("feat: add store (#1)", {"src/core/store.cpp": body})
        bad = self.commit("feat: change store (#2)",
                          {"src/core/store.cpp": body.replace("v3 = 3", "v3 = 30")
                           .replace("v4 = 4", "v4 = 40").replace("v5 = 5", "v5 = 50")})
        self.commit("refactor: move (#3)", {}, moves=[("src/core/store.cpp",
                                                       "src/runtime/cache/store.cpp")])
        fixed = (self.root / "src/runtime/cache/store.cpp").read_text().replace("30", "3") \
            .replace("40", "4").replace("50", "5")
        self.commit("fix: restore values (#4)", {"src/runtime/cache/store.cpp": fixed})
        self.commit("docs: later (#5)", {"README.md": "x\n"}, days=40)
        history = RISK.History("HEAD", root=self.root)
        self.assertEqual(history.name("src/core/store.cpp"), "src/runtime/cache/store.cpp")
        blamed = history.blame_fixes()
        self.assertEqual(blamed[bad, "src/runtime/cache/store.cpp"], 3)
        self.assertEqual(sum(blamed.values()), 3)


if __name__ == "__main__":
    unittest.main()
