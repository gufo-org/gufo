#!/usr/bin/env python3
"""CPU-only coverage for tools/ci/check-benchmarks-fresh.py on throwaway repositories."""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_benchmarks_fresh", ROOT / "tools/ci/check-benchmarks-fresh.py")
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)

ISOLATED = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def bench(model, runs=None, category="llm", extra=(), suites=None):
    info = {"id": model, "category": category, "sources": [f"src/models/{model}/**", *extra], "max_context": 8192}
    return json.dumps({"schema": "gufo-benchmarks/2", "model": info,
                       "runs": runs or {}, "suites": suites or []}, indent=2) + "\n"


def result(run, **params):
    return {"engine": "gufo", "params": params, "status": "measured", "run": run}


class Repo:
    def __init__(self, path, init=True):
        self.path = path
        if init:
            self.git("init", "-q", "-b", "main")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.path), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def write(self, files):
        for name, text in files.items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)

    def commit(self, files, message="change"):
        self.write(files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.head()

    def head(self):
        """HEAD's commit, read from the loose ref: each git process is slow on Windows."""
        dot = self.path / ".git"
        ref = (dot / "HEAD").read_text().strip()
        loose = dot / ref.removeprefix("ref: ") if ref.startswith("ref: ") else None
        if loose is None:
            return ref
        return loose.read_text().strip() if loose.is_file() else self.git("rev-parse", "HEAD")


@unittest.skipUnless(shutil.which("git"), "needs git")
class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Build the base repository once; each test starts from a plain copy of it.
        patcher = mock.patch.dict(os.environ, ISOLATED)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        (cls.tmp / "template").mkdir()
        template = Repo(cls.tmp / "template")
        cls.base_commit = template.commit({
            "src/models/foo/foo.cpp": "int foo() { return 1; }\n",
            "src/models/foo/kernels/k.hip": "// kernel\n",
            "src/models/foo/tests/foo_test.cpp": "int main() {}\n",
            "src/models/bar/bar.cpp": '#include "gufo/core.h"\n',
            "src/models/tts/tts.cpp": "int tts();\n",
            "src/runtime/core/include/gufo/core.h": "int core();\n",
            "src/runtime/core/core.cpp": "int core() { return 0; }\n",
            "src/runtime/core/tts_hook.cpp": "int hook();\n",
            "docs/internal/models/foo/benchmarks.json": bench(
                "foo", {"gufo-old": {"engine": "gufo", "version": "0" * 40}}),
            "docs/internal/models/foo/artifacts/bench.json": "{}\n",
            "docs/internal/models/bar/benchmarks.json": bench("bar"),
            "docs/internal/models/tts/benchmarks.json": bench(
                "tts", category="tts", extra=["src/runtime/core/tts_hook.cpp"]),
            "docs/internal/models/baz/README.md": "# Baz\n",
        }, "base")
        template.git("checkout", "-q", "-b", "pr")
        cls.template = template.path

    def setUp(self):
        patcher = mock.patch.dict(os.environ, ISOLATED)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("GITHUB_STEP_SUMMARY", None)
        path = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.rmtree(path)
        shutil.copytree(self.template, path)
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        self.repo = Repo(path, init=False)
        self.base = self.base_commit

    def run_gate(self, title="perf(foo): faster", labels=(), base="main"):
        return GATE.evaluate(base, "HEAD", title, list(labels), self.repo.path)

    def direct(self, result):
        return {d["model"]: d["fresh"] for d in result["direct"]}

    def code(self, value):
        return self.repo.commit({"src/models/foo/foo.cpp": f"int foo() {{ return {value}; }}\n"})

    def add_run(self, rid, points=(("loading", {"model_variant": "default"}),), **run):
        """Commit a new gufo run of foo with a result at each (suite, params) point."""
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["runs"][rid] = {"engine": "gufo", "date": "2026-12-18", **run}
        suites = {s["id"]: s for s in doc["suites"]}
        for suite, params in points:
            target = suites.setdefault(suite, {"id": suite, "results": []})
            target["results"] = [r for r in target["results"] if r["params"] != params]
            target["results"].append(result(rid, **params))
        doc["suites"] = list(suites.values())
        return self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"},
                                "docs: measure")

    def set_headline(self, *points):
        """main's measured highlight points: the profile's highlights then show them."""
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["suites"] = [{"id": s, "results": [result("gufo-old", **p)]} for s, p in points]
        self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"},
                         "docs: measured on main")

    def test_titles_and_kernel_paths_select_the_gate(self):
        self.code(2)
        self.assertIsNone(self.run_gate("fix(foo): correct")["trigger"])
        self.assertIsNone(self.run_gate("feat(foo): add")["trigger"])
        self.assertIsNone(self.run_gate("not a conventional title")["trigger"])
        self.assertIsNone(self.run_gate("revert: perf(foo): faster")["trigger"])
        self.assertIsNotNone(self.run_gate("perf(foo)!: faster")["trigger"])
        self.repo.commit({"src/models/foo/kernels/k.hip": "// kernel 2\n"})
        why = self.run_gate("feat(foo): add")["trigger"]
        self.assertEqual(why["kernel_files"], ["src/models/foo/kernels/k.hip"])

    def test_unmeasured_direct_model_fails_until_escaped(self):
        self.code(2)
        result = self.run_gate()
        self.assertFalse(result["ok"])
        self.assertEqual(self.direct(result), {"foo": False})
        self.assertEqual(result["pending"], ["baz"])
        text = GATE.markdown(result)
        self.assertIn("model-bench.py --model foo --gufo result/bin/gufo run --target gufo", text)
        self.assertIn(GATE.ESCAPE_LABEL, text)
        self.assertTrue(self.run_gate(labels=[GATE.ESCAPE_LABEL])["ok"])

    def test_fix_text_follows_the_category_and_first_measurement(self):
        self.repo.commit({"src/models/tts/tts.cpp": "int tts(int);\n"})
        result = self.run_gate()
        self.assertIn("no Gufo measurement yet", result["direct"][0]["detail"])
        self.assertIn("--model tts record --input", GATE.markdown(result))

    def test_llm_without_bench_json_records(self):
        self.repo.commit({"src/models/bar/bar.cpp": "int bar();\n"})
        text = GATE.markdown(self.run_gate())
        self.assertIn("--model bar record --input", text)
        self.assertNotIn("--model bar --gufo result/bin/gufo run", text)

    def test_label_does_not_hide_unreadable_results(self):
        self.code(2)
        self.repo.commit({"docs/internal/models/bar/benchmarks.json": "{"})
        result = self.run_gate(labels=[GATE.ESCAPE_LABEL])
        self.assertFalse(result["ok"])
        self.assertIn("is not JSON", result["errors"][0])
        self.assertIn("FAIL", GATE.markdown(result))

    def test_run_with_patch_id_is_fresh_across_rebase(self):
        self.code(2)
        # model-bench measures the working copy, the gate the head commit.
        patch_id = GATE.bench.code_patch_id(self.repo.path, base="main")
        self.assertEqual(GATE.bench.code_patch_id(self.repo.path, "HEAD", "main"), patch_id)
        self.add_run("gufo-a", version="0" * 40, patch_id=patch_id)
        self.assertEqual(self.direct(self.run_gate()), {"foo": True})
        # main moves on; rebasing the pull request keeps the patch-id.
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"src/runtime/core/other.cpp": "int other();\n"}, "main moves")
        self.repo.git("checkout", "-q", "pr")
        self.repo.git("rebase", "-q", "main")
        self.assertTrue(self.run_gate()["ok"])
        self.code(3)
        result = self.run_gate()
        self.assertFalse(result["ok"])
        self.assertIn("stale", result["direct"][0]["detail"])

    def test_fresh_runs_must_cover_the_highlights(self):
        depth0, c8 = ("single-ar", {"depth": 0}), ("multi-ar", {"concurrency": 8})
        self.set_headline(depth0, c8)  # depth 4,096 is a canonical point too, but unmeasured
        code = self.code(2)
        # A fresh run of an unrelated suite does not re-measure the headline numbers.
        self.add_run("gufo-load", version=code)
        result = self.run_gate()
        self.assertFalse(result["ok"])
        detail = result["direct"][0]["detail"]
        self.assertIn("no fresh result covers `single-ar[depth=0]`, `multi-ar[concurrency=8]`", detail)
        self.assertIn("covering every measured point of its highlights", GATE.markdown(result))
        self.add_run("gufo-single", points=[depth0], version=code)
        self.assertIn("covers `multi-ar[concurrency=8]` (needs 2", self.run_gate()["direct"][0]["detail"])
        # Fresh runs together cover the highlights.
        self.add_run("gufo-multi", points=[c8], version=code)
        result = self.run_gate()
        self.assertTrue(result["ok"])
        self.assertIn("re-measures `single-ar[depth=0]`, `multi-ar[concurrency=8]`", result["direct"][0]["detail"])
        # A result left from main's run does not count.
        self.code(3)
        self.add_run("gufo-new", points=[depth0], patch_id=GATE.bench.code_patch_id(self.repo.path, "HEAD", "main"))
        self.assertFalse(self.run_gate()["ok"])

    def test_deep_highlight_points_are_left_to_campaigns(self):
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["model"]["max_context"] = 1048576
        doc["suites"] = [{"id": "single-ar", "results": [result("gufo-old", depth=d) for d in (0, 131072, 262144)]}]
        self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"})
        code = self.code(2)
        self.add_run("gufo-pr", points=[("single-ar", {"depth": 0}), ("single-ar", {"depth": 131072})], version=code)
        gate = self.run_gate()
        self.assertTrue(gate["ok"], gate["direct"][0]["detail"])
        self.assertNotIn("262144", gate["direct"][0]["detail"])

    def test_without_measured_highlights_one_required_suite_is_enough(self):
        code = self.code(2)
        self.add_run("gufo-other", points=[("profile", {"depth": 0})], version=code)
        result = self.run_gate()
        self.assertFalse(result["ok"])
        self.assertIn("no fresh result covers `one of single-ar, multi-ar, loading, memory`",
                      result["direct"][0]["detail"])
        self.add_run("gufo-ar", points=[("single-ar-q4", {"depth": 0})], version=code)
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["model"]["variants"] = {"q4": {"label": "Q4"}}
        for suite in doc["suites"]:
            suite["variant"] = "q4" if suite["id"] == "single-ar-q4" else suite.get("variant")
        self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"})
        result = self.run_gate()
        self.assertTrue(result["ok"])
        # Its measured point is now a highlight (the default variant's suite stands for single-ar).
        self.assertIn("re-measures `single-ar-q4[depth=0]`", result["direct"][0]["detail"])

    def test_a_fresh_run_on_any_platform_counts_and_is_named(self):
        code = self.code(2)
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["hosts"] = {"titan": {"gpuArchitecture": "gfx1151", "platform": "Gorgon Halo"}}
        self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"})
        self.add_run("gufo-titan", version=code, host="titan")
        result = self.run_gate()
        self.assertTrue(result["ok"])
        self.assertIn("run `gufo-titan` (Gorgon Halo) measured", result["direct"][0]["detail"])

    def test_an_unmeasured_fresh_cell_does_not_count(self):
        self.set_headline(("single-ar", {"depth": 0}))
        code = self.code(2)
        path = self.repo.path / "docs/internal/models/foo/benchmarks.json"
        doc = json.loads(path.read_text())
        doc["hosts"] = {"titan": {"gpuArchitecture": "gfx1151", "platform": "Gorgon Halo"}}
        doc["runs"]["gufo-titan"] = {"engine": "gufo", "date": "2026-12-18", "version": code, "host": "titan"}
        # Another platform could not run the cell: the default platform's number stays stale.
        doc["suites"][0]["results"].append(dict(result("gufo-titan", depth=0), status="unsupported"))
        self.repo.commit({"docs/internal/models/foo/benchmarks.json": json.dumps(doc, indent=2) + "\n"})
        self.assertFalse(self.run_gate()["ok"])

    def test_overwritten_run_id_counts_as_new(self):
        code = self.code(2)
        self.add_run("gufo-old", version=code)
        self.assertTrue(self.run_gate()["ok"])

    def test_run_at_last_code_commit_is_fresh(self):
        code = self.code(2)
        self.add_run("gufo-b", version=code)
        self.repo.commit({"docs/internal/models/foo/README.md": "notes\n",
                          ".github/workflows/x.yml": "on: push\n",
                          "tools/ci/x.py": "pass\n"}, "not measured")
        self.assertTrue(self.run_gate()["ok"])
        self.add_run("gufo-c", version=code, dirty=True)
        self.code(3)
        result = self.run_gate()
        self.assertFalse(result["ok"])
        self.assertIn("1 later code commit", result["direct"][0]["detail"])
        self.assertIn("dirty working copy", result["direct"][0]["detail"])
        # A run copied from main is not a measurement of this pull request.
        self.repo.git("reset", "-q", "--hard", "main")
        self.code(2)
        self.add_run("gufo-d", version=self.base)
        self.assertFalse(self.run_gate()["ok"])

    def test_merging_main_keeps_a_version_run_fresh(self):
        code = self.code(2)
        self.add_run("gufo-e", version=code)
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"src/runtime/core/core.cpp": "int core() { return 9; }\n"}, "main code")
        self.repo.git("checkout", "-q", "pr")
        self.repo.git("merge", "-q", "--no-edit", "main")
        self.assertTrue(self.run_gate()["ok"])
        # An edit made inside a merge changes code against both parents.
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"src/runtime/core/more.cpp": "int more();\n"}, "main again")
        self.repo.git("checkout", "-q", "pr")
        self.repo.git("merge", "-q", "--no-commit", "main")
        self.repo.write({"src/runtime/core/more.cpp": "int more(int);\n"})
        self.repo.git("commit", "-q", "-am", "evil merge")
        self.assertFalse(self.run_gate()["ok"])
        # A run measured at that merge counts.
        self.add_run("gufo-f", version=self.repo.git("rev-parse", "HEAD"))
        self.assertTrue(self.run_gate()["ok"])

    def test_nearby_and_including_models_are_advisory(self):
        self.repo.commit({"src/runtime/core/core.cpp": "int core() { return 1; }\n"})
        result = self.run_gate()
        self.assertTrue(result["ok"])
        self.assertEqual(result["direct"], [])
        self.assertEqual([(d["model"], d["through"]) for d in result["nearby"]],
                         [("tts", ["src/runtime/core"])])
        self.assertEqual(result["including"], 1)  # bar includes gufo/core.h
        self.assertIn("1 more model(s) include", GATE.markdown(result))

    def test_unclaimed_model_sources_fail(self):
        self.repo.commit({"src/models/qux/qux.cpp": "int qux();\n"})
        result = self.run_gate()
        self.assertFalse(result["ok"])
        self.assertEqual(self.direct(result), {"src/models/qux": False})
        self.assertIn("needs one whose `model.sources`", result["direct"][0]["detail"])

    def test_unmeasured_paths_do_not_count(self):
        self.repo.commit({"src/models/foo/tests/foo_test.cpp": "int main() { return 0; }\n",
                          "src/models/foo/README.md": "notes\n",
                          "src/models/foo/functional/suite.json": "{}\n",
                          "src/models/foo/reference/oracle.py": "pass\n",
                          "src/models/foo/tools/probe.cpp": "int main() { return 0; }\n",
                          "tools/ci/check.py": "pass\n"})
        result = self.run_gate()
        self.assertTrue(result["ok"])
        self.assertEqual(result["direct"], [])
        self.assertIsNone(result["patch_id"])

    def test_cli_writes_the_step_summary(self):
        self.code(2)
        summary = self.repo.path.parent / (self.repo.path.name + "-summary.md")
        self.addCleanup(lambda: summary.unlink(missing_ok=True))
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}), \
                contextlib.redirect_stdout(io.StringIO()):
            code = GATE.main(["--repo", str(self.repo.path), "--base", "main", "--head", "HEAD",
                              "--title", "perf(foo): faster", "--labels", "[]"])
        self.assertEqual(code, 1)
        self.assertIn("FAIL", summary.read_text())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            GATE.main(["--repo", str(self.repo.path), "--base", "main", "--print-patch-id"])
        self.assertEqual(out.getvalue().strip(),
                         GATE.bench.code_patch_id(self.repo.path, "HEAD", "main"))

    def test_release_applies_whatever_the_title(self):
        self.code(2)
        self.assertIsNone(self.run_gate("chore(main): release 1.2.3")["trigger"])
        result = GATE.evaluate("main", "HEAD", "chore(main): release 1.2.3", [], self.repo.path,
                               release=True)
        self.assertEqual(result["trigger"]["reason"], "the release pull request")
        self.assertFalse(result["ok"])
        self.assertTrue(GATE.evaluate("main", "HEAD", "chore(main): release 1.2.3",
                                      [GATE.ESCAPE_LABEL], self.repo.path, release=True)["ok"])

    def test_advisory_reports_but_passes(self):
        self.code(2)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}), contextlib.redirect_stdout(out):
            code = GATE.main(["--repo", str(self.repo.path), "--base", "main", "--head", "HEAD",
                              "--title", "perf(foo): faster", "--labels", "[]", "--advisory"])
        self.assertEqual(code, 0)
        self.assertIn("Advisory: only the release pull request", out.getvalue())
        self.assertIn("NOT FRESH (advisory", out.getvalue())
        self.assertIn("model-bench.py --model foo", out.getvalue())


    def test_changes_without_effect_are_listed_but_not_counted(self):
        self.repo.commit({"src/models/foo/kernels/k.hip": "// a better comment\n"})
        result = self.run_gate()
        self.assertEqual(self.direct(result), {})
        self.assertEqual(result["unchanged"], ["src/models/foo/kernels/k.hip"])
        self.assertTrue(result["ok"])
        self.assertIn("Not counted", GATE.markdown(result))
        self.code(2)
        result = self.run_gate()
        self.assertEqual(self.direct(result), {"foo": False})
        self.assertEqual(result["direct"][0]["files"], ["src/models/foo/foo.cpp"])

    def test_added_and_deleted_files_count(self):
        self.repo.commit({"src/models/foo/new.hpp": "// only a comment\n"})
        self.assertEqual(self.direct(self.run_gate()), {"foo": False})
        (self.repo.path / "src/models/bar/bar.cpp").unlink()
        self.repo.commit({})
        self.assertEqual(self.direct(self.run_gate()), {"foo": False, "bar": False})


class ContentTest(unittest.TestCase):
    """Both directions matter, but a missed change is the worse mistake."""

    def check(self, path, before, after, same):
        with self.subTest(path=path, before=before, after=after):
            self.assertIs(GATE.CONTENT.same_content(path, before.encode(), after.encode()), same)

    def test_cpp(self):
        for before, after in [("int a; // x\n", "int a;\n"), ("/* x\n y */ f();\n", "f();\n"),
                              ("  f( a );\n\n", "f( a );\n"), ("f();\r\n", "f();\n"),
                              ("int a = 1'000; // it's\n", "int a = 1'000; // its\n")]:
            self.check("a.cpp", before, after, True)
        for before, after in [("a + ++b;", "a++ + b;"), ('s = "a  b";', 's = "a b";'),
                              ('s = "http://a";', 's = "http://b";'), ('s = R"(// a)";', 's = R"(// b)";'),
                              ("#define A\nf();", "#define A f();"), ("c = '\"'; // \"\n g();", "c = '\"'; h();"),
                              ("// x \\\n f();\n", "// x\n f();\n"), ("x = 1'0; f('a');", "x = 1'0; f('b');"),
                              ("a /* x */ b", "ab")]:
            self.check("a.hip", before, after, False)

    def test_cmake(self):
        for before, after in [
                ("add_library(a b.cpp) # x\n", "add_library(a b.cpp)\n"),
                ("f(a)\nset_tests_properties(t PROPERTIES LABELS cpu)\ng(b)", "f(a)\ng(b)"),
                ("add_test(NAME a COMMAND a)\n", "add_test(NAME a COMMAND $<IF:$<CONFIG:Debug>,(b),c>)\n")]:
            self.check("extension.cmake", before, after, True)
        for before, after in [
                ("target_compile_options(a PRIVATE -O3)", "target_compile_options(a PRIVATE -O2)"),
                ("f(-a -b)", "f(-a-b)"), ('f("a  b")', 'f("a b")'), ("f([[# a]])", "f([[# b]])"),
                ("set(x add_test a)", "set(x add_test b)"), ("add_test(a) f(b)", "add_test(a) f(c)"),
                ("f(a", "f(a #x\n")]:
            self.check("CMakeLists.txt", before, after, False)

    def test_manifests(self):
        base = {"name": "a", "tests": [1], "targets": {"a": 1}}
        for change, same in [({"tests": []}, True), ({"docs": {}}, True), ({"targets": {"a": True}}, False),
                             ({"unknown": 1}, False)]:
            self.check("extension.json", json.dumps(base), json.dumps(base | change), same)
        self.check("other.json", "{}", "{ }", False)
        self.check("extension.json", '{"a": 1, "a": 2}', '{"a": 2, "a": 2}', False)
        self.check("extension.json", "{", "{ ", False)

    def test_unknown_types_and_encodings_count(self):
        self.check("a.py", "a = 1  # x\n", "a = 1\n", False)
        self.assertFalse(GATE.CONTENT.same_content("a.cpp", b"\xff//a", b"\xff//b"))


class GlobTest(unittest.TestCase):
    def test_glob_semantics(self):
        match = GATE.matcher(["src/**/*.hip", "src/models/*/hip/**"])
        self.assertTrue(match("src/a.hip"))
        self.assertTrue(match("src/x/y/a.hip"))
        self.assertTrue(match("src/models/m/hip/deep/k.cpp"))
        self.assertFalse(match("src/models/m/n/hip/k.cpp"))
        self.assertFalse(match("src/a.hip.cpp"))
        self.assertFalse(match("tools/a.hip"))


class RepositoryTest(unittest.TestCase):
    def test_kernel_paths_cover_the_tree(self):
        table = json.loads(GATE.KERNEL_PATHS.read_text())
        # Walk the tree rather than Git so the check also runs on a source copy.
        tracked = [p.relative_to(ROOT).as_posix() for top in ("src", "include")
                   for p in (ROOT / top).rglob("*") if p.is_file()]
        kernel = GATE.matcher(table["paths"])
        kernels = [p for p in tracked if "/tests/" not in p and (
            ".hip" in Path(p).suffixes or (Path(p).suffix in {".cpp", ".hpp", ".h", ".cuh"}
                                           and re.search(rb"__global__", (ROOT / p).read_bytes())))]
        self.assertTrue(kernels)
        self.assertEqual([p for p in kernels if not kernel(p)], [])
        dirs = {Path(p).parent.as_posix() for p in tracked}
        for glob in table["paths"]:
            literal = glob.split("*", 1)[0].rsplit("/", 1)[0]
            with self.subTest(glob=glob):
                self.assertTrue(any(d == literal or d.startswith(literal + "/") for d in dirs))


if __name__ == "__main__":
    unittest.main()
