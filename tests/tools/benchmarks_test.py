#!/usr/bin/env python3
"""benchmarks.json: registry, validator (against the JSON Schema when jsonschema exists), render, store."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import benchmarks as bench  # noqa: E402
from gufo.model_bench import store  # noqa: E402
from gufo.model_bench.config import load_config  # noqa: E402

try:
    import jsonschema
except ImportError:  # hosted checks have no jsonschema
    jsonschema = None

REGISTRY = bench.load_registry()
SCHEMA = json.loads(bench.schema_path().read_text(encoding="utf-8"))
MODELS = sorted((ROOT / "docs" / "internal" / "models").glob("*/benchmarks.json"))
HOST = "f" * 64


def minimal() -> dict:
    """A valid one-suite document of the llm profile."""
    run = {"engine": "gufo", "version": "a" * 40, "date": "2026-12-01", "host": HOST}
    suites = []
    for suite_id, axis, value, metric in (("single-ar", "depth", 0, "decode_tok_s"),
                                          ("multi-ar", "concurrency", 1, "aggregate_decode_tok_s"),
                                          ("loading", "model_variant", "default", "load_ready_s"),
                                          ("memory", "workload", "pp2048", "peak_device_memory_bytes")):
        suites.append({"id": suite_id, "title": suite_id, "fixed": {}, "axes": [axis], "metrics": [metric],
                       "compare": "llama.cpp", "results": [
                           {"engine": "gufo", "params": {axis: value}, "status": "measured", "run": "r1",
                            "metrics": {metric: {"value": 10.0, "sd": None, "n": 1}}},
                           {"engine": "llama.cpp", "params": {axis: value}, "status": "todo"}]})
    return {
        "schema": "gufo-benchmarks/1",
        "model": {"id": "demo", "name": "Demo", "category": "llm", "summary": "A demo.",
                  "sources": ["src/models/demo/**"], "variants": {"default": {"label": "Q4"}},
                  "highlights": [{"suite": "single-ar", "params": {"depth": 0}, "metric": "decode_tok_s",
                                  "label": "Decode"}]},
        "hosts": {HOST: {"gpuArchitecture": "gfx1151"}},
        "engines": {"gufo": {"name": "Gufo", "role": "subject"},
                    "llama.cpp": {"name": "llama.cpp", "role": "reference"}},
        "runs": {"r1": run},
        "suites": suites,
    }


def schema_errors(document: dict) -> list[str]:
    validator = jsonschema.Draft202012Validator(SCHEMA)
    return [error.message for error in validator.iter_errors(document)]


class RegistryTest(unittest.TestCase):
    def test_registry_is_valid(self):
        self.assertEqual(bench.validate_registry(REGISTRY), [])

    def test_every_category_has_a_profile(self):
        self.assertEqual(set(REGISTRY["profiles"]),
                         {"llm", "embedding", "reranker", "asr", "tts", "music", "image", "video", "3d"})

    def test_profile_hints_name_required_suites(self):
        for key, profile in REGISTRY["profiles"].items():
            self.assertTrue(set(profile["required"]) <= set(profile.get("suites", {})), key)


class ValidateTest(unittest.TestCase):
    def test_model_files_are_valid(self):
        self.assertTrue(MODELS)
        for path in MODELS:
            document = bench.load(path)
            with self.subTest(model=path.parent.name):
                self.assertEqual(bench.validate(document, REGISTRY, model_dir=path.parent.name, in_tree=True), [])
                if jsonschema is not None:
                    self.assertEqual(schema_errors(document), [])

    def test_minimal_document_is_valid(self):
        document = minimal()
        self.assertEqual(bench.validate(document, REGISTRY), [])
        if jsonschema is not None:
            self.assertEqual(schema_errors(document), [])

    def assert_rejected(self, mutate, fragment: str, schema_too: bool = True):
        document = minimal()
        mutate(document)
        problems = bench.validate(document, REGISTRY)
        self.assertTrue(any(fragment in p for p in problems), problems)
        if schema_too and jsonschema is not None:
            self.assertTrue(schema_errors(document), "the JSON Schema accepted what the validator rejects")

    def test_schema_level_rules_agree(self):
        result = lambda d: d["suites"][0]["results"][0]  # noqa: E731
        cases = [
            (lambda d: d.update(schema="gufo-benchmarks/2"), "schema"),
            (lambda d: result(d).pop("run"), "need a known run"),
            (lambda d: d["suites"][0]["results"][1].update(run="r1"), "carry no run"),
            (lambda d: result(d)["metrics"]["decode_tok_s"].update(value=None), "null value"),
            (lambda d: result(d).update(status="done"), "status"),
            (lambda d: d["runs"]["r1"].update(date="2026-12"), "ISO date"),
            (lambda d: d["runs"]["r1"].update(patch_id="xyz"), "patch_id"),
            (lambda d: d["model"].pop("summary"), "model.summary"),
            (lambda d: d["engines"]["gufo"].update(role="owner"), "role"),
            (lambda d: d["suites"][0].update(metrics=[]), "metrics"),
            (lambda d: d["model"].update(notes="text"), "model.notes"),
            (lambda d: d["model"].update(highlights=None), "model.highlights"),
        ]
        for mutate, fragment in cases:
            with self.subTest(fragment=fragment):
                self.assert_rejected(mutate, fragment)

    def test_reference_rules(self):
        result = lambda d: d["suites"][0]["results"][0]  # noqa: E731
        cases = [
            (lambda d: d["suites"][0].update(metrics=["decode_tok_s", "no_such_metric"]), "unknown metric"),
            (lambda d: d["suites"][0].update(axes=["depth", "concurrency"]), "must equal the suite axes"),
            (lambda d: d["suites"][0]["results"].append(copy.deepcopy(result(d))), "duplicate result"),
            (lambda d: result(d).update(run="r9"), "known run"),
            (lambda d: d["runs"]["r1"].update(host="0" * 64), "unknown host"),
            (lambda d: d["suites"][0].update(compare="vllm"), "unknown engine"),
            (lambda d: d["suites"][0].update(variant="q8"), "unknown variant"),
            (lambda d: d["suites"].pop(), "requires suite 'memory'"),
            (lambda d: d["model"].update(category="speech"), "unknown profile"),
            (lambda d: result(d).update(params={"depth": "0"}), "must be a integer"),
            (lambda d: d["suites"][0].update(fixed={"concurrency": 1.5}), "must be a integer"),
            (lambda d: result(d)["metrics"].pop("decode_tok_s"), "need every suite metric"),
            (lambda d: d["model"]["highlights"][0].update(params={"depth": 4096}), "no result"),
            (lambda d: d["model"].pop("sources"), "model.sources"),
            (lambda d: d["runs"].update(r2=dict(d["runs"]["r1"])), "runs.r2: no result references it"),
            (lambda d: d["hosts"].update({"0" * 64: {"gpuArchitecture": "gfx1150"}}), "no run references it"),
        ]
        for mutate, fragment in cases:
            with self.subTest(fragment=fragment):
                self.assert_rejected(mutate, fragment, schema_too=False)

    def test_in_tree_rules(self):
        document = minimal()
        document["model"].update(sources=[], summary="TODO: what this model is")
        self.assertEqual(bench.validate(document, REGISTRY), [])
        problems = bench.validate(document, REGISTRY, in_tree=True)
        self.assertTrue(any(p.startswith("model.sources") for p in problems), problems)
        self.assertTrue(any(p.startswith("model.summary") for p in problems), problems)

    def test_unsupported_result_may_name_its_run(self):
        document = minimal()
        document["runs"]["r2"] = dict(document["runs"]["r1"], engine="llama.cpp", version="b1")
        document["suites"][0]["results"][1] = {"engine": "llama.cpp", "params": {"depth": 0},
                                               "status": "unsupported", "reason": "cannot load", "run": "r2"}
        self.assertEqual(bench.validate(document, REGISTRY), [])
        if jsonschema is not None:
            self.assertEqual(schema_errors(document), [])
        bench.prune(document)
        self.assertIn("r2", document["runs"])

    def test_malformed_documents_are_reported_not_raised(self):
        """Every type mutation of every node of a real file yields problems, never an exception."""
        path = min(MODELS, key=lambda p: p.stat().st_size)
        source = bench.load(path)
        for suite in source["suites"]:  # a few results per suite keep the test fast
            suite["results"] = [{k: v for k, v in r.items() if k != "evidence"} for r in suite["results"][:2]]
        bench.prune(source)
        replacements = (None, 1, "x", [], {}, [1], {"a": 1})

        def paths(node, prefix=()):
            yield prefix
            if isinstance(node, dict):
                for key, value in node.items():
                    yield from paths(value, prefix + (key,))
            elif isinstance(node, list):
                for index, value in enumerate(node[:2]):
                    yield from paths(value, prefix + (index,))

        checked = 0
        for node in paths(source):
            if not node:
                continue
            for replacement in replacements:
                document = copy.deepcopy(source)
                parent = document
                for key in node[:-1]:
                    parent = parent[key]
                parent[node[-1]] = copy.deepcopy(replacement)
                try:
                    bench.validate(document, REGISTRY, model_dir=path.parent.name, in_tree=True)
                except Exception as error:  # noqa: BLE001
                    self.fail(f"{'.'.join(map(str, node))} = {replacement!r}: {type(error).__name__}: {error}")
                checked += 1
        self.assertGreater(checked, 100)

    def test_extension_files_carry_no_sources(self):
        document = minimal()
        document["model"].pop("sources")
        self.assertEqual(bench.validate(document, REGISTRY, require_sources=False), [])

    def test_unsupported_metric_may_be_null(self):
        document = minimal()
        document["suites"][0]["results"][0]["metrics"]["decode_tok_s"] = {"value": None, "status": "unsupported"}
        self.assertEqual(bench.validate(document, REGISTRY), [])

    def test_variant_suites_meet_a_requirement(self):
        document = minimal()
        document["model"]["variants"]["q8"] = {"label": "Q8"}
        memory = document["suites"][3]
        memory.update(id="memory-q8", variant="q8")
        self.assertEqual(bench.validate(document, REGISTRY), [])
        memory.pop("variant")
        self.assertTrue(any("requires suite 'memory'" in p for p in bench.validate(document, REGISTRY)))

    def test_todo_required_suites_are_reported(self):
        document = minimal()
        document["suites"][1]["results"] = [document["suites"][1]["results"][1]]
        self.assertEqual(bench.todo_required_suites(document, REGISTRY), ["multi-ar"])


class RenderTest(unittest.TestCase):
    def test_generic_table(self):
        document = minimal()
        suite = document["suites"][2]
        suite["results"][1] = {"engine": "llama.cpp", "params": {"model_variant": "default"}, "status": "measured",
                               "run": "r2", "metrics": {"load_ready_s": {"value": 20.0}}}
        document["runs"]["r2"] = dict(document["runs"]["r1"], engine="llama.cpp", version="b1")
        self.assertEqual(bench.render_suite(document, REGISTRY, suite),
                         "| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |\n"
                         "| --- | ---: | ---: | ---: |\n"
                         "| Q4 | 10.00 | 20.00 | +100.0% |\n")

    def test_unsupported_and_todo_cells(self):
        document = minimal()
        suite = document["suites"][0]
        text = bench.render_suite(document, REGISTRY, suite)
        self.assertIn("| 0 | 10.00 | TODO | TODO |", text)
        suite["results"][1] = {"engine": "llama.cpp", "params": {"depth": 0}, "status": "unsupported",
                               "reason": "cannot load"}
        self.assertIn("| 0 | 10.00 | N/A | N/A |", bench.render_suite(document, REGISTRY, suite))

    def test_document_markers(self):
        document = minimal()
        markdown = "x\n<!-- bench:single-ar -->\nold\n<!-- /bench -->\n<!-- bench:other -->\nkeep\n<!-- /bench -->\n"
        updated, rendered = bench.render_document(document, REGISTRY, markdown)
        self.assertEqual(rendered, ["single-ar"])
        self.assertIn("keep", updated)
        self.assertNotIn("old", updated)
        self.assertEqual(bench.render_document(document, REGISTRY, updated)[0], updated)


class StoreTest(unittest.TestCase):
    def test_table_rows_round_trip(self):
        config = load_config(ROOT, "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            table = config.table("single-dflash2-q4").workload_tables()[1]
            artifact = {"artifactType": "model-bench-table", "schemaVersion": 1, "table": table.id,
                        "target": "gufo", "mode": "dflash2", "measuredOn": "2026-12-01",
                        "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                        "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "schemaVersion": "1.0.0"},
                                        "fingerprintId": HOST, "schemaVersion": "1.0.0"},
                        "server": {"command": ["gufo", "serve"]}, "notes": ["n"],
                        "rows": {"0": {"pp": 1.5, "pp_sd": None, "tg": 2.5, "tg_sd": 0.1, "samples": 3,
                                       "counts": [{"cache_n": 0}], "workload": "repetition"}}}
            with redirect_stdout(io.StringIO()):
                store.save_table(config, table, "gufo", copy.deepcopy(artifact), patch_id="c" * 40)
            self.assertTrue(store.same_json(store.legacy_artifact(config, table, "gufo"), artifact))
            document = bench.load(Path(directory) / "benchmarks.json")
            result = store.find_suite(document, "single-dflash2-q4")["results"][0]
            self.assertEqual(result["params"], {"depth": 0, "workload": "repetitive"})
            self.assertEqual(result["metrics"]["decode_tok_s"], {"value": 2.5, "sd": 0.1, "n": 3})
            self.assertEqual(result["evidence"]["counts"], [{"cache_n": 0}])
            run = document["runs"][result["run"]]
            self.assertEqual((run["version"], run["patch_id"], run["build"]), ("b" * 40, "c" * 40, "nix-release"))

    def memory_artifact(self, row: dict) -> dict:
        return {"artifactType": "model-bench-table", "schemaVersion": 1, "table": "memory-q4", "target": "gufo",
                "mode": None, "measuredOn": "2026-12-01",
                "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "schemaVersion": "1.0.0"},
                                "fingerprintId": HOST, "schemaVersion": "1.0.0"},
                "server": {"command": ["gufo", "serve"]}, "notes": [], "rows": {"pp2048 + tg128": row}}

    def test_memory_rows_store_bytes(self):
        config = load_config(ROOT, "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            table = config.table("memory-q4")
            artifact = self.memory_artifact({"gib": 23.45, "samples": 1, "command": "gufo serve"})
            with redirect_stdout(io.StringIO()):
                store.save_table(config, table, "gufo", copy.deepcopy(artifact))
            result = store.find_suite(store.load(config), "memory-q4")["results"][0]
            self.assertEqual(result["metrics"]["peak_device_memory_bytes"]["value"], 23.45 * 2 ** 30)
            self.assertNotIn("evidence", result)  # the row's command is the run's: not repeated
            rebuilt = store.legacy_artifact(config, table, "gufo")
            self.assertEqual(rebuilt["rows"]["pp2048 + tg128"], {"gib": 23.45, "samples": 1})

    def test_declarations_repeat_and_refuse_measured(self):
        config = load_config(ROOT, "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            table = config.table("memory-q4")
            with redirect_stdout(io.StringIO()):
                document = store.document_for_write(config)
            store.declare_unavailable(config, document, table, {"*": "first"})
            store.declare_unavailable(config, document, table, {"*": "second"})
            results = store.find_suite(document, "memory-q4")["results"]
            self.assertEqual([r["reason"] for r in results], ["second", "second"])
            results[0].update(status="measured")
            with self.assertRaises(SystemExit):
                store.declare_unavailable(config, document, table, {"*": "third"})

    def test_latest_run_is_the_most_recent(self):
        run = {"engine": "gufo", "version": "a", "host": HOST}
        document = {"runs": {"old": dict(run, date="2026-12-01"), "new": dict(run, date="2026-12-01"),
                             "older": dict(run, date="2026-11-01")}}
        results = [{"run": "new"}, {"run": "old"}, {"run": "older"}]
        self.assertEqual(store._latest_run(document, results)[0], "new")
        self.assertEqual(store._latest_run(document, list(reversed(results)))[0], "new")
        document["runs"]["older"]["date"] = "2026-12-02"
        self.assertEqual(store._latest_run(document, results)[0], "older")

    def test_markers_without_results_fail(self):
        spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "schemas").mkdir()
            (root / "schemas" / "benchmark-metrics.json").write_text(json.dumps(REGISTRY))
            (root / "tools").symlink_to(ROOT / "tools")
            model = root / "docs" / "internal" / "models" / "demo"
            model.mkdir(parents=True)
            (model / "BENCHMARKS.md").write_text("<!-- bench:single-ar -->\n<!-- /bench -->\n")
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(module.main(["--root", str(root)]), 1)
            self.assertIn("no benchmarks.json", output.getvalue())

    def test_migrated_render_matches_tables(self):
        spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(["--root", str(ROOT)]), 0)


class PatchIdTest(unittest.TestCase):
    def git(self, root: Path, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout

    def test_code_patch_id_ignores_docs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.git(root, "init", "-q", "-b", "main")
            self.git(root, "config", "user.email", "t@example.com")
            self.git(root, "config", "user.name", "t")
            self.git(root, "config", "commit.gpgsign", "false")
            (root / "docs").mkdir()
            (root / "src.cpp").write_text("int a;\n")
            (root / "docs" / "x.md").write_text("a\n")
            self.git(root, "add", ".")
            self.git(root, "commit", "-qm", "base")
            base = self.git(root, "rev-parse", "HEAD").strip()
            (root / "docs" / "x.md").write_text("b\n")
            self.git(root, "commit", "-qam", "docs")
            self.assertIsNone(bench.code_patch_id(root, "HEAD", base))
            (root / "src.cpp").write_text("int b;\n")
            self.git(root, "commit", "-qam", "code")
            diff = subprocess.run(["git", "diff", f"{base}...HEAD", "--", ".", ":(exclude)docs"], cwd=root,
                                  check=True, capture_output=True).stdout
            expected = subprocess.run(["git", "patch-id", "--stable"], cwd=root, input=diff, check=True,
                                      capture_output=True).stdout.decode().split()[0]
            self.assertEqual(bench.code_patch_id(root, "HEAD", base), expected)


if __name__ == "__main__":
    unittest.main()
