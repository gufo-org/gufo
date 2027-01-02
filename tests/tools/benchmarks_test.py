#!/usr/bin/env python3
"""benchmarks.json: registry, validator (against the JSON Schema when jsonschema exists), render, store."""

from __future__ import annotations

import copy
import http.server
import importlib.util
import io
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import benchmarks as bench  # noqa: E402
from gufo.benchmarks.record import RecordError  # noqa: E402
from gufo.model_bench import store  # noqa: E402
from gufo.model_bench.config import load_config  # noqa: E402

try:
    import jsonschema
except ImportError:  # hosted checks have no jsonschema
    jsonschema = None

REGISTRY = bench.load_registry()
SCHEMA = json.loads(bench.schema_path().read_text(encoding="utf-8"))
# Gufo's own models, and the Loom packages its loom extension serves.
MODELS = sorted(p for d in ("models", "loom") for p in (ROOT / "docs" / "internal" / d).glob("*/benchmarks.json"))
HOST = "f" * 64
CPU = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"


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
        "schema": "gufo-benchmarks/2",
        "model": {"id": "demo", "name": "Demo", "category": "llm", "summary": "A demo.", "max_context": 40960,
                  "sources": ["src/models/demo/**"], "variants": {"default": {"label": "Q4"}}},
        "hosts": {HOST: {"gpuArchitecture": "gfx1151", "cpuModel": CPU, "platform": "Strix Halo"}},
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
                         {"llm", "embedding", "reranker", "decision", "asr", "tts", "music", "image", "video", "3d"})

    def test_peak_memory_uses_the_subject_on_the_default_platform(self):
        document = json.loads((ROOT / "docs/internal/models/qwen3.8-flash-next/benchmarks.json").read_text(encoding="utf-8"))
        low, high = bench.peak_memory_range(document)
        suite = next(s for s in document["suites"] if s["id"] == "memory")
        expected = [r["metrics"]["peak_device_memory_bytes"]["value"] for r in suite["results"]
                    if r["engine"] == "gufo" and bench.result_platform(document, r) == bench.default_platform(document)]
        self.assertEqual((low, high), (min(expected), max(expected)))
        suite["results"] = [{"engine": "gufo", "params": r["params"], "status": "todo", "reason": "Not measured yet."}
                            for r in suite["results"] if r["engine"] == "gufo"]
        self.assertIsNone(bench.peak_memory_range(document))

    def test_every_in_tree_model_names_a_known_class(self):
        for path in sorted((ROOT / "docs/internal/models").glob("*/benchmarks.json")):
            model = json.loads(path.read_text(encoding="utf-8"))["model"]
            with self.subTest(model=model["id"]):
                if model["id"] != "loom":  # its packages span classes
                    self.assertIn(model.get("class"), REGISTRY["classes"])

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

    def test_loom_package_is_valid(self):
        document = minimal()
        document["model"]["package"] = {"repo": "loom-fun/demo-loom", "revision": "a" * 40}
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
            (lambda d: d.update(schema="gufo-benchmarks/3"), "schema"),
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
            (lambda d: d["model"].update(highlights=[]), "model.highlights"),
            (lambda d: d["model"].update(max_context=0), "model.max_context"),
            (lambda d: d["model"].update(max_nodes=0), "model.max_nodes"),
            (lambda d: d["model"].update(package={"repo": "loom-fun/demo-loom"}), "model.package"),
            (lambda d: d["model"].update(package={"repo": "demo", "revision": "a" * 40}), "model.package"),
            (lambda d: d["model"].update(package={"repo": "loom-fun/demo-loom", "revision": "main"}), "model.package"),
            (lambda d: d["suites"][0].update(retired={}), "retired"),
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
            # A class is a registry key; the schema checks only its shape.
            (lambda d: d["model"].update(**{"class": "huge"}), "model.class"),
            (lambda d: result(d).update(params={"depth": "0"}), "must be a integer"),
            (lambda d: d["suites"][0].update(fixed={"concurrency": 1.5}), "must be a integer"),
            (lambda d: result(d)["metrics"].pop("decode_tok_s"), "need every suite metric"),
            (lambda d: d["suites"][0]["fixed"].update(mode="mtp"), "is not one of ar, drafter"),
            (lambda d: d["model"].update(drafter="dflash2"), "requires suite 'single-drafter'"),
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

    def test_patterns_reject_a_trailing_newline(self):
        # `$` also matches before a final newline; the website's validator does not accept one.
        def model_id(d): d["model"]["id"] = "demo\n"
        def patch_id(d): d["runs"]["r1"]["patch_id"] = "a" * 40 + "\n"
        def suite_id(d): d["suites"][0]["id"] = "single-ar\n"
        for mutate, fragment in ((model_id, "model.id"), (patch_id, "patch_id"), (suite_id, "suites")):
            with self.subTest(fragment=fragment):
                self.assert_rejected(mutate, fragment, schema_too=False)
        self.assertTrue(bench.validate_registry({**REGISTRY, "metrics": {
            **REGISTRY["metrics"], "x\n": next(iter(REGISTRY["metrics"].values()))}}))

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


    def test_display_columns_ratio_units_and_digits(self):
        document = minimal()
        suite = {"id": "npu", "title": "GPU and NPU", "fixed": {}, "axes": ["workload", "device"],
                 "metrics": ["wall_s"], "display": {"columns": "device", "units": {"wall_s": "ms"},
                                                    "ratio": {"label": "NPU / GPU", "of": "NPU", "to": "GPU"}},
                 "results": [{"engine": "gufo", "params": {"workload": "10 s", "device": device}, "status": "measured",
                              "run": "r1", "metrics": {"wall_s": {"value": value, "digits": 0}}}
                             for device, value in (("GPU", 0.586), ("NPU", 1.27))]}
        document["suites"].append(suite)
        self.assertEqual(bench.validate(document, REGISTRY), [])
        self.assertEqual(bench.render_suite(document, REGISTRY, suite),
                         "| Workload | GPU Total (ms) | NPU Total (ms) | NPU / GPU |\n"
                         "| --- | ---: | ---: | ---: |\n"
                         "| 10 s | 586 | 1,270 | 46% |\n")
        suite["display"]["ratio"]["style"] = "times"
        self.assertIn("| 10 s | 586 | 1,270 | 0.46x |", bench.render_suite(document, REGISTRY, suite))
        suite["display"] = {"columns": "depth", "units": {"wall_s": "MiB"}, "ratio": {"label": "x"}}
        problems = bench.validate(document, REGISTRY)
        self.assertTrue(any("columns: 'depth' is not an axis" in p for p in problems))
        self.assertTrue(any("cannot show s as 'MiB'" in p for p in problems))
        self.assertTrue(any("ratio: needs label, of and to" in p for p in problems))
        for display, fragment in (({"columns": None}, "columns"), ({"units": {"wall_s": "x"}}, "units.wall_s")):
            with self.subTest(display=display):
                suite["display"] = display
                problems = bench.validate(document, REGISTRY)
                self.assertTrue(any(fragment in p for p in problems), problems)
                if jsonschema is not None:
                    self.assertTrue(schema_errors(document))

    def test_axis_labels_and_parameter_digits(self):
        document = minimal()
        suite = document["suites"][2]
        suite["display"] = {"labels": {"model_variant": "Package"}}
        self.assertEqual(bench.validate(document, REGISTRY), [])
        self.assertTrue(bench.render_suite(document, REGISTRY, suite).startswith("| Package | Gufo Ready (s) |"))
        suite["display"] = {"labels": {"depth": "Depth"}}
        self.assertTrue(any("labels.depth" in p for p in bench.validate(document, REGISTRY)))
        registry = copy.deepcopy(REGISTRY)
        registry["parameters"]["audio_s"]["digits"] = 2
        suite = {"id": "asr", "title": "ASR", "fixed": {}, "axes": ["audio_s"], "metrics": ["rtf"],
                 "results": [{"engine": "gufo", "params": {"audio_s": 15.05125}, "status": "measured",
                              "run": "r1", "metrics": {"rtf": {"value": 0.0655, "digits": 4}}}]}
        self.assertIn("| 15.05 | 0.0655 |", bench.render_suite(document, registry, suite))

    def test_display_units_match_the_schema(self):
        schema_units = SCHEMA["$defs"]["display"]["properties"]["units"]["additionalProperties"]["enum"]
        self.assertEqual(schema_units, list(bench.UNIT_SCALES))

    def test_numeric_column_groups_carry_the_parameter_label(self):
        document = minimal()
        suite = {"id": "audio", "title": "Audio", "fixed": {}, "axes": ["workload", "concurrency"],
                 "metrics": ["request_median_s"], "display": {"columns": "concurrency"},
                 "results": [{"engine": "gufo", "params": {"workload": "tone", "concurrency": n},
                              "status": "measured", "run": "r1",
                              "metrics": {"request_median_s": {"value": v, "digits": 1}}}
                             for n, v in ((1, 0.1469), (2, 1.0283))]}
        self.assertEqual(bench.render_suite(document, REGISTRY, suite).splitlines()[::2],
                         ["| Workload | Concurrent requests 1 Median request (ms) "
                          "| Concurrent requests 2 Median request (ms) |",
                          "| tone | 146.9 | 1,028.3 |"])


class RecordTest(unittest.TestCase):
    FINGERPRINT = {"fingerprintId": HOST, "canonical": {"gpuArchitecture": "gfx1151", "cpuModel": CPU}}
    SOURCE = {"revision": "b" * 40, "dirty": False}

    def record(self, **changes) -> dict:
        record = {"schema": "gufo-benchmark-record/1", "engine": "gufo",
                  "run": {"date": "2026-12-18", "command": ["gufo", "serve", "tts"]},
                  "suites": [{"id": "streaming", "title": "Streaming", "fixed": {}, "axes": ["model_variant"],
                              "metrics": ["first_audio_s"]}],
                  "results": [{"suite": "streaming", "params": {"model_variant": "default"}, "status": "measured",
                               "metrics": {"first_audio_s": {"value": 0.2, "digits": 3}}},
                              {"suite": "single-ar", "params": {"depth": 0}, "status": "measured",
                               "metrics": {"decode_tok_s": {"value": 12.5}}}]}
        record.update(changes)
        return record

    def apply(self, document, record, **kwargs):
        from gufo.benchmarks.record import apply_record

        return apply_record(document, record, REGISTRY, model_id="demo", source=self.SOURCE,
                            fingerprint=self.FINGERPRINT, patch_id="c" * 40, **kwargs)

    def test_a_command_is_published_without_paths(self):
        for binary, weights in (("/opt/gufo/gufo", "/data/models/Demo-1B"),
                                (r"C:\gufo\gufo", r"C:\models\Demo-1B")):
            command = [binary, "serve", "tts", "--weights", weights, f"--mmproj={weights}", "--port=80"]
            self.assertEqual(bench.public_command(command),
                             ["gufo", "serve", "tts", "--weights", "Demo-1B", "--mmproj=Demo-1B", "--port=80"])

    def test_record_adds_a_run_and_replaces_results(self):
        original = minimal()
        document, run_id = self.apply(original, self.record())
        self.assertEqual(run_id, "gufo-2026-12-18-bbbbbbbb-streaming")
        run = document["runs"][run_id]
        self.assertEqual((run["version"], run["dirty"], run["patch_id"], run["host"]),
                         ("b" * 40, False, "c" * 40, HOST))
        single = next(s for s in document["suites"] if s["id"] == "single-ar")
        gufo = [r for r in single["results"] if r["engine"] == "gufo"]
        self.assertEqual([(r["run"], r["metrics"]["decode_tok_s"]["value"]) for r in gufo], [(run_id, 12.5)])
        self.assertEqual(original["suites"][0]["results"][0]["run"], "r1")  # the input is not modified
        self.assertEqual(bench.validate(document, REGISTRY), [])

    def test_record_rejects_what_does_not_validate(self):

        bad = self.record()
        bad["results"][0]["metrics"] = {"first_audio_s": {"value": None}}
        with self.assertRaisesRegex(RecordError, "null value needs"):
            self.apply(minimal(), bad)
        with self.assertRaisesRegex(RecordError, "takes its version from the checkout"):
            self.apply(minimal(), self.record(run={"version": "x"}))
        changed = self.record()
        changed["suites"][0]["id"] = "single-ar"
        with self.assertRaisesRegex(RecordError, "differs from the stored suite"):
            self.apply(minimal(), changed)
        reference = self.record(engine="llama.cpp", run={"date": "2026-12-18"})
        with self.assertRaisesRegex(RecordError, "name the reference build"):
            self.apply(minimal(), reference)

    def test_record_publishes_the_command(self):
        command = ["/nix/store/x/bin/gufo", "serve", "--model", "/home/x/model.gguf", "--tp-token-file",
                   "/home/x/token", "--tp-peer=10.0.0.2:7000", "--mmproj=/home/x/proj.gguf"]
        document, run_id = self.apply(minimal(), self.record(run={"date": "2026-12-18", "command": command}))
        self.assertEqual(document["runs"][run_id]["command"],
                         ["gufo", "serve", "--model", "model.gguf", "--tp-token-file", "<private>",
                          "--tp-peer=<private>", "--mmproj=proj.gguf"])

    def test_re_record_replaces_in_place_and_prunes(self):
        document, first = self.apply(minimal(), self.record())
        streaming = [s["id"] for s in document["suites"]]
        order = [(s["id"], [(r["engine"], r["params"]) for r in s["results"]]) for s in document["suites"]]
        again, second = self.apply(document, self.record(run={"date": "2026-12-19"}))
        self.assertNotEqual(first, second)
        self.assertEqual([s["id"] for s in again["suites"]], streaming)
        self.assertEqual([(s["id"], [(r["engine"], r["params"]) for r in s["results"]]) for s in again["suites"]],
                         order)
        self.assertNotIn(first, again["runs"])  # no result references it any more
        self.assertEqual(bench.validate(again, REGISTRY), [])

    def test_todo_only_record_stores_no_run(self):
        record = self.record(results=[{"suite": "single-ar", "params": {"depth": 4096}, "status": "todo"}])
        document, run_id = self.apply(minimal(), record)
        self.assertIsNone(run_id)
        self.assertEqual(list(document["runs"]), ["r1"])
        record["results"][0]["evidence"] = {"why": "no run to keep it with"}
        with self.assertRaises(RecordError):
            self.apply(minimal(), record)


class ExperimentEvidenceTest(unittest.TestCase):
    def test_artifacts_dir_evidence_stays_apart_from_the_models(self):
        from gufo.model_bench import cli

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parser = cli.build_parser()

            def evidence_dir(*extra: str) -> Path:
                return cli._evidence_dir(parser.parse_args(["--model", "demo", "--log-dir", str(root / "logs"),
                                                            *extra, "tables"]))

            own = evidence_dir()
            first = evidence_dir("--artifacts-dir", str(root / "a"))
            self.assertEqual(own, root / "logs" / "evidence" / "demo")
            self.assertEqual(evidence_dir("--config", str(root / "bench.json")), own)  # same benchmarks.json
            self.assertEqual(evidence_dir("--artifacts-dir", str(root / "a")), first)
            self.assertEqual(len({own, first, evidence_dir("--artifacts-dir", str(root / "b"))}), 3)
            # Same run ids, yet the experiment's evidence never merges into the model's.
            path = root / "benchmarks.json"
            document = EvidenceTest().document()
            bench.write(path, document, first)
            self.assertEqual(bench.read(path, own), bench.split_evidence(document)[0])
            self.assertEqual(bench.read(path, first), document)


class GufoCommandTest(unittest.TestCase):
    def command(self, requires: list[str], table: str, mode: str | None = None) -> list[str]:
        from gufo.model_bench.config import BenchConfig, TableSpec
        from gufo.model_bench.llm import Session

        config = BenchConfig(model="demo", root=ROOT, data={
            "category": "llm", "files": {"gguf": "model", "mmproj": "projector", "draft": "drafter"},
            "variants": {"default": {"label": "Q8_0", "requires": requires}},
            "speculative": {"mode": "dflash2", "gufo_args": ["--dflash-model", "{draft}"]},
            "gufo": {"llm": ["--think", "off"]}})
        config.files = {"gguf": {"default": Path("/m/model.gguf")}, "mmproj": {"default": Path("/m/mmproj.gguf")},
                        "draft": {"default": Path("/m/draft.gguf")}}
        session = Session(config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server", source={},
                          fingerprint=None, log_dir=Path("logs"), document="", todo_only=False)
        return session.gufo_command(TableSpec(table, table, None, {}), mode=mode, context=4096, sessions=1, port=1)

    def test_projector_follows_the_variant_requirement(self):
        # LFM3-VL serves only with its projector: text tables load it too, once.
        for table, mode in (("single-ar", "ar"), ("single-drafter", "dflash2"), ("multi-drafter", "dflash2")):
            command = self.command(["gguf", "mmproj"], table, mode)
            self.assertEqual(command.count("--mmproj"), 1, table)
            self.assertEqual(command[command.index("--mmproj") + 1], str(Path("/m/mmproj.gguf")))
        self.assertIn(str(Path("/m/draft.gguf")), self.command(["gguf", "mmproj"], "single-drafter", "dflash2"))
        # A text model loads it only for the image-encoder table.
        self.assertNotIn("--mmproj", self.command(["gguf"], "single-ar", "ar"))
        self.assertEqual(self.command(["gguf"], "image-encoder").count("--mmproj"), 1)
        self.assertEqual(self.command(["gguf", "mmproj"], "image-encoder").count("--mmproj"), 1)

    def test_shared_files_serve_a_multi_variant_table(self):
        # `--gguf PATH` without a variant serves a table of no variant (loading) of a q4/q8 model.
        config = load_config(ROOT, "qwen3.8-27b")
        config.files = {"gguf": {"*": Path("/m/model.gguf")}}
        from gufo.model_bench.llm import Session
        session = Session(config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server", source={},
                          fingerprint=None, log_dir=Path("logs"), document="", todo_only=False)
        command = session.gufo_command(config.table("loading"), mode="ar", context=4096, sessions=1, port=1)
        self.assertEqual(command[command.index("--model") + 1], str(Path("/m/model.gguf")))
        self.assertNotIn("--mmproj", command)


class StoreTest(unittest.TestCase):
    def test_table_rows_round_trip(self):
        config = load_config(ROOT, "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            config.evidence_dir = Path(directory) / "logs" / "evidence" / config.model
            table = config.table("single-drafter-q4").workload_tables()[1]
            artifact = {"artifactType": "model-bench-table", "schemaVersion": 1, "table": table.id,
                        "target": "gufo", "mode": "dflash2", "measuredOn": "2026-12-01",
                        "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                        "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "cpuModel": CPU, "schemaVersion": "1.0.0"},
                                        "fingerprintId": HOST, "schemaVersion": "1.0.0"},
                        "server": {"command": ["gufo", "serve"]}, "notes": ["n"],
                        "rows": {"0": {"pp": 1.5, "pp_sd": None, "tg": 2.5, "tg_sd": 0.1, "samples": 3,
                                       "counts": [{"cache_n": 0}], "workload": "repetition"}}}
            with redirect_stdout(io.StringIO()):
                store.save_table(config, table, "gufo", copy.deepcopy(artifact), patch_id="c" * 40)
            self.assertTrue(store.same_json(store.legacy_artifact(config, table, "gufo"), artifact))
            path = Path(directory) / "benchmarks.json"
            self.assertEqual(bench.inline_evidence(bench.load(path)), [])  # evidence stays local
            self.assertEqual(bench.in_tree_evidence(path), [])
            document = bench.read(path, config.evidence_dir)
            result = store.find_suite(document, "single-drafter-q4")["results"][0]
            self.assertEqual(sorted(p.name for p in config.evidence_dir.iterdir()), [f"{result['run']}.json"])
            self.assertEqual(result["params"], {"depth": 0, "workload": "repetitive"})
            suite = store.find_suite(document, "single-drafter-q4")
            self.assertEqual((suite["fixed"]["mode"], suite["fixed"]["drafter"]), ("drafter", "dflash2"))
            self.assertEqual(result["metrics"]["decode_tok_s"], {"value": 2.5, "sd": 0.1, "n": 3})
            self.assertEqual(result["evidence"]["counts"], [{"cache_n": 0}])
            run = document["runs"][result["run"]]
            self.assertEqual((run["version"], run["patch_id"], run["build"]), ("b" * 40, "c" * 40, "nix-release"))

    def memory_artifact(self, row: dict) -> dict:
        return {"artifactType": "model-bench-table", "schemaVersion": 1, "table": "memory-q4", "target": "gufo",
                "mode": None, "measuredOn": "2026-12-01",
                "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "cpuModel": CPU, "schemaVersion": "1.0.0"},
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

    def test_qwen4_runs_write_its_published_suites(self):
        config = load_config(ROOT, "qwen4-35b-a3b")
        source = ROOT / "docs" / "internal" / "models" / "qwen4-35b-a3b"
        markdown = (source / "BENCHMARKS.md").read_text(encoding="utf-8")
        slots = {store.slot(config, table, "gufo").suite for table in config.tables()}
        document = bench.load(source / "benchmarks.json")
        # The canonical drafter suites may come from DFlash2 runs or wait as TODO rows.
        waiting = {s["id"] for suite_id in bench.DRAFTER_SUITES for s in bench.matching_suites(document, suite_id)}
        self.assertLessEqual({s["id"] for s in document["suites"]} - waiting, slots)
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            shutil.copy(source / "benchmarks.json", Path(directory) / "benchmarks.json")
            table = config.table("single-ar-q4")
            published = store.find_suite(bench.load(source / "benchmarks.json"), "single-ar-q4")["results"]
            had_d0 = any(r["engine"] == "gufo" and r["params"].get("depth") == 0 for r in published)
            artifact = {"measuredOn": "2026-12-18",
                        "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                        "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "cpuModel": CPU, "schemaVersion": "1.0.0"},
                                        "fingerprintId": HOST, "schemaVersion": "1.0.0"},
                        "server": {"command": ["gufo", "serve"]}, "notes": [],
                        "rows": {"0": {"pp": 4000.0, "tg": 61.0, "samples": 1}}}
            with redirect_stdout(io.StringIO()):
                store.save_table(config, table, "gufo", artifact)
            document = store.load(config)
            self.assertEqual(bench.validate(document, REGISTRY, model_dir="qwen4-35b-a3b", in_tree=True), [])
            results = store.find_suite(document, "single-ar-q4")["results"]
            self.assertEqual(len(results), len(published) + (0 if had_d0 else 1))  # depth 0 replaced in place
            # "layout": "generic" keeps the published table in the generic layout.
            from gufo.model_bench.render import render_document

            rendered = render_document(config, markdown)[0]
            table_text = rendered.partition("<!-- bench:single-ar-q4 -->")[2].partition("<!-- /bench -->")[0]
            self.assertTrue("| 0 | 4,000.00 | 1,282 | +212.0% | 61.00 | 42.5 |" in table_text)
            self.assertFalse("<br>Depth" in table_text)

    def test_a_new_drafter_does_not_relabel_measured_results(self):
        config = load_config(ROOT, "qwen3.8-flash-next")  # single-drafter-mtp holds measured MTP results
        source = ROOT / "docs" / "internal" / "models" / "qwen3.8-flash-next" / "benchmarks.json"
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            shutil.copy(source, Path(directory) / "benchmarks.json")
            table = config.table("single-drafter-mtp").workload_tables()[0]
            with redirect_stdout(io.StringIO()):
                document = store.document_for_write(config)
            store.suite_for_write(config, document, store.slot(config, table, "gufo"))  # same drafter: refreshed
            config.data["drafters"]["mtp"] = {**config.data["drafters"]["mtp"], "mode": "dflash2"}
            with self.assertRaises(SystemExit):
                store.suite_for_write(config, document, store.slot(config, table, "gufo"))
            self.assertEqual(store.find_suite(document, "single-drafter-mtp")["fixed"]["drafter"], "mtp")

    def test_tables_of_another_drafter_run_its_block(self):
        from gufo.model_bench.llm import Session
        from gufo.model_bench.render import model_label
        from gufo.model_bench.tp2 import drafter_table

        config = load_config(ROOT, "qwen3.8-flash-next")  # serves DFlash2, keeps MTP tables
        config.files = {role: {"default": Path(f"{role}.gguf")} for role in ("gguf", "mtp", "draft")}
        for kind in ("single", "multi"):
            served, other = config.table(f"{kind}-drafter"), config.table(f"{kind}-drafter-mtp")
            for table, drafter in ((served, "dflash2"), (other, "mtp")):
                self.assertEqual(config.for_table(table).speculative["mode"], drafter)
                self.assertTrue(model_label(config, table).endswith("MTP" if drafter == "mtp" else "DFlash2"))
                for workload in table.workload_tables():
                    slot_ = store.slot(config, workload, "gufo", None if kind == "single" else drafter)
                    self.assertEqual(store.suite_skeleton(config, slot_)["fixed"]["drafter"], drafter)
        self.assertIs(config.for_table(config.table("single-ar")), config)
        gufo = Session(config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server", source={},
                       fingerprint={}, log_dir=Path("."), document="", todo_only=False)
        reference = Session(config, "reference", gufo_binary=Path("gufo"), reference_binary="llama-server",
                            source={}, fingerprint={}, log_dir=Path("."), document="", todo_only=False)
        for table_id, mode, option, binary in (("single-drafter", "dflash2", "--dflash-model", "llama-server"),
                                               ("single-drafter-mtp", "mtp", "--mtp-model", "llama-server-mtp")):
            table = config.table(table_id)
            command = gufo.for_table(table).gufo_command(table, mode=mode, context=4096, sessions=1, port=1)
            self.assertIn(option, command)
            self.assertEqual(reference.for_table(table).reference_binary_for(mode), binary)
        self.assertEqual(gufo.config.speculative["mode"], "dflash2")  # the views leave the session alone
        # A TP=2 pair refuses DFlash2: its tables compare the MTP ones.
        self.assertEqual((drafter_table(config, "single"), drafter_table(config, "multi")),
                         ("single-drafter-mtp", "multi-drafter-mtp"))
        # The Q8 pair suites hold AR and MTP rows: whichever table writes them, they record the pair's drafter.
        mtp_multi = config.table("multi-drafter-mtp").workload_tables()[0]
        for table, mode in ((config.table("single-ar"), None), (config.table("single-drafter-mtp"), None),
                            (config.table("multi-ar"), "ar"), (mtp_multi, "mtp")):
            slot_ = store.slot(config, table, "gufo-tp2-q8", mode)
            self.assertEqual(store.suite_skeleton(config, slot_)["fixed"]["drafter"], "mtp", table.id)
        config.data["tables"]["single-drafter-mtp"]["drafter"] = "dspark"
        with self.assertRaises(SystemExit):
            config.for_table(config.table("single-drafter-mtp"))

    def test_declared_cells_carry_a_flag_not_evidence(self):
        config = load_config(ROOT, "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            table = config.table("memory-q4")
            with redirect_stdout(io.StringIO()):
                document = store.document_for_write(config)
                store.declare_unavailable(config, document, table, {"*": "no reference"})
                store.save(config, document)
            stored = bench.load(Path(directory) / "benchmarks.json")
            result = store.find_suite(stored, "memory-q4")["results"][0]
            self.assertEqual((result["declared"], "evidence" in result), (True, False))
            self.assertFalse((Path(directory) / bench.IN_TREE_EVIDENCE_DIR).exists())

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


class EvidenceTest(unittest.TestCase):
    def document(self) -> dict:
        document = minimal()
        document["runs"]["r1"]["evidence"] = {"report": {"rounds": [1.5, 2.5]}}
        document["suites"][0]["results"][0]["evidence"] = {"samples": [10.0, 10.0], "hash": "ab"}
        return document

    def test_split_and_merge_round_trip(self):
        document = self.document()
        stripped, sides = bench.split_evidence(document)
        self.assertEqual(bench.inline_evidence(stripped), [])
        self.assertEqual(list(sides), ["r1"])
        self.assertEqual(sides["r1"]["results"], [{"suite": "single-ar", "params": {"depth": 0},
                                                   "evidence": {"samples": [10.0, 10.0], "hash": "ab"}}])
        self.assertEqual(bench.validate_evidence(stripped, sides), [])
        self.assertEqual(bench.merge_evidence(stripped, sides), document)
        self.assertTrue(bench.inline_evidence(document))

    def test_write_keeps_evidence_in_the_given_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmarks.json"
            local = Path(directory) / "logs" / "evidence" / "demo"
            document = self.document()
            bench.write(path, document, local)
            self.assertNotIn("evidence", path.read_text())
            self.assertEqual(bench.in_tree_evidence(path), [])
            self.assertEqual(bench.read(path, local), document)
            self.assertEqual(bench.inline_evidence(bench.read(path)), [])  # nothing without the directory
            # Another run takes over every result: r1 is pruned, its file stays
            # (it may belong to another copy) but no longer merges.
            document["runs"]["r2"] = dict(document["runs"]["r1"], evidence={"other": 1})
            for suite in document["suites"]:
                for result in suite["results"]:
                    if result.get("run") == "r1":
                        result["run"] = "r2"
            bench.prune(document)
            bench.write(path, document, local)
            self.assertEqual(sorted(p.name for p in local.iterdir()), ["r1.json", "r2.json"])
            self.assertEqual(bench.read(path, local), document)
            self.assertEqual(bench.validate(bench.read(path, local), REGISTRY), [])
            # A run without evidence in memory drops the stale file of its id.
            bench.write(path, bench.split_evidence(document)[0], local)
            self.assertEqual(sorted(p.name for p in local.iterdir()), ["r1.json"])
            bench.write(path, self.document())  # no directory: the evidence is dropped
            self.assertEqual(bench.inline_evidence(bench.load(path)), [])

    def test_a_result_another_copy_replaced_keeps_the_rest_of_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmarks.json"
            local = Path(directory) / "logs" / "evidence" / "demo"
            document = self.document()
            document["suites"][1]["results"][0]["evidence"] = {"cases": {"a": {"completionHashes": ["cd"]}}}
            bench.write(path, document, local)
            # Another branch (or a pulled main) re-measured multi-ar C1 elsewhere:
            # r1 keeps its other results, and their evidence still merges.
            other = bench.load(path)
            other["runs"]["r2"] = dict(other["runs"]["r1"], date="2026-12-02")
            other["suites"][1]["results"][0]["run"] = "r2"
            bench.dump(path, other)
            merged = bench.read(path, local)
            self.assertEqual(merged["runs"]["r1"]["evidence"], document["runs"]["r1"]["evidence"])
            self.assertEqual(merged["suites"][0]["results"][0]["evidence"],
                             document["suites"][0]["results"][0]["evidence"])
            self.assertNotIn("evidence", merged["suites"][1]["results"][0])
            # Saving there keeps the evidence of the result it does not hold.
            bench.write(path, merged, local)
            bench.dump(path, bench.split_evidence(document)[0])  # back on the first branch
            self.assertEqual(bench.read(path, local), document)
            # A result the document holds without evidence drops its entry.
            stripped = copy.deepcopy(document)
            del stripped["suites"][1]["results"][0]["evidence"]
            bench.write(path, stripped, local)
            self.assertEqual(bench.read(path, local), stripped)

    def test_evidence_files_must_match_runs_and_results(self):
        stripped, sides = bench.split_evidence(self.document())
        cases = [
            ({"r9": dict(sides["r1"], run="r9")}, "not in benchmarks.json"),
            ({"r1": dict(sides["r1"], run="r2")}, "must equal the file name"),
            ({"r1": dict(sides["r1"], schema="x")}, "schema"),
            ({"r1": dict(sides["r1"], results=[{"suite": "single-ar", "params": {"depth": 4096},
                                                  "evidence": {}}])}, "no result of 'single-ar'"),
            ({"r1": dict(sides["r1"], results=sides["r1"]["results"] * 2)}, "duplicate"),
            ({"r1": dict(sides["r1"], extra=1)}, "unknown fields"),
        ]
        for broken, fragment in cases:
            with self.subTest(fragment=fragment):
                problems = bench.validate_evidence(stripped, broken)
                self.assertTrue(any(fragment in p for p in problems), problems)
                merged = bench.merge_evidence(stripped, broken)
                if fragment.startswith("no result"):  # only the stale entry is skipped
                    self.assertEqual(merged["runs"]["r1"]["evidence"], sides["r1"]["evidence"])
                    merged["runs"]["r1"].pop("evidence")
                self.assertEqual(merged, stripped)  # a stale file is skipped

    def test_evidence_needs_a_run(self):
        document = minimal()
        document["suites"][0]["results"][1]["evidence"] = {"x": 1}  # a todo result
        with self.assertRaises(ValueError):
            bench.split_evidence(document)

    def test_declared_flag_rules(self):
        document = minimal()
        todo = document["suites"][0]["results"][1]
        todo.update(status="unsupported", reason="r", declared=True)
        self.assertEqual(bench.validate(document, REGISTRY), [])
        todo["run"] = "r1"
        self.assertTrue(any("declared" in p for p in bench.validate(document, REGISTRY)))
        if jsonschema is not None:
            self.assertTrue(schema_errors(document))

    def test_in_tree_files_keep_no_evidence(self):
        spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "demo"
            path = model / "benchmarks.json"
            document = EvidenceTest().document()
            bench.dump(path, document)  # evidence inline
            self.assertEqual(bench.validate(document, REGISTRY, require_sources=False), [])  # extensions may
            errors, _ = module.check_model(Path(directory), model, REGISTRY, bench, module.render_model)
            self.assertTrue(any("raw evidence stays out of the repository" in e for e in errors), errors)
            bench.write(path, document, model / bench.IN_TREE_EVIDENCE_DIR)  # split into the model directory
            errors, _ = module.check_model(Path(directory), model, REGISTRY, bench, module.render_model)
            self.assertTrue(any("artifacts/evidence/: raw evidence stays out" in e for e in errors), errors)


GORGON = "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S"


class PlatformTest(unittest.TestCase):
    def test_platform_follows_the_fingerprint(self):
        self.assertEqual(bench.platform_for({"cpuModel": CPU, "gpuArchitecture": "gfx1151"}), "Strix Halo")
        self.assertEqual(bench.platform_for({"cpuModel": GORGON, "gpuArchitecture": "gfx1151"}), "Gorgon Halo")
        self.assertEqual(bench.platform_for({"gpuName": "AMD Radeon 8065S Graphics"}), "Gorgon Halo")
        self.assertEqual(bench.platform_for({"gpuArchitecture": "gfx1150"}), "Strix Point")
        self.assertEqual(bench.platform_for({"gpuArchitecture": "gfx1103"}), "Phoenix/Hawk Point")
        with self.assertRaisesRegex(bench.PlatformError, "add a rule to PLATFORM_RULES"):
            bench.platform_for({"gpuArchitecture": "gfx1151"})  # gfx1151 alone is ambiguous
        self.assertEqual(bench.platform_slug("Gorgon Halo"), "gorgon-halo")

    def test_strix_point_covers_ryzen_ai_300_and_400(self):
        for cpu in ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", "AMD Ryzen AI 9 365 w/ Radeon 880M",
                    "AMD Ryzen AI 9 HX 470 w/ Radeon 890M", "AMD Ryzen AI 9 465"):
            self.assertEqual(bench.platform_for({"cpuModel": cpu}), "Strix Point", cpu)
        with self.assertRaises(bench.PlatformError):
            bench.platform_for({"cpuModel": "AMD Ryzen AI 7 350"})

    def gorgon(self, document: dict) -> dict:
        """`document` plus a Gorgon Halo run of the first suite's Gufo cell."""
        document["hosts"]["g" * 64] = {"gpuArchitecture": "gfx1151", "cpuModel": GORGON, "platform": "Gorgon Halo"}
        document["runs"]["r2"] = {"engine": "gufo", "version": "b" * 40, "date": "2026-12-19", "host": "g" * 64}
        first = document["suites"][0]["results"][0]
        document["suites"][0]["results"].insert(1, dict(copy.deepcopy(first), run="r2"))
        document["suites"][0]["results"][1]["metrics"]["decode_tok_s"]["value"] = 12.0
        return document

    def test_hosts_name_their_platform(self):
        document = minimal()
        self.assertEqual(bench.validate(document, REGISTRY, in_tree=True, model_dir="demo"), [])
        document["hosts"][HOST]["platform"] = "Gorgon Halo"
        self.assertTrue(any("but the fingerprint is 'Strix Halo'" in p for p in bench.validate(document, REGISTRY)))
        del document["hosts"][HOST]["platform"]
        self.assertEqual(bench.validate(document, REGISTRY), [])  # extensions may leave it out
        self.assertTrue(any("platform: required" in p for p in
                            bench.validate(document, REGISTRY, in_tree=True, model_dir="demo")))

    def test_platforms_keep_separate_cells(self):
        document = self.gorgon(minimal())
        self.assertEqual(bench.validate(document, REGISTRY), [])
        document["suites"][0]["results"][1]["run"] = "r1"
        self.assertTrue(any("duplicate result" in p for p in bench.validate(document, REGISTRY)))

    def test_comparisons_stay_within_a_platform(self):
        document = minimal()
        document["hosts"]["g" * 64] = {"gpuArchitecture": "gfx1151", "cpuModel": GORGON, "platform": "Gorgon Halo"}
        document["runs"]["r2"] = {"engine": "llama.cpp", "version": "b1", "date": "2026-12-19", "host": "g" * 64}
        reference = document["suites"][0]["results"][1]
        reference.update(status="measured", run="r2", metrics={"decode_tok_s": {"value": 9.0}})
        problems = bench.validate(document, REGISTRY)
        self.assertTrue(any("compare within one platform" in p for p in problems), problems)
        # A card opts in by naming the references' platform; the host keeps its own.
        document["model"]["reference_platform"] = "Gorgon Halo"
        self.assertEqual(bench.validate(document, REGISTRY), [])
        self.assertEqual(bench.result_platform(document, reference), "Gorgon Halo")
        self.assertEqual(bench.table_platform(document, reference), "Strix Halo")
        self.assertEqual(bench.missing_platform_markers(document, "<!-- bench:single-ar -->\n<!-- /bench -->\n"), [])
        document["model"]["reference_platform"] = "Gorgon"
        self.assertTrue(any("model.reference_platform" in p for p in bench.validate(document, REGISTRY)))

    def test_highlights_show_the_default_platform(self):
        document = self.gorgon(minimal())
        decode = next(h for h in bench.highlights(document, REGISTRY) if h["label"] == "Decode")
        self.assertEqual(decode["points"][0]["result"]["metrics"]["decode_tok_s"]["value"], 10.0)
        document["model"]["platform"] = "Gorgon Halo"
        decode = next(h for h in bench.highlights(document, REGISTRY) if h["label"] == "Decode")
        self.assertEqual(decode["points"][0]["result"]["metrics"]["decode_tok_s"]["value"], 12.0)

    def test_each_table_shows_one_platform(self):
        document = minimal()
        markdown = "<!-- bench:single-ar -->\n<!-- /bench -->\n"
        before = bench.render_document(document, REGISTRY, markdown)[0]
        document = self.gorgon(document)
        self.assertEqual(bench.render_document(document, REGISTRY, markdown)[0], before)
        self.assertEqual(bench.missing_platform_markers(document, markdown), ["single-ar@gorgon-halo"])
        both = markdown + "<!-- bench:single-ar@gorgon-halo -->\n<!-- /bench -->\n"
        self.assertEqual(bench.missing_platform_markers(document, both), [])
        updated, rendered = bench.render_document(document, REGISTRY, both)
        self.assertEqual(rendered, ["single-ar", "single-ar@gorgon-halo"])
        default, other = updated.split("<!-- bench:single-ar@gorgon-halo -->")
        self.assertIn("| 0 | 10.00 |", default)
        self.assertIn("| 0 | 12.00 |", other)
        self.assertNotIn("10.00", other)

    def test_record_keeps_other_platforms(self):
        from gufo.benchmarks.record import apply_record

        record = {"schema": "gufo-benchmark-record/1", "engine": "gufo", "run": {"date": "2026-12-19"},
                  "results": [{"suite": "single-ar", "params": {"depth": 0}, "status": "measured",
                               "metrics": {"decode_tok_s": {"value": 12.0}}}]}
        document, run_id = apply_record(
            minimal(), record, REGISTRY, model_id="demo", source={"revision": "c" * 40},
            fingerprint={"fingerprintId": "g" * 64, "canonical": {"gpuArchitecture": "gfx1151", "cpuModel": GORGON}})
        self.assertEqual(document["hosts"]["g" * 64]["platform"], "Gorgon Halo")
        cells = [(r.get("run"), bench.result_platform(document, r)) for r in document["suites"][0]["results"]
                 if r["engine"] == "gufo"]
        self.assertEqual(cells, [("r1", "Strix Halo"), (run_id, "Gorgon Halo")])

    def test_model_bench_reads_and_writes_one_platform(self):
        from gufo.model_bench.render import render_document

        config = load_config(ROOT, "qwen4-35b-a3b")
        source = ROOT / "docs" / "internal" / "models" / "qwen4-35b-a3b"
        # the published page without its Gorgon Halo tables: this test adds one
        markdown = re.sub(r"<!-- bench:[\w-]+@gorgon-halo -->\n.*?<!-- /bench -->\n\n?", "",
                          (source / "BENCHMARKS.md").read_text(encoding="utf-8"), flags=re.S)
        with tempfile.TemporaryDirectory() as directory:
            config.artifacts_override = Path(directory)
            shutil.copy(source / "benchmarks.json", Path(directory) / "benchmarks.json")
            before = bench.load(Path(directory) / "benchmarks.json")
            strix = [r for r in store.find_suite(before, "single-ar-q4")["results"]
                     if bench.result_platform(before, r) == "Strix Halo"]
            config.__dict__["platform"] = "Gorgon Halo"  # what `run` derives from the fingerprint
            artifact = {"measuredOn": "2026-12-19",
                        "source": {"buildMode": "nix-release", "dirty": False, "revision": "b" * 40},
                        "fingerprint": {"canonical": {"gpuArchitecture": "gfx1151", "cpuModel": GORGON},
                                        "fingerprintId": "g" * 64},
                        "notes": [], "rows": {"0": {"pp": 4000.0, "tg": 61.0, "samples": 1}}}
            with redirect_stdout(io.StringIO()):
                store.save_table(config, config.table("single-ar-q4"), "gufo", artifact)
            self.assertEqual(store.legacy_artifact(config, config.table("single-ar-q4"), "gufo")["rows"]["0"]["tg"],
                             61.0)
            del config.__dict__["platform"]
            document = store.load(config)
            self.assertEqual([r for r in store.find_suite(document, "single-ar-q4")["results"]
                              if bench.result_platform(document, r) == "Strix Halo"].__len__(), len(strix))  # Strix Halo kept
            self.assertEqual(render_document(config, markdown)[0], markdown)
            extra = markdown.replace("<!-- bench:single-ar-q8 -->",
                                     "<!-- bench:single-ar-q4@gorgon-halo -->\n<!-- /bench -->\n\n"
                                     "<!-- bench:single-ar-q8 -->")
            gorgon = render_document(config, extra)[0].split("<!-- bench:single-ar-q4@gorgon-halo -->")[1]
            self.assertIn("| 0 | 4,000.00 | TODO | TODO | 61.00 | TODO | TODO |\n", gorgon.split("<!-- /bench -->")[0])


class ComparisonTest(unittest.TestCase):
    """gufo-benchmarks/2: the /1 upgrade, canonical cells, derived highlights and drafter suites."""

    def legacy(self) -> dict:
        """A /1 document with a drafter-named suite, an AR control mode and highlights."""
        document = minimal()
        document["schema"] = "gufo-benchmarks/1"
        del document["model"]["max_context"]
        document["model"]["highlights"] = [{"suite": "single-ar", "params": {"depth": 0},
                                            "metric": "decode_tok_s", "label": "Decode"}]
        document["suites"].append({
            "id": "multi-mtp-q4", "title": "MTP", "variant": "default", "fixed": {"context": 4096},
            "axes": ["concurrency", "mode"], "metrics": ["aggregate_decode_tok_s"], "results": [
                {"engine": "gufo", "params": {"concurrency": 1, "mode": mode}, "status": "measured", "run": "r1",
                 "metrics": {"aggregate_decode_tok_s": {"value": value}}} for mode, value in (("ar", 1.0), ("mtp", 2.0))]})
        document["suites"].append({"id": "npu", "title": "NPU", "fixed": {}, "axes": ["device"], "metrics": ["wall_s"],
                                   "results": [{"engine": "gufo", "params": {"device": "NPU"}, "status": "todo"}]})
        return document

    def test_malformed_files_are_problems_not_crashes(self):
        # The extension registry validates files it did not write.
        for mutate in (lambda d: d.update(suites=5), lambda d: d["suites"].append({"id": "npu", "axes": 5}),
                       lambda d: d["suites"][1].update(results=5), lambda d: d["model"].update(id=["x"])):
            document = self.legacy()
            mutate(document)
            self.assertTrue(bench.validate(document, REGISTRY, require_sources=False))
        document = bench.upgrade(self.legacy())
        suite = next(s for s in document["suites"] if s["id"] == "multi-drafter-q4")
        suite["results"] = 1.5
        self.assertTrue(bench.validate(document, REGISTRY, require_sources=False))

    def test_upgrade_renames_drafter_suites_losslessly(self):
        legacy = self.legacy()
        upgraded = bench.upgrade(legacy)
        self.assertEqual(upgraded["schema"], bench.SCHEMA)
        self.assertNotIn("highlights", upgraded["model"])
        self.assertEqual(bench.suite_renames(legacy, upgraded), {"multi-mtp-q4": "multi-drafter-q4", "npu": "devices"})
        suite = upgraded["suites"][-2]
        self.assertEqual(suite["fixed"], {"context": 4096, "drafter": "mtp"})
        self.assertEqual([(r["params"]["mode"], r["metrics"]) for r in suite["results"]],
                         [("ar", {"aggregate_decode_tok_s": {"value": 1.0}}),
                          ("drafter", {"aggregate_decode_tok_s": {"value": 2.0}})])
        self.assertEqual(upgraded["runs"], legacy["runs"])
        self.assertIs(bench.upgrade(upgraded), upgraded)  # /2 comes back as it is
        self.assertEqual(bench.validate(legacy, REGISTRY), [])  # readers accept /1 through the upgrade
        self.assertTrue(any("previous major" in p for p in bench.validate(legacy, REGISTRY, in_tree=True)))

    def test_retired_drafters_keep_their_suite(self):
        legacy = self.legacy()
        legacy["model"]["id"] = "inkling-2-mini"
        legacy["suites"][-2]["id"] = "multi-dspark"
        for result in legacy["suites"][-2]["results"]:
            result["params"]["mode"] = result["params"]["mode"].replace("mtp", "dspark")
        upgraded = bench.upgrade(legacy)
        suite = next(s for s in upgraded["suites"] if s["id"] == "multi-dspark")
        self.assertIn("#1573", suite["retired"]["reason"])
        self.assertEqual(bench.matching_suites(upgraded, "multi-drafter"), [])
        rendered = bench.render_suite(upgraded, REGISTRY, suite)
        self.assertTrue(rendered.startswith("_Retired: "))
        self.assertIn("| 1 | dspark | 2.00 |", rendered)  # the drafter, not "drafter"

    def test_suites_are_named_for_drafting(self):
        document = minimal()
        document["suites"][0]["fixed"].update(mode="drafter")
        self.assertTrue(any("fixed.drafter" in p for p in bench.validate(document, REGISTRY)))
        document["suites"][0].update(id="single-mtp")
        document["suites"][0]["fixed"]["drafter"] = "mtp"
        self.assertTrue(any("name it single-drafter" in p for p in bench.validate(document, REGISTRY)))

    def test_canonical_depths_fit_the_context(self):
        spec = REGISTRY["profiles"]["llm"]["suites"]["single-ar"]
        for limit, deepest in ((40960, [32768, 36864]), (262144, [131072, 258048]),
                               (1048576, [524288, 1000000]), (2097152, [524288, 1000000])):
            with self.subTest(limit=limit):
                cells = bench.canonical_cells({"model": {"max_context": limit}}, spec)
                self.assertEqual([c["depth"] for c in cells][-2:], deepest)
                self.assertEqual(cells[0], {"depth": 0})
        self.assertIsNone(bench.canonical_cells({"model": {}}, spec))
        loading = REGISTRY["profiles"]["llm"]["suites"]["loading"]
        self.assertEqual(bench.canonical_cells({"model": {"variants": {"q4": {}, "q8": {}}}}, loading),
                         [{"model_variant": "q4"}, {"model_variant": "q8"}])

    def test_bench_json_lists_the_canonical_depths_of_canonical_tables_only(self):
        spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "artifacts").mkdir()
            table = {"prompt_tokens": 2048, "output_tokens": 128, "depths": [0], "context": 4096}
            (model / "artifacts" / "bench.json").write_text(json.dumps(
                {"tables": {"single-ar": table, "single-ar-extra": table}}), encoding="utf-8")
            problems = module.bench_config_problems(model, minimal(), REGISTRY, bench)
        self.assertEqual([p.split(".depths")[0] for p in problems if "lacks" in p], ["bench.json tables.single-ar"])

    def two_drafters(self) -> dict:
        """The /1 legacy document measuring DFlash2 too: multi-mtp-q4 beside multi-dflash2-q4."""
        legacy = self.legacy()
        suite = copy.deepcopy(next(s for s in legacy["suites"] if s["id"] == "multi-mtp-q4"))
        suite["id"] = "multi-dflash2-q4"
        for result in suite["results"]:
            result["params"]["mode"] = result["params"]["mode"].replace("mtp", "dflash2")
        legacy["suites"].append(suite)
        return legacy

    def test_only_the_served_drafter_keeps_the_canonical_suites(self):
        legacy = self.two_drafters()
        ids = lambda d: {s["id"]: s["fixed"].get("drafter") for s in d["suites"] if "drafter" in s["fixed"]}
        self.assertEqual(ids(bench.upgrade(legacy, "dflash2")),
                         {"multi-drafter-mtp-q4": "mtp", "multi-drafter-q4": "dflash2"})
        # An extension's /1 file names no served drafter: neither of two takes the canonical id.
        self.assertEqual(ids(bench.upgrade(legacy)), {"multi-drafter-mtp-q4": "mtp", "multi-drafter-dflash2-q4": "dflash2"})
        self.assertEqual(bench.validate(legacy, REGISTRY), [])
        # One measured drafter stays canonical, as before.
        self.assertEqual(ids(bench.upgrade(self.legacy())), {"multi-drafter-q4": "mtp"})
        # Values, runs and results are kept.
        upgraded = {s["id"]: s for s in bench.upgrade(legacy, "dflash2")["suites"]}
        single = {s["id"]: s for s in bench.upgrade(self.legacy())["suites"]}
        self.assertEqual(upgraded["multi-drafter-mtp-q4"]["results"], single["multi-drafter-q4"]["results"])
        self.assertEqual([r["metrics"] for r in upgraded["multi-drafter-q4"]["results"]],
                         [r["metrics"] for r in legacy["suites"][-1]["results"]])

    def served(self) -> dict:
        """A /2 document serving DFlash2, with its TODO drafter suites."""
        from gufo.benchmarks.migrate import migrate_document

        document = minimal()
        document["model"]["drafter"] = "dflash2"
        return migrate_document(document, REGISTRY)[0]

    def test_canonical_drafter_suites_hold_the_served_drafter(self):
        document = self.served()
        other = copy.deepcopy(bench.matching_suites(document, "single-drafter")[0])
        other["fixed"]["drafter"] = "mtp"
        document["suites"][1] = copy.deepcopy(other)  # the canonical suite, now of MTP
        self.assertTrue(any("measures drafter 'mtp', but the model serves 'dflash2'" in p
                            and "name it single-drafter-mtp" in p for p in bench.validate(document, REGISTRY)))
        document = self.served()
        document["suites"].append(dict(copy.deepcopy(other), id="single-drafter-mtp"))
        self.assertEqual(bench.validate(document, REGISTRY), [])
        self.assertEqual([s["id"] for s in bench.matching_suites(document, "single-drafter")], ["single-drafter"])
        served = dict(copy.deepcopy(other), id="single-drafter-dflash2")
        served["fixed"]["drafter"] = "dflash2"
        document["suites"].append(served)
        self.assertTrue(any("go in single-drafter, the canonical suite" in p for p in bench.validate(document, REGISTRY)))

    def test_migrate_moves_another_drafter_out_of_the_canonical_suites(self):
        from gufo.benchmarks.migrate import migrate_dir

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "demo"
            (model / "artifacts").mkdir(parents=True)
            document = bench.upgrade(self.legacy())  # /2 of the earlier rule: multi-drafter-q4 holds MTP
            document["model"].update(id="demo", drafter="dflash2", max_context=40960)
            (model / "benchmarks.json").write_text(json.dumps(document), encoding="utf-8")
            (model / "BENCHMARKS.md").write_text("<!-- bench:multi-drafter-q4 -->\n<!-- /bench -->\n", encoding="utf-8")
            config = {"schema": "gufo-model-bench/1", "speculative": {"mode": "mtp"}, "tables": {
                "single-drafter": {"speculative": True, "prompt_tokens": 2048, "output_tokens": 128, "depths": [0],
                                   "context": 4096, "workloads": {"single-drafter": {}, "single-drafter-repetition": {}}},
                "multi-drafter": {"per_variant": True, "context": 4096}}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            migrate_dir(model, REGISTRY)
            self.assertEqual(migrate_dir(model, REGISTRY, check=True), [])
            migrated = bench.load(model / "benchmarks.json")
            self.assertEqual(bench.validate(migrated, REGISTRY), [])
            moved = next(s for s in migrated["suites"] if s["id"] == "multi-drafter-mtp-q4")
            self.assertEqual(moved["results"], document["suites"][-2]["results"])  # lossless
            planned = {s["id"]: s["fixed"]["drafter"] for s in migrated["suites"] if "drafter" in s["fixed"]}
            self.assertEqual(planned, {"single-drafter": "dflash2", "multi-drafter-default": "dflash2",
                                       "multi-drafter-mtp-q4": "mtp"})
            self.assertIn("<!-- bench:multi-drafter-mtp-q4 -->", (model / "BENCHMARKS.md").read_text(encoding="utf-8"))
            tables = json.loads((model / "artifacts" / "bench.json").read_text(encoding="utf-8"))["tables"]
            self.assertEqual(list(tables), ["single-drafter-mtp", "multi-drafter-mtp"])
            self.assertEqual(list(tables["single-drafter-mtp"]["workloads"]),
                             ["single-drafter-mtp", "single-drafter-mtp-repetition"])

    def test_migrate_writes_lf(self):
        from gufo.benchmarks.migrate import migrate_dir

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "demo"
            model.mkdir()
            (model / "benchmarks.json").write_text(json.dumps(self.legacy()), encoding="utf-8")
            (model / "BENCHMARKS.md").write_text("<!-- bench:multi-mtp-q4 -->\n<!-- /bench -->\n", encoding="utf-8")
            calls = []
            real = Path.write_text

            def write_text(path, *args, **kwargs):
                calls.append(kwargs.get("newline"))
                return real(path, *args, **kwargs)

            with mock.patch.object(Path, "write_text", write_text), \
                    mock.patch.dict("gufo.benchmarks.migrate.MODEL_FIELDS", {"demo": {"max_context": 40960}}):
                migrate_dir(model, REGISTRY)
        self.assertEqual(calls, ["\n", "\n"])  # Windows would write CRLF otherwise

    def test_bench_json_measuring_another_drafter_is_a_notice(self):
        module = self.check_benchmarks()
        document = minimal()
        document["model"]["drafter"] = "dflash2"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "src" / "models" / "demo" / "extension.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"providers": [{"serving": {"draft_options": {"dflash2": "--dflash-model"}}}],
                                            "models": [{"components": [{"option": "--dflash-model",
                                                                        "install": "default"}]}]}), encoding="utf-8")
            model = root / "docs" / "demo"
            (model / "artifacts").mkdir(parents=True)
            config = {"speculative": {"mode": "mtp"}, "tables": {"single-drafter-mtp": {"speculative": True}}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            errors, notices = module.drafter_problems(root, model, document)
            self.assertEqual(errors, [])
            self.assertIn("an error after the DFlash2 re-measurement campaign", notices[0])
            config["tables"] = {"single-drafter": {"speculative": True}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            errors, _ = module.drafter_problems(root, model, document)
            self.assertIn("would store drafter 'mtp' in the canonical suites", errors[0])
            # Sources that match no extension manifest cannot be checked: reported, not skipped.
            document["model"]["sources"] = ["src/models/other/**"]
            errors, _ = module.drafter_problems(root, model, document)
            self.assertIn("match no src/models/*/extension.json", errors[0])

    def test_a_package_names_the_drafter_it_brings(self):
        module = self.check_benchmarks()
        document = minimal()
        document["model"]["drafter"] = "mtp"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "src" / "models" / "demo" / "extension.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"providers": [{"serving": {"hip": False}}]}), encoding="utf-8")
            errors, _ = module.drafter_problems(root, root / "docs" / "demo", document)
            self.assertIn("the model's extension installs no drafter", errors[0])
            document["model"]["package"] = {"repo": "owner/name", "revision": "0" * 40}
            self.assertEqual(module.drafter_problems(root, root / "docs" / "demo", document), ([], []))

    def test_bench_json_tables_of_another_drafter_are_named_for_it(self):
        module = self.check_benchmarks()
        document = minimal()
        document["model"]["drafter"] = "dflash2"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "src" / "models" / "demo" / "extension.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"providers": [{"serving": {"draft_options": {"dflash2": "--dflash-model"}}}],
                                            "models": [{"components": [{"option": "--dflash-model",
                                                                        "install": "default"}]}]}), encoding="utf-8")
            model = root / "docs" / "demo"
            (model / "artifacts").mkdir(parents=True)
            config = {"speculative": {"mode": "dflash2"}, "drafters": {"mtp": {"mode": "mtp"}},
                      "tables": {"single-drafter": {"speculative": True},
                                 "single-drafter-mtp": {"speculative": True, "drafter": "mtp"},
                                 "multi-drafter-mtp": {"modes": ["mtp"], "drafter": "mtp"}}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(module.drafter_problems(root, model, document), ([], []))
            config["tables"]["multi-extra"] = {"modes": ["mtp"], "drafter": "mtp"}
            config["tables"]["single-drafter-dspark"] = {"speculative": True, "drafter": "dspark"}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            errors, _ = module.drafter_problems(root, model, document)
            self.assertEqual(len(errors), 2)
            self.assertIn("name it multi-drafter-mtp", errors[0])
            self.assertIn("no `drafters.dspark` block", errors[1])

    def check_benchmarks(self):
        spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_summaries_name_the_served_drafter(self):
        labels = {"dflash2": "DFlash2", "mtp": "MTP", "dspark": "DSpark"}
        for path in MODELS:
            model = bench.load(path)["model"]
            if model.get("drafter"):
                with self.subTest(model=model["id"]):
                    self.assertIn(f"{labels[model['drafter']]} drafter", model["summary"])

    def test_missing_canonical_cells_are_notices(self):
        document = minimal()
        notices = bench.notices(document, REGISTRY)
        self.assertIn("single-ar: fixed prompt_tokens is None, the profile's is 2048; outside the comparison "
                      "until re-measured", notices)
        todo = next(n for n in notices if n.startswith("single-ar:") and "TODO" in n)
        self.assertIn("5 of 6 canonical cells not measured (TODO): depth 4096;", todo)
        self.assertTrue(any(n.startswith("memory:") and "pp2048 + tg128" in n for n in notices), notices)
        # An extra depth is kept but stays outside the comparison.
        extra = copy.deepcopy(document["suites"][0]["results"][0])
        extra["params"] = {"depth": 12288}
        document["suites"][0]["results"].append(extra)
        self.assertEqual(bench.validate(document, REGISTRY), [])
        self.assertIn(todo, bench.notices(document, REGISTRY))

    def test_highlights_derive_from_the_profile(self):
        document = minimal()
        shown = bench.highlights(document, REGISTRY)
        self.assertEqual([h["label"] for h in shown], ["Prefill", "Decode", "Decode, 8 users"])
        decode = shown[1]
        self.assertEqual((decode["suite"], decode["over"]), ("single-ar", "depth"))
        self.assertEqual([p["params"]["depth"] for p in decode["points"]], [0, 4096, 8192, 16384, 32768, 36864])
        self.assertIsNotNone(decode["points"][0]["result"])
        self.assertIsNone(decode["points"][1]["result"])
        self.assertEqual(shown[2]["points"], [{"params": {"concurrency": 8}, "result": None}])

    def per_variant(self) -> dict:
        """minimal() with Q4 and Q8 variants: single-ar-q4 measured, multi-ar only for Q8."""
        document = minimal()
        document["model"]["variants"] = {"q4": {"label": "Q4"}, "q8": {"label": "Q8"}}
        for suite in document["suites"]:
            if suite["id"] in ("single-ar", "multi-ar"):
                variant = "q4" if suite["id"] == "single-ar" else "q8"
                suite.update(id=f"{suite['id']}-{variant}", variant=variant)
            elif suite["id"] == "loading":
                suite["results"][0]["params"]["model_variant"] = "q4"
                suite["results"][1]["params"]["model_variant"] = "q4"
        multi = next(s for s in document["suites"] if s["id"] == "multi-ar-q8")
        multi["results"][0]["params"]["concurrency"] = 8
        return document

    def test_highlights_show_one_variant(self):
        document = self.per_variant()
        self.assertEqual(bench.validate(document, REGISTRY), [])
        shown = {h["label"]: h for h in bench.highlights(document, REGISTRY)}
        self.assertEqual(shown["Decode"]["suite"], "single-ar-q4")
        self.assertIsNotNone(shown["Decode"]["points"][0]["result"])
        # Q4 has no multi-user suite: the card reads not measured yet, never Q8's number.
        self.assertEqual(shown["Decode, 8 users"]["suite"], "multi-ar-q4")
        self.assertEqual([p["result"] for p in shown["Decode, 8 users"]["points"]], [None])
        document["model"]["default_variant"] = "q8"
        shown = {h["label"]: h for h in bench.highlights(document, REGISTRY)}
        self.assertEqual((shown["Decode"]["suite"], shown["Decode, 8 users"]["suite"]), ("single-ar-q8", "multi-ar-q8"))
        self.assertIsNotNone(shown["Decode, 8 users"]["points"][0]["result"])
        document["model"]["default_variant"] = "q2"
        self.assertTrue(any("default_variant" in p for p in bench.validate(document, REGISTRY)))

    def test_the_drafter_highlight_shows_the_served_drafter_only(self):
        document = self.served()
        other = copy.deepcopy(bench.matching_suites(document, "single-drafter")[0])
        other["fixed"]["drafter"] = "mtp"
        other["results"][0].update(status="measured", run="r1", metrics={
            "prefill_tok_s": {"value": 1.0}, "decode_tok_s": {"value": 2.0}})
        document["suites"] = [s for s in document["suites"] if s["id"] != "single-drafter"] + [other]
        # A file of the earlier rule (before migrate): its canonical suite still holds MTP.
        shown = {h["label"]: h for h in bench.highlights(document, REGISTRY)}
        self.assertEqual({k: h["suite"] for k, h in shown.items()}, {
            "Prefill": "single-drafter", "Decode": "single-drafter", "Decode, 8 users": "multi-drafter"})
        self.assertEqual({p["result"] for p in shown["Decode"]["points"]}, {None})
        # The served drafter's own numbers are shown, not the AR ones.
        other["fixed"]["drafter"] = "dflash2"
        shown = {h["label"]: h for h in bench.highlights(document, REGISTRY)}
        self.assertIn(2.0, [p["result"]["metrics"]["decode_tok_s"]["value"]
                            for p in shown["Decode"]["points"] if p["result"]])
        # A model serving no drafter shows its AR suites.
        self.assertEqual([h["suite"] for h in bench.highlights(minimal(), REGISTRY)],
                         ["single-ar", "single-ar", "multi-ar"])

    def test_a_drafted_highlight_names_a_drafter_suite(self):
        registry = copy.deepcopy(REGISTRY)
        self.assertEqual(bench.validate_registry(registry), [])
        registry["profiles"]["llm"]["highlights"][0]["drafted"]["suite"] = "multi-ar"
        self.assertTrue(any("highlights[0].drafted: needs a drafter suite" in p
                            for p in bench.validate_registry(registry)))

    def test_curves_without_max_context_follow_the_measured_canonical_depths(self):
        legacy = self.legacy()  # /1: no max_context
        single = legacy["suites"][0]
        for depth in (4096, 12288):  # 12,288 is measured, but no canonical depth
            single["results"].append(dict(copy.deepcopy(single["results"][0]), params={"depth": depth}))
        prefill = bench.highlights(bench.upgrade(legacy), REGISTRY)[0]
        self.assertEqual([p["params"]["depth"] for p in prefill["points"]], [0, 4096])
        self.assertTrue(all(p["result"] for p in prefill["points"]))
        self.assertEqual(bench.validate(legacy, REGISTRY, require_sources=False), [])
        # A /2 file must name it, an extension's too.
        document = minimal()
        del document["model"]["max_context"]
        self.assertTrue(any(p.startswith("model.max_context: required")
                            for p in bench.validate(document, REGISTRY, require_sources=False)))

    def test_deep_depths_keep_their_tolerance_free(self):
        module = self.check_benchmarks()
        document = minimal()
        document["model"]["max_context"] = 1048576
        depths = [c["depth"] for c in bench.canonical_cells(document, REGISTRY["profiles"]["llm"]["suites"]["single-ar"])]
        self.assertEqual(depths[-1], 1000000)  # the grid ends at 1,000,000, below the 1,040,384 ceiling
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "artifacts").mkdir()
            table = {"prompt_tokens": 2048, "output_tokens": 128, "depths": depths, "context": 133760,
                     "long_context": 1048576}
            (model / "artifacts" / "bench.json").write_text(json.dumps({"tables": {"single-ar": table}}),
                                                            encoding="utf-8")
            self.assertEqual(module.bench_config_problems(model, document, REGISTRY, bench), [])
            table["depths"] = depths + [1044480]
            (model / "artifacts" / "bench.json").write_text(json.dumps({"tables": {"single-ar": table}}),
                                                            encoding="utf-8")
            problems = module.bench_config_problems(model, document, REGISTRY, bench)
        self.assertTrue(any("depths [1044480] do not fit" in p for p in problems), problems)

    def test_tp2_tables_keep_one_host_out_of_its_unsupported_depth(self):
        from gufo.model_bench.tp2 import render_table, tables

        config = load_config(ROOT, "qwen3.8-flash-next")
        self.assertIn("single-drafter-mtp-tp2", tables(config))  # bench.json measures MTP
        config.__dict__["platform"] = "Strix Halo"  # the pair's platform; the card's default is another
        self.assertIn("| 258,048 | — | 1659.22 | — | — | 36.48 | — |", render_table(config, "single-ar-tp2"))
        self.assertIn("| 258,048 | — | 1642.23 | — |", render_table(config, "single-drafter-mtp-tp2"))
        document = bench.load(ROOT / "docs" / "internal" / "models" / "qwen3.8-flash-next" / "benchmarks.json")
        one_host = next(r for s in document["suites"] if s["id"] == "single-ar-tp2" for r in s["results"]
                        if r["params"] == {"depth": 258048, "tp_ranks": 1})
        self.assertEqual(one_host["status"], "unsupported")
        self.assertIn("One host cannot hold", one_host["reason"])

    def test_tp2_tables_name_the_pairs_own_weights(self):
        from gufo.model_bench.tp2 import render_table

        config = load_config(ROOT, "deepseek-v4.1-flash")
        self.assertTrue(render_table(config, "single-ar-tp2").startswith("| DS4.1 Flash UD-Q2_K_XL AR<br>"))
        self.assertTrue(render_table(config, "multi-drafter-tp2").startswith("| DS4.1 Flash UD-Q2_K_XL DSpark<br>"))

    def test_a_served_drafter_needs_drafter_suites(self):
        document = minimal()
        document["model"]["drafter"] = "dflash2"
        problems = bench.validate(document, REGISTRY)
        self.assertTrue(any("serves drafter 'dflash2'" in p and "'single-drafter'" in p for p in problems), problems)
        from gufo.benchmarks.migrate import migrate_document

        migrated, _ = migrate_document(document, REGISTRY)
        self.assertEqual(bench.validate(migrated, REGISTRY), [])
        self.assertIn("required suite 'single-drafter' has no measured result (TODO)", bench.notices(migrated, REGISTRY))
        single = bench.matching_suites(migrated, "single-drafter")[0]
        self.assertEqual(single["fixed"]["drafter"], "dflash2")
        self.assertEqual(len(single["results"]), 12)  # six depths, two workloads, all TODO

    def test_migrate_a_model_directory(self):
        from gufo.benchmarks.migrate import migrate_dir

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "demo"
            (model / "artifacts" / "charts").mkdir(parents=True)
            legacy = self.legacy()
            legacy["model"]["id"] = "demo"
            (model / "benchmarks.json").write_text(json.dumps(legacy), encoding="utf-8")
            (model / "BENCHMARKS.md").write_text("<!-- bench:multi-mtp-q4 -->\n<!-- /bench -->\n\n"
                                                 "![MTP](artifacts/charts/multi-mtp-q4.svg)\n", encoding="utf-8")
            (model / "artifacts" / "charts" / "multi-mtp-q4.svg").write_text("<svg/>", encoding="utf-8")
            config = {"schema": "gufo-model-bench/1", "speculative": {"mode": "mtp"}, "tables": {
                "single-ar": {"prompt_tokens": 2048, "output_tokens": 128, "depths": [0, 12288], "context": 15000},
                "single-mtp": {"speculative": True, "prompt_tokens": 2048, "output_tokens": 128, "depths": [0],
                               "context": 4096, "workloads": {"single-mtp": {}, "single-mtp-repetition": {}}}}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            with mock.patch.dict("gufo.benchmarks.migrate.MODEL_FIELDS", {"demo": {"max_context": 40960}}):
                self.assertTrue(migrate_dir(model, REGISTRY, check=True))
                self.assertTrue(migrate_dir(model, REGISTRY))
                self.assertEqual(migrate_dir(model, REGISTRY, check=True), [])  # idempotent
            self.assertIn("<!-- bench:multi-drafter-q4 -->", (model / "BENCHMARKS.md").read_text(encoding="utf-8"))
            self.assertTrue((model / "artifacts" / "charts" / "multi-drafter-q4.svg").exists())
            tables = json.loads((model / "artifacts" / "bench.json").read_text(encoding="utf-8"))["tables"]
            self.assertEqual(list(tables), ["single-ar", "single-drafter"])
            self.assertEqual(list(tables["single-drafter"]["workloads"]), ["single-drafter", "single-drafter-repetition"])
            self.assertEqual(tables["single-ar"]["depths"], [0, 4096, 8192, 12288, 16384, 32768, 36864])
            self.assertEqual(tables["single-ar"]["long_context"], 40960)
            document = bench.load(model / "benchmarks.json")
            self.assertEqual(document["model"]["max_context"], 40960)
            self.assertEqual(bench.validate(document, REGISTRY), [])

    def test_migrate_never_plans_a_retired_drafter(self):
        from gufo.benchmarks.migrate import migrate_dir

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "inkling-2-mini"
            model.joinpath("artifacts").mkdir(parents=True)
            legacy = self.legacy()
            legacy["model"]["id"] = "inkling-2-mini"
            legacy["suites"] = [s for s in legacy["suites"] if s["id"] != "multi-mtp-q4"]
            (model / "benchmarks.json").write_text(json.dumps(legacy), encoding="utf-8")
            config = {"schema": "gufo-model-bench/1", "speculative": {"mode": "dspark", "label": "DSpark"},
                      "tables": {"single-dspark": {"speculative": True, "prompt_tokens": 2048, "output_tokens": 128,
                                                   "depths": [0], "context": 4096}}}
            (model / "artifacts" / "bench.json").write_text(json.dumps(config), encoding="utf-8")
            fields = {"inkling-2-mini": {"max_context": 40960, "drafter": "dflash2"}}
            with mock.patch.dict("gufo.benchmarks.migrate.MODEL_FIELDS", fields), redirect_stderr(io.StringIO()):
                migrate_dir(model, REGISTRY)
                self.assertTrue(migrate_dir(model, REGISTRY, check=True))  # bench.json still needs a hand
            document = bench.load(model / "benchmarks.json")
            planned = {s["id"]: s["fixed"]["drafter"] for s in document["suites"] if s["id"] in bench.DRAFTER_SUITES}
            self.assertEqual(planned, {"single-drafter": "dflash2", "multi-drafter": "dflash2"})

    def test_deep_depths_get_a_long_context_server(self):
        from gufo.model_bench.llm import context_groups

        self.assertEqual(context_groups([0, 131072, 258048], 133760, 262144, 2176),
                         [(133760, [0, 131072]), (262144, [258048])])
        self.assertEqual(context_groups([0, 131072], 133760, None, 2176), [(133760, [0, 131072])])

    def run_single_q4(self, *, start_fails: bool = False, killed_at: int | None = None,
                      context: int | None = None) -> tuple[list, dict | None]:
        """run_single on qwen3.8-27b single-ar-q4 with fake servers: (server contexts, stored rows)."""
        from gufo.model_bench.llm import Session, run_single

        with tempfile.TemporaryDirectory() as directory:
            config = load_config(ROOT, "qwen3.8-27b")
            config.artifacts_override = Path(directory)
            config.files = {"gguf": {k: Path(__file__) for k in ("default", "q4", "q8")}}
            session = Session(config, "gufo", gufo_binary=Path("gufo"), reference_binary="llama-server", source={},
                              fingerprint={}, log_dir=Path(directory), document="", todo_only=False, context=context)
            contexts = []

            def server(table, **options):
                contexts.append(options["context"])
                fake = mock.MagicMock(command=["gufo", "serve", "--context", str(options["context"])])
                fake.process.poll.return_value = -9 if killed_at is not None else None
                if start_fails and options["context"] > 200000:
                    fake.__enter__.side_effect = RuntimeError("server exited with 1 before readiness")
                return fake

            def measure(*args, **kwargs):
                if kwargs["depth"] == killed_at:
                    raise OSError("connection reset")
                return mock.MagicMock(prefill_tokens_per_second=1.0, decode_tokens_per_second=1.0,
                                      draft_acceptance=None, draft_tokens=0, draft_accepted_tokens=0,
                                      completion_tokens=128, cached_prompt_tokens=0, prefill_tokens=2048)

            session.server, session.request, session.store = server, mock.MagicMock(), mock.MagicMock()
            session.artifact = mock.MagicMock(side_effect=lambda table, **kwargs: {})
            tokenizer = mock.MagicMock(ratio=1.0, overhead=0)
            tokenizer.words_for.return_value = 1
            with (mock.patch("gufo.model_bench.llm.Tokenizer", return_value=tokenizer),
                  mock.patch("gufo.model_bench.llm.wait_process_exit"),
                  mock.patch("gufo.model_bench.llm._measure_depth", side_effect=measure),
                  redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised):
                run_single(session, config.table("single-ar-q4"))
            self.exit_message = str(raised.exception)
            stored = session.store.call_args.args[1]["rows"] if session.store.call_args else None
            return contexts, stored

    def test_a_context_override_refuses_depths_it_cannot_hold(self):
        contexts, _ = self.run_single_q4(context=65536)
        self.assertEqual(contexts, [])  # fails before any server starts
        self.assertIn("--context 65536 cannot hold depth(s) 65536, 131072, 258048", self.exit_message)

    def test_an_oom_kill_marks_the_deeper_depths_unavailable(self):
        contexts, rows = self.run_single_q4(killed_at=65536)
        self.assertEqual(contexts, [262144])  # one Gufo server sized for the deepest depth serves them all
        self.assertEqual([d for d, row in rows.items() if "unavailable" in row], ["65536", "131072", "258048"])


class MeasureDepthTest(unittest.TestCase):
    """Sizing of the measured turn against a server that counts 1.5 tokens per word."""

    def measure(self, fixed: int, depths: list[int], *, warmup: bool = False) -> list[tuple[int, str, int, int]]:
        """(depth, turn text, cache_n, prompt_n) per measured request; `fixed` tokens open every prompt."""
        from gufo.model_bench.llm import Tokenizer, _measure_depth

        turn = 6  # template tokens around one turn
        requests: list[tuple[int, str, int, int]] = []

        def tokens(messages):
            return fixed + sum(turn + round(1.5 * len(m["content"].split())) for m in messages)

        def request(_url, text, output_tokens, *, messages=None, **_):
            messages = messages or [{"role": "user", "content": text}]
            cached = tokens(messages[:-1]) if len(messages) > 1 else 0
            requests.append((depth, text, cached, tokens(messages) - cached))
            return mock.MagicMock(prompt_tokens=tokens(messages), cached_prompt_tokens=cached,
                                  prefill_tokens=tokens(messages) - cached, completion_tokens=output_tokens)

        session = mock.MagicMock(tokenizer_calibration={}, request=request)
        session.chat_text.return_value = "a short reply"
        depth = -1
        tokenizer = Tokenizer(session, "http://unused")
        tokenizer.count = lambda text: round(1.5 * len(text.split()))
        self.overhead, self.ratio = tokenizer.overhead, tokenizer.ratio
        requests.clear()
        with redirect_stdout(io.StringIO()):
            for depth in depths:
                for repetition in ([-1] if warmup else []) + [0, 1]:
                    _measure_depth(session, "http://unused", tokenizer, depth=depth, prompt_tokens=2048,
                                   output_tokens=128, fraction=0.005, seed=1, repetition=repetition,
                                   warmup=repetition < 0)
        return requests

    def test_fixed_template_turns_count_in_the_prefix_above_depth_0(self):
        requests = self.measure(186, [0, 4096, 8192])
        # The first turn above depth 0 comes out short by the fixed turns; no later one does.
        self.assertEqual([d for d, *_ in requests], [0, 0, 4096, 4096, 4096, 8192, 8192])
        self.assertLess(requests[2][3], 2048 - 150)
        for depth, _, cached, prefill in requests[:2] + requests[3:]:
            self.assertLessEqual(abs(cached - depth), 32)
            self.assertLessEqual(abs(prefill - 2048), 32)

    def test_a_warm_up_corrects_the_turn_before_the_timed_requests(self):
        requests = self.measure(186, [4096], warmup=True)
        self.assertEqual(len(requests), 3)
        for _, _, _, prefill in requests[1:]:
            self.assertLessEqual(abs(prefill - 2048), 32)

    def test_a_template_without_fixed_turns_keeps_its_prompts(self):
        from gufo.model_bench.llm import turn_prompt

        requests = self.measure(0, [0, 4096])
        self.assertEqual([text for _, text, *_ in requests],
                         [turn_prompt(2048 - self.overhead, self.ratio, task="prose", depth=depth, repetition=repetition)
                          for depth in (0, 4096) for repetition in (0, 1)])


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


    def _repo(self, directory: str) -> tuple[Path, str]:
        root = Path(directory)
        self.git(root, "init", "-q", "-b", "main")
        for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
            self.git(root, "config", key, value)
        (root / "src").mkdir()
        (root / "src" / "a.cpp").write_text("".join(f"int a{i};\n" for i in range(20)))
        self.git(root, "add", ".")
        self.git(root, "commit", "-qm", "base")
        return root, self.git(root, "rev-parse", "HEAD").strip()

    def test_working_copy_and_commit_give_the_same_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root, base = self._repo(directory)
            (root / "src" / "a.cpp").write_text("".join(f"int a{i};\n" for i in range(20) if i != 7))
            (root / "src" / "new.cpp").write_text("int n;\n")  # untracked, as in a jj working copy
            (root / "tests").mkdir()
            (root / "tests" / "t.cpp").write_text("int t;\n")
            working = bench.code_patch_id(root, base=base)
            self.assertIsNotNone(working)
            self.git(root, "add", "src")
            self.git(root, "commit", "-qm", "code")
            self.assertEqual(bench.code_patch_id(root, "HEAD", base), working)
            self.assertEqual(self.git(root, "status", "--porcelain"), "?? tests/\n")

    def test_user_config_does_not_change_the_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root, base = self._repo(directory)
            (root / "src" / "a.cpp").write_text("".join(f"int a{i};\n" for i in range(20) if i not in (3, 12)))
            self.git(root, "commit", "-qam", "code")
            expected = bench.code_patch_id(root, "HEAD", base)
            for key, value in (("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true"),
                               ("diff.context", "5"), ("diff.interHunkContext", "9"),
                               ("color.diff", "always"), ("color.ui", "always"),
                               ("diff.external", "false"), ("diff.algorithm", "patience"),
                               ("diff.renames", "copies"), ("diff.relative", "true")):
                self.git(root, "config", key, value)
            with mock.patch.dict(os.environ, {"GIT_DIFF_OPTS": "--unified=7", "GIT_EXTERNAL_DIFF": "false"}):
                self.assertEqual(bench.code_patch_id(root, "HEAD", base), expected)
                self.assertEqual(bench.code_patch_id(root, base=base), expected)

    def test_git_failure_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self._repo(directory)
            with self.assertRaises(bench.PatchIdError):
                bench.code_patch_id(root, base="no-such-base")

    def test_unmeasured_paths_match_the_pathspec(self):
        paths = ["src/a.cpp", "docs/x.json", "tests/t.py", "src/m/tests/t.cpp", "src/README.md",
                 ".github/workflows/x.yml", "tools/ci/x.py", "tools/bench/x.py", "testsuite/x.cpp",
                 "src/models/m/functional/f.json", "src/models/m/reference/r.py", "src/models/m/tools/p.cpp",
                 "src/models/m/text/tools/t.py", "src/models/m/tools.cpp", "src/models/tools/x.cpp",
                 "src/families/f/reference/r.cpp"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.git(root, "init", "-q")
            for path in paths:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text("x\n")
            self.git(root, "add", ".")
            listed = set(self.git(root, "ls-files", "--", *bench.CODE_PATHSPEC).split())
        self.assertEqual(listed, {p for p in paths if bench.is_measured(p)})
        self.assertEqual(listed, {"src/a.cpp", "tools/bench/x.py", "testsuite/x.cpp", "src/models/m/tools.cpp",
                                  "src/models/tools/x.cpp", "src/families/f/reference/r.cpp"})


def _check_benchmarks():
    spec = importlib.util.spec_from_file_location("check_benchmarks", ROOT / "tools/ci/check-benchmarks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompanionRunnerTest(unittest.TestCase):
    """CPU-only parts of the companion and studio runner and its samples check."""

    def test_background_cpu_accounting(self):
        from gufo.model_bench import cpu_load

        # Seven system CPU seconds minus two server seconds over two wall seconds.
        start = (10., 50., 8.)
        self.assertEqual(cpu_load.other_cpus(start, (12., 57., 10.)), 2.5)
        self.assertEqual(cpu_load.other_cpus(start, (11., 51., 9.01)), 0.)
        self.assertIsNone(cpu_load.other_cpus(start, None))
        self.assertIsNone(cpu_load.other_cpus(start, start))
        self.assertIsNone(cpu_load.other_cpus(start, (11., 49., 9.)))
        self.assertIsNone(cpu_load.sample(None))
        with mock.patch.object(cpu_load.sys, "platform", "linux"), mock.patch.object(
                cpu_load, "_linux_seconds", side_effect=PermissionError):
            self.assertIsNone(cpu_load.sample(42))

    def test_background_cpu_linux_counters(self):
        from gufo.model_bench import cpu_load

        stat = b"cpu 100 20 30 400 50 6 7 8 9 10"
        process = b"42 (worker ) thread) S " + b"0 " * 10 + b"23 7 1 1"
        with mock.patch.object(os, "sysconf", return_value=100, create=True), \
                mock.patch.object(Path, "open", mock.mock_open(read_data=stat)), \
                mock.patch.object(Path, "read_bytes", return_value=process):
            self.assertEqual(cpu_load._linux_seconds(42), (1.63, 0.3))

    def asr_single_load(self, samples):
        """Notes of a run with one warm-up and two measured pairs, and the order of its calls."""
        from gufo.model_bench import companion

        calls, values = [], iter(samples)

        def request(_url, _wav, *, stream):
            calls.append("stream" if stream else "json")
            return reply

        def sample(_pid):
            calls.append("sample")
            return next(values)

        session, table, reply = mock.MagicMock(), mock.Mock(), mock.Mock()
        session.samples = False
        session.warmups.return_value, session.reps.return_value = 1, 2
        table.id, table.spec = "single", {"title": "ASR", "axes": [], "metrics": []}
        reply.wall_s, reply.first_s, reply.headers = 0.5, 0.1, {}
        reply.json.return_value = {"text": "test"}
        with mock.patch.object(companion, "asr_clip", return_value=(bytes(32000), 16000)), \
                mock.patch.object(companion, "wav_bytes", return_value=b"wave"), \
                mock.patch.object(companion, "wait_process_exit"), \
                mock.patch.object(companion, "asr_request", side_effect=request), \
                mock.patch.object(companion.cpu_load, "sample", side_effect=sample):
            companion.run_asr_single(session, table)
        return session.record.call_args.args[-1], calls

    def test_asr_load_note_excludes_warmup_and_stream(self):
        notes, calls = self.asr_single_load([(1., 10., 3.), (2., 14., 4.), None, None])
        # Only the measured JSON requests lie between two samples.
        self.assertEqual(calls, ["stream", "json", *["stream", "sample", "json", "sample"] * 2])
        self.assertIn("median 3.00", notes[-1])
        self.assertIn("1/2 samples", notes[-1])

    def test_asr_load_note_needs_a_sample(self):
        notes, _ = self.asr_single_load([None] * 4)
        self.assertFalse([note for note in notes if "CPUs busy" in note])

    def test_server_timing_and_image_stages(self):
        from gufo.model_bench import companion

        self.assertEqual(companion.server_timing({"server-timing": "features;dur=12.5, text_decoder;dur=400"}),
                         {"features": 0.0125, "text_decoder": 0.4})
        with tempfile.TemporaryDirectory() as scratch:
            log = Path(scratch) / "server.log"
            log.write_text("old prompt_ms=1 denoise_ms=2 vae_ms=3 total_ms=6\n"
                           "req prompt_ms=86 denoise_ms=17780 vae_ms=410 total_ms=18300\n")
            stages = companion.image_stages(log, 0)
            self.assertAlmostEqual(stages["denoise_s"], 17.78)
            self.assertEqual(companion.image_stages(log, log.stat().st_size), {})

    def test_every_in_tree_bench_json_has_a_runner(self):
        from gufo.model_bench import companion

        for path in sorted((ROOT / "docs/internal/models").glob("*/artifacts/bench.json")):
            config = json.loads(path.read_text(encoding="utf-8"))
            if config["category"] != "llm":
                self.assertIn(config["category"], companion.RUNNERS, path)
                for table, spec in config["tables"].items():
                    self.assertTrue({"title", "axes", "metrics"} <= set(spec), f"{path}: {table}")

    def test_decision_requests_are_the_same_for_every_model(self):
        from gufo.model_bench import companion

        inputs = json.loads((ROOT / companion.DECISION_INPUTS / "inputs.json").read_text(encoding="utf-8"))
        points = REGISTRY["profiles"]["decision"]["suites"]["requests"]["points"]
        for point in points:
            with self.subTest(point=point):
                body = companion.decision_request(ROOT, inputs, point, 7, media=False)
                self.assertEqual(len(body["state"].split()), point["input_words"])
                self.assertEqual(len(body["questions"]), point["questions"])
                self.assertTrue({q["type"] for q in body["questions"].values()} <= {"noul", "choice", "score"})
                other = companion.decision_request(ROOT, inputs, point, 8, media=False)
                self.assertEqual(body["state"].split()[2:], other["state"].split()[2:])
                self.assertNotEqual(body["state"].split()[:2], other["state"].split()[:2])
        picture = companion.decision_request(ROOT, inputs, points[4], 1)["images"]
        self.assertTrue(picture[0].startswith("data:image/jpeg;base64,/9j/"))
        # The bench.json a new decision model starts from measures the canonical cells.
        config = json.loads((ROOT / companion.DECISION_INPUTS / "bench.json").read_text(encoding="utf-8"))
        suites = REGISTRY["profiles"]["decision"]["suites"]
        self.assertEqual(set(config["tables"]), set(suites))
        for table, spec in config["tables"].items():
            self.assertEqual((spec["axes"], spec["metrics"], spec["fixed"]),
                             (suites[table]["axes"], suites[table]["metrics"], suites[table].get("fixed", {})))
        self.assertEqual(config["tables"]["requests"]["points"], points)
        self.assertEqual([p["workload"] for p in config["tables"]["memory"]["points"]],
                         suites["memory"]["grid"]["workload"])

    @staticmethod
    def _encode(source: Path, target: Path, _args: list) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes()[:16])

    def _decision_run(self, directory: Path, *, ignores_pictures: bool = False, examples: list | None = None,
                      audio_status: int = 400, max_words: int = 4096, own_format: bool = False,
                      answers_examples: bool = False, edit=lambda tables: None) -> dict:
        """`model-bench run` of an extension's decision model without audio, against a stub server."""
        from gufo.model_bench import companion

        class Stub(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status = audio_status if "files" in body else 400 if len(body["state"].split()) > max_words else 200
                if own_format and not (answers_examples and "Ticket" not in body["state"]):
                    status = 400
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                tokens = len(body["state"].split()) + 8 * len(body["questions"])
                tokens += 0 if ignores_pictures else 1024 * len(body.get("images", []) + body.get("files", []))
                if "expected" in json.dumps(body):
                    raise AssertionError("the server saw an expected answer")
                reply = json.dumps({"answers": {k: {"type": q["type"], "noul": 0.25} for k, q in body["questions"].items()},
                                    "usage": {"input_tokens": tokens, "output_tokens": 0}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_):
                pass

        config = json.loads((ROOT / companion.DECISION_INPUTS / "bench.json").read_text(encoding="utf-8"))
        for table in ("requests", "memory"):
            config["tables"][table]["points"][-1]["unsupported"] = "Takes text and pictures only."
        edit(config["tables"])
        config["examples"] = examples or []
        (directory / "bench.json").write_text(json.dumps(config), encoding="utf-8")
        view = load_config(ROOT, "demo", bench_dir=directory)
        view.__dict__["extension"] = {"name": "demo", "version": "0.1.0", "revision": "c" * 40}
        view.files = {"weights": {"default": directory}, "mmproj": {"default": directory}}
        with mock.patch.object(companion.HipMemory, "for_binary", return_value=mock.Mock(used_gib=lambda: 1.0)):
            session = companion.Session(
                view, gufo_binary=Path("gufo"), source={"revision": "a" * 40, "dirty": False},
                fingerprint={"fingerprintId": HOST, "canonical": {"gpuArchitecture": "gfx1151", "cpuModel": CPU}},
                log_dir=directory, patch_id=None, repetitions=2, warmup=1, drop_caches=None,
                samples=examples is not None,
                asr_weights=None)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub) as stub:
            threading.Thread(target=stub.serve_forever, daemon=True).start()
            server = mock.MagicMock(base_url=f"http://127.0.0.1:{stub.server_port}", command=["gufo", "serve"],
                                    process=None)
            try:
                with mock.patch.object(session, "server", return_value=server), \
                        mock.patch.object(companion, "ffmpeg", return_value="ffmpeg"), \
                        mock.patch.object(companion, "encode", side_effect=self._encode), \
                        mock.patch.object(companion, "wait_process_exit"), redirect_stdout(io.StringIO()):
                    for table in ("requests", "memory"):
                        companion.run_table(session, view.table(table))
            finally:
                stub.shutdown()
        return bench.load(directory / "benchmarks.json")

    def test_a_decision_model_without_audio_fills_the_profile(self):
        with tempfile.TemporaryDirectory() as scratch:
            document = self._decision_run(Path(scratch))
        self.assertEqual(bench.validate(document, REGISTRY, require_sources=False), [])
        # The first run creates the file; only the loading table, not run here, is still to do.
        self.assertTrue(all(n.startswith(("loading:", "required suite 'loading'"))
                            for n in bench.notices(document, REGISTRY)), bench.notices(document, REGISTRY))
        requests = next(s for s in document["suites"] if s["id"] == "requests")
        table = bench.render_suite(document, REGISTRY, requests)
        self.assertIn("| audio | 32 | 1 | N/A | N/A | N/A |", table)
        self.assertEqual([r["status"] for r in requests["results"]], ["measured"] * 5 + ["unsupported"])
        self.assertTrue(all(h["points"][0]["result"] for h in bench.highlights(document, REGISTRY)))
        note = document["runs"][requests["results"][0]["run"]]["notes"][1]
        self.assertIn("text, 512 words, 16 questions: 640", note)

    def test_an_unsupported_row_must_be_refused(self):
        with tempfile.TemporaryDirectory() as scratch, self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            self._decision_run(Path(scratch), audio_status=500)
        with tempfile.TemporaryDirectory() as scratch, self.assertRaisesRegex(SystemExit, "the model answers"):
            self._decision_run(Path(scratch), audio_status=200)

    def test_a_short_context_model_fills_the_memory_row(self):
        def short(tables):
            tables["requests"]["points"][2]["unsupported"] = "The context holds 2,048 tokens."

        with tempfile.TemporaryDirectory() as scratch:
            document = self._decision_run(Path(scratch), max_words=512, edit=short)
        memory = next(s for s in document["suites"] if s["id"] == "memory")["results"][0]
        self.assertEqual(memory["status"], "measured")
        self.assertIn("three rounds of 512 words with 16 questions;", document["runs"][memory["run"]]["notes"][1])

    def test_a_media_example_needs_its_point(self):
        with tempfile.TemporaryDirectory() as scratch, self.assertRaisesRegex(SystemExit, "no audio point"):
            self._decision_run(Path(scratch), examples=[], edit=lambda tables: tables["requests"]["points"].pop())

    CUSTOM = {"id": "card", "title": "Personal data in a picture", "input": "Attached.", "image": "card.png",
              "media": "An invented identity card.", "expected": {"personal": True},
              "questions": {"personal": {"type": "noul", "instructions": "Does it show personal data?"}}}

    def test_examples_are_stored_with_the_servers_answers(self):
        standard = json.loads((ROOT / "tools/gufo/model_bench/decision/examples.json").read_text(encoding="utf-8"))
        self.assertEqual([e["id"] for e in standard], REGISTRY["profiles"]["decision"]["examples"])
        self.assertEqual({q["type"] for e in standard for q in e["questions"].values()}, {"noul", "choice", "score"})
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            (directory / "card.png").write_bytes(b"\x89PNG")
            document = self._decision_run(directory, examples=[self.CUSTOM])
            self.assertEqual(bench.samples_problems(directory, document, REGISTRY), [])
            manifest = json.loads((directory / "samples/samples.json").read_text(encoding="utf-8"))
            stored = {s["id"]: s for s in manifest["samples"]}
            self.assertEqual(set(stored), {e["id"] for e in standard} | {"card"})
            self.assertEqual(stored["card"], {
                "kind": "decision", "set": "custom", **self.CUSTOM, "image": "decision-card.webp",
                "answers": {"personal": {"type": "noul", "noul": 0.25}}, "run": stored["refund"]["run"]})
            self.assertIn(stored["card"]["run"], document["runs"])
            # A recording the model does not take is listed with the reason, and no file or answer.
            self.assertEqual(stored["voice"]["unsupported"], "Takes text and pictures only.")
            self.assertFalse({"answers", "audio"} & set(stored["voice"]))

            def problems(change) -> str:
                edited = copy.deepcopy(manifest)
                change({s["id"]: s for s in edited["samples"]}, edited["samples"])
                (directory / "samples/samples.json").write_text(json.dumps(edited), encoding="utf-8")
                return "\n".join(bench.samples_problems(directory, document, REGISTRY))

            self.assertIn("lacks the standard examples urgency", problems(
                lambda s, all_: all_.remove(s["urgency"])))
            self.assertIn("is no run of benchmarks.json", problems(lambda s, _: s["card"].update(run="other")))
            self.assertIn("the server's answer to each question", problems(lambda s, _: s["card"]["answers"].clear()))
            self.assertIn("for an example with a picture or recording", problems(
                lambda s, _: (s["refund"].pop("answers"), s["refund"].update(unsupported="Fails."))))
            self.assertIn("a file name in samples/", problems(lambda s, _: s["card"].update(image="../card.webp")))
        self.assertEqual(bench.samples_problems(directory, None, REGISTRY), [])  # a model without examples yet

    @staticmethod
    def _decline_all(tables) -> None:
        for table in ("requests", "memory"):
            for point in tables[table]["points"]:
                point["unsupported"] = "Takes token lists, not questions."

    def test_a_model_with_its_own_request_format_declines_the_text_examples(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            document = self._decision_run(directory, examples=[], own_format=True, edit=self._decline_all)
            self.assertEqual(bench.samples_problems(directory, document, REGISTRY), [])
            manifest = json.loads((directory / "samples/samples.json").read_text(encoding="utf-8"))
            self.assertEqual({s["id"] for s in manifest["samples"]},
                             set(REGISTRY["profiles"]["decision"]["examples"]))
            for sample in manifest["samples"]:
                self.assertEqual(sample["unsupported"], "Takes token lists, not questions.")
                self.assertNotIn("answers", sample)
            # A model that answers a text request cannot decline the text examples.
            requests = next(s for s in document["suites"] if s["id"] == "requests")
            requests["results"][0]["status"] = "measured"
            for suite in ({"id": "requests"}, {"id": "requests-q4", "variant": "q4"}):
                requests.update(suite)
                self.assertIn("that answers no text request", "\n".join(
                    bench.samples_problems(directory, document, REGISTRY)))

    def test_a_declined_text_example_must_be_refused(self):
        with tempfile.TemporaryDirectory() as scratch, self.assertRaisesRegex(SystemExit, "the model answers example"):
            self._decision_run(Path(scratch), examples=[], own_format=True, answers_examples=True,
                               edit=self._decline_all)

    def test_custom_examples_have_limits(self):
        cases = {"inside the benchmark directory": {"image": "../card.png"},
                 "input: 1 to 2000": {"input": "x" * 2001},
                 "expected.personal: true or false": {"expected": {"personal": "yes"}},
                 "the runner writes the answers": {"answers": {"personal": {"noul": 1.0}}},
                 "is taken": {"id": "refund"}}
        for message, change in cases.items():
            with self.subTest(message), tempfile.TemporaryDirectory() as scratch:
                (Path(scratch) / "card.png").write_bytes(b"\x89PNG")
                with self.assertRaisesRegex(SystemExit, message):
                    self._decision_run(Path(scratch), examples=[{**self.CUSTOM, **change}])

    def test_an_ignored_picture_is_not_a_measurement(self):
        with tempfile.TemporaryDirectory() as scratch, self.assertRaisesRegex(SystemExit, "ignored the image input"):
            self._decision_run(Path(scratch), ignores_pictures=True)

    def test_samples_check(self):
        with tempfile.TemporaryDirectory() as scratch:
            model = Path(scratch)
            self.assertEqual(bench.samples_problems(model), [])
            folder = model / "samples"
            folder.mkdir()
            (folder / "a.opus").write_bytes(b"x")
            (folder / "stray.wav").write_bytes(b"x")
            manifest = {"schema": bench.SAMPLES_SCHEMA, "samples": [
                {"id": "a", "kind": "transcription", "audio": "a.opus", "words": [{"text": "It", "t": 1.2}]},
                {"id": "b", "kind": "image", "image": "missing.webp"},
                {"id": "c", "kind": "speech", "audio": "c.wav"}]}
            (folder / "samples.json").write_text(json.dumps(manifest))
            problems = "\n".join(bench.samples_problems(model))
            self.assertIn("samples/missing.webp does not exist", problems)
            self.assertIn("ending .opus", problems)
            self.assertIn("stray.wav", problems)
            manifest["samples"] = manifest["samples"][:1]
            (folder / "stray.wav").unlink()
            (folder / "samples.json").write_text(json.dumps(manifest))
            self.assertEqual(bench.samples_problems(model), [])

    def test_in_tree_samples_are_valid(self):
        for model in sorted((ROOT / "docs/internal/models").glob("*/samples")):
            document = bench.load(model.parent / "benchmarks.json")
            self.assertEqual(bench.samples_problems(model.parent, document, REGISTRY), [], model)


if __name__ == "__main__":
    unittest.main()
