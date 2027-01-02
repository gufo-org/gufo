#!/usr/bin/env python3
"""The release page's benchmark comparison and the way its parts are placed."""

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/release"))

import ai_summary  # noqa: E402
import benchmark_gains as gains  # noqa: E402

REGISTRY = gains.bench.load_registry()
SINCE = "2026-12-20"


def newest_pair(model="qwen3.8-flash-next"):
    """A stored text model as the new release, and a copy measured earlier as the old one."""
    path = ROOT / f"docs/internal/models/{model}/benchmarks.json"
    new = json.loads(path.read_text(encoding="utf-8"))
    old = copy.deepcopy(new)
    for document, date in ((old, "2026-12-10"), (new, "2026-12-23")):
        for run in document["runs"].values():
            run["date"] = date
    return old, new


def scale(document, metric, factor):
    """Multiply `metric`; `factor` takes the context size."""
    for suite in document["suites"]:
        for result in suite["results"]:
            value = result.get("metrics", {}).get(metric)
            if value and result["engine"] == "gufo":
                value["value"] *= factor(result["params"].get("depth", 0))


def compare(old, new):
    return gains.compare({"m": old}, {"m": new}, SINCE, REGISTRY)


def prefill_metric(old, new):
    model = compare(old, new)[0][0]
    names = [b["name"] for b in model["benchmarks"]]
    item = next(i for i in gains.bench.highlights(new, REGISTRY) if i["label"] == "Prefill")
    assert "Prefill" in names
    return item["metric"]


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.old, self.new = newest_pair()
        self.metric = prefill_metric(self.old, self.new)

    def test_gain_is_reported(self):
        scale(self.new, self.metric, lambda depth: 1.2)
        models, left_out = compare(self.old, self.new)
        self.assertEqual(left_out, {})
        found = {g["name"]: g for g in gains.gains(models[0])}
        self.assertAlmostEqual(found["Prefill"]["best"]["gain"], 20, places=6)
        self.assertIn("**+20%**", gains.table(models[0]))
        self.assertIn("Prefill: faster (+20% to +20%)", gains.facts(models))

    def test_small_change_is_no_gain(self):
        scale(self.new, self.metric, lambda depth: 1.04)
        models, _ = compare(self.old, self.new)
        self.assertEqual(gains.gains(models[0]), [])
        self.assertIn("about the same", gains.table(models[0]))

    def test_slower_at_another_size_leaves_the_overview_but_not_the_table(self):
        depths = sorted({p["params"]["depth"] for b in compare(self.old, self.new)[0][0]["benchmarks"]
                         if b["name"] == "Prefill" for p in b["points"]})
        self.assertGreater(len(depths), 1)
        scale(self.new, self.metric, lambda depth: 0.8 if depth == depths[0] else 1.2)
        models, _ = compare(self.old, self.new)
        self.assertNotIn("Prefill", [g["name"] for g in gains.gains(models[0])])
        self.assertIn("−20%", gains.table(models[0]))
        self.assertIn("**+20%**", gains.table(models[0]))
        self.assertIn("Prefill: faster at some sizes, slower at others", gains.facts(models))

    def test_the_median_decides(self):
        curve = next(b for b in compare(self.old, self.new)[0][0]["benchmarks"] if b["name"] == "Prefill")["curve"]
        depths = [p["params"]["depth"] for p in curve]
        scale(self.new, self.metric, lambda depth: 1.4 if depth == depths[0] else 1.1)
        found = {g["name"]: g for g in gains.gains(compare(self.old, self.new)[0][0])}["Prefill"]
        self.assertAlmostEqual(found["median"], 10, places=6)
        self.assertAlmostEqual(found["best"]["gain"], 40, places=6)
        self.assertEqual(len(found["points"]), len(depths))

    def test_a_gain_at_one_size_only_is_no_headline(self):
        first = next(b for b in compare(self.old, self.new)[0][0]["benchmarks"] if b["name"] == "Prefill")["points"][0]
        scale(self.new, self.metric, lambda depth: 1.4 if depth == first["params"]["depth"] else 1)
        models, _ = compare(self.old, self.new)
        self.assertEqual(gains.gains(models[0]), [])
        self.assertIn("Prefill: faster only at some sizes", gains.facts(models))

    def test_only_new_measurements_count(self):
        for run in self.new["runs"].values():
            run["date"] = "2026-12-10"
        self.assertEqual(compare(self.old, self.new), ([], {}))

    def test_old_measurements_are_not_compared(self):
        for run in self.old["runs"].values():
            run["date"] = "2026-10-01"
        models, left_out = compare(self.old, self.new)
        self.assertEqual(models, [])
        self.assertIn("is from 2026-10-01", *left_out.values())

    def test_other_weights_are_not_compared(self):
        self.old["model"]["format"] = "another file"
        models, left_out = compare(self.old, self.new)
        self.assertEqual(models, [])
        self.assertIn("different weights", *left_out.values())

    def test_settings_recorded_later_are_compared(self):
        def users(old, new):
            return [b for b in compare(old, new)[0][0]["benchmarks"] if b["axis"] == "concurrency"]

        self.assertTrue(users(self.old, self.new))
        for document, value in ((self.old, None), (self.new, 2048)):
            for suite in document["suites"]:
                fixed = suite.setdefault("fixed", {})
                fixed.pop("prompt_tokens", None)
                if value:
                    fixed["prompt_tokens"] = value
        self.assertTrue(users(self.old, self.new))
        for suite in self.old["suites"]:
            suite["fixed"]["prompt_tokens"] = 512
        self.assertEqual(compare(self.old, self.new)[0], [])

    def test_loom_packages_are_read(self):
        for folder in gains.FOLDERS:
            self.assertTrue(list((ROOT / folder).glob("*/benchmarks.json")), folder)

    def test_lower_is_better_for_durations(self):
        self.assertEqual(gains.improvement(2.0, 1.0, "lower"), 50)
        self.assertEqual(gains.improvement(2.0, 3.0, "higher"), 50)
        self.assertEqual(gains.change({"gain": 50.0, "unit": "s", "better": "lower"}), "50% less time")
        self.assertEqual(gains.change({"gain": -8.0, "unit": "tok/s", "better": "higher"}), "−8%")
        self.assertEqual(gains.change({"gain": 34.0, "unit": "x", "better": "lower"}), "34% less time")
        self.assertEqual(gains.change({"gain": 162.0, "unit": "x", "better": "higher"}), "+162%")

    def test_section(self):
        scale(self.new, self.metric, lambda depth: 1.2)
        models, _ = compare(self.old, self.new)
        name = gains.asset(models[0])
        text = gains.section(models, {"Other": "it changed"}, {gains.OVERVIEW: "https://x/o", name: "https://x/m"})
        self.assertEqual(text.count("<details>"), 1)
        self.assertIn("(https://x/o)", text)
        self.assertIn("(https://x/m)", text)
        self.assertIn("Other can't be compared: it changed.", text)
        self.assertEqual(gains.section([], {}, {}), "")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_charts(self):
        import benchmark_charts

        scale(self.new, self.metric, lambda depth: 1.2)
        models, _ = compare(self.old, self.new)
        with tempfile.TemporaryDirectory() as directory:
            names = [p.name for p in benchmark_charts.draw(models, Path(directory))]
        self.assertEqual(names, [gains.OVERVIEW, gains.asset(models[0])])


class TwoMachinesTest(unittest.TestCase):
    """Results of one model served by two machines, in the `-tp2` suites."""

    def setUp(self):
        self.old, self.new = newest_pair("deepseek-v4.1-flash")
        # The pair's card may have no several-user results; these tests need some.
        for document in (self.old, self.new):
            for suite in document["suites"]:
                if suite["id"] in ("multi-ar-tp2", "multi-drafter-tp2") and not any(
                        r["params"]["concurrency"] == 8 for r in suite["results"]):
                    suite["results"] += [{**r, "params": {**r["params"], "concurrency": 8},
                                          "metrics": copy.deepcopy(r["metrics"])}
                                         for r in suite["results"] if r["params"]["concurrency"] == 1]

    def faster(self, document, factor=lambda depth: 1.2):
        """Speed up every result of two machines."""
        for suite in document["suites"]:
            if suite["id"].endswith("-tp2"):
                for metric in suite["metrics"]:
                    scale({"suites": [suite]}, metric, factor)

    def only_new(self, wanted):
        """Give the suites that `wanted` rejects the runs of the old release."""
        kept = {r.get("run") for s in self.new["suites"] if wanted(s["id"]) for r in s["results"]}
        for name, run in self.new["runs"].items():
            if name not in kept:
                run["date"] = self.old["runs"][name]["date"]

    def test_they_are_named_with_their_weights(self):
        self.faster(self.new)
        models, _ = compare(self.old, self.new)
        names = ["Prefill", "Decode", "Decode, 8 users together"]
        pair = [f"{name}, two machines (UD-Q2_K_XL)" for name in names]
        self.assertEqual([b["name"] for b in models[0]["benchmarks"]], names + pair)
        self.assertEqual({g["name"] for g in gains.gains(models[0])}, set(pair))
        self.assertIn("| Prefill, two machines (UD-Q2_K_XL) |", gains.table(models[0]))
        self.assertIn("Prefill, two machines (UD-Q2_K_XL): faster (+20% to +20%)", gains.facts(models))
        self.assertIn("Prefill: about the same", gains.facts(models))

    def test_another_drafter_is_named(self):
        models, _ = compare(*newest_pair())
        self.assertIn("Prefill, two machines (MTP)", [b["name"] for b in models[0]["benchmarks"]])
        self.assertEqual(models[0]["drafter"], "dflash2")

    def test_one_machine_compared_with_two_is_not_shown(self):
        models, _ = compare(*newest_pair())
        points = [p for b in models[0]["benchmarks"] if b["pair"] for p in b["points"] + b["curve"]]
        self.assertEqual({p["params"]["tp_ranks"] for p in points}, {2})

    def test_only_two_machines_measured_again(self):
        self.old, self.new = newest_pair()
        self.only_new(lambda suite: suite.endswith("-tp2"))
        models, left_out = compare(self.old, self.new)
        self.assertEqual(left_out, {})
        self.assertTrue(all(b["pair"] for b in models[0]["benchmarks"]))
        self.assertIn("</b>, with MTP</summary>", gains.section(models, {}, {}))

    def test_only_one_machine_measured_again(self):
        self.only_new(lambda suite: not suite.endswith("-tp2"))
        models, _ = compare(self.old, self.new)
        self.assertFalse(any(b["pair"] for b in models[0]["benchmarks"]))

    def test_slower_at_another_size_leaves_the_overview(self):
        self.faster(self.new, lambda depth: 0.8 if depth == 4096 else 1.2)
        names = [g["name"] for g in gains.gains(compare(self.old, self.new)[0][0])]
        self.assertEqual(names, ["Decode, 8 users together, two machines (UD-Q2_K_XL)"])

    def test_other_weights_are_not_compared(self):
        for suite in self.old["suites"]:
            if suite["id"].endswith("-tp2"):
                suite["variant"] = "default"
        models, _ = compare(self.old, self.new)
        self.assertFalse(any(b["pair"] for b in models[0]["benchmarks"]))

    def test_the_default_weights_may_be_named_later(self):
        before = compare(self.old, self.new)
        for suite in self.new["suites"]:
            suite.setdefault("variant", "default")
        self.assertEqual(compare(self.old, self.new), before)

    def test_another_platform_adds_no_rows(self):
        before = compare(self.old, self.new)
        for document in (self.old, self.new):
            document["hosts"]["other"] = {"platform": "Gorgon Halo"}
            for name, run in list(document["runs"].items()):
                document["runs"][f"{name}-other"] = {**run, "host": "other"}
            for suite in document["suites"]:
                if suite["id"].endswith("-tp2"):
                    copies = copy.deepcopy([r for r in suite["results"] if r.get("run")])
                    for result in copies:
                        result["run"] += "-other"
                        for value in result.get("metrics", {}).values():
                            value["value"] *= 2
                    suite["results"] += copies
        self.assertEqual(compare(self.old, self.new), before)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_charts(self):
        import benchmark_charts

        self.faster(self.new)
        models, _ = compare(self.old, self.new)
        with tempfile.TemporaryDirectory() as directory:
            names = [p.name for p in benchmark_charts.draw(models, Path(directory))]
        self.assertEqual(names, [gains.OVERVIEW, gains.asset(models[0])])


class TextTest(unittest.TestCase):
    def test_previous_release(self):
        text = "## [0.45.0](https://x) (2026-12-28)\n\n* a\n\n## [0.44.0](https://x) (2026-12-20)\n\n* b\n"
        self.assertEqual(ai_summary.previous_release(text, "0.45.0"), ("v0.44.0", "2026-12-20"))
        self.assertIsNone(ai_summary.previous_release(text, "0.44.0"))
        self.assertIsNone(ai_summary.previous_release(text, "0.46.0"))

    def test_parts_are_replaced_and_the_rest_is_kept(self):
        body = ai_summary.with_benchmarks(ai_summary.with_summary("## Changes\n\n* a\n", "First \\1."), "Table 1")
        self.assertLess(body.index("First \\1."), body.index("Table 1"))
        self.assertLess(body.index("Table 1"), body.index("## Changes"))
        again = ai_summary.with_benchmarks(ai_summary.with_summary(body, "Second."), "Table 2")
        self.assertNotIn("First", again)
        self.assertNotIn("Table 1", again)
        self.assertEqual(again.count("## Changes"), 1)
        self.assertEqual(ai_summary.with_benchmarks(again, "Table 2"), again)

    def test_benchmarks_without_a_summary_go_on_top(self):
        self.assertTrue(ai_summary.with_benchmarks("## Changes\n", "Table").startswith(ai_summary.BENCH_START))


if __name__ == "__main__":
    unittest.main()
