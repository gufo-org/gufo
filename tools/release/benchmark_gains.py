#!/usr/bin/env python3
"""Compare the stored benchmarks of two releases, for the release page.

Two Gufo results are compared when the model, suite, fixed settings, parameters,
metric and hardware platform are the same, and the new one comes from a run made
since the previous release. Left out are results measured long before the
previous release, whose difference spans several releases, and models whose
weights changed.

    python3 tools/release/benchmark_gains.py --base v0.44.0 --since 2026-12-20 --head origin/main
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from gufo import benchmarks as bench  # noqa: E402

FOLDERS = ("docs/internal/models", "docs/internal/loom")
# Smaller differences are within what repeated runs of one build show.
NOISE = 5.0
# How long before the previous release its results may have been measured.
MAX_AGE_DAYS = 30
# Settings that older files leave out, although their runs used the same value.
RECORDED_LATER = {"prompt_tokens"}
# Plainer names for the profile's highlight labels.
NAMES = {
    "Decode, 8 users": "Decode, 8 users together",
    "One 128-word input": "One short text",
    "32 inputs per request": "32 texts at once",
    "40-document request": "40 documents",
    "Real-time factor": "Speech generation",
    "1024×1024 generation": "1024×1024 image",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, encoding="utf-8").stdout


def read_models(repo: Path, rev: str) -> dict[str, dict]:
    """Every model's benchmarks.json at `rev`, keyed by its folder."""
    names = git(repo, "ls-tree", "-r", "--name-only", rev, "--", *FOLDERS).splitlines()
    return {name.split("/")[-2]: json.loads(git(repo, "show", f"{rev}:{name}"))
            for name in names if name.endswith("/benchmarks.json")}


def other_variant(document: dict, suite: dict) -> str | None:
    """The weights variant a suite measured, None for the model's default one, named or not."""
    variant = suite.get("variant")
    return None if variant == bench.default_variant(document) else variant


def cell_key(document: dict, suite: dict, params: dict, metric: str) -> tuple:
    fixed = {k: v for k, v in (suite.get("fixed") or {}).items() if k not in RECORDED_LATER}
    return suite["id"], other_variant(document, suite), json.dumps([fixed, params], sort_keys=True), metric


def same_settings(old: dict, new: dict) -> bool:
    """Whether the settings outside the key agree where both files record them."""
    return all(old["later"].get(k, v) == v for k, v in new["later"].items())


def cells(document: dict, platform: str) -> dict[tuple, dict]:
    """The Gufo values measured on `platform`."""
    found = {}
    for suite in document.get("suites", []):
        later = {k: v for k, v in (suite.get("fixed") or {}).items() if k in RECORDED_LATER}
        for result in suite.get("results", []):
            if (result.get("engine") != "gufo" or result.get("status") != "measured"
                    or bench.result_platform(document, result) != platform):
                continue
            run = document.get("runs", {}).get(result.get("run")) or {}
            for metric, value in result.get("metrics", {}).items():
                found[cell_key(document, suite, result["params"], metric)] = {
                    "value": value["value"], "later": later, "date": str(run.get("date") or ""),
                    "run": (result.get("run"), run.get("version"), run.get("date"))}
    return found


def weights(document: dict) -> tuple:
    model = document["model"]
    return model.get("format"), {k: v.get("description") for k, v in (model.get("variants") or {}).items()}


def improvement(before: float, after: float, better: str) -> float:
    """How much better `after` is, in percent of `before`."""
    change = (after - before) / before * 100
    return change if better == "higher" else -change


class Pairs:
    """The comparable values of one model in both releases."""

    def __init__(self, old: dict, new: dict, since: str, registry: dict):
        platform = bench.default_platform(new)  # both releases on the machine the new one publishes
        self.before, self.after, self.registry = cells(old, platform), cells(new, platform), registry
        self.document, self.since = new, since
        self.oldest = (datetime.date.fromisoformat(since) - datetime.timedelta(days=MAX_AGE_DAYS)).isoformat()

    def get(self, suite: dict, params: dict, metric: str) -> dict | None:
        key = cell_key(self.document, suite, params, metric)
        old, new = self.before.get(key), self.after.get(key)
        if (not old or not new or not same_settings(old, new) or old["run"] == new["run"] or not old["value"]
                or new["date"] < self.since or old["date"] < self.oldest):
            return None
        spec = self.registry["metrics"][metric]
        return {"params": params, "old": old["value"], "new": new["value"], "unit": spec["unit"], "better": spec["better"],
                "gain": improvement(old["value"], new["value"], spec["better"])}

    def why_none(self) -> str:
        shared = [self.before[k]["date"] for k, c in self.after.items() if k in self.before and c["date"] >= self.since]
        if shared and max(shared) < self.oldest:
            return f"its earlier measurement is from {max(shared)}, long before the previous release"
        return "it has no earlier measurement with the same settings on the same machine"

    def measured_again(self) -> bool:
        return any(c["date"] >= self.since and (k not in self.before or self.before[k]["run"] != c["run"])
                   for k, c in self.after.items())


def curve(document: dict, pairs: Pairs, item: dict, axis: str) -> list[dict]:
    """Every compared point of a highlight's suite along `axis`, not only the highlighted ones."""
    suite = next(s for s in document["suites"] if s["id"] == item["suite"])
    fixed = {k: v for k, v in item["params"].items() if k != axis}
    found = {}
    for result in suite.get("results", []):
        params = result["params"]
        if axis in params and all(params.get(k) == v for k, v in fixed.items()):
            point = pairs.get(suite, params, item["metric"])
            if point:
                found[params[axis]] = point
    return [found[k] for k in sorted(found)]


def pair_highlights(document: dict, highlights: list[dict]) -> list[dict]:
    """The highlights as two machines measured them, in the `<suite>-tp2` suites of a model that has them.

    A pair may run another drafter than one machine (`<suite>-<drafter>-tp2`) or
    other weights (the suite's variant); `pair` names those. The platform is the
    one of the machine that serves the requests; the files name the other in a note only.
    """
    suites = {s["id"]: s for s in document["suites"] if not s.get("retired")}
    found = []
    for item in highlights:
        suite = suites.get(f"{item['suite']}-tp2") or next(
            (s for name, s in suites.items()
             if name == f"{item['suite']}-{(s.get('fixed') or {}).get('drafter')}-tp2"), None)
        if not suite:
            continue
        variant, drafter = other_variant(document, suite), (suite.get("fixed") or {}).get("drafter")
        other = []
        if variant:
            other.append(document["model"]["variants"][variant]["label"])
        if drafter and drafter != document["model"].get("drafter"):
            other.append(DRAFTERS.get(drafter, drafter))
        # One point per cell: `Pairs.get` picks the platform, and None says that there is no result.
        measured = {json.dumps(r["params"], sort_keys=True): r for r in suite.get("results", [])}
        cells = [{**point["params"], "tp_ranks": 2} for point in item["points"]]
        found.append({**item, "suite": suite["id"], "params": {**item["params"], "tp_ranks": 2},
                      "points": [{"params": cell, "result": measured.get(json.dumps(cell, sort_keys=True))}
                                 for cell in cells],
                      "pair": "two machines" + (f" ({', '.join(other)})" if other else ""), "drafter": drafter})
    return found


def compare(old: dict[str, dict], new: dict[str, dict], since: str, registry: dict) -> tuple[list[dict], dict[str, str]]:
    """(the compared models, biggest gain first; {model: why it can't be compared})."""
    models, left_out = [], {}
    peers: dict[str, list[str]] = {}
    for document in sorted(new.values(), key=lambda d: ("package" in d["model"], d["model"].get("name", ""))):
        # Loom packages come last, so that they don't change the other models' colors.
        peers.setdefault(document["model"]["category"], []).append(document["model"].get("name", ""))
    for folder, document in sorted(new.items()):
        info = document["model"]
        name = info.get("name", folder)
        pairs = Pairs(old.get(folder, {}), document, since, registry)
        if not pairs.measured_again():
            continue
        if folder in old and weights(old[folder]) != weights(document):
            left_out[name] = "it was measured with different weights than before"
            continue
        benchmarks = []
        highlights = bench.highlights(document, registry)
        for item in highlights + pair_highlights(document, highlights):
            suite = next((s for s in document["suites"] if s["id"] == item["suite"]), None)
            points = [p for p in (pairs.get(suite, point["result"]["params"], item["metric"])
                                  for point in item["points"] if point["result"]) if p] if suite else []
            if points:
                axis = item.get("over") or ("concurrency" if "concurrency" in (suite.get("axes") or []) else None)
                label, pair = NAMES.get(item["label"], item["label"]), item.get("pair", "")
                benchmarks.append({"name": f"{label}, {pair}" if pair else label, "label": label, "pair": pair,
                                   "drafter": item.get("drafter"), "points": points, "axis": axis,
                                   "curve": curve(document, pairs, item, axis) if axis else []})
        if not benchmarks:
            left_out[name] = pairs.why_none()
            continue
        # A page with pair results only names the drafter that the pair ran.
        shown = benchmarks[0] if benchmarks[0]["pair"] else info
        models.append({"id": folder, "name": name, "category": info["category"],
                       "drafter": shown.get("drafter"),
                       "color": peers[info["category"]].index(name) if name in peers[info["category"]] else 0,
                       "platform": bench.default_platform(document), "benchmarks": benchmarks})
    models.sort(key=lambda m: (-max([g["median"] for g in gains(m)], default=-1), m["name"]))
    return models, left_out


def gains(model: dict) -> list[dict]:
    """The model's clear gains, by their median. A benchmark that got slower at any size isn't one."""
    found = []
    for benchmark in model["benchmarks"]:
        points = (benchmark["curve"] if benchmark["axis"] == "depth" else []) or benchmark["points"]
        middle = statistics.median(p["gain"] for p in points)
        if middle >= NOISE and not any(p["gain"] <= -NOISE for p in points + benchmark["points"]):
            found.append({"name": benchmark["name"], "label": benchmark["label"], "pair": benchmark["pair"],
                          "points": points, "median": middle,
                          "best": max(points, key=lambda p: p["gain"]), "least": min(points, key=lambda p: p["gain"])})
    return sorted(found, key=lambda g: -g["median"])


def number(value: float) -> str:
    return (f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10
            else f"{value:.2f}" if value >= 1 else f"{value:.3f}")


def size(point: dict) -> str:
    depth = point["params"].get("depth")
    return "" if depth is None else f"{depth // 1024}K" if depth >= 1024 else str(depth)


def change(point: dict) -> str:
    """`+8%` where higher is better, `8% less time` for a duration. `x` is a unit of both."""
    amount = round(abs(point["gain"]))
    better = point["gain"] > 0
    if point["better"] == "higher":
        return f"{'+' if better else '−'}{amount}%"
    kind = "time" if point["unit"] in ("s", "x") else "memory" if point["unit"] in ("bytes", "GiB") else ""
    return f"{amount}% {'less' if better else 'more'} {kind}".rstrip()


def table(model: dict) -> str:
    sized = any(size(p) for b in model["benchmarks"] for p in b["points"])
    head = ["Benchmark", *(["Context"] if sized else []), "Previous", "New", "Change"]
    rows = [head, ["---", *["---:"] * (len(head) - 1)]]
    for benchmark in model["benchmarks"]:
        for index, p in enumerate(benchmark["points"]):
            amount = "about the same" if abs(p["gain"]) < NOISE else change(p)
            rows.append([benchmark["name"] if index == 0 else "", *([size(p)] if sized else []),
                         f"{number(p['old'])} {p['unit']}", f"{number(p['new'])} {p['unit']}",
                         f"**{amount}**" if p["gain"] >= NOISE else amount])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def facts(models: list[dict]) -> str:
    """One line per compared benchmark, for the summary's author."""
    lines = []
    for model in models:
        clear = {g["name"] for g in gains(model)}
        for b in model["benchmarks"]:
            values = [p["gain"] for p in b["points"]]
            verdict = ("faster" if b["name"] in clear else "slower" if min(values) <= -NOISE and max(values) < NOISE
                       else "faster at some sizes, slower at others" if min(values) <= -NOISE
                       else "faster only at some sizes" if max(values) >= NOISE else "about the same")
            lines.append(f"- {model['name']}, {b['name']}: {verdict} ({min(values):+.0f}% to {max(values):+.0f}%)")
    return "\n".join(lines)


def asset(model: dict) -> str:
    return "benchmark-" + re.sub(r"[^a-z0-9]+", "-", model["id"].lower()).strip("-") + ".png"


OVERVIEW = "benchmark-overview.png"
DRAFTERS = {"mtp": "MTP", "dflash2": "DFlash2", "dspark": "DSpark"}


def drafter_text(model: dict) -> str:
    """How a text model was run: with the drafter it serves, or without one."""
    if model["category"] != "llm":
        return ""
    return f"with {DRAFTERS.get(model['drafter'], model['drafter'])}" if model["drafter"] else "without a drafter"


def section(models: list[dict], left_out: dict[str, str], images: dict[str, str]) -> str:
    """The release page's Performance section; `images` maps asset names to their URLs."""
    if not models:
        return ""
    lines = ["## Performance", ""]
    if OVERVIEW in images:
        lines += [f"![What got faster in this release, compared with the previous one]({images[OVERVIEW]})", ""]
    platforms = sorted({m["platform"] for m in models})
    lines += ["### All measurements by model", "",
              f"Measured on {' and '.join(platforms)}. Differences under {NOISE:.0f}% count as about the same."
              + (" Text models run with their drafter, if they have one." if any(m["category"] == "llm" for m in models)
                 else ""), ""]
    for model in models:
        how = drafter_text(model)
        lines += ["<details>", f"<summary><b>{model['name']}</b>{', ' + how if how else ''}</summary>", ""]
        if len(platforms) > 1:
            lines += [f"Measured on {model['platform']}.", ""]
        if asset(model) in images:
            lines += [f"![{model['name']}: the previous and the new release]({images[asset(model)]})", ""]
        lines += [table(model), "", "</details>", ""]
    lines += [f"{name} can't be compared: {why}.\n" for name, why in sorted(left_out.items())]
    return "\n".join(lines).rstrip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="previous release, such as v0.44.0")
    p.add_argument("--since", required=True, help="its date, such as 2026-12-20")
    p.add_argument("--head", default="HEAD", help="new release (default: HEAD)")
    p.add_argument("--repo", type=Path, default=ROOT, help="Git repository")
    p.add_argument("--charts", type=Path, help="also draw the charts into this directory (needs matplotlib)")
    args = p.parse_args()
    models, left_out = compare(read_models(args.repo, args.base), read_models(args.repo, args.head),
                               args.since, bench.load_registry())
    images = {}
    if args.charts and models:
        import benchmark_charts

        images = {path.name: path.name for path in benchmark_charts.draw(models, args.charts)}
    print(section(models, left_out, images) or "No model can be compared with the previous release.")


if __name__ == "__main__":
    main()
