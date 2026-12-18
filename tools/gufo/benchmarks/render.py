"""Generic Markdown tables for any suite, between `<!-- bench:<suite-id> -->` markers.

Rows are the suite's axis values in result order (ascending when every row
axis is numeric, such as depth or users); columns are metric x engine
(the subject first, then the `compare` engine, then any other), with a gain
column after each compared pair. Engine names appear in the headers only when
the suite holds more than one engine. A suite's optional `display` object
changes the presentation, never the data:

- `columns`: an axis whose values become column groups instead of rows
  (GPU and NPU side by side, one group per variant or per operating system);
- `ratio`: a speed ratio between two of those values, e.g. NPU speed as a
  share of GPU speed, oriented by each metric's `better`;
- `labels`: a header label for an axis other than its registry label
  (`Package` for the `model_variant` axis of a runtime that ships packages);
- `units`: show a metric in another unit of the same dimension than its
  registry `display_unit` (s as ms, tok/s as ktok/s; one of
  `core.UNIT_SCALES`).

A value's `digits` is the number of decimals it was reported with; without
it the registry metric's `digits` applies, else 2. Model categories with a
hand-tuned layout (the LLM tables of tools/gufo/model_bench) pass their own
renderer to `render_document`.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .core import (PLATFORMS, default_platform, display_unit, platform_results, platform_slug, suite_platforms,
                   unit_factor)

TODO = "TODO"
NA = "N/A"
MARKER_RE = re.compile(r"<!-- bench:(?P<id>[\w-]+(?:@[\w-]+)?) -->\n(?P<body>.*?)<!-- /bench -->", re.DOTALL)

RATIO_STYLES = ("percent", "times")


def gain(subject: float | None, reference: float | None, better: str, unavailable: bool = False) -> str:
    """Relative gain of the subject, positive when it is better."""
    if unavailable:
        return NA
    if subject is None or reference is None or subject <= 0 or reference <= 0:
        return TODO
    ratio = subject / reference if better == "higher" else reference / subject
    return f"{(ratio - 1) * 100:+.1f}%"


def speed_ratio(value: float | None, base: float | None, better: str, style: str, digits: int | None) -> str:
    """How fast `value` is relative to `base` (1 = as fast), as a percentage or a multiple."""
    if value is None or base is None or value <= 0 or base <= 0:
        return TODO
    ratio = value / base if better == "higher" else base / value
    if style == "percent":
        return f"{ratio * 100:.{0 if digits is None else digits}f}%"
    return f"{ratio:.{2 if digits is None else digits}f}x"


def _with_unit(label: str, unit: str | None) -> str:
    """`Label (unit)`, without the unit when the label already names it (`Tokens per request`)."""
    if not unit or re.search(rf"(?<!\w){re.escape(unit)}(?!\w)", label, re.IGNORECASE):
        return label
    return f"{label} ({unit})"


def _param_text(value: Any, digits: int | None = None) -> str:
    """A parameter value as a cell; `digits` (the registry parameter's) fixes a number's decimals."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)) and digits is not None:
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _value_text(value: dict[str, Any] | None, digits: int, factor: float = 1.0) -> str | None:
    if not value or value.get("value") is None:
        return None
    digits = int(value.get("digits", digits))
    text = f"{value['value'] * factor:,.{digits}f}"
    if value.get("sd") is not None:
        text += f" ± {value['sd'] * factor:,.{digits}f}"
    return text


def engine_order(document: dict[str, Any], suite: dict[str, Any]) -> list[str]:
    present = list(dict.fromkeys(r["engine"] for r in suite.get("results", [])))
    engines = document.get("engines", {})
    subjects = [e for e in present if engines.get(e, {}).get("role") == "subject"]
    compare = [suite["compare"]] if suite.get("compare") else []
    others = [e for e in present if e not in subjects and e not in compare]
    return list(dict.fromkeys(subjects + compare + others))


def _cell(result: dict[str, Any] | None, metric: str, digits: int, factor: float) -> tuple[str, float | None]:
    status = result.get("status") if result else "todo"
    value = (result or {}).get("metrics", {}).get(metric)
    number = value.get("value") if status == "measured" and value else None
    if status == "unsupported" or (value or {}).get("status") == "unsupported":
        return NA, None
    if status == "measured":
        return _value_text(value, digits, factor) or TODO, number
    if status == "inconclusive":
        return "inconclusive", None
    return TODO, None


def render_suite(document: dict[str, Any], registry: dict[str, Any], suite: dict[str, Any]) -> str:
    """The suite as a Markdown table (ending in a newline)."""
    parameters, metrics = registry["parameters"], registry["metrics"]
    display = suite.get("display") or {}
    pivot = display.get("columns")
    ratio = display.get("ratio")
    units = display.get("units") or {}
    labels = display.get("labels") or {}
    variants = document.get("model", {}).get("variants", {})
    engines = engine_order(document, suite)
    names = {key: engine.get("name", key) for key, engine in document.get("engines", {}).items()}
    named = len(engines) > 1
    compare = suite.get("compare")
    subjects = [e for e in engines if document["engines"].get(e, {}).get("role") == "subject"]
    paired = bool(compare and subjects and compare not in subjects)
    row_axes = [a for a in suite["axes"] if a != pivot]

    def axis_label(axis: str) -> str:
        return labels.get(axis, parameters[axis]["label"])

    drafter = (suite.get("fixed") or {}).get("drafter")

    def label(axis: str, value: Any) -> str:
        if axis == "model_variant" and value in variants:
            return variants[value]["label"]
        if axis == "mode" and value == "drafter" and drafter:
            return str(drafter)  # the suite's drafter (mtp, dflash2, ...)
        return _param_text(value, parameters[axis].get("digits"))

    def group_label(value: Any) -> str:
        """A column group: string values as they are, numbers after the parameter label."""
        if isinstance(value, str):
            return label(pivot, value)
        return f"{axis_label(pivot)} {_param_text(value, parameters[pivot].get('digits'))}"

    groups = list(dict.fromkeys(r["params"].get(pivot) for r in suite.get("results", []))) if pivot else [None]
    header = [_with_unit(axis_label(a), parameters[a].get("unit")) for a in row_axes] or ["Result"]
    align = ["---:" if parameters[a]["type"] in ("integer", "number") else "---" for a in row_axes] or ["---"]
    for group in groups:
        for metric in suite["metrics"]:
            spec = metrics[metric]
            for engine in engines:
                words = [group_label(group) if pivot else "", names.get(engine, engine) if named else "",
                         spec["label"]]
                header.append(_with_unit(" ".join(w for w in words if w), units.get(metric, display_unit(spec))))
                align.append("---:")
                if paired and engine == compare:
                    header.append("Gain")
                    align.append("---:")
    if ratio:
        for metric in suite["metrics"]:
            header.append(ratio["label"] if len(suite["metrics"]) == 1
                          else f"{ratio['label']} {metrics[metric]['label']}")
            align.append("---:")

    rows: dict[str, dict[str, Any]] = {}
    for result in suite.get("results", []):
        key = repr([result["params"].get(a) for a in row_axes])
        row = rows.setdefault(key, {"params": result["params"], "cells": {}})
        row["cells"][(result["params"].get(pivot) if pivot else None, result["engine"])] = result
    ordered = list(rows.values())
    numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if row_axes and all(numeric(row["params"].get(a)) for row in ordered for a in row_axes):
        # numeric axes (depth, users) read in ascending order whatever the results' order
        ordered.sort(key=lambda row: [row["params"][a] for a in row_axes])
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for row in ordered:
        cells = [label(a, row["params"][a]) for a in row_axes] or [suite["title"]]
        numbers: dict[tuple[Any, str, str], float | None] = {}
        for group in groups:
            for metric in suite["metrics"]:
                spec = metrics[metric]
                digits = int(spec.get("digits", 2))
                factor = unit_factor(spec["unit"], units.get(metric, display_unit(spec))) or 1.0
                texts: dict[str, str] = {}
                for engine in engines:
                    texts[engine], numbers[(group, engine, metric)] = _cell(
                        row["cells"].get((group, engine)), metric, digits, factor)
                for engine in engines:
                    cells.append(texts[engine])
                    if paired and engine == compare:
                        subject = subjects[0]
                        cells.append(gain(numbers[(group, subject, metric)], numbers[(group, compare, metric)],
                                          spec["better"], NA in (texts[subject], texts[compare])))
        if ratio:
            engine = engines[0]
            for metric in suite["metrics"]:
                cells.append(speed_ratio(numbers.get((ratio["of"], engine, metric)),
                                         numbers.get((ratio["to"], engine, metric)),
                                         metrics[metric]["better"], ratio.get("style", "percent"),
                                         ratio.get("digits")))
        lines.append("| " + " | ".join(cells) + " |")
    retired = suite.get("retired")
    note = f"_Retired: {retired['reason']}_\n\n" if isinstance(retired, dict) and retired.get("reason") else ""
    return note + "\n".join(lines) + "\n"


Renderer = Callable[[dict[str, Any]], "str | None"]


def render_document(document: dict[str, Any], registry: dict[str, Any], markdown: str,
                    renderer: Renderer | None = None, only: set[str] | None = None) -> tuple[str, list[str]]:
    """Replace each marked table whose id is a suite; returns the text and the ids rendered.

    `renderer(suite)` may return a custom table body, or None for the generic one.
    """
    suites = {suite["id"]: suite for suite in document.get("suites", [])}
    rendered: list[str] = []

    def replace(match: re.Match[str]) -> str:
        marker = match.group("id")
        suite_id, platform = marker_platform(document, marker)
        suite = suites.get(suite_id)
        if suite is None or platform is None or (only and suite_id not in only):
            return match.group(0)
        # One platform per table: the default in `<suite>`, another in `<suite>@<platform-slug>`.
        suite = {**suite, "results": platform_results(document, suite, platform)}
        body = renderer(suite) if renderer else None
        if body is None:
            body = render_suite(document, registry, suite)
        rendered.append(marker)
        return f"<!-- bench:{marker} -->\n{body}<!-- /bench -->"

    return MARKER_RE.sub(replace, markdown), rendered


def marker_ids(markdown: str) -> list[str]:
    return [m.group("id") for m in MARKER_RE.finditer(markdown)]


def marker_platform(document: dict[str, Any], marker: str) -> tuple[str, str | None]:
    """(suite id, platform) of a marker id: `<suite>` is the default platform, `<suite>@<slug>` another.

    The platform is None for a slug that names no known platform.
    """
    suite_id, _, slug = marker.partition("@")
    if not slug:
        return suite_id, default_platform(document)
    names = {platform_slug(p): p for p in (*PLATFORMS, default_platform(document))}
    return suite_id, names.get(slug)


def missing_platform_markers(document: dict[str, Any], markdown: str) -> list[str]:
    """`<suite>@<slug>` markers a marked suite needs for its results on other platforms."""
    markers = set(marker_ids(markdown))
    missing = []
    for suite in document.get("suites", []):
        if suite.get("id") not in markers:
            continue
        for platform in suite_platforms(document, suite):
            marker = f"{suite['id']}@{platform_slug(platform)}"
            if platform != default_platform(document) and marker not in markers:
                missing.append(marker)
    return missing
