"""Generic Markdown tables for any suite, between `<!-- bench:<suite-id> -->` markers.

Rows are the suite's axis values in result order; columns are metric x engine
(the subject first, then the `compare` engine, then any other), with a gain
column after each compared pair. Model categories with a hand-tuned layout
(the LLM tables of tools/gufo/model_bench) pass their own renderer to
`render_document`.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .core import display_unit, unit_factor

TODO = "TODO"
NA = "N/A"
MARKER_RE = re.compile(r"<!-- bench:(?P<id>[\w-]+) -->\n(?P<body>.*?)<!-- /bench -->", re.DOTALL)



def gain(subject: float | None, reference: float | None, better: str, unavailable: bool = False) -> str:
    """Relative gain of the subject, positive when it is better."""
    if unavailable:
        return NA
    if subject is None or reference is None or subject <= 0 or reference <= 0:
        return TODO
    ratio = subject / reference if better == "higher" else reference / subject
    return f"{(ratio - 1) * 100:+.1f}%"


def _with_unit(label: str, unit: str | None) -> str:
    """`Label (unit)`, without the unit when the label already names it (`Tokens per request`)."""
    if not unit or re.search(rf"(?<!\w){re.escape(unit)}(?!\w)", label, re.IGNORECASE):
        return label
    return f"{label} ({unit})"


def _param_text(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _value_text(value: dict[str, Any] | None, digits: int, factor: float = 1.0) -> str | None:
    if not value or value.get("value") is None:
        return None
    text = f"{value['value'] * factor:.{digits}f}"
    if value.get("sd") is not None:
        text += f" ± {value['sd'] * factor:.{digits}f}"
    return text


def engine_order(document: dict[str, Any], suite: dict[str, Any]) -> list[str]:
    present = list(dict.fromkeys(r["engine"] for r in suite.get("results", [])))
    engines = document.get("engines", {})
    subjects = [e for e in present if engines.get(e, {}).get("role") == "subject"]
    compare = [suite["compare"]] if suite.get("compare") else []
    others = [e for e in present if e not in subjects and e not in compare]
    return list(dict.fromkeys(subjects + compare + others))


def render_suite(document: dict[str, Any], registry: dict[str, Any], suite: dict[str, Any]) -> str:
    """The suite as a Markdown table (ending in a newline)."""
    parameters, metrics = registry["parameters"], registry["metrics"]
    engines = engine_order(document, suite)
    names = {key: engine.get("name", key) for key, engine in document.get("engines", {}).items()}
    compare = suite.get("compare")
    subjects = [e for e in engines if document["engines"].get(e, {}).get("role") == "subject"]
    header = [_with_unit(parameters[a]["label"], parameters[a].get("unit")) for a in suite["axes"]] or ["Result"]
    align = ["---:" if parameters[a]["type"] in ("integer", "number") else "---" for a in suite["axes"]] or ["---"]
    for metric in suite["metrics"]:
        spec = metrics[metric]
        for engine in engines:
            header.append(_with_unit(f"{names.get(engine, engine)} {spec['label']}", display_unit(spec)))
            align.append("---:")
            if compare and engine == compare and subjects and compare not in subjects:
                header.append("Gain")
                align.append("---:")
    rows: dict[str, dict[str, Any]] = {}
    for result in suite.get("results", []):
        key = repr([result["params"].get(a) for a in suite["axes"]])
        rows.setdefault(key, {"params": result["params"], "by_engine": {}})["by_engine"][result["engine"]] = result
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for row in rows.values():
        variants = document.get("model", {}).get("variants", {})
        cells = [variants[value]["label"] if a == "model_variant" and value in variants else _param_text(value)
                 for a in suite["axes"] for value in [row["params"][a]]] or [suite["title"]]
        for metric in suite["metrics"]:
            spec = metrics[metric]
            digits = int(spec.get("digits", 2))
            factor = unit_factor(spec["unit"], display_unit(spec)) or 1.0
            texts: dict[str, str] = {}
            numbers: dict[str, float | None] = {}
            for engine in engines:
                result = row["by_engine"].get(engine)
                status = result.get("status") if result else "todo"
                value = (result or {}).get("metrics", {}).get(metric)
                numbers[engine] = value.get("value") if status == "measured" and value else None
                if status == "unsupported" or (value or {}).get("status") == "unsupported":
                    texts[engine] = NA
                elif status == "measured":
                    texts[engine] = _value_text(value, digits, factor) or TODO
                elif status == "inconclusive":
                    texts[engine] = "inconclusive"
                else:
                    texts[engine] = TODO
            for engine in engines:
                cells.append(texts[engine])
                if compare and engine == compare and subjects and compare not in subjects:
                    subject = subjects[0]
                    cells.append(gain(numbers[subject], numbers[compare], spec["better"],
                                      NA in (texts[subject], texts[compare])))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


Renderer = Callable[[dict[str, Any]], "str | None"]


def render_document(document: dict[str, Any], registry: dict[str, Any], markdown: str,
                    renderer: Renderer | None = None, only: set[str] | None = None) -> tuple[str, list[str]]:
    """Replace each marked table whose id is a suite; returns the text and the ids rendered.

    `renderer(suite)` may return a custom table body, or None for the generic one.
    """
    suites = {suite["id"]: suite for suite in document.get("suites", [])}
    rendered: list[str] = []

    def replace(match: re.Match[str]) -> str:
        suite = suites.get(match.group("id"))
        if suite is None or (only and suite["id"] not in only):
            return match.group(0)
        body = renderer(suite) if renderer else None
        if body is None:
            body = render_suite(document, registry, suite)
        rendered.append(suite["id"])
        return f"<!-- bench:{suite['id']} -->\n{body}<!-- /bench -->"

    return MARKER_RE.sub(replace, markdown), rendered


def marker_ids(markdown: str) -> list[str]:
    return [m.group("id") for m in MARKER_RE.finditer(markdown)]
