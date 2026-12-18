#!/usr/bin/env python3
"""Validate every docs/internal/models/*/benchmarks.json and check that BENCHMARKS.md is rendered from it.

Checks the metric registry (schemas/benchmark-metrics.json), each model's
results against it and the contract rules, that raw evidence sits in
artifacts/evidence/<run-id>.json files whose runs and results exist rather than
inline, that every `<!-- bench:<id> -->` table of a model with results names a
suite and matches its rendering, and reports required suites that hold only
TODO results. A BENCHMARKS.md with
`<!-- bench:... -->` markers but no benchmarks.json beside it fails. Standard library only;
charts are not checked (they need matplotlib).

    python3 tools/ci/check-benchmarks.py [--root .] [--model ID]...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def check_model(root: Path, model_dir: Path, registry: dict, bench, render_model) -> tuple[list[str], list[str]]:
    """(errors, notices) for one model directory."""
    path = model_dir / "benchmarks.json"
    rel = path.relative_to(root)
    try:
        document = bench.load(path)
        sides = bench.load_evidence(path)
    except ValueError as error:
        return [f"{rel}: not JSON: {error}"], []
    problems = bench.validate(document, registry, model_dir=model_dir.name, in_tree=True)
    problems += bench.inline_evidence(document) + bench.validate_evidence(document, sides)
    if problems:
        return [f"{rel}: {problem}" for problem in problems], []
    notices = [f"{rel}: required suite {suite!r} has no measured result (TODO)"
               for suite in bench.todo_required_suites(document, registry)]
    markdown_path = model_dir / "BENCHMARKS.md"
    if not markdown_path.exists():
        return [f"{rel}: no BENCHMARKS.md beside it"], notices
    markdown = markdown_path.read_text(encoding="utf-8")
    suites = {suite["id"] for suite in document["suites"]}
    errors = []
    for marker in bench.marker_ids(markdown):
        suite, platform = bench.marker_platform(document, marker)
        if suite not in suites:
            errors.append(f"{markdown_path.relative_to(root)}: table {marker!r} has no suite in benchmarks.json")
        elif platform is None:
            errors.append(f"{markdown_path.relative_to(root)}: table {marker!r} names no known platform")
    errors += [f"{markdown_path.relative_to(root)}: {marker.split('@')[0]!r} has results on another platform; "
               f"add a `<!-- bench:{marker} -->` table for them (one platform per table)"
               for marker in bench.missing_platform_markers(document, markdown)]
    rendered = render_model(root, model_dir, document, registry, markdown)
    if rendered != markdown:
        errors.append(f"{markdown_path.relative_to(root)}: tables out of date; run "
                      f"`python3 tools/bench/model-bench.py --model {model_dir.name} render`")
    return errors, notices


def render_model(root: Path, model_dir: Path, document: dict, registry: dict, markdown: str) -> str:
    """BENCHMARKS.md as `model-bench render` would write it (without charts)."""
    from gufo import benchmarks as bench

    if (model_dir / "artifacts" / "bench.json").exists():
        from gufo.model_bench.config import load_config
        from gufo.model_bench.render import render_document

        return render_document(load_config(root, model_dir.name), markdown)[0]
    return bench.render_document(document, registry, markdown)[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=Path(__file__).resolve().parents[2], type=Path)
    parser.add_argument("--model", action="append", default=[], help="check only these model directories")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "tools"))
    from gufo import benchmarks as bench

    registry = bench.load_registry(bench.registry_path(root))
    errors = [f"schemas/benchmark-metrics.json: {p}" for p in bench.validate_registry(registry)]
    notices: list[str] = []
    models_root = root / "docs" / "internal" / "models"
    models = sorted(p.parent for p in models_root.glob("*/benchmarks.json"))
    unrecorded = [p for p in sorted(models_root.glob("*/BENCHMARKS.md"))
                  if p.parent not in models and bench.marker_ids(p.read_text(encoding="utf-8"))]
    if args.model:
        models = [m for m in models if m.name in args.model]
        unrecorded = [p for p in unrecorded if p.parent.name in args.model]
    registry_ok = not errors
    errors += [f"{p.relative_to(root)}: has bench tables but no benchmarks.json beside it" for p in unrecorded]
    if registry_ok:
        for model_dir in models:
            model_errors, model_notices = check_model(root, model_dir, registry, bench, render_model)
            errors += model_errors
            notices += model_notices
    for notice in notices:
        print(f"[check-benchmarks] notice: {notice}")
    if errors:
        print(f"[check-benchmarks] FAILED: {len(errors)} problems:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"[check-benchmarks] {len(models)} benchmarks.json files valid and rendered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
