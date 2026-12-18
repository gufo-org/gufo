#!/usr/bin/env python3
"""Validate every docs/internal/models/*/benchmarks.json and check that BENCHMARKS.md is rendered from it.

Checks the metric registry (schemas/benchmark-metrics.json), each model's
results against it and the contract rules, that no raw evidence is in the
repository (inline in benchmarks.json or under artifacts/evidence/), that
every `<!-- bench:<id> -->` table of a model with results names a suite and
matches its rendering, and that `model.drafter` is the drafter the model's
extension installs by default (the published serving command) and the one its
bench.json measures. It reports, as notices, required suites that hold only
TODO results and the canonical cells of the category profile a model has not
measured, so main stays green until they are. A BENCHMARKS.md with
`<!-- bench:... -->` markers but no benchmarks.json beside it fails. Standard
library only; charts are not checked (they need matplotlib).

    python3 tools/ci/check-benchmarks.py [--root .] [--model ID]...
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path


def published_drafters(root: Path, document: dict) -> set[str] | None:
    """Drafters the model's extension installs by default; None when its sources hold no extension.json.

    The extension.json under the model's `sources` names, per model, its
    components with `install: default`; a component whose option is one of the
    provider's `serving.draft_options` is the drafter the published serving
    command (`gufo model install`, then `gufo serve`) runs.
    """
    globs = (document.get("model") or {}).get("sources") or []
    manifests = [m for m in sorted((root / "src" / "models").glob("*/extension.json"))
                 if any(fnmatch.fnmatch(m.relative_to(root).as_posix(), g) for g in globs)]
    if not manifests:
        return None
    found: set[str] = set()
    for manifest in manifests:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        options = {option: mode for provider in data.get("providers", [])
                   for mode, option in ((provider.get("serving") or {}).get("draft_options") or {}).items()}
        for model in data.get("models", []):
            found |= {options[c["option"]] for c in model.get("components", [])
                      if c.get("install") == "default" and c.get("option") in options}
    return found


def drafter_problems(root: Path, model_dir: Path, document: dict) -> list[str]:
    """`model.drafter` against the extension's default drafter and bench.json's measured one."""
    problems = []
    drafter = (document.get("model") or {}).get("drafter")
    published = published_drafters(root, document)
    if published is not None and published and drafter not in published:
        problems.append(f"model.drafter is {drafter!r}, but the published serving command installs "
                        f"{' or '.join(sorted(published))}; set model.drafter and measure its drafter suites")
    elif published is not None and not published and drafter:
        problems.append(f"model.drafter is {drafter!r}, but the model's extension installs no drafter")
    config = model_dir / "artifacts" / "bench.json"
    if config.exists():
        measured = (json.loads(config.read_text(encoding="utf-8")).get("speculative") or {}).get("mode")
        if measured and not drafter:
            problems.append(f"bench.json measures drafter {measured!r} but model.drafter is unset")
    return problems


def check_model(root: Path, model_dir: Path, registry: dict, bench, render_model) -> tuple[list[str], list[str]]:
    """(errors, notices) for one model directory."""
    path = model_dir / "benchmarks.json"
    rel = path.relative_to(root)
    try:
        document = bench.load(path)
    except ValueError as error:
        return [f"{rel}: not JSON: {error}"], []
    problems = bench.validate(document, registry, model_dir=model_dir.name, in_tree=True)
    problems += bench.inline_evidence(document) + bench.in_tree_evidence(path)
    if problems:
        return [f"{rel}: {problem}" for problem in problems], []
    problems = drafter_problems(root, model_dir, document) + bench_config_problems(model_dir, document, registry, bench)
    if problems:
        return [f"{rel}: {problem}" for problem in problems], []
    notices = [f"{rel}: {notice}" for notice in bench.notices(document, registry)]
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


def bench_config_problems(model_dir: Path, document: dict, registry: dict, bench) -> list[str]:
    """bench.json's single-user tables must list every canonical depth, so a run measures them."""
    config = model_dir / "artifacts" / "bench.json"
    if not config.exists():
        return []
    tables = json.loads(config.read_text(encoding="utf-8")).get("tables") or {}
    canonical = bench.profile(document, registry).get("suites") or {}
    problems = []
    for key, spec in tables.items():
        base = "single-drafter" if spec.get("speculative") else "single-ar"
        if key != base or base not in canonical or "depths" not in spec:  # other tables stay outside the grid
            continue
        cells = bench.canonical_cells(document, canonical[base]) or []
        missing = sorted({c["depth"] for c in cells} - {int(d) for d in spec["depths"]})
        if missing:
            problems.append(f"bench.json tables.{key}.depths lacks canonical depths {missing}; run "
                            "`python3 tools/gufo/benchmarks/migrate.py` on the model directory")
        turn = int(spec.get("prompt_tokens", 0)) + int(spec.get("output_tokens", 0))
        capacity = max(int(spec.get("context", 0)), int(spec.get("long_context", 0)))
        if spec["depths"] and max(int(d) for d in spec["depths"]) + turn > capacity:
            problems.append(f"bench.json tables.{key}: its deepest depth does not fit context or long_context")
    return problems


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
