#!/usr/bin/env python3
"""Upgrade a model directory's benchmark results from gufo-benchmarks/1 to /2.

    python3 tools/gufo/benchmarks/migrate.py [--check] DIR...

DIR is a model directory: `benchmarks.json`, `BENCHMARKS.md` and, for
model-bench models, `artifacts/bench.json` (or `bench.json`) and
`artifacts/charts/`. Each step is idempotent and keeps every value, run and
result:

- benchmarks.json: `core.upgrade` (drafter suites renamed to
  `single-drafter`/`multi-drafter` with `fixed.drafter`, `npu` to `devices`,
  `model.highlights` dropped, retired drafters marked), then the in-tree
  model fields of MODEL_FIELDS where the file lacks them (`max_context`, the
  native context; `drafter`, the drafter the published serving command
  installs). A model whose drafter has no drafter suite gets TODO ones.
- BENCHMARKS.md: `<!-- bench:<id> -->` markers and chart links of renamed
  suites; chart files are renamed with them.
- bench.json: `single-<drafter>`/`multi-<drafter>` tables and their workload
  ids become `single-drafter`/`multi-drafter`; single-user depth lists gain
  the canonical depths up to `model.max_context`, with `long_context` for
  those beyond `context`.

It does not re-render tables: run `model-bench.py --model <id> render` (or
`render --check`) afterwards. `--check` changes nothing and fails when a
directory still needs the migration.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from gufo.benchmarks import core  # noqa: E402
else:
    from . import core

# The model fields gufo-benchmarks/2 introduced, for this repository's models:
# `max_context` is the GGUF `<arch>.context_length` (Loom: its package's
# Qwen3-0.6B, 40,960), `drafter` the drafter `gufo model install` fetches by
# default (src/models/*/extension.json). An upgraded copy of an older file
# gets them here; a measured file keeps its own.
MODEL_FIELDS: dict[str, dict[str, Any]] = {
    "deepseek-v4.1-flash": {"max_context": 1048576, "drafter": "dspark"},
    "inkling-2-mini": {"max_context": 1048576, "drafter": "dflash2"},
    "loom": {"max_context": 40960},
    "qwen3.8-27b": {"max_context": 262144, "drafter": "dflash2"},
    "qwen3.8-flash-next": {"max_context": 262144, "drafter": "dflash2"},
    "qwen4-35b-a3b": {"max_context": 1048576, "drafter": "dflash2"},
}
# Room a single-user server keeps beyond depth + prompt + output (bench.json `context` - 131072 - 2176).
CONTEXT_SLACK = 512
MODEL_KEYS = ("id", "name", "short", "category", "summary", "format", "platform", "max_context", "drafter",
              "notes", "sources", "variants")


def migrate_document(document: dict[str, Any], registry: dict[str, Any],
                     bench_config: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """(the /2 document, suite renames old -> new)."""
    upgraded = core.upgrade(document)
    renames = core.suite_renames(document, upgraded) if upgraded is not document else {}
    upgraded = json.loads(json.dumps(upgraded))
    model = upgraded.get("model")
    if isinstance(model, dict):
        for key, value in MODEL_FIELDS.get(model.get("id"), {}).items():
            model.setdefault(key, value)
        upgraded["model"] = {**{k: model[k] for k in MODEL_KEYS if k in model},
                             **{k: v for k, v in model.items() if k not in MODEL_KEYS}}
        add_drafter_suites(upgraded, registry, bench_config)
    return upgraded, renames


def add_drafter_suites(document: dict[str, Any], registry: dict[str, Any],
                       bench_config: dict[str, Any] | None) -> None:
    """TODO suites for each drafter suite the profile requires of a model with `model.drafter` but lacks."""
    drafter = core.model_drafter(document)
    spec = core.profile(document, registry)
    if not drafter:
        return
    subject = next(iter(core._subject_engines(document)), "gufo")
    variants = list((document.get("model") or {}).get("variants") or {}) or ["default"]
    tables = (bench_config or {}).get("tables") or {}
    speculative = (bench_config or {}).get("speculative") or {}
    if (document["model"].get("id"), speculative.get("mode")) in core.RETIRED_DRAFTERS:
        speculative = {}  # bench.json still measures a retired drafter: the TODO suites name the served one
    for suite_id in spec.get("drafter", []):
        if core.matching_suites(document, suite_id):
            continue
        hint = spec["suites"][suite_id]
        mode = speculative.get("mode")
        per_variant = any(spec.get("per_variant") for key, spec in tables.items()
                          if key == suite_id or ((m := _drafter_table(key, mode))
                                                 and f"{m['kind']}-{core.DRAFTER_MODE}{m['rest']}" == suite_id))
        reference = next((k for k, e in document.get("engines", {}).items() if e.get("role") == "reference"), None)
        for variant in (variants if per_variant else [None]):
            # What model-bench will measure: bench.json's drafter, else the served one.
            measured = speculative.get("mode") or drafter
            fixed = {**hint.get("fixed", {}), "drafter": measured}
            cells = core.canonical_cells(document, hint) or []
            label = speculative.get("label", drafter)
            suite: dict[str, Any] = {
                "id": f"{suite_id}-{variant}" if variant else suite_id,
                "title": f"{'Single user' if suite_id.startswith('single') else 'Multiple users'}, {label}",
                **({"variant": variant} if variant else {}),
                "fixed": fixed, "axes": list(hint["axes"]), "metrics": list(hint["metrics"]),
                **({"compare": reference} if reference else {}),
                "results": [{"engine": subject, "params": dict(cell), "status": "todo"} for cell in cells],
            }
            suites = document["suites"]
            after = max((i for i, s in enumerate(suites) if str(s.get("id", "")).startswith(suite_id.split("-")[0])),
                        default=len(suites) - 1)
            suites.insert(after + 1, suite)


def migrate_markdown(text: str, renames: dict[str, str]) -> str:
    for old, new in renames.items():
        text = re.sub(rf"<!-- bench:{re.escape(old)}(@[\w-]+)? -->", lambda m: f"<!-- bench:{new}{m.group(1) or ''} -->",
                      text)
        text = text.replace(f"artifacts/charts/{old}.svg)", f"artifacts/charts/{new}.svg)")
    return text


def _drafter_table(key: str, mode: str | None) -> re.Match[str] | None:
    match = core._DRAFTER_NAMED.fullmatch(key)
    return match if match and mode and match["name"] == mode else None


def canonical_depths(document: dict[str, Any], registry: dict[str, Any], suite_id: str) -> list[int]:
    hint = (core.profile(document, registry).get("suites") or {}).get(suite_id) or {}
    cells = core.canonical_cells(document, hint) or []
    return sorted({c["depth"] for c in cells if isinstance(c.get("depth"), int)})


def migrate_bench_config(data: dict[str, Any], document: dict[str, Any],
                         registry: dict[str, Any]) -> dict[str, Any] | None:
    """bench.json with drafter-named tables renamed and the canonical depths added.

    None when it still measures a retired drafter: that model's bench.json
    (and its drafter tables in BENCHMARKS.md) comes from main instead.
    """
    data = json.loads(json.dumps(data))
    mode = (data.get("speculative") or {}).get("mode")
    if (document.get("model", {}).get("id"), mode) in core.RETIRED_DRAFTERS:
        return None
    tables: dict[str, Any] = {}
    for key, spec in data.get("tables", {}).items():
        match = _drafter_table(key, mode)
        new = f"{match['kind']}-{core.DRAFTER_MODE}{match['rest']}" if match else key
        if match and isinstance(spec.get("workloads"), dict):
            spec["workloads"] = {(new + w[len(key):] if w.startswith(key) else w): v
                                 for w, v in spec["workloads"].items()}
        tables[new] = spec
    data["tables"] = tables
    limit = document.get("model", {}).get("max_context")
    for key, spec in tables.items():
        base = "single-ar" if not spec.get("speculative") else "single-drafter"
        if not key.startswith("single-") or "depths" not in spec:
            continue
        depths = canonical_depths(document, registry, base)
        merged = sorted({int(d) for d in spec["depths"]} | set(depths))
        spec["depths"] = merged
        used = int(spec.get("prompt_tokens", 0)) + int(spec.get("output_tokens", 0)) + CONTEXT_SLACK
        if isinstance(limit, int) and max(merged) + used > int(spec.get("context", 0)):
            spec["long_context"] = int(limit)
    return data


def _bench_config_path(directory: Path) -> Path | None:
    for path in (directory / "artifacts" / "bench.json", directory / "bench.json"):
        if path.exists():
            return path
    return None


def migrate_dir(directory: Path, registry: dict[str, Any], check: bool = False) -> list[str]:
    """Migrate one model directory; returns the files that changed (or would)."""
    changed: list[str] = []
    path = directory / "benchmarks.json"
    if not path.exists():
        return changed
    document = core.load(path)
    config_path = _bench_config_path(directory)
    config = core.load(config_path) if config_path else None
    upgraded, renames = migrate_document(document, registry, config)
    writes: dict[Path, str] = {}
    if upgraded != document:
        writes[path] = core.dumps(upgraded)
    markdown_path = directory / "BENCHMARKS.md"
    if markdown_path.exists():
        markdown = markdown_path.read_text(encoding="utf-8")
        migrated = migrate_markdown(markdown, renames)
        if migrated != markdown:
            writes[markdown_path] = migrated
    if config_path and config is not None:
        migrated_config = migrate_bench_config(config, upgraded, registry)
        if migrated_config is None:
            print(f"warning: {config_path} measures a retired drafter; take main's bench.json and "
                  "BENCHMARKS.md for this model, then render", file=sys.stderr)
        elif migrated_config != config:
            writes[config_path] = json.dumps(migrated_config, indent=2, ensure_ascii=False) + "\n"
    charts = directory / "artifacts" / "charts"
    moves = [(charts / f"{old}.svg", charts / f"{new}.svg") for old, new in renames.items()
             if (charts / f"{old}.svg").exists() and not (charts / f"{new}.svg").exists()]
    changed = [str(p) for p in writes] + [f"{a} -> {b}" for a, b in moves]
    if check and config_path and config is not None and migrated_config is None:
        changed.append(f"{config_path} (by hand: it measures a retired drafter)")
    if check:
        return changed
    for target, text in writes.items():
        target.write_text(text, encoding="utf-8")
    for old, new in moves:
        old.rename(new)
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", nargs="+", type=Path, help="model directories (docs/internal/models/<id>)")
    parser.add_argument("--check", action="store_true", help="change nothing; fail if a directory needs migrating")
    parser.add_argument("--registry", type=Path, default=None, help="benchmark-metrics.json (default: this tree's)")
    args = parser.parse_args(argv)
    registry = core.load_registry(args.registry)
    pending = []
    for directory in args.directories:
        for item in migrate_dir(directory, registry, check=args.check):
            pending.append(item)
            print(("needs migrating: " if args.check else "migrated: ") + item)
    return 1 if args.check and pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
