"""benchmarks.json as the store behind model-bench's tables.

A model-bench table, measured by one target (`gufo`, `reference`, or a TP=2
topology) in one mode, is a **slot**: one engine's results in one suite,
narrowed by fixed parameter values (a workload label, a mode, a host count).
`run` writes each measured row as a result with its own run; `render` reads
the results back through `legacy_artifact`, which rebuilds the per-table
artifact the layouts were written against, so the published tables keep
their exact text. Raw per-sample data is each run's and result's `evidence`
in memory; `save` keeps it out of benchmarks.json, in one local file per run
under `config.evidence_dir` (`<--log-dir>/evidence/<model>/`), and `load`
reads it back. It is never committed.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from gufo import benchmarks as bench

from .config import BenchConfig, TableSpec

SUBJECT = "gufo"
REFERENCE_HOMEPAGES = {"llama.cpp": "https://github.com/ggml-org/llama.cpp"}
# Model-bench targets: (engine role, hosts). `gufo-tp2-q8` is the Q8 model on a pair.
TARGETS = {"gufo": ("subject", None), "reference": ("reference", None),
           "gufo-onehost": ("subject", 1), "gufo-tp2": ("subject", 2), "gufo-tp2-q8": ("subject", "q8")}
METRICS = {  # table kind -> (row field, metric id, metric base units per row-field unit)
    "single": (("pp", "prefill_tok_s", 1), ("tg", "decode_tok_s", 1)),
    "loading": (("ready_s", "load_ready_s", 1),),
    "memory": (("gib", "peak_device_memory_bytes", 2 ** 30),),
    "image-encoder": (("ms", "image_prefill_s", 1e-3),),
}
MULTI_METRIC = "aggregate_decode_tok_s"
# Run fields rebuilt into a per-table artifact rather than kept in run.evidence.
TABLE_FIELDS = ("rows", "notes", "source", "fingerprint", "server", "measuredOn")
REPORT_FIELDS = ("results", "notes", "source", "fingerprintId", "canonical")
TP2_Q8_SINGLE, TP2_Q8_MULTI = "tp2-q8", "tp2-q8-multi"
Q8_AR_WORKLOAD = "mixed"


@dataclass(frozen=True)
class Slot:
    suite: str
    engine: str
    params: tuple[tuple[str, Any], ...]  # fixed values of the suite's other axes
    kind: str
    parent: TableSpec
    table: TableSpec
    target: str
    mode: str | None

    @property
    def fixed(self) -> dict[str, Any]:
        return dict(self.params)


# ----- file --------------------------------------------------------------------


def path(config: BenchConfig) -> Path:
    """benchmarks.json: the model's, or the --artifacts-dir/--bench-dir experiment copy."""
    if config.artifacts_override is not None:
        return config.artifacts_override / "benchmarks.json"
    return config.model_dir / "benchmarks.json"


def load(config: BenchConfig) -> dict[str, Any] | None:
    cache = config.__dict__.setdefault("_benchmarks", {})
    target = path(config)
    if target not in cache:
        cache[target] = bench.read(target, config.evidence_dir) if target.exists() else None
    return cache[target]


def sort_results(document: dict[str, Any]) -> None:
    """Results of each suite by engine (subject first) and then by axis values."""
    roles = {key: engine.get("role") for key, engine in document.get("engines", {}).items()}
    for suite in document["suites"]:
        engines = list(dict.fromkeys(r["engine"] for r in suite["results"]))
        engines.sort(key=lambda e: roles.get(e) != "subject")
        suite["results"].sort(key=lambda r: (engines.index(r["engine"]),
                                             [r["params"].get(a) for a in suite["axes"]]))


def save(config: BenchConfig, document: dict[str, Any]) -> None:
    bench.prune(document)
    sort_results(document)
    target = path(config)
    bench.write(target, document, config.evidence_dir)
    config.__dict__.setdefault("_benchmarks", {})[target] = document
    print(f"benchmarks: {target}" + (f"; evidence: {config.evidence_dir}" if config.evidence_dir else ""))


def new_document(config: BenchConfig) -> dict[str, Any]:
    model = config.data.get("model", {})
    document: dict[str, Any] = {
        "schema": bench.SCHEMA,
        "model": {
            "id": config.model,
            "name": model.get("name") or model.get("label") or config.model,
            "category": config.category,
            "summary": "TODO: what this model is and which build is measured, in one or two sentences.",
            "sources": [],
            "variants": {key: {"label": v["label"]} for key, v in config.variants.items()},
        },
        "hosts": {}, "engines": {}, "runs": {}, "suites": [],
    }
    return document


def document_for_write(config: BenchConfig) -> dict[str, Any]:
    document = load(config)
    if document is None:
        document = new_document(config)
        print(f"benchmarks: new {path(config)}; fill in model.name, summary and sources")
    ensure_engines(config, document)
    if config.__dict__.get("extension"):
        document["model"].pop("sources", None)  # extensions publish no gufo source paths
    return document


def ensure_engines(config: BenchConfig, document: dict[str, Any]) -> None:
    engines = document.setdefault("engines", {})
    engines.setdefault(SUBJECT, {"name": "Gufo", "role": "subject"})
    name = config.reference_name
    if name not in engines:
        engines[name] = {"name": name, "role": "reference"}
        if name in REFERENCE_HOMEPAGES:
            engines[name]["homepage"] = REFERENCE_HOMEPAGES[name]


# ----- slots and suites ----------------------------------------------------------


def parent_of(config: BenchConfig, table: TableSpec) -> tuple[TableSpec, str | None]:
    """The marked table a workload table belongs to, and the workload's label."""
    for parent in config.tables():
        for workload in parent.workload_tables():
            if workload.id == table.id:
                return parent, workload.spec["label"]
    return table, None


def _multi_modes(table: TableSpec) -> list[str]:
    return list(table.spec.get("modes", ["ar"]))


def slot(config: BenchConfig, table: TableSpec, target: str, mode: str | None = None) -> Slot:
    if target not in TARGETS:
        raise SystemExit(f"unknown target {target!r}; expected one of {', '.join(TARGETS)}")
    role, hosts = TARGETS[target]
    engine = SUBJECT if role == "subject" else config.reference_name
    parent, workload = parent_of(config, table)
    kind = table.kind
    params: dict[str, Any] = {}
    if hosts == "q8":
        if kind not in ("single", "multi"):
            raise SystemExit(f"{table.id}: the Q8 pair measures single-user and concurrency tables only")
        suite = TP2_Q8_SINGLE if kind == "single" else TP2_Q8_MULTI
        speculative = table.speculative if kind == "single" else (mode or "ar") != "ar"
        params["mode"] = bench.DRAFTER_MODE if speculative else "ar"
        params["workload"] = workload or Q8_AR_WORKLOAD
        return Slot(suite, engine, tuple(params.items()), kind, parent, table, target, mode)
    suite = parent.id + ("-tp2" if hosts else "")
    if workload is not None:
        params["workload"] = workload
    if kind == "multi" and _multi_modes(parent) != ["ar"]:
        params["mode"] = mode_param(mode)
    if hosts:
        params["tp_ranks"] = hosts
    return Slot(suite, engine, tuple(params.items()), kind, parent, table, target, mode)


def mode_param(mode: str | None) -> str:
    """A run's mode (`ar`, or the drafter: mtp, dflash2, ...) as the suite's `mode` value: `ar` or `drafter`."""
    return "ar" if mode in (None, "ar") else bench.DRAFTER_MODE


def measured_config(config: BenchConfig, slot_: Slot) -> BenchConfig:
    """The config a slot's suite measures: its table's drafter, or the pair's for the Q8 suites.

    The Q8 suites hold AR and drafter rows of every table, so their drafter
    cannot follow the table that happens to write them.
    """
    if slot_.suite in (TP2_Q8_SINGLE, TP2_Q8_MULTI):
        return config.for_pair()
    return config.for_table(slot_.parent)


def drafting(config: BenchConfig, slot_: Slot) -> bool:
    """Whether a slot's suite measures the model's drafter (its `fixed.drafter`)."""
    config = measured_config(config, slot_)
    if slot_.suite in (TP2_Q8_SINGLE, TP2_Q8_MULTI):
        return bool(config.speculative.get("mode"))
    if slot_.kind == "single":
        return slot_.parent.speculative
    return slot_.kind == "multi" and _multi_modes(slot_.parent) != ["ar"]


def row_axis(kind: str) -> str:
    return {"single": "depth", "multi": "concurrency", "loading": "model_variant",
            "memory": "workload", "image-encoder": "image_px"}[kind]


def row_param(kind: str, key: str) -> Any:
    """A per-table artifact's row key as the suite's axis value."""
    if kind == "multi":
        return int(key[1:])
    if kind in ("single", "image-encoder"):
        return int(key)
    return key


def row_key(kind: str, value: Any) -> str:
    return f"c{value}" if kind == "multi" else str(value)


def row_label(config: BenchConfig, kind: str, value: Any) -> str:
    """The row label the rendered table shows for an axis value."""
    if kind == "single":
        return f"{value:,}"
    if kind == "loading":
        return config.variant_label(value)
    if kind == "image-encoder":
        return f"{value}×{value}"
    return str(value)


def row_values(config: BenchConfig, table: TableSpec, slot_: Slot) -> list[Any]:
    """Every row a slot's table shows, as axis values."""
    spec = slot_.parent.spec
    if slot_.kind == "single":
        tp2 = slot_.suite != slot_.parent.id
        return [int(d) for d in (spec.get("tp2_depths", spec["depths"]) if tp2 else spec["depths"])]
    if slot_.kind == "multi":
        return [int(c) for c in spec["concurrency"]]
    if slot_.kind == "loading":
        return list(config.variants)
    if slot_.kind == "memory":
        return [w["id"] for w in spec["workloads"]]
    return [int(s) for s in spec["sizes"]]


def suite_skeleton(config: BenchConfig, slot_: Slot) -> dict[str, Any]:
    """A suite's static fields, derived from bench.json."""
    config = measured_config(config, slot_)
    parent, kind = slot_.parent, slot_.kind
    spec = parent.spec
    speculative = config.speculative.get("mode")
    title = spec.get("title", parent.id)
    fixed: dict[str, Any] = {}
    axes = [row_axis(kind)] + [key for key, _ in slot_.params]
    if slot_.suite == TP2_Q8_SINGLE:
        title, axes = "Q8 over RDMA, single user", ["depth", "mode", "workload"]
    elif slot_.suite == TP2_Q8_MULTI:
        title, axes = "Q8 over RDMA, multiple users", ["concurrency", "mode", "workload"]
    elif slot_.suite != parent.id:
        title += ", one host and RDMA"
    if slot_.suite in (TP2_Q8_SINGLE, TP2_Q8_MULTI):
        fixed["tp_ranks"] = 2
    if kind == "single":
        fixed.update(prompt_tokens=int(spec["prompt_tokens"]), output_tokens=int(spec["output_tokens"]),
                     concurrency=1)
        if "mode" not in axes:
            fixed["mode"] = bench.DRAFTER_MODE if parent.speculative else "ar"
        metrics = [metric for _, metric, _ in METRICS["single"]]
    elif kind == "multi":
        if spec.get("prompt_tokens"):
            fixed["prompt_tokens"] = int(spec["prompt_tokens"])
        fixed["output_tokens"] = int(spec["output_tokens"])
        fixed["context"] = int(spec["context"])
        if "mode" not in axes:
            fixed["mode"] = "ar"
        metrics = [MULTI_METRIC]
    elif kind == "loading":
        fixed.update(context=int(spec["context"]), concurrency=int(spec.get("sessions", 1)))
        metrics = [metric for _, metric, _ in METRICS["loading"]]
    elif kind == "memory":
        fixed.update(context=int(spec["context"]), mode=spec.get("mode", "ar"), concurrency=1)
        metrics = [metric for _, metric, _ in METRICS["memory"]]
    else:
        metrics = [metric for _, metric, _ in METRICS["image-encoder"]]
    if speculative and drafting(config, slot_):
        fixed["drafter"] = speculative
    suite: dict[str, Any] = {"id": slot_.suite, "title": title}
    if parent.variant and slot_.suite not in (TP2_Q8_SINGLE, TP2_Q8_MULTI):
        suite["variant"] = parent.variant
    suite.update(fixed=fixed, axes=axes, metrics=metrics)
    if slot_.suite == parent.id:
        suite["compare"] = config.reference_name
    suite["results"] = []
    return suite


def find_suite(document: dict[str, Any] | None, suite_id: str) -> dict[str, Any] | None:
    for suite in (document or {}).get("suites", []):
        if suite["id"] == suite_id:
            return suite
    return None


def suite_for_write(config: BenchConfig, document: dict[str, Any], slot_: Slot) -> dict[str, Any]:
    """The slot's suite, created in table order, with static fields refreshed from bench.json."""
    skeleton = suite_skeleton(config, slot_)
    suite = find_suite(document, slot_.suite)
    if suite is None:
        document["suites"].append(skeleton)
        order = suite_order(config)
        document["suites"].sort(key=lambda s: order.get(s["id"], len(order)))
        return skeleton
    before, after = (suite.get("fixed") or {}).get("drafter"), skeleton["fixed"].get("drafter")
    if before and before != after and any(r.get("status") != "todo" for r in suite.get("results", [])):
        # Refreshing `fixed` would relabel the old drafter's results as the new one's.
        raise SystemExit(f"{slot_.suite}: holds results of drafter {before!r}, but bench.json now measures "
                         f"{after!r}; first keep them as history (rename the suite to one named for "
                         f"{before!r} and add `retired: {{reason}}`) or delete them")
    for key in ("title", "fixed", "axes", "metrics"):
        suite[key] = skeleton[key]
    return suite


def suite_order(config: BenchConfig) -> dict[str, int]:
    """Published tables first, in bench.json order, then their TP=2 companions."""
    ids = [t.id for t in config.tables()]
    ids += [f"{i}-tp2" for i in ids] + [TP2_Q8_SINGLE, TP2_Q8_MULTI]
    return {suite_id: index for index, suite_id in enumerate(ids)}


def platform(config: BenchConfig, document: dict[str, Any] | None) -> str:
    """The platform model-bench reads and writes: the measured host's (`run`), else the model's default."""
    return config.__dict__.get("platform") or bench.default_platform(document or {})


def slot_results(document: dict[str, Any] | None, slot_: Slot, platform_: str | None = None) -> list[dict[str, Any]]:
    """A slot's results; only those measured on `platform_` when given (tables never mix platforms)."""
    suite = find_suite(document, slot_.suite)
    if suite is None:
        return []
    fixed = slot_.fixed
    return [r for r in suite["results"] if r["engine"] == slot_.engine
            and all(r["params"].get(k) == v for k, v in fixed.items())
            and (platform_ is None or bench.result_platform(document, r) == platform_)]


def _params(slot_: Slot, value: Any) -> dict[str, Any]:
    params = {row_axis(slot_.kind): value, **slot_.fixed}
    if slot_.suite == TP2_Q8_SINGLE:
        return {"depth": value, "mode": params["mode"], "workload": params["workload"]}
    if slot_.suite == TP2_Q8_MULTI:
        return {"concurrency": value, "mode": params["mode"], "workload": params["workload"]}
    return params


def same_cell(document: dict[str, Any], left: dict[str, Any], right: dict[str, Any]) -> bool:
    """One engine at the same params on the same platform: a result replaces the other."""
    return (left["engine"] == right["engine"] and left["params"] == right["params"]
            and bench.result_platform(document, left) == bench.result_platform(document, right))


def upsert(document: dict[str, Any], suite: dict[str, Any], result: dict[str, Any]) -> None:
    for index, existing in enumerate(suite["results"]):
        if same_cell(document, existing, result):
            suite["results"][index] = result
            return
    suite["results"].append(result)


def clear(config: BenchConfig, table: TableSpec, target: str, mode: str | None = None) -> None:
    """Forget a slot's results (`run --fresh`)."""
    document = load(config)
    slot_ = slot(config, table, target, mode)
    suite = find_suite(document, slot_.suite)
    if suite is None:
        return
    gone = {id(r) for r in slot_results(document, slot_, platform(config, document))}
    suite["results"] = [r for r in suite["results"] if id(r) not in gone]


# ----- runs ----------------------------------------------------------------------

VERSION_RE = re.compile(r"build (\d+), commit ([0-9a-f]+)")


def reference_version(notes: Iterable[str]) -> str:
    """A reference build named as b<build>-<commit> from its `--version` note."""
    for note in notes:
        match = VERSION_RE.search(note)
        if match:
            return f"b{match.group(1)}-{match.group(2)}"
    return "unknown"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", text).strip("-") or "run"


def add_run(document: dict[str, Any], run: dict[str, Any], label: str) -> str:
    """Store a run under a readable unique id; an identical run is reused."""
    version = run["version"]
    short = version[:8] if run["engine"] == SUBJECT else version.split("-")[-1]
    base = _slug(f"{run['engine']}-{run['date']}-{short}-{label}")
    run_id, counter = base, 1
    while run_id in document["runs"] and document["runs"][run_id] != run:
        counter += 1
        run_id = f"{base}-{counter}"
    document["runs"][run_id] = run
    return run_id


def make_run(config: BenchConfig, document: dict[str, Any], *, engine: str, source: dict[str, Any] | None,
             fingerprint_id: str | None, canonical: dict[str, Any] | None, date: str,
             command: list[str] | None, notes: list[str], evidence: dict[str, Any],
             patch_id: str | None = None, extension: dict[str, str] | None = None) -> dict[str, Any]:
    source = source or {}
    run: dict[str, Any] = {"engine": engine}
    if engine == SUBJECT:
        run["version"] = source.get("revision") or "unknown"
        if "dirty" in source:
            run["dirty"] = bool(source["dirty"])
        if patch_id:
            run["patch_id"] = patch_id
        if source.get("buildMode"):
            run["build"] = source["buildMode"]
    else:
        run["version"] = reference_version(notes)
        evidence = {"source": source, **evidence}
    run["date"] = date
    if fingerprint_id is None or canonical is None:
        raise SystemExit("a run needs the host fingerprint (`gufo diagnose --fingerprint --json`)")
    try:
        entry = bench.host_entry(canonical)
    except bench.PlatformError as error:
        raise SystemExit(str(error)) from error
    known = document["hosts"].get(fingerprint_id)
    if known is not None and known != entry:
        raise SystemExit(f"host {fingerprint_id}: fingerprint differs from the stored one")
    document["hosts"][fingerprint_id] = entry
    run["host"] = fingerprint_id
    if command is not None:
        run["command"] = list(command)
    extension = extension or config.__dict__.get("extension")
    if extension and engine == SUBJECT:
        run["extension"] = dict(extension)
    run["notes"] = list(notes)
    if evidence:
        run["evidence"] = evidence
    return run


def _run_label(slot_: Slot) -> str:
    label = slot_.table.id
    if slot_.target not in ("gufo", "reference"):
        label += "-" + slot_.target.removeprefix("gufo-")
    if slot_.kind == "multi":
        label += f"-{slot_.mode or 'ar'}"
    return label


# ----- writing ---------------------------------------------------------------------


def table_results(config: BenchConfig, document: dict[str, Any], slot_: Slot,
                  artifact: dict[str, Any], *, patch_id: str | None = None) -> list[dict[str, Any]]:
    """A per-table artifact (rows of one target) as a run plus one result per row."""
    fingerprint = artifact.get("fingerprint") or {}
    canonical = fingerprint.get("canonical")
    if canonical is not None and fingerprint.get("schemaVersion") != canonical.get("schemaVersion"):
        raise SystemExit(f"{slot_.table.id}: fingerprint schemaVersion differs from its canonical one")
    evidence = {k: v for k, v in artifact.items() if k not in TABLE_FIELDS}
    run = make_run(config, document, engine=slot_.engine, source=artifact.get("source"),
                   fingerprint_id=fingerprint.get("fingerprintId"), canonical=canonical,
                   date=artifact["measuredOn"], command=artifact.get("server", {}).get("command"),
                   notes=artifact.get("notes", []), evidence=evidence, patch_id=patch_id)
    run_id = add_run(document, run, _run_label(slot_))
    results = []
    for key, row in artifact.get("rows", {}).items():
        results.append(row_result(slot_, row_param(slot_.kind, key), row, run_id, run.get("command")))
    return results


def _to_base(value: Any, scale: float) -> Any:
    """A row field in the metric's base unit: exact for powers of two, decimal for 10^-n."""
    if value is None or scale == 1:
        return value
    if scale > 1:
        return value * scale
    return float(Decimal(repr(value)) * Decimal(repr(scale)))


def _from_base(value: Any, scale: float) -> Any:
    """The row field a base-unit value came from; the inverse of _to_base."""
    if value is None or scale == 1:
        return value
    if scale > 1:
        return value / scale
    return float(Decimal(repr(value)) / Decimal(repr(scale)))


def row_result(slot_: Slot, value: Any, row: dict[str, Any], run_id: str,
               command: list[str] | None = None) -> dict[str, Any]:
    params = _params(slot_, value)
    if "unavailable" in row:
        result = {"engine": slot_.engine, "params": params, "status": "unsupported",
                  "reason": row["unavailable"], "run": run_id}
        rest = {k: v for k, v in row.items() if k != "unavailable"}
        if rest:
            result["evidence"] = rest
        return result
    metrics: dict[str, Any] = {}
    evidence = dict(row)
    if command is not None and evidence.get("command") == " ".join(command):
        del evidence["command"]  # the run's command; a row keeps only one that differs
    samples = evidence.pop("samples", None)
    missing = []
    for field, metric, scale in METRICS[slot_.kind]:
        if field not in row:
            missing.append(field)
            metrics[metric] = {"value": None, "status": "unsupported"}
            continue
        value: dict[str, Any] = {"value": _to_base(evidence.pop(field), scale)}
        if value["value"] is None:
            value["status"] = "unsupported"
        if f"{field}_sd" in evidence:
            value["sd"] = _to_base(evidence.pop(f"{field}_sd"), scale)
        if samples is not None:
            value["n"] = samples
        metrics[metric] = value
    if missing:
        evidence["missingFields"] = missing
    result = {"engine": slot_.engine, "params": params, "status": "measured", "run": run_id, "metrics": metrics}
    if evidence:
        result["evidence"] = evidence
    return result


def save_table(config: BenchConfig, table: TableSpec, target: str, artifact: dict[str, Any],
               *, fresh: bool = False, patch_id: str | None = None) -> None:
    """Merge a measured per-table artifact into benchmarks.json; rows it lacks keep their results."""
    document = document_for_write(config)
    slot_ = slot(config, table, target, artifact.get("mode"))
    suite = suite_for_write(config, document, slot_)
    if fresh:
        clear(config, table, target, artifact.get("mode"))
    for result in table_results(config, document, slot_, artifact, patch_id=patch_id):
        upsert(document, suite, result)
    save(config, document)


def serving_rate(report: dict[str, Any] | None, users: int) -> float | None:
    from .render import _serving_rate

    return _serving_rate(report, users)


def report_results(config: BenchConfig, document: dict[str, Any], slot_: Slot, report: dict[str, Any],
                   *, patch_id: str | None = None) -> list[dict[str, Any]]:
    """A serving report (one target and mode) as a run plus one result per concurrency level."""
    cohorts = report.get("results", {})
    measured = {k: v for k, v in cohorts.items() if "unavailable" not in v}
    run_id = None
    if measured or "source" in report:
        evidence = {k: v for k, v in report.items() if k not in REPORT_FIELDS}
        run = make_run(config, document, engine=slot_.engine, source=report.get("source"),
                       fingerprint_id=report.get("fingerprintId"), canonical=report.get("canonical"),
                       date=report["modelBench"]["measuredOn"], command=None,
                       notes=report.get("notes", []), evidence=evidence, patch_id=patch_id)
        run_id = add_run(document, run, _run_label(slot_))
    results = []
    for key, cohort in cohorts.items():
        users = int(key[1:])
        params = _params(slot_, users)
        if "unavailable" in cohort:
            evidence = {k: v for k, v in cohort.items() if k != "unavailable"}
            result = {"engine": slot_.engine, "params": params, "status": "unsupported",
                      "reason": cohort["unavailable"]}
            if run_id is not None:
                result["run"] = run_id
                result["evidence"] = evidence
            elif evidence:  # evidence is kept per run; a result without a run has none
                raise SystemExit(f"{slot_.suite} C{users}: unavailable cohort data without a run")
            results.append(result)
            continue
        rate = serving_rate(report, users)
        result: dict[str, Any] = {"engine": slot_.engine, "params": params,
                                  "status": "measured" if rate is not None else "inconclusive", "run": run_id}
        if rate is not None:
            value: dict[str, Any] = {"value": rate}
            if cohort.get("rounds"):
                value["n"] = len(cohort["rounds"])
            result["metrics"] = {MULTI_METRIC: value}
        else:
            result["reason"] = "the cohort's samples do not yield a qualified decode rate"
        result["evidence"] = cohort
        results.append(result)
    return results


def save_report(config: BenchConfig, table: TableSpec, target: str, mode: str | None,
                report: dict[str, Any], *, patch_id: str | None = None) -> None:
    """Merge the concurrency levels of a fresh serving report into benchmarks.json."""
    document = document_for_write(config)
    slot_ = slot(config, table, target, mode)
    suite = suite_for_write(config, document, slot_)
    for result in report_results(config, document, slot_, report, patch_id=patch_id):
        upsert(document, suite, result)
    save(config, document)


def declare_unavailable(config: BenchConfig, document: dict[str, Any], table: TableSpec,
                        rows: dict[str, str]) -> None:
    """Reference rows that cannot be measured: `{label or '*': reason}`, as unsupported results."""
    config = config.for_table(table)
    slot_ = slot(config, table, "reference", config.speculative.get("mode")
                 if table.kind == "multi" and _multi_modes(parent_of(config, table)[0]) != ["ar"] else None)
    suite = suite_for_write(config, document, slot_)
    for value in row_values(config, table, slot_):
        label = row_label(config, slot_.kind, value)
        reason = rows.get(label, rows.get("*"))
        if reason is None:
            continue
        params = _params(slot_, value)
        declared = {"engine": slot_.engine, "params": params, "status": "unsupported",
                    "reason": reason, "declared": True}
        existing = next((r for r in suite["results"] if same_cell(document, r, declared)), None)
        if existing is not None and existing["status"] in ("measured", "inconclusive"):
            raise SystemExit(f"{table.id} {label}: declared unavailable but already measured")
        # A repeated declaration replaces the earlier one (or an unsupported row) in place.
        upsert(document, suite, declared)


# ----- reading -----------------------------------------------------------------------


def _latest_run(document: dict[str, Any], results: list[dict[str, Any]]) -> tuple[str | None, dict[str, Any] | None]:
    """The most recent run of `results`: latest date, then the run stored last (add_run appends)."""
    order = {run_id: index for index, run_id in enumerate(document["runs"])}
    runs = {r["run"] for r in results if r.get("run") in order}
    if not runs:
        return None, None
    run_id = max(runs, key=lambda k: (document["runs"][k]["date"], order[k]))
    return run_id, document["runs"][run_id]


def _source(run: dict[str, Any]) -> dict[str, Any]:
    if run["engine"] != SUBJECT:
        return copy.deepcopy(run.get("evidence", {}).get("source", {}))
    source: dict[str, Any] = {}
    if "build" in run:
        source["buildMode"] = run["build"]
    if "dirty" in run:
        source["dirty"] = run["dirty"]
    source["revision"] = run["version"]
    return source


def _run_evidence(run: dict[str, Any]) -> dict[str, Any]:
    evidence = copy.deepcopy(run.get("evidence", {}))
    if run["engine"] != SUBJECT:
        evidence.pop("source", None)
    return evidence


def legacy_artifact(config: BenchConfig, table: TableSpec, target: str,
                    mode: str | None = None) -> dict[str, Any] | None:
    """The per-table artifact of one target and mode, rebuilt from benchmarks.json; None when empty."""
    document = load(config)
    if document is None or target not in TARGETS:
        return None
    slot_ = slot(config, table, target, mode)
    results = [r for r in slot_results(document, slot_, platform(config, document)) if not r.get("declared")]
    if not results:
        return None
    run_id, run = _latest_run(document, results)
    axis = row_axis(slot_.kind)
    if slot_.kind == "multi":
        return _legacy_report(document, results, run, axis)
    artifact: dict[str, Any] = _run_evidence(run) if run else {}
    if run:
        host = document["hosts"][run["host"]]
        artifact.update(
            measuredOn=run["date"], notes=list(run.get("notes", [])), source=_source(run),
            fingerprint={"canonical": bench.fingerprint_of(host), "fingerprintId": run["host"],
                         "schemaVersion": host.get("schemaVersion")})
        if "command" in run:
            artifact["server"] = {"command": list(run["command"])}
    rows: dict[str, Any] = {}
    for result in results:
        key = row_key(slot_.kind, result["params"][axis])
        evidence = copy.deepcopy(result.get("evidence", {}))
        if result["status"] == "unsupported":
            rows[key] = {"unavailable": result.get("reason", ""), **evidence}
            continue
        row: dict[str, Any] = {}
        missing = set(evidence.pop("missingFields", []))
        samples = None
        for field, metric, scale in METRICS[slot_.kind]:
            value = result.get("metrics", {}).get(metric)
            if field in missing or value is None:
                continue
            row[field] = _from_base(value["value"], scale)
            if "sd" in value:
                row[f"{field}_sd"] = _from_base(value["sd"], scale)
            samples = value.get("n", samples)
        if samples is not None:
            row["samples"] = samples
        row.update(evidence)
        rows[key] = row
    artifact["rows"] = rows
    return artifact


def _legacy_report(document: dict[str, Any], results: list[dict[str, Any]], run: dict[str, Any] | None,
                   axis: str) -> dict[str, Any]:
    report: dict[str, Any] = _run_evidence(run) if run else {}
    if run:
        report.update(notes=list(run.get("notes", [])), source=_source(run), fingerprintId=run["host"],
                      canonical=bench.fingerprint_of(document["hosts"][run["host"]]))
    cohorts: dict[str, Any] = {}
    values: dict[str, float | None] = {}
    for result in results:
        key = f"c{result['params'][axis]}"
        evidence = copy.deepcopy(result.get("evidence", {}))
        if result["status"] == "unsupported":
            cohorts[key] = {"unavailable": result.get("reason", ""), **evidence}
            continue
        cohorts[key] = evidence
        metric = result.get("metrics", {}).get(MULTI_METRIC)
        values[key] = metric.get("value") if result["status"] == "measured" and metric else None
    report["results"] = cohorts
    report[VALUES_KEY] = values
    return report


# The stored decode rates of a rebuilt report, which render prefers over recomputing them.
VALUES_KEY = "_benchmarkValues"


def strip_values(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {k: v for k, v in report.items() if k != VALUES_KEY}


def declared_unavailable(config: BenchConfig, table: TableSpec) -> set[str] | None:
    """Row labels whose reference cells are declared unmeasurable; None when none are."""
    config = config.for_table(table)
    if table.base.endswith("-speculative"):
        return None
    document = load(config)
    if document is None:
        return None
    if table.workload_tables():
        table = table.workload_tables()[0]  # a parent's declaration is its first workload's
    mode = None
    if table.kind == "multi" and _multi_modes(parent_of(config, table)[0]) != ["ar"]:
        mode = config.speculative.get("mode")
    slot_ = slot(config, table, "reference", mode)
    axis = row_axis(slot_.kind)
    labels = {row_label(config, slot_.kind, r["params"][axis])
              for r in slot_results(document, slot_, platform(config, document))
              if r.get("declared")}
    return labels or None


def slot_summary(config: BenchConfig, table: TableSpec, target: str, mode: str | None = None) -> str | None:
    """`<suite> <engine> <n> results` for `model-bench tables`; None when the slot is empty."""
    try:
        slot_ = slot(config, table, target, mode)
    except SystemExit:  # a target this table has no results for
        return None
    document = load(config)
    results = slot_results(document, slot_, platform(config, document))
    if not results:
        return None
    fixed = ",".join(f"{k}={v}" for k, v in slot_.params)
    return f"{slot_.suite}[{slot_.engine}{',' + fixed if fixed else ''}]:{len(results)}"


def same_json(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)
