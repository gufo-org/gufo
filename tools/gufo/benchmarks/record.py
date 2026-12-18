"""Record a measurement made outside model-bench: one run and its results (`model-bench record`).

Categories without a model-bench runner (embedding, reranker, ASR, TTS, image,
video, music, 3D) measure with their own tools and record the numbers with a
small JSON file (`"schema": "gufo-benchmark-record/1"`):

    {
      "schema": "gufo-benchmark-record/1",
      "engine": "gufo",
      "run": {"date": "2026-12-18", "command": ["gufo", "serve", "tts"], "notes": ["..."]},
      "suites": [{"id": "loading", "title": "Loading time", "fixed": {}, "axes": ["model_variant"],
                  "metrics": ["load_ready_s"]}],
      "results": [{"suite": "loading", "params": {"model_variant": "base"}, "status": "measured",
                   "metrics": {"load_ready_s": {"value": 1.84}}}]
    }

`suites` declares suites the file does not have yet; an existing suite must
match its `fixed`, `axes` and `metrics`. Each result replaces the stored result
of the same engine and params in place (new ones are appended), and runs and
hosts no result references any more are dropped; a result measured on another
platform (the host's `platform`, derived from the fingerprint) is kept beside it. The run's and results'
`evidence` never enters benchmarks.json: `model-bench record` keeps it locally under its --log-dir. The
run's command is stored as `public_command` publishes it. A Gufo run takes its identity from the checkout
(commit, dirty, code patch-id against the base) and the host fingerprint; a
reference run names its `version`. Nothing is written unless the whole
document validates.
"""

from __future__ import annotations

import copy
import datetime as dt
import re
from typing import Any

from .core import SCHEMA, PlatformError, host_entry, prune, public_command, result_platform, validate

RECORD_SCHEMA = "gufo-benchmark-record/1"
RUN_FIELDS = ("date", "version", "build", "command", "notes", "evidence")
SUITE_SHAPE = ("fixed", "axes", "metrics")


class RecordError(ValueError):
    pass


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", text).strip("-") or "run"


def new_document(model_id: str, model: dict[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "model": {"id": model_id, **model}, "hosts": {}, "engines": {}, "runs": {},
            "suites": []}


def apply_record(document: dict[str, Any] | None, record: dict[str, Any], registry: dict[str, Any], *,
                 model_id: str, source: dict[str, Any] | None, fingerprint: dict[str, Any] | None,
                 patch_id: str | None = None, extension: dict[str, str] | None = None,
                 today: str | None = None, check_dir: bool = True) -> tuple[dict[str, Any], str | None]:
    """The document with the record's run and results added, and the new run's id.

    `source` is `{"revision": ..., "dirty": ...}` of the checkout (Gufo runs);
    `fingerprint` is `gufo diagnose --fingerprint --json` output. The run id is
    None when every result is `todo` or `unsupported` (no run is stored then).
    `check_dir` requires `model.id` to equal `model_id` (false for --bench-dir).
    """
    if record.get("schema") != RECORD_SCHEMA:
        raise RecordError(f"record: schema must be {RECORD_SCHEMA!r}")
    if document is None:
        if not isinstance(record.get("model"), dict):
            raise RecordError("record: no benchmarks.json yet; give `model` (name, category, summary, sources)")
        document = new_document(model_id, record["model"])
    document = copy.deepcopy(document)
    for key, engine in (record.get("engines") or {}).items():
        document["engines"].setdefault(key, engine)
    engine = record.get("engine")
    if engine not in document["engines"]:
        raise RecordError(f"record: unknown engine {engine!r}; add it under `engines`")
    subject = document["engines"][engine].get("role") == "subject"

    given = record.get("run") or {}
    unknown = set(given) - set(RUN_FIELDS)
    if unknown:
        raise RecordError(f"record.run: unknown fields {sorted(unknown)}")
    run: dict[str, Any] = {"engine": engine}
    if subject:
        if "version" in given:
            raise RecordError("record.run.version: a Gufo run takes its version from the checkout")
        if not source or not source.get("revision"):
            raise RecordError("record: a Gufo run needs the checkout revision")
        run["version"] = source["revision"]
        run["dirty"] = bool(source.get("dirty"))
        if patch_id:
            run["patch_id"] = patch_id
    elif not given.get("version"):
        raise RecordError("record.run.version: name the reference build or tag")
    run.update({k: given[k] for k in RUN_FIELDS if k in given})
    if isinstance(run.get("command"), list) and all(isinstance(p, str) for p in run["command"]):
        run["command"] = public_command(run["command"])
    run.setdefault("date", today or dt.date.today().isoformat())
    if not fingerprint or not fingerprint.get("fingerprintId") or not fingerprint.get("canonical"):
        raise RecordError("record: the run needs the host fingerprint (`gufo diagnose --fingerprint --json`)")
    host_id = fingerprint["fingerprintId"]
    try:
        canonical = host_entry(fingerprint["canonical"])  # the fingerprint plus its platform
    except PlatformError as error:
        raise RecordError(str(error)) from error
    known = document["hosts"].get(host_id)
    if known is not None and known != canonical:
        raise RecordError(f"host {host_id}: fingerprint differs from the stored one")
    document["hosts"][host_id] = canonical
    run["host"] = host_id
    if extension and subject:
        run["extension"] = dict(extension)
        document["model"].pop("sources", None)

    suites = {suite["id"]: suite for suite in document["suites"]}
    for declared in record.get("suites") or []:
        declared = {k: v for k, v in declared.items() if k != "results"}
        existing = suites.get(declared.get("id"))
        if existing is None:
            suite = {**declared, "results": []}
            document["suites"].append(suite)
            suites[suite["id"]] = suite
        elif any(existing.get(k) != declared.get(k) for k in SUITE_SHAPE):
            raise RecordError(f"record.suites: {declared['id']!r} differs from the stored suite in "
                              f"{', '.join(k for k in SUITE_SHAPE if existing.get(k) != declared.get(k))}")
    results = record.get("results")
    if not isinstance(results, list) or not results:
        raise RecordError("record.results: give at least one result")

    label = _slug(record.get("label") or results[0].get("suite") or "record")
    short = run["version"][:8] if subject else run["version"]
    base = _slug(f"{engine}-{run['date']}-{short}-{label}")
    run_id, counter = base, 1
    while run_id in document["runs"]:
        counter += 1
        run_id = f"{base}-{counter}"
    if any(isinstance(r, dict) and r.get("status") in ("measured", "inconclusive") for r in results):
        document["runs"][run_id] = run
    else:
        run_id = None

    for index, given_result in enumerate(results):
        if not isinstance(given_result, dict):
            raise RecordError(f"record.results[{index}]: must be an object")
        suite = suites.get(given_result.get("suite"))
        if suite is None:
            raise RecordError(f"record.results[{index}]: unknown suite {given_result.get('suite')!r}; declare it")
        result = {"engine": engine, **{k: v for k, v in given_result.items() if k != "suite"}}
        if result.get("status") in ("measured", "inconclusive") or (
                result.get("status") == "unsupported" and run_id is not None):
            result["run"] = run_id  # an unsupported result names the run that found it unmeasurable
        if "evidence" in result and "run" not in result:
            raise RecordError(f"record.results[{index}].evidence: evidence is stored with its run; "
                              "a result without a run carries none")
        stored = suite["results"]
        platform = result_platform(document, result)  # results on another platform stay
        position = next((i for i, r in enumerate(stored)
                         if r.get("engine") == engine and r.get("params") == result.get("params")
                         and result_platform(document, r) == platform), None)
        if position is None:
            stored.append(result)
        else:
            stored[position] = result
    prune(document)

    problems = validate(document, registry, model_dir=model_id if check_dir else None,
                        require_sources=extension is None, in_tree=extension is None and check_dir)
    if problems:
        raise RecordError("benchmarks.json would be invalid:\n  " + "\n  ".join(problems))
    return document, run_id
