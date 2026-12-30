"""Load, validate and write `benchmarks.json`; read the metric registry."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Any

SCHEMA = "gufo-benchmarks/2"
# Earlier majors `validate` still reads, through `upgrade`: an extension may
# publish a /1 file until it migrates (tools/gufo/benchmarks/migrate.py).
LEGACY_SCHEMAS = ("gufo-benchmarks/1",)
METRICS_SCHEMA = "gufo-benchmark-metrics/1"
EVIDENCE_SCHEMA = "gufo-benchmark-evidence/1"
STATUSES = ("measured", "todo", "unsupported", "inconclusive")
ROLES = ("subject", "reference")
BETTER = ("higher", "lower")
PARAMETER_TYPES = ("integer", "number", "string", "boolean")

KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
PATCH_ID_RE = re.compile(r"^[0-9a-f]{40}$")
PACKAGE_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

# Paths a benchmark run does not measure, defined once: the code patch-id
# leaves them out and the PR gate ignores changes to them. Top-level
# directories, then globs that apply at any depth, then directories at any
# depth inside a model directory (src/models/<model>/) that hold no engine
# code: functional-test fixtures, reference oracles and developer tools.
UNMEASURED_DIRS = ("docs", ".github", "tools/ci")
UNMEASURED_GLOBS = ("**/tests/**", "**/*.md")
UNMEASURED_MODEL_DIRS = ("functional", "reference", "tools")
CODE_PATHSPEC = (".", *(f":(exclude){d}" for d in UNMEASURED_DIRS),
                 *(f":(exclude,glob){g}" for g in UNMEASURED_GLOBS),
                 *(f":(exclude,glob)src/models/*/**/{d}/**" for d in UNMEASURED_MODEL_DIRS))
# Every option that user config could change in the hashed diff, pinned.
PATCH_DIFF_OPTIONS = ("--no-color", "--no-ext-diff", "--no-textconv", "-U3", "--inter-hunk-context=0",
                      "--diff-algorithm=myers", "--indent-heuristic", "--src-prefix=a/",
                      "--dst-prefix=b/", "--no-relative", "--no-renames", "--binary")


class ValidationError(ValueError):
    """One or more problems in a benchmarks file; `problems` lists them all."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def registry_path(root: Path | None = None) -> Path:
    return (root or repository_root()) / "schemas" / "benchmark-metrics.json"


def schema_path(root: Path | None = None) -> Path:
    return (root or repository_root()) / "schemas" / "benchmarks.schema.json"


def model_path(root: Path, model: str) -> Path:
    return root / "docs" / "internal" / "models" / model / "benchmarks.json"


def load_registry(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or registry_path()).read_text(encoding="utf-8"))


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dumps(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def dump(path: Path, document: dict[str, Any]) -> None:
    """Write atomically, so an interrupted run never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(dumps(document), encoding="utf-8")
    temporary.replace(path)


# ----- evidence --------------------------------------------------------------------
#
# Raw per-sample `evidence` of a run and of its results (counts, completion
# hashes, cohort reports) is never rendered and never committed: an in-tree
# benchmarks.json carries none, and no model directory holds an
# artifacts/evidence/ directory. `write` keeps it locally, one file per run
# (`gufo-benchmark-evidence/1`), in a directory the caller names (model-bench
# uses `<--log-dir>/evidence/<model>/`); `read` merges it back. Extension
# files may still carry `evidence` inline: the schema keeps it optional.

# The model-directory path the checks reject: evidence stays outside the repository.
IN_TREE_EVIDENCE_DIR = Path("artifacts") / "evidence"


def split_evidence(document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(the document without `evidence`, evidence files by run id).

    An evidence file holds the run's own evidence and, keyed by suite and
    params, the evidence of each result naming the run. Raises ValueError for
    evidence on a result without a run: it has no file to go to.
    """
    document = json.loads(json.dumps(document))
    sides: dict[str, dict[str, Any]] = {}

    def side(run_id: str) -> dict[str, Any]:
        return sides.setdefault(run_id, {"schema": EVIDENCE_SCHEMA, "run": run_id})

    for run_id, run in document.get("runs", {}).items():
        if "evidence" in run:
            side(run_id)["evidence"] = run.pop("evidence")
    for suite in document.get("suites", []):
        for result in suite.get("results", []):
            if "evidence" not in result:
                continue
            if not isinstance(result.get("run"), str):
                raise ValueError(f"suites[{suite.get('id')}]: a result without a run cannot carry evidence "
                                 f"(params {result.get('params')})")
            side(result["run"]).setdefault("results", []).append(
                {"suite": suite.get("id"), "params": result.get("params"), "evidence": result.pop("evidence")})
    return document, sides


def load_evidence(directory: Path | None) -> dict[str, Any]:
    """The evidence files in `directory`, by file stem (the run id they claim); {} when it is absent."""
    if directory is None or not directory.is_dir():
        return {}
    return {item.stem: load(item) for item in sorted(directory.glob("*.json"))}


def validate_evidence(document: dict[str, Any], sides: dict[str, Any]) -> list[str]:
    """Problems of evidence files against the evidence-free `document`."""
    problems: list[str] = []
    runs = document.get("runs") if isinstance(document.get("runs"), dict) else {}
    suites = {s.get("id"): s for s in document.get("suites") or [] if isinstance(s, dict)}
    for stem, side in sides.items():
        where = f"evidence/{stem}.json"
        if not isinstance(side, dict) or side.get("schema") != EVIDENCE_SCHEMA:
            problems.append(f"{where}: schema must be {EVIDENCE_SCHEMA!r}")
            continue
        _check_finite(side, where, problems)
        if side.get("run") != stem:
            problems.append(f"{where}: run {side.get('run')!r} must equal the file name {stem!r}")
        if stem not in runs:
            problems.append(f"{where}: run {stem!r} is not in benchmarks.json")
            continue
        unknown = set(side) - {"schema", "run", "evidence", "results"}
        if unknown:
            problems.append(f"{where}: unknown fields {sorted(unknown)}")
        if "evidence" in side and not isinstance(side["evidence"], dict):
            problems.append(f"{where}.evidence: must be an object")
        entries = side.get("results", [])
        if not isinstance(entries, list):
            problems.append(f"{where}.results: must be a list")
            continue
        seen: set[str] = set()
        for index, entry in enumerate(entries):
            at = f"{where}.results[{index}]"
            if not isinstance(entry, dict) or set(entry) != {"suite", "params", "evidence"} \
                    or not isinstance(entry["evidence"], dict):
                problems.append(f"{at}: needs exactly suite, params and an evidence object")
                continue
            key = json.dumps([entry["suite"], entry["params"]], sort_keys=True, default=str)
            if key in seen:
                problems.append(f"{at}: duplicate suite and params")
            seen.add(key)
            suite = suites.get(entry["suite"]) if isinstance(entry["suite"], str) else None
            if not any(isinstance(r, dict) and r.get("run") == stem and r.get("params") == entry["params"]
                       for r in (suite or {}).get("results") or []):
                problems.append(f"{at}: no result of {entry['suite']!r} with params {entry['params']} "
                                f"names run {stem!r}")
    return problems


def inline_evidence(document: dict[str, Any]) -> list[str]:
    """`evidence` kept inside a results file, which an in-tree file must not carry."""
    where = [f"runs.{key}" for key, run in (document.get("runs") or {}).items()
             if isinstance(run, dict) and "evidence" in run]
    where += [f"suites[{suite.get('id')}].results[{index}]" for suite in document.get("suites") or []
              if isinstance(suite, dict) and isinstance(suite.get("results"), list)
              for index, result in enumerate(suite["results"]) if isinstance(result, dict) and "evidence" in result]
    return [f"{w}.evidence: raw evidence stays out of the repository (`model-bench` keeps it "
            "under its --log-dir)" for w in where]


def in_tree_evidence(path: Path) -> list[str]:
    """An evidence directory beside the in-tree results file `path`, which the repository must not hold."""
    directory = path.parent / IN_TREE_EVIDENCE_DIR
    if not directory.exists():
        return []
    return [f"{IN_TREE_EVIDENCE_DIR.as_posix()}/: raw evidence stays out of the repository; delete it "
            "(`model-bench` keeps evidence under its --log-dir)"]


def _result_keys(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The results naming a run, by (run, suite, params)."""
    return {_entry_key(result["run"], suite.get("id"), result.get("params")): result
            for suite in document.get("suites") or [] if isinstance(suite, dict)
            for result in suite.get("results") or [] if isinstance(result, dict) and "run" in result}


def _entry_key(run_id: str, suite: Any, params: Any) -> str:
    return json.dumps([run_id, suite, params], sort_keys=True, default=str)


def _held_entries(side: dict[str, Any], held: dict[str, Any], keep: bool) -> list[Any]:
    """The result entries of an evidence file whose result the document holds (`keep` False: does not)."""
    entries = side.get("results") if isinstance(side.get("results"), list) else []
    return [entry for entry in entries if isinstance(entry, dict) and {"suite", "params"} <= set(entry)
            and (_entry_key(side.get("run"), entry["suite"], entry["params"]) in held) == keep]


def merge_evidence(document: dict[str, Any], sides: dict[str, Any]) -> dict[str, Any]:
    """The document with the evidence of each matching file back on its run and results.

    A file whose run the document does not have (a local file left by an
    older run) is skipped, and so is each entry whose result the document
    does not hold, for example one another branch re-measured; the rest of
    the run's evidence still merges.
    """
    document = json.loads(json.dumps(document))
    results = _result_keys(document)
    for run_id, side in sides.items():
        if isinstance(side, dict):
            side = {**side, "results": _held_entries(side, results, keep=True)}
        if validate_evidence(document, {run_id: side}):
            continue
        if "evidence" in side:
            document["runs"][run_id]["evidence"] = side["evidence"]
        for entry in side["results"]:
            results[_entry_key(run_id, entry["suite"], entry["params"])]["evidence"] = entry["evidence"]
    return document


def read(path: Path, evidence_dir: Path | None = None) -> dict[str, Any]:
    """A results file with the evidence `write` kept in `evidence_dir` back in place."""
    return merge_evidence(load(path), load_evidence(evidence_dir))


def write(path: Path, document: dict[str, Any], evidence_dir: Path | None = None) -> None:
    """Write the results file without evidence, and one evidence file per run into `evidence_dir`.

    Without `evidence_dir` the evidence is dropped. For each run the document
    has, the document decides the run's evidence and that of every result it
    holds; entries of results it does not hold (another branch's) stay in the
    file while its run evidence matches. A run left without any evidence
    loses its file, so a stale file of a reused run id is not merged back.
    Files of other runs stay.
    """
    stripped, sides = split_evidence(document)
    if evidence_dir is not None:
        held = _result_keys(stripped)
        for run_id in dict.fromkeys([*stripped.get("runs", {}), *sides]):
            target = evidence_dir / f"{run_id}.json"
            side = sides.get(run_id, {"schema": EVIDENCE_SCHEMA, "run": run_id})
            try:
                old = load(target) if target.exists() else None
            except ValueError:
                old = None
            if isinstance(old, dict) and old.get("evidence") == side.get("evidence"):
                kept = _held_entries(old, held, keep=False)
                if kept:
                    side = {**side, "results": [*side.get("results", []), *kept]}
            if set(side) <= {"schema", "run"}:
                if target.exists():
                    target.unlink()
            elif not target.exists() or target.read_text(encoding="utf-8") != dumps(side):
                dump(target, side)
    dump(path, stripped)


class PatchIdError(RuntimeError):
    """Git could not compute the code patch-id (no repository, unknown base, ...)."""


def is_measured(path: str) -> bool:
    """Whether a change to the repository path `path` can change a measurement."""
    parts = path.split("/")
    return not (any(path == d or path.startswith(d + "/") for d in UNMEASURED_DIRS)
                or "tests" in parts[:-1] or path.endswith(".md")
                or (parts[:2] == ["src", "models"] and any(d in parts[3:-1] for d in UNMEASURED_MODEL_DIRS)))


def _git(root: Path, *args: str, env: dict[str, str] | None = None, stdin: bytes | None = None) -> bytes:
    clean = {k: v for k, v in (env or os.environ).items() if k not in ("GIT_DIFF_OPTS", "GIT_EXTERNAL_DIFF")}
    pinned = ("-c", "core.quotePath=false", "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false")
    return subprocess.run(["git", "-C", str(root), *pinned, *args], input=stdin,
                          env=clean, check=True, capture_output=True).stdout


def _worktree_tree(root: Path) -> str:
    """The tree of the working copy's measured paths, untracked unignored files included.

    Staged in a scratch copy of the index, so the real index and refs stay as
    they are; jj working copies (whose new files Git does not track) and
    uncommitted edits hash the same as the commit that later holds them.
    """
    index = Path(_git(root, "rev-parse", "--path-format=absolute", "--git-path", "index").decode().strip())
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(scratch)}
        if index.exists():
            shutil.copyfile(index, scratch)
        else:
            _git(root, "read-tree", "--empty", env=env)
        _git(root, "add", "-A", "--", *CODE_PATHSPEC, env=env)
        return _git(root, "write-tree", env=env).decode().strip()


def code_patch_id(root: Path, head: str | None = None, base: str = "origin/main") -> str | None:
    """The rebase-stable identity of the measured code, or None when it equals the merge base.

    Raises PatchIdError when git fails.

    The diff runs from merge-base(base, head) to `head`, or to the working copy
    when `head` is None (what model-bench measures), over CODE_PATHSPEC with
    PATCH_DIFF_OPTIONS, and `git patch-id --stable` hashes it. The same content
    gives the same id in both modes and under any user Git config. Main changing
    lines within 3 lines of the change's hunks changes the id.
    """
    try:
        merge_base = _git(root, "merge-base", base, head or "HEAD").decode().strip()
        target = head if head is not None else _worktree_tree(root)
        diff = _git(root, "diff", *PATCH_DIFF_OPTIONS, merge_base, target, "--", *CODE_PATHSPEC)
        if not diff:
            return None
        patch = _git(root, "patch-id", "--stable", stdin=diff)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None)
        detail = detail.decode("utf-8", "replace").strip() if detail else str(error)
        raise PatchIdError(f"cannot compute the code patch-id against {base}: {detail}") from error
    fields = patch.decode("ascii", "strict").split()
    return fields[0] if fields else None


# ----- runs ------------------------------------------------------------------------

# Options whose values name a host's address or secret: never published.
PRIVATE_OPTIONS = frozenset({"--tp-bind", "--tp-peer", "--tp-token-file"})


def _basename(value: str) -> str:
    """The name of a file path of either system; any other value unchanged."""
    return PureWindowsPath(value).name if "/" in value or "\\" in value else value


def public_command(command: list[str]) -> list[str]:
    """A run's command as published: file paths reduced to their basenames, private values hidden."""
    public: list[str] = []
    for index, part in enumerate(command):
        option = part.split("=", 1)[0]
        if index > 0 and command[index - 1] in PRIVATE_OPTIONS:
            public.append("<private>")
        elif option in PRIVATE_OPTIONS and option != part:
            public.append(f"{option}=<private>")
        elif "=" in part and part.startswith("-"):
            value = part.split("=", 1)[1]
            public.append(f"{option}={_basename(value)}")
        else:
            public.append(_basename(part))
    return public


# ----- platforms ---------------------------------------------------------------
#
# A platform is a hardware product line (APU family) whose numbers are compared
# only with each other: a Gorgon Halo is a gfx1151 like a Strix Halo, but faster.
# Every in-tree host names its `platform`; model-bench and `record` derive it
# from the host fingerprint with these rules (the first match wins). New
# hardware fails until a rule names it.

DEFAULT_PLATFORM = "Strix Halo"
PLATFORM_RULES: tuple[tuple[str, str, str], ...] = (
    ("cpuModel", r"\bRyzen AI Max\+? (?:PRO )?3\d\d\b", "Strix Halo"),
    ("cpuModel", r"\bRyzen AI Max\+? (?:PRO )?4\d\d\b", "Gorgon Halo"),
    ("cpuModel", r"\bRyzen AI 9 (?:HX )?[34][67]\d\b", "Strix Point"),
    ("gpuName", r"\bRadeon 80[56]0S\b", "Strix Halo"),
    ("gpuName", r"\bRadeon 8065S\b", "Gorgon Halo"),
    ("gpuName", r"\bRadeon 8[89]0M\b", "Strix Point"),
    ("gpuArchitecture", r"^gfx1150$", "Strix Point"),
    ("gpuArchitecture", r"^gfx1103$", "Phoenix/Hawk Point"),
)
PLATFORMS = tuple(dict.fromkeys(platform for _, _, platform in PLATFORM_RULES))


class PlatformError(ValueError):
    """A host fingerprint no PLATFORM_RULES entry recognizes."""


def platform_for(host: dict[str, Any]) -> str:
    """The platform of a host fingerprint (`canonical`); raises PlatformError for unknown hardware."""
    for field, pattern, platform in PLATFORM_RULES:
        value = host.get(field) if isinstance(host, dict) else None
        if isinstance(value, str) and re.search(pattern, value, re.IGNORECASE):
            return platform
    described = ", ".join(f"{f} {host.get(f)!r}" for f in ("cpuModel", "gpuName", "gpuArchitecture")
                          if isinstance(host, dict) and host.get(f))
    raise PlatformError(f"unknown benchmark platform for host ({described or 'no CPU or GPU name'}); "
                        f"add a rule to PLATFORM_RULES in tools/gufo/benchmarks/core.py")


def host_entry(canonical: dict[str, Any]) -> dict[str, Any]:
    """A host as benchmarks.json stores it: the fingerprint plus its derived `platform`."""
    return {**canonical, "platform": platform_for(canonical)}


def fingerprint_of(host: dict[str, Any]) -> dict[str, Any]:
    """The fingerprint a stored host came from (without `platform`)."""
    return {k: v for k, v in host.items() if k != "platform"}


def platform_slug(platform: str) -> str:
    """A platform as a marker suffix: `Strix Halo` -> `strix-halo` (`<!-- bench:<suite>@strix-halo -->`)."""
    return re.sub(r"[^a-z0-9]+", "-", platform.lower()).strip("-")


def default_platform(document: dict[str, Any]) -> str:
    model = document.get("model") if isinstance(document, dict) else None
    value = model.get("platform") if isinstance(model, dict) else None
    return value if isinstance(value, str) and value else DEFAULT_PLATFORM


def host_platform(host: Any) -> str | None:
    """A stored host's platform: its field, else derived; None when neither is known."""
    if not isinstance(host, dict):
        return None
    if isinstance(host.get("platform"), str) and host["platform"]:
        return host["platform"]
    try:
        return platform_for(host)
    except PlatformError:
        return None


def result_platform(document: dict[str, Any], result: dict[str, Any]) -> str:
    """The platform a result was measured on; the model's default for results without a run."""
    runs = document.get("runs") if isinstance(document.get("runs"), dict) else {}
    hosts = document.get("hosts") if isinstance(document.get("hosts"), dict) else {}
    run = runs.get(result.get("run")) if isinstance(result.get("run"), str) else None
    host = hosts.get(run.get("host")) if isinstance(run, dict) and isinstance(run.get("host"), str) else None
    return host_platform(host) or default_platform(document)


def table_platform(document: dict[str, Any], result: dict[str, Any]) -> str:
    """The platform whose tables show a result: its own, except that references measured on
    `model.reference_platform` stand beside the default platform's results."""
    platform = result_platform(document, result)
    model = document.get("model") if isinstance(document.get("model"), dict) else {}
    engines = document.get("engines") if isinstance(document.get("engines"), dict) else {}
    engine = engines.get(result.get("engine")) if isinstance(result.get("engine"), str) else None
    if isinstance(engine, dict) and engine.get("role") == "reference" and platform == model.get("reference_platform"):
        return default_platform(document)
    return platform


MEMORY_METRICS = ("peak_device_memory_bytes", "peak_resident_bytes")


def peak_memory_range(document: dict[str, Any], variant: str | None = None) -> tuple[float, float] | None:
    """The subject's measured peak memory (bytes) on the model's default platform, lowest and highest
    over the memory suite's workloads: the suite of `variant`, else of the default variant, else `memory`.
    None when nothing is measured."""
    model = document.get("model") or {}
    variants = list((model.get("variants") or {}).keys())
    wanted = variant or model.get("default_variant") or (variants[0] if variants else None)
    suites = [s for s in document.get("suites", []) if isinstance(s, dict) and str(s.get("id", "")).startswith("memory")]
    chosen = [s for s in suites if s.get("variant") == wanted] or [s for s in suites if s.get("id") == "memory"]
    engines = document.get("engines") or {}
    subject = next((e for e, info in engines.items() if isinstance(info, dict) and info.get("role") == "subject"), "gufo")
    platform = default_platform(document)
    values = [
        metric["value"]
        for suite in chosen for result in suite.get("results", [])
        if result.get("engine") == subject and result.get("status") == "measured"
        and result_platform(document, result) == platform
        for name, metric in (result.get("metrics") or {}).items()
        if name in MEMORY_METRICS and isinstance(metric, dict) and isinstance(metric.get("value"), (int, float))
    ]
    return (min(values), max(values)) if values else None


def platform_results(document: dict[str, Any], suite: dict[str, Any], platform: str) -> list[dict[str, Any]]:
    return [r for r in suite.get("results", []) if isinstance(r, dict)
            and table_platform(document, r) == platform]


def suite_platforms(document: dict[str, Any], suite: dict[str, Any]) -> list[str]:
    """Platforms a suite has results on, the default first."""
    found = {table_platform(document, r) for r in suite.get("results", []) if isinstance(r, dict)}
    default = default_platform(document)
    return [default] * (default in found) + sorted(found - {default})


# ----- registry ----------------------------------------------------------------

# Units a metric can be shown in instead of its registry (base) unit: (dimension, size in the base unit).
# The registry's `display_unit` and a suite's `display.units` name one of these.
UNIT_SCALES: dict[str, tuple[str, float]] = {
    "s": ("time", 1.0), "ms": ("time", 1e-3), "us": ("time", 1e-6),
    "B": ("bytes", 1.0), "KiB": ("bytes", 2.0 ** 10), "MiB": ("bytes", 2.0 ** 20), "GiB": ("bytes", 2.0 ** 30),
    "tok/s": ("token rate", 1.0), "ktok/s": ("token rate", 1e3),
}


def unit_factor(source: str, target: str) -> float | None:
    """Multiplier from `source` to `target` units, or None when they do not convert."""
    if source == target:
        return 1.0
    a = UNIT_SCALES.get(source) if isinstance(source, str) else None
    b = UNIT_SCALES.get(target) if isinstance(target, str) else None
    if a is None or b is None or a[0] != b[0]:
        return None
    return a[1] / b[1]


def display_unit(spec: dict[str, Any]) -> str:
    """The unit a metric is shown in: its `display_unit`, else its unit."""
    return spec.get("display_unit", spec["unit"])



def validate_registry(registry: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(registry, dict) or registry.get("schema") != METRICS_SCHEMA:
        return [f"registry: schema must be {METRICS_SCHEMA!r}"]
    for section in ("metrics", "parameters", "profiles"):
        if not isinstance(registry.get(section), dict) or not registry[section]:
            problems.append(f"registry: {section} must be a non-empty object")
    if problems:
        return problems
    for key, metric in registry["metrics"].items():
        where = f"registry metrics.{key}"
        if not KEY_RE.fullmatch(key) or not isinstance(metric, dict):
            problems.append(f"{where}: invalid id or entry")
            continue
        for field in ("label", "unit"):
            if not _text(metric.get(field)):
                problems.append(f"{where}: {field} must be a non-empty string")
        if metric.get("better") not in BETTER:
            problems.append(f"{where}: better must be one of {', '.join(BETTER)}")
        if "display_unit" in metric and (not _in(metric["display_unit"], UNIT_SCALES)
                                         or unit_factor(metric.get("unit"), metric["display_unit"]) is None):
            problems.append(f"{where}: display_unit must be a unit {metric.get('unit')!r} converts to "
                            f"({', '.join(UNIT_SCALES)})")
    for key, parameter in registry["parameters"].items():
        where = f"registry parameters.{key}"
        if not KEY_RE.fullmatch(key) or not isinstance(parameter, dict):
            problems.append(f"{where}: invalid id or entry")
            continue
        if not _text(parameter.get("label")):
            problems.append(f"{where}: label must be a non-empty string")
        if parameter.get("type") not in PARAMETER_TYPES:
            problems.append(f"{where}: type must be one of {', '.join(PARAMETER_TYPES)}")
        if "digits" in parameter and (not _count(parameter["digits"])
                                      or parameter.get("type") not in ("integer", "number")):
            problems.append(f"{where}: digits must be a non-negative integer, on a numeric parameter")
        if "values" in parameter and (not isinstance(parameter["values"], list) or not parameter["values"]
                                      or not all(_typed(v, parameter.get("type", "")) for v in parameter["values"])):
            problems.append(f"{where}: values must be a non-empty list of the parameter's type")
    classes = registry.get("classes", {})
    if not isinstance(classes, dict):
        problems.append("registry: classes must be an object")
        classes = {}
    for key, cls in classes.items():
        if not KEY_RE.fullmatch(key) or not isinstance(cls, dict) or not all(
                _text(cls.get(field)) for field in ("label", "description")):
            problems.append(f"registry classes.{key}: needs a key id, a label and a description")
    for key, profile in registry["profiles"].items():
        where = f"registry profiles.{key}"
        if not isinstance(profile, dict):
            problems.append(f"{where}: must be an object")
            continue
        for field in ("label", "description"):
            if not _text(profile.get(field)):
                problems.append(f"{where}: {field} must be a non-empty string")
        required = profile.get("required")
        if not isinstance(required, list) or not all(_text(r) for r in required):
            problems.append(f"{where}: required must be a list of suite ids")
        suites = profile.get("suites") or {}
        for suite_id, hint in suites.items():
            problems.extend(_validate_profile_suite(hint, f"{where}.suites.{suite_id}", registry))
        drafter = profile.get("drafter", [])
        if not isinstance(drafter, list) or not all(_in(d, suites) for d in drafter):
            problems.append(f"{where}.drafter: must list suites of the profile")
        shown = []
        for index, item in enumerate(profile.get("highlights", [])):
            shown.append((f"{where}.highlights[{index}]", item))
            if isinstance(item, dict) and "drafted" in item:
                at = f"{where}.highlights[{index}].drafted"
                if not isinstance(item["drafted"], dict) or not _in(item["drafted"].get("suite"), drafter):
                    problems.append(f"{at}: needs a drafter suite of the profile")
                else:
                    shown.append((at, {**item, **item["drafted"]}))
        for at, item in shown:
            hint = suites.get(item.get("suite")) if isinstance(item, dict) and _in(item.get("suite"), suites) else None
            if hint is None or not _text(item.get("label")):
                problems.append(f"{at}: needs a label and a suite of the profile")
            elif item.get("metric") not in hint.get("metrics", []):
                problems.append(f"{at}.metric: {item.get('metric')!r} is not a metric of {item['suite']!r}")
            elif "over" in item and item["over"] not in hint.get("axes", []):
                problems.append(f"{at}.over: {item['over']!r} is not an axis of {item['suite']!r}")
    return problems


def _validate_profile_suite(hint: Any, where: str, registry: dict[str, Any]) -> list[str]:
    if not isinstance(hint, dict):
        return [f"{where}: must be an object"]
    problems = []
    parameters = registry["parameters"]
    axes = hint.get("axes", [])
    for axis in axes:
        if axis not in parameters:
            problems.append(f"{where}: unknown parameter {axis!r}")
    for metric in hint.get("metrics", []):
        if metric not in registry["metrics"]:
            problems.append(f"{where}: unknown metric {metric!r}")
    for key, value in (hint.get("fixed") or {}).items():
        if key not in parameters or not _typed(value, parameters[key]["type"]):
            problems.append(f"{where}.fixed.{key}: unknown parameter or wrong type")
    cells = [*(hint.get("grid") or {})] + [k for p in hint.get("points") or [] for k in p]
    for key in cells:
        if key not in axes:
            problems.append(f"{where}: grid axis {key!r} is not one of its axes")
    fit = hint.get("context_fit")
    if fit is not None and (not isinstance(fit, dict) or fit.get("axis") not in axes or not _count(fit.get("align"))):
        problems.append(f"{where}.context_fit: needs one of its axes and a non-negative align")
    return problems


# ----- benchmarks.json -----------------------------------------------------------


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _in(value: Any, mapping: Any) -> bool:
    """`value` is a key of `mapping`; False for values that cannot be keys (lists, objects)."""
    return isinstance(value, str) and value in mapping


def _scalar(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, str):
        return True
    return isinstance(value, (int, float)) and math.isfinite(value)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _date(value: Any) -> bool:
    if not isinstance(value, str) or not DATE_RE.fullmatch(value):
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _typed(value: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return _number(value)
    if kind == "string":
        return isinstance(value, str)
    return isinstance(value, bool)


def _check_finite(value: Any, where: str, problems: list[str]) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{where}: non-finite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{where}.{key}", problems)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{where}[{index}]", problems)


def _keyed(section: Any, name: str, problems: list[str]) -> dict[str, Any]:
    if not isinstance(section, dict):
        problems.append(f"{name}: must be an object")
        return {}
    for key, value in section.items():
        if not KEY_RE.fullmatch(key):
            problems.append(f"{name}: invalid key {key!r}")
        if not isinstance(value, dict):
            problems.append(f"{name}.{key}: must be an object")
    return {k: v for k, v in section.items() if isinstance(v, dict)}


def required_suites(document: dict[str, Any], registry: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Suites satisfying each of the profile's required ids.

    A required id `R` is met by the suite `R`, or by per-variant suites
    `R-<variant>` whose `variant` is that variant; retired suites meet none.
    The profile's `drafter` suites are required when `model.drafter` is set.
    """
    return {required: matching_suites(document, required) for required in required_ids(document, registry)}


def todo_required_suites(document: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    """Required suites that exist but hold no measured result yet."""
    return [suite["id"] for suites in required_suites(document, registry).values() for suite in suites
            if not any(isinstance(r, dict) and r.get("status") == "measured"
                       for r in (suite.get("results") if isinstance(suite.get("results"), list) else []))]


def validate(document: Any, registry: dict[str, Any], *, model_dir: str | None = None,
             require_sources: bool = True, in_tree: bool = False) -> list[str]:
    """Every problem in a benchmarks document; empty when valid.

    `model_dir` is the docs/internal/models directory name the file sits in;
    `require_sources` is false for files an extension publishes. `in_tree`
    (the repository check) also rejects an empty `model.sources`, a summary
    still starting with the "TODO" placeholder a new file gets, a file of the
    previous major (which other readers upgrade, see `upgrade`) and, in a
    category whose depths fit the context, a missing `model.max_context`.
    """
    problems: list[str] = []
    if not isinstance(document, dict):
        return ["benchmarks: must be an object"]
    legacy = document.get("schema") in LEGACY_SCHEMAS
    if legacy:
        if in_tree:
            return [f"schema: {document['schema']!r} is the previous major; upgrade the file to {SCHEMA!r} "
                    "with `python3 tools/gufo/benchmarks/migrate.py`"]
        document = upgrade(document)  # readers accept the previous major
    if document.get("schema") != SCHEMA:
        problems.append(f"schema: must be {SCHEMA!r}")
    for field in ("model", "hosts", "engines", "runs", "suites"):
        if field not in document:
            problems.append(f"{field}: required")
    if problems:
        return problems
    _check_finite(document, "benchmarks", problems)
    metrics_registry = registry["metrics"]
    parameters = registry["parameters"]

    model = document["model"]
    if not isinstance(model, dict):
        return problems + ["model: must be an object"]
    for field in ("name", "summary"):
        if not _text(model.get(field)):
            problems.append(f"model.{field}: required non-empty string")
    if in_tree and _text(model.get("summary")) and model["summary"].lstrip().upper().startswith("TODO"):
        problems.append("model.summary: still the TODO placeholder; describe the model and the measured build")
    for field in ("short", "format"):
        if field in model and not _text(model[field]):
            problems.append(f"model.{field}: must be a non-empty string")
    if "notes" in model and (not isinstance(model["notes"], list)
                             or not all(isinstance(n, str) for n in model["notes"])):
        problems.append("model.notes: must be a list of Markdown strings")
    if "platform" in model and not _text(model["platform"]):
        problems.append("model.platform: must be a non-empty platform name")
    if "reference_platform" in model and model["reference_platform"] not in PLATFORMS:
        problems.append(f"model.reference_platform: must be one of {', '.join(PLATFORMS)}")
    if "highlights" in model:
        problems.append("model.highlights: removed in gufo-benchmarks/2; highlights derive from the category "
                        "profile (`highlights` in benchmark-metrics.json)")
    if "max_context" in model and not (isinstance(model["max_context"], int)
                                       and not isinstance(model["max_context"], bool) and model["max_context"] > 0):
        problems.append("model.max_context: must be a positive integer (tokens)")
    if "drafter" in model and not (isinstance(model["drafter"], str) and KEY_RE.fullmatch(model["drafter"])):
        problems.append("model.drafter: must be a drafter id, such as dflash2")
    fits = any(isinstance(h, dict) and h.get("context_fit") for h in (profile(document, registry).get("suites")
                                                                      or {}).values())
    # A /1 file (an extension's, read through `upgrade`) predates the field; every /2 file names it.
    if fits and "max_context" not in model and not legacy:
        problems.append("model.max_context: required for this category (the model's native context, tokens)")
    if not isinstance(model.get("id"), str) or not MODEL_ID_RE.fullmatch(model["id"]):
        problems.append("model.id: required, lower-case letters, digits, '.', '_' and '-'")
    elif model_dir is not None and model["id"] != model_dir:
        problems.append(f"model.id: {model['id']!r} must equal its directory {model_dir!r}")
    if not _in(model.get("category"), registry["profiles"]):
        problems.append(f"model.category: unknown profile {model.get('category')!r}")
    if "class" in model and not _in(model["class"], registry.get("classes", {})):
        problems.append(f"model.class: unknown class {model['class']!r}")
    if "max_nodes" in model and not (_count(model["max_nodes"]) and model["max_nodes"] >= 1):
        problems.append("model.max_nodes: must be a positive integer (machines)")
    if "package" in model:
        # A Loom package (docs/internal/loom/<package>/): its Hugging Face repository and the revision measured.
        package = model["package"]
        if (not isinstance(package, dict) or set(package) != {"repo", "revision"}
                or not (isinstance(package["repo"], str) and PACKAGE_REPO_RE.fullmatch(package["repo"]))
                or not (isinstance(package["revision"], str) and PATCH_ID_RE.fullmatch(package["revision"]))):
            problems.append("model.package: must be {\"repo\": \"<owner>/<name>\", \"revision\": "
                            "\"<40-hex commit>\"}, the Hugging Face package measured")
    sources = model.get("sources")
    if sources is None:
        if require_sources:
            problems.append("model.sources: required for models in this repository")
    elif (not isinstance(sources, list) or not all(_text(s) for s in sources)
          or len(set(sources)) != len(sources)):
        problems.append("model.sources: must be a list of unique path globs")
    elif in_tree and not sources:
        problems.append("model.sources: list the path globs of the code the model runs on")
    variants = _keyed(model.get("variants", {}), "model.variants", problems)
    for key, variant in variants.items():
        if not _text(variant.get("label")):
            problems.append(f"model.variants.{key}.label: required non-empty string")
        if "description" in variant and not isinstance(variant["description"], str):
            problems.append(f"model.variants.{key}.description: must be a string")
    if "default_variant" in model and not _in(model["default_variant"], variants):
        problems.append(f"model.default_variant: {model['default_variant']!r} is not one of model.variants")

    hosts = _keyed(document["hosts"], "hosts", problems)
    for key, host in hosts.items():
        if not _text(host.get("gpuArchitecture")):
            problems.append(f"hosts.{key}.gpuArchitecture: required non-empty string")
        if "memoryTotalBytes" in host and (not isinstance(host["memoryTotalBytes"], int)
                                           or isinstance(host["memoryTotalBytes"], bool)
                                           or host["memoryTotalBytes"] < 0):
            problems.append(f"hosts.{key}.memoryTotalBytes: must be a non-negative integer")
        for field in ("gpuName", "cpuModel", "kernelRelease", "rocmVersion", "osName"):
            if field in host and not isinstance(host[field], str):
                problems.append(f"hosts.{key}.{field}: must be a string")
        if "platform" in host:
            if not _text(host["platform"]):
                problems.append(f"hosts.{key}.platform: must be a non-empty platform name")
            else:
                try:
                    derived = platform_for(host)
                except PlatformError:
                    derived = None
                if derived is not None and derived != host["platform"]:
                    problems.append(f"hosts.{key}.platform: {host['platform']!r}, but the fingerprint is {derived!r}")
        elif in_tree:
            problems.append(f"hosts.{key}.platform: required (Strix Halo, Gorgon Halo, Strix Point, ...)")

    engines = _keyed(document["engines"], "engines", problems)
    if not engines:
        problems.append("engines: at least one engine")
    for key, engine in engines.items():
        if not _text(engine.get("name")):
            problems.append(f"engines.{key}.name: required non-empty string")
        if engine.get("role") not in ROLES:
            problems.append(f"engines.{key}.role: must be one of {', '.join(ROLES)}")
        if "homepage" in engine and not (isinstance(engine["homepage"], str)
                                         and engine["homepage"].startswith("https://")):
            problems.append(f"engines.{key}.homepage: must be an https URL")

    runs = _keyed(document["runs"], "runs", problems)
    for key, run in runs.items():
        where = f"runs.{key}"
        if not _in(run.get("engine"), engines):
            problems.append(f"{where}.engine: unknown engine {run.get('engine')!r}")
        if not _text(run.get("version")):
            problems.append(f"{where}.version: required non-empty string")
        if not _date(run.get("date")):
            problems.append(f"{where}.date: required ISO date YYYY-MM-DD")
        if not _in(run.get("host"), hosts):
            problems.append(f"{where}.host: unknown host {run.get('host')!r}")
        if "dirty" in run and not isinstance(run["dirty"], bool):
            problems.append(f"{where}.dirty: must be a boolean")
        if "patch_id" in run and not (isinstance(run["patch_id"], str) and PATCH_ID_RE.fullmatch(run["patch_id"])):
            problems.append(f"{where}.patch_id: must be a 40-digit lower-case hex string")
        if "build" in run and not _text(run["build"]):
            problems.append(f"{where}.build: must be a non-empty string")
        for field in ("command", "notes"):
            if field in run and (not isinstance(run[field], list)
                                 or not all(isinstance(p, str) for p in run[field])):
                problems.append(f"{where}.{field}: must be a list of strings")
        if "extension" in run:
            extension = run["extension"]
            if not isinstance(extension, dict) or not all(_text(extension.get(f))
                                                          for f in ("name", "version", "revision")):
                problems.append(f"{where}.extension: needs name, version and revision")
        if "evidence" in run and not isinstance(run["evidence"], dict):
            problems.append(f"{where}.evidence: must be an object")

    suites = document["suites"]
    if not isinstance(suites, list):
        return problems + ["suites: must be a list"]
    seen_suites: set[str] = set()
    for index, suite in enumerate(suites):
        if not isinstance(suite, dict):
            problems.append(f"suites[{index}]: must be an object")
            continue
        suite_id = suite.get("id")
        where = f"suites[{suite_id if isinstance(suite_id, str) else index}]"
        if not isinstance(suite_id, str) or not KEY_RE.fullmatch(suite_id):
            problems.append(f"{where}.id: required key")
        elif suite_id in seen_suites:
            problems.append(f"{where}: duplicate suite id")
        else:
            seen_suites.add(suite_id)
        problems.extend(_validate_suite(suite, where, metrics_registry, parameters, engines, runs, variants,
                                        lambda r: table_platform(document, r)))

    referenced = {r.get("run") for s in suites if isinstance(s, dict) and isinstance(s.get("results"), list)
                  for r in s["results"] if isinstance(r, dict) and isinstance(r.get("run"), str)}
    for key in runs:
        if key not in referenced:
            problems.append(f"runs.{key}: no result references it")
    used_hosts = {run.get("host") for run in runs.values() if isinstance(run.get("host"), str)}
    for key in hosts:
        if key not in used_hosts:
            problems.append(f"hosts.{key}: no run references it")
    problems.extend(_validate_drafter_family(document))
    if _in(model.get("category"), registry["profiles"]):
        drafter_suites = profile(document, registry).get("drafter", [])
        for required, matches in required_suites(document, registry).items():
            if not matches and required in drafter_suites:
                problems.append(f"suites: the model serves drafter {model['drafter']!r} (model.drafter), so "
                                f"profile {model['category']!r} requires suite {required!r} (TODO results "
                                "until measured)")
            elif not matches:
                problems.append(f"suites: profile {model['category']!r} requires suite {required!r}")
    return problems


def _validate_suite(suite: dict[str, Any], where: str, metrics_registry: dict[str, Any],
                    parameters: dict[str, Any], engines: dict[str, Any], runs: dict[str, Any],
                    variants: dict[str, Any], platform_of: Any = lambda r: DEFAULT_PLATFORM) -> list[str]:
    problems: list[str] = []
    if not _text(suite.get("title")):
        problems.append(f"{where}.title: required non-empty string")
    if "description" in suite and not isinstance(suite["description"], str):
        problems.append(f"{where}.description: must be a string")
    if "variant" in suite and not _in(suite["variant"], variants):
        problems.append(f"{where}.variant: unknown variant {suite['variant']!r}")
    if "compare" in suite and not _in(suite["compare"], engines):
        problems.append(f"{where}.compare: unknown engine {suite['compare']!r}")
    if "retired" in suite and not (isinstance(suite["retired"], dict) and _text(suite["retired"].get("reason"))):
        problems.append(f"{where}.retired: needs a reason")
    fixed = suite.get("fixed")
    if not isinstance(fixed, dict):
        problems.append(f"{where}.fixed: required object")
        fixed = {}
    for key, value in fixed.items():
        if key not in parameters:
            problems.append(f"{where}.fixed.{key}: unknown parameter")
        elif not _scalar(value) or not _typed(value, parameters[key]["type"]):
            problems.append(f"{where}.fixed.{key}: must be a {parameters[key]['type']}")
        elif "values" in parameters[key] and value not in parameters[key]["values"]:
            problems.append(f"{where}.fixed.{key}: {value!r} is not one of {', '.join(parameters[key]['values'])}")
    problems.extend(_validate_drafter(suite, where, fixed))
    axes = suite.get("axes")
    if not isinstance(axes, list) or not all(isinstance(a, str) for a in axes) or len(set(axes)) != len(axes):
        problems.append(f"{where}.axes: required list of unique parameter ids")
        axes = []
    for axis in axes:
        if axis not in parameters:
            problems.append(f"{where}.axes: unknown parameter {axis!r}")
        if axis in fixed:
            problems.append(f"{where}.axes: {axis!r} is also fixed")
    metrics = suite.get("metrics")
    if (not isinstance(metrics, list) or not metrics or not all(isinstance(m, str) for m in metrics)
            or len(set(metrics)) != len(metrics)):
        problems.append(f"{where}.metrics: required non-empty list of unique metric ids")
        metrics = []
    for metric in metrics:
        if metric not in metrics_registry:
            problems.append(f"{where}.metrics: unknown metric {metric!r}")
    if "display" in suite:
        problems.extend(_validate_display(suite["display"], f"{where}.display", axes, metrics, metrics_registry))
    results = suite.get("results")
    if not isinstance(results, list):
        return problems + [f"{where}.results: required list"]
    seen: set[str] = set()
    for index, result in enumerate(results):
        at = f"{where}.results[{index}]"
        if not isinstance(result, dict):
            problems.append(f"{at}: must be an object")
            continue
        engine = result.get("engine")
        if not _in(engine, engines):
            problems.append(f"{at}.engine: unknown engine {engine!r}")
        params = result.get("params")
        if not isinstance(params, dict):
            problems.append(f"{at}.params: required object")
            params = {}
        if set(params) != set(axes):
            problems.append(f"{at}.params: keys {sorted(params)} must equal the suite axes {sorted(axes)}")
        for key, value in params.items():
            if key in parameters and (not _scalar(value) or not _typed(value, parameters[key]["type"])):
                problems.append(f"{at}.params.{key}: must be a {parameters[key]['type']}")
            elif key in parameters and "values" in parameters[key] and value not in parameters[key]["values"]:
                problems.append(f"{at}.params.{key}: {value!r} is not one of {', '.join(parameters[key]['values'])}")
        platform = platform_of(result)
        identity = json.dumps([engine, sorted(params.items()), platform], default=str)
        if identity in seen:
            problems.append(f"{at}: duplicate result for engine {engine!r} and params {params} on {platform}")
        seen.add(identity)
        status = result.get("status")
        if status not in STATUSES:
            problems.append(f"{at}.status: must be one of {', '.join(STATUSES)}")
        run = result.get("run")
        if status in ("measured", "inconclusive") or (status == "unsupported" and "run" in result):
            # An unsupported result may name the run that found it unmeasurable.
            if not _in(run, runs):
                problems.append(f"{at}.run: {status} results need a known run, got {run!r}")
            elif runs[run].get("engine") != engine:
                problems.append(f"{at}.run: run {run!r} measured engine {runs[run].get('engine')!r}")
        elif "run" in result:
            problems.append(f"{at}.run: {status} results carry no run")
        if "reason" in result and not isinstance(result["reason"], str):
            problems.append(f"{at}.reason: must be a string")
        if "declared" in result and (result["declared"] is not True or status != "unsupported"
                                     or "run" in result):
            problems.append(f"{at}.declared: only true, on an unsupported result without a run")
        if "evidence" in result and not isinstance(result["evidence"], dict):
            problems.append(f"{at}.evidence: must be an object")
        values = result.get("metrics", {})
        if not isinstance(values, dict):
            problems.append(f"{at}.metrics: must be an object")
            continue
        for metric, value in values.items():
            if metric not in metrics:
                problems.append(f"{at}.metrics.{metric}: not a metric of the suite")
            problems.extend(_validate_value(value, f"{at}.metrics.{metric}"))
        if status == "measured":
            for metric in metrics:
                value = values.get(metric)
                if not isinstance(value, dict) or "value" not in value:
                    problems.append(f"{at}.metrics.{metric}: measured results need every suite metric")
    problems.extend(_validate_compare_platforms(suite, where, engines, platform_of))
    return problems


def _validate_compare_platforms(suite: dict[str, Any], where: str, engines: dict[str, Any],
                                platform_of: Any) -> list[str]:
    """A subject result and its `compare` reference at the same params share a platform."""
    reference = suite.get("compare")
    if not _in(reference, engines):
        return []
    measured: dict[str, dict[str, set[str]]] = {}
    for result in suite.get("results", []):
        if not isinstance(result, dict) or not isinstance(result.get("params"), dict) \
                or result.get("status") not in ("measured", "inconclusive"):
            continue
        engine = result.get("engine")
        side = "reference" if engine == reference else \
            "subject" if _in(engine, engines) and engines[engine].get("role") == "subject" else None
        if side:
            key = json.dumps(sorted(result["params"].items()), default=str)
            measured.setdefault(key, {"subject": set(), "reference": set()})[side].add(platform_of(result))
    problems = []
    for key, sides in measured.items():
        if sides["subject"] and sides["reference"] and not sides["subject"] & sides["reference"]:
            problems.append(f"{where}: params {dict(json.loads(key))}: the subject ran on "
                            f"{', '.join(sorted(sides['subject']))} and {reference!r} on "
                            f"{', '.join(sorted(sides['reference']))}; compare within one platform")
    return problems


# How a display ratio is shown; render.py formats them. Kept here because the
# extension registry loads this file alone, without its package.
RATIO_STYLES = ("percent", "times")


def _validate_display(display: Any, where: str, axes: list[str], metrics: list[str],
                      metrics_registry: dict[str, Any]) -> list[str]:
    if not isinstance(display, dict):
        return [f"{where}: must be an object"]
    problems = []
    pivot = display.get("columns")
    if "columns" in display and not _in(pivot, axes):
        problems.append(f"{where}.columns: {pivot!r} is not an axis of the suite")
    ratio = display.get("ratio")
    if "ratio" in display:
        if pivot is None:
            problems.append(f"{where}.ratio: needs columns")
        if (not isinstance(ratio, dict) or not _text(ratio.get("label"))
                or not _scalar(ratio.get("of")) or not _scalar(ratio.get("to"))):
            problems.append(f"{where}.ratio: needs label, of and to")
        elif ratio.get("style", "percent") not in RATIO_STYLES:
            problems.append(f"{where}.ratio.style: must be one of {', '.join(RATIO_STYLES)}")
        elif "digits" in ratio and not _count(ratio["digits"]):
            problems.append(f"{where}.ratio.digits: must be a non-negative integer")
    labels = display.get("labels", {})
    if not isinstance(labels, dict):
        problems.append(f"{where}.labels: must be an object")
        labels = {}
    for axis, text in labels.items():
        if axis not in axes or not _text(text):
            problems.append(f"{where}.labels.{axis}: must label an axis of the suite with a non-empty string")
    units = display.get("units", {})
    if not isinstance(units, dict):
        problems.append(f"{where}.units: must be an object")
        units = {}
    for metric, unit in units.items():
        if metric not in metrics:
            problems.append(f"{where}.units.{metric}: not a metric of the suite")
        elif metric in metrics_registry and (not _in(unit, UNIT_SCALES)
                                             or unit_factor(metrics_registry[metric]["unit"], unit) is None):
            problems.append(f"{where}.units.{metric}: cannot show {metrics_registry[metric]['unit']} as {unit!r}")
    return problems


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_value(value: Any, where: str) -> list[str]:
    if not isinstance(value, dict) or "value" not in value:
        return [f"{where}: must be an object with a value"]
    problems = []
    number = value["value"]
    if number is None:
        if value.get("status") != "unsupported":
            problems.append(f"{where}: a null value needs \"status\": \"unsupported\"")
    elif not _number(number):
        problems.append(f"{where}.value: must be a finite number or null")
    if "status" in value and value["status"] != "unsupported":
        problems.append(f"{where}.status: only \"unsupported\" is allowed")
    sd = value.get("sd")
    if sd is not None and (not _number(sd) or sd < 0):
        problems.append(f"{where}.sd: must be a non-negative number or null")
    if "n" in value and (not isinstance(value["n"], int) or isinstance(value["n"], bool) or value["n"] < 1):
        problems.append(f"{where}.n: must be a positive integer")
    if "digits" in value and not _count(value["digits"]):
        problems.append(f"{where}.digits: must be a non-negative integer")
    return problems


def _validate_drafter(suite: dict[str, Any], where: str, fixed: dict[str, Any]) -> list[str]:
    """A suite measuring a drafter names it in `fixed.drafter` and is named for drafting, not for the drafter."""
    problems = []
    drafting = DRAFTER_MODE in suite_modes(suite)
    if drafting and not _text(fixed.get("drafter")):
        problems.append(f"{where}.fixed.drafter: a suite with mode {DRAFTER_MODE!r} names its drafter "
                        "(mtp, dflash2, dspark, ...)")
    suite_id = suite.get("id")
    match = _DRAFTER_NAMED.fullmatch(suite_id) if isinstance(suite_id, str) else None
    if (match and _text(fixed.get("drafter")) and match["name"] == fixed["drafter"]
            and not suite.get("retired")):
        problems.append(f"{where}.id: name it {match['kind']}-{DRAFTER_MODE}{match['rest']}; the drafter is "
                        "`fixed.drafter`, not part of the suite id")
    return problems


def _validate_drafter_family(document: dict[str, Any]) -> list[str]:
    """The canonical drafter suites hold `model.drafter`; another drafter's are `<kind>-drafter-<drafter>...`."""
    served = model_drafter(document)
    if not served:
        return []
    problems = []
    for suite, match in _family_suites(document):
        drafter, rest = suite["fixed"]["drafter"], match["rest"]
        if drafter != served and not _named_for(rest, drafter):
            problems.append(f"suites[{suite['id']}]: measures drafter {drafter!r}, but the model serves {served!r} "
                            f"(model.drafter), and the canonical drafter suites hold the served drafter only; "
                            f"name it {match['kind']}-{DRAFTER_MODE}-{drafter}{rest} "
                            "(`python3 tools/gufo/benchmarks/migrate.py` does)")
        elif drafter == served and _named_for(rest, drafter):
            problems.append(f"suites[{suite['id']}]: the served drafter's results go in "
                            f"{match['kind']}-{DRAFTER_MODE}{rest[len(drafter) + 1:]}, the canonical suite")
    return problems


def prune(document: dict[str, Any]) -> None:
    """Drop runs no result references, then hosts no run references (the validator rejects both)."""
    used = {r["run"] for s in document["suites"] for r in s["results"] if "run" in r}
    document["runs"] = {k: v for k, v in document["runs"].items() if k in used}
    hosts = {run.get("host") for run in document["runs"].values()}
    document["hosts"] = {k: v for k, v in document["hosts"].items() if k in hosts}


# ----- gufo-benchmarks/1 -> /2 ------------------------------------------------------
#
# /2 makes models of one category comparable cell for cell: highlights derive
# from the category profile (no `model.highlights`), a speculative suite is
# `single-drafter`/`multi-drafter` whatever its drafter (`fixed.drafter` names
# it; `mode` is `ar` or `drafter`) for the drafter the model serves, and
# `<kind>-drafter-<drafter>` for another one, and suites are named for what they
# measure, not for a technology (`devices`, not `npu`). `upgrade` rewrites a /1 file
# losslessly: values, runs and results stay as they are. core.py stays a
# single standard-library file: the extension registry loads it alone.

DRAFTER_MODE = "drafter"
DRAFTER_SUITES = ("single-drafter", "multi-drafter")
_DRAFTER_NAMED = re.compile(r"^(?P<kind>single|multi)-(?P<name>[A-Za-z0-9]+)(?P<rest>(?:-[A-Za-z0-9._+-]+)?)$")
# The drafter suite family: `single-drafter`/`multi-drafter`, then `-<variant>`, `-tp2`, ... The
# canonical suites hold the drafter the model serves (`model.drafter`); another drafter the model
# also supports is `<kind>-drafter-<drafter>[-<rest>]` (`single-drafter-mtp-q8`), outside the
# comparison and the highlights.
_DRAFTER_FAMILY = re.compile(r"^(?P<kind>single|multi)-drafter(?P<rest>(?:-[A-Za-z0-9._+-]+)?)$")
# Drafters a model no longer runs: their /1 suites keep their id, retired, as history.
RETIRED_DRAFTERS = {
    ("inkling-2-mini", "dspark"): "Gufo removed the DSpark drafter for Inkling 2 Mini on 2026-12-02 (#1573); "
                                  "DFlash2 is its only drafter. Kept as history, outside the comparison.",
}
# /1 suite ids named after a technology, and the generic id /2 gives them (when they have the axis).
TECHNOLOGY_SUITES = {"npu": ("devices", "device")}


def suite_modes(suite: dict[str, Any]) -> set[str]:
    """The `mode` values a suite holds: its fixed mode and its results' mode axis values."""
    fixed = suite.get("fixed") if isinstance(suite.get("fixed"), dict) else {}
    modes = {fixed["mode"]} if isinstance(fixed.get("mode"), str) else set()
    if isinstance(suite.get("axes"), list) and "mode" in suite["axes"]:
        results = suite.get("results") if isinstance(suite.get("results"), list) else []
        modes |= {r["params"]["mode"] for r in results
                  if isinstance(r, dict) and isinstance(r.get("params"), dict)
                  and isinstance(r["params"].get("mode"), str)}
    return modes


def _upgrade_suite(suite: dict[str, Any], model_id: Any) -> None:
    suite_id = suite.get("id")
    renamed = TECHNOLOGY_SUITES.get(suite_id) if isinstance(suite_id, str) else None
    if renamed and isinstance(suite.get("axes"), list) and renamed[1] in suite["axes"]:
        suite["id"] = renamed[0]
    drafters = sorted(m for m in suite_modes(suite) if m not in ("ar", DRAFTER_MODE))
    if len(drafters) != 1 or not isinstance(suite.get("fixed"), dict):
        return  # no drafter, or several (validate reports them)
    drafter = drafters[0]
    fixed = suite["fixed"]
    if fixed.get("mode") == drafter:
        fixed["mode"] = DRAFTER_MODE
    fixed["drafter"] = drafter
    for result in suite.get("results") if isinstance(suite.get("results"), list) else []:
        params = result.get("params") if isinstance(result, dict) else None
        if isinstance(params, dict) and params.get("mode") == drafter:
            params["mode"] = DRAFTER_MODE
    retired = RETIRED_DRAFTERS.get((model_id, drafter))
    if retired:
        suite.setdefault("retired", {"reason": retired})
        return
    match = _DRAFTER_NAMED.fullmatch(suite_id) if isinstance(suite_id, str) else None
    if match and match["name"] == drafter:
        suite["id"] = f"{match['kind']}-{DRAFTER_MODE}{match['rest']}"


def upgrade(document: Any, drafter: str | None = None) -> Any:
    """A gufo-benchmarks/1 document as /2 (a copy); anything else comes back as it is.

    Drops `model.highlights` (derived from the category profile in /2),
    renames each `single-<drafter>`/`multi-<drafter>` suite (and its `-<variant>`
    or `-tp2` companions) to `single-drafter`/`multi-drafter`, names its drafter
    in `fixed.drafter` and writes its `mode` values as `drafter`; a drafter of
    RETIRED_DRAFTERS keeps its suite id and gains `retired`. `npu` becomes
    `devices`. Then `split_drafters`: only the served drafter (`drafter`, else
    `model.drafter`, else the one drafter the file measures) keeps the
    canonical ids; another drafter's suites become `<kind>-drafter-<drafter>...`.
    Every value, run and result is kept.
    """
    if not isinstance(document, dict) or document.get("schema") not in LEGACY_SCHEMAS:
        return document
    document = json.loads(json.dumps(document))
    document["schema"] = SCHEMA
    model = document.get("model")
    if isinstance(model, dict):
        model.pop("highlights", None)
    model_id = model.get("id") if isinstance(model, dict) and isinstance(model.get("id"), str) else None
    for suite in document.get("suites") if isinstance(document.get("suites"), list) else []:
        if isinstance(suite, dict):
            _upgrade_suite(suite, model_id)
    split_drafters(document, drafter or model_drafter(document))
    return document


def _family_suites(document: dict[str, Any]) -> list[tuple[dict[str, Any], re.Match[str]]]:
    """Live suites of the drafter family that name their drafter, with their id match."""
    suites = document.get("suites") if isinstance(document.get("suites"), list) else []
    found = []
    for suite in suites:
        if not isinstance(suite, dict) or suite.get("retired") or not isinstance(suite.get("fixed"), dict):
            continue
        match = _DRAFTER_FAMILY.fullmatch(suite["id"]) if isinstance(suite.get("id"), str) else None
        if match and _text(suite["fixed"].get("drafter")):
            found.append((suite, match))
    return found


def _named_for(rest: str, drafter: str) -> bool:
    """Whether a drafter-family id's `rest` starts with the drafter (`-mtp`, `-mtp-q8`)."""
    return rest == f"-{drafter}" or rest.startswith(f"-{drafter}-")


def split_drafters(document: dict[str, Any], served: str | None) -> dict[str, str]:
    """Rename, in place, drafter-family suites of a drafter other than `served`; returns old -> new.

    `single-drafter[-rest]` measuring `mtp` while the model serves `dflash2`
    becomes `single-drafter-mtp[-rest]`. Without a served drafter, a file that
    measures one drafter keeps it canonical; one measuring several names them all.
    """
    family = _family_suites(document)
    if served is None:
        measured = {s["fixed"]["drafter"] for s, _ in family}
        served = next(iter(measured)) if len(measured) == 1 else None
    renames = {}
    for suite, match in family:
        drafter = suite["fixed"]["drafter"]
        if drafter != served and not _named_for(match["rest"], drafter):
            new = f"{match['kind']}-{DRAFTER_MODE}-{drafter}{match['rest']}"
            renames[suite["id"]] = new
            suite["id"] = new
    return renames


def suite_renames(before: dict[str, Any], after: dict[str, Any]) -> dict[str, str]:
    """Suite ids `upgrade` changed, old -> new (suites keep their order)."""
    old = [s.get("id") for s in before.get("suites") or [] if isinstance(s, dict)]
    new = [s.get("id") for s in after.get("suites") or [] if isinstance(s, dict)]
    return {a: b for a, b in zip(old, new) if a != b}


# ----- category comparison ---------------------------------------------------------
#
# A profile's `suites` are the category's canonical suites: their `fixed`
# parameters, metrics and grid of cells (`grid`: a value list per axis,
# crossed; or `points`: a list of cells). A grid value "$variants" stands for
# the model's variants. `context_fit` keeps a depth only when the turn fits
# `model.max_context`, and adds the deepest aligned depth that still fits.
# Every model of the category fills those cells; more suites, axes and values
# are allowed and stay outside the comparison. Missing cells are notices.

def profile(document: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    model = document.get("model") if isinstance(document.get("model"), dict) else {}
    profiles = registry.get("profiles") or {}
    return profiles.get(model.get("category"), {}) if _in(model.get("category"), profiles) else {}


def model_drafter(document: dict[str, Any]) -> str | None:
    model = document.get("model") if isinstance(document.get("model"), dict) else {}
    return model.get("drafter") if _text(model.get("drafter")) else None


def required_ids(document: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    """The profile's required suites, plus its drafter suites when the model serves a drafter."""
    spec = profile(document, registry)
    ids = list(spec.get("required", []))
    if model_drafter(document):
        ids += [s for s in spec.get("drafter", []) if s not in ids]
    return ids


def matching_suites(document: dict[str, Any], suite_id: str) -> list[dict[str, Any]]:
    """Live (not retired) suites meeting `suite_id`: the suite itself, or `<id>-<variant>` per variant."""
    suites = document.get("suites")
    suites = [s for s in suites if isinstance(s, dict)] if isinstance(suites, list) else []
    return [s for s in suites if not s.get("retired")
            and (s.get("id") == suite_id or (s.get("variant") and s.get("id") == f"{suite_id}-{s['variant']}"))]


def _grid_values(values: Any, document: dict[str, Any]) -> list[Any]:
    if values == "$variants":
        variants = (document.get("model") or {}).get("variants")
        return list(variants) if isinstance(variants, dict) and variants else ["default"]
    return list(values) if isinstance(values, list) else []


# How far a measured depth may be from its target (model-bench's default `depth_tolerance`): a prefix
# estimated from a short probe can tokenize this much longer, so canonical depths keep it free.
DEPTH_TOLERANCE = 0.005


def depth_tolerance(depth: int, fraction: float = DEPTH_TOLERANCE) -> int:
    """Tokens a measured depth (cached prefix) may differ from `depth`: max(32, fraction of it)."""
    return max(32, int(depth * fraction))


def canonical_cells(document: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The canonical cells of a profile suite for this model; None when `model.max_context` is needed but unset."""
    if isinstance(spec.get("points"), list):
        return [dict(p) for p in spec["points"] if isinstance(p, dict)]
    grid = {axis: _grid_values(values, document)
            for axis, values in (spec.get("grid") if isinstance(spec.get("grid"), dict) else {}).items()}
    fit = spec.get("context_fit")
    if isinstance(fit, dict) and fit.get("axis") in grid:
        limit = (document.get("model") or {}).get(fit.get("limit", "max_context"))
        if not isinstance(limit, int) or isinstance(limit, bool):
            return None
        fixed = spec.get("fixed") if isinstance(spec.get("fixed"), dict) else {}
        used = sum(int(fixed.get(k, 0)) for k in ("prompt_tokens", "output_tokens"))
        axis, align = fit["axis"], max(1, int(fit.get("align", 1)))
        # Grid values whose turn fits the context, then the deepest aligned value that still fits
        # (never past the grid: a 2M-token model's canonical ceiling is the grid's last depth). A
        # depth fits with its tolerance free: a prefix that tokenizes that much longer than estimated
        # still fits a server at the model's maximum (258,048, not 262,144, for 262,144).
        def fits(value: int) -> bool:
            return value + depth_tolerance(value) + used <= limit

        values = [v for v in grid[axis] if fits(v)]
        ceiling = (limit - used) // align * align
        while ceiling > 0 and not fits(ceiling):
            ceiling -= align
        ceiling = min(ceiling, max(grid[axis], default=0))
        grid[axis] = values + ([ceiling] if ceiling >= 0 and ceiling not in values else [])
    if not grid:
        return []
    cells: list[dict[str, Any]] = [{}]
    for axis, values in grid.items():
        cells = [{**cell, axis: value} for cell in cells for value in values]
    return cells


def _subject_engines(document: dict[str, Any]) -> set[str]:
    """The subject engines; `gufo` for a partial document that names no engines."""
    engines = document.get("engines") if isinstance(document.get("engines"), dict) else {}
    return {k for k, e in engines.items() if isinstance(e, dict) and e.get("role") == "subject"} or {"gufo"}


def _cell_result(document: dict[str, Any], suite: dict[str, Any], cell: dict[str, Any],
                 status: tuple[str, ...] = ("measured",)) -> dict[str, Any] | None:
    """The subject's result at a cell on the model's default platform (other suite axes free)."""
    subjects, platform = _subject_engines(document), default_platform(document)
    for result in suite.get("results") or []:
        if (isinstance(result, dict) and result.get("engine") in subjects and result.get("status") in status
                and isinstance(result.get("params"), dict)
                and all(result["params"].get(k) == v for k, v in cell.items())
                and table_platform(document, result) == platform):
            return result
    return None


def _cell_text(cell: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in cell.items()) or "the single cell"


def comparison_notices(document: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    """What keeps the model from filling its category's canonical cells: TODO, not errors."""
    spec = profile(document, registry)
    canonical = spec.get("suites") if isinstance(spec.get("suites"), dict) else {}
    drafter = model_drafter(document)
    required = required_ids(document, registry)
    notices: list[str] = []
    for suite_id, hint in canonical.items():
        if suite_id in spec.get("drafter", []) and not drafter:
            continue
        suites = matching_suites(document, suite_id)
        if not suites:
            if suite_id not in required:  # a missing required suite is an error of `validate`
                notices.append(f"canonical suite {suite_id!r} is missing (TODO)")
            continue
        cells = canonical_cells(document, hint)
        if cells is None:
            notices.append(f"{suite_id}: model.max_context is unset, so its canonical depths are unknown")
            cells = []
        fixed = hint.get("fixed") if isinstance(hint.get("fixed"), dict) else {}
        for suite in suites:
            where = suite["id"]
            have = suite.get("fixed") if isinstance(suite.get("fixed"), dict) else {}
            for key, value in fixed.items():
                if have.get(key) != value:
                    notices.append(f"{where}: fixed {key} is {have.get(key)!r}, the profile's is {value!r}; "
                                   "outside the comparison until re-measured")
            missing_metrics = [m for m in hint.get("metrics", []) if m not in (suite.get("metrics") or [])]
            if missing_metrics:
                notices.append(f"{where}: lacks canonical metrics {', '.join(missing_metrics)}")
            # (A canonical drafter suite of another drafter than model.drafter is a `validate` error.)
            axes = suite.get("axes") if isinstance(suite.get("axes"), list) else []
            absent = sorted({k for cell in cells for k in cell if k not in axes and k not in have})
            if absent:
                notices.append(f"{where}: lacks canonical axes {', '.join(absent)}")
                continue

            def met(cell: dict[str, Any]) -> bool:
                if any(k not in axes and have.get(k) != v for k, v in cell.items()):
                    return False  # a fixed value of the suite other than the cell's
                # An unsupported cell is settled: the model cannot fill it (a decision model without audio).
                return _cell_result(document, suite, {k: v for k, v in cell.items() if k in axes},
                                    ("measured", "unsupported")) is not None

            todo = [cell for cell in cells if not met(cell)]
            if todo:
                notices.append(f"{where}: {len(todo)} of {len(cells)} canonical cells not measured (TODO): "
                               + "; ".join(_cell_text(c) for c in todo))
    return notices


def notices(document: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    """Everything a valid document still lacks: TODO required suites and canonical cells."""
    found = [f"required suite {suite!r} has no measured result (TODO)"
             for suite in todo_required_suites(document, registry)]
    return found + comparison_notices(document, registry)


def default_variant(document: dict[str, Any]) -> str | None:
    """The variant a model's highlights show: `model.default_variant`, else the first listed; None without variants."""
    model = document.get("model") if isinstance(document.get("model"), dict) else {}
    variants = list(model.get("variants") or {}) if isinstance(model.get("variants"), dict) else []
    if _in(model.get("default_variant"), variants):
        return model["default_variant"]
    return variants[0] if variants else None


def _highlight_suite(document: dict[str, Any], suite_id: str, variant: str | None) -> tuple[str, dict[str, Any] | None]:
    """(the suite id a highlight shows, the suite or None): `suite_id`, else its `variant` suite.

    Every highlight of a model shows one variant: a per-variant suite of
    another variant never stands in (Q4 prefill beside Q8 drafter decode).
    """
    suites = matching_suites(document, suite_id)
    exact = [s for s in suites if s.get("id") == suite_id]
    if exact:
        return suite_id, exact[0]
    if not suites or variant is None:
        return suite_id, None
    wanted = f"{suite_id}-{variant}"
    return wanted, next((s for s in suites if s.get("id") == wanted), None)


def highlights(document: dict[str, Any], registry: dict[str, Any]) -> list[dict[str, Any]]:
    """The model's headline numbers, derived from its category profile's `highlights`.

    Each is {suite, metric, label, params, platform, points}: `points` are the
    cells shown (one, or one per canonical value of the highlight's `over`
    axis, a curve), each {params, result} with the subject's measured result or
    None (not measured yet). All highlights show the default variant
    (`default_variant`), whose id "$variant" in a profile's params stands for. A
    highlight of a suite the model neither has nor requires is left out; a
    required one, or one it has for other variants only, shows no results. When
    the model serves a drafter (`model.drafter`), a highlight's `drafted` suite
    and params replace its own: the served drafter's numbers, never another
    drafter's and never those without one. Without `model.max_context` (an extension's /1 file), a
    curve runs over the grid values the suite measured.
    """
    spec = profile(document, registry)
    canonical = spec.get("suites") if isinstance(spec.get("suites"), dict) else {}
    variant = default_variant(document)
    required = required_ids(document, registry)
    served = model_drafter(document)
    shown = []
    for item in spec.get("highlights", []):
        if served and isinstance(item.get("drafted"), dict):
            item = {**item, **item["drafted"]}
        suite_id, suite = _highlight_suite(document, item["suite"], variant)
        if not matching_suites(document, item["suite"]) and item["suite"] not in required:
            continue
        if (suite is not None and served and item["suite"] in spec.get("drafter", [])
                and (suite.get("fixed") or {}).get("drafter") != served):
            suite = None  # another drafter's numbers never stand for the served one
        params = {k: ((variant or "default") if v == "$variant" else v) for k, v in (item.get("params") or {}).items()}
        cells = [params]
        over = item.get("over")
        if over:
            hint = canonical.get(item["suite"], {})
            all_cells = canonical_cells(document, hint)
            if all_cells is None:  # no model.max_context: the grid values the suite measured
                grid = hint.get("grid") if isinstance(hint.get("grid"), dict) else {}
                all_cells = [{**params, over: value} for value in _grid_values(grid.get(over), document)
                             if suite is not None and _cell_result(document, suite, {**params, over: value})]
            values = list(dict.fromkeys(c[over] for c in all_cells if over in c
                                        and all(c.get(k, v) == v for k, v in params.items())))
            cells = [{**params, over: value} for value in values]
        shown.append({"suite": suite_id, "metric": item["metric"], "label": item["label"],
                      "params": params, **({"over": over} if over else {}),
                      "platform": default_platform(document),
                      "points": [{"params": cell, "result": suite and _cell_result(document, suite, cell)}
                                 for cell in cells]})
    return shown
