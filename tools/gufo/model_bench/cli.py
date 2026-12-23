"""Command line: run tables for one target, record results measured elsewhere, or render BENCHMARKS.md."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

from gufo.serving_bench import load_fingerprint, source_identity

from .config import TARGETS, BenchConfig, load_config, parse_file_args

FILE_ROLES = ("gguf", "draft", "mtp", "dspark", "mmproj", "weights", "asr")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-bench",
        description="Measure docs/internal/models/<model>/BENCHMARKS.md tables for Gufo and its reference server.",
    )
    parser.add_argument("--model", required=True, help="docs/internal/models/<model> directory name")
    parser.add_argument("--gufo", type=Path, default=Path("result/bin/gufo"), help="Gufo binary")
    for role in FILE_ROLES:
        parser.add_argument(f"--{role}", action="append", default=[], metavar="[VARIANT=]PATH")
    parser.add_argument("--log-dir", type=Path, default=Path("artifacts/model-bench"),
                        help="server logs and, under evidence/<model>/, each run's raw evidence "
                             "(ignored directory; evidence is never committed)")
    parser.add_argument("--config", type=Path, default=None, help="bench.json override (experiments)")
    parser.add_argument("--artifacts-dir", type=Path, default=None,
                        help="read and write benchmarks.json in this directory instead of the model's "
                             "(experiments; BENCHMARKS.md is still the model's)")
    parser.add_argument("--bench-dir", type=Path, default=None,
                        help="model directory outside docs/internal/models, e.g. an extension's: holds "
                             "BENCHMARKS.md, benchmarks.json and bench.json (directly or under artifacts/)")
    parser.add_argument("--extension", default=None, metavar="NAME=VERSION@REVISION",
                        help="the measured model comes from this extension release: Gufo runs record it "
                             "as run.extension and benchmarks.json carries no model.sources")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="measure tables for one target")
    run.add_argument("--target", choices=TARGETS, required=True)
    run.add_argument("--table", action="append", default=[], help="table id (repeatable, comma-separated)")
    run.add_argument("--todo", action="store_true", help="measure only rows that are TODO in BENCHMARKS.md")
    run.add_argument("--reference-binary", default=None, help="reference server executable (default from bench.json)")
    run.add_argument("--drop-caches", default=None,
                     help="shell command that evicts model file pages before each loading launch")
    run.add_argument("--repetitions", type=int, default=None,
                     help="override each table's repetitions (mean ± sd is reported above 1)")
    run.add_argument("--warmup", type=int, default=None, metavar="N",
                     help="discarded warm-up requests per single-user depth and rounds per concurrency "
                          "level (default: the table's `warmup`, else 1; 0 times cold, for experiments)")
    run.add_argument("--fresh", action="store_true",
                     help="discard the table's stored results for this target instead of merging into them")
    run.add_argument("--depths", default=None, help="comma-separated depths to measure in single-user tables")
    run.add_argument("--mode", action="append", default=[], help="restrict to a mode: ar or the speculative mode")
    run.add_argument("--tp-peer-host", default=None,
                     help="measure a TP=2 pair: rank 1 runs the same --gufo binary and model paths on this "
                          "ssh destination; results are stored as target gufo-tp2")
    run.add_argument("--tp-bind", default=None, metavar="ADDR:PORT",
                     help="rank 0's --tp-bind, which rank 1 reaches as --tp-peer (required with --tp-peer-host)")
    run.add_argument("--tp-arg", action="append", default=[], metavar="ARG",
                     help="option both ranks get, e.g. --tp-arg=--tp-token-file=/etc/gufo/tp.token "
                          "--tp-arg=--tp-rdma-device=rdma0 (repeatable)")
    run.add_argument("--artifact-target", default=None,
                     choices=("gufo-onehost", "gufo-tp2", "gufo-tp2-q8"),
                     help="store Gufo results as this topology instead: gufo-onehost for the one-host "
                          "run of the build a pair measures, gufo-tp2-q8 for the Q8 model on a pair")
    run.add_argument("--base", default="origin/main", help="merge base of the Gufo run's code patch-id")
    run.add_argument("--no-samples", action="store_true",
                     help="companion and studio models: measure without writing samples/")
    run.add_argument("--context", type=int, default=None,
                     help="override the single-user tables' context capacity (e.g. to fit a reference server in RAM)")

    render = sub.add_parser("render", help="rewrite marked tables in BENCHMARKS.md from benchmarks.json")
    render.add_argument("--table", action="append", default=[])
    render.add_argument("--check", action="store_true", help="exit 1 when the document would change")
    render.add_argument("--no-charts", action="store_true", help="skip SVG charts under artifacts/charts")

    declare = sub.add_parser("declare", help="declare reference cells N/A: the reference cannot measure them")
    declare.add_argument("--table", required=True,
                         help="table or workload id, e.g. single-drafter-repetition or multi-mixed")
    declare.add_argument("--row", action="append", default=[], metavar="LABEL",
                         help="row label as rendered (0, 4,096, Q4, ...); default every row")
    declare.add_argument("--reason", required=True, help="one sentence on why, shown to readers")

    sub.add_parser("tables", help="list table ids and their stored results")

    migrate = sub.add_parser("migrate", help="upgrade an older benchmarks.json (gufo-benchmarks/1), its "
                                             "bench.json, markers and charts to the current schema")
    migrate.add_argument("--check", action="store_true", help="change nothing; exit 1 when a migration is due")

    record = sub.add_parser("record", help="add a run and its results measured with another tool "
                                           "(categories without a model-bench runner)")
    record.add_argument("--input", type=Path, required=True,
                        help="gufo-benchmark-record/1 JSON: engine, run, new suites and results")
    record.add_argument("--fingerprint", type=Path, default=None,
                        help="`gufo diagnose --fingerprint --json` output of the measured host "
                             "(default: run it with --gufo)")
    record.add_argument("--base", default="origin/main", help="merge base of the Gufo run's code patch-id")
    record.add_argument("--dry-run", action="store_true", help="validate and print, write nothing")
    return parser


def _table_ids(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in value.split(",") if item.strip()}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _log_dir(args: argparse.Namespace) -> Path:
    return args.log_dir if args.log_dir.is_absolute() else _root() / args.log_dir


def _evidence_dir(args: argparse.Namespace) -> Path:
    """Where the runs' raw evidence is kept: beside the server logs, never in the repository.

    An --artifacts-dir experiment keeps its own directory, keyed by that
    directory, so its files never share run ids with, or merge into, the
    model's own benchmarks.json.
    """
    directory = _log_dir(args) / "evidence" / args.model
    if args.artifacts_dir is None:
        return directory
    key = hashlib.sha256(str(args.artifacts_dir.resolve()).encode()).hexdigest()[:16]
    return directory / "artifacts-dir" / key


def cmd_tables(config: BenchConfig) -> int:
    from . import store

    if config.category != "llm":  # companion and studio tables: one suite each, Gufo only
        for table in config.tables():
            print(f"{table.id:28} {table.base:14} {table.spec.get('suite', table.id)}")
        return 0

    for table in config.tables():
        sources = table.workload_tables() or [table]
        modes = table.spec.get("modes", ["ar"]) if table.kind == "multi" else [None]
        if table.kind == "multi" and modes != ["ar"]:
            modes = ["ar", *modes]  # the isolated AR control
        present = [summary for source in sources for target in store.TARGETS for mode in modes
                   if (summary := store.slot_summary(config, source, target, mode))]
        print(f"{table.id:28} {table.kind:14} {', '.join(dict.fromkeys(present)) or '-'}")
    return 0


def cmd_declare(config: BenchConfig, args: argparse.Namespace) -> int:
    from . import store

    candidates = [w for parent in config.tables() for w in parent.workload_tables()]
    candidates += [t for t in config.tables() if not t.workload_tables()]
    table = next((t for t in candidates if t.id == args.table), None)
    if table is None:
        raise SystemExit(f"--table {args.table}: name a table without workloads, or one of its workloads")
    document = store.document_for_write(config)
    store.declare_unavailable(config, document, table, {row: args.reason for row in (args.row or ["*"])})
    store.save(config, document)
    return 0


def cmd_render(config: BenchConfig, args: argparse.Namespace) -> int:
    from .render import render_document

    document = config.benchmarks_path.read_text(encoding="utf-8")
    updated, rendered = render_document(config, document, _table_ids(args.table) or None)
    charts: list[str] = []
    if not args.no_charts and not args.check:
        from .charts import render_charts

        updated, charts = render_charts(config, updated, _table_ids(args.table) or None)
    if args.check:
        if updated != document:
            print(f"{config.benchmarks_path}: tables out of date")
            return 1
        print("up to date")
        return 0
    if updated != document:
        config.benchmarks_path.write_text(updated, encoding="utf-8")
    from .render import hand_cells, multi_summary

    for line in multi_summary(config):
        print(line)
    for table_id, rows in hand_cells(config, updated).items():
        print(f"{table_id}: hand-entered Gufo cells kept for rows {', '.join(rows)} (no artifact covers them)")
    print(f"rendered {len(rendered)} tables and {len(charts)} charts in {config.benchmarks_path}")
    return 0


def _pair(args: argparse.Namespace) -> Any:
    """The TP=2 pair the run measures, from the --tp-* options; none for one host."""
    from .llm import Pair

    if not args.tp_peer_host:
        if args.tp_bind or args.tp_arg:
            raise SystemExit("--tp-bind and --tp-arg need --tp-peer-host")
        return None
    if args.target != "gufo":
        raise SystemExit("--tp-peer-host measures Gufo only")
    if not args.tp_bind:
        raise SystemExit("--tp-peer-host needs --tp-bind")
    return Pair(peer_host=args.tp_peer_host, bind=args.tp_bind, extra=tuple(args.tp_arg))


def _patch_id(root: Path, base: str) -> str | None:
    """The code patch-id of the working copy, as the PR gate checks it; None with a warning on failure."""
    from gufo.benchmarks import PatchIdError, code_patch_id

    try:
        return code_patch_id(root, base=base)
    except PatchIdError as error:
        print(f"warning: {error}; the run records no patch_id, so the PR gate can only match its "
              "version (fetch the base or pass --base)", file=sys.stderr)
        return None


def cmd_run(config: BenchConfig, args: argparse.Namespace) -> int:
    if config.category != "llm":
        return cmd_run_companion(config, args)
    from . import llm

    root = config.root
    gufo_binary = args.gufo if args.gufo.is_absolute() else (root / args.gufo)
    if not gufo_binary.exists():
        raise SystemExit(f"Gufo binary not found: {gufo_binary} (run `nix build`, or on Windows build the windows-release preset)")
    reference_binary = args.reference_binary or config.data["reference"]["server"]
    revision, dirty = source_identity(root)
    patch_id = _patch_id(root, args.base) if args.target == "gufo" else None
    fingerprint = load_fingerprint(None, gufo_binary)
    if fingerprint and fingerprint.get("canonical"):
        from gufo import benchmarks as bench

        try:  # read and replace only this platform's results; fail before loading a model
            config.__dict__["platform"] = bench.platform_for(fingerprint["canonical"])
        except bench.PlatformError as error:
            raise SystemExit(str(error)) from error
        print(f"platform: {config.__dict__['platform']}")
    document = config.benchmarks_path.read_text(encoding="utf-8") if config.benchmarks_path.exists() else ""
    session = llm.Session(
        config, args.target, gufo_binary=gufo_binary, reference_binary=reference_binary,
        source={"revision": revision, "dirty": dirty, "buildMode": "windows-release" if sys.platform == "win32" else "nix-release"},
        fingerprint=fingerprint, log_dir=_log_dir(args),
        document=document, todo_only=args.todo, drop_caches=args.drop_caches,
        repetitions=args.repetitions, warmup=args.warmup, fresh=args.fresh,
        depths=[int(d) for d in args.depths.split(",")] if args.depths else None,
        modes=args.mode or None, context=args.context,
        pair=_pair(args), artifact_target=args.artifact_target, patch_id=patch_id,
    )
    wanted = _table_ids(args.table)
    tables = [t for t in config.tables() if not wanted or t.id in wanted]
    unknown = wanted - {t.id for t in config.tables()}
    if unknown:
        raise SystemExit(f"unknown tables: {', '.join(sorted(unknown))}")
    for table in tables:
        print(f"== {table.id} ({args.target})")
        llm.run_table(session, table)
    return 0


def cmd_run_companion(config: BenchConfig, args: argparse.Namespace) -> int:
    """`run` for a companion or studio model (ASR, TTS, image, embedding, reranking, decisions): Gufo only."""
    from . import companion

    if args.target != "gufo":
        raise SystemExit(f"{config.category}: model-bench measures Gufo only; record reference runs with `record`")
    root = config.root
    gufo_binary = args.gufo if args.gufo.is_absolute() else (root / args.gufo)
    if not gufo_binary.exists():
        raise SystemExit(f"Gufo binary not found: {gufo_binary} (run `nix build .#release`)")
    revision, dirty = source_identity(root)
    fingerprint = load_fingerprint(None, gufo_binary)
    session = companion.Session(
        config, gufo_binary=gufo_binary,
        source={"revision": revision, "dirty": dirty, "buildMode": "windows-release" if sys.platform == "win32" else "nix-release"},
        fingerprint=fingerprint, log_dir=_log_dir(args), patch_id=_patch_id(root, args.base),
        repetitions=args.repetitions, warmup=args.warmup, drop_caches=args.drop_caches,
        samples=not args.no_samples, asr_weights=config.files.get("asr", {}).get("*") or config.files.get("asr", {}).get("default"))
    wanted = _table_ids(args.table)
    unknown = wanted - {t.id for t in config.tables()}
    if unknown:
        raise SystemExit(f"unknown tables: {', '.join(sorted(unknown))}")
    for table in [t for t in config.tables() if not wanted or t.id in wanted]:
        print(f"== {table.id} (gufo)")
        companion.run_table(session, table)
    return 0


def parse_extension(value: str) -> dict[str, str]:
    """`NAME=VERSION@REVISION` as run.extension."""
    name, _, rest = value.partition("=")
    version, _, revision = rest.partition("@")
    if not (name and version and revision):
        raise SystemExit(f"--extension {value!r}: expected NAME=VERSION@REVISION")
    return {"name": name, "version": version, "revision": revision}


def _generic_dir(args: argparse.Namespace) -> Path | None:
    """The model directory when it has no bench.json (no model-bench runner), else None."""
    model_dir = args.bench_dir.resolve() if args.bench_dir else _root() / "docs" / "internal" / "models" / args.model
    if args.config or (model_dir / "bench.json").exists() or (model_dir / "artifacts" / "bench.json").exists():
        return None
    return model_dir


def cmd_record(args: argparse.Namespace) -> int:
    import datetime as dt
    import json

    from gufo import benchmarks as bench
    from gufo.benchmarks.record import RecordError, apply_record

    root = _root()
    model_dir = args.bench_dir.resolve() if args.bench_dir else root / "docs" / "internal" / "models" / args.model
    results_path = (args.artifacts_dir.resolve() if args.artifacts_dir else model_dir) / "benchmarks.json"
    record = json.loads(args.input.read_text(encoding="utf-8"))
    evidence_dir = _evidence_dir(args)
    document = bench.read(results_path, evidence_dir) if results_path.exists() else None
    engine = record.get("engine")
    engines = {**(document or {}).get("engines", {}), **(record.get("engines") or {})}
    subject = engines.get(engine, {}).get("role") == "subject"
    if args.fingerprint is not None:
        fingerprint = json.loads(args.fingerprint.read_text(encoding="utf-8"))
    else:
        gufo_binary = args.gufo if args.gufo.is_absolute() else root / args.gufo
        if not gufo_binary.exists():
            raise SystemExit(f"Gufo binary not found: {gufo_binary}; pass --gufo or --fingerprint")
        fingerprint = load_fingerprint(None, gufo_binary)
    source = patch_id = None
    if subject:
        revision, dirty = source_identity(root)
        source = {"revision": revision, "dirty": dirty}
        patch_id = _patch_id(root, args.base)
    try:
        document, run_id = apply_record(
            document, record, bench.load_registry(bench.registry_path(root)), model_id=args.model,
            source=source, fingerprint=fingerprint, patch_id=patch_id,
            extension=parse_extension(args.extension) if args.extension else None,
            today=dt.date.today().isoformat(), check_dir=args.bench_dir is None)
    except RecordError as error:
        raise SystemExit(str(error))
    print(f"run {run_id or '(none: no measured result)'}: {len(record['results'])} results")
    if args.dry_run:
        return 0
    bench.write(results_path, document, evidence_dir)
    print(f"benchmarks: {results_path}; evidence: {evidence_dir}; render with "
          f"`python3 tools/bench/model-bench.py --model {args.model} render`")
    return 0


def cmd_render_generic(model_dir: Path, args: argparse.Namespace) -> int:
    """`render` for a model without bench.json: every marked table gets the generic layout."""
    from gufo import benchmarks as bench

    results_path = (args.artifacts_dir.resolve() if args.artifacts_dir else model_dir) / "benchmarks.json"
    if not results_path.exists():
        raise SystemExit(f"no benchmarks.json: {results_path}")
    markdown_path = model_dir / "BENCHMARKS.md"
    markdown = markdown_path.read_text(encoding="utf-8")
    updated, rendered = bench.render_document(bench.load(results_path), bench.load_registry(), markdown,
                                              only=_table_ids(args.table) or None)
    if args.check:
        print(f"{markdown_path}: tables out of date" if updated != markdown else "up to date")
        return int(updated != markdown)
    if updated != markdown:
        markdown_path.write_text(updated, encoding="utf-8")
    print(f"rendered {len(rendered)} tables in {markdown_path}")
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    """`migrate`: tools/gufo/benchmarks/migrate.py on the model's directory (or --bench-dir)."""
    from gufo import benchmarks as bench
    from gufo.benchmarks.migrate import migrate_dir

    directory = args.bench_dir.resolve() if args.bench_dir else _root() / "docs" / "internal" / "models" / args.model
    changed = migrate_dir(directory, bench.load_registry(), check=args.check)
    for item in changed:
        print(("needs migrating: " if args.check else "migrated: ") + item)
    if not changed:
        print(f"{directory}: already {bench.SCHEMA}")
    elif not args.check:
        print(f"now render: python3 tools/bench/model-bench.py --model {args.model} render")
    return int(args.check and bool(changed))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "record":
        return cmd_record(args)
    if args.command == "migrate":
        return cmd_migrate(args)
    generic = _generic_dir(args)
    if generic is not None and args.command == "render":
        return cmd_render_generic(generic, args)
    if args.command == "render" and generic is None and not args.config:
        # Companion and studio models have a runner but the generic tables.
        model_dir = args.bench_dir.resolve() if args.bench_dir else _root() / "docs" / "internal" / "models" / args.model
        config_path = model_dir / "artifacts" / "bench.json"
        if not config_path.exists():
            config_path = model_dir / "bench.json"
        import json

        if json.loads(config_path.read_text(encoding="utf-8")).get("category") != "llm":
            return cmd_render_generic(model_dir, args)
    if generic is not None:
        raise SystemExit(f"{args.model} has no bench.json: model-bench has no runner for it; "
                         "measure with the model's tools and use `record`, then `render`")
    config = load_config(_root(), args.model, args.config,
                         args.bench_dir.resolve() if args.bench_dir else None)
    if args.extension:
        config.__dict__["extension"] = parse_extension(args.extension)
    if args.artifacts_dir is not None:
        config.artifacts_override = args.artifacts_dir.resolve()
    config.evidence_dir = _evidence_dir(args)
    parse_file_args(config, {role: getattr(args, role) for role in FILE_ROLES})
    if args.command == "tables":
        return cmd_tables(config)
    if args.command == "render":
        return cmd_render(config, args)
    if args.command == "declare":
        return cmd_declare(config, args)
    return cmd_run(config, args)
