"""Command line: run tables for one target, or render BENCHMARKS.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from gufo.serving_bench import load_fingerprint, source_identity

from .config import TARGETS, BenchConfig, load_config, parse_file_args

FILE_ROLES = ("gguf", "draft", "mtp", "dspark", "mmproj")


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
                        help="server logs (ignored directory)")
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
    run.add_argument("--context", type=int, default=None,
                     help="override the single-user tables' context capacity (e.g. to fit a reference server in RAM)")

    render = sub.add_parser("render", help="rewrite marked tables in BENCHMARKS.md from benchmarks.json")
    render.add_argument("--table", action="append", default=[])
    render.add_argument("--check", action="store_true", help="exit 1 when the document would change")
    render.add_argument("--no-charts", action="store_true", help="skip SVG charts under artifacts/charts")

    declare = sub.add_parser("declare", help="declare reference cells N/A: the reference cannot measure them")
    declare.add_argument("--table", required=True,
                         help="table or workload id, e.g. single-dspark-repetition or multi-mixed")
    declare.add_argument("--row", action="append", default=[], metavar="LABEL",
                         help="row label as rendered (0, 4,096, Q4, ...); default every row")
    declare.add_argument("--reason", required=True, help="one sentence on why, shown to readers")

    sub.add_parser("tables", help="list table ids and their stored results")
    return parser


def _table_ids(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in value.split(",") if item.strip()}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def cmd_tables(config: BenchConfig) -> int:
    from . import store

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


def cmd_run(config: BenchConfig, args: argparse.Namespace) -> int:
    if config.category != "llm":
        raise SystemExit(f"category {config.category!r} is not implemented yet")
    from . import llm

    root = config.root
    gufo_binary = args.gufo if args.gufo.is_absolute() else (root / args.gufo)
    if not gufo_binary.exists():
        raise SystemExit(f"Gufo binary not found: {gufo_binary} (run `nix build`, or on Windows build the windows-release preset)")
    reference_binary = args.reference_binary or config.data["reference"]["server"]
    revision, dirty = source_identity(root)
    from gufo.benchmarks import code_patch_id

    patch_id = code_patch_id(root, revision) if args.target == "gufo" else None
    fingerprint = load_fingerprint(None, gufo_binary)
    document = config.benchmarks_path.read_text(encoding="utf-8") if config.benchmarks_path.exists() else ""
    session = llm.Session(
        config, args.target, gufo_binary=gufo_binary, reference_binary=reference_binary,
        source={"revision": revision, "dirty": dirty, "buildMode": "windows-release" if sys.platform == "win32" else "nix-release"},
        fingerprint=fingerprint, log_dir=(args.log_dir if args.log_dir.is_absolute() else root / args.log_dir),
        document=document, todo_only=args.todo, drop_caches=args.drop_caches,
        repetitions=args.repetitions, fresh=args.fresh,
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


def parse_extension(value: str) -> dict[str, str]:
    """`NAME=VERSION@REVISION` as run.extension."""
    name, _, rest = value.partition("=")
    version, _, revision = rest.partition("@")
    if not (name and version and revision):
        raise SystemExit(f"--extension {value!r}: expected NAME=VERSION@REVISION")
    return {"name": name, "version": version, "revision": revision}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(_root(), args.model, args.config,
                         args.bench_dir.resolve() if args.bench_dir else None)
    if args.extension:
        config.__dict__["extension"] = parse_extension(args.extension)
    if args.artifacts_dir is not None:
        config.artifacts_override = args.artifacts_dir.resolve()
    parse_file_args(config, {role: getattr(args, role) for role in FILE_ROLES})
    if args.command == "tables":
        return cmd_tables(config)
    if args.command == "render":
        return cmd_render(config, args)
    if args.command == "declare":
        return cmd_declare(config, args)
    return cmd_run(config, args)
