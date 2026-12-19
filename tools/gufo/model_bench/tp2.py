"""Gufo on one host against Gufo on two hosts over RDMA (TP=2).

A pair's runs of the published tables (`run --tp-peer-host`) store their
results in the `<table>-tp2` suites of benchmarks.json, as the target `gufo-tp2`, or
`gufo-tp2-q8` for the Q8 model (`--artifact-target`). These tables compare
them only with a one-host run of the same build (`--artifact-target
gufo-onehost`): the published one-host rows come from another build and date.
The Q8 table has no one-host counterpart, because the Q8 model does not fit
one host.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import store
from .artifacts import TP2_TARGET
from .config import BenchConfig, TableSpec
from .render import TODO, _depth_label, _fmt, _fmt_stat, _number, _serving_rate, gain, model_label

TP2 = TP2_TARGET
TP2_Q8 = "gufo-tp2-q8"
ONE_HOST = "gufo-onehost"
Q8_TABLES = ("tp2-q8", "tp2-q8-multi")
# Readers know the link, not the parallelism scheme: tables and charts say RDMA.
RDMA = "Gufo RDMA"
Q8_LABEL = "Flash-Next Q8 RDMA"
NONE = "—"


def drafter_table(config: BenchConfig, kind: str) -> str:
    """bench.json's drafter table of `kind` (single, multi) that a pair runs: `<kind>-drafter-<d>` for
    `tp2_drafter` d (a pair refuses DFlash2, so Flash-Next pairs run MTP), else the first drafter table."""
    tables = config.data.get("tables", {})
    pair = config.data.get("tp2_drafter")
    if pair and f"{kind}-drafter-{pair}" in tables:
        return f"{kind}-drafter-{pair}"
    return next((key for key in tables
                 if key == f"{kind}-drafter" or key.startswith(f"{kind}-drafter-")), f"{kind}-drafter")


def _drafter_config(config: BenchConfig) -> BenchConfig:
    """The config as the pair's drafter tables measure it (their `drafters` block)."""
    key = drafter_table(config, "single")
    spec = config.data.get("tables", {}).get(key)
    return config if spec is None else config.for_table(TableSpec(key, key, None, spec))


def _model_label(config: BenchConfig, table: TableSpec) -> str:
    """The table's model label, with bench.json's `model.tp2_label` when the pair serves other weights."""
    label = model_label(config, table)
    model = config.data.get("model", {})
    return label.replace(model["label"], model["tp2_label"], 1) if model.get("tp2_label") else label


def tables(config: BenchConfig) -> dict[str, str | None]:
    """The TP=2 table ids of a model and the one-host table each compares (None: the Q8 tables)."""
    single, multi = drafter_table(config, "single"), drafter_table(config, "multi")
    return {"single-ar-tp2": "single-ar", f"{single}-tp2": single, "multi-ar-tp2": "multi-ar",
            f"{multi}-tp2": multi, **dict.fromkeys(Q8_TABLES)}


def depths(table: TableSpec) -> list[int]:
    """TP2's depths: some of one host's, then deeper ones only two hosts hold."""
    return [int(d) for d in table.spec.get("tp2_depths", table.spec["depths"])]


def _one_host_depth(table: TableSpec, depth: int, *reports: dict[str, Any] | None) -> bool:
    """Whether one host measures `depth`: a depth of its table that no one-host report marks unavailable."""
    return depth in table.spec["depths"] and not any(
        "unavailable" in ((report or {}).get("rows", {}).get(str(depth)) or {}) for report in reports)


def _one_host(config: BenchConfig, table: TableSpec, mode: str | None = None) -> dict[str, Any] | None:
    """The same build on one host."""
    return store.legacy_artifact(config, table, ONE_HOST, mode)


def _stat(report: dict[str, Any] | None, depth: int, key: str) -> str | None:
    return _fmt_stat((report or {}).get("rows", {}).get(str(depth)), key)


def _rate(report: dict[str, Any] | None, users: int) -> str | None:
    value = _serving_rate(report, users)
    return None if value is None else _fmt(value)


def _best(values: list[str | None]) -> str | None:
    return max((v for v in values if _number(v) is not None), key=_number, default=None)


def _pair(one: str | None, two: str | None, one_host: bool = True) -> list[str]:
    if not one_host:
        return [NONE, two or TODO, NONE]
    one, two = one or TODO, two or TODO
    return [one, two, gain(_number(two), _number(one), "higher")]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---:"] * len(header)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def render_table(config: BenchConfig, table_id: str) -> str:
    config = _drafter_config(config)
    single, multi = drafter_table(config, "single"), drafter_table(config, "multi")
    if table_id == "single-ar-tp2":
        base = config.table("single-ar")
        one, two = _one_host(config, base), store.legacy_artifact(config, base, TP2)
        header = [f"{_model_label(config, base)}<br>Depth (tokens)",
                  "Gufo pp (tok/s)", f"{RDMA} pp (tok/s)", "Gain",
                  "Gufo tg (tok/s)", f"{RDMA} tg (tok/s)", "Gain"]
        rows = [[_depth_label(d), *_pair(_stat(one, d, "pp"), _stat(two, d, "pp"), _one_host_depth(base, d, one)),
                 *_pair(_stat(one, d, "tg"), _stat(two, d, "tg"), _one_host_depth(base, d, one))]
                for d in depths(base)]
        return _table(header, rows)
    if table_id == f"{single}-tp2":
        base = config.table(single)
        workloads = base.workload_tables()
        reports = [(_one_host(config, w), store.legacy_artifact(config, w, TP2))
                   for w in workloads]
        header = [f"{_model_label(config, base)}<br>Depth (tokens)",
                  "Gufo pp (tok/s)", f"{RDMA} pp (tok/s)", "Gain pp"]
        for workload in workloads:
            label = workload.spec["label"]
            header += [f"Gufo tg {label} (tok/s)", f"{RDMA} tg {label} (tok/s)", f"Gain {label}"]
        rows = []
        for depth in depths(base):
            one_host = _one_host_depth(base, depth, *(one for one, _ in reports))
            row = [_depth_label(depth),
                   *_pair(_best([_stat(one, depth, "pp") for one, _ in reports]),
                          _best([_stat(two, depth, "pp") for _, two in reports]), one_host)]
            for one, two in reports:
                row += _pair(_stat(one, depth, "tg"), _stat(two, depth, "tg"), one_host)
            rows.append(row)
        return _table(header, rows)
    if table_id == "multi-ar-tp2":
        base = config.table("multi-ar")
        one, two = _one_host(config, base, "ar"), store.legacy_artifact(config, base, TP2, "ar")
        header = [f"{_model_label(config, base)}<br>Users",
                  "Gufo AR (tok/s)", f"{RDMA} AR (tok/s)", "Gain"]
        rows = [[str(c), *_pair(_rate(one, c), _rate(two, c))] for c in base.spec["concurrency"]]
        return _table(header, rows)
    if table_id == f"{multi}-tp2":
        base = config.table(multi)
        mode = config.speculative["mode"]
        workloads = base.workload_tables()
        reports = [(_one_host(config, w, mode), store.legacy_artifact(config, w, TP2, mode))
                   for w in workloads]
        header = [f"{_model_label(config, base)}<br>Users"]
        for workload in workloads:
            label = workload.spec["label"]
            header += [f"Gufo {label} (tok/s)", f"{RDMA} {label} (tok/s)", "Gain"]
        rows = []
        for users in base.spec["concurrency"]:
            row = [str(users)]
            for one, two in reports:
                row += _pair(_rate(one, users), _rate(two, users))
            rows.append(row)
        return _table(header, rows)
    if table_id == "tp2-q8":
        ar = config.table("single-ar")
        workloads = config.table(single).workload_tables()
        ar_report = store.legacy_artifact(config, ar, TP2_Q8)
        mtp_reports = [store.legacy_artifact(config, w, TP2_Q8) for w in workloads]
        spec = config.speculative["label"]
        header = [f"{Q8_LABEL}<br>Depth (tokens)", "pp (tok/s)", "tg AR (tok/s)"]
        header += [f"tg {spec} {w.spec['label']} (tok/s)" for w in workloads]
        rows = []
        for depth in depths(ar):
            cells = [_stat(ar_report, depth, "pp"), _stat(ar_report, depth, "tg")]
            cells += [_stat(report, depth, "tg") for report in mtp_reports]
            rows.append([_depth_label(depth), *(cell or TODO for cell in cells)])
        return _table(header, rows)
    if table_id == "tp2-q8-multi":
        ar = config.table("multi-ar")
        workloads = config.table(multi).workload_tables()
        mode = config.speculative["mode"]
        reports = [store.legacy_artifact(config, ar, TP2_Q8, "ar")]
        reports += [store.legacy_artifact(config, w, TP2_Q8, mode) for w in workloads]
        spec = config.speculative["label"]
        header = [f"{Q8_LABEL}<br>Users", "AR (tok/s)"]
        header += [f"{spec} {w.spec['label']} (tok/s)" for w in workloads]
        rows = [[str(users), *(_rate(report, users) or TODO for report in reports)]
                for users in ar.spec["concurrency"]]
        return _table(header, rows)
    raise SystemExit(f"no TP2 renderer for table {table_id}")


ONE_HOST_LABEL = "Gufo (1 host)"


def chart_rdma(config: BenchConfig, table_id: str, rows: dict[str, dict[str, str]], path: Path) -> str | None:
    """One host against RDMA, both from the same build: a panel per compared metric.

    Returns the chart's title, or None when there is nothing to draw."""
    if table_id == "tp2-q8":
        return Q8_LABEL if chart_q8(config, rows, path) else None
    if table_id == "tp2-q8-multi":
        return f"{Q8_LABEL}, multiple users" if chart_q8_multi(rows, path) else None
    from .charts import COLORS, TEXT, _bars, _depth_ticks, _has_data, _lines, _plt, _series

    base = config.table(tables(config)[table_id])
    labels = list(rows)
    headers = next(iter(rows.values()), {})
    metrics = [h[len(RDMA) + 1:] for h in headers if h.startswith(f"{RDMA} ")]
    panels = [(m, _series(rows, labels, f"Gufo {m}"), _series(rows, labels, f"{RDMA} {m}")) for m in metrics]
    if not any(_has_data(two) for _, _, two in panels):
        return None
    single = base.kind == "single"
    plt = _plt()
    width = max(3.6, 0.45 * len(labels) + 1.6) if single else 4.5
    fig, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), 3.2), squeeze=False)
    for ax, (metric, one, two) in zip(axes[0], panels):
        series = [(ONE_HOST_LABEL, one, COLORS["gufo"]), (RDMA, two, COLORS["tp2"])]
        if single:
            unit = "prefill tok/s" if metric == "pp" else "generation tok/s"
            _lines(ax, labels, series, unit, _depth_ticks(labels))
            ax.set_title("Prefill" if metric == "pp" else f"Generation{metric[2:] and ', ' + metric[3:]}")
            ax.set_xlabel("context depth (tokens)")
            ax.legend(loc="lower left")
        else:
            _bars(ax, labels, series, "sum of request decode tok/s")
            ax.set_title(metric if metric.isupper() else metric.capitalize())
            ax.set_xlabel("concurrent users")
            ax.legend(loc="upper left")
    title = f"{_model_label(config, base)} · {base.spec.get('title', base.id)} · one host and RDMA"
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return f"{base.spec.get('title', base.id)}, one host and RDMA"


def chart_q8(config: BenchConfig, rows: dict[str, dict[str, str]], path: Path) -> bool:
    """Prefill on the left axis and generation on the right, over depth."""
    from .charts import COLORS, SURFACE, TEXT, TEXT_SECONDARY, _depth_ticks, _has_data, _plt, _series

    config = _drafter_config(config)
    labels = [_depth_label(d) for d in depths(config.table("single-ar"))]
    spec = config.speculative["label"]
    workloads = config.table(drafter_table(config, "single")).workload_tables()
    pp = _series(rows, labels, "pp")
    generation = [("tg AR", _series(rows, labels, "tg AR"), COLORS["gufo"])]
    shades = [COLORS["spec"], COLORS["ref_spec"]]
    for workload, color in zip(workloads, shades):
        name = f"tg {spec} {workload.spec['label']}"
        generation.append((name, _series(rows, labels, name), color))
    if not _has_data(pp, *(values for _, values, _ in generation)):
        return False
    plt = _plt()
    fig, left = plt.subplots(figsize=(8, 3.4))
    right = left.twinx()
    right.spines["right"].set_visible(True)
    right.grid(False)
    x = range(len(labels))

    def draw(ax: Any, name: str, values: list[float], color: str, style: str) -> None:
        points = [(i, v) for i, v in zip(x, values) if not math.isnan(v)]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=2,
                linestyle=style, marker="o", markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1, label=name)

    draw(left, "pp", pp, COLORS["tp2"], "--")
    for name, values, color in generation:
        draw(right, name, values, color, "-")
    for ax, values, unit in ((left, [pp], "prefill tok/s"),
                             (right, [v for _, v, _ in generation], "generation tok/s")):
        top = max((v for s in values for v in s if not math.isnan(v)), default=1.0)
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel(unit, color=TEXT_SECONDARY)
    left.set_xticks(list(x), _depth_ticks(labels))
    left.set_xlabel("context depth (tokens)")
    left.grid(axis="x", visible=False)
    handles = [h for ax in (left, right) for h in ax.get_legend_handles_labels()[0]]
    names = [n for ax in (left, right) for n in ax.get_legend_handles_labels()[1]]
    left.legend(handles, names, loc="lower left", ncol=2)
    fig.suptitle(f"{Q8_LABEL} · single user", x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return True


def chart_q8_multi(rows: dict[str, dict[str, str]], path: Path) -> bool:
    """Summed decode rates by concurrent users, one bar per mode."""
    from .charts import COLORS, TEXT, _bars, _has_data, _plt, _series

    labels = list(rows)
    headers = list(next(iter(rows.values()), {}))
    colors = [COLORS["gufo"], COLORS["spec"], COLORS["ref_spec"]]
    series = [(h, _series(rows, labels, h), color) for h, color in zip(headers, colors)]
    if not _has_data(*(values for _, values, _ in series)):
        return False
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _bars(ax, labels, series, "sum of request decode tok/s")
    ax.set_xlabel("concurrent users")
    ax.legend(loc="upper left")
    fig.suptitle(f"{Q8_LABEL} · multiple users", x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return True
