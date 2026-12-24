"""SVG charts rendered from the tables in BENCHMARKS.md (an addition to the tables)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .config import BenchConfig, TableSpec
from .render import MARKER_RE, _number, layout_for, model_label, parse_table

# Categorical slots from the validated default palette: Gufo, reference, Gufo speculative.
COLORS = {"gufo": "#2a78d6", "reference": "#eb6834", "spec": "#1baf7a", "ref_spec": "#eda100",
          "tp2": "#8a4fc8"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
CHART_DIR = "artifacts/charts"
IMAGE_RE = r"\n\n!\[[^\]]*\]\(" + re.escape(CHART_DIR) + r"/{id}\.svg\)"


def _plt() -> Any:
    try:
        import matplotlib
    except ImportError as exception:  # pragma: no cover - environment dependent
        raise SystemExit("charts need matplotlib; enter `nix develop`") from exception
    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": TEXT,
        "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": GRID, "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "svg.hashsalt": "gufo-model-bench", "svg.fonttype": "none",
    })
    return plt


def _series(rows: dict[str, dict[str, str]], labels: list[str], header: str) -> list[float]:
    values = []
    for label in labels:
        value = _number(rows.get(label, {}).get(header))
        values.append(math.nan if value is None else value)
    return values


def _depth_ticks(labels: list[str]) -> list[str]:
    """Compact tick labels: 0, 4K, 8K, ... for depth tables."""
    out = []
    for label in labels:
        value = int(label.replace(",", ""))
        out.append(f"{value // 1024}K" if value >= 1024 and value % 1024 == 0 else str(value))
    return out


def _has_data(*series: list[float]) -> bool:
    return any(not math.isnan(v) for s in series for v in s)


def _finish_axes(ax: Any, labels: list[str], series: list[tuple[str, list[float], str]], ylabel: str,
                 ticks: list[str] | None = None) -> None:
    ax.set_xticks(range(len(labels)), ticks or labels)
    ax.set_ylabel(ylabel)
    top = max((v for _, values, _ in series for v in values if not math.isnan(v)), default=1.0)
    ax.set_ylim(0, top * 1.2)
    ax.grid(axis="x", visible=False)


def _lines(ax: Any, labels: list[str], series: list[tuple[str, list[float], str]], ylabel: str,
           ticks: list[str] | None = None) -> None:
    for name, values, color in series:
        points = [(i, v) for i, v in enumerate(values) if not math.isnan(v)]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=2, marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1, label=name)
    _finish_axes(ax, labels, series, ylabel, ticks)


def _bars(ax: Any, labels: list[str], series: list[tuple[str, list[float], str]], ylabel: str) -> None:
    width = 0.8 / len(series)
    for offset, (name, values, color) in enumerate(series):
        x = [i - 0.4 + width * (offset + 0.5) for i in range(len(labels))]
        ax.bar(x, values, width=width - 0.04, color=color,
               label=name, linewidth=0)
    _finish_axes(ax, labels, series, ylabel)


def chart_for(config: BenchConfig, table: TableSpec, rows: dict[str, dict[str, str]], path: Path) -> bool:
    """Write one SVG for a rendered table; return False when there is nothing to draw."""
    config = config.for_table(table)
    layout = layout_for(config, table)
    labels = layout.rows
    ref = config.reference_name
    spec_label = config.speculative.get("label", "")
    kind = table.kind
    title = f"{model_label(config, table)} · {table.spec.get('title', table.id)}"
    plt = _plt()

    if kind == "single" and table.workload_tables():
        workloads = table.workload_tables()
        panels = [("Prefill", "pp", "prefill tok/s")]
        panels += [(w.spec["label"].capitalize(), f"tg {w.spec['label']}", "generation tok/s")
                   for w in workloads]
        matched_mode = config.reference_speculative
        series = [
            (_series(rows, labels, f"Gufo {metric}"),
             _series(rows, labels, f"{ref if matched_mode or metric == 'pp' else ref + ' AR'} {metric}"))
            for _, metric, _ in panels
        ]
        if not any(_has_data(g, r) for g, r in series):
            return False
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.2), squeeze=False)
        for ax, (panel, _, unit), (g, r) in zip(axes[0], panels, series):
            _lines(ax, labels, [("Gufo", g, COLORS["spec"]),
                               (ref if matched_mode else f"{ref} AR", r, COLORS["ref_spec"])],
                   unit, _depth_ticks(labels))
            ax.set_title(panel)
            ax.set_xlabel("context depth (tokens)")
            ax.legend(loc="lower left")
            if not _has_data(g, r):
                ax.text(0.5, 0.5, "TODO", transform=ax.transAxes, ha="center")
    elif kind == "single":
        gp, gt = (_series(rows, labels, h) for h in ("Gufo pp", "Gufo tg"))
        if not _has_data(gp, gt):
            return False
        matched_mode = not table.speculative or config.reference_speculative
        rp = _series(rows, labels, f"{ref} pp") if matched_mode else [math.nan] * len(labels)
        rt = _series(rows, labels, f"{ref} tg" if matched_mode else f"{ref} AR tg")
        reference_name = ref if matched_mode else f"{ref} AR"
        g_color, r_color = (COLORS["spec"], COLORS["ref_spec"]) if table.speculative else (COLORS["gufo"], COLORS["reference"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
        ticks = _depth_ticks(labels)
        _lines(a1, labels, [("Gufo", gp, g_color), (reference_name, rp, r_color)], "prefill tok/s", ticks)
        _lines(a2, labels, [("Gufo", gt, g_color), (reference_name, rt, r_color)], "generation tok/s", ticks)
        a1.set_xlabel("context depth (tokens)")
        a2.set_xlabel("context depth (tokens)")
        a1.legend(loc="lower left")
    elif kind == "multi" and table.workload_tables():
        workloads = table.workload_tables()
        if not any(_has_data(_series(rows, labels, f"Gufo {w.spec['label']}")) for w in workloads):
            return False
        fig, axes = plt.subplots(1, len(workloads), figsize=(4.5 * len(workloads), 3.2), squeeze=False)
        for ax, workload in zip(axes[0], workloads):
            label = workload.spec["label"]
            g, r = (_series(rows, labels, f"{engine} {label}") for engine in ("Gufo", ref))
            _bars(ax, labels, [("Gufo", g, COLORS["spec"]), (ref, r, COLORS["ref_spec"])],
                  "sum of request decode tok/s")
            ax.set_title(label.capitalize())
            ax.set_xlabel("concurrent users")
            ax.legend(loc="upper left")
            if not _has_data(g, r):
                ax.text(0.5, 0.5, "TODO", transform=ax.transAxes, ha="center")
    elif kind == "multi":
        modes = table.spec.get("modes", ["ar"])
        if len(modes) == 1:
            g, r = (_series(rows, labels, c.header) for c in layout.columns[1:3])
            if not _has_data(g):
                return False
            colors = ("gufo", "reference") if modes[0] == "ar" else ("spec", "ref_spec")
            series = [(layout.columns[1].header, g, COLORS[colors[0]]),
                      (layout.columns[2].header, r, COLORS[colors[1]])]
        else:
            ga, ra, gs = (_series(rows, labels, h) for h in ("Gufo AR", f"{ref} AR", f"Gufo {spec_label}"))
            if not _has_data(ga, gs):
                return False
            series = [("Gufo AR", ga, COLORS["gufo"]), (f"{ref} AR", ra, COLORS["reference"]),
                      (f"Gufo {spec_label}", gs, COLORS["spec"])]
            if config.reference_speculative:
                series.append((f"{ref} {spec_label}", _series(rows, labels, f"{ref} {spec_label}"), COLORS["ref_spec"]))
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        _bars(ax, labels, series, "sum of request decode tok/s")
        ax.set_xlabel("concurrent users")
        ax.legend(loc="upper left")
    elif kind in ("loading", "memory", "image-encoder"):
        unit_header = {"loading": "ready", "memory": "GiB", "image-encoder": "ms"}[kind]
        g, r = _series(rows, labels, f"Gufo {unit_header}"), _series(rows, labels, f"{ref} {unit_header}")
        if not _has_data(g):
            return False
        unit = {"loading": "seconds to ready", "memory": "GiB", "image-encoder": "encode ms"}[kind]
        fig, ax = plt.subplots(figsize=(max(4, 1.6 * len(labels) + 2), 3.0))
        _bars(ax, labels, [("Gufo", g, COLORS["gufo"]), (ref, r, COLORS["reference"])], unit)
        ax.legend(loc="upper right")
    else:
        return False

    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return True


def render_charts(config: BenchConfig, document: str, only: set[str] | None = None) -> tuple[str, list[str]]:
    """Draw charts for rendered tables and place an image line after each table."""
    from .tp2 import Q8_LABEL, chart_q8, chart_rdma, tables as rdma_tables

    RDMA_TABLES = list(rdma_tables(config))

    known = {t.id: t for t in config.tables() if not t.generic}
    written: list[str] = []
    chart_dir = config.model_dir / CHART_DIR
    tables = {m.group("id"): parse_table(m.group("body")) for m in MARKER_RE.finditer(document)}

    def replace(match: re.Match[str]) -> str:
        table_id = match.group("id")
        block = match.group(0)
        # A pair measured only on another platform (`<id>@<platform-slug>`) keeps its chart.
        base = table_id.partition("@")[0]
        rdma_id = base if base in RDMA_TABLES and base not in tables else table_id
        if table_id == "tp2-q8" and (not only or table_id in only):
            path = chart_dir / f"{table_id}.svg"
            if chart_q8(config, tables[table_id], path):
                written.append(table_id)
                return block + f"\n\n![{Q8_LABEL}]({CHART_DIR}/{table_id}.svg)"
            return block
        if rdma_id in RDMA_TABLES and (not only or rdma_id in only):
            path = chart_dir / f"{rdma_id}.svg"
            title = chart_rdma(config, rdma_id, tables[table_id], path)
            if title:
                written.append(rdma_id)
                return block + f"\n\n![{title}]({CHART_DIR}/{rdma_id}.svg)"
            return block
        if table_id not in known or (only and table_id not in only):
            return block
        path = chart_dir / f"{table_id}.svg"
        if chart_for(config, known[table_id], parse_table(match.group("body")), path):
            written.append(table_id)
            return block + f"\n\n![{known[table_id].spec.get('title', table_id)}]({CHART_DIR}/{table_id}.svg)"
        return block

    # Replace only selected charts; untouched table links must survive a partial render.
    for table_id in [*known, *RDMA_TABLES]:
        if not only or table_id in only:
            document = re.sub(IMAGE_RE.format(id=re.escape(table_id)), "", document)
    return MARKER_RE.sub(replace, document), written
