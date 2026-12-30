"""Draw the release page's benchmark charts in the style of gufo.blog/benchmarks.

`draw` writes one overview of every clear gain and one chart per compared model.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from benchmark_gains import OVERVIEW, asset, change, gains, number, size

# The website's colors (src/styles/global.css) and its order of model colors.
PAPER, LINE, LINE_STRONG = "#f7f8f3", "#dcdfd5", "#c0c5b8"
INK, INK_2, INK_3, INK_4, FOREST = "#141714", "#3a3f3a", "#545a54", "#737a72", "#2f5d3a"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
WIDTH, MARGIN = 1080, 28
SANS, SEMIBOLD, BOLD, MONO, MONO_MEDIUM = "GufoSans400", "GufoSans600", "GufoSans700", "GufoMono400", "GufoMono500"
DASH = (0, (5, 4))

for _font in sorted((Path(__file__).parent / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_font))


class Page:
    """A canvas measured in pixels from the top left."""

    def __init__(self, height: float):
        self.fig = plt.figure(figsize=(WIDTH / 100, height / 100), facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def text(self, x, y, value, size=12.5, font=SANS, color=INK, align="left"):
        """Draw text on the baseline `y` and return its width."""
        # Fonts that lack a symbol, such as the arrow, borrow it from matplotlib's own.
        item = self.ax.text(x, y, value, fontsize=size * 0.72, family=[font, "DejaVu Sans"], color=color,
                            ha=align, va="baseline")
        box = item.get_window_extent(self.fig.canvas.get_renderer())
        return box.width * WIDTH / self.fig.bbox.width

    def width(self, value, size, font):
        """The width `text` would return, without drawing."""
        drawn = self.text(0, 0, value, size, font)
        self.ax.texts[-1].remove()
        return drawn

    def line(self, xs, ys, color, width=1.0, **style):
        self.ax.plot(xs, ys, color=color, lw=width * 0.72, solid_capstyle="round", solid_joinstyle="round", **style)

    def box(self, x, y, width, height, color, radius=3):
        self.ax.add_patch(FancyBboxPatch((x + radius, y + radius), max(width - 2 * radius, 0.1), height - 2 * radius,
                                         boxstyle=f"round,pad={radius}", fc=color, ec="none"))

    def save(self, path: Path) -> Path:
        self.fig.savefig(path, dpi=200, facecolor=PAPER)
        plt.close(self.fig)
        return path


def color_of(model: dict) -> str:
    return MODEL_COLORS[model["color"] % len(MODEL_COLORS)]


def pale(color: str) -> str:
    return matplotlib.colors.to_hex([0.45 * a + 0.55 * b for a, b in zip(
        matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(PAPER))])


def amounts(gain: dict) -> tuple[str, str]:
    """(the median gain, the range behind it with its context sizes)."""
    points, best = gain["points"], gain["best"]
    middle = change({**best, "gain": gain["median"]})
    if len(points) == 1:
        return middle, f"at {size(best)}" if size(best) else ""
    low, high = (f"{round(gain[k]['gain'])}".replace("-", "−") for k in ("least", "best"))
    where = f" between {size(points[0])} and {size(points[-1])}" if size(best) else ""
    return middle, (f"{low}%" if low == high else f"{low} to {high}%") + where


def label_width(page: Page, gain: dict) -> float:
    middle, spread = amounts(gain)
    return page.width(middle, 16, BOLD) + 8 + page.width(spread, 12.5, SANS)


def overview(models: list[dict], path: Path) -> Path | None:
    # Results of two machines get their own group below the model's other ones.
    shown = [(m, pair, [g for g in gains(m) if g["pair"] == pair])
             for m in models for pair in sorted({g["pair"] for g in gains(m)})]
    if not shown:
        return None
    row, gap = 34, 14
    # The line below the name of a model on two machines needs more room than one row.
    heights = [max(row * len(g), 42 if pair else 0) + gap for _, pair, g in shown]
    page = Page(100 + sum(heights) + 24)
    page.text(MARGIN, 42, "What got faster in this release", 24, BOLD)
    platforms = " and ".join(sorted({m["platform"] for m, _, _ in shown}))
    page.text(MARGIN, 66, f"Compared with the previous release, measured on {platforms}."
              + (" Text models run with their drafter." if any(m["drafter"] for m, _, _ in shown) else ""), color=INK_3)
    # The columns follow the longest model name, and the bars leave room for their labels.
    second = max(214, 68 + max(max(page.width(m["name"], 14.5, SEMIBOLD), page.width(pair, 11, SANS))
                               for m, pair, _ in shown))
    zero = second + 356
    scale = min(min(330, WIDTH - MARGIN - zero - 18 - label_width(page, g)) / g["best"]["gain"]
                for _, _, found in shown for g in found)
    page.text(second, 88, "Benchmark", 10.5, color=INK_4)
    page.text(zero - 8, 88, "Best case, before → now", 10.5, color=INK_4, align="right")
    page.text(zero + 8, 88, "Median gain, with the range across context sizes", 10.5, color=INK_4)
    y = 100
    for (model, pair, found), height in zip(shown, heights):
        color = color_of(model)
        page.line([MARGIN, WIDTH - MARGIN], [y, y], LINE)
        end = y + height
        y += gap / 2
        page.box(MARGIN, y + 10, 14, 14, color)
        page.text(52, y + 22.5, model["name"], 14.5, SEMIBOLD)
        if pair:
            page.text(52, y + 37, pair[0].upper() + pair[1:], 11, color=INK_3)
        for gain in found:
            best = gain["best"]
            page.text(second, y + 22, gain["label"], color=INK_2)
            where = f" at {size(best)}" if size(best) else ""
            page.text(zero - 8, y + 22, f"{number(best['old'])} → {number(best['new'])} {best['unit']}{where}", 11,
                      MONO, INK_4, "right")
            high, middle = (max(value * scale, 5) for value in (best["gain"], gain["median"]))
            if high - middle > 2:
                page.box(zero, y + 8, high, 18, pale(color))
            page.box(zero, y + 8, middle, 18, color)
            amount, spread = amounts(gain)
            x = zero + high + 10
            x += page.text(x, y + 23, amount, 16, BOLD, FOREST) + 8
            page.text(x, y + 23, spread, color=INK_2)
            y += row
        y = end
    page.line([zero, zero], [104, y - 4], LINE_STRONG)
    page.line([MARGIN, WIDTH - MARGIN], [y, y], LINE)
    return page.save(path)


def ticks(largest: float) -> list[float]:
    raw = largest / 4
    base = 10 ** math.floor(math.log10(raw))
    step = next(k * base for k in (1, 2, 2.5, 5, 10) if k * base >= raw)
    return [step * i for i in range(math.ceil(largest / step - 1e-9) + 1)]


def unit_label(point: dict) -> str:
    return point["unit"] if point["better"] == "higher" else f"{point['unit']}, lower is better"


def draw_curve(page: Page, x: float, y: float, benchmark: dict, color: str) -> None:
    points, axis = benchmark["curve"], benchmark["axis"]
    left, width, height, top = x + 46, WIDTH / 2 - 110, 165, y + 36
    users = axis == "concurrency"
    # "Decode, 8 users together" names the largest point; the curve shows all of them.
    name = re.sub(r"\d+ (users|requests)( together)?", r"several \1 together", benchmark["name"]) if users else benchmark["name"]
    page.text(x, y + 18, name[0].upper() + name[1:], 13, SEMIBOLD)
    page.text(left + width, y + 18, unit_label(points[0]), 11, color=INK_3, align="right")
    marks = ticks(max(max(p["old"], p["new"]) for p in points))
    xs = [left + 18 + i * (width - 36) / (len(points) - 1) for i in range(len(points))]

    def at(value: float) -> float:
        return top + height * (1 - value / marks[-1])

    for mark in marks:
        page.line([left, left + width], [at(mark)] * 2, LINE)
        page.text(left - 8, at(mark) + 4, f"{mark:,.0f}" if mark == int(mark) else f"{mark:g}", 11, MONO, INK_3, "right")
    for px, p in zip(xs, points):
        page.text(px, top + height + 18, str(p["params"][axis]) if users else size(p), 11, MONO, INK_3, "center")
    page.text(left + width / 2, top + height + 36, "Users at the same time" if users else "Context (tokens)", 11,
              color=INK_3, align="center")
    page.line(xs, [at(p["old"]) for p in points], INK_3, 1.6, ls=DASH)
    page.line(xs, [at(p["new"]) for p in points], color, 2)
    page.ax.scatter(xs, [at(p["new"]) for p in points], s=14, color=color, zorder=3)


def draw_bars(page: Page, x: float, y: float, benchmark: dict, color: str) -> None:
    points, width = benchmark["points"], WIDTH / 2 - 64
    page.text(x, y + 18, benchmark["name"], 13, SEMIBOLD)
    page.text(x + width, y + 18, unit_label(points[0]), 11, color=INK_3, align="right")
    indent = 52 if size(points[0]) else 0
    scale = (width - indent - 70) / max(max(p["old"], p["new"]) for p in points)
    for index, p in enumerate(points):
        top = y + 38 + 48 * index
        if indent:
            page.text(x, top + 19, size(p), 11, MONO, INK_3)
        for offset, value, fill, font, ink in ((0, p["old"], LINE_STRONG, MONO, INK_3),
                                               (17, p["new"], color, MONO_MEDIUM, INK)):
            length = max(value * scale, 6)
            page.box(x + indent, top + offset, length, 13, fill)
            page.text(x + indent + length + 8, top + offset + 11, number(value), 11, font, ink)


def model_chart(model: dict, path: Path) -> Path:
    color = color_of(model)
    curved = [len(b["curve"]) >= 3 for b in model["benchmarks"]]
    panels = list(zip(model["benchmarks"], curved))
    # Results of two machines start on a new row.
    groups = [[p for p in panels if bool(p[0]["pair"]) == pair] for pair in (False, True)]
    rows = [group[i:i + 2] for group in groups for i in range(0, len(group), 2)]
    heights = [max(262 if is_curve else 56 + 48 * len(b["points"]) for b, is_curve in row) for row in rows]
    page = Page(52 + sum(heights) + 8)
    page.text(MARGIN, 31, model["name"], 16, BOLD)
    for x, name, ink in ((WIDTH - 330, "Previous release", INK_3), (WIDTH - 170, "This release", color)):
        if any(curved):
            page.line([x, x + 24], [26, 26], ink, 1.6 if ink == INK_3 else 2, ls=DASH if ink == INK_3 else "-")
        else:
            page.box(x, 20, 24, 12, LINE_STRONG if ink == INK_3 else ink)
        page.text(x + 32, 30, name, 11, MONO, INK_2)
    y = 52
    for row, height in zip(rows, heights):
        for column, (benchmark, is_curve) in enumerate(row):
            (draw_curve if is_curve else draw_bars)(page, 34 + column * WIDTH / 2, y, benchmark, color)
        y += height
    return page.save(path)


def draw(models: list[dict], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [overview(models, directory / OVERVIEW), *(model_chart(m, directory / asset(m)) for m in models)]
    return [p for p in paths if p]
