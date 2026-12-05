"""Benchmark charts (PNG, matplotlib Agg) from summary.json + raw rows. Nothing here calls a model.

Colours: validated categorical slots 1-3 (blue, orange, aqua) + a dark amber for baseline_medium (P8; the 4 colours
pass the all-pairs validator on white), fixed per mode, never by rank. Oracle = neutral
grey hollow marker (it is computed from recorded rows, not a system we ran). Every mark is directly labelled
(orange is below 3:1 contrast on white, so colour never carries identity alone). Mock runs say MOCK in every title.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from neuroroute.benchmark.metrics import CATEGORIES, COST_LABEL  # noqa: E402
from neuroroute.benchmark.runner import latest_rows, read_rows  # noqa: E402

MODE_COLORS = {"adaptive": "#257de0", "adaptive_memory": "#1a9e77", "baseline_strong": "#f47230", "baseline_medium": "#8a5a00",
               "baseline_small": "#00b894"}
ORACLE = "#666666"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def _style(ax, title: str, mock: bool) -> None:
    ax.set_title(("MOCK DATA - not real results\n" if mock else "") + title, color=TEXT, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _ok_rows(out_dir: Path, modes: list[str], paired: set[str]) -> list[dict]:
    return [r for (c, m), r in latest_rows(read_rows(out_dir)).items()
            if r["status"] == "ok" and m in modes and c in paired]


_LABEL_SPOTS = [((9, -4), "left"), ((-9, -4), "right"), ((0, 10), "center"), ((0, -17), "center"),
                ((9, -16), "left"), ((9, 8), "left"), ((-9, -16), "right"), ((-9, 8), "right"),
                ((0, 22), "center"), ((0, -29), "center")]


def _place_labels(fig, ax, points) -> None:
    """Label every point; each label takes the first spot (right, left, above, below, then the diagonals and farther
    above/below) whose box overlaps no other label and no other point. Falls back to the right-hand spot."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # points (almost) on top of each other share ONE label ("oracle / adaptive 100%"), so no label can sit next to
    # the wrong marker
    groups: list[list[tuple]] = []
    for p in points:
        pp = ax.transData.transform(p[:2])
        g = next((g for g in groups if abs(ax.transData.transform(g[0][:2]) - pp).max() < 12), None)
        (g.append(p) if g else groups.append([p]))
    points = [(g[0][0], g[0][1], " / ".join(q[2] for q in g)) for g in groups]
    marker_boxes = []
    for x, y, _ in points:
        px, py = ax.transData.transform((x, y))
        marker_boxes.append((px - 7, py - 7, px + 7, py + 7))
    placed = []
    for i, (x, y, mode) in enumerate(points):
        others = [b for j, b in enumerate(marker_boxes) if j != i] + placed
        for k, ((dx, dy), ha) in enumerate(_LABEL_SPOTS):
            # labels moved away from the marker get a thin leader line, so they can't be read as a neighbour's
            leader = {"arrowstyle": "-", "color": TEXT2, "linewidth": 0.6, "shrinkA": 1, "shrinkB": 6} if k >= 4 else None
            t = ax.annotate(f"{mode}  {y:.0f}%", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            color=TEXT, fontsize=9, arrowprops=leader)
            t.update_positions(renderer)
            bb = Text.get_window_extent(t, renderer)      # the text only (an annotation's extent includes its line)
            box = (bb.x0 - 2, bb.y0 - 2, bb.x1 + 2, bb.y1 + 2)
            if not any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in others):
                placed.append(box)
                break
            t.remove()
        else:
            ax.annotate(f"{mode}  {y:.0f}%", (x, y), xytext=_LABEL_SPOTS[0][0], textcoords="offset points",
                        ha="left", color=TEXT, fontsize=9)


def accuracy_vs_cost(s: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    points = sorted(((m["avg_estimated_cost_usd"] * 1000, 100 * m["accuracy"], mode)
                     for mode, m in s["metrics"].items()
                     if m.get("accuracy") is not None and m.get("avg_estimated_cost_usd") is not None))
    for x, y, mode in points:
        if mode == "oracle":
            ax.scatter([x], [y], s=90, facecolors="none", edgecolors=ORACLE, linewidths=2, zorder=3)
        else:
            ax.scatter([x], [y], s=90, color=MODE_COLORS[mode], edgecolors="white", linewidths=2, zorder=3)
    ax.set_xlabel(f"average {COST_LABEL} (USD per 1,000 requests)", color=TEXT2, fontsize=9)
    ax.set_ylabel("accuracy (%)", color=TEXT2, fontsize=9)
    ax.set_ylim(-12, 108)              # room for labels below points near 0%
    top = max([(v.get("avg_estimated_cost_usd") or 0) for v in s["metrics"].values()] + [0]) * 1000
    ax.set_xlim(0, top * 1.3 if top else 1)
    _style(ax, f"Accuracy vs cost, {s['paired_cases']} cases (hollow = oracle, computed)", s["mock"])
    fig.tight_layout()
    _place_labels(fig, ax, points)
    fig.savefig(path)
    plt.close(fig)


def latency_box(s: dict, rows: list[dict], path: Path) -> None:
    modes = [m for m in s["modes"] if m in MODE_COLORS]
    data = [[r["latency_ms"] / 1000 for r in rows if r["mode"] == m] for m in modes]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=True,
                    medianprops={"color": TEXT, "linewidth": 2}, flierprops={"markersize": 4, "alpha": 0.6})
    ax.set_xticks(range(1, len(modes) + 1), [m.replace("baseline_", "fixed ") for m in modes])
    for patch, m in zip(bp["boxes"], modes):
        patch.set_facecolor(MODE_COLORS[m])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    for i, (m, d) in enumerate(zip(modes, data), 1):
        p50 = s["metrics"][m]["p50_latency_ms"]
        p95 = s["metrics"][m]["p95_latency_ms"]
        if p50 is not None:
            def fmt(v: float) -> str:
                return f"{v / 1000:.1f}s" if p95 >= 1000 else f"{v:.0f}ms"
            ax.annotate(f"p50 {fmt(p50)}\np95 {fmt(p95)}", (i + 0.3, p50 / 1000), fontsize=8, color=TEXT2)
    ax.set_ylabel("end-to-end latency (s)", color=TEXT2, fontsize=9)
    ax.set_ylim(bottom=0)
    _style(ax, "Latency by mode", s["mock"])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cost_by_category(s: dict, path: Path) -> None:
    modes = [m for m in s["modes"] if m in MODE_COLORS]
    cats = [c for c in CATEGORIES if any(c in s["metrics"][m]["per_category"] for m in modes)]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    width = 0.8 / max(len(modes), 1)
    for j, m in enumerate(modes):
        vals = [((s["metrics"][m]["per_category"].get(c) or {}).get("avg_estimated_cost_usd") or 0) * 1000
                for c in cats]
        xs = [i + (j - (len(modes) - 1) / 2) * width for i in range(len(cats))]
        ax.bar(xs, vals, width=width, color=MODE_COLORS[m], edgecolor="white", linewidth=2, label=m)
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylabel(f"average {COST_LABEL}\n(USD per 1,000 requests)", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax, "Cost by category", s["mock"])
    ax.grid(False, axis="x")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


ESC_STATES = ["not escalated", "escalated: fixed the answer", "escalated: unnecessary (first answer was right)",
              "escalated: still wrong", "escalation refused (budget)"]


def escalation_state(r: dict) -> str:
    if r.get("escalation_refused"):
        return ESC_STATES[4]
    if not r.get("escalated"):
        return ESC_STATES[0]
    if r.get("pre_escalation_correct") is True:
        return ESC_STATES[2]
    return ESC_STATES[1] if r.get("correct") else ESC_STATES[3]


def escalation_breakdown(s: dict, rows: list[dict], path: Path) -> None:
    adaptive = [r for r in rows if r["mode"] == "adaptive"]
    counts = [sum(1 for r in adaptive if escalation_state(r) == st) for st in ESC_STATES]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ys = list(range(len(ESC_STATES)))[::-1]
    ax.barh(ys, counts, color=MODE_COLORS["adaptive"], height=0.6, edgecolor="white", linewidth=2)
    for y, n in zip(ys, counts):
        ax.annotate(str(n), (n, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ys, ESC_STATES)
    ax.set_xlabel(f"adaptive requests (of {len(adaptive)})", color=TEXT2, fontsize=9)
    _style(ax, "Escalation breakdown (adaptive)", s["mock"])
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_charts(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    paired = {c for c, _ in latest_rows(read_rows(out_dir))} - set(s["excluded_cases"])
    rows = _ok_rows(out_dir, s["modes"], paired)
    charts = out_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    paths = [charts / "accuracy_vs_cost.png", charts / "latency_by_mode.png", charts / "cost_by_category.png"]
    accuracy_vs_cost(s, paths[0])
    latency_box(s, rows, paths[1])
    cost_by_category(s, paths[2])
    if "adaptive" in s["modes"]:
        paths.append(charts / "escalation_breakdown.png")
        escalation_breakdown(s, rows, paths[3])
    return paths
