"""Benchmark charts (Altair, ships with Streamlit) drawn in the dashboard's design system:
same fonts and palette as the rest of the app, hairline axes, no default Altair look.

Colour follows the entity: NeuroRoute = accent blue, fixed strong = rose, fixed small = teal (the logo's tier
colours), fixed medium = amber (P8; light #8A5A00 / dark #C08D12, validated all-pairs with the other three).
The three original colours were checked with a colour-blind validator; teal vs rose is in the 6-8 dE "floor" band in
light mode, so every chart also names each mode directly (axis labels, point labels, legend) - colour is never
the only cue.
"""
from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

from dashboard.components.brand import PALETTES

# chart-only steps of the tier hues (validated: lightness band, chroma, CVD, contrast on the card surface)
MODE_COLORS = {
    "light": {"adaptive": "#2D5BFF", "baseline_strong": "#E0446A", "baseline_medium": "#8A5A00",
              "baseline_small": "#0A8A7A"},
    "dark": {"adaptive": "#4C7DFF", "baseline_strong": "#FB5C86", "baseline_medium": "#C08D12",
             "baseline_small": "#12A594"},
}
MODES = ("adaptive", "baseline_strong", "baseline_medium", "baseline_small")
LABELS = {"adaptive": "NeuroRoute", "baseline_strong": "Fixed · strong", "baseline_medium": "Fixed · medium",
          "baseline_small": "Fixed · small"}
MONO = "JetBrains Mono, ui-monospace, Menlo, monospace"
SERIF = "Newsreader, Georgia, serif"
HEIGHT = 280


def _pal(theme: str) -> dict[str, str]:
    return PALETTES["dark" if theme == "dark" else "light"]


def _mode_scale(theme: str) -> alt.Scale:
    c = MODE_COLORS["dark" if theme == "dark" else "light"]
    return alt.Scale(domain=[LABELS[m] for m in MODES], range=[c[m] for m in MODES])


def _style(chart: alt.Chart, theme: str) -> alt.Chart:
    p = _pal(theme)
    return (chart.properties(height=HEIGHT, background="transparent", padding={"left": 4, "right": 12, "top": 8, "bottom": 4})
            .configure_view(stroke=None)
            .configure_axis(labelFont=MONO, labelFontSize=11, labelColor=p["muted"], titleFont=MONO, titleFontSize=10,
                            titleFontWeight=700, titleColor=p["muted"], titlePadding=10, domainColor=p["line"],
                            domainWidth=1, tickColor=p["line"], tickSize=4, gridColor=p["hair"], gridWidth=1,
                            gridDash=[2, 3], labelPadding=6)
            .configure_legend(labelFont=MONO, labelFontSize=11, labelColor=p["ink"], titleFont=MONO, symbolSize=90,
                              orient="top", direction="horizontal", title=None, symbolType="square", padding=0,
                              offset=10)
            .configure_text(font=MONO, fontSize=11, color=p["ink"]))


def _usd_axis(title: str) -> alt.Axis:
    return alt.Axis(title=title, format="$.5f")


def accuracy_vs_cost(points: list[dict[str, Any]], theme: str) -> alt.Chart:
    """One labelled point per mode; the oracle as a hollow point."""
    p = _pal(theme)
    df = pd.DataFrame(points)
    df["acc_pct"] = df["accuracy"] * 100
    lo = max(0.0, (df["acc_pct"].min() - 6) // 5 * 5)
    hi = min(100.0, df["acc_pct"].max() + 3)
    span = df["avg_cost"].max() - df["avg_cost"].min()
    x = alt.X("avg_cost:Q", axis=_usd_axis("AVG EST. COST PER REQUEST (USD)"),
              scale=alt.Scale(zero=False, nice=False, domain=[max(0.0, df["avg_cost"].min() - span * 0.25),
                                                              df["avg_cost"].max() + span * 0.45]))
    y = alt.Y("acc_pct:Q", title="ACCURACY (%)", scale=alt.Scale(domain=[lo, hi]))
    tip = [alt.Tooltip("label:N", title="mode"), alt.Tooltip("acc_pct:Q", title="accuracy %", format=".1f"),
           alt.Tooltip("avg_cost:Q", title="avg est. cost", format="$.6f")]
    base = alt.Chart(df).encode(x=x, y=y, tooltip=tip)
    filled = base.transform_filter("!datum.hollow").mark_point(filled=True, size=190, opacity=1, shape="circle",
                                                                 stroke=p["bg2"], strokeWidth=2).encode(
        color=alt.Color("label:N", scale=_mode_scale(theme), legend=None))
    hollow = base.transform_filter("datum.hollow").mark_point(filled=False, size=190, strokeWidth=2,
                                                                 color=p["ink"], strokeDash=[3, 2])
    labels = base.mark_text(align="left", dx=12, dy=-10, fontWeight=700).encode(text="label:N")
    return _style(alt.layer(filled, hollow, labels), theme)


def latency_distribution(points: list[dict[str, Any]], theme: str) -> alt.Chart:
    """Every request as a thin tick (log scale), the median as a bold bar; one row per mode, named on the axis."""
    p = _pal(theme)
    df = pd.DataFrame(points)
    order = [LABELS[m] for m in MODES]
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelFontWeight=700, labelColor=p["ink"], ticks=False,
                                                               domain=False, labelPadding=10))
    x = alt.X("latency_s:Q", title="LATENCY PER REQUEST (S, LOG SCALE)", scale=alt.Scale(type="log", nice=False),
              axis=alt.Axis(values=[0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100], format="~g"))
    ticks = alt.Chart(df).mark_tick(thickness=2, size=26, opacity=0.5).encode(
        x=x, y=y, color=alt.Color("label:N", scale=_mode_scale(theme), legend=None),
        tooltip=[alt.Tooltip("case_id:N", title="case"), alt.Tooltip("label:N", title="mode"),
                 alt.Tooltip("latency_s:Q", title="latency s", format=".2f")])
    med = alt.Chart(df).transform_aggregate(median="median(latency_s)", groupby=["label"]).mark_tick(
        thickness=4, size=40, color=p["ink"]).encode(
        x="median:Q", y=alt.Y("label:N", sort=order),
        tooltip=[alt.Tooltip("label:N", title="mode"), alt.Tooltip("median:Q", title="median s", format=".2f")])
    return _style(alt.layer(ticks, med), theme)


def cost_by_category(rows: list[dict[str, Any]], theme: str, categories: list[str]) -> alt.Chart:
    """Grouped bars: average estimated cost per category, one bar per mode (legend names the modes)."""
    df = pd.DataFrame(rows)
    order = [LABELS[m] for m in MODES]
    return _style(alt.Chart(df).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, width={"band": 0.92}).encode(
        x=alt.X("category:N", sort=categories, title=None, axis=alt.Axis(labelAngle=0, labelFontWeight=700)),
        xOffset=alt.XOffset("label:N", sort=order, scale=alt.Scale(paddingInner=0.12)),
        y=alt.Y("avg_cost:Q", axis=_usd_axis("AVG EST. COST (USD)")),
        color=alt.Color("label:N", scale=_mode_scale(theme), sort=order),
        tooltip=[alt.Tooltip("category:N"), alt.Tooltip("label:N", title="mode"),
                 alt.Tooltip("avg_cost:Q", title="avg est. cost", format="$.6f"), alt.Tooltip("n:Q", title="cases")]),
        theme)


def escalation_outcomes(bars: list[dict[str, Any]], theme: str) -> alt.Chart:
    """What happened to each escalation (NeuroRoute only, one colour: the escalation orange)."""
    p = _pal(theme)
    df = pd.DataFrame(bars)
    order = list(df["outcome"])
    y = alt.Y("outcome:N", sort=order, title=None,
              axis=alt.Axis(labelFontWeight=700, labelColor=p["ink"], ticks=False, domain=False, labelLimit=260))
    x = alt.X("count:Q", title="CASES", axis=alt.Axis(tickMinStep=1, format="d"),
              scale=alt.Scale(domainMin=0, nice=True))
    bar = alt.Chart(df).mark_bar(color=p["c-esc"], cornerRadiusTopRight=2, cornerRadiusBottomRight=2, height=22).encode(
        x=x, y=y, tooltip=[alt.Tooltip("outcome:N"), alt.Tooltip("count:Q", title="cases")])
    txt = alt.Chart(df).mark_text(align="left", dx=8, fontWeight=700).encode(x=x, y=y, text="count:Q")
    return _style(alt.layer(bar, txt), theme)


# P11 learning curve: NeuroRoute with memory off (accent blue, dashed) vs memory on (magenta, solid).
# Validated as a pair (dataviz validator, all checks pass: light #2D5BFF/#A0369E, dark #4C7DFF/#E86AB8); the dash,
# the legend and the end labels name each line, so colour is never the only cue.
CURVE_COLORS = {"light": {"Memory off": "#2D5BFF", "Memory on": "#A0369E"},
                "dark": {"Memory off": "#4C7DFF", "Memory on": "#E86AB8"}}


def learning_curve(points: list[dict[str, Any]], theme: str) -> alt.Chart:
    """Cumulative average cost per request index, both series; dots = memory changed the plan,
    crosses (failure colour) = that change made the case worse. Tooltips carry calls and share changed."""
    p = _pal(theme)
    df = pd.DataFrame(points)
    c = CURVE_COLORS["dark" if theme == "dark" else "light"]
    order = list(c)
    color = alt.Color("series:N", scale=alt.Scale(domain=order, range=[c[k] for k in order]), sort=order)
    x = alt.X("i:Q", title="REQUEST INDEX (ORDER SEEN)", axis=alt.Axis(tickMinStep=1, format="d"))
    y = alt.Y("cum_avg_cost:Q", axis=_usd_axis("CUM. AVG EST. COST (USD)"))
    tip = [alt.Tooltip("i:Q", title="request"), alt.Tooltip("case_id:N", title="case"),
           alt.Tooltip("series:N"), alt.Tooltip("cum_avg_cost:Q", title="cum. avg cost", format="$.6f"),
           alt.Tooltip("calls:Q", title="cum. calls / request", format=".2f"),
           alt.Tooltip("share_changed:Q", title="plans changed (cum.)", format=".0%"),
           alt.Tooltip("action:N", title="memory action"), alt.Tooltip("worse:N", title="worse")]
    base = alt.Chart(df).encode(x=x, y=y)
    line = base.mark_line(strokeWidth=2, interpolate="linear").encode(
        color=color, strokeDash=alt.StrokeDash("series:N", sort=order,
                                               scale=alt.Scale(domain=order, range=[[5, 3], [1, 0]]), legend=None))
    hover = base.mark_point(size=80, opacity=0).encode(color=alt.Color("series:N", legend=None), tooltip=tip)
    changed = base.transform_filter("datum.changed").mark_point(filled=True, size=70, stroke=p["bg2"],
                                                                 strokeWidth=1.5).encode(
        color=alt.Color("series:N", scale=alt.Scale(domain=order, range=[c[k] for k in order]), legend=None),
        tooltip=tip)
    worse = base.transform_filter("datum.worse != ''").mark_point(shape="cross", filled=True, size=160,
                                                                   color=p["c-fail"]).encode(tooltip=tip)
    last = base.transform_window(rn="rank()", sort=[alt.SortField("i", order="descending")], groupby=["series"]) \
        .transform_filter("datum.rn == 1")
    # two fixed offsets so the end labels never sit on each other, even when the lines end at the same value
    end_on = last.transform_filter("datum.series == 'Memory on'").mark_text(
        align="left", dx=8, dy=-9, fontWeight=700).encode(text="series:N")
    end_off = last.transform_filter("datum.series == 'Memory off'").mark_text(
        align="left", dx=8, dy=9, fontWeight=700).encode(text="series:N")
    return _style(alt.layer(line, changed, worse, hover, end_on, end_off), theme)
