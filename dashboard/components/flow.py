"""The signature PATHWAY block: a vertical execution graph (information flows top to bottom), a dark terminal and a
node inspector on the right, replayed in sync, then a calm 'live' flow of particles along the path that really ran.

Python computes everything (layout, step order, scaled timings, every text, every inspector value); flow.js only
plays it back. Rendered with st.iframe at a FIXED height computed here (no content-measuring, so the page never
jumps or leaves a gap when the browser tab is hidden and shown again).
"""
from __future__ import annotations

from typing import Any

from dashboard.components.brand import css_vars
# Final Prompt 4 redesign: the pieces moved to components/pathway.py (no Streamlit), shared with the web console.
from dashboard.components.pathway import (FOOT_H, LEGEND, MIN_GRAPH_H, _inspector_data, _legend,  # noqa: F401
                                          _node_svg, _svg, models_hint, pathway_parts)
from dashboard.components.ui import ASSETS, esc, font_css, json_attr


def build_pathway(result: dict[str, Any], models: dict[str, str] | None = None,
                  theme: str = "light") -> tuple[str, int]:
    """Return (html, iframe height in px)."""
    parts = pathway_parts(result, models)
    graph_h, height, short, mode = parts["graph_h"], parts["height"], parts["short"], parts["mode"]
    data, term_html = parts["data"], parts["term_html"]
    css = (ASSETS / "flow.css").read_text(encoding="utf-8")
    js = (ASSETS / "flow.js").read_text(encoding="utf-8")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{font_css(("mono",))}
{css_vars(theme)}
{css}</style></head><body>
<div class="wrap" style="height:{graph_h}px">
  <div class="left">{parts["legend"]}<div class="ctl"><button id="replay" type="button">↻ REPLAY</button></div>{parts["svg"]}</div>
  <div class="right">
    <div class="term"><div class="term-head"><i class="d r"></i><i class="d y"></i><i class="d g"></i>
      <span>neuroroute — trace {esc(short)}</span><span class="tag">{mode}</span></div>
      <div class="term-body" id="term">{term_html}</div></div>
    <div class="insp" id="insp"><div class="ih"><b class="sw" id="insp-sw"></b><span id="insp-title">REQUEST</span>
      <span class="hint">HOVER OR CLICK A NODE</span></div><dl id="insp-rows"></dl><p id="insp-note"></p></div>
  </div>
</div>
<div class="foot"><span><b class="live"></b>REPLAY OF THE RECORDED EXECUTION · TIMINGS SCALED, VALUES REAL</span>
<span id="state">READY</span></div>
<script id="nr-data" type="application/json">{json_attr(data)}</script>
<script>{js}</script></body></html>"""
    return doc, int(height)
