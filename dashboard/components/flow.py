"""The signature PATHWAY block: a vertical execution graph (information flows top to bottom), a dark terminal and a
node inspector on the right, replayed in sync, then a calm 'live' flow of particles along the path that really ran.

Python computes everything (layout, step order, scaled timings, every text, every inspector value); flow.js only
plays it back. Rendered with st.iframe at a FIXED height computed here (no content-measuring, so the page never
jumps or leaves a gap when the browser tab is hidden and shown again).
"""
from __future__ import annotations

from typing import Any

from dashboard import viewmodel as vm
from dashboard.components.brand import css_vars
from dashboard.components.ui import ASSETS, esc, font_css, json_attr

FOOT_H = 46
MIN_GRAPH_H = 500           # the right column (terminal + inspector) needs at least this much
LEGEND = [("audio", "audio / transcribe"), ("small", "small model"), ("medium", "medium model"),
          ("strong", "strong model"), ("vision", "vision model"), ("tool", "retrieve / calc"), ("verify", "verifier ◇"),
          ("skip", "skipped"), ("fail", "failed"), ("esc", "escalation")]


def _node_svg(n: dict[str, Any]) -> str:
    x, y, w, h = n["x"], n["y"], n["w"], n["h"]
    cx = x + w / 2
    cls = (f'node {"stage" if n["kind"] == "stage" else "plan"} tier-{n["tier"]} '
           f'lane{"x" if n["lane"] is None else n["lane"]}{" trigger" if n["trigger"] else ""}')
    title = f'{n["label"]} · {n["status"]}' + (f' · {n["reason"]}' if n["reason"] else "")
    head = f'<g class="{cls}" data-key="{esc(n["key"])}" data-final="{esc(n["status"])}"><title>{esc(title)}</title>'
    if n["kind"] == "stage":
        return (head + f'<rect class="ring" x="{x}" y="{y:.1f}" width="{w}" height="{h}" rx="20"/>'
                f'<rect class="shape" x="{x}" y="{y:.1f}" width="{w}" height="{h}" rx="20"/>'
                f'<text class="t-label c" x="{cx:.1f}" y="{y + 16:.1f}">{esc(n["label"])}</text>'
                f'<text class="t-sub c" x="{cx:.1f}" y="{y + 31:.1f}">{esc(n["sub"])}</text></g>')
    status = n["status"]
    stxt = ""
    if status == "skipped":
        stxt = "SKIPPED" + (f" · {n['condition'].upper()}" if n["condition"] else "")
    elif status == "failed":
        stxt = "FAILED"
    lat = vm.fmt_ms(n["latency_ms"]) if status == "executed" and (n["latency_ms"] or 0) > 0 else ""
    learned = (f'<text class="t-learned" x="{x + w - 10:.1f}" y="{y + 51:.1f}">★ LEARNED</text>'
               if n.get("learned") else "")
    if n["shape"] == "diamond":
        pts = f"{cx:.1f},{y:.1f} {x + w:.1f},{y + h / 2:.1f} {cx:.1f},{y + h:.1f} {x:.1f},{y + h / 2:.1f}"
        return (head + f'<polygon class="ring" points="{pts}"/><polygon class="shape" points="{pts}"/>'
                f'<text class="t-label c" x="{cx:.1f}" y="{y + h / 2 - 1:.1f}">{esc(n["label"])}</text>'
                f'<text class="t-sub c" x="{cx:.1f}" y="{y + h / 2 + 13:.1f}">{esc(n["sub"])}</text>'
                f'<text class="t-lat out" x="{x + w + 8:.1f}" y="{y + h / 2 + 4:.1f}">{esc(lat)}</text></g>')
    return (head + f'<rect class="ring" x="{x}" y="{y:.1f}" width="{w}" height="{h}"/>'
            f'<rect class="shape" x="{x}" y="{y:.1f}" width="{w}" height="{h}"/>'
            f'<rect class="bar" x="{x}" y="{y:.1f}" width="6" height="{h}"/>'
            f'<text class="t-label" x="{x + 16:.1f}" y="{y + 21:.1f}">{esc(n["label"])}</text>'
            f'<text class="t-lat" x="{x + w - 10:.1f}" y="{y + 21:.1f}">{esc(lat)}</text>'
            f'<text class="t-sub" x="{x + 16:.1f}" y="{y + 37:.1f}">{esc(n["sub"])}</text>'
            f'<text class="t-status" x="{x + 16:.1f}" y="{y + 51:.1f}">{esc(stxt)}</text>{learned}</g>')


def _svg(layout: dict[str, Any]) -> str:
    w, h = layout["width"], layout["height"]
    parts = [f'<svg id="graph" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}" role="img" '
             f'aria-label="execution graph"><defs>'
             '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
             '<rect width="6" height="6" class="hatch-bg"/><line x1="0" y1="0" x2="0" y2="6" class="hatch-ln"/></pattern>'
             '<marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
             '<path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker></defs>']
    for lane in layout["lanes"]:
        i = lane["index"]
        parts.append(f'<g class="lanebox lane{i}"><rect x="{lane["x"]}" y="{lane["y"]:.1f}" width="{lane["w"]:.0f}" '
                     f'height="{lane["height"]:.1f}"/><text x="{lane["x"] + 12}" y="{lane["y"] + 15:.1f}">'
                     f'{lane["label"]} · {esc(lane["plan_id"])}</text></g>')
    for e in layout["edges"]:
        lane = "x" if e["lane"] is None else e["lane"]
        parts.append(f'<path class="edge k-{e["kind"]} lane{lane}" data-key="{esc(e["key"])}" '
                     f'data-final="{esc(e["status"])}" d="{e["path"]}" marker-end="url(#arr)"/>')
    parts += [_node_svg(n) for n in layout["nodes"]]
    parts.append('<g id="dots"></g></svg>')
    return "".join(parts)


def _legend() -> str:
    rows = "".join(f'<li><b class="sw sw-{k}"></b>{esc(t)}</li>' for k, t in LEGEND)
    return f'<div class="legend"><div class="lh">LEGEND</div><ul>{rows}</ul></div>'


def models_hint(n: dict) -> str:
    """The model column of a node with no model: a tool, or a model node that never ran."""
    return "no model (tool)" if n.get("type") in ("retrieve", "calculator") else "not run"


def _inspector_data(result: dict[str, Any], layout: dict[str, Any]) -> dict[str, dict]:
    """What the inspector shows for each node: only values read from the response."""
    out: dict[str, dict] = {}
    res_by_key = {f"a{a['index']}:{r['node_id']}": r for a in vm.attempts(result) for r in a["results"]}
    cx = result.get("complexity") or {}
    m = vm.run_metrics(result)        # a cached answer: the original run's numbers (this request cost $0)
    for n in layout["nodes"]:
        k = n["key"]
        if n["kind"] == "node":
            r = res_by_key.get(k) or {}
            nf = vm.node_failure(r)
            model = vm.model_label(r) or ("" if nf else n["sub"]) or models_hint(n)
            rows = [["status", "failed · " + nf["short"] if nf else n["status"]], ["model", model]]
            if n["type"] == "transcribe":          # Session 2: priced per second of audio, no tokens
                a = r.get("audio") or {}
                rows += [["audio length", vm.fmt_seconds(a.get("duration_s"))],
                         ["billed", vm.fmt_seconds(a.get("billed_s"))],
                         ["latency", vm.fmt_ms(r.get("latency_ms")) if r.get("latency_ms") else "under 1 ms"],
                         ["est. cost", vm.fmt_usd(r.get("cost_usd"))], ["words", str(a.get("word_count", 0))]]
                note = f"heard: {a.get('transcript') or '(nothing)'}"[:260]
                if nf:
                    note = f"{nf['title']}. {nf['explain']} Details: {r.get('error') or r.get('reason') or ''}"[:420]
                out[k] = {"title": n["label"], "tier": n["tier"], "rows": rows, "note": note}
                continue
            if n["status"] == "executed":
                rows += [["latency", vm.fmt_ms(r.get("latency_ms")) if r.get("latency_ms") else "under 1 ms"],
                         ["tokens", f"{r.get('input_tokens', 0)} → {r.get('output_tokens', 0)}"],
                         ["est. cost", vm.fmt_usd(r.get("cost_usd"))]]
            if n["condition"]:
                rows.append(["runs", n["condition"]])
            if n.get("learned"):
                mv = vm.memory_view(result) or {}
                rows.append(["memory", f"LEARNED · {vm.MEMORY_ACTION.get(mv.get('action'), mv.get('action'))} "
                                       f"{mv.get('rule_tier')} → {mv.get('planned_tier')}"])
            if r.get("retried_reason") == vm.EMPTY_AFTER_REASONING:
                rows.append(["retry", vm.RETRIED_TAG.lower()])
            if r.get("fallback_from"):
                rows.append(["backup", vm.fallback_tag(r)])
            note = (r.get("error") or r.get("reason") or "")[:260]
            if nf:      # plain words first, the raw error after them
                note = f"{nf['title']}. {nf['explain']} Details: {note}"[:420]
            out[k] = {"title": n["label"], "tier": n["tier"], "rows": rows, "note": note}
        elif k == "s:input":
            out[k] = {"title": "REQUEST", "tier": "stage", "rows": [["input", n["sub"]]],
                      "note": (result.get("input_text") or "")[:220]}
        elif k == "s:analyze":
            rows = [["score", f"{cx['score']:.2f}" if cx else "not estimated (fixed pipeline)"],
                    ["category", (cx.get("category") or "fixed pipeline").replace("_", " ")]]
            for f in ("needs_retrieval", "needs_tool", "needs_verification"):
                if cx.get(f):
                    rows.append([f.replace("needs_", "needs "), "yes"])
            out[k] = {"title": "ESTIMATE", "tier": "stage", "rows": rows, "note": "; ".join(cx.get("reasons", [])[:4])}
        elif k == "s:plan":
            p = result.get("plan") or {}
            mv = vm.memory_view(result)
            out[k] = {"title": "PLAN", "tier": "stage",
                      "rows": [["plan", p.get("plan_id", vm.NOT_RECORDED)], ["nodes", str(len(p.get("nodes", [])))],
                               ["budget", (p.get("budget") or {}).get("preset", vm.NOT_RECORDED)],
                               ["verifier", "required" if p.get("verification_required") else "no"],
                               ["memory", mv["short"] if mv else "off"]],
                      "note": "; ".join(d.get("reason", "") for d in (p.get("routing_decisions") or [])[:3])}
        elif k.startswith("s:check"):
            i = int(k[-1])
            atts = vm.attempts(result)
            ev = atts[i]["evaluation"] if i < len(atts) else None
            rows = [["result", n["sub"]]]
            if ev and ev.get("blocking_failures"):
                rows.append(["blocked by", ", ".join(ev["blocking_failures"])])
            out[k] = {"title": "CHECK" + (" (ESCALATION)" if i else ""), "tier": "stage", "rows": rows,
                      "note": (ev or {}).get("reason", "")}
        elif k == "s:output":
            conf = result.get("confidence")
            fv = vm.failure_view(result)
            out[k] = {"title": "ANSWER", "tier": "stage",
                      "rows": [["outcome", n["sub"]],
                               ["confidence", f"{conf:.2f}" if conf is not None else
                                "none (no answer to score)" if fv else "not scored"],
                               ["total", vm.fmt_ms(m.get("total_latency_ms"))],
                               ["est. cost", vm.fmt_usd(m.get("estimated_cost_usd"))]]
                      + ([["cached", f"answered from the cache ({vm.cache_age(result)} old): this request 0 calls, "
                                     "$0; numbers above are the original run's"]] if result.get("cached") else []),
                      "note": (f"NOT ANSWERED: {fv['title']}. {fv['explain']} {fv['try']}" if fv
                               else "LOW CONFIDENCE" if result.get("low_confidence") else "")}
    return out


def build_pathway(result: dict[str, Any], models: dict[str, str] | None = None,
                  theme: str = "light") -> tuple[str, int]:
    """Return (html, iframe height in px)."""
    layout = vm.layout_graph(result, models)
    replay = vm.build_replay(result, layout)
    graph_h = max(int(layout["height"]) + 2, MIN_GRAPH_H)
    height = graph_h + FOOT_H
    rid = result.get("request_id") or result.get("trace_id") or "?"
    short = rid.replace("req_", "")[:10]
    mode = "MOCK" if result.get("mock") else "REAL"
    order = []
    for s in replay["steps"]:
        order += [e for e in s["edges"] if e not in order]
    final = {e["key"]: e["status"] for e in layout["edges"]}
    data = {"steps": replay["steps"], "termination": replay["termination"], "total": replay["total_ms"],
            "inspect": _inspector_data(result, layout),
            "flow": [e for e in order if final.get(e) == "executed"]}
    term_html = "".join(
        f'<div class="ln pending {esc(s["line"].get("cls", ""))}" data-node="{esc(s["node"] or "")}">'
        f'<span class="g">{esc(s["line"]["g"])}</span><span class="n">{esc(s["line"]["name"])}</span>'
        f'<span class="m"></span><span class="r"></span></div>'
        for s in replay["steps"])
    css = (ASSETS / "flow.css").read_text(encoding="utf-8")
    js = (ASSETS / "flow.js").read_text(encoding="utf-8")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{font_css(("mono",))}
{css_vars(theme)}
{css}</style></head><body>
<div class="wrap" style="height:{graph_h}px">
  <div class="left">{_legend()}<div class="ctl"><button id="replay" type="button">↻ REPLAY</button></div>{_svg(layout)}</div>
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
