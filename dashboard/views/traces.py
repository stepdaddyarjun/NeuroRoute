"""VIEW 3 - TRACES. The latest 50 recorded requests (GET /traces?limit=50), newest first, with a search box.
Opening one shows the same chapters as the Route view (render_result, without the live compare chapter),
so a recorded run can be shown even when the model provider is rate-limited.

Session 3, public demo: only THIS browser session's requests are listed (their request ids are kept in session
state by the Route view; the API also returns only the ids asked for), with a note saying so."""
from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import viewmodel as vm
from dashboard.api_client import START_COMMAND, ApiError
from dashboard.components import ui
from dashboard.views import route

LIMIT = 50
PRIVATE_NOTE = "Only your own requests are shown. The server forgets everything when it restarts."


def _num(v: float | None, d: int = 2, missing: str = "none") -> str:
    """A number, or a word saying why there is none (never a bare dash)."""
    return missing if v is None else f"{v:.{d}f}"


def _list(rows: list[dict[str, Any]], selected: str | None) -> None:
    head = ('<tr><th>TIME (UTC)</th><th>REQUEST</th><th class="num">COMPLEXITY</th><th class="num">NODES</th>'
            '<th class="num">LATENCY</th><th class="num">EST. COST</th><th class="num">CONFIDENCE</th><th>MEMORY</th>'
            '<th>MODE</th></tr>')
    body = []
    for r in rows:
        tags = ""
        if r["mock"]:
            tags += '<span class="tag mock">MOCK</span>'
        if r["escalated"]:
            tags += '<span class="tag esc">ESC</span>'
        if r["cached"]:
            tags += '<span class="tag">CACHED</span>'
        if r["failure"]:
            tags += f'<span class="tag esc" title="{ui.esc(r["failure"])}">NOT ANSWERED</span>'
            tags += f'<div class="nr-caption">{ui.esc(r["failure"])}</div>'
        mem = ui.esc(r["memory"]) + (' <span class="tag esc">LEARNED</span>' if r["learned"] else "")
        img = '<span class="tag img">IMG</span>' if r["has_image"] else ""
        img += '<span class="tag aud">AUDIO</span>' if r.get("has_audio") else ""
        cls = ' class="sel"' if r["request_id"] == selected else ""
        body.append(f'<tr{cls}><td>{ui.esc(r["time"])}</td><td class="wrap">{img}{ui.esc(r["text"]) or "<i>(image only)</i>"}</td>'
                    f'<td class="num">{_num(r["complexity"], missing="fixed pipeline")}'
                    f'{" · " + ui.esc(r["category"]) if r["category"] else ""}</td>'
                    f'<td class="num">{r["nodes"]}</td><td class="num">{vm.fmt_ms(r["latency_ms"])}</td>'
                    f'<td class="num">{vm.fmt_usd(r["cost"])}</td>'
                    f'<td class="num">{_num(r["confidence"], missing="not answered" if r["failure"] else "not scored")}</td>'
                    f'<td>{mem}</td><td>{ui.esc((r["mode"] or "").replace("_", " "))}{tags}</td></tr>')
    if not body:
        body.append('<tr><td colspan="9" class="empty">No trace matches this search.</td></tr>')
    st.html(f'<div class="nr-tablewrap tall"><table class="nr-table traces"><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def render(ctx: dict[str, Any]) -> None:
    ss = st.session_state
    if ctx.get("health") is None:
        ui.section(1, "Traces", {"lead": "The router is ", "emph": "not answering", "tail": " yet."}, first=True)
        st.html('<p class="nr-body">Traces are read through the API. Start it in a second terminal (repo root), '
                'then reload this page.</p>')
        ui.mono_block(START_COMMAND)
        return
    public = vm.demo_view(ctx.get("health"))["public"]
    try:
        if public:
            traces = ctx["client"].traces(LIMIT, ids=list(ss.get("my_ids") or []))
        else:
            traces = ctx["client"].traces(LIMIT)
        if public:           # never trust the list alone: keep only this session's ids
            mine = set(ss.get("my_ids") or [])
            traces = [t for t in traces if t.get("request_id") in mine]
    except ApiError as exc:
        ui.section(1, "Traces", {"lead": "", "emph": "Could not load", "tail": " the traces."}, first=True)
        ui.failure_card(vm.api_error_view(exc.as_dict()) or vm.error_view("unknown"), retry_key="retry_traces",
                        on_retry=lambda: None)
        return
    if not traces:
        ui.section(1, "Traces", {"lead": "", "emph": "No requests", "tail": " recorded yet."}, first=True)
        st.html('<p class="nr-body">Route something on the Route view and it appears here.</p>')
        if public:
            st.html(f'<div class="nr-caption">{ui.esc(PRIVATE_NOTE)}</div>')
        return

    ui.section(None, "Traces", {"lead": f"The last {len(traces)} ", "emph": "recorded requests", "tail": ""}, first=True)
    if public:
        st.html(f'<div class="nr-caption">{ui.esc(PRIVATE_NOTE)}</div>')
    with st.container(key="nr_tracesearch"):
        st.text_input("Search", key="trace_q", placeholder="Search request text, id, mode or model…")
    rows = vm.trace_rows(traces, ss.get("trace_q") or "")
    ids = [r["request_id"] for r in rows]
    if ss.get("trace_sel") not in ids:
        ss.trace_sel = ids[0] if ids else None
    _list(rows, ss.trace_sel)
    if not ids:
        return
    by_id = {r["request_id"]: r for r in rows}
    with st.container(key="nr_casepick"):
        st.selectbox("Open trace", ids, key="trace_sel",
                     format_func=lambda rid: f"{by_id[rid]['time']} · {by_id[rid]['text'][:70] or '(image only)'}")
    rec = next(t for t in traces if t.get("request_id") == ss.trace_sel)
    res = vm.normalize(rec)
    if res.get("mock") and not ctx.get("mock_banner"):
        st.html('<div class="nr-mockbar">■ MOCK TRACE: simulated output, excluded from benchmark claims</div>')
    note = " · THE IMAGE ITSELF IS NOT STORED IN TRACES" if res.get("has_image") else ""
    if res.get("has_audio"):
        note += " · THE AUDIO ITSELF IS NOT STORED (ONLY ITS TRANSCRIPT)"
    st.html(f'<p class="nr-meta">TRACE {ui.esc(res["request_id"])} · {ui.esc(by_id[ss.trace_sel]["time"])} UTC'
            f' · REPLAYED FROM THE TRACE FILE, NOT RE-RUN{note}</p>')
    route.render_result(res, ctx.get("models") or {}, {"text": res.get("input_text") or "", "image": None}, None)
