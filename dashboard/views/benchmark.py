"""VIEW 2 - BENCHMARK. Reads the benchmark's own output files (results/<run>/: run.json, summary.json,
raw/results.jsonl, AUDIT.md) and config/pricing.yaml. Every number shown comes from those files; the
recorded pathway of a case comes from the API (GET /traces/{request_id})."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from dashboard import viewmodel as vm
from dashboard.api_client import PYTHON, ApiError
from dashboard.components import charts, ui
from dashboard.components.flow import build_pathway

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
PRICING = ROOT / "config" / "pricing.yaml"
IMAGES = ROOT / "data" / "images"
ALL = "all"


# ---------------------------------------------------------------- files (cached on path + modification time)

def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json(path: str, _mtime: float) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_rows(path: str, _mtime: float) -> list[dict[str, Any]]:
    rows = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return rows


def list_runs(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every results/<run>/ that has run.json + summary.json."""
    results_dir = RESULTS if results_dir is None else results_dir
    runs = []
    if not results_dir.exists():
        return runs
    for d in sorted(results_dir.iterdir()):
        rj, sj = d / "run.json", d / "summary.json"
        if not (rj.exists() and sj.exists()):
            continue
        try:
            run = _read_json(str(rj), _mtime(rj))
            summ = _read_json(str(sj), _mtime(sj))
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("protocol") == "forced_tier_v1":    # an outcome-matrix folder (final Prompt 1), not a benchmark
            continue
        runs.append({"run_id": run.get("run_id", d.name), "dir": str(d), "mock": bool(run.get("mock")),
                     "created": run.get("created"), "total_cases": summ.get("total_cases")})
    return runs


def load_run(run_dir: str) -> dict[str, Any]:
    d = Path(run_dir)
    raw = d / "raw" / "results.jsonl"
    audit = d / "AUDIT.md"
    return {"run": _read_json(str(d / "run.json"), _mtime(d / "run.json")),
            "summary": _read_json(str(d / "summary.json"), _mtime(d / "summary.json")),
            "rows": _read_rows(str(raw), _mtime(raw)) if raw.exists() else [],
            "audit": vm.audit_result(audit.read_text(encoding="utf-8")) if audit.exists() else None}


@st.cache_data(show_spinner=False)
def _pricing(_mtime: float) -> dict[str, Any]:
    if not PRICING.exists():
        return {}
    text = PRICING.read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    models = data.get("models") or {}
    todo = sum(1 for name in models if any(name in ln and "TODO-VERIFY" in ln for ln in text.splitlines()))
    return {"model_count": len(models), "todo_verify": todo,
            "free_providers": sorted(k for k, v in (data.get("providers") or {}).items() if (v or {}).get("free_tier"))}


# ---------------------------------------------------------------- pieces

def _ss() -> Any:
    return st.session_state


def _chart_card(headline: dict, chart: Any, key: str) -> None:
    with st.container(key=f"nr_chart_{key}"):
        st.html(f'<h3 class="nr-h3">{ui.headline_html(headline)}</h3>')
        st.altair_chart(chart, width="stretch", theme=None)


def _swatch(mode: str) -> str:
    color = charts.MODE_COLORS[ui.current_theme()][mode]
    return f'<i class="sw" style="background:{color}"></i>'


def _category_table(summary: dict[str, Any]) -> None:
    rows = vm.category_rows(summary)
    modes = vm.run_modes(summary)
    head = ('<tr><th>CATEGORY</th><th class="num">CASES</th>'
            + "".join(f'<th class="num">{_swatch(m)}{ui.esc(vm.MODE_LABEL[m]).upper()} ACC.</th>' for m in modes)
            + '<th class="num">NEUROROUTE COST</th><th class="num">FIXED COST</th><th class="num">COST Δ</th></tr>')
    body = []
    for r in rows:
        cells = [f'<td><b>{ui.esc(r["category"])}</b></td>', f'<td class="num">{r["n"] if r["n"] is not None else "none"}</td>']
        best = max((v for v in r["acc"].values() if v is not None), default=None)
        for m in modes:
            v = r["acc"][m]
            mark = " top" if v is not None and v == best else ""
            cells.append(f'<td class="num{mark}">{vm.pct(v)}</td>')
        cells.append(f'<td class="num">{vm.fmt_usd(r["cost"]["adaptive"])}</td>')
        cells.append(f'<td class="num">{vm.fmt_usd(r["cost"][vm.FIXED])}</td>')
        tone = {True: "better", False: "worse"}.get(r["better"], "")
        cells.append(f'<td class="num"><span class="nr-delta {tone}">{ui.esc(r["cost_delta"])}</span></td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.html(f'<div class="nr-tablewrap"><table class="nr-table"><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _confidence_table(cq: dict[str, Any]) -> None:
    """P11: first-pass heuristic confidence against that answer's grade (adaptive rows). Small n, not a calibration."""
    body = []
    for r in vm.confidence_rows(cq):
        cls = ' class="grp"' if r["kind"] == "group" and r["label"].startswith("accepted") else ""
        body.append(f'<tr{cls}><td><b>{ui.esc(r["label"])}</b></td><td class="num">{r["n"]}</td>'
                    f'<td class="num">{vm.pct(r["accuracy"])}</td></tr>')
    left = cq.get("left_out") or {}
    foot = (f'{ui.esc(cq.get("label", ""))}. Left out: {left.get("ungraded", 0)} ungraded, '
            f'{left.get("missing_first_pass", 0)} without a first-pass confidence.')
    with st.container(key="nr_chart_conf"):
        st.html(f'<h3 class="nr-h3">{ui.headline_html(vm.confidence_quality_headline(cq))}</h3>'
                '<div class="nr-tablewrap"><table class="nr-table"><thead><tr><th>FIRST-PASS CONFIDENCE</th>'
                '<th class="num">ANSWERS</th><th class="num">ACCURACY</th></tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table></div><p class="nr-meta">{foot}</p>')


def _grade_cell(r: dict | None) -> str:
    if not r:
        return '<td class="c"><span class="nr-st skipped">NOT RUN</span></td>'
    if r.get("status") != "ok":
        fv = vm.row_failure(r) or vm.error_view("unknown")
        return (f'<td class="c"><span class="nr-st warn" title="{ui.esc(fv["title"])} · {ui.esc(fv["raw"])}">'
                f'{ui.esc(fv["short"]).upper()}</span></td>')
    if r.get("correct") is None:
        return '<td class="c"><span class="nr-st skipped">N/A</span></td>'
    ok = r["correct"]
    return f'<td class="c"><span class="nr-mark {"ok" if ok else "bad"}">{"✓" if ok else "✗"}</span></td>'


def _case_table(cases: list[dict[str, Any]], selected: str | None, modes: list[str] | None = None) -> None:
    modes = modes or list(vm.MODE_ORDER)
    head = ('<tr><th>CASE</th><th>CATEGORY</th><th>REQUEST</th>'
            + "".join(f'<th class="c">{_swatch(m)}{ui.esc(vm.MODE_LABEL[m]).upper()}</th>' for m in modes)
            + '<th class="num">NEUROROUTE COST</th><th class="num">LATENCY</th><th>ESCALATED</th></tr>')
    body = []
    for c in cases:
        ad = c["modes"].get("adaptive") or {}
        text = c["input"] if len(c["input"]) <= 64 else c["input"][:63].rstrip() + "…"
        if c.get("image"):
            text = "[image] " + text
        esc_txt = vm.escalation_outcome(ad) or ""
        esc_cell = (f'<span class="nr-st esc" title="{ui.esc(esc_txt)}">{ui.esc(vm.ESC_SHORT[esc_txt])}</span>'
                    if esc_txt else "")
        cls = ' class="sel"' if c["case_id"] == selected else ""
        body.append(f'<tr{cls}><td><b>{ui.esc(c["case_id"])}</b></td><td>{ui.esc(c["category"])}</td>'
                    f'<td class="wrap">{ui.esc(text)}</td>'
                    + "".join(_grade_cell(c["modes"].get(m)) for m in modes)
                    + f'<td class="num">{vm.fmt_usd(ad.get("estimated_cost_usd"))}</td>'
                    f'<td class="num">{vm.fmt_ms(ad.get("latency_ms"))}</td>'
                    f'<td>{esc_cell}</td></tr>')
    if not body:
        body.append('<tr><td colspan="9" class="empty">No case matches these filters.</td></tr>')
    st.html(f'<div class="nr-tablewrap tall"><table class="nr-table cases"><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _open_pathway(rid: str) -> None:
    _ss().bench_open = rid


def _case_detail(case: dict[str, Any], client: Any, models: dict) -> None:
    pic = ""
    if case.get("image"):
        path = IMAGES / case["image"]
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            pic = f'<img src="data:image/png;base64,{b64}" alt="case image">'
    expected = case.get("expected")
    exp = ", ".join(map(str, expected)) if isinstance(expected, list) else str(expected or "")
    st.html(f'<div class="nr-req"><h2 class="nr-title italic">{ui.esc(case["input"])}</h2>{pic}</div>'
            f'<p class="nr-meta">CASE {ui.esc(case["case_id"])} · {ui.esc(case["category"]).upper()} · GRADER '
            f'{ui.esc(case.get("grader") or "not set").upper()} · EXPECTED: {ui.esc(exp or "not set")}</p>')
    side = vm.case_side_by_side(case)
    cols = st.columns(len(side), gap="medium")
    for col, s in zip(cols, side):
        with col:
            tone = "ok" if s["grade"] == "correct" else ("bad" if s["grade"] == "incorrect" else "na")
            with st.container(key=f"nr_side_{s['mode']}"):
                st.html(f'<div class="nr-side {s["mode"]}"><div class="hd">{_swatch(s["mode"])}<b>{ui.esc(s["label"]).upper()}</b>'
                        f'<span class="nr-grade {tone}">{ui.esc(s["grade"]).upper()}{" · LLM JUDGE" if s["judge"] else ""}</span></div>'
                        f'<div class="nums"><span>{vm.fmt_usd(s["cost"])}</span><span>{vm.fmt_ms(s["latency_ms"])}</span>'
                        f'<span>{ui.esc(" → ".join(s["models"]) or "no model answered")}</span></div>'
                        + (ui.failure_html(s["failure"], compact=True) if s["failure"] and not s["answer"]
                           else f'<div class="ans">{ui.esc(s["answer"])}</div>')
                        + f'<div class="why">{ui.esc(s["detail"])}</div></div>')
                if s["request_id"]:
                    st.button("[ Open pathway ]", key=f"open_{s['mode']}", type="tertiary",
                              on_click=_open_pathway, args=(s["request_id"],))
    rid = _ss().get("bench_open")
    if rid and rid in {s["request_id"] for s in side}:
        mode = next(s["label"] for s in side if s["request_id"] == rid)
        if client is None:
            ui.hint("The API is offline, so the recorded pathway cannot be loaded. Start the API and reload.")
            return
        try:
            rec = client.trace(rid)
        except ApiError as exc:
            if exc.status == 404:
                ui.hint(f"The recorded pathway for {rid} is not in this machine's trace log (data/traces/), so it "
                        "can't be shown. The row's numbers above come from the results file.")
            else:
                ui.failure_card(vm.api_error_view(exc.as_dict()) or vm.error_view("unknown"), compact=True)
            return
        res = vm.normalize(rec)
        ui.section(5, f"Pathway · {mode}", vm.pathway_headline(res))
        st.html(f'<p class="nr-meta">RECORDED TRACE {ui.esc(rid)} · REPLAYED FROM THE TRACE FILE, NOT RE-RUN</p>')
        doc, height = build_pathway(res, models, ui.current_theme())
        st.iframe(doc, height=height)


# ---------------------------------------------------------------- page

def render(ctx: dict[str, Any]) -> None:
    ss = _ss()
    runs = list_runs()
    if not runs:
        ui.section(1, "Benchmark", {"lead": "", "emph": "No benchmark results found", "tail": " in results/."},
                   first=True)
        st.html('<p class="nr-body">Each run lives in results/&lt;run&gt;/ with run.json and summary.json. No runs '
                'were found, so there is nothing to chart yet. Create one with:</p>')
        ui.mono_block(f"{PYTHON} scripts/run_benchmark.py --help")
        return
    by_id = {r["run_id"]: r for r in runs}
    default = vm.default_run(runs)
    if ss.get("bench_run") not in by_id:
        ss.bench_run = default
    order = sorted(runs, key=lambda r: (r["mock"], r.get("created") or ""), reverse=False)
    order = [r for r in order if not r["mock"]][::-1] + [r for r in order if r["mock"]][::-1]
    data = None
    with st.container(key="nr_runpick", horizontal=True, vertical_alignment="bottom"):
        st.selectbox("Results folder", [r["run_id"] for r in order], key="bench_run",
                     format_func=lambda rid: vm.run_label(by_id[rid]),
                     placeholder="Choose a results folder (only mock runs found)")
        if ss.bench_run:
            data = load_run(by_id[ss.bench_run]["dir"])
            splits = vm.split_options(data["summary"])          # P11: dev / held-out / combined
            if splits:
                if ss.get("bench_split") not in splits:
                    ss.bench_split = "combined"
                st.segmented_control("Cases", splits, key="bench_split", required=True,
                                     format_func=lambda sp: vm.SPLIT_LABEL.get(sp, sp))
    if data is None:
        ui.hint("No REAL run found in results/. A mock run can be opened but is never the default.")
        return
    split = ss.get("bench_split") if vm.split_options(data["summary"]) else None
    run = data["run"]
    summary = vm.split_summary(data["summary"], split)
    rows = vm.split_rows(data["rows"], split, run)
    if run.get("mock") and not ctx.get("mock_banner"):
        st.html('<div class="nr-mockbar">■ MOCK RUN: simulated outputs, excluded from benchmark claims</div>')

    # 01 lead + metrics
    ui.section(1, "Benchmark", vm.bench_lead(summary), first=True)
    st.html(f'<p class="nr-meta">{ui.esc(vm.run_label(by_id[ss.bench_run]))} · MODELS: '
            + ui.esc(" · ".join(f"{k} {v}" for k, v in (run.get("role_labels") or {k: vm.short_model(v) for k, v in
                                                                         (run.get("models") or {}).items()}).items()))
            + "</p>")
    ui.metric_strip(vm.bench_metrics(summary), cls="six")

    if not data["rows"]:      # summary exists but the per-case rows are gone: say so, never blank charts
        ui.hint(f"No per-case results found in results/{ss.bench_run}/raw/results.jsonl, so the latency chart, the "
                "escalation chart and the case table can't be drawn. The summary numbers above come from "
                "summary.json.")

    # 02 charts
    theme = ui.current_theme()
    lc = summary.get("learning_curve")
    cq = (summary.get("confidence_quality") or {}).get("adaptive")
    n_views = 4 + bool(lc) + bool(cq)
    ui.section(2, "Charts", {"lead": f"{['Four', 'Five', 'Six'][n_views - 4]} views of ", "emph": "the same run",
                             "tail": ""})
    c1, c2 = st.columns(2, gap="large")
    with c1:
        _chart_card(vm.acc_cost_headline(summary), charts.accuracy_vs_cost(vm.acc_cost_points(summary), theme), "acc")
    no_rows = (f"No per-case results found in results/{ss.bench_run}/raw/results.jsonl." if not data["rows"]
               else "No cases in this split, so there is nothing to chart here.")
    with c2:
        if rows:
            _chart_card(vm.latency_headline(summary), charts.latency_distribution(vm.latency_points(rows), theme), "lat")
        else:
            ui.hint(no_rows)
    c3, c4 = st.columns(2, gap="large")
    with c3:
        cats = [r["category"] for r in vm.category_rows(summary)]
        _chart_card(vm.cost_category_headline(summary),
                    charts.cost_by_category(vm.cost_by_category(summary), theme, cats), "cat")
    with c4:
        if rows:
            eo = vm.escalation_outcomes(rows)
            _chart_card(vm.escalation_headline(eo), charts.escalation_outcomes(eo["bars"], theme), "esc")
        else:
            ui.hint(no_rows)
    if lc or cq:                         # P11: learning curve (adaptive_memory vs adaptive) + confidence quality
        c5, c6 = st.columns(2, gap="large")
        if lc:
            with c5:
                _chart_card(vm.learning_headline(lc), charts.learning_curve(vm.learning_points(lc), theme), "learn")
        if cq:
            with (c6 if lc else c5):
                _confidence_table(cq)

    # 03 per category
    ui.section(3, "By category", {"lead": "Accuracy and cost ", "emph": "per category", "tail": ""})
    _category_table(summary)

    # 04 cases
    cases = vm.case_table(rows)
    ui.section(4, "Cases", {"lead": f"All {len(cases)} cases, ", "emph": "every answer", "tail": " side by side"})
    with st.container(key="nr_filters", horizontal=True, vertical_alignment="bottom", gap="medium"):
        st.segmented_control("Grade of", vm.run_modes(summary), key="bench_mode", default="adaptive",
                             format_func=lambda m: vm.MODE_LABEL[m], required=True)
        st.selectbox("Category", [ALL, *[r["category"] for r in vm.category_rows(summary)]], key="bench_cat")
        st.segmented_control("Result", [ALL, "correct", "incorrect"], key="bench_outcome", default=ALL, required=True)
        st.segmented_control("Escalated", [ALL, "yes", "no"], key="bench_esc", default=ALL, required=True)
    shown = vm.filter_cases(cases, mode=ss.bench_mode or "adaptive",
                            category=None if ss.bench_cat in (None, ALL) else ss.bench_cat,
                            outcome=None if ss.bench_outcome == ALL else ss.bench_outcome,
                            escalated=None if ss.bench_esc == ALL else ss.bench_esc)
    ids = [c["case_id"] for c in shown]
    if ss.get("bench_case") not in ids:
        ss.bench_case = ids[0] if ids else None
    _case_table(shown, ss.bench_case, vm.run_modes(summary))
    if ids:
        by_case = {c["case_id"]: c for c in shown}
        with st.container(key="nr_casepick"):
            st.selectbox("Open case", ids, key="bench_case",
                         format_func=lambda cid: f"{cid} · {by_case[cid]['category']} · {by_case[cid]['input'][:70]}")
        _case_detail(by_case[ss.bench_case], ctx.get("client") if ctx.get("health") else None, ctx.get("models") or {})

    # footnotes
    notes = vm.bench_footnotes(summary, run, _pricing(_mtime(PRICING)), data["audit"])
    st.html('<div class="nr-foot">' + "".join(f"<p>{ui.esc(n)}</p>" for n in notes) + "</div>")
