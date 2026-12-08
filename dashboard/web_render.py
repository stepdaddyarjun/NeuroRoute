"""HTML for the web console, in the dashboard's own design (Final Prompt 4 redesign).

Simple words: the website must look exactly like the Streamlit dashboard. So the API builds the SAME HTML the
dashboard builds (same classes, same texts, same numbers, the same viewmodel), and the page only adds the live
parts (typing preview, streaming runs, buttons). No Streamlit import here: the API process stays light.

Rules:
- Every value from a request, a trace or a file is escaped (html.escape); the page inserts this HTML as is.
- The site's security policy blocks inline style="..." attributes, so csp_safe() renames them to data-style="...";
  the page applies them through the CSSOM (el.style.cssText), which that policy allows. No inline script anywhere.
- The functions mirror dashboard/views/route.py, benchmark.py and traces.py (tests compare the shared pieces).
"""
from __future__ import annotations

import base64
import html
import json
import re
import threading
from pathlib import Path
from typing import Any

from dashboard import viewmodel as vm
from dashboard.components.pathway import pathway_parts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRICING = ROOT / "config" / "pricing.yaml"
IMAGES = ROOT / "data" / "images"

# same as dashboard/components/charts.py (that module imports altair + pandas; a test keeps the two equal)
MODE_COLORS = {
    "light": {"adaptive": "#2D5BFF", "baseline_strong": "#E0446A", "baseline_medium": "#8A5A00",
              "baseline_small": "#0A8A7A"},
    "dark": {"adaptive": "#4C7DFF", "baseline_strong": "#FB5C86", "baseline_medium": "#C08D12",
             "baseline_small": "#12A594"},
}
CURVE_COLORS = {"light": {"Memory off": "#2D5BFF", "Memory on": "#A0369E"},
                "dark": {"Memory off": "#4C7DFF", "Memory on": "#E86AB8"}}

TIER_COLOR = {"small": "c-small", "medium": "c-medium", "strong": "c-strong", "vision": "c-vision", "tool": "c-tool",
              "audio": "c-audio",
              "verify": "c-verify", "ok": "c-ok", "warn": "c-warn", "esc": "c-esc", "stage": "ink"}

_STYLE = re.compile(r'(\s)style="')


def csp_safe(markup: str) -> str:
    """style="..." -> data-style="..." (the page applies it with the CSSOM). Text is escaped, so it never matches."""
    return _STYLE.sub(r'\1data-style="', markup)


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


# ================================================================ small pieces (as dashboard/components/ui.py)

def headline_html(h: dict | str) -> str:
    if isinstance(h, str):
        return esc(h)
    return f'{esc(h.get("lead", ""))}<em>{esc(h.get("emph", ""))}</em>{esc(h.get("tail", ""))}'


def section(num: int | None, kicker: str, headline: dict | str, first: bool = False) -> str:
    n = "··" if num is None else f"{num:02d}"
    return (f'<div class="nr-sec{" first" if first else ""}"><div class="nr-kick"><span class="n">{n}</span>'
            f'<span class="k">{esc(kicker.upper())}</span><span class="r"></span></div>'
            f'<h2 class="nr-h2">{headline_html(headline)}</h2></div>')


def hint(text: str) -> str:
    return f'<div class="nr-hint">{esc(text)}</div>'


def failure_html(fv: dict, compact: bool = False) -> str:
    raw = (f'<details class="fr"><summary>Technical details</summary><div>{esc(fv["raw"])}</div></details>'
           if fv.get("raw") else "")
    return (f'<div class="nr-fail{" compact" if compact else ""}"><div class="ft">{esc(fv["title"])}</div>'
            f'<div class="fx">{esc(fv["explain"])}</div><div class="fy"><b>What you can do</b>{esc(fv["try"])}</div>'
            f'{raw}</div>')


def tag_pills(tags: list[dict], cls: str = "quiet") -> str:
    return "".join(f'<span class="nr-pill {cls}" title="{esc(t.get("detail") or "")}">{esc(t["text"])}</span>'
                   for t in tags)


def routing_line(text: str = "ROUTING") -> str:
    return f'<div class="nr-routing"><span class="spin"></span>{esc(text)}<span class="ell">…</span></div>'


def _fmt(value: float | int | None, decimals: int, prefix: str, suffix: str) -> str:
    if value is None:
        return "not recorded"
    return f"{prefix}{value:,.{decimals}f}{suffix}"


def count_attrs(value: float | int | None, decimals: int, prefix: str = "", suffix: str = "") -> str:
    if value is None:
        return ""
    return f' data-to="{value}" data-dec="{decimals}" data-pre="{esc(prefix)}" data-suf="{esc(suffix)}"'


def metric_strip(metrics: list[dict], meters: dict[str, dict] | None = None, cls: str = "") -> str:
    """ui.metric_strip without its script (the page counts the numbers up itself)."""
    meters = meters or {}
    cells = []
    for i, m in enumerate(metrics):
        final = m["text"] if m["value"] is None and m.get("text") else _fmt(m["value"], m["decimals"], m["prefix"],
                                                                             m["suffix"])
        small = " small" if len(final) > 8 else ""
        meter = ""
        mt = meters.get(m["label"])
        if mt and mt.get("value") is not None:
            tick = (f'<b class="tick" style="left:{mt["tick"] * 100:.1f}%"></b>' if mt.get("tick") is not None else "")
            meter = (f'<div class="meter"><i class="nr-grow" style="width:{max(0.0, min(1.0, mt["value"])) * 100:.1f}%;'
                     f'background:var(--{mt.get("color", "accent")})"></i>{tick}</div>')
        tone = f' tone-{m["tone"]}' if m.get("tone") else ""
        tone += {True: " better", False: " worse"}.get(m.get("better"), "") if "better" in m else ""
        cells.append(f'<div class="nr-metric{tone}" style="animation-delay:{i * 60}ms"><span class="cap">{esc(m["label"])}</span>'
                     f'<span class="val{small}"{count_attrs(m["value"], m["decimals"], m["prefix"], m["suffix"])}>'
                     f'{esc(final)}</span>{meter}<span class="sub">{esc(m["sub"]) or "&nbsp;"}</span></div>')
    return f'<div class="nr-metrics {cls}">' + "".join(cells) + "</div>"


def swatch(tier: str) -> str:
    return f'<b class="sw" style="background:var(--{TIER_COLOR.get(tier, "c-tool")})"></b>'


def mode_swatch(mode: str) -> str:
    return f'<i class="sw m-{esc(mode)}"></i>'


# ================================================================ markdown (answers), safe subset

_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITAL = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])|(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])")
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_HEAD = re.compile(r"^(#{1,6})\s+(.*)$")
_UL = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TROW = re.compile(r"^\s*\|.*\|\s*$")
_TSEP = re.compile(r"^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*(:?-{3,}:?\s*)?\|?\s*$")
_BR = re.compile(r"&lt;br\s*/?&gt;", re.IGNORECASE)   # models put <br> in table cells: the ONLY tag allowed back


def _cells(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def _inline(text: str) -> str:
    """Escaped first; then code spans (kept verbatim), bold, italic and links (shown as text + address)."""
    out, last = [], 0
    for m in _CODE.finditer(text):
        out.append(_inline_plain(text[last:m.start()]))
        out.append(f"<code>{esc(m.group(1))}</code>")
        last = m.end()
    out.append(_inline_plain(text[last:]))
    return "".join(out)


def _inline_plain(text: str) -> str:
    t = esc(text)
    t = _LINK.sub(lambda m: f'{m.group(1)} <span class="nr-url">({m.group(2)})</span>', t)
    t = _BOLD.sub(lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>", t)
    t = _ITAL.sub(lambda m: f"<em>{m.group(1) or m.group(2)}</em>", t)
    return _BR.sub("<br>", t)


def md_html(text: str) -> str:
    """A small, safe Markdown subset for model answers: paragraphs, line breaks, headings, lists, code blocks,
    inline code, bold, italic. Everything else is shown as text. Never raw HTML."""
    lines = (text or "").replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    lst: tuple[str, list[str]] | None = None
    i = 0

    def flush_para() -> None:
        if para:
            out.append("<p>" + "<br>".join(_inline(p) for p in para) + "</p>")
            para.clear()

    def flush_list() -> None:
        nonlocal lst
        if lst:
            tag, items = lst
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(x)}</li>" for x in items) + f"</{tag}>")
            lst = None

    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            flush_para()
            flush_list()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            out.append(f"<pre><code>{esc(chr(10).join(code))}</code></pre>")
            i += 1
            continue
        if not ln.strip():
            flush_para()
            flush_list()
            i += 1
            continue
        if _TROW.match(ln) and i + 1 < len(lines) and _TSEP.match(lines[i + 1]):
            flush_para()
            flush_list()
            head = _cells(ln)
            rows = []
            i += 2
            while i < len(lines) and _TROW.match(lines[i]):
                rows.append(_cells(lines[i]))
                i += 1
            n = len(head)
            body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in (r + [""] * n)[:n]) + "</tr>"
                           for r in rows)
            out.append('<div class="nr-mdtable"><table><thead><tr>'
                       + "".join(f"<th>{_inline(c)}</th>" for c in head)
                       + f"</tr></thead><tbody>{body}</tbody></table></div>")
            continue
        if _HR.match(ln):
            flush_para()
            flush_list()
            out.append("<hr>")
            i += 1
            continue
        if m := _HEAD.match(ln):
            flush_para()
            flush_list()
            level = min(4, len(m.group(1)) + 1)
            out.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
        elif (m := _UL.match(ln)) or (m2 := _OL.match(ln)):
            flush_para()
            tag = "ul" if m else "ol"
            item = m.group(1) if m else m2.group(2)
            if lst is None or lst[0] != tag:
                flush_list()
                lst = (tag, [])
            lst[1].append(item)
        else:
            flush_list()
            para.append(ln.strip())
        i += 1
    flush_para()
    flush_list()
    return "".join(out)


# ================================================================ ROUTE: result chapters 01-07 (as views/route.py)

def _mime(data: bytes) -> str:
    if data[:4] == bytes([0x89, 0x50, 0x4E, 0x47]):
        return "image/png"
    if data[:3] == bytes([0xFF, 0xD8, 0xFF]):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return "application/octet-stream"


def request_html(res: dict) -> str:
    out = [section(1, "Request", "", first=True)]
    tv = vm.title_view(res.get("input_text") or "")
    audio = vm.audio_view(res)
    empty = "(voice question)" if audio else "(image only)"
    pic = '<img class="nr-reqimg" alt="attached image" hidden>' if res.get("has_image") else ""
    out.append(f'<div class="nr-req"><h2 class="nr-title{" italic" if tv["question"] else ""}">'
               f'{esc(tv["text"] or empty)}</h2>{pic}</div>')
    if (heard := vm.heard_line(res)) is not None:
        out.append(f'<div class="nr-heard">{esc(heard)}</div>')
    ev = vm.final_evaluation(res)
    cx = res.get("complexity") or {}
    a_type, _ = vm.answer_model(res)
    meters = {"COMPLEXITY": {"value": cx.get("score"), "color": TIER_COLOR.get(vm.TIER.get(a_type, ""), "accent")},
              "CONFIDENCE": {"value": res.get("confidence"), "tick": (ev or {}).get("threshold"),
                             "color": "c-warn" if res.get("low_confidence") else "c-ok"}}
    metrics = vm.metric_strip(res)
    for m in metrics:
        if m["label"] == "CONFIDENCE" and res.get("low_confidence"):
            m["tone"] = "warn"
        if m["label"] == "ESCALATIONS" and res.get("escalation_count"):
            m["tone"] = "warn"
    out.append(metric_strip(metrics, meters))
    return "".join(out)


def pathway_block(parts: dict, foot: str = "REPLAY OF THE RECORDED EXECUTION · TIMINGS SCALED, VALUES REAL",
                  state: str = "READY", replay: bool = True) -> str:
    """The pathway block of flow.py, as page markup (classes instead of ids; the player is js/pathway.js)."""
    button = '<div class="ctl"><button class="replay" type="button">↻ REPLAY</button></div>' if replay else ""
    return (f'<div class="nr-flow"><div class="wrap" style="height:{parts["graph_h"]}px">'
            f'<div class="left">{parts["legend"]}{button}{parts["svg"]}</div>'
            '<div class="right"><div class="term"><div class="term-head"><i class="d r"></i><i class="d y"></i>'
            f'<i class="d g"></i><span>neuroroute — trace {esc(parts["short"])}</span><span class="tag">{parts["mode"]}'
            f'</span></div><div class="term-body">{parts["term_html"]}</div></div>'
            '<div class="insp"><div class="ih"><b class="sw insp-sw"></b><span class="insp-title">REQUEST</span>'
            '<span class="hint">HOVER OR CLICK A NODE</span></div><dl class="insp-rows"></dl><p class="insp-note"></p>'
            f'</div></div></div><div class="foot"><span><b class="live"></b>{esc(foot)}</span>'
            f'<span class="state">{esc(state)}</span></div></div>')


def pathway_html(res: dict, models: dict, uid: str) -> tuple[str, dict]:
    parts = pathway_parts(res, models, uid)
    return section(2, "Pathway", vm.pathway_headline(res)) + pathway_block(parts), parts["data"]


def answer_html(res: dict, can_retry: bool = False) -> str:
    a_type, a_model = vm.answer_model(res)
    av = vm.answer_view(res)
    out = [section(3, "Answer", vm.answer_headline(res))]
    if av["failure"]:
        inner = '<div class="nr-anshead"><span class="nr-pill warn">MOCK OUTPUT</span></div>' if av["mock"] else ""
        inner += failure_html(av["failure"])
        if can_retry:
            inner += '<button class="nr-btn" type="button" data-act="retry-route">Try again</button>'
        out.append(f'<div class="nr-answer warn">{inner}</div>')
        return "".join(out)
    tier = vm.TIER.get(a_type, "tool")
    tone = "warn" if av["warning"] else (tier if tier in TIER_COLOR else "small")
    pills = [f'<span class="nr-pill">{swatch(tier)}{esc(vm.TIER_LABEL.get(a_type, a_type or "model"))}</span>']
    if a_model:
        pills.append(f'<span class="nr-pill quiet">{esc(a_model)}</span>')
    if res.get("escalation_count"):
        pills.append('<span class="nr-pill warn">after 1 escalation</span>')
    pills.append(tag_pills(av["tags"]))
    if av["mock"]:
        pills.append('<span class="nr-pill warn">MOCK OUTPUT</span>')
    head = '<div class="nr-anshead">' + "".join(pills) + "</div>"
    for line in av.get("notes") or []:
        cls = "nr-notice" if line.startswith("Backup used") else "nr-caption"
        head += f'<div class="{cls}">{esc(line)}</div>'
    if av["warning"]:
        head += f'<div class="nr-warn">▲ {esc(av["warning"])}</div>'
    if av["cached"] and can_retry:
        head += ('<button class="nr-btn" type="button" data-act="run-fresh" title="Ask the models again instead of '
                 'reusing the cached answer">Run fresh</button>')
    body = f'<div class="nr-md">{md_html(av["text"])}</div>'
    tools = ""
    if av["tools"]:
        tools = '<div class="nr-tools">' + "".join(f'<div class="nr-tool">{esc(t)}</div>' for t in av["tools"]) + "</div>"
    out.append(f'<div class="nr-answer {tone}">{head}{body}{tools}</div>')
    return "".join(out)


def why_html(res: dict, models: dict) -> str:
    cards = vm.why_cards(res, models)
    if not cards:
        return ""
    out = [section(4, "Why this path", {"lead": "Why it took ", "emph": "this path", "tail": ""})]
    cells = []
    for i, c in enumerate(cards):
        tone = TIER_COLOR.get(c["tone"], "accent")
        body = f'<p>{esc(c["text"])}</p>' if c["text"] else ""
        for it in c["items"]:
            rule = f'<div class="rule"><span>RULE · </span>{esc(it["rule"])}</div>' if it.get("rule") else ""
            body += f'<div class="item"><div class="t">{esc(it["title"])}</div><p>{esc(it["text"])}</p>{rule}</div>'
        rule = f'<div class="rule"><span>RULE · </span>{esc(c["rule"])}</div>' if c.get("rule") else ""
        sub = f'<div class="sub">{esc(c["sub"])}</div>' if c.get("sub") else ""
        cells.append(f'<div class="nr-card" style="--tone:var(--{tone});animation-delay:{i * 90}ms">'
                     f'<div class="stripe"></div><div class="in"><div class="kk"><b></b>{esc(c["kicker"])}</div>'
                     f'<h3>{esc(c["headline"])}</h3>{sub}{body}{rule}</div></div>')
    out.append('<div class="nr-cards">' + "".join(cells) + "</div>")
    return "".join(out)


def confidence_html(res: dict) -> str:
    cv = vm.confidence_view(res)
    if not cv:
        return ""
    out = [section(5, "Confidence", vm.confidence_headline(cv))]
    score, thr = cv["score"] or 0.0, cv["threshold"] or 0.0
    ring_col = "var(--c-ok)" if cv["accepted"] else "var(--c-warn)"
    verdict = ('<span class="nr-pill ok">ACCEPTED</span>' if cv["accepted"]
               else '<span class="nr-pill warn">NOT ACCEPTED</span>')
    ring = (f'<div class="nr-ringbox"><div class="nr-ring"><div class="donut" style="--p:{score:.4f};--rc:{ring_col}">'
            f'</div><b class="tick" style="transform:rotate({thr * 360:.1f}deg)" title="threshold {thr:.2f}"></b>'
            f'<div class="mid"><span class="score"{count_attrs(score, 2)}>{score:.2f}</span>'
            f'<span class="of">THRESHOLD {thr:.2f}</span></div></div>{verdict}</div>')
    rows = []
    for e in cv["earlier"]:
        rows.append(f'<div class="nr-earlier"><b>FIRST ATTEMPT · {e["score"]:.2f}</b> · {esc(e["reason"])}</div>')
    for i, s in enumerate(cv["signals"]):
        v = s["value"] or 0.0
        failed = s["passed"] is False
        flag = f'<span class="flag">{"BLOCKING · " if s["blocking"] else ""}FAILED</span>' if failed else ""
        rows.append(f'<div class="nr-sig{" fail" if failed else ""}" style="animation-delay:{i * 50}ms">'
                    f'<span class="nm">{esc(s["name"])}{flag}</span>'
                    f'<div class="track"><i class="nr-grow" style="width:{v * 100:.1f}%;animation-delay:{i * 50}ms"></i></div>'
                    f'<span class="v">{v:.2f} <small>× {s["weight"]:g}</small></span>'
                    f'<span class="dt">{esc(s["detail"])}</span></div>')
    na = ""
    if cv["not_applicable"]:
        na = ('<div class="nr-na"><span class="lbl">NOT APPLICABLE HERE ·</span>'
              + "".join(f'<span class="nr-pill quiet">{esc(n)}</span>' for n in cv["not_applicable"]) + "</div>")
    out.append(f'<div class="nr-conf">{ring}<div><div class="nr-sigs">{"".join(rows)}</div>{na}'
               f'<p class="nr-note" style="margin:18px 0 0 0">Heuristic confidence, not a calibrated probability.</p>'
               f'<div class="nr-caption" style="margin-top:4px">{esc(cv["reason"])}</div></div></div>')
    out.append(learned_html(cv.get("learned")) + voc_html(cv.get("voc")))
    return "".join(out)


def _decides_tag(decides: bool) -> str:
    return ('<span class="nr-pill ok">DECIDES (policy learned+voc)</span>' if decides
            else '<span class="nr-pill quiet">INFORMATION ONLY · the v1 rules decide</span>')


def learned_html(lv: dict | None) -> str:
    """Final Prompt 6: the learned confidence with its top 3 reasons."""
    if not lv:
        return ""
    reasons = "".join(
        f'<div class="nr-reason {"up" if r["delta"] >= 0 else "down"}"><span class="d">{r["delta"]:+.2f}</span>'
        f'<span class="t">{esc(r["label"])}</span></div>' for r in lv["reasons"])
    return (f'<div class="nr-learnedconf"><div class="hd"><span class="nr-label">LEARNED CONFIDENCE</span>'
            f'{_decides_tag(lv["decides"])}</div>'
            f'<div class="big"><strong>{(lv["p"] or 0):.2f}</strong><span>estimated chance this {esc(lv["tier"] or "")} '
            f'answer is right (the router expected {(lv["prior"] or 0):.2f} before it answered)</span></div>'
            f'<div class="nr-reasons">{reasons}</div>'
            f'<div class="nr-caption">Learned confidence, calibrated on dev (model {esc(lv["model_id"] or "?")}, '
            'live evidence only: no verifier, no second sample). Trained on a small set (116 questions), so treat '
            'it as a rough estimate.</div></div>')


def voc_html(vv: dict | None) -> str:
    """Final Prompt 6: the escalation card's expected-gain arithmetic."""
    if not vv:
        return ""
    if not vv["rows"]:
        body = '<p class="nr-caption">The strong model answered; there is no higher tier.</p>'
    else:
        trs = "".join(
            f'<tr class="{"chosen" if r["chosen"] else ""}"><td>{esc(r["tier"])}{" ◀" if r["chosen"] else ""}</td>'
            f'<td class="num">{esc(r["p_u"])}</td><td class="num">{esc(r["gain"])}</td>'
            f'<td class="num">{esc(r["cost"])}</td><td class="num {"pos" if r["positive"] else "neg"}">'
            f'{esc(r["net"])}</td></tr>' for r in vv["rows"])
        body = ('<div class="nr-tablewrap"><table class="nr-table nr-voctable"><thead><tr><th>ESCALATE TO</th>'
                '<th class="num">CHANCE RIGHT = q×P(right|right) + (1−q)×P(right|wrong)</th><th class="num">GAIN</th>'
                '<th class="num">COST × λ</th><th class="num">NET</th></tr></thead><tbody>' + trs + '</tbody></table></div>')
    return (f'<div class="nr-voc"><div class="hd"><span class="nr-label">ESCALATION · VALUE OF COMPUTATION</span>'
            f'{_decides_tag(vv["decides"])}</div>{body}<p class="sentence">{esc(vv["sentence"])}</p>'
            f'<div class="nr-caption">q = learned confidence of the {esc(vv["from"] or "")} answer ({vv["q"]:.2f}); '
            f'λ = {vv["lambda"]:g} per USD ({esc(vv["lambda_source"])}). Escalate only when NET &gt; 0; at most once. '
            'Costs are estimated at reference prices.</div></div>')


def model_chips(r: dict) -> str:
    seen, chips = set(), []
    for x in r.get("node_results") or []:
        if x["status"] == "executed" and x.get("model"):
            name = vm.model_label(x)
            if (name, x["type"]) in seen:
                continue
            seen.add((name, x["type"]))
            chips.append(f'<span class="nr-pill">{swatch(vm.TIER.get(x["type"], "tool"))}{esc(name)}'
                         f'<span style="opacity:.6">{esc(x["type"])}</span></span>')
    return "".join(chips) or '<span class="nr-pill quiet">no model answered</span>'


def contender_html(r: dict, us: bool) -> str:
    m = vm.run_metrics(r)
    who = 'Neuro<em>Route</em>' if us else "Fixed pipeline"
    how = (f"adaptive · {((r.get('plan') or {}).get('budget') or {}).get('preset', '?')} budget" if us
           else "always retrieve → strong model")
    if r.get("cached"):
        how += f" · CACHED: original run from {vm.cache_age(r)} ago"
    if vm.is_failed(r):
        how += " · DID NOT ANSWER"
    return (f'<div class="nr-contender{" us" if us else ""}"><div class="who">{who}</div>'
            f'<div class="how">{esc(how)}</div><div class="chips">{model_chips(r)}</div><div class="big">'
            f'<div><span>LATENCY</span><strong>{esc(vm.fmt_ms(m.get("total_latency_ms")))}</strong></div>'
            f'<div><span>EST. COST</span><strong>{esc(vm.fmt_usd(m.get("estimated_cost_usd")))}</strong></div>'
            f'<div><span>MODEL CALLS</span><strong>{esc(vm.fmt_int(m.get("model_calls")))}</strong></div>'
            f'</div></div>')


def compare_html(res: dict, base: dict, can_retry: bool = True) -> str:
    out = [section(6, "Versus the fixed pipeline", vm.compare_headline(res, base))]
    rows = []
    for i, r in enumerate(vm.compare_rows(res, base)):
        cls = "nr-delta better" if r["better"] else "nr-delta"
        rows.append(f'<div class="nr-row"><span class="lbl">{r["label"]}</span><div class="bars">'
                    f'<div class="b us"><span class="who">NR</span><div class="tr"><i class="nr-grow" '
                    f'style="width:{r["a_frac"] * 100:.1f}%;animation-delay:{i * 70}ms"></i></div>'
                    f'<span class="num">{esc(r["a_text"])}</span></div>'
                    f'<div class="b them"><span class="who">FIXED</span><div class="tr"><i class="nr-grow" '
                    f'style="width:{r["b_frac"] * 100:.1f}%;animation-delay:{i * 70 + 40}ms"></i></div>'
                    f'<span class="num">{esc(r["b_text"])}</span></div></div>'
                    f'<span class="{cls}">{esc(r["delta"])}</span></div>')
    fair = vm.like_for_like_note(res, base)
    out.append((f'<div class="nr-notice">{esc(fair)}</div>' if fair else "")
               + f'<div class="nr-vs">{contender_html(res, True)}{contender_html(base, False)}</div>'
               f'<div class="nr-cmp">{"".join(rows)}</div>'
               '<div class="nr-caption">Fixed pipeline = always retrieve → strong model, default budget. '
               'Green = NeuroRoute lower; outlined = same or higher. Cost = estimated cost at reference prices.</div>')
    out.append('<div class="nr-label" style="margin:26px 0 10px 0">The two answers, side by side</div>')
    sides = []
    for label, r, k in (("NEUROROUTE", res, "us"), ("FIXED PIPELINE", base, "them")):
        pills = f'<span class="nr-pill">{label}</span>'
        fv = vm.failure_view(r)
        backup = None if fv else vm.backup_notice(r)
        if not fv:
            pills += tag_pills([t for t in vm.answer_tags(r) if not (backup and t["type"] == "fallback_used")])
        body = f'<div class="nr-anshead">{pills}</div>' + (f'<div class="nr-notice">{esc(backup)}</div>' if backup else "")
        if fv:
            body += (f'<div class="nr-label">{"NeuroRoute" if k == "us" else "The fixed pipeline"} did not answer</div>'
                     + failure_html(fv, compact=True))
            if can_retry:
                body += f'<button class="nr-btn" type="button" data-act="retry-{k}">Try again</button>'
        else:
            if r.get("cached") and can_retry:
                body += f'<button class="nr-btn" type="button" data-act="fresh-{k}">Run fresh</button>'
            body += f'<div class="nr-md">{md_html(vm.CITATION.sub(lambda m: f"`[{m.group(1)}]`", r.get("final_answer") or ""))}</div>'
        sides.append(f'<div class="nr-cmpans {k}">{body}</div>')
    out.append('<div class="nr-twocol">' + "".join(sides) + "</div>")
    return "".join(out)


def compare_failed_html(fv: dict) -> str:
    return (section(6, "Versus the fixed pipeline", {"lead": "The fixed pipeline did not run: ", "emph": fv["title"],
                                                     "tail": ""})
            + failure_html(fv) + '<button class="nr-btn" type="button" data-act="retry-them">Try again</button>')


def details_html(res: dict) -> str:
    out = [section(7, "Node details", {"lead": "Every node, ", "emph": "every token", "tail": ""})]
    rows = vm.node_rows(res)
    num = {"tokens in", "tokens out", "latency ms", "est. cost $"}
    head = "".join(f'<th class="{"num" if c in num else ""}">{esc(c)}</th>' for c in rows[0]) if rows else ""
    body = []
    for r in rows:
        cells = []
        for c, v in r.items():
            if c == "type":
                cells.append(f'<td>{swatch(vm.TIER.get(v, "tool"))}{esc(v)}</td>')
            elif c == "status":
                cells.append(f'<td><span class="nr-st {esc(v)}">{esc(v)}</span></td>')
            elif c == "est. cost $":
                cells.append(f'<td class="num">{v:.6f}</td>')
            elif c == "latency ms":
                cells.append(f'<td class="num">{v:,.1f}</td>')
            elif c in num:
                cells.append(f'<td class="num">{v:,}</td>')
            else:
                cells.append(f'<td>{esc(v)}</td>')
        body.append(f'<tr class="{"esc" if r["plan"] == "escalation" else ""}">' + "".join(cells) + "</tr>")
    out.append(f'<div class="nr-tablewrap"><table class="nr-table"><thead><tr>{head}</tr></thead>'
               f'<tbody>{"".join(body)}</tbody></table></div>')
    plans = {"plan": res.get("plan") or {}}
    if res.get("amended_plan"):
        plans["amended_plan (escalation)"] = res["amended_plan"]
    out.append('<details class="nr-expander"><summary>Raw plan JSON</summary>'
               f'<pre class="nr-json">{esc(json.dumps(plans, indent=2, ensure_ascii=False))}</pre></details>')
    return "".join(out)


def result_view(result: dict, models: dict, *, baseline: dict | None = None, baseline_error: dict | None = None,
                can_retry: bool = True, uid: str = "r") -> dict[str, Any]:
    """Chapters 01-07 for one /route response or trace line (route.render_result)."""
    res = vm.normalize(result)
    path, data = pathway_html(res, models, uid)
    compare = ""
    if baseline is not None:
        compare = compare_html(res, vm.normalize(baseline), can_retry)
    elif baseline_error is not None:
        compare = compare_failed_html(vm.api_error_view(baseline_error) or vm.error_view("unknown"))
    chapters = {"request": request_html(res), "pathway": path, "answer": answer_html(res, can_retry),
                "why": why_html(res, models), "confidence": confidence_html(res), "compare": compare,
                "details": details_html(res)}
    return {"chapters": {k: csp_safe(v) for k, v in chapters.items()}, "pathway": data,
            "request_id": res.get("request_id"), "mock": bool(res.get("mock")), "cached": bool(res.get("cached"))}


# ================================================================ live pathway (a run in progress) + preview

WAITING = "…"


def live_pathway(partial: dict, models: dict, uid: str) -> dict[str, Any]:
    """The pathway of a run still in progress, laid out from what the events said so far (plan, finished nodes,
    checks, escalation). Stages and nodes not reached yet show '…' and are greyed by the page."""
    res = vm.normalize(partial)
    evals = {e.get("plan_id") for e in res.get("evaluations") or [] if e}
    layout = vm.layout_graph(res, models)
    plans = [p for p in (res.get("plan"), res.get("amended_plan")) if p]
    for n in layout["nodes"]:
        if n["key"] == "s:output" and not res.get("termination_reason"):
            n["sub"] = WAITING
        elif n["key"].startswith("s:check"):
            k = int(n["key"][-1])
            if k >= len(plans) or plans[k].get("plan_id") not in evals:
                n["sub"] = WAITING
    from dashboard.components.pathway import _inspector_data, _legend, _svg
    parts = {"svg": _svg(layout, uid), "legend": _legend(), "term_html": "",
             "graph_h": max(int(layout["height"]) + 2, 500), "short": (res.get("request_id") or "?").replace("req_", "")[:10],
             "mode": "MOCK" if res.get("mock") else "REAL"}
    return {"html": csp_safe(pathway_block(parts, foot="LIVE · EACH STEP LIGHTS UP AS IT RUNS", state="RUNNING",
                                           replay=False)),
            "inspect": _inspector_data(res, layout),
            "keys": [n["key"] for n in layout["nodes"]], "lanes": len(layout["lanes"])}


FEATURE_WORDS = {
    "image": "an image is attached", "math": "a calculation", "many_numbers": "many numbers",
    "multi_step": "several steps", "multi_step_extra": "several steps", "several_questions": "several questions",
    "high_stakes_domain": "a high-stakes topic", "high_stakes_intent": "asks for advice or a decision",
    "code": "about code", "generative_task": "a writing task", "ambiguity": "vague or open-ended",
    "retrieval": "matches the handbook", "length": "long (a weak signal)",
}
CATEGORY_WORD = {"trivial": "Trivial", "simple": "Simple", "moderate": "Moderate", "complex": "Complex",
                 "high_risk": "High-risk"}
TIERS = ("small", "medium", "strong")


def _feature_tier(name: str, plan: dict) -> str:
    types = {n["type"] for n in plan["nodes"]}
    answer = next((n for n in plan["nodes"] if n["id"] == plan.get("answer_node")), None)
    answer_tier = vm.TIER.get(answer["type"], "small") if answer else "small"
    if name == "retrieval" and "retrieve" in types:
        return "tool"
    if name in ("math", "many_numbers") and "calculator" in types:
        return "tool"
    if name.startswith("high_stakes") and "verify" in types:
        return "verify"
    if name == "image" and "vision" in types:
        return "vision"
    return answer_tier


def echo_html(text: str, live: dict) -> str:
    """The question with the words that triggered each rule underlined in the colour of the node they caused.
    Spans count characters (code points), as Python does."""
    spans = []
    for f in live.get("features") or []:
        for a, b in f.get("spans") or []:
            spans.append((a, b, f))
    spans.sort(key=lambda s: (s[0], -s[1]))
    out, pos = [], 0
    for a, b, f in spans:
        if a < pos or a >= len(text):
            continue
        b = min(b, len(text))
        out.append(esc(text[pos:a]))
        tier = _feature_tier(f["name"], live["plan"])
        word = FEATURE_WORDS.get(f["name"], f["name"].replace("_", " "))
        out.append(f'<mark class="nr-trig" tabindex="0" style="--tone:var(--{TIER_COLOR.get(tier, "c-tool")})" '
                   f'title="{esc(word)} ({esc(f["name"])}, +{f["weight"]:.2f})">{esc(text[a:b])}</mark>')
        pos = b
    out.append(esc(text[pos:]))
    return "".join(out), bool(spans)


def preview_partial(text: str, live: dict, has_image: bool) -> dict:
    plan = dict(live["plan"])
    plan.setdefault("plan_id", "preview")
    plan["budget"] = live.get("budget") or {}
    return {"mode": "adaptive", "input_text": text, "has_image": has_image, "plan": plan, "node_results": [],
            "complexity": {"score": live["score"], "category": live["category"], "reasons": live.get("reasons") or [],
                           "needs_retrieval": (live.get("needs") or {}).get("retrieval"),
                           "needs_tool": (live.get("needs") or {}).get("tool"),
                           "needs_verification": (live.get("needs") or {}).get("verification")}}


def _plan_words(plan: dict) -> str:
    names = {"llm_small": "small model", "llm_medium": "medium model", "llm_strong": "strong model",
             "vision": "vision model", "retrieve": "handbook search", "calculator": "calculator", "verify": "checker",
             "transcribe": "speech-to-text"}
    return " → ".join(names.get(n["type"], n["type"]) for n in plan["nodes"])


def preview_view(text: str, live: dict, models: dict, has_image: bool = False) -> dict[str, Any]:
    """Chapter 00, LIVE PREVIEW: the plan for what is typed so far ($0, no model called), in the dashboard's design."""
    plan = live["plan"]
    partial = preview_partial(text, live, has_image)
    res = vm.normalize(partial)
    layout = vm.layout_graph(res, models)
    for n in layout["nodes"]:
        if n["key"].startswith("s:check") or n["key"] == "s:output":
            n["sub"] = "after the run"
    from dashboard.components.pathway import _inspector_data, _legend, _svg
    est = live.get("estimate") or {}
    p, a = est.get("plan") or {}, est.get("always_strong") or {}
    lines = [("·", "estimate", f"complexity {live['score']:.2f} · {live['category'].replace('_', ' ')}", "", ""),
             ("·", "plan", f"{len(plan['nodes'])} nodes · {_plan_words(plan)}", "", "")]
    for n in plan["nodes"]:
        cond = vm.SHORT_CONDITION.get(n.get("condition"), "") if n.get("condition") not in (None, "always") else ""
        lines.append(("○", n["type"], f"planned · {models.get(n['type'], '') or 'tool'}"
                      + (f" · {cond}" if cond else ""), "", "dim"))
    lines.append(("$", "cost", f"~{vm.fmt_usd(p.get('cost_usd'))} · {p.get('model_calls', 0)} model call(s) · "
                               f"always-strong ~{vm.fmt_usd(a.get('cost_usd'))}", "estimated", "green"))
    lines.append(("✓", "preview", "$0 · no model called", "", "green"))
    term = "".join(f'<div class="ln {cls}"><span class="g">{esc(g)}</span><span class="n">{esc(nm)}</span>'
                   f'<span class="m">{esc(m)}</span><span class="r">{esc(r)}</span></div>'
                   for g, nm, m, r, cls in lines)
    parts = {"svg": _svg(layout, "p"), "legend": _legend(), "term_html": term,
             "graph_h": max(int(layout["height"]) + 2, 500), "short": "preview", "mode": "$0 · NO MODEL"}
    echo, has_spans = echo_html(text, live)
    head = {"lead": "Plan: ", "emph": _plan_words(plan), "tail": " · $0, no model called"}
    out = [section(0, "Live preview", head, first=True)]
    out.append(f'<p class="nr-echo">{echo}</p>' + (
        '<div class="nr-caption">UNDERLINED = THE WORDS THAT TRIGGERED A RULE, IN THE COLOUR OF THE STEP THEY ADDED. '
        'HOVER ONE TO SEE WHICH.</div>' if has_spans else ""))
    out.append(pathway_block(parts, foot="PREVIEW · THE PLAN FOR WHAT YOU TYPED · NOTHING RUNS UNTIL YOU PRESS ROUTE",
                             state="$0 · NO MODEL CALLED", replay=False))
    out.append(_preview_cards(live))
    return {"html": csp_safe("".join(out)), "inspect": _inspector_data(res, layout), "learned": live.get("learned"),
            "score": live["score"], "category": live["category"]}


def _preview_cards(live: dict) -> str:
    est = live.get("estimate") or {}
    p, a = est.get("plan") or {}, est.get("always_strong") or {}
    feats = sorted(live.get("features") or [], key=lambda f: -f["weight"])[:4]
    reasons = "".join(f'<div class="item"><div class="t">{esc(FEATURE_WORDS.get(f["name"], f["name"]))} · '
                      f'+{f["weight"]:.2f}</div><p>{esc(f.get("evidence") or "")}</p></div>' for f in feats)
    if not feats:
        reasons = '<p>No difficulty signals: a plain, short question.</p>'
    score = live["score"]
    tone = {"trivial": "c-small", "simple": "c-small", "moderate": "c-medium", "complex": "c-strong",
            "high_risk": "c-strong"}.get(live["category"], "accent")
    c1 = (f'<div class="nr-card" style="--tone:var(--{tone})"><div class="stripe"></div><div class="in">'
          f'<div class="kk"><b></b>ESTIMATE · RULES, NO MODEL</div>'
          f'<h3>{esc(CATEGORY_WORD.get(live["category"], live["category"]))}</h3>'
          f'<div class="sub">score {score:.2f} of 1 · {esc(str(live.get("task_type") or "").replace("_", " "))}</div>'
          f'<div class="meter"><i style="width:{max(0.0, min(1.0, score)) * 100:.1f}%;background:var(--{tone})"></i></div>'
          f'{reasons}<div class="rule"><span>RULE · </span>{esc("; ".join((live.get("reasons") or [])[:2]) or "no rule fired")}'
          '</div></div></div>')
    saving = None
    if (a.get("cost_usd") or 0) > 0 and p.get("cost_usd") is not None:
        saving = 1 - p["cost_usd"] / a["cost_usd"]
    if saving is None:
        verdict = "Cost not known"
    elif saving > 0.005:
        verdict = f"About {saving * 100:.0f}% cheaper"
    elif saving < -0.005:
        verdict = f"About {-saving * 100:.0f}% dearer"
    else:
        verdict = "About the same cost"
    budget = ""
    if live.get("budget_feasible") is False or live.get("deadline_ok_estimated") is False:
        msg = live.get("budget_line") or ""
        if live.get("deadline_ok_estimated") is False:
            msg += " The deadline may be too short for this plan (estimated)."
        budget = f'<div class="nr-warn">▲ {esc(msg.strip())}</div>'
    c2 = ('<div class="nr-card" style="--tone:var(--accent)"><div class="stripe"></div><div class="in">'
          '<div class="kk"><b></b>COST · VS ALWAYS-STRONG · ESTIMATED</div>'
          f'<h3>{esc(verdict)}</h3><div class="sub">than sending it to the strong model</div>'
          '<table class="nr-mini"><thead><tr><th></th><th class="num">THIS PLAN</th><th class="num">ALWAYS-STRONG</th>'
          f'</tr></thead><tbody><tr><td>EST. COST</td><td class="num">{esc(vm.fmt_usd(p.get("cost_usd")))}</td>'
          f'<td class="num">{esc(vm.fmt_usd(a.get("cost_usd")))}</td></tr>'
          f'<tr><td>EST. TIME</td><td class="num">{esc(vm.fmt_ms(p.get("latency_p50_ms")))}</td>'
          f'<td class="num">{esc(vm.fmt_ms(a.get("latency_p50_ms")))}</td></tr>'
          f'<tr><td>MODEL CALLS</td><td class="num">{esc(vm.fmt_int(p.get("model_calls")))}</td>'
          f'<td class="num">{esc(vm.fmt_int(a.get("model_calls")))}</td></tr></tbody></table>'
          f'{budget}<p>{esc(live.get("budget_line") or "")}</p>'
          f'<div class="rule"><span>NOTE · </span>{esc(est.get("label") or "estimated before running")}'
          + (" · some prices unknown" if p.get("prices_known") is False else "") + "</div></div></div>")
    c3 = ('<div class="nr-card nr-learned" style="--tone:var(--c-vision)"><div class="stripe"></div><div class="in">'
          '<div class="kk"><b></b>LEARNED ROUTER · EXPERIMENTAL</div><div class="nr-learned-body"></div></div></div>')
    notes = " ".join(x for x in (live.get("memory_note"), live.get("audio_note")) if x)
    return (f'<div class="nr-cards nr-preview-cards">{c1}{c2}{c3}</div>'
            + (f'<div class="nr-caption">{esc(notes)}</div>' if notes else ""))


# ================================================================ scenario chips (as route.scenarios)

def scenarios() -> list[dict[str, Any]]:
    """The demo requests of scripts/demo_scenarios.py, never retyped here (same list as the dashboard's chips)."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.demo_scenarios import SCENARIOS
    by_name = {name: text for name, text, _, _ in SCENARIOS if text}
    handbook = by_name.get("handbook (2 docs)", "")
    return [{"name": name, "text": text or handbook, "image": image, "preset": preset}
            for name, text, image, preset in SCENARIOS]


# ================================================================ status strip + traces

def status_strip_html(health: dict | None, recent_kind: str | None = None) -> str:
    items = vm.status_strip(health, {"kind": recent_kind} if recent_kind else None)
    return ('<div class="nr-status">' + "".join(
        f'<span>{esc(i["label"])} <b class="{i["tone"]}">{esc(i["value"])}</b></span>' for i in items) + "</div>")


def _num(v: float | None, d: int = 2, missing: str = "none") -> str:
    return missing if v is None else f"{v:.{d}f}"


def traces_table(traces: list[dict], query: str = "", selected: str | None = None) -> dict[str, Any]:
    rows = vm.trace_rows(traces, query)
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
            tags += f'<span class="tag esc" title="{esc(r["failure"])}">NOT ANSWERED</span>'
            tags += f'<div class="nr-caption">{esc(r["failure"])}</div>'
        mem = esc(r["memory"]) + (' <span class="tag esc">LEARNED</span>' if r["learned"] else "")
        img = '<span class="tag img">IMG</span>' if r["has_image"] else ""
        img += '<span class="tag aud">AUDIO</span>' if r.get("has_audio") else ""
        cls = "sel" if r["request_id"] == selected else ""
        body.append(f'<tr class="{cls}" data-rid="{esc(r["request_id"])}" tabindex="0">'
                    f'<td>{esc(r["time"])}</td><td class="wrap">{img}{esc(r["text"]) or "<i>(image only)</i>"}</td>'
                    f'<td class="num">{_num(r["complexity"], missing="fixed pipeline")}'
                    f'{" · " + esc(r["category"]) if r["category"] else ""}</td>'
                    f'<td class="num">{r["nodes"]}</td><td class="num">{vm.fmt_ms(r["latency_ms"])}</td>'
                    f'<td class="num">{vm.fmt_usd(r["cost"])}</td>'
                    f'<td class="num">{_num(r["confidence"], missing="not answered" if r["failure"] else "not scored")}</td>'
                    f'<td>{mem}</td><td>{esc((r["mode"] or "").replace("_", " "))}{tags}</td></tr>')
    if not body:
        body.append('<tr><td colspan="9" class="empty">No trace matches this search.</td></tr>')
    return {"html": csp_safe(f'<div class="nr-tablewrap tall"><table class="nr-table traces clickable"><thead>{head}'
                             f'</thead><tbody>{"".join(body)}</tbody></table></div>'),
            "ids": [r["request_id"] for r in rows],
            "labels": {r["request_id"]: f'{r["time"]} · {r["text"][:70] or "(image only)"}' for r in rows}}


# ================================================================ BENCHMARK (as views/benchmark.py)

_cache: dict[str, tuple[float, Any]] = {}
_lock = threading.Lock()


def _cached(path: Path, load) -> Any:
    key = str(path)
    mt = path.stat().st_mtime if path.exists() else 0.0
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == mt:
            return hit[1]
    value = load(path)
    with _lock:
        _cache[key] = (mt, value)
    return value


def _read_json(path: Path) -> dict:
    return _cached(path, lambda p: json.loads(p.read_text(encoding="utf-8")))


def _read_rows(path: Path) -> list[dict]:
    def load(p: Path) -> list[dict]:
        rows = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
        return rows
    return _cached(path, load)


def list_runs(results_dir: Path | None = None) -> list[dict[str, Any]]:
    results_dir = RESULTS if results_dir is None else results_dir
    runs = []
    if not results_dir.exists():
        return runs
    for d in sorted(results_dir.iterdir()):
        rj, sj = d / "run.json", d / "summary.json"
        if not (rj.exists() and sj.exists()):
            continue
        try:
            run, summ = _read_json(rj), _read_json(sj)
        except (OSError, json.JSONDecodeError):
            continue
        if run.get("protocol") == "forced_tier_v1":
            continue
        runs.append({"run_id": run.get("run_id", d.name), "dir": str(d), "mock": bool(run.get("mock")),
                     "created": run.get("created"), "total_cases": summ.get("total_cases")})
    return runs


def ordered_runs(runs: list[dict]) -> list[dict]:
    order = sorted(runs, key=lambda r: (r["mock"], r.get("created") or ""))
    return [r for r in order if not r["mock"]][::-1] + [r for r in order if r["mock"]][::-1]


def load_run(run_dir: str) -> dict[str, Any]:
    d = Path(run_dir)
    raw, audit = d / "raw" / "results.jsonl", d / "AUDIT.md"
    return {"run": _read_json(d / "run.json"), "summary": _read_json(d / "summary.json"),
            "rows": _read_rows(raw) if raw.exists() else [],
            "audit": vm.audit_result(audit.read_text(encoding="utf-8")) if audit.exists() else None}


def pricing_info() -> dict[str, Any]:
    import yaml

    def load(p: Path) -> dict:
        if not p.exists():
            return {}
        text = p.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        models = data.get("models") or {}
        todo = sum(1 for name in models if any(name in ln and "TODO-VERIFY" in ln for ln in text.splitlines()))
        return {"model_count": len(models), "todo_verify": todo,
                "free_providers": sorted(k for k, v in (data.get("providers") or {}).items()
                                         if (v or {}).get("free_tier"))}
    return _cached(PRICING, load)


def category_table(summary: dict) -> str:
    rows = vm.category_rows(summary)
    modes = vm.run_modes(summary)
    head = ('<tr><th>CATEGORY</th><th class="num">CASES</th>'
            + "".join(f'<th class="num">{mode_swatch(m)}{esc(vm.MODE_LABEL[m]).upper()} ACC.</th>' for m in modes)
            + '<th class="num">NEUROROUTE COST</th><th class="num">FIXED COST</th><th class="num">COST Δ</th></tr>')
    body = []
    for r in rows:
        cells = [f'<td><b>{esc(r["category"])}</b></td>', f'<td class="num">{r["n"] if r["n"] is not None else "none"}</td>']
        best = max((v for v in r["acc"].values() if v is not None), default=None)
        for m in modes:
            v = r["acc"][m]
            mark = " top" if v is not None and v == best else ""
            cells.append(f'<td class="num{mark}">{vm.pct(v)}</td>')
        cells.append(f'<td class="num">{vm.fmt_usd(r["cost"]["adaptive"])}</td>')
        cells.append(f'<td class="num">{vm.fmt_usd(r["cost"][vm.FIXED])}</td>')
        tone = {True: "better", False: "worse"}.get(r["better"], "")
        cells.append(f'<td class="num"><span class="nr-delta {tone}">{esc(r["cost_delta"])}</span></td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="nr-tablewrap"><table class="nr-table"><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def confidence_table(cq: dict) -> str:
    body = []
    for r in vm.confidence_rows(cq):
        cls = ' class="grp"' if r["kind"] == "group" and r["label"].startswith("accepted") else ""
        body.append(f'<tr{cls}><td><b>{esc(r["label"])}</b></td><td class="num">{r["n"]}</td>'
                    f'<td class="num">{vm.pct(r["accuracy"])}</td></tr>')
    left = cq.get("left_out") or {}
    foot = (f'{esc(cq.get("label", ""))}. Left out: {left.get("ungraded", 0)} ungraded, '
            f'{left.get("missing_first_pass", 0)} without a first-pass confidence.')
    return (f'<div class="nr-chartcard"><h3 class="nr-h3">{headline_html(vm.confidence_quality_headline(cq))}</h3>'
            '<div class="nr-tablewrap"><table class="nr-table"><thead><tr><th>FIRST-PASS CONFIDENCE</th>'
            '<th class="num">ANSWERS</th><th class="num">ACCURACY</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div><p class="nr-meta">{foot}</p></div>')


def _grade_cell(r: dict | None) -> str:
    if not r:
        return '<td class="c"><span class="nr-st skipped">NOT RUN</span></td>'
    if r.get("status") != "ok":
        fv = vm.row_failure(r) or vm.error_view("unknown")
        return (f'<td class="c"><span class="nr-st warn" title="{esc(fv["title"])} · {esc(fv["raw"])}">'
                f'{esc(fv["short"]).upper()}</span></td>')
    if r.get("correct") is None:
        return '<td class="c"><span class="nr-st skipped">N/A</span></td>'
    ok = r["correct"]
    return f'<td class="c"><span class="nr-mark {"ok" if ok else "bad"}">{"✓" if ok else "✗"}</span></td>'


def case_table(cases: list[dict], selected: str | None, modes: list[str] | None = None) -> str:
    modes = modes or list(vm.MODE_ORDER)
    head = ('<tr><th>CASE</th><th>CATEGORY</th><th>REQUEST</th>'
            + "".join(f'<th class="c">{mode_swatch(m)}{esc(vm.MODE_LABEL[m]).upper()}</th>' for m in modes)
            + '<th class="num">NEUROROUTE COST</th><th class="num">LATENCY</th><th>ESCALATED</th></tr>')
    body = []
    for c in cases:
        ad = c["modes"].get("adaptive") or {}
        text = c["input"] if len(c["input"]) <= 64 else c["input"][:63].rstrip() + "…"
        if c.get("image"):
            text = "[image] " + text
        esc_txt = vm.escalation_outcome(ad) or ""
        esc_cell = (f'<span class="nr-st esc" title="{esc(esc_txt)}">{esc(vm.ESC_SHORT[esc_txt])}</span>'
                    if esc_txt else "")
        cls = "sel" if c["case_id"] == selected else ""
        body.append(f'<tr class="{cls}" data-case="{esc(c["case_id"])}" tabindex="0"><td><b>{esc(c["case_id"])}</b></td>'
                    f'<td>{esc(c["category"])}</td><td class="wrap">{esc(text)}</td>'
                    + "".join(_grade_cell(c["modes"].get(m)) for m in modes)
                    + f'<td class="num">{vm.fmt_usd(ad.get("estimated_cost_usd"))}</td>'
                    f'<td class="num">{vm.fmt_ms(ad.get("latency_ms"))}</td>'
                    f'<td>{esc_cell}</td></tr>')
    if not body:
        body.append('<tr><td colspan="9" class="empty">No case matches these filters.</td></tr>')
    return (f'<div class="nr-tablewrap tall"><table class="nr-table cases clickable"><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def case_detail(case: dict) -> str:
    pic = ""
    if case.get("image"):
        path = IMAGES / case["image"]
        if path.exists() and path.resolve().parent == IMAGES.resolve():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            pic = f'<img src="data:image/png;base64,{b64}" alt="case image">'
    expected = case.get("expected")
    exp = ", ".join(map(str, expected)) if isinstance(expected, list) else str(expected or "")
    out = [f'<div class="nr-req"><h2 class="nr-title italic">{esc(case["input"])}</h2>{pic}</div>'
           f'<p class="nr-meta">CASE {esc(case["case_id"])} · {esc(case["category"]).upper()} · GRADER '
           f'{esc(case.get("grader") or "not set").upper()} · EXPECTED: {esc(exp or "not set")}</p>']
    sides = []
    for s in vm.case_side_by_side(case):
        tone = "ok" if s["grade"] == "correct" else ("bad" if s["grade"] == "incorrect" else "na")
        body = (f'<div class="nr-side {s["mode"]}"><div class="hd">{mode_swatch(s["mode"])}<b>{esc(s["label"]).upper()}</b>'
                f'<span class="nr-grade {tone}">{esc(s["grade"]).upper()}{" · LLM JUDGE" if s["judge"] else ""}</span></div>'
                f'<div class="nums"><span>{vm.fmt_usd(s["cost"])}</span><span>{vm.fmt_ms(s["latency_ms"])}</span>'
                f'<span>{esc(" → ".join(s["models"]) or "no model answered")}</span></div>'
                + (failure_html(s["failure"], compact=True) if s["failure"] and not s["answer"]
                   else f'<div class="ans">{esc(s["answer"])}</div>')
                + f'<div class="why">{esc(s["detail"])}</div></div>')
        if s["request_id"]:
            body += (f'<button class="nr-link" type="button" data-act="open-pathway" data-rid="{esc(s["request_id"])}" '
                     f'data-label="{esc(s["label"])}">[ Open pathway ]</button>')
        sides.append(f'<div class="nr-sidecard {"us" if s["mode"] == "adaptive" else ""}">{body}</div>')
    out.append(f'<div class="nr-sides n{len(sides)}">' + "".join(sides) + "</div>")
    return "".join(out)


def _filter_cases(cases: list[dict], mode: str, category: str, outcome: str, escalated: str) -> list[dict]:
    return vm.filter_cases(cases, mode=mode or "adaptive", category=None if category in (None, "", "all") else category,
                           outcome=None if outcome in (None, "", "all") else outcome,
                           escalated=None if escalated in (None, "", "all") else escalated)


def benchmark_view(run_id: str | None = None, split: str | None = None, *, mode: str = "adaptive",
                   category: str = "all", outcome: str = "all", escalated: str = "all",
                   case_id: str | None = None) -> dict[str, Any]:
    """The Benchmark page: run picker data, chapters 01-04 + footnotes as HTML, and the chart data the page draws."""
    runs = list_runs()
    if not runs:
        return {"empty": True, "html": csp_safe(
            section(1, "Benchmark", {"lead": "", "emph": "No benchmark results found", "tail": " in results/."},
                    first=True) + '<p class="nr-body">Each run lives in results/&lt;run&gt;/ with run.json and '
            'summary.json. No runs were found, so there is nothing to chart yet.</p>')}
    by_id = {r["run_id"]: r for r in runs}
    if run_id not in by_id:
        run_id = vm.default_run(runs)
    if run_id is None:
        return {"empty": True, "runs": _run_options(runs), "html": hint(
            "No REAL run found in results/. A mock run can be opened but is never the default.")}
    data = load_run(by_id[run_id]["dir"])
    splits = vm.split_options(data["summary"])
    if splits and split not in splits:
        split = "combined"
    if not splits:
        split = None
    run = data["run"]
    summary = vm.split_summary(data["summary"], split)
    rows = vm.split_rows(data["rows"], split, run)
    out = []
    if run.get("mock"):
        out.append('<div class="nr-mockbar">■ MOCK RUN: simulated outputs, excluded from benchmark claims</div>')
    out.append(section(1, "Benchmark", vm.bench_lead(summary), first=True))
    out.append(f'<p class="nr-meta">{esc(vm.run_label(by_id[run_id]))} · MODELS: '
               + esc(" · ".join(f"{k} {v}" for k, v in (run.get("role_labels") or {k: vm.short_model(v) for k, v in
                                                                            (run.get("models") or {}).items()}).items()))
               + "</p>")
    out.append(metric_strip(vm.bench_metrics(summary), cls="six"))
    if not data["rows"]:
        out.append(hint(f"No per-case results found in results/{run_id}/raw/results.jsonl, so the latency chart, the "
                        "escalation chart and the case table can't be drawn. The summary numbers above come from "
                        "summary.json."))
    lc = summary.get("learning_curve")
    cq = (summary.get("confidence_quality") or {}).get("adaptive")
    n_views = 4 + bool(lc) + bool(cq)
    charts = {"acc": {"headline": headline_html(vm.acc_cost_headline(summary)), "points": vm.acc_cost_points(summary)},
              "cat": {"headline": headline_html(vm.cost_category_headline(summary)),
                      "rows": vm.cost_by_category(summary),
                      "categories": [r["category"] for r in vm.category_rows(summary)]}}
    no_rows = (f"No per-case results found in results/{run_id}/raw/results.jsonl." if not data["rows"]
               else "No cases in this split, so there is nothing to chart here.")
    if rows:
        eo = vm.escalation_outcomes(rows)
        charts["lat"] = {"headline": headline_html(vm.latency_headline(summary)), "points": vm.latency_points(rows)}
        charts["esc"] = {"headline": headline_html(vm.escalation_headline(eo)), "bars": eo["bars"]}
    if lc:
        charts["learn"] = {"headline": headline_html(vm.learning_headline(lc)), "points": vm.learning_points(lc)}
    charts_html = section(2, "Charts", {"lead": f"{['Four', 'Five', 'Six'][n_views - 4]} views of ",
                                        "emph": "the same run", "tail": ""})
    grid = ['<div class="nr-chartcard" data-chart="acc"></div>',
            '<div class="nr-chartcard" data-chart="lat"></div>' if rows else hint(no_rows),
            '<div class="nr-chartcard" data-chart="cat"></div>',
            '<div class="nr-chartcard" data-chart="esc"></div>' if rows else hint(no_rows)]
    if lc:
        grid.append('<div class="nr-chartcard" data-chart="learn"></div>')
    if cq:
        grid.append(confidence_table(cq))
    charts_html += '<div class="nr-chartgrid">' + "".join(grid) + "</div>"
    out.append(charts_html)
    out.append(section(3, "By category", {"lead": "Accuracy and cost ", "emph": "per category", "tail": ""}))
    out.append(category_table(summary))
    cases = vm.case_table(rows)
    out.append(section(4, "Cases", {"lead": f"All {len(cases)} cases, ", "emph": "every answer", "tail": " side by side"}))
    out.append('<div class="nr-casefilters"></div><div class="nr-cases"></div><div class="nr-casedetail"></div>')
    notes = vm.bench_footnotes(summary, run, pricing_info(), data["audit"])
    foot = '<div class="nr-foot">' + "".join(f"<p>{esc(n)}</p>" for n in notes) + "</div>"
    cases_part = cases_view(run_id, split, mode=mode, category=category, outcome=outcome, escalated=escalated,
                            case_id=case_id)
    return {"empty": False, "run_id": run_id, "split": split, "splits": splits,
            "split_labels": {s: vm.SPLIT_LABEL.get(s, s) for s in splits}, "runs": _run_options(runs),
            "mock": bool(run.get("mock")), "html": csp_safe("".join(out)), "foot": csp_safe(foot), "charts": charts,
            "modes": vm.run_modes(summary), "mode_labels": vm.MODE_LABEL,
            "categories": [r["category"] for r in vm.category_rows(summary)], "cases": cases_part}


def _run_options(runs: list[dict]) -> list[dict]:
    return [{"id": r["run_id"], "label": vm.run_label(r), "mock": r["mock"]} for r in ordered_runs(runs)]


def cases_view(run_id: str | None, split: str | None, *, mode: str = "adaptive", category: str = "all",
               outcome: str = "all", escalated: str = "all", case_id: str | None = None) -> dict[str, Any]:
    by_id = {r["run_id"]: r for r in list_runs()}
    if run_id not in by_id:
        return {"html": "", "ids": [], "detail": ""}
    data = load_run(by_id[run_id]["dir"])
    if split not in vm.split_options(data["summary"]):
        split = None
    rows = vm.split_rows(data["rows"], split, data["run"])
    summary = vm.split_summary(data["summary"], split)
    if mode not in vm.run_modes(summary):
        mode = "adaptive"
    shown = _filter_cases(vm.case_table(rows), mode, category, outcome, escalated)
    ids = [c["case_id"] for c in shown]
    if case_id not in ids:
        case_id = ids[0] if ids else None
    detail = case_detail(next(c for c in shown if c["case_id"] == case_id)) if case_id else ""
    return {"html": csp_safe(case_table(shown, case_id, vm.run_modes(summary))), "ids": ids, "selected": case_id,
            "labels": {c["case_id"]: f'{c["case_id"]} · {c["category"]} · {c["input"][:70]}' for c in shown},
            "detail": csp_safe(detail)}
