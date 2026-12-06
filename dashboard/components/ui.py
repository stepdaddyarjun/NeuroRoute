"""Small UI helpers: fonts + theme injection (light / night), section headers, metric cards, brand mark."""
from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard.components import brand

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FONTS = ASSETS / "fonts"

# family, file, style, weight (Newsreader is one variable font covering 400-500)
FONT_FILES = {
    "display": [("Instrument Serif", "InstrumentSerif-Regular.woff2", "normal", "400"),
                ("Instrument Serif", "InstrumentSerif-Italic.woff2", "italic", "400")],
    "body": [("Newsreader", "Newsreader-Variable.woff2", "normal", "400 500")],
    "mono": [("JetBrains Mono", "JetBrainsMono-Regular.woff2", "normal", "400"),
             ("JetBrains Mono", "JetBrainsMono-Medium.woff2", "normal", "500 700")],
}
THEMES = ("light", "dark")


@st.cache_resource(show_spinner=False)
def font_css(groups: tuple[str, ...] = ("display", "body", "mono")) -> str:
    """@font-face rules with the woff2 files inlined as base64 (no CDN, no network). Built once per process."""
    rules = []
    for g in groups:
        for family, fname, style, weight in FONT_FILES[g]:
            b64 = base64.b64encode((FONTS / fname).read_bytes()).decode("ascii")
            rules.append(f"@font-face{{font-family:'{family}';font-style:{style};font-weight:{weight};"
                         f"font-display:block;src:url(data:font/woff2;base64,{b64}) format('woff2');}}")
    return "\n".join(rules)


@st.cache_resource(show_spinner=False)
def theme_css(theme: str) -> str:
    logo = brand.data_uri(brand.logo_svg(theme))
    return "\n".join([font_css(), brand.css_vars(theme), f".nr-logo{{background-image:url({logo});}}",
                      (ASSETS / "theme.css").read_text(encoding="utf-8")])


def current_theme() -> str:
    t = st.session_state.get("theme", "light")
    return t if t in THEMES else "light"


def inject_theme() -> None:
    st.html(f"<style>{theme_css(current_theme())}</style>")


@st.cache_resource(show_spinner=False)
def hero_art(theme: str) -> str:
    return brand.data_uri(brand.hero_svg(theme))


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def headline_html(h: dict | str) -> str:
    """{'lead','emph','tail'} -> lead <em>emph</em> tail (the emphasised part is italic, accent colour)."""
    if isinstance(h, str):
        return esc(h)
    return f'{esc(h.get("lead", ""))}<em>{esc(h.get("emph", ""))}</em>{esc(h.get("tail", ""))}'


def section(num: int | None, kicker: str, headline: dict | str, first: bool = False) -> None:
    n = "··" if num is None else f"{num:02d}"
    st.html(f'<div class="nr-sec{" first" if first else ""}"><div class="nr-kick"><span class="n">{n}</span>'
            f'<span class="k">{esc(kicker.upper())}</span><span class="r"></span></div>'
            f'<h2 class="nr-h2">{headline_html(headline)}</h2></div>')


def mono_block(text: str) -> None:
    st.html(f'<div class="nr-codeblock">{esc(text)}</div>')


def hint(text: str) -> None:
    st.html(f'<div class="nr-hint">{esc(text)}</div>')


def failure_html(fv: dict, compact: bool = False) -> str:
    """A plain-English failure (viewmodel.error_view): large title, one sentence, "What you can do", and the raw
    technical detail in small grey text inside a collapsed "Technical details" box (HTML <details>)."""
    raw = (f'<details class="fr"><summary>Technical details</summary><div>{esc(fv["raw"])}</div></details>'
           if fv.get("raw") else "")
    return (f'<div class="nr-fail{" compact" if compact else ""}"><div class="ft">{esc(fv["title"])}</div>'
            f'<div class="fx">{esc(fv["explain"])}</div><div class="fy"><b>What you can do</b>{esc(fv["try"])}</div>'
            f'{raw}</div>')


# Live countdown on a Try again button: the label reads "Try again in 23 s" and the button stays disabled until
# the wait the provider asked for is over. Pure browser-side (no reruns); the deadline is kept in session state, so
# a rerun does not restart it.
COUNTDOWN_JS = """
<script>
(function(){
  const sel = '.st-key-%(key)s button', end = Date.now() + %(ms)d;
  function tick(){
    const b = document.querySelector(sel);
    if (!b) { return; }
    const p = b.querySelector('p') || b, left = Math.ceil((end - Date.now()) / 1000);
    if (left > 0) { p.textContent = 'Try again in ' + left + ' s'; b.disabled = true; setTimeout(tick, 250); }
    else { p.textContent = 'Try again'; b.disabled = false; }
  }
  setTimeout(tick, 50);
})();
</script>"""


def failure_card(fv: dict, *, retry_key: str | None = None, on_retry: Any = None, args: tuple = (),
                 compact: bool = False) -> None:
    """failure_html + a Try again button (only when there is something to retry), counting down when the provider
    said how long to wait."""
    st.html(failure_html(fv, compact))
    if not (retry_key and on_retry is not None):
        return
    st.button("Try again", key=retry_key, on_click=on_retry, args=args)
    wait = fv.get("retry_after")
    if wait:
        ss = st.session_state
        ident = f"{fv.get('kind')}|{fv.get('raw')}"
        if ss.get(f"{retry_key}__id") != ident:          # a new failure: start its countdown
            ss[f"{retry_key}__id"] = ident
            ss[f"{retry_key}__until"] = time.time() + float(wait)
        left_ms = int(max(0.0, ss[f"{retry_key}__until"] - time.time()) * 1000)
        if left_ms > 0:
            st.html(COUNTDOWN_JS % {"key": retry_key, "ms": left_ms}, unsafe_allow_javascript=True)


def tag_pills(tags: list[dict], cls: str = "quiet") -> str:
    """Small neutral tags (viewmodel.answer_tags): cached, retried, backup model, not verified, ..."""
    return "".join(f'<span class="nr-pill {cls}" title="{esc(t.get("detail") or "")}">{esc(t["text"])}</span>'
                   for t in tags)


def routing_line(text: str = "ROUTING") -> str:
    return (f'<div class="nr-routing"><span class="spin"></span>{esc(text)}<span class="ell">…</span></div>')


def _fmt(value: float | int | None, decimals: int, prefix: str, suffix: str) -> str:
    if value is None:
        return "not recorded"
    return f"{prefix}{value:,.{decimals}f}{suffix}"


COUNT_UP_JS = """
<script>
(function(){
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll('[data-to]:not([data-done])').forEach(function(el){
    el.setAttribute('data-done','1');
    const to = parseFloat(el.dataset.to), dec = parseInt(el.dataset.dec), pre = el.dataset.pre, suf = el.dataset.suf;
    const fmt = v => pre + v.toLocaleString('en-US',{minimumFractionDigits:dec, maximumFractionDigits:dec}) + suf;
    if (reduce || !isFinite(to)) { el.textContent = fmt(to); return; }
    const t0 = performance.now(), D = 700;
    function tick(now){ const k = Math.min(1,(now-t0)/D), e = 1-Math.pow(1-k,3);
      el.textContent = fmt(to*e); if (k<1) requestAnimationFrame(tick); else el.textContent = fmt(to); }
    requestAnimationFrame(tick);
  });
})();
</script>"""


def count_attrs(value: float | int | None, decimals: int, prefix: str = "", suffix: str = "") -> str:
    if value is None:
        return ""
    return f' data-to="{value}" data-dec="{decimals}" data-pre="{esc(prefix)}" data-suf="{esc(suffix)}"'


def metric_strip(metrics: list[dict], meters: dict[str, dict] | None = None, cls: str = "") -> None:
    """Five metric cards: big serif number (counts up once), mono caption, optional 0-1 meter."""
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
    st.html(f'<div class="nr-metrics {cls}">' + "".join(cells) + "</div>" + COUNT_UP_JS, unsafe_allow_javascript=True)


def json_attr(obj: object) -> str:
    """JSON safe to embed inside a <script> tag."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def brand_html() -> str:
    return ('<div class="nr-brand"><span class="nr-logo" role="img" aria-label="NeuroRoute logo"></span>'
            '<span class="nr-word">Neuro<em>Route</em></span></div>')
