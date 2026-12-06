"""Theme palettes + the two animated brand drawings (logo mark, hero network).

The drawings are plain SVG with SMIL animation (no script), embedded as CSS background images / <img> data URIs,
so they animate without JavaScript and survive Streamlit's HTML sanitiser. They are decoration only: no numbers.
The three coloured clusters are the three model tiers (small / medium / strong), the same colours as the pathway.
"""
from __future__ import annotations

import base64
import math
import random

PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#EDEBE6", "bg2": "#F8F7F3", "bg3": "#E2DFD8", "ink": "#0A0A0A", "ink2": "#24221E",
        "muted": "#59554E", "hair": "#C9C4BA", "line": "#0A0A0A", "grid": "rgba(10,10,10,0.075)",
        "accent": "#2D5BFF", "accent-ink": "#FFFFFF", "accent-soft": "rgba(45,91,255,0.10)", "shadow": "#0A0A0A",
        "c-small": "#0E9C88", "c-medium": "#E3A81B", "c-strong": "#E0446A", "c-vision": "#7856F0",
        "c-tool": "#2B3A4A", "c-verify": "#2D5BFF", "c-stage": "#0A0A0A", "c-audio": "#5F7A00",
        "t-small": "#FFFFFF", "t-medium": "#0A0A0A", "t-strong": "#FFFFFF", "t-vision": "#FFFFFF",
        "t-tool": "#FFFFFF", "t-verify": "#FFFFFF", "t-stage": "#F8F7F3", "t-audio": "#FFFFFF",
        "c-esc": "#F2711C", "c-fail": "#D92D20", "c-ok": "#0E9F5A", "c-skip": "#9A958B", "c-warn": "#E8650F",
        "ok-soft": "rgba(14,159,90,0.12)", "warn-soft": "rgba(242,113,28,0.12)",
        "term-bg": "#0E0E0E", "term-line": "#2A2A2A", "term-text": "#EDEAE2", "term-dim": "#8A867E",
        "term-green": "#4ADE80", "term-amber": "#FBBF24", "term-red": "#F87171",
        "mock-bg": "#FFE3BF", "mock-text": "#8A3A00",
    },
    "dark": {
        "bg": "#0A0A0A", "bg2": "#141414", "bg3": "#1D1D1D", "ink": "#F5F5F0", "ink2": "#DCD9D2",
        "muted": "#A29E96", "hair": "#2E2E2E", "line": "#F5F5F0", "grid": "rgba(245,245,240,0.07)",
        "accent": "#4C7DFF", "accent-ink": "#FFFFFF", "accent-soft": "rgba(76,125,255,0.16)", "shadow": "#F5F5F0",
        "c-small": "#2DD4BF", "c-medium": "#FACC15", "c-strong": "#FB5C86", "c-vision": "#A78BFA",
        "c-tool": "#4A5B70", "c-verify": "#4C7DFF", "c-stage": "#F5F5F0", "c-audio": "#A3E635",
        "t-small": "#0A0A0A", "t-medium": "#0A0A0A", "t-strong": "#0A0A0A", "t-vision": "#0A0A0A",
        "t-tool": "#F5F5F0", "t-verify": "#FFFFFF", "t-stage": "#0A0A0A", "t-audio": "#0A0A0A",
        "c-esc": "#FF8A3D", "c-fail": "#FF4D4D", "c-ok": "#34D399", "c-skip": "#67635C", "c-warn": "#FF8A3D",
        "ok-soft": "rgba(52,211,153,0.14)", "warn-soft": "rgba(255,138,61,0.14)",
        "term-bg": "#000000", "term-line": "#262626", "term-text": "#EDEAE2", "term-dim": "#8A867E",
        "term-green": "#4ADE80", "term-amber": "#FBBF24", "term-red": "#F87171",
        "mock-bg": "#2B1A06", "mock-text": "#FFB25C",
    },
}


def css_vars(theme: str) -> str:
    p = PALETTES.get(theme, PALETTES["light"])
    # no `color-scheme` here: if the page and an iframe declared different schemes, the browser would paint the
    # iframe with an opaque backdrop instead of letting the page show through
    return ":root{" + "".join(f"--{k}:{v};" for k, v in p.items()) + "}"


def data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _cluster(cx: float, cy: float, r: float, n: int, rng: random.Random) -> list[tuple[float, float]]:
    pts = []
    for i in range(n):
        a = -math.pi / 2 + i * 2 * math.pi / n + rng.uniform(-0.25, 0.25)
        rr = r * rng.uniform(0.75, 1.0)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _fire(rng: random.Random, r0: float, r1: float) -> str:
    dur = rng.uniform(1.1, 2.2)
    begin = rng.uniform(0, 2.0)
    return (f'<animate attributeName="opacity" values="0.45;1;0.45" dur="{dur:.2f}s" begin="{begin:.2f}s" '
            f'repeatCount="indefinite"/><animate attributeName="r" values="{r0};{r1};{r0}" dur="{dur:.2f}s" '
            f'begin="{begin:.2f}s" repeatCount="indefinite"/>')


def logo_svg(theme: str) -> str:
    """Input -> three tier clusters -> merge -> output, with pulses travelling through and neurons firing."""
    p = PALETTES.get(theme, PALETTES["light"])
    ink = p["ink"]
    tiers = [p["c-small"], p["c-medium"], p["c-strong"]]
    rng = random.Random(11)
    W, H = 132, 56
    ys = [11, 28, 45]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    for i, y in enumerate(ys):     # full route through each cluster, used by the pulses
        out.append(f'<path id="r{i}" d="M9,28 C26,28 30,{y} 46,{y} L70,{y} C88,{y} 92,28 104,28 L123,28" '
                   f'fill="none" stroke="{ink}" stroke-width="1.6" stroke-linecap="round"/>')
    out.append(f'<path d="M104,28 L112,22 M104,28 L112,34" stroke="{ink}" stroke-width="1.3" fill="none" '
               'stroke-linecap="round"/>')
    for i, y in enumerate(ys):
        pts = _cluster(58, y, 8.5, 6, rng)
        g = [f'<g stroke="{tiers[i]}" stroke-width="0.9" opacity="0.9">']
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                g.append(f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}"/>')
        g.append("</g>")
        out += g
        for (x, yy) in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="2.2" fill="{tiers[i]}">{_fire(rng, 2.0, 2.9)}</circle>')
    out.append(f'<circle cx="7" cy="28" r="5.2" fill="{ink}"/><circle cx="125" cy="28" r="5.2" fill="{ink}"/>')
    for i in range(3):              # one pulse per tier, staggered
        out.append(f'<circle r="2.6" fill="{tiers[i]}" stroke="{p["bg"]}" stroke-width="0.8" opacity="0">'
                   f'<animateMotion dur="2.7s" begin="{i * 0.9:.1f}s" repeatCount="indefinite" '
                   f'keyPoints="0;1;1" keyTimes="0;0.8;1" calcMode="linear"><mpath href="#r{i}"/></animateMotion>'
                   f'<animate attributeName="opacity" values="0;1;1;0;0" keyTimes="0;0.06;0.74;0.8;1" dur="2.7s" '
                   f'begin="{i * 0.9:.1f}s" repeatCount="indefinite"/></circle>')
    out.append("</svg>")
    return "".join(out)


def hero_svg(theme: str) -> str:
    """A small network: inputs -> hidden layer -> router -> the three tier clusters -> answer. Each 3 s the router
    picks the next tier: that route lights up, a pulse runs through it and the cluster fires."""
    p = PALETTES.get(theme, PALETTES["light"])
    ink, hair, bg = p["ink"], p["hair"], p["bg2"]
    tiers = [p["c-small"], p["c-medium"], p["c-strong"]]
    rng = random.Random(5)
    W, H = 560, 330
    inputs = [(52, 95), (52, 165), (52, 235)]
    hidden = [(160, 70), (160, 135), (160, 200), (160, 265)]
    router = (272, 165)
    clusters = [(400, 68), (400, 165), (400, 262)]
    answer = (512, 165)
    T = 9.0   # three 3-second windows
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    # static wiring
    out.append(f'<g stroke="{hair}" stroke-width="1" fill="none">')
    for a in inputs:
        for b in hidden:
            out.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>')
    for b in hidden:
        out.append(f'<line x1="{b[0]}" y1="{b[1]}" x2="{router[0]}" y2="{router[1]}"/>')
    for c in clusters:
        out.append(f'<path d="M{router[0]},{router[1]} C{router[0] + 60},{router[1]} {c[0] - 80},{c[1]} {c[0] - 22},{c[1]}"/>')
        out.append(f'<path d="M{c[0] + 22},{c[1]} C{c[0] + 60},{c[1]} {answer[0] - 50},{answer[1]} {answer[0]},{answer[1]}"/>')
    out.append("</g>")
    # ambient pulses on the input -> hidden -> router wiring
    for j in range(9):
        a, b = rng.choice(inputs), rng.choice(hidden)
        d = f"M{a[0]},{a[1]} L{b[0]},{b[1]} L{router[0]},{router[1]}"
        dur, begin = rng.uniform(1.6, 2.4), rng.uniform(0, 3)
        out.append(f'<circle r="2.4" fill="{ink}" opacity="0.8"><animateMotion dur="{dur:.2f}s" begin="{begin:.2f}s" '
                   f'repeatCount="indefinite" path="{d}"/></circle>')
    # per-tier route: highlighted stroke + pulse, during its own 3 s window
    for i, c in enumerate(clusters):
        col = tiers[i]
        route = (f"M{router[0]},{router[1]} C{router[0] + 60},{router[1]} {c[0] - 80},{c[1]} {c[0] - 22},{c[1]} "
                 f"L{c[0] + 22},{c[1]} C{c[0] + 60},{c[1]} {answer[0] - 50},{answer[1]} {answer[0]},{answer[1]}")
        k0, k1 = i / 3, (i + 1) / 3
        vis = f'values="0;0;1;1;0;0" keyTimes="0;{max(k0 - 0.001, 0):.3f};{k0 + 0.02:.3f};{k1 - 0.03:.3f};{k1:.3f};1"' \
            if i else f'values="1;1;0;0" keyTimes="0;{k1 - 0.03:.3f};{k1:.3f};1"'
        out.append(f'<path d="{route}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linecap="round" opacity="0">'
                   f'<animate attributeName="opacity" {vis} dur="{T}s" repeatCount="indefinite"/></path>')
        mstart, mend = k0 + 0.01, k1 - 0.04
        out.append(f'<circle r="5" fill="{col}" stroke="{bg}" stroke-width="1.5" opacity="0">'
                   f'<animateMotion dur="{T}s" repeatCount="indefinite" path="{route}" calcMode="linear" '
                   f'keyPoints="0;0;1;1" keyTimes="0;{mstart:.3f};{mend:.3f};1"/>'
                   f'<animate attributeName="opacity" values="0;0;1;1;0;0" '
                   f'keyTimes="0;{mstart:.3f};{mstart + 0.005:.3f};{mend:.3f};{mend + 0.005:.3f};1" dur="{T}s" '
                   f'repeatCount="indefinite"/></circle>')
        # the cluster: dense little net that brightens in its window and keeps firing softly otherwise
        pts = _cluster(c[0], c[1], 21, 7, rng)
        g = [f'<g stroke="{col}" stroke-width="1" fill="none" opacity="0.35">'
             f'<animate attributeName="opacity" values="0.35;0.35;1;1;0.35;0.35" '
             f'keyTimes="0;{k0:.3f};{k0 + 0.03:.3f};{k1 - 0.03:.3f};{k1:.3f};1" dur="{T}s" repeatCount="indefinite"/>']
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                if rng.random() < 0.7:
                    g.append(f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}"/>')
        g.append("</g>")
        out += g
        for (x, y) in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}">{_fire(rng, 3.2, 4.6)}</circle>')
    # neurons
    for (x, y) in inputs + hidden:
        out.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{bg}" stroke="{ink}" stroke-width="1.6"/>')
        out.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="{ink}">{_fire(rng, 2.6, 3.8)}</circle>')
    out.append(f'<rect x="{router[0] - 15}" y="{router[1] - 15}" width="30" height="30" fill="{p["accent"]}" '
               f'transform="rotate(45 {router[0]} {router[1]})"><animate attributeName="opacity" values="1;0.65;1" '
               f'dur="1.5s" repeatCount="indefinite"/></rect>')
    out.append(f'<circle cx="{answer[0]}" cy="{answer[1]}" r="11" fill="{ink}"/>'
               f'<circle cx="{answer[0]}" cy="{answer[1]}" r="11" fill="none" stroke="{ink}" stroke-width="1.5">'
               f'<animate attributeName="r" values="11;20" dur="3s" repeatCount="indefinite"/>'
               f'<animate attributeName="opacity" values="0.6;0" dur="3s" repeatCount="indefinite"/></circle>')
    out.append("</svg>")
    return "".join(out)
