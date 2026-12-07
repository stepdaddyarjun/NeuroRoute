// Hand-written SVG charts in the dashboard's chart style (dashboard/components/charts.py: hairline dashed grid,
// mono 11px muted labels, bold mono axis titles, mode colours). No library: the CSP allows only our own files.
// Colours are CSS variables (--m-adaptive, --curve-on, ...), so Day/Night switches them without a redraw.

import { s } from "./dom.js";

export const MODES = ["adaptive", "baseline_strong", "baseline_medium", "baseline_small"];

export function linear(d0, d1, r0, r1) {
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

export function logScale(d0, d1, r0, r1) {
  const l0 = Math.log10(d0), l1 = Math.log10(d1);
  const span = l1 - l0 || 1;
  return (v) => r0 + ((Math.log10(Math.max(v, d0 / 10)) - l0) / span) * (r1 - r0);
}

export function niceTicks(d0, d1, n = 5) {
  const span = d1 - d0;
  if (!(span > 0)) return [d0];
  const raw = span / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => span / st <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(d0 / step - 1e-9) * step; v <= d1 + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

export function niceMax(v) {
  if (!(v > 0)) return 1;
  const t = niceTicks(0, v, 5);
  const step = t.length > 1 ? t[1] - t[0] : v;
  return t[t.length - 1] >= v ? t[t.length - 1] : t[t.length - 1] + step;
}

export const usd5 = (v) => `$${v.toFixed(5)}`;

// paint with a CSS variable (presentation attributes can't take var(); the CSSOM can, and the CSP allows it)
export function paint(el, { fill, stroke } = {}) {
  if (fill) el.style.fill = fill;
  if (stroke) el.style.stroke = stroke;
  return el;
}

export function svgRoot(W, H, title) {
  return s("svg", { class: "nr-chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title, preserveAspectRatio: "xMinYMin meet" });
}

// axes + grid. x/y: {scale, ticks, fmt} ; m = margins. Returns the group to draw marks into.
export function axes(svg, { W, H, m, x, y, xTitle = "", yTitle = "", xGrid = true, yGrid = true, yLabels = null }) {
  const g = s("g", {});
  if (x && x.ticks) {
    for (const v of x.ticks) {
      const px = x.scale(v);
      if (xGrid) g.append(s("line", { class: "grid", x1: px, x2: px, y1: m.t, y2: H - m.b }));
      g.append(s("line", { class: "domain", x1: px, x2: px, y1: H - m.b, y2: H - m.b + 4 }),
        s("text", { x: px, y: H - m.b + 17, "text-anchor": "middle" }, x.fmt(v)));
    }
    g.append(s("line", { class: "domain", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  }
  if (y && y.ticks) {
    for (const v of y.ticks) {
      const py = y.scale(v);
      if (yGrid) g.append(s("line", { class: "grid", x1: m.l, x2: W - m.r, y1: py, y2: py }));
      g.append(s("line", { class: "domain", x1: m.l - 4, x2: m.l, y1: py, y2: py }),
        s("text", { x: m.l - 8, y: py + 3.5, "text-anchor": "end" }, y.fmt(v)));
    }
    g.append(s("line", { class: "domain", x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }));
  }
  if (yLabels) {
    for (const [label, py] of yLabels) g.append(s("text", { class: "lbl", x: m.l - 10, y: py + 4, "text-anchor": "end" }, label));
  }
  if (xTitle) g.append(s("text", { class: "ax-title", x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, xTitle));
  if (yTitle) {
    const cy = (m.t + H - m.b) / 2;
    g.append(s("text", { class: "ax-title", x: 12, y: cy, "text-anchor": "middle", transform: `rotate(-90 12 ${cy})` }, yTitle));
  }
  const plot = s("g", {});
  svg.append(g, plot);
  return plot;
}

export function marker(shape, cx, cy, r, cls) {
  if (shape === "square") return s("rect", { class: cls, x: cx - r, y: cy - r, width: 2 * r, height: 2 * r });
  if (shape === "diamond") {
    return s("path", { class: cls, d: `M${cx},${cy - r * 1.3} L${cx + r * 1.3},${cy} L${cx},${cy + r * 1.3} L${cx - r * 1.3},${cy} Z` });
  }
  if (shape === "cross") {
    const a = r * 0.35;
    return s("path", { class: cls, d: `M${cx - a},${cy - r}h${2 * a}v${r - a}h${r - a}v${2 * a}h${-(r - a)}v${r - a}h${-2 * a}v${-(r - a)}h${-(r - a)}v${-2 * a}h${r - a}Z` });
  }
  return s("circle", { class: cls, cx, cy, r });
}

// ---------------------------------------------------------------- tooltip (the dashboard's vega tooltip look)

let tipEl = null;

function tip() {
  if (!tipEl) {
    tipEl = document.createElement("div");
    tipEl.className = "nr-tip";
    tipEl.hidden = true;
    document.body.append(tipEl);
  }
  return tipEl;
}

// rows: [[key, value], ...]
export function withTip(el, rows) {
  el.classList.add("hit");
  const showAt = (x, y) => {
    const t = tip();
    t.replaceChildren(...rows.map(([k, v]) => {
      const d = document.createElement("div");
      const kk = document.createElement("span");
      kk.className = "k";
      kk.textContent = k;
      d.append(kk, document.createTextNode(String(v)));
      return d;
    }));
    t.hidden = false;
    const r = t.getBoundingClientRect();
    t.style.left = `${Math.min(window.innerWidth - r.width - 8, x + 14)}px`;
    t.style.top = `${Math.min(window.innerHeight - r.height - 8, y + 14)}px`;
  };
  el.addEventListener("mousemove", (e) => showAt(e.clientX, e.clientY));
  el.addEventListener("mouseleave", () => { tip().hidden = true; });
  return el;
}

export function hideTip() {
  if (tipEl) tipEl.hidden = true;
}
