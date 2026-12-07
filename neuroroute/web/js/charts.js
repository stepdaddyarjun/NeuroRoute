// Tiny hand-written SVG chart helpers (no library: the CSP allows only our own files).

import { s } from "./dom.js";

export function linear(d0, d1, r0, r1) {
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

export function niceTicks(d0, d1, n = 5) {
  const span = d1 - d0;
  if (!(span > 0)) return [d0];
  const raw = span / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => span / st <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(d0 / step) * step; v <= d1 + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

// A plot area with axes, grid lines and labels. Returns {svg, x, y, plot} (plot = the group to draw marks into).
export function frame({ W = 560, H = 340, m = { t: 14, r: 16, b: 44, l: 58 }, x: [x0, x1], y: [y0, y1],
  xFmt = String, yFmt = String, xLabel = "", yLabel = "", title = "" }) {
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  const x = linear(x0, x1, m.l, W - m.r);
  const y = linear(y0, y1, H - m.b, m.t);
  const g = s("g", {});
  for (const v of niceTicks(x0, x1)) {
    g.append(s("line", { class: "gridl", x1: x(v), x2: x(v), y1: m.t, y2: H - m.b }),
      s("text", { x: x(v), y: H - m.b + 15, "text-anchor": "middle" }, xFmt(v)));
  }
  for (const v of niceTicks(y0, y1)) {
    g.append(s("line", { class: "gridl", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }),
      s("text", { x: m.l - 6, y: y(v) + 3.5, "text-anchor": "end" }, yFmt(v)));
  }
  g.append(s("line", { class: "axis", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }),
    s("line", { class: "axis", x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }),
    s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, xLabel),
    s("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle",
      transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, yLabel));
  const plot = s("g", {});
  svg.append(g, plot);
  return { svg, x, y, plot };
}

export function marker(shape, cx, cy, r, cls) {
  if (shape === "square") return s("rect", { class: cls, x: cx - r, y: cy - r, width: 2 * r, height: 2 * r });
  if (shape === "diamond") {
    return s("path", { class: cls, d: `M${cx},${cy - r * 1.3} L${cx + r * 1.3},${cy} L${cx},${cy + r * 1.3} L${cx - r * 1.3},${cy} Z` });
  }
  return s("circle", { class: cls, cx, cy, r });
}
