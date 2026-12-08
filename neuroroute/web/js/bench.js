// BENCHMARK page, in the dashboard's design (views/benchmark.py): run picker, 01 metrics, 02 charts, 03 by category,
// 04 cases (filters, table, side-by-side answers, open a case's recorded pathway), footnotes; then the Proof
// chapters (learned router vs fixed pipelines). All numbers come from the saved results files (read only).

import { $, h, s, clear, show, insertHTML, section, failCard, routingLine } from "./dom.js";
import { getJSON, postJSON } from "./api.js";
import { MODES, linear, logScale, niceTicks, niceMax, usd5, paint, svgRoot, axes, marker, withTip, hideTip } from "./charts.js";
import { Pathway } from "./pathway.js";
import { renderProof } from "./proof.js";

let app;
const st = { run: null, split: null, mode: "adaptive", category: "all", outcome: "all", escalated: "all", case: null,
  view: null, loaded: false, seq: 0, path: null, proofLoaded: false };

const MODE_VAR = (m) => `var(--m-${m})`;
const fmtUsd6 = (v) => `$${Number(v).toFixed(6)}`;

// ---------------------------------------------------------------- charts (as dashboard/components/charts.py)

function cardHead(card, headline) {
  const h3 = h("h3", { class: "nr-h3" });
  insertHTML(h3, headline || "");
  card.append(h3);
}

function legend(items) {
  return h("div", { class: "nr-legend", "aria-hidden": "true" }, ...items.map(([label, color, dashed]) => {
    const i = h("i", { class: dashed ? "dash" : "" });
    i.style.background = color;
    return h("span", {}, i, label);
  }));
}

function accChart(points) {
  const W = 560, H = 300, m = { t: 16, r: 20, b: 46, l: 56 };
  const acc = points.map((p) => p.accuracy * 100), cost = points.map((p) => p.avg_cost);
  const lo = Math.max(0, Math.floor((Math.min(...acc) - 6) / 5) * 5), hi = Math.min(100, Math.max(...acc) + 3);
  const span = Math.max(...cost) - Math.min(...cost) || Math.max(...cost) || 1e-6;
  const x0 = Math.max(0, Math.min(...cost) - span * 0.25), x1 = Math.max(...cost) + span * 0.45;
  const x = linear(x0, x1, m.l, W - m.r), y = linear(lo, hi, H - m.b, m.t);
  const svg = svgRoot(W, H, "Accuracy versus average estimated cost per request, one point per mode");
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(x0, x1, 4), fmt: usd5 },
    y: { scale: y, ticks: niceTicks(lo, hi, 5), fmt: (v) => String(Math.round(v)) },
    xTitle: "AVG EST. COST PER REQUEST (USD)", yTitle: "ACCURACY (%)" });
  const placed = [];          // label boxes already drawn: a label that would overlap one moves below its point
  for (const p of points) {
    const cx = x(p.avg_cost), cy = y(p.accuracy * 100);
    const mk = marker("circle", cx, cy, 7.8, p.hollow ? "pt-hollow" : "pt-filled");
    if (!p.hollow) paint(mk, { fill: MODE_VAR(p.mode) });
    plot.append(withTip(mk, [["mode", p.label], ["accuracy %", (p.accuracy * 100).toFixed(1)], ["avg est. cost", fmtUsd6(p.avg_cost)]]));
    const w = p.label.length * 7.2;
    let ly = cy - 10;
    for (const dy of [-10, 18, -26, 34]) {
      ly = cy + dy;
      if (!placed.some((b) => Math.abs(b.y - ly) < 14 && cx + 12 < b.x + b.w && b.x < cx + 12 + w)) break;
    }
    placed.push({ x: cx + 12, y: ly, w });
    plot.append(s("text", { class: "lbl", x: cx + 12, y: ly }, p.label));
  }
  return svg;
}

function latChart(points) {
  const order = MODES.filter((md) => points.some((p) => p.mode === md));
  const W = 560, H = 300, m = { t: 12, r: 16, b: 46, l: 126 };
  const vals = points.map((p) => p.latency_s).filter((v) => v > 0);
  const d0 = Math.min(...vals), d1 = Math.max(...vals);
  const x = logScale(d0, d1, m.l, W - m.r);
  const band = (H - m.t - m.b) / Math.max(1, order.length);
  const yOf = (md) => m.t + band * (order.indexOf(md) + 0.5);
  const labelOf = (md) => (points.find((p) => p.mode === md) || {}).label || md;
  const svg = svgRoot(W, H, "Latency of every request per mode, log scale, with the median");
  const ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].filter((v) => v >= d0 && v <= d1);
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks, fmt: (v) => String(v) }, xTitle: "LATENCY PER REQUEST (S, LOG SCALE)",
    yLabels: order.map((md) => [labelOf(md), yOf(md)]) });
  for (const p of points) {
    if (!(p.latency_s > 0)) continue;
    const px = x(p.latency_s), py = yOf(p.mode);
    const t = s("line", { class: "tick", x1: px, x2: px, y1: py - 13, y2: py + 13 });
    paint(t, { stroke: MODE_VAR(p.mode) });
    plot.append(withTip(t, [["case", p.case_id], ["mode", p.label], ["latency s", p.latency_s.toFixed(2)]]));
  }
  for (const md of order) {
    const v = points.filter((p) => p.mode === md && p.latency_s > 0).map((p) => p.latency_s).sort((a, b) => a - b);
    if (!v.length) continue;
    const med = v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2;
    const px = x(med), py = yOf(md);
    plot.append(withTip(s("line", { class: "median", x1: px, x2: px, y1: py - 20, y2: py + 20 }),
      [["mode", labelOf(md)], ["median s", med.toFixed(2)]]));
  }
  return svg;
}

function catChart(rows, categories) {
  const order = MODES.filter((md) => rows.some((r) => r.mode === md));
  const W = 560, H = 300, m = { t: 12, r: 12, b: 46, l: 88 };
  const max = niceMax(Math.max(...rows.map((r) => r.avg_cost), 1e-6));
  const y = linear(0, max, H - m.b, m.t);
  const band = (W - m.l - m.r) / Math.max(1, categories.length);
  const svg = svgRoot(W, H, "Average estimated cost per category, one bar per mode");
  const plot = axes(svg, { W, H, m, y: { scale: y, ticks: niceTicks(0, max, 5), fmt: usd5 }, yTitle: "AVG EST. COST (USD)" });
  categories.forEach((c, i) => {
    const bx = m.l + band * i;
    plot.append(s("text", { class: "lbl", x: bx + band / 2, y: H - m.b + 17, "text-anchor": "middle" }, c));
    const inner = (band * 0.92) / order.length;
    order.forEach((md, j) => {
      const r = rows.find((q) => q.category === c && q.mode === md);
      if (!r) return;
      const x0 = bx + band * 0.04 + inner * j + inner * 0.06;
      const rect = s("rect", { x: x0, y: y(r.avg_cost), width: Math.max(1, inner * 0.88), height: Math.max(0, H - m.b - y(r.avg_cost)) });
      paint(rect, { fill: MODE_VAR(md) });
      plot.append(withTip(rect, [["category", c], ["mode", r.label], ["avg est. cost", fmtUsd6(r.avg_cost)], ["cases", r.n]]));
    });
  });
  plot.append(s("line", { class: "domain", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  return svg;
}

function escChart(bars) {
  const W = 560, H = Math.max(160, 46 + bars.length * 40), m = { t: 8, r: 34, b: 46, l: 230 };
  const max = niceMax(Math.max(1, ...bars.map((b) => b.count)));
  const x = linear(0, max, m.l, W - m.r);
  const band = (H - m.t - m.b) / Math.max(1, bars.length);
  const svg = svgRoot(W, H, "What happened to each escalation");
  const ticks = niceTicks(0, max, Math.min(5, max)).filter((v) => Number.isInteger(v));
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks, fmt: (v) => String(v) }, xTitle: "CASES",
    yLabels: bars.map((b, i) => [b.outcome, m.t + band * (i + 0.5)]) });
  bars.forEach((b, i) => {
    const cy = m.t + band * (i + 0.5);
    const rect = s("rect", { class: "escbar", x: m.l, y: cy - 11, width: Math.max(0, x(b.count) - m.l), height: 22 });
    plot.append(withTip(rect, [["outcome", b.outcome], ["cases", b.count]]),
      s("text", { class: "lbl", x: x(b.count) + 8, y: cy + 4 }, String(b.count)));
  });
  return svg;
}

function learnChart(points) {
  const series = ["Memory off", "Memory on"];
  const color = { "Memory off": "var(--curve-off)", "Memory on": "var(--curve-on)" };
  const W = 560, H = 300, m = { t: 14, r: 92, b: 46, l: 88 };
  const n = Math.max(...points.map((p) => p.i));
  const max = niceMax(Math.max(...points.map((p) => p.cum_avg_cost), 1e-6));
  const x = linear(0, n, m.l, W - m.r), y = linear(0, max, H - m.b, m.t);
  const svg = svgRoot(W, H, "Cumulative average estimated cost per request, memory off versus on");
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(0, n, 6).filter(Number.isInteger), fmt: String },
    y: { scale: y, ticks: niceTicks(0, max, 5), fmt: usd5 }, xTitle: "REQUEST INDEX (ORDER SEEN)", yTitle: "CUM. AVG EST. COST (USD)" });
  const tipRows = (p) => [["request", p.i], ["case", p.case_id], ["series", p.series], ["cum. avg cost", fmtUsd6(p.cum_avg_cost)],
    ["cum. calls / request", Number(p.calls).toFixed(2)], ["plans changed (cum.)", `${Math.round(p.share_changed * 100)}%`],
    ["memory action", p.action || ""], ["worse", p.worse || ""]];
  for (const name of series) {
    const pts = points.filter((p) => p.series === name).sort((a, b) => a.i - b.i);
    if (!pts.length) continue;
    const path = s("path", { class: name === "Memory off" ? "curve dashed" : "curve",
      d: pts.map((p, k) => `${k ? "L" : "M"}${x(p.i).toFixed(1)},${y(p.cum_avg_cost).toFixed(1)}`).join(" ") });
    paint(path, { stroke: color[name] });
    plot.append(path);
    for (const p of pts) {
      if (p.changed) plot.append(withTip(paint(marker("circle", x(p.i), y(p.cum_avg_cost), 4.7, "pt-filled"), { fill: color[name] }), tipRows(p)));
      else plot.append(withTip(s("circle", { class: "hover", cx: x(p.i), cy: y(p.cum_avg_cost), r: 5 }), tipRows(p)));
      if (p.worse) plot.append(withTip(marker("cross", x(p.i), y(p.cum_avg_cost), 7, "pt-worse"), tipRows(p)));
    }
    const last = pts[pts.length - 1];
    plot.append(s("text", { class: "lbl", x: x(last.i) + 8, y: y(last.cum_avg_cost) + (name === "Memory on" ? -9 : 13) }, name));
  }
  return { svg, legend: legend(series.map((k) => [k, color[k], k === "Memory off"])) };
}

function drawCharts(root, charts, modeLabels) {
  root.querySelectorAll(".nr-chartcard[data-chart]").forEach((card) => {
    const k = card.dataset.chart;
    const c = charts[k];
    if (!c) return;
    clear(card);
    cardHead(card, c.headline);
    if (k === "acc") card.append(accChart(c.points));
    else if (k === "lat") card.append(latChart(c.points));
    else if (k === "cat") {
      const order = MODES.filter((md) => c.rows.some((r) => r.mode === md));
      card.append(legend(order.map((md) => [modeLabels[md] || md, MODE_VAR(md)])), catChart(c.rows, c.categories));
    } else if (k === "esc") card.append(escChart(c.bars));
    else if (k === "learn") {
      const { svg, legend: lg } = learnChart(c.points);
      card.append(lg, svg);
    }
  });
}

// ---------------------------------------------------------------- controls (Streamlit widgets, plain HTML)

function seg(label, options, value, labels, onPick) {
  const box = h("div", { class: "nr-seg", role: "group", "aria-label": label });
  for (const o of options) {
    const b = h("button", { type: "button", "aria-pressed": String(o === value) }, labels ? labels[o] || o : o);
    b.addEventListener("click", () => onPick(o));
    box.append(b);
  }
  return h("div", { class: "nr-field" }, h("span", { class: "nr-flabel" }, label), box);
}

function select(label, options, value, labels, onPick, id) {
  const sel = h("select", { id });
  for (const o of options) {
    const opt = h("option", { value: o }, labels ? labels[o] || o : o);
    if (o === value) opt.selected = true;
    sel.append(opt);
  }
  sel.addEventListener("change", () => onPick(sel.value));
  return h("label", { class: "nr-field", for: id }, h("span", { class: "nr-flabel" }, label), sel);
}

function query(extra = {}) {
  const q = new URLSearchParams();
  const all = { run: st.run, split: st.split, mode: st.mode, category: st.category, outcome: st.outcome, escalated: st.escalated,
    case: st.case, ...extra };
  for (const [k, v] of Object.entries(all)) if (v !== null && v !== undefined && v !== "") q.set(k, v);
  return q.toString();
}

// ---------------------------------------------------------------- page

async function load() {
  const seq = ++st.seq;
  const body = $("bench-body");
  if (!st.view) body.replaceChildren(routingLine("Loading the benchmark results"));
  let v;
  try {
    v = await getJSON(`/ui/benchmark?${query()}`);
  } catch (e) {
    if (seq !== st.seq) return;
    body.replaceChildren(failCard(e && e.card));
    return;
  }
  if (seq !== st.seq) return;
  st.view = v;
  renderPicker(v);
  if (v.empty) {
    insertHTML(body, v.html || "");
    clear($("bench-foot"));
    return;
  }
  st.run = v.run_id;
  st.split = v.split;
  app.setPageMock("benchmark", v.mock);
  if (st.path) { st.path.destroy(); st.path = null; }
  insertHTML(body, v.html);
  drawCharts(body, v.charts, v.mode_labels);
  renderFilters(v);
  renderCases(v.cases);
  insertHTML($("bench-foot"), v.foot || "");
}

function renderPicker(v) {
  const runSel = clear($("bench-run"));
  for (const r of v.runs || []) {
    const o = h("option", { value: r.id }, r.label);
    if (r.id === v.run_id) o.selected = true;
    runSel.append(o);
  }
  const wrap = $("bench-split-wrap");
  const splits = v.splits || [];
  show(wrap, splits.length > 0);
  const box = clear($("bench-split"));
  for (const sp of splits) {
    const b = h("button", { type: "button", "aria-pressed": String(sp === v.split) }, (v.split_labels || {})[sp] || sp);
    b.addEventListener("click", () => { st.split = sp; st.case = null; load(); });
    box.append(b);
  }
}

function renderFilters(v) {
  const box = document.querySelector("#bench-body .nr-casefilters");
  if (!box) return;
  box.className = "nr-casefilters nr-filters";
  box.replaceChildren(
    seg("Grade of", v.modes, st.mode, v.mode_labels, (x) => { st.mode = x; refreshCases(); }),
    select("Category", ["all", ...v.categories], st.category, null, (x) => { st.category = x; refreshCases(); }, "bench-cat"),
    seg("Result", ["all", "correct", "incorrect"], st.outcome, null, (x) => { st.outcome = x; refreshCases(); }),
    seg("Escalated", ["all", "yes", "no"], st.escalated, null, (x) => { st.escalated = x; refreshCases(); }));
}

async function refreshCases() {
  const seq = ++st.seq;
  renderFilters(st.view);
  let c;
  try {
    c = await getJSON(`/ui/benchmark/cases?${query()}`);
  } catch (e) {
    if (seq !== st.seq) return;
    const slot = document.querySelector("#bench-body .nr-cases");
    if (slot) slot.replaceChildren(failCard(e && e.card, { compact: true }));
    return;
  }
  if (seq !== st.seq) return;
  renderCases(c);
}

function renderCases(c) {
  const tbl = document.querySelector("#bench-body .nr-cases");
  const det = document.querySelector("#bench-body .nr-casedetail");
  if (!tbl || !det) return;
  st.case = c.selected;
  if (st.path) { st.path.destroy(); st.path = null; }
  insertHTML(tbl, c.html || "");
  tbl.querySelectorAll("tr[data-case]").forEach((tr) => {
    tr.tabIndex = 0;
    const pick = () => { st.case = tr.dataset.case; refreshCases(); };
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  });
  clear(det);
  if (!c.ids || !c.ids.length) {
    det.append(h("p", { class: "nr-hint" }, "No case matches these filters."));
    return;
  }
  det.append(h("div", { class: "nr-casepick" },
    select("Open case", c.ids, c.selected, c.labels, (x) => { st.case = x; refreshCases(); }, "bench-case")));
  const body = h("div");
  insertHTML(body, c.detail || "");
  det.append(body, h("div", { class: "nr-openpath" }));
  body.querySelectorAll('[data-act="open-pathway"]').forEach((b) => b.addEventListener("click", () => openPathway(b.dataset.rid, b.dataset.label)));
}

async function openPathway(rid, label) {
  const slot = document.querySelector("#bench-body .nr-openpath");
  if (!slot) return;
  if (st.path) { st.path.destroy(); st.path = null; }
  slot.replaceChildren(routingLine("Loading the recorded pathway"));
  let trace, view;
  try {
    trace = (await getJSON(`/traces/${encodeURIComponent(rid)}`)).trace;
  } catch (e) {
    const status = e && e.status;
    slot.replaceChildren(h("p", { class: "nr-hint" }, status === 404 || status === 403
      ? `The recorded pathway for ${rid} is not available on this server (its trace log is private or not here), so it ` +
        "can't be shown. The row's numbers above come from the results file."
      : "The recorded pathway could not be loaded."), status === 404 || status === 403 ? "" : failCard(e && e.card, { compact: true }));
    return;
  }
  try {
    view = await postJSON("/ui/result", { result: trace, can_retry: false });
  } catch (e) {
    slot.replaceChildren(failCard(e && e.card, { compact: true }));
    return;
  }
  insertHTML(slot, view.chapters.pathway);
  const n = slot.querySelector(".nr-kick .n"), k = slot.querySelector(".nr-kick .k");
  if (n) n.textContent = "05";
  if (k) k.textContent = `PATHWAY · ${String(label || "").toUpperCase()}`;
  const meta = h("p", { class: "nr-meta" }, `RECORDED TRACE ${rid} · REPLAYED FROM THE TRACE FILE, NOT RE-RUN`);
  const flow = slot.querySelector(".nr-flow");
  flow.before(meta);
  st.path = new Pathway(flow, view.pathway, { mode: "replay" });
  slot.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function loadProof() {
  if (st.proofLoaded) return;
  st.proofLoaded = true;
  const ok = await renderProof($("proof-body"));
  if (!ok) st.proofLoaded = false;
}

export function init(theApp) {
  app = theApp;
  $("bench-run").addEventListener("change", (e) => {
    st.run = e.target.value;
    st.split = null;
    st.case = null;
    load();
  });
}

export function show_page() {
  if (!st.loaded) {
    st.loaded = true;
    load();
  }
  loadProof();
}

export { show_page as show };

export function hide() {
  hideTip();
}
