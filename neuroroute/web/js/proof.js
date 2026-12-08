// PROOF chapters on the Benchmark page (Final Prompt 3 data, drawn in the dashboard's design): read only, from
// GET /proof (results/final-1 + a router run: router-2 by default, router-1 on request). Nothing is re-run;
// numbers come from the files.
// The lambda slider steps through the OFFICIAL sweep in frontier.json (the real router evaluated at each lambda).
// Per-question choices are stored only at the chosen lambda, so the "flipped" list is exact there and says so.

import { h, s, clear, fmt, tag, section, failCard, routingLine } from "./dom.js";
import { getJSON } from "./api.js";
import { linear, niceTicks, svgRoot, axes, marker, paint, withTip } from "./charts.js";

const TIERS = ["small", "medium", "strong"];

// [key in frontier.json, label, marker, colour, label offset [dx, dy, anchor] or null = no label]
const POINTS = [
  ["always-small", "always small", "square", "var(--c-small)", [10, 16, "start"]],
  ["always-medium", "always medium", "square", "var(--c-medium)", [10, -10, "start"]],
  ["always-strong", "always strong", "square", "var(--c-strong)", [-10, -10, "end"]],
  ["v1 rules", "v1 rules (default)", "circle", "var(--ink)", [-10, 20, "end"]],
  ["kNN+prior (learned)", "learned", "diamond", "var(--accent)", [10, 20, "start"]],
  ["oracle", "oracle (hindsight)", "circle", null, [10, -10, "start"]],
  ["prior only", "prior only", "circle", "var(--muted)", null],
  ["kNN only", "kNN only", "circle", "var(--muted)", null],
];

const MODE_NAMES = {
  adaptive: "NeuroRoute (v1 rules)", adaptive_memory: "NeuroRoute + routing memory", baseline_strong: "always strong",
  baseline_medium: "always medium", baseline_small: "always small", oracle: "oracle (computed, not run)",
};

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / (xs.length || 1);

// Recompute every fixed pipeline, v1, the learned router (at the chosen lambda) and the oracle from the
// per-question rows, in this browser, to show the file's summary numbers are consistent with its rows.
export function recompute(F) {
  const qs = F.questions || [];
  const pick = (fn) => ({
    accuracy: mean(qs.map((q) => (q.tiers[fn(q)].correct ? 1 : 0))),
    cost: mean(qs.map((q) => q.tiers[fn(q)].cost)),
  });
  const out = {};
  for (const t of TIERS) out[`always-${t}`] = pick(() => t);
  out["v1 rules"] = pick((q) => q.v1_tier);
  out["kNN+prior (learned)"] = pick((q) => q.learned_tier);
  out.oracle = pick((q) => q.oracle_tier);
  return out;
}

export function flips(F) {
  return (F.questions || []).filter((q) => q.learned_tier !== q.v1_tier).map((q) => ({
    id: q.id, source: q.source, category: q.category, from: q.v1_tier, to: q.learned_tier,
    before: q.tiers[q.v1_tier].correct, after: q.tiers[q.learned_tier].correct,
  }));
}

// "Read this first": each point = { fig, head, detail }: the real figure first, then what it means. Every number is
// computed from the same files (never typed in). "x" (not "×"): the display font has no × glyph.
const pts = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pts`;
const times = (a, b) => `${(a / b).toFixed(1)}x`;
const accWord = (a, b) => (a > b ? "higher" : a === b ? "the same" : "lower");

// "Where it helped": real wins only.
export function wins(F1, C) {
  const out = [];
  const m = (F1 && F1.metrics) || {};
  const A = m.adaptive, S = m.baseline_strong, Sm = m.baseline_small;
  if (A && S && A.avg_estimated_cost_usd < S.avg_estimated_cost_usd && A.accuracy >= S.accuracy) {
    out.push({ fig: `−${fmt.pct(1 - A.avg_estimated_cost_usd / S.avg_estimated_cost_usd, 0)}`,
      head: "cheaper than always using the strong model",
      detail: `${fmt.usd(A.avg_estimated_cost_usd)} vs ${fmt.usd(S.avg_estimated_cost_usd)} per question, with ` +
        `${accWord(A.accuracy, S.accuracy)} accuracy (${fmt.pct(A.accuracy)} vs ${fmt.pct(S.accuracy)}) · final-1` });
  }
  if (A && S && A.p50_latency_ms < S.p50_latency_ms) {
    out.push({ fig: fmt.ms(A.p50_latency_ms),
      head: `${fmt.pct(1 - A.p50_latency_ms / S.p50_latency_ms, 0)} faster typical answer`,
      detail: `median time, vs ${fmt.ms(S.p50_latency_ms)} for always using the strong model · final-1` });
  }
  if (A && Sm && A.accuracy > Sm.accuracy) {
    out.push({ fig: pts(A.accuracy - Sm.accuracy), head: "more accurate than always-small",
      detail: `${fmt.pct(A.accuracy)} vs ${fmt.pct(Sm.accuracy)} correct · final-1` });
  }
  const st = (C && C.strategies) || {};
  const N = st.no_escalation, V = st.v1_fixed;
  if (N && V && V.accuracy > N.accuracy) {
    out.push({ fig: pts(V.accuracy - N.accuracy), head: "gained by escalating only when unsure",
      detail: `${fmt.pct(N.accuracy)} → ${fmt.pct(V.accuracy)} by escalating just ${fmt.pct(V.escalation_rate, 0)} of questions, ` +
        `for ${fmt.usd(V.cost - N.cost)} more each · cascade-1` });
  }
  const conf = (C && C.confidence) || {};
  const h1 = conf.v1_heuristic, L = (conf.variants || {}).live;
  if (h1 && L && L.ece < h1.ece) {
    out.push({ fig: times(h1.ece, L.ece), head: "more honest confidence scores",
      detail: `calibration error ${fmt.num(L.ece, 3)} vs ${fmt.num(h1.ece, 3)} for the old heuristic: its percentages ` +
        "match how often it is really right · cascade-1" });
  }
  return out;
}

// "Where it did not": the honest caveats.
export function caveats(F1, R) {
  const out = [];
  const m = (F1 && F1.metrics) || {};
  const A = m.adaptive, Md = m.baseline_medium, S = m.baseline_strong;
  if (A && Md) {
    const d = Md.avg_estimated_cost_usd ? 1 - A.avg_estimated_cost_usd / Md.avg_estimated_cost_usd : 0;
    out.push({ fig: fmt.pct(Math.abs(d)),
      head: d >= 0 ? "cheaper than always-medium: no real saving" : "more expensive than always-medium",
      detail: `${fmt.usd(A.avg_estimated_cost_usd)} vs ${fmt.usd(Md.avg_estimated_cost_usd)} per question, ` +
        `${accWord(A.accuracy, Md.accuracy)} accuracy (${fmt.pct(A.accuracy)} vs ${fmt.pct(Md.accuracy)}); ` +
        "the real saving is against always-strong · final-1" });
  }
  if (A && S && A.avg_latency_ms > S.avg_latency_ms) {
    out.push({ fig: fmt.ms(A.avg_latency_ms), head: "average time: slower than always-strong",
      detail: `always-strong averages ${fmt.ms(S.avg_latency_ms)}; a few slow questions (p95 ${fmt.ms(A.p95_latency_ms)}) ` +
        "pull the average up, though the median is faster · final-1" });
  }
  const ci = R && R.metrics.paired_bootstrap && R.metrics.paired_bootstrap["learned vs v1 rules"];
  out.push({ fig: `${F1 ? F1.total_cases : "?"}${R ? ` / ${R.metrics.n_questions}` : ""}`,
    head: "test questions: too few to be sure",
    detail: (ci ? `learned − v1 accuracy interval ${ci.acc_ci95[0].toFixed(1)} to +${ci.acc_ci95[1].toFixed(1)} points: ` : "") +
      "differences of a few points can be noise · final-1" + (R ? " / learned-router test" : "") });
  if (R) {
    const L = R.frontier.routers["kNN+prior (learned)"], V = R.frontier.routers["v1 rules"];
    if (L && V && R.metrics.promotion && !R.metrics.promotion.promote) {
      out.push({ fig: times(L.cost, V.cost), head: "the learned router's cost: not promoted",
        detail: `${fmt.usd(L.cost)} vs ${fmt.usd(V.cost)} per question for ${fmt.pct(L.accuracy)} vs ${fmt.pct(V.accuracy)}; ` +
          "the live site uses the v1 rules" });
    }
    if (R.metrics.test_reuse_note) {
      const n = R.metrics.n_questions, fresh = R.metrics.fresh_test && R.metrics.fresh_test.n_questions;
      out.push(fresh !== undefined && fresh !== null
        ? { fig: `${n - fresh} / ${n}`, head: "test questions already seen before",
          detail: "a second look at the test split (router-1 read it); nothing was tuned on test, but it is not fully fresh" }
        : { fig: "2nd", head: "look at the test split", detail: R.metrics.test_reuse_note });
    }
  }
  return out;
}

export const pointText = (p) => `${p.fig} ${p.head}: ${p.detail}`;

function pointList(items) {
  return h("ul", { class: "nr-pts" }, ...items.map((p) => h("li", {},
    h("span", { class: "nr-pt-fig" }, p.fig),
    h("span", { class: "nr-pt-body" }, h("b", { class: "nr-pt-head" }, p.head), h("span", { class: "nr-pt-detail" }, p.detail)))));
}

function table(cols, rows, numCols = []) {
  return h("div", { class: "nr-tablewrap" }, h("table", { class: "nr-table" },
    h("thead", {}, h("tr", {}, ...cols.map((c, i) => h("th", { scope: "col", class: numCols.includes(i) ? "num" : null }, c)))),
    h("tbody", {}, ...rows.map((r) => h("tr", {}, ...r.map((c, i) => h("td", { class: numCols.includes(i) ? "num" : null }, c)))))));
}

function tick(ok) {
  return h("b", { class: ok ? "nr-ok" : "nr-bad" }, ok ? "✓" : "✗");
}

function tierBar(share) {
  const bar = h("div", { class: "nr-tierbar", role: "img",
    "aria-label": TIERS.map((t) => `${t} ${fmt.pct(share[t] || 0, 0)}`).join(", ") });
  for (const t of TIERS) {
    const d = h("i", { class: `bg-c-${t}` });
    d.style.width = `${((share[t] || 0) * 100).toFixed(2)}%`;
    bar.append(d);
  }
  return bar;
}

function frontierChart(F, sweep) {
  const routers = F.routers;
  const costs = [...Object.values(routers).map((r) => r.cost), ...sweep.map((p) => p.cost)].filter((x) => x >= 0);
  const accs = [...Object.values(routers).map((r) => r.accuracy), ...sweep.map((p) => p.accuracy)];
  const yMin = Math.max(0, Math.floor((Math.min(...accs) - 0.03) * 20) / 20);
  const W = 760, H = 340, m = { t: 14, r: 24, b: 46, l: 56 };
  const xMax = Math.max(...costs) * 1.12;
  const x = linear(0, xMax, m.l, W - m.r), y = linear(yMin, 1, H - m.b, m.t);
  const svg = svgRoot(W, H, "Cost versus accuracy of every pipeline on the test questions");
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(0, xMax, 6), fmt: (v) => (v === 0 ? "$0" : `$${(v * 1e6).toFixed(0)}µ`) },
    y: { scale: y, ticks: niceTicks(yMin, 1, 5), fmt: (v) => String(Math.round(v * 100)) },
    xTitle: "EST. COST PER QUESTION (µ$ = MILLIONTHS OF A DOLLAR)", yTitle: "ACCURACY (%)" });
  plot.append(s("path", { class: "curve dashed sweep", d: sweep.map((p, i) => `${i ? "L" : "M"}${x(p.cost).toFixed(1)},${y(p.accuracy).toFixed(1)}`).join(" ") }));
  for (const [key, label, shape, color, pos] of POINTS) {
    const r = routers[key];
    if (!r) continue;
    const cx = x(r.cost), cy = y(r.accuracy);
    const mk = marker(shape, cx, cy, pos ? 7 : 4.5, color ? "pt-filled" : "pt-hollow");
    if (color) paint(mk, { fill: color });
    plot.append(withTip(mk, [["pipeline", label], ["accuracy", fmt.pct(r.accuracy)], ["est. cost / question", fmt.usd(r.cost)]]));
    if (pos) plot.append(s("text", { class: "lbl", x: cx + pos[0], y: cy + pos[1], "text-anchor": pos[2] }, label));
  }
  const sel = s("circle", { class: "sel", r: 9 });
  plot.append(sel);
  return { svg, place: (p) => { sel.setAttribute("cx", x(p.cost).toFixed(1)); sel.setAttribute("cy", y(p.accuracy).toFixed(1)); } };
}

function frontierPart(R) {
  const F = R.frontier, M = R.metrics;
  const routers = F.routers;
  const sweep = [...(F.sweeps.blend || [])].sort((a, b) => b.lambda - a.lambda);     // left = save money
  const { svg, place } = frontierChart(F, sweep);
  const chosenIdx = sweep.reduce((best, p, i) =>
    Math.abs(Math.log10(p.lambda + 1) - Math.log10(F.lambda_chosen + 1)) <
    Math.abs(Math.log10(sweep[best].lambda + 1) - Math.log10(F.lambda_chosen + 1)) ? i : best, 0);
  const slider = h("input", { type: "range", min: "0", max: String(Math.max(0, sweep.length - 1)), step: "1",
    value: String(chosenIdx), id: "proof-lambda", "aria-describedby": "proof-lambda-out" });
  const out = h("div", { id: "proof-lambda-out", "aria-live": "polite" });
  const flipNote = h("p", { class: "nr-caption" });
  const update = () => {
    const i = Number(slider.value);
    const p = sweep[i];
    if (!p) return;
    place(p);
    const lr = routers["kNN+prior (learned)"];
    clear(out).append(
      h("p", { class: "nr-pick" }, h("b", {}, `λ = ${fmt.int(Math.round(p.lambda))} per $`),
        i === chosenIdx ? " (the λ chosen on the dev split)" : "",
        `: accuracy ${fmt.pct(p.accuracy)}`, tag("real"), ` at ${fmt.usd(p.cost)} per question`, tag("estimated")),
      h("p", { class: "nr-caption" }, "TIER MIX: ", TIERS.map((t) => `${t} ${fmt.pct(p.share[t] || 0, 0)}`).join(" · ")),
      tierBar(p.share),
      lr ? h("p", { class: "nr-caption" },
        `Versus the chosen point: accuracy ${p.accuracy >= lr.accuracy ? "+" : ""}${((p.accuracy - lr.accuracy) * 100).toFixed(1)} points, ` +
        `cost ${p.cost >= lr.cost ? "+" : "−"}${fmt.usd(Math.abs(p.cost - lr.cost))} per question.`) : null);
    flipNote.textContent = i === chosenIdx
      ? "The list below is for this λ."
      : "Per-question choices are saved only at the chosen λ, so the list below does not move with the slider. " +
        "The point and the tier mix above are exact for every λ.";
  };
  slider.addEventListener("input", update);
  update();

  const fl = flips(F);
  const better = fl.filter((f) => !f.before && f.after).length;
  const worse = fl.filter((f) => f.before && !f.after).length;
  const rc = recompute(F);
  const checkRows = Object.entries(rc).map(([k, v]) => {
    const file = routers[k];
    const same = file && Math.abs(file.accuracy - v.accuracy) < 1e-9 && Math.abs(file.cost - v.cost) < 1e-12;
    return [k, fmt.pct(v.accuracy), fmt.usd(v.cost), h("span", {}, tick(same), same ? " matches the file" : " differs from the file")];
  });
  return [
    section(7, "Learned router", { lead: "Learned router vs ", emph: "fixed pipelines",
      tail: ` · ${R.name || "router"} · test split, ${M.n_questions} questions` }),
    h("div", { class: "nr-chartcard wide" },
      h("h3", { class: "nr-h3" }, "Cost against accuracy, ", h("em", {}, "every pipeline")),
      svg,
      h("p", { class: "nr-caption" }, "Dashed line = the learned router as λ changes (the official sweep). Squares = fixed " +
        "pipelines, dark circle = v1 rules, diamond = learned at the chosen λ, grey dots = its two halves alone, open circle = " +
        "oracle (cheapest correct tier per question, known only afterwards). Hover a point for its numbers."),
      h("div", { class: "nr-proof-slider" },
        h("label", { class: "nr-flabel", for: "proof-lambda" }, "How much is accuracy worth? (λ)"), slider,
        h("div", { class: "ends" }, h("span", {}, "save money (high λ)"), h("span", {}, "accuracy first (low λ)"))),
      out),
    h("h3", { class: "nr-h3 nr-gap" }, `${fl.length} of ${(F.questions || []).length} questions `, h("em", {}, "flipped tier"),
      ` (learned vs v1, λ = ${fmt.int(F.lambda_chosen)})`),
    h("p", { class: "nr-body" }, `${better} became right, ${worse} became wrong, ${fl.length - better - worse} kept the same result.`),
    flipNote,
    table(["question id", "source", "category", "v1 tier", "learned tier", "v1 right?", "learned right?"],
      fl.map((f) => [f.id, f.source, f.category, f.from, f.to, tick(f.before), tick(f.after)])),
    h("h3", { class: "nr-h3 nr-gap" }, "Recomputed ", h("em", {}, "in your browser"), " from the per-question rows"),
    table(["pipeline", "accuracy", "est. cost / question", "check"], checkRows, [1, 2]),
    h("p", { class: "nr-caption" }, F.p_note || ""),
  ];
}

function learningCurve(M) {
  const rows = M.learning_curve || [];
  const card = h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Learning curve: ", h("em", {}, "regret"), " as training grows"));
  if (!rows.length) return add2(card, h("p", { class: "nr-hint" }, "No learning curve in the results."));
  const ns = [...new Set(rows.map((r) => r.n_train))].sort((a, b) => a - b);
  const maxN = Math.max(...ns) * 1.05, maxR = Math.max(...rows.map((r) => r.regret)) * 1.15 || 1;
  const W = 560, H = 300, m = { t: 14, r: 16, b: 46, l: 56 };
  const x = linear(0, maxN, m.l, W - m.r), y = linear(0, maxR, H - m.b, m.t);
  const svg = svgRoot(W, H, "Learning curve: regret of the learned router as the training set grows");
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(0, maxN, 5), fmt: (v) => String(Math.round(v)) },
    y: { scale: y, ticks: niceTicks(0, maxR, 5), fmt: (v) => v.toFixed(2) }, xTitle: "TRAINING QUESTIONS", yTitle: "REGRET (LOWER IS BETTER)" });
  const means = ns.map((n) => [n, mean(rows.filter((r) => r.n_train === n).map((r) => r.regret))]);
  plot.append(paint(s("path", { class: "curve", d: means.map(([n, v], i) => `${i ? "L" : "M"}${x(n)},${y(v)}`).join(" ") }), { stroke: "var(--accent)" }));
  for (const r of rows) {
    plot.append(withTip(paint(s("circle", { class: "pt-soft", cx: x(r.n_train), cy: y(r.regret), r: 3.2 }), { fill: "var(--accent)" }),
      [["training questions", r.n_train], ["seed", r.seed], ["regret", r.regret.toFixed(3)], ["accuracy", fmt.pct(r.accuracy)]]));
  }
  return add2(card, svg, h("p", { class: "nr-caption" }, "Each dot = one training subset (several random seeds); the line = their " +
    "average. Regret = how much (correct − λ × cost) was lost against the best tier for each question, on the test split. ", tag("real")));
}

function reliability(M) {
  const cal = M.calibration || {};
  const bins = (cal.bins || []).filter((b) => b.n > 0);
  const card = h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Reliability: is ", h("em", {}, "P(correct)"), " honest?"));
  const W = 560, H = 300, m = { t: 14, r: 16, b: 46, l: 56 };
  const x = linear(0, 1, m.l, W - m.r), y = linear(0, 1, H - m.b, m.t);
  const svg = svgRoot(W, H, "Reliability diagram of the learned router's P(correct)");
  const pc = (v) => String(Math.round(v * 100));
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(0, 1, 5), fmt: pc }, y: { scale: y, ticks: niceTicks(0, 1, 5), fmt: pc },
    xTitle: "PREDICTED P(CORRECT) (%)", yTitle: "OBSERVED SHARE CORRECT (%)" });
  plot.append(s("line", { class: "diag", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
  for (const b of bins) {
    plot.append(withTip(paint(s("circle", { class: "pt-soft", cx: x(b.mean_p), cy: y(b.observed), r: 3 + Math.sqrt(b.n) }), { fill: "var(--accent)" }),
      [["predicted", fmt.pct(b.mean_p)], ["observed", fmt.pct(b.observed)], ["predictions", b.n]]));
  }
  const total = bins.reduce((a, b) => a + b.n, 0);
  const high = bins.filter((b) => b.lo >= 0.8 - 1e-9).reduce((a, b) => a + b.n, 0);
  return add2(card, svg, h("p", { class: "nr-caption" }, `On the diagonal = honest. Bubble size = how many predictions. ECE ${fmt.num(cal.ece, 3)} · ` +
    `Brier ${fmt.num(cal.brier, 3)} · ${cal.n} predictions (questions × 3 tiers). P(correct) is a model estimate, not a calibrated ` +
    `probability; ${fmt.pct(total ? high / total : 0, 0)} of the predictions are 80% or higher, so the low end is barely tested. `, tag("real")));
}

function add2(el, ...kids) {
  kids.forEach((k) => el.append(k));
  return el;
}

function final1Part(F1) {
  const rows = Object.entries(F1.metrics || {});
  return [
    section(9, "Final benchmark", { lead: `final-1 · ${F1.total_cases} cases, `, emph: F1.mock ? "mock calls" : "real calls",
      tail: ` (${F1.source})` }),
    table(["pipeline", "accuracy", "est. $ / question", "avg time", "median time", "p95 time"],
      rows.map(([mode, mm]) => [MODE_NAMES[mode] || mode, fmt.pct(mm.accuracy), fmt.usd(mm.avg_estimated_cost_usd),
        fmt.ms(mm.avg_latency_ms), fmt.ms(mm.p50_latency_ms), fmt.ms(mm.p95_latency_ms)]), [1, 2, 3, 4, 5]),
    h("p", { class: "nr-caption" }, "Accuracy and times ", tag(F1.mock ? "mock" : "real"), " · cost ", tag("estimated"),
      " at reference prices (billed $0 on the free tier). The oracle row is computed afterwards, not a pipeline you can run."),
  ];
}

// ---------------------------------------------------------------- Final Prompt 6: results/cascade-1

const CASCADE_ROWS = [
  ["no_escalation", "no escalation (v1 tier)"], ["v1_fixed", "v1 fixed escalation (default)"],
  ["v1_voc", "v1 tier + VoC escalation"], ["learned_voc", "learned router + VoC (candidate)"],
  ["learned_only", "learned router, no escalation"], ["always_escalate", "always escalate one tier"],
  ["learned_voc_full", "learned + VoC, + verifier + 2nd sample (info)"], ["oracle", "oracle (hindsight)"],
];
const RC_SERIES = [
  ["v1_heuristic", "v1 heuristic confidence", "var(--c-esc)"],
  ["live", "learned confidence (live evidence)", "var(--accent)"],
  ["full", "learned (+ verifier + 2nd sample)", "var(--c-ok)"],
];

// risk-coverage: accept the most confident answers first; risk = share of the accepted ones that are wrong
export function riskCoverageChart(conf) {
  const W = 560, H = 300, m = { t: 14, r: 16, b: 46, l: 56 };
  const series = RC_SERIES.map(([k, label, color]) => [k === "v1_heuristic" ? conf.v1_heuristic : (conf.variants || {})[k], label, color])
    .filter(([d]) => d && (d.points || []).length);
  const maxR = Math.max(0.05, ...series.flatMap(([d]) => d.points.map((p) => p[1]))) * 1.1;
  const x = linear(0, 1, m.l, W - m.r), y = linear(0, maxR, H - m.b, m.t);
  const svg = svgRoot(W, H, "Risk-coverage curves of the learned and the v1 heuristic confidence");
  const pc = (v) => String(Math.round(v * 100));
  const plot = axes(svg, { W, H, m, x: { scale: x, ticks: niceTicks(0, 1, 5), fmt: pc }, y: { scale: y, ticks: niceTicks(0, maxR, 5), fmt: pc },
    xTitle: "SHARE OF ANSWERS ACCEPTED (%)", yTitle: "SHARE OF THOSE THAT ARE WRONG (%)" });
  for (const [d, label, color] of series) {
    let path = `M${x(0).toFixed(1)},${y(d.points[0][1]).toFixed(1)}`;
    for (const [c, r] of d.points) path += ` H${x(c).toFixed(1)} V${y(r).toFixed(1)}`;
    plot.append(withTip(paint(s("path", { class: "curve", d: path }), { stroke: color }),
      [["confidence", label], ["AUROC", fmt.num(d.auroc, 3)], ["AURC (lower = better)", fmt.num(d.aurc, 3)]]));
  }
  const base = conf.v1_heuristic && conf.v1_heuristic.base_risk;
  if (base !== null && base !== undefined) plot.append(s("line", { class: "diag", x1: x(0), y1: y(base), x2: x(1), y2: y(base) }));
  const leg = h("div", { class: "nr-legend", "aria-hidden": "true" }, ...series.map(([, label, color]) => {
    const i = h("i");
    i.style.background = color;
    return h("span", {}, i, label);
  }));
  return { svg, legend: leg };
}

function ci(a) {
  return a && a[0] !== null && a[0] !== undefined ? `${a[0] >= 0 ? "+" : ""}${a[0].toFixed(1)} .. ${a[1] >= 0 ? "+" : ""}${a[1].toFixed(1)}` : "–";
}

export function cascadePart(C) {
  const S = C.strategies || {}, cmp = C.compare || {}, P = C.promotion || {}, conf = C.confidence || {};
  const rows = CASCADE_ROWS.filter(([k]) => S[k]).map(([k, label]) => {
    const b = cmp[k];
    return [label, fmt.pct(S[k].accuracy), fmt.usd(S[k].cost), fmt.pct(S[k].escalation_rate, 0),
      b ? `${b.acc_diff_points >= 0 ? "+" : ""}${b.acc_diff_points.toFixed(1)} pts (CI ${ci(b.acc_ci95)})` : (k === "v1_fixed" ? "reference" : "–")];
  });
  const confRows = [["v1 heuristic (not a probability)", conf.v1_heuristic],
    ...["live", "full", "no_verifier", "no_consistency", "no_prior"].map((k) => [`learned · ${k}`, (conf.variants || {})[k]])]
    .filter(([, d]) => d).map(([name, d]) => [name, fmt.num(d.auroc, 3),
      d.auroc_ci ? `${fmt.num(d.auroc_ci[0], 2)} .. ${fmt.num(d.auroc_ci[1], 2)}` : "–",
      d.diff_vs_v1 !== undefined ? `${d.diff_vs_v1 >= 0 ? "+" : ""}${fmt.num(d.diff_vs_v1, 3)} (${fmt.num(d.diff_ci[0], 2)} .. ${fmt.num(d.diff_ci[1], 2)})` : "–",
      fmt.num(d.ece, 3), fmt.num(d.aurc, 3)]);
  const rc = riskCoverageChart(conf);
  const dv = ((C.differences || {}).learned_voc) || {};
  const dv1 = ((C.differences || {}).v1_voc) || {};
  const n = (o) => (o && o.n) || 0;
  const verdict = P.promote ? "PROMOTED" : "NOT PROMOTED: v1 stays the default";
  return [
    section(10, "Confidence + escalation", { lead: "Learned confidence and value of computation: ", emph: P.promote ? "promoted" : "not promoted", tail: "" }),
    h("div", { class: "nr-caveats", role: "note" }, h("h3", {}, "READ THIS FIRST"), h("ul", {},
      h("li", {}, `Promotion rule (written before training): ${verdict}. CI lower bound ${fmt.num(P.ci_lower_points, 1)} points vs v1; ` +
        `${P.cheaper ? "cheaper" : "not cheaper"} than v1.`),
      h("li", {}, `${C.n_questions} test questions (${conf.n_rows} answers, ${conf.n_wrong} of them wrong): every CI is wide. ` +
        `This was look number ${C.test_look || "?"} at the test split.`),
      h("li", {}, "Replayed from real outcome-matrix answers; costs are estimated at reference prices (billed $0)."),
      h("li", {}, `${C.confidence_label || "learned confidence, calibrated on dev"}. "live" = only evidence the running system has; ` +
        `"full" adds the verifier verdict and a second small answer (${C.second_samples} test questions).`))),
    table(["strategy (λ chosen on dev)", "accuracy", "est. cost / question", "escalated", "vs v1 fixed (paired bootstrap)"], rows, [1, 2, 3, 4]),
    h("p", { class: "nr-caption" }, `λ = ${fmt.num(C.lambda, 0)} per USD for learned + VoC, ${fmt.num(C.lambda_v1_voc, 0)} for v1 + VoC (both chosen on dev). `,
      `Where the learned+VoC policy and v1's fixed rule disagreed: VoC skipped medium on ${n(dv.voc_skipped_medium)} question(s), ` +
      `declined where v1 escalated on ${n(dv.voc_declined_where_v1_escalated)}, escalated where v1 did not on ${n(dv.voc_escalated_where_v1_did_not)}. ` +
      `v1 + VoC escalated where v1 did not on ${n(dv1.voc_escalated_where_v1_did_not)} question(s). `, tag("real"), " ", tag("estimated")),
    h("div", { class: "nr-chartgrid" },
      add2(h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Risk-coverage: ", h("em", {}, "accept the surest answers first")),
        rc.svg, rc.legend, h("p", { class: "nr-caption" }, "A good confidence keeps the line low on the left. AURC = average height (lower is better). ",
          "The dashed line = the error rate when everything is accepted. ", tag("real")))),
      add2(h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Can it tell ", h("em", {}, "right from wrong?")),
        table(["confidence", "AUROC", "95% CI", "vs v1 (CI)", "ECE", "AURC"], confRows, [1, 2, 3, 4, 5]),
        h("p", { class: "nr-caption" }, "AUROC = chance a right answer scores above a wrong one (0.5 = a coin). Paired bootstrap over questions, 10,000 resamples. ", tag("real"))))),
  ];
}

// the router-2 / router-1 switch (only when both runs are on the server)
function routerSwitch(box, data) {
  const names = data.routers_available || [];
  if (names.length < 2) return null;
  const seg = h("div", { class: "nr-seg", role: "group", "aria-label": "Which learned-router run to show" });
  for (const n of names) {
    const b = h("button", { type: "button", "aria-pressed": String(n === data.router_name) },
      n === names[0] ? `${n} (latest)` : n);
    b.addEventListener("click", () => { if (n !== data.router_name) renderProof(box, n); });
    seg.append(b);
  }
  return h("div", { class: "nr-field" }, h("span", { class: "nr-flabel" }, "LEARNED-ROUTER RUN"), seg);
}

// draws the Proof chapters into `box`; resolves true when they are drawn. `router` = a run name or null (latest).
export async function renderProof(box, router = null) {
  box.replaceChildren(routingLine("Loading the saved proof files"));
  let data;
  try {
    data = await getJSON(router ? `/proof?router=${encodeURIComponent(router)}` : "/proof");
  } catch (e) {
    box.replaceChildren(section(6, "Proof", { lead: "The proof files ", emph: "did not load" }), failCard(e && e.card, { compact: true }));
    return false;
  }
  const F1 = data.final_1, R = data.router;
  const sw = routerSwitch(box, data);
  const good = wins(F1, data.cascade);
  const head = section(6, "Read this first", { lead: "Where it ", emph: "helped", tail: ", and where it " });
  head.querySelector("h2").append(h("em", {}, "did not"));          // both halves in the accent colour
  const out = [head,
    h("div", { class: "nr-honest" },
      good.length ? h("div", { class: "nr-wins", role: "note" }, h("h3", {}, "WHERE IT HELPED"),
        pointList(good)) : null,
      h("div", { class: "nr-caveats", role: "note" }, h("h3", {}, "WHERE IT DID NOT"), pointList(caveats(F1, R))))];
  if (sw) out.splice(1, 0, sw);
  if (R) {
    out.push(...frontierPart(R),
      section(8, "Learning", { lead: "Does it learn, and ", emph: "can its odds be trusted?", tail: "" }),
      h("div", { class: "nr-chartgrid" }, learningCurve(R.metrics), reliability(R.metrics)));
  } else {
    out.push(h("p", { class: "nr-hint" }, "The learned-router results (results/router-2, results/router-1) are not on this server."));
  }
  if (F1) out.push(...final1Part(F1));
  else out.push(h("p", { class: "nr-hint" }, "The final benchmark summary (results/final-1) is not on this server."));
  if (data.cascade) out.push(...cascadePart(data.cascade));
  else out.push(h("p", { class: "nr-hint" }, "The confidence + escalation results (results/cascade-1) are not on this server."));
  if (data.note) out.push(h("p", { class: "nr-caption" }, data.note));
  box.replaceChildren(...out);
  return true;
}
