// PROOF page: draws the saved results (GET /proof, read only). Nothing is re-run; numbers come from the files.
// The lambda slider steps through the OFFICIAL sweep in frontier.json (the real router evaluated at each lambda).
// Per-question choices are stored only at the chosen lambda, so the "flipped" list is exact there and says so.

import { $, h, s, add, clear, fmt, tag } from "./dom.js";
import { getJSON, errorCard } from "./api.js";
import { frame, marker } from "./charts.js";

const TIERS = ["small", "medium", "strong"];
let loaded = false;

// [key in frontier.json, label, marker, colour class, label offset [dx, dy, anchor] or null = no label]
const POINTS = [
  ["always-small", "always small", "square", "p-small", [10, 16, "start"]],
  ["always-medium", "always medium", "square", "p-medium", [10, -10, "start"]],
  ["always-strong", "always strong", "square", "p-strong", [-10, -10, "end"]],
  ["v1 rules", "v1 rules (default)", "circle", "p-v1", [-10, 20, "end"]],
  ["kNN+prior (learned)", "learned", "diamond", "p-learned", [10, 20, "start"]],
  ["oracle", "oracle (hindsight)", "circle", "p-oracle", [10, -10, "start"]],
  ["prior only", "prior only", "circle", "p-other", null],
  ["kNN only", "kNN only", "circle", "p-other", null],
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

function shareBar(share) {
  const bar = h("div", { class: "share", role: "img",
    "aria-label": TIERS.map((t) => `${t} ${fmt.pct(share[t] || 0, 0)}`).join(", ") });
  for (const t of TIERS) {
    const d = h("div", { class: `k-${t}`, title: `${t}: ${fmt.pct(share[t] || 0, 0)}` });
    d.style.width = `${((share[t] || 0) * 100).toFixed(2)}%`;
    bar.append(d);
  }
  return bar;
}

function frontierSection(R) {
  const F = R.frontier, M = R.metrics;
  const routers = F.routers;
  const sweep = [...(F.sweeps.blend || [])].sort((a, b) => b.lambda - a.lambda);     // left = save money
  const costs = [...Object.values(routers).map((r) => r.cost), ...sweep.map((p) => p.cost)].filter((x) => x >= 0);
  const accs = [...Object.values(routers).map((r) => r.accuracy), ...sweep.map((p) => p.accuracy)];
  const yMin = Math.max(0, Math.floor((Math.min(...accs) - 0.03) * 20) / 20);
  const { svg, x, y, plot } = frame({
    x: [0, Math.max(...costs) * 1.12], y: [yMin, 1],
    xFmt: (v) => (v === 0 ? "$0" : `$${(v * 1e6).toFixed(0)}µ`), yFmt: (v) => `${Math.round(v * 100)}%`,
    xLabel: "estimated cost per question (µ$ = millionths of a dollar)", yLabel: "accuracy",
    title: "Cost versus accuracy of every pipeline on the 45 test questions",
  });
  const path = sweep.map((p, i) => `${i ? "L" : "M"}${x(p.cost).toFixed(1)},${y(p.accuracy).toFixed(1)}`).join(" ");
  plot.append(s("path", { class: "sweep", d: path }));
  for (const [key, label, shape, cls, pos] of POINTS) {
    const labelled = Boolean(pos);
    const r = routers[key];
    if (!r) continue;
    const cx = x(r.cost), cy = y(r.accuracy);
    const mk = marker(shape, cx, cy, labelled ? 6 : 4, `pt ${cls}`);
    mk.append(s("title", {}, `${label}: accuracy ${fmt.pct(r.accuracy)}, ${fmt.usd(r.cost)} per question (estimated)`));
    plot.append(mk);
    if (labelled) plot.append(s("text", { class: "pt-label", x: cx + pos[0], y: cy + pos[1], "text-anchor": pos[2] }, label));
  }
  const sel = s("circle", { class: "sel", r: 7 });
  plot.append(sel);

  const chosenIdx = sweep.reduce((best, p, i) =>
    Math.abs(Math.log10(p.lambda + 1) - Math.log10(F.lambda_chosen + 1)) <
    Math.abs(Math.log10(sweep[best].lambda + 1) - Math.log10(F.lambda_chosen + 1)) ? i : best, 0);
  const slider = h("input", { type: "range", min: "0", max: String(sweep.length - 1), step: "1",
    value: String(chosenIdx), id: "proof-lambda", "aria-describedby": "proof-lambda-out" });
  const out = h("div", { id: "proof-lambda-out", "aria-live": "polite" });
  const flipNote = h("p", { class: "small" });

  const update = () => {
    const i = Number(slider.value);
    const p = sweep[i];
    sel.setAttribute("cx", x(p.cost).toFixed(1));
    sel.setAttribute("cy", y(p.accuracy).toFixed(1));
    const lr = routers["kNN+prior (learned)"];
    add(clear(out),
      h("p", {}, h("strong", {}, `λ = ${fmt.int(Math.round(p.lambda))} per $`),
        i === chosenIdx ? " (the λ chosen on the dev split)" : "",
        `: accuracy ${fmt.pct(p.accuracy)} `, tag("real"), ` at ${fmt.usd(p.cost)} per question `, tag("estimated")),
      h("p", { class: "small" }, "Tier mix: ",
        TIERS.map((t) => `${t} ${fmt.pct(p.share[t] || 0, 0)}`).join(" · ")),
      shareBar(p.share),
      lr ? h("p", { class: "small muted" },
        `Compared with the chosen point: accuracy ${p.accuracy >= lr.accuracy ? "+" : ""}${((p.accuracy - lr.accuracy) * 100).toFixed(1)} points, ` +
        `cost ${p.cost >= lr.cost ? "+" : "−"}${fmt.usd(Math.abs(p.cost - lr.cost))} per question.`) : null);
    flipNote.textContent = i === chosenIdx
      ? "The list below is for this λ."
      : "Per-question choices are saved only at the chosen λ (1,000), so the list below does not move with the " +
        "slider. The point and the tier mix above are exact for every λ.";
  };
  slider.addEventListener("input", update);

  const fl = flips(F);
  const better = fl.filter((f) => !f.before && f.after).length;
  const worse = fl.filter((f) => f.before && !f.after).length;
  const table = h("table", { class: "t" },
    h("thead", {}, h("tr", {}, ...["question id", "source", "category", "v1 tier", "learned tier", "v1 right?", "learned right?"]
      .map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", {}, ...fl.map((f) => h("tr", {},
      h("td", {}, f.id), h("td", {}, f.source), h("td", {}, f.category), h("td", {}, f.from), h("td", {}, f.to),
      h("td", { class: f.before ? "tick-ok" : "tick-no" }, f.before ? "✓" : "✗"),
      h("td", { class: f.after ? "tick-ok" : "tick-no" }, f.after ? "✓" : "✗")))));

  const rc = recompute(F);
  const checkRows = Object.entries(rc).map(([k, v]) => {
    const file = routers[k];
    const same = file && Math.abs(file.accuracy - v.accuracy) < 1e-9 && Math.abs(file.cost - v.cost) < 1e-12;
    return h("tr", {}, h("td", {}, k), h("td", { class: "n" }, fmt.pct(v.accuracy)), h("td", { class: "n" }, fmt.usd(v.cost)),
      h("td", { class: same ? "tick-ok" : "tick-no" }, same ? "✓ matches the file" : "✗ differs from the file"));
  });

  update();
  return h("section", { class: "panel" },
    h("h2", { class: "label" }, `Learned router vs fixed pipelines · test split, ${M.n_questions} questions (read once)`),
    h("p", { class: "small" }, F.p_note || ""),
    svg,
    h("p", { class: "small muted" }, "Dashed line = the learned router as λ changes (the official sweep). Squares = " +
      "fixed pipelines, dark circle = v1 rules, diamond = learned at the chosen λ, grey dots = the learned router's " +
      "two halves alone (prior only, kNN only), open circle = oracle (cheapest correct tier per question, known only " +
      "afterwards). Hover a point for its numbers."),
    h("label", { class: "label", for: "proof-lambda" }, "How much is accuracy worth? (λ)"),
    slider,
    h("div", { class: "row between small" }, h("span", {}, "save money (high λ)"), h("span", {}, "accuracy first (low λ)")),
    out,
    h("h3", { class: "label small-label" }, `Questions that flipped tier (learned vs v1, at λ = ${fmt.int(F.lambda_chosen)})`),
    h("p", { class: "small" }, `${fl.length} of ${(F.questions || []).length} questions get a different tier than v1: ` +
      `${better} became right, ${worse} became wrong, ${fl.length - better - worse} kept the same result.`),
    flipNote,
    h("div", { class: "tbl-wrap" }, table),
    h("h3", { class: "label small-label" }, "Recomputed in your browser from the per-question rows"),
    h("div", { class: "tbl-wrap" }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, ...["pipeline", "accuracy", "est. cost / question", "check"].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, ...checkRows))));
}

function learningCurve(M) {
  const rows = M.learning_curve || [];
  if (!rows.length) return h("section", { class: "panel" }, h("p", {}, "No learning curve in the results."));
  const ns = [...new Set(rows.map((r) => r.n_train))].sort((a, b) => a - b);
  const reg = rows.map((r) => r.regret);
  const { svg, x, y, plot } = frame({
    W: 460, H: 300, x: [0, Math.max(...ns) * 1.05], y: [0, Math.max(...reg) * 1.15],
    xFmt: (v) => String(Math.round(v)), yFmt: (v) => v.toFixed(2),
    xLabel: "training questions", yLabel: "regret (lower is better)",
    title: "Learning curve: regret of the learned router as the training set grows",
  });
  for (const r of rows) {
    const c = s("circle", { class: "lc-dot", cx: x(r.n_train), cy: y(r.regret), r: 3 });
    c.append(s("title", {}, `${r.n_train} training questions, seed ${r.seed}: regret ${r.regret.toFixed(3)}, accuracy ${fmt.pct(r.accuracy)}`));
    plot.append(c);
  }
  const means = ns.map((n) => [n, mean(rows.filter((r) => r.n_train === n).map((r) => r.regret))]);
  plot.append(s("path", { class: "lc-line", d: means.map(([n, v], i) => `${i ? "L" : "M"}${x(n)},${y(v)}`).join(" ") }));
  return h("section", { class: "panel" },
    h("h2", { class: "label" }, "Learning curve"),
    svg,
    h("p", { class: "small" }, "Each dot = one training subset (several random seeds); the line = their average. Regret = " +
      "how much (correct − λ × cost) was lost against the best tier for each question, on the test split. ",
      tag("real")));
}

function reliability(M) {
  const cal = M.calibration || {};
  const bins = (cal.bins || []).filter((b) => b.n > 0);
  const { svg, x, y, plot } = frame({
    W: 460, H: 300, x: [0, 1], y: [0, 1], xFmt: (v) => `${Math.round(v * 100)}%`, yFmt: (v) => `${Math.round(v * 100)}%`,
    xLabel: "predicted P(correct)", yLabel: "observed share correct",
    title: "Reliability diagram of the learned router's P(correct)",
  });
  plot.append(s("line", { class: "diag", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
  for (const b of bins) {
    const c = s("circle", { class: "cal", cx: x(b.mean_p), cy: y(b.observed), r: 3 + Math.sqrt(b.n) });
    c.append(s("title", {}, `predicted ${fmt.pct(b.mean_p)} → observed ${fmt.pct(b.observed)} (${b.n} predictions)`));
    plot.append(c);
  }
  const total = bins.reduce((a, b) => a + b.n, 0);
  const high = bins.filter((b) => b.lo >= 0.8 - 1e-9).reduce((a, b) => a + b.n, 0);
  return h("section", { class: "panel" },
    h("h2", { class: "label" }, "Reliability diagram"),
    svg,
    h("p", { class: "small" }, `On the diagonal = honest. Bubble size = how many predictions. ECE ${fmt.num(cal.ece, 3)} · ` +
      `Brier ${fmt.num(cal.brier, 3)} · ${cal.n} predictions (questions × 3 tiers). P(correct) is a model estimate, ` +
      `not a calibrated probability; ${fmt.pct(total ? high / total : 0, 0)} of the predictions are 80% or higher, so ` +
      "the low end is barely tested. ", tag("real")));
}

function final1Table(F1) {
  const rows = Object.entries(F1.metrics || {});
  return h("section", { class: "panel" },
    h("h2", { class: "label" }, `Final benchmark final-1 · ${F1.total_cases} cases, real calls (${F1.source})`),
    h("div", { class: "tbl-wrap" }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, ...["pipeline", "accuracy", "est. $ / question", "avg time", "median time", "p95 time"]
        .map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, ...rows.map(([mode, m]) => h("tr", {},
        h("td", {}, MODE_NAMES[mode] || mode),
        h("td", { class: "n" }, fmt.pct(m.accuracy)),
        h("td", { class: "n" }, fmt.usd(m.avg_estimated_cost_usd)),
        h("td", { class: "n" }, fmt.ms(m.avg_latency_ms)),
        h("td", { class: "n" }, fmt.ms(m.p50_latency_ms)),
        h("td", { class: "n" }, fmt.ms(m.p95_latency_ms))))))),
    h("p", { class: "small muted" }, "Accuracy and times ", tag(F1.mock ? "mock" : "real"), " · cost ", tag("estimated"),
      " at reference prices (billed $0 on the free tier). The oracle row is computed afterwards, not a pipeline you can run."));
}

export function caveats(F1, R) {
  const out = [];
  const m = (F1 && F1.metrics) || {};
  const A = m.adaptive, Md = m.baseline_medium, S = m.baseline_strong;
  if (A && Md) {
    const d = Md.avg_estimated_cost_usd ? 1 - A.avg_estimated_cost_usd / Md.avg_estimated_cost_usd : 0;
    out.push(`No real saving against always-medium (v1, final-1): NeuroRoute ${fmt.usd(A.avg_estimated_cost_usd)} per ` +
      `question vs always-medium ${fmt.usd(Md.avg_estimated_cost_usd)} (${fmt.pct(Math.abs(d))} ${d >= 0 ? "less" : "more"}), ` +
      `accuracy ${fmt.pct(A.accuracy)} vs ${fmt.pct(Md.accuracy)}.` +
      (S ? ` The saving is against always-strong (${fmt.usd(S.avg_estimated_cost_usd)}).` : ""));
  }
  if (A && S) {
    out.push(`Average time is slower although the median is faster: NeuroRoute averages ${fmt.ms(A.avg_latency_ms)} vs ` +
      `always-strong ${fmt.ms(S.avg_latency_ms)}${Md ? ` and always-medium ${fmt.ms(Md.avg_latency_ms)}` : ""}, but its median is ` +
      `${fmt.ms(A.p50_latency_ms)} vs ${fmt.ms(S.p50_latency_ms)}. Its slowest questions are slower ` +
      `(p95 ${fmt.ms(A.p95_latency_ms)} vs ${fmt.ms(S.p95_latency_ms)}).`);
  }
  const ci = R && R.metrics.paired_bootstrap && R.metrics.paired_bootstrap["learned vs v1 rules"];
  out.push(`Small test sets: final-1 has ${F1 ? F1.total_cases : "?"} cases` +
    (R ? ` and the learned router's test split ${R.metrics.n_questions} questions` : "") +
    (ci ? `; the 95% interval for "learned minus v1" accuracy is ${ci.acc_ci95[0].toFixed(1)} to +${ci.acc_ci95[1].toFixed(1)} points` : "") +
    ". Differences of a few points can be noise.");
  if (R) {
    const L = R.frontier.routers["kNN+prior (learned)"], V = R.frontier.routers["v1 rules"];
    if (L && V && R.metrics.promotion && !R.metrics.promotion.promote) {
      out.push(`The learned router was not promoted: accuracy ${fmt.pct(L.accuracy)} vs v1 ${fmt.pct(V.accuracy)} at ` +
        `${fmt.usd(L.cost)} vs ${fmt.usd(V.cost)} per question, so the live site routes with the v1 rules.`);
    }
  }
  return out;
}

function render(data) {
  const body = clear($("proof-body"));
  const F1 = data.final_1, R = data.router_1;
  body.append(h("div", { class: "caveats", role: "note" },
    h("p", { class: "label" }, "Read this first: where it did not help"),
    h("ul", {}, ...caveats(F1, R).map((t) => h("li", {}, t)))));
  if (R) {
    body.append(frontierSection(R), h("div", { class: "grid2" }, learningCurve(R.metrics), reliability(R.metrics)));
  } else {
    body.append(h("p", { class: "panel" }, "The learned-router results (results/router-1) are not on this server."));
  }
  if (F1) body.append(final1Table(F1));
  else body.append(h("p", { class: "panel" }, "The final benchmark summary (results/final-1) is not on this server."));
  body.append(h("p", { class: "small muted" }, data.note || ""));
}

export function init() {}

export async function show() {
  if (loaded) return;
  loaded = true;
  try {
    render(await getJSON("/proof"));
  } catch (e) {
    loaded = false;
    clear($("proof-body")).append(errorCard(e, "Open this page again to retry."));
  }
}
