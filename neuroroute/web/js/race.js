// RACE page: one question, two live streams at the same time: NeuroRoute (adaptive) vs always-strong
// (/route/stream?mode=baseline_strong). The verdict uses only the two real results; it says so when always-strong
// did better.

import { $, h, clear, show, fmt, tag, NODE_LABEL } from "./dom.js";
import { stream, errorCard } from "./api.js";
import * as store from "./store.js";

let app;
let racing = false;
const LANES = {
  adaptive: { title: "NeuroRoute", sub: "plans each question: tools, the cheapest model that fits, checks", mode: "adaptive" },
  strong: { title: "Always-strong", sub: "every question goes to the strongest model", mode: "baseline_strong" },
};

function buildLane(key) {
  const def = LANES[key];
  const root = clear($(`lane-${key}`));
  const lane = {
    key, def, root,
    clock: h("div", { class: "clock", "aria-hidden": "true" }, "0.00 s"),
    flag: h("span", { class: "flag" }, "ready"),
    cost: h("span", { class: "num" }, "$0"),
    calls: h("span", { class: "num" }, "0"),
    steps: h("div", { class: "lane-steps" }),
    answer: h("div", { class: "answer-text" }),
    stop: h("p", { class: "stop-line" }),
    err: h("div", {}),
    chips: new Map(),
    planIds: new Set(),
    spent: 0, nCalls: 0, start: 0, end: null, final: null, error: null,
  };
  root.append(
    h("div", { class: "row between" }, h("h2", {}, def.title), lane.flag),
    h("p", { class: "small muted" }, def.sub),
    lane.clock,
    h("p", { class: "small" }, "Spent ", lane.cost, " ", tag(app.mock ? "mock" : "estimated"), " · model calls ", lane.calls),
    lane.steps, lane.answer, lane.stop, lane.err);
  return lane;
}

function addPlan(lane, plan) {
  if (lane.planIds.has(plan.plan_id)) return;
  lane.planIds.add(plan.plan_id);
  if (plan.amends_plan_id) lane.steps.append(h("span", { class: "step ok" }, "escalated →"));
  else clear(lane.steps);
  lane.chips.clear();                       // node ids restart in an amended plan: track only the current plan
  for (const n of plan.nodes) {
    const chip = h("span", { class: "step", title: n.type }, NODE_LABEL[n.type] || n.type);
    lane.chips.set(n.id, chip);
    lane.steps.append(chip);
  }
}

function onLaneEvent(lane, type, d) {
  switch (type) {
    case "run_started":
      if (d.cached) lane.flag.textContent = "from the cache";
      break;
    case "plan":
      addPlan(lane, d.plan);
      break;
    case "escalation_decision":
      if (d.escalate && d.amended_plan) addPlan(lane, d.amended_plan);
      break;
    case "node_started": {
      const c = lane.chips.get(d.node_id);
      if (c) c.className = "step running";
      break;
    }
    case "node_finished": {
      const c = lane.chips.get(d.node_id);
      const ok = d.status === "executed";
      if (c) {
        c.className = `step ${!ok ? "fail" : d.error_type ? "warn" : "ok"}`;
        c.title = `${d.model_label || d.type} · ${fmt.ms(d.latency_ms)} · ${fmt.usd(d.estimated_cost_usd)}`;
      }
      lane.spent += d.estimated_cost_usd || 0;
      if (d.model) lane.nCalls += 1;
      lane.cost.textContent = fmt.usd(lane.spent);
      lane.calls.textContent = String(lane.nCalls);
      break;
    }
    case "node_skipped": {
      const c = lane.chips.get(d.node_id);
      if (c) c.className = "step skipped";
      break;
    }
    case "stop":
      lane.stop.textContent = d.sentence || "";
      break;
    default:
      break;
  }
}

const ORDINAL = ["1st", "2nd"];

function finishLane(lane, order) {
  const f = lane.final;
  lane.flag.textContent = `finished ${ORDINAL[order] || ""}`.trim();
  lane.flag.classList.add("done");
  lane.answer.textContent = f.final_answer || "";
  if (f.stop_decision && f.stop_decision.sentence) lane.stop.textContent = f.stop_decision.sentence;
  lane.cost.textContent = fmt.usd((f.metrics || {}).estimated_cost_usd);
  lane.calls.textContent = fmt.int((f.metrics || {}).model_calls);
  if (f.error_info) lane.err.append(errorCard({ card: f.error_info }));
  store.addRun(f.request_id, f.view_token);
}

function diffPct(a, b) {
  return b > 0 ? Math.abs(1 - a / b) : null;
}

export function verdict(a, b, { mock = false } = {}) {
  // a = NeuroRoute's final JSON, b = always-strong's. Returns plain sentences (no grading: nobody knows the truth).
  const out = [];
  const ma = a.metrics || {}, mb = b.metrics || {};
  const ta = ma.total_latency_ms, tb = mb.total_latency_ms;
  const ca = ma.estimated_cost_usd, cb = mb.estimated_cost_usd;
  if (a.cached || b.cached) {
    out.push("One answer came from the cache, so its time and cost are not a fair comparison this time.");
  }
  if (ta < tb) out.push(`NeuroRoute finished ${fmt.ms(tb - ta)} sooner (${fmt.ms(ta)} vs ${fmt.ms(tb)}).`);
  else if (ta > tb) out.push(`Always-strong was faster this time, by ${fmt.ms(ta - tb)} (${fmt.ms(tb)} vs ${fmt.ms(ta)}).`);
  else out.push("Both took the same time.");
  if (ca < cb) {
    const p = diffPct(ca, cb);
    out.push(`NeuroRoute cost an estimated ${fmt.usd(cb - ca)} less${p !== null ? ` (${fmt.pct(p, 0)} cheaper)` : ""}.`);
  } else if (ca > cb) {
    out.push(`Always-strong was cheaper this time: an estimated ${fmt.usd(cb)} vs NeuroRoute's ${fmt.usd(ca)}.`);
  } else {
    out.push(`Both cost the same (an estimated ${fmt.usd(ca)}).`);
  }
  if (a.low_confidence && !b.low_confidence && b.confidence !== null && b.confidence !== undefined) {
    out.push("Always-strong's answer passed its confidence check; NeuroRoute's did not.");
  }
  if (a.abstained && !b.abstained) out.push("Always-strong produced an answer; NeuroRoute did not.");
  out.push("Neither answer is graded here: read both and judge which is better.");
  if (mock) out.push("Mock mode: these numbers are not real.");
  return out;
}

async function start() {
  if (racing) return;
  const text = $("race-q").value;
  if (!text.trim()) {
    $("race-msg").textContent = "Type a question first.";
    return;
  }
  if (app.needsCode()) {
    app.askForCode("This demo needs an access code to run questions (a race sends 2).");
    return;
  }
  $("race-msg").textContent = "";
  racing = true;
  const btn = $("race-btn");
  btn.disabled = true;
  const box = $("race-verdict");
  show(box, false);
  const lanes = { adaptive: buildLane("adaptive"), strong: buildLane("strong") };
  const body = { text };
  if ($("race-nocache").checked) body.no_cache = true;
  const t0 = performance.now();
  let order = 0;
  const tick = setInterval(() => {
    const now = performance.now();
    for (const l of Object.values(lanes)) if (l.end === null) l.clock.textContent = `${((now - t0) / 1000).toFixed(2)} s`;
  }, 50);
  const runLane = async (lane) => {
    lane.flag.textContent = "running";
    try {
      lane.final = await stream(`/route/stream?mode=${lane.def.mode}`, body, (t, d) => onLaneEvent(lane, t, d));
      lane.end = performance.now();
      lane.clock.textContent = `${((lane.end - t0) / 1000).toFixed(2)} s`;
      finishLane(lane, order++);
    } catch (e) {
      lane.end = performance.now();
      lane.error = e;
      lane.flag.textContent = "stopped";
      lane.flag.classList.add("failed");
      lane.err.append(errorCard(e, e && e.card && e.card.type === "access_code_required"
        ? "Check the access code under Settings (top right)." : null));
    }
  };
  await Promise.allSettled([runLane(lanes.adaptive), runLane(lanes.strong)]);
  clearInterval(tick);
  racing = false;
  btn.disabled = false;

  clear(box);
  const a = lanes.adaptive, b = lanes.strong;
  if (a.final && b.final) {
    const kind = a.final.mock ? "mock" : "real";
    box.append(h("p", { class: "label" }, "Verdict"),
      ...verdict(a.final, b.final, { mock: Boolean(a.final.mock) }).map((t) => h("p", {}, t)),
      h("p", { class: "small muted" }, "Times: measured on the server ", tag(kind),
        " · costs: estimated at reference prices ", tag(a.final.mock ? "mock" : "estimated"),
        " · the clocks above also include the network."));
  } else {
    const failed = [a, b].filter((l) => l.error).map((l) => `${l.def.title} stopped (${(l.error.card || {}).title || "error"})`);
    box.append(h("p", { class: "label" }, "Race incomplete"), h("p", {}, `${failed.join("; ")}. No verdict from one result.`));
  }
  show(box, true);
}

export function init(a) {
  app = a;
  $("race-btn").addEventListener("click", start);
  $("race-q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      start();
    }
  });
  app.onHealth(() => {
    if (!racing) {
      buildLane("adaptive");
      buildLane("strong");
    }
  });
}
