// MY RUNS page: this browser's runs (ids + view tokens in localStorage), and one trace opened with its token:
// plan, nodes, what happened in order, stop ledger.

import { $, h, clear, fmt, tag, NODE_LABEL } from "./dom.js";
import { getJSON, errorCard } from "./api.js";
import { Graph } from "./graph.js";
import * as store from "./store.js";

const GONE = "Not on the server any more: the free server forgets traces when it restarts.";
async function fetchTrace(id, token) {
  const r = await getJSON(`/traces/${encodeURIComponent(id)}?token=${encodeURIComponent(token)}`);
  return r.trace;
}

function stateOf(r) {
  if (!r) return "pending";
  if (r.status === "skipped") return "skipped";
  if (r.status !== "executed") return "fail";
  return r.error_type ? "warn" : "ok";
}

function summaryLine(t) {
  const q = (t.input_text || "").replace(/\s+/g, " ").trim();
  const when = new Date(t.timestamp);
  return [
    Number.isNaN(when.getTime()) ? "" : when.toLocaleString(),
    t.mode === "adaptive" ? "NeuroRoute" : t.mode.replace(/_/g, " "),
    t.complexity ? t.complexity.category.replace(/_/g, " ") : "fixed pipeline",
    `${fmt.usd(t.estimated_cost_usd)} est.`,
    t.cached ? "cache" : null,
    t.mock ? "MOCK" : null,
  ].filter(Boolean).join(" · ") + (q ? ` — “${q.length > 90 ? q.slice(0, 89) + "…" : q}”` : "");
}

async function list() {
  const body = clear($("runs-body"));
  const runs = store.getRuns();
  if (!runs.length) {
    body.append(h("p", { class: "panel" }, "No runs from this browser yet. Run a question on the Live or Race page ",
      "and it will appear here."));
    return;
  }
  const ul = h("ul", { class: "runs-list" });
  const forget = h("button", { class: "btn ghost", type: "button" }, "Forget all runs in this browser");
  forget.addEventListener("click", () => {
    store.clearRuns();
    list();
  });
  body.append(h("p", { class: "small muted" }, `${runs.length} run${runs.length === 1 ? "" : "s"} (newest first).`), ul, forget);
  const items = runs.map((r) => {
    const li = h("li", {}, h("span", { class: "muted" }, `${r.id}: loading…`));
    ul.append(li);
    return { r, li };
  });
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const { r, li } = items[next++];
      try {
        const t = await fetchTrace(r.id, r.token);
        clear(li).append(h("a", { href: `#runs/${encodeURIComponent(r.id)}` }, summaryLine(t)));
      } catch (e) {
        const rm = h("button", { class: "btn link", type: "button" }, "remove from this list");
        rm.addEventListener("click", () => {
          store.removeRun(r.id);
          li.remove();
        });
        clear(li).append(h("span", { class: "muted" }, `${r.id}: ${e && e.status === 404 ? GONE : (e.card || {}).title || "could not load"} `), rm);
      }
    }
  };
  await Promise.all([worker(), worker(), worker()]);
}

function nodesTable(results, kind) {
  return h("div", { class: "tbl-wrap" }, h("table", { class: "t" },
    h("thead", {}, h("tr", {}, ...["step", "status", "model", "tokens in / out (reasoning)", "time", "est. $", "why"]
      .map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", {}, ...(results || []).map((r) => h("tr", {},
      h("td", {}, `${r.node_id} ${NODE_LABEL[r.type] || r.type}`),
      h("td", { class: r.status === "executed" ? (r.error_type ? "warn-text" : "tick-ok") : r.status === "skipped" ? "muted" : "tick-no" },
        r.status + (r.error_type ? ` (${r.error_type})` : "")),
      h("td", {}, r.model_label || r.model || "–"),
      h("td", { class: "n" }, r.model ? `${fmt.int(r.input_tokens)} / ${fmt.int(r.output_tokens)}` +
        (r.reasoning_tokens ? ` (${fmt.int(r.reasoning_tokens)})` : "") : "–"),
      h("td", { class: "n" }, r.status === "skipped" ? "–" : fmt.ms(r.latency_ms)),
      h("td", { class: "n" }, fmt.usd(r.cost_usd)),
      h("td", { class: "small" }, r.reason || ""))))),
  h("p", { class: "small muted" }, "Tokens and times ", tag(kind), " · $ ", tag(kind === "mock" ? "mock" : "estimated"),
    " at reference prices"));
}

function drawPlan(plan, results, title, lastWins) {
  const div = h("div", { class: "graph", role: "img" });
  const wrap = h("div", {}, h("h3", { class: "label small-label" }, title), div);
  const g = new Graph(div);
  g.render(plan.nodes, plan.answer_node);
  const byId = new Map();
  for (const r of results || []) {
    if (lastWins || !byId.has(r.node_id)) byId.set(r.node_id, r);   // original plan: first result; amended: last
  }
  for (const n of plan.nodes) {
    const r = byId.get(n.id);
    g.setState(n.id, stateOf(r), r ? {
      line2: r.model_label || (r.status === "skipped" ? "skipped" : r.status),
      line3: r.status === "skipped" ? "" : `${fmt.ms(r.latency_ms)} · ${fmt.usd(r.cost_usd)}`,
      detail: r.reason } : { line2: "no result recorded" });
  }
  return wrap;
}

function timeline(t) {
  const items = [];
  items.push(`Received: ${t.has_audio ? "a voice recording" : "text"}${t.has_image ? " and an image" : ""}.`);
  if (t.complexity) items.push(`Estimated: score ${fmt.num(t.complexity.score)} → ${t.complexity.category.replace(/_/g, " ")}.`);
  const escalations = t.escalations || [];
  (t.attempts || []).forEach((a, i) => {
    const esc = escalations.find((e) => e.amended_plan_id === a.plan_id);
    if (esc) items.push(`Escalation: ${esc.action} (${esc.reason}).`);
    items.push(`${i === 0 ? "Plan" : "Amended plan"} ${a.plan_id} ran: confidence ${a.confidence === null ? "–" : fmt.num(a.confidence)}` +
      (a.accepted === null ? "" : a.accepted ? " (accepted)" : " (not accepted)") +
      (a.verifier_ran ? `, checker said ${a.verifier_verdict || "nothing usable"}` : "") + ".");
  });
  for (const e of escalations) {
    if (!(t.attempts || []).some((a) => a.plan_id === e.amended_plan_id)) {
      items.push(`Escalation ${e.affordable ? "planned but not run" : "refused (budget)"}: ${e.action}. ${e.reason}`);
    }
  }
  for (const n of t.notes || []) items.push(`Note: ${n.text}`);
  items.push(t.stop_decision ? t.stop_decision.sentence : `Stopped: ${t.termination_reason.replace(/_/g, " ")}.`);
  return h("ol", {}, ...items.map((x) => h("li", {}, x)));
}

async function openRun(id) {
  const body = clear($("runs-body"));
  body.append(h("p", {}, h("a", { href: "#runs" }, "← all my runs")));
  const token = store.tokenFor(id);
  if (!token) {
    body.append(h("p", { class: "panel" }, "This browser has no view token for that run, so it can't be opened here. " +
      "Only the browser that ran a question can open its trace."));
    return;
  }
  const holder = h("div", {}, h("p", { class: "muted" }, "Loading the trace…"));
  body.append(holder);
  let t;
  try {
    t = await fetchTrace(id, token);
  } catch (e) {
    clear(holder).append(e && e.status === 404 ? h("p", { class: "panel" }, GONE) : errorCard(e));
    return;
  }
  const kind = t.mock ? "mock" : "real";
  const sd = t.stop_decision || {};
  clear(holder).append(
    h("div", { class: "panel" },
      h("h2", { class: "label" }, `Trace ${t.request_id}`),
      h("p", { class: "small muted" }, summaryLine(t)),
      t.mock ? h("p", { class: "card amber" }, "MOCK run: the answer and every number are fake.") : null,
      h("h3", { class: "label small-label" }, "Question"),
      h("p", { class: "echo" }, t.input_text || "(no text)"),
      h("h3", { class: "label small-label" }, "Answer"),
      h("div", { class: "answer answer-text" }, t.final_answer || "(no answer)"),
      h("p", { class: "stop-line" }, sd.sentence || ""),
      sd.numbers ? h("p", { class: "small muted" }, "Stop ledger: " + Object.entries(sd.numbers)
        .filter(([, v]) => v !== null).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(" · ")) : null,
      h("p", { class: "small" }, "Total ", h("span", { class: "num" }, fmt.ms(t.total_latency_ms)), tag(kind),
        " · ", h("span", { class: "num" }, `${fmt.int(t.input_tokens)} in / ${fmt.int(t.output_tokens)} out tokens`), tag(kind),
        " · ", h("span", { class: "num" }, fmt.usd(t.estimated_cost_usd)), tag(t.mock ? "mock" : "estimated"),
        " · billed ", h("span", { class: "num" }, fmt.usd(t.billed_cost_usd)), tag(kind),
        t.confidence === null || t.confidence === undefined ? "" : ` · heuristic confidence ${fmt.num(t.confidence)}`)),
    h("div", { class: "panel" },
      t.initial_plan ? drawPlan(t.initial_plan, t.node_results, "Plan", false) : null,
      t.amended_plan ? drawPlan(t.amended_plan, t.node_results, "Amended plan (after escalation)", true) : null,
      h("h3", { class: "label small-label" }, "Steps"),
      nodesTable(t.node_results, kind),
      h("h3", { class: "label small-label" }, "What happened, in order"),
      timeline(t)));
}

export function init() {}

export function show(arg) {
  if (arg) openRun(arg);
  else list();
}
