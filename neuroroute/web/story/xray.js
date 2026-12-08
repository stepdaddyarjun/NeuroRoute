// Chapter 05: a mini X-ray. It types three sample questions and asks the REAL server for the $0 plan preview
// (POST /plan/live: estimator + planner + learned router, never a model call). It only ever calls /plan/live.

import { $, h, clear, reducedMotion, NODE_KIND, NODE_LABEL } from "../js/dom.js";
import { postJSON } from "../js/api.js";

export const SAMPLES = [
  "Hi! How are you today?",
  "What is 18% of 2,450?",
  "An employee on medical leave was fired. Does the policy and the law allow this, and what should HR do?",
];
export const XRAY_ENDPOINT = "/plan/live";
const TYPE_MS = 26, HOLD_MS = 3600;

let ctx = null;
let built = false, running = false, paused = false;
let idx = 0, timer = 0, ctl = null;
const cache = new Map();         // one preview per sample per page view: the loop never floods the server
const ui = {};

export function init(c) {
  ctx = c;
  const body = $("st-xray");
  if (!body) return;
  clear(body);
  ui.q = h("div", { class: "st-xq", "aria-live": "polite" });
  ui.meta = h("div", { class: "st-xmeta" });
  ui.plan = h("div", { class: "st-xplan" });
  ui.bars = h("div", { class: "st-xbars" });
  ui.note = h("p", { class: "st-legend" });
  ui.chips = h("div", { class: "st-xchips" }, SAMPLES.map((t, i) => {
    const b = h("button", { type: "button", class: "nr-btn nr-small", "data-i": String(i) }, `Sample ${i + 1}`);
    b.addEventListener("click", () => { paused = true; ui.pause.textContent = "▶ Auto-play"; select(i, true); });
    return b;
  }));
  ui.pause = h("button", { type: "button", class: "nr-btn nr-small" }, "❚❚ Pause");
  ui.pause.addEventListener("click", () => {
    paused = !paused;
    ui.pause.textContent = paused ? "▶ Auto-play" : "❚❚ Pause";
    if (!paused) next();
  });
  const tryBtn = h("button", { type: "button", class: "nr-btn primary" }, "Try your own →");
  tryBtn.addEventListener("click", tryOwn);
  body.append(h("div", { class: "st-xray" },
    h("div", { class: "st-xleft" }, h("span", { class: "st-mono st-xk" }, "question"), ui.q, ui.meta,
      h("span", { class: "st-mono st-xk" }, "predicted P(correct) per model"), ui.bars),
    h("div", { class: "st-xright" }, h("span", { class: "st-mono st-xk" }, "the plan"), ui.plan)),
  h("div", { class: "st-xctl" }, ui.chips, ui.pause, tryBtn), ui.note);
  built = true;
  if (reducedMotion()) { paused = true; ui.pause.hidden = true; }
}

function tryOwn() {
  const box = $("prompt");
  if (box) {
    box.value = SAMPLES[idx];
    box.dispatchEvent(new Event("input", { bubbles: true }));
  }
  window.location.hash = "#route";
}

export function visible(on) {
  if (!built) return;
  if (on && !running) {
    running = true;
    select(idx, reducedMotion() || paused);
  } else if (!on && running) {
    running = false;
    clearTimeout(timer);
    if (ctl) ctl.abort();
  }
}

function next() {
  clearTimeout(timer);
  if (!running || paused) return;
  timer = setTimeout(() => select((idx + 1) % SAMPLES.length, false), HOLD_MS);
}

async function select(i, instant) {
  clearTimeout(timer);
  idx = i;
  ui.chips.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.i === String(i) ? "true" : "false"));
  const text = SAMPLES[i];
  const pending = preview(text);
  if (instant) {
    render(text, await pending.catch((e) => ({ error: e })));
    return;
  }
  // type it out, then show the plan the server returned
  const chars = Array.from(text);
  for (let k = 1; k <= chars.length; k++) {
    if (!running || idx !== i) return;
    clear(ui.q).append(chars.slice(0, k).join(""), h("span", { class: "st-caret" }));
    await new Promise((r) => { timer = setTimeout(r, TYPE_MS); });
  }
  const res = await pending.catch((e) => ({ error: e }));
  if (!running || idx !== i) return;
  render(text, res);
  next();
}

function preview(text) {
  if (cache.has(text)) return Promise.resolve(cache.get(text));
  if (ctl) ctl.abort();
  ctl = new AbortController();
  return postJSON(XRAY_ENDPOINT, { text }, { signal: ctl.signal }).then((r) => { cache.set(text, r); return r; });
}

function highlighted(text, features) {
  // feature spans are code-point offsets (Python); mark every trigger word
  const cps = Array.from(text);
  const mark = new Array(cps.length).fill(null);
  for (const f of features || []) for (const [a, b] of f.spans || []) for (let k = a; k < b && k < cps.length; k++) mark[k] = mark[k] || f.name;
  const out = [];
  let k = 0;
  while (k < cps.length) {
    const name = mark[k];
    let j = k;
    while (j < cps.length && mark[j] === name) j++;
    const seg = cps.slice(k, j).join("");
    out.push(name ? h("mark", { class: "st-trig", title: `trigger: ${name.replace(/_/g, " ")}` }, seg) : seg);
    k = j;
  }
  return out;
}

function render(text, r) {
  clear(ui.q).append(...(r && !r.error ? highlighted(text, r.features) : [text]));
  clear(ui.meta); clear(ui.plan); clear(ui.bars); clear(ui.note);
  if (!r || r.error) {
    ui.plan.append(h("p", { class: "st-p st-warn" }, "The server is not answering right now, so the live preview is paused. The rest of the story works without it."));
    return;
  }
  ui.meta.append(h("span", { class: "st-pill" }, r.category.replace(/_/g, " ")), h("span", { class: "st-mono" }, `score ${r.score.toFixed(2)}`),
    h("span", { class: "st-pill ok" }, `${r.model_calls_made} model calls`));
  const byId = Object.fromEntries(r.plan.nodes.map((n) => [n.id, n]));
  (r.plan.layers || []).forEach((layer, li) => {
    if (li) ui.plan.append(h("span", { class: "st-xarrow", "aria-hidden": "true" }, "→"));
    ui.plan.append(h("div", { class: "st-xlayer" }, layer.map((id) => {
      const n = byId[id];
      const cond = n.condition && n.condition !== "always" ? n.condition.replace(/^if_/, "if ").replace(/_/g, " ") : "";
      return h("span", { class: `st-xnode k-${NODE_KIND[n.type] || "stage"}` }, NODE_LABEL[n.type] || n.type, cond ? h("i", {}, cond) : null);
    })));
  });
  const L = r.learned;
  if (L && L.applicable) {
    for (const t of ["small", "medium", "strong"]) {
      const fill = h("span", { class: "st-bar p" });
      fill.style.setProperty("--w", L.p[t].toFixed(4));
      ui.bars.append(h("div", { class: `st-lrow k-${t} ${L.guarded_tier === t ? "win" : ""}` }, h("span", { class: "st-lt" }, t),
        h("span", { class: "st-lcell" }, fill, h("span", { class: "st-lnum" }, L.p[t].toFixed(3)))));
    }
    ui.note.append("Bars: the learned router’s estimate from similar past questions (experimental; the rules decide the plan). ");
  } else {
    ui.bars.append(h("p", { class: "st-legend" }, L && L.reason ? `No learned estimate here: ${L.reason}.` : "No learned estimate for this question."));
  }
  ui.note.append("Underlined: the words that triggered the estimate.");
}
