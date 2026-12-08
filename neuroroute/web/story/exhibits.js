// The STORY page's exhibits: hand-written SVG and CSS transitions; every number comes from facts.json.
// Each exhibit is built once, then start(id) plays it when it scrolls into view. Reduced motion: final state only.

import { $, h, s, clear, reducedMotion, NODE_KIND, NODE_LABEL, CONDITION_LABEL } from "../js/dom.js";
import { chooseTier, lambdaFromSlider } from "../js/route.js";

let K = null;              // { fact, series, statEl, sourceMark, formatFact, app }
const built = new Set();
const timers = new Set();
let heroLoop = null;

const TIERS = ["small", "medium", "strong"];
const later = (fn, ms) => { const t = setTimeout(() => { timers.delete(t); fn(); }, ms); timers.add(t); return t; };
const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
const widthOf = (el, fallback = 720) => Math.max(300, Math.min(880, (el && el.clientWidth) || fallback));

export function init(ctx) {
  K = ctx;
  buildStages();
  for (const id of ["st-ex-hero", "st-ex-cards", "st-ex-frontier", "st-ex-lambda", "st-ex-curve", "st-ex-arch", "st-ex-bill"]) build(id);
  let w = window.innerWidth;
  window.addEventListener("resize", () => {
    if (Math.abs(window.innerWidth - w) < 60) return;
    w = window.innerWidth;
    clearTimeout(init.rt);
    init.rt = setTimeout(rebuildAll, 200);
  });
}

function rebuildAll() {
  if (!K) return;
  pause();
  for (const id of ["st-ex-hero", "st-ex-frontier", "st-ex-curve", "st-ex-arch"]) {
    const was = built.has(id);
    built.delete(id);
    build(id);
    if (was) start(id);
  }
}

export function retheme() { /* colours are CSS variables: nothing to redraw */ }

export function pause() {
  for (const t of timers) clearTimeout(t);
  timers.clear();
  if (heroLoop) heroLoop.stop();
}

const BUILDERS = {
  "st-ex-hero": buildHero, "st-ex-cards": buildCards, "st-ex-frontier": buildFrontier, "st-ex-lambda": buildLambda,
  "st-ex-curve": buildCurve, "st-ex-arch": buildArch, "st-ex-bill": buildBill,
};
const STARTERS = {};

function build(id) {
  const fig = $(id);
  if (!fig || built.has(id) || !BUILDERS[id]) return;
  built.add(id);
  const ok = BUILDERS[id](fig);
  if (ok === false) fig.hidden = true;
}

export function start(id, instant = false) {
  const fig = $(id);
  if (!fig) return;
  if (instant || reducedMotion()) fig.classList.add("is-played", "no-anim");
  else fig.classList.add("is-played");
  if (STARTERS[id]) STARTERS[id](fig, instant || reducedMotion());
}

// ---------------------------------------------------------------- helpers

function svg(w, hgt, cls) {
  return s("svg", { viewBox: `0 0 ${w} ${hgt}`, width: "100%", class: `st-svg ${cls || ""}`, role: "img",
    preserveAspectRatio: "xMidYMid meet" });
}

function setStyle(el, prop, value) { el.style.setProperty(prop, value); }   // CSSOM: allowed by the CSP

function drawable(path) {
  // stroke-dash "draw" animation: the CSS transitions --len to 0 when the figure plays
  try {
    const len = Math.ceil(path.getTotalLength ? path.getTotalLength() : 1000);
    setStyle(path, "--len", String(len || 1000));
  } catch { setStyle(path, "--len", "1000"); }
  path.classList.add("st-draw");
}

function tierKind(type) { return NODE_KIND[type] || "stage"; }

function srcLine(ser, extra) {
  if (!ser) return null;
  return h("span", { class: "st-srcline" }, K.sourceMark(ser.source, ser.kind, extra || ser.note || null),
    ` ${ser.source}`);
}

// ---------------------------------------------------------------- 01 hero: a request flowing through a plan

function mainPath(plan) {
  const byId = Object.fromEntries(plan.nodes.map((n) => [n.id, n]));
  const chain = [];
  let cur = byId[plan.answer_node];
  while (cur) {
    chain.unshift(cur.id);
    cur = cur.depends_on && cur.depends_on.length ? byId[cur.depends_on[0]] : null;
  }
  const ver = plan.nodes.find((n) => n.type === "verify" && (n.depends_on || []).includes(plan.answer_node));
  if (ver) chain.push(ver.id);
  return chain;
}

function layoutPlan(plan, W) {
  const byId = Object.fromEntries(plan.nodes.map((n) => [n.id, n]));
  const depth = {};
  const d = (id) => {
    if (depth[id] !== undefined) return depth[id];
    const deps = byId[id].depends_on || [];
    depth[id] = deps.length ? 1 + Math.max(...deps.map(d)) : 0;
    return depth[id];
  };
  plan.nodes.forEach((n) => d(n.id));
  const path = mainPath(plan);
  const cols = Math.max(...Object.values(depth)) + 3;             // + input + answer
  const H = 160, cy = 30;                                      // one optional branch fits below the main path
  const nw = Math.min(132, Math.floor((W - 24) / cols) - 18), nh = 40;
  const x = (c) => 12 + c * ((W - 24 - nw) / (cols - 1));
  const pos = { input: { x: x(0), y: cy, label: "question", kind: "stage", main: true } };
  const perCol = {};
  for (const n of plan.nodes) {
    const c = depth[n.id] + 1;
    const onMain = path.includes(n.id);
    const k = onMain ? 0 : (perCol[c] = (perCol[c] || 0) + 1);
    pos[n.id] = { x: x(c), y: cy + (onMain ? 0 : 62 * k), label: NODE_LABEL[n.type] || n.type,
      kind: tierKind(n.type), main: onMain, cond: CONDITION_LABEL[n.condition] || "" };
  }
  pos.output = { x: x(cols - 1), y: cy, label: "answer", kind: "stage", main: true };
  const edges = [];
  for (const n of plan.nodes) {
    const deps = n.depends_on && n.depends_on.length ? n.depends_on : ["input"];
    for (const dep of deps) edges.push([dep, n.id]);
  }
  const last = path[path.length - 1];
  edges.push([last, "output"]);
  return { pos, edges, path: ["input", ...path, "output"], nw, nh, H };
}

function drawPlan(plan, W) {
  const L = layoutPlan(plan, W);
  const root = svg(W, L.H, "st-plan");
  const gE = s("g", { class: "st-edges" }), gN = s("g", { class: "st-nodes" });
  const mid = (p) => [p.x + L.nw / 2, p.y + L.nh / 2];
  L.edges.forEach(([a, b], i) => {
    const A = L.pos[a], B = L.pos[b];
    const x1 = A.x + L.nw, y1 = A.y + L.nh / 2, x2 = B.x, y2 = B.y + L.nh / 2, mx = (x1 + x2) / 2;
    const p = s("path", { d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`,
      class: `st-edge ${A.main && B.main ? "main" : "alt"}` });
    setStyle(p, "--i", String(i));
    gE.append(p);
  });
  Object.entries(L.pos).forEach(([id, p], i) => {
    const g = s("g", { class: `st-node k-${p.kind} ${p.main ? "main" : "alt"}`, "data-id": id });
    setStyle(g, "--i", String(i));
    g.append(s("rect", { x: p.x, y: p.y, width: L.nw, height: L.nh, rx: 0 }),
      s("text", { x: mid(p)[0], y: mid(p)[1] + 4, "text-anchor": "middle" }, p.label));
    if (p.cond) g.append(s("text", { x: mid(p)[0], y: p.y + L.nh + 13, "text-anchor": "middle", class: "st-cond" }, p.cond));
    gN.append(g);
  });
  const pts = L.path.map((id) => mid(L.pos[id]));
  const route = s("path", { d: `M${pts.map((p) => p.join(",")).join(" L")}`, class: "st-route" });
  const dot = s("circle", { r: 7, cx: pts[0][0], cy: pts[0][1], class: "st-dot" });
  root.append(gE, gN, route, dot);
  return { root, route, dot, path: L.path };
}

function heroCaption(plan) {
  const what = { greeting: "a greeting → the small model", arithmetic: "arithmetic → small model + calculator",
    "high-risk": "a high-risk question → strong model + verifier" }[plan.kind] || plan.kind;
  return h("div", { class: "st-plancap" }, h("span", { class: "st-q" }, `“${plan.text || plan.case_id}”`),
    h("span", { class: "st-what" }, `${what} · case ${plan.case_id}`));
}

function buildHero(fig) {
  const ser = K.series("pathways");
  const body = $("st-hero-svg");
  if (!ser || !ser.data.length) return false;
  clear(body);
  const W = widthOf(body);
  if (reducedMotion()) {
    // small multiples: the three plans side by side (stacked on a phone), no motion
    for (const plan of ser.data) body.append(h("div", { class: "st-planbox is-on" }, heroCaption(plan), drawPlan(plan, W).root));
  } else {
    body.append(h("div", { class: "st-planbox", id: "st-hero-stage" }));
  }
  const cap = $("st-hero-cap");
  if (cap && !cap.nextElementSibling) cap.after(" ", srcLine(ser));
  STARTERS["st-ex-hero"] = (f, instant) => {
    if (instant || reducedMotion()) return;
    if (heroLoop) heroLoop.stop();
    heroLoop = heroCycle(ser.data, W);
  };
  return true;
}

function heroCycle(plans, W) {
  let i = 0, alive = true, raf = 0;
  const stage = $("st-hero-stage");
  const step = async () => {
    if (!alive || !stage) return;
    const plan = plans[i % plans.length];
    const d = drawPlan(plan, W);
    clear(stage).append(heroCaption(plan), d.root);
    d.root.querySelectorAll(".st-edge").forEach(drawable);
    await frame();
    stage.classList.add("is-on");
    // the dot travels along the plan's main path once the nodes are in
    later(() => {
      const len = d.route.getTotalLength(), D = 1700, t0 = performance.now();
      const visited = new Set();
      const nodes = d.path.map((id) => d.root.querySelector(`.st-node[data-id="${id}"]`));
      const tick = (now) => {
        if (!alive) return;
        const k = Math.min(1, (now - t0) / D), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
        const p = d.route.getPointAtLength(e * len);
        d.dot.setAttribute("cx", p.x.toFixed(1));
        d.dot.setAttribute("cy", p.y.toFixed(1));
        const idx = Math.min(nodes.length - 1, Math.floor(e * (nodes.length - 1) + 0.15));
        for (let j = 0; j <= idx; j++) if (!visited.has(j) && nodes[j]) { visited.add(j); nodes[j].classList.add("hit"); }
        if (k < 1) raf = requestAnimationFrame(tick);
        else later(() => { stage.classList.remove("is-on"); later(() => { i += 1; step(); }, 450); }, 1500);
      };
      raf = requestAnimationFrame(tick);
    }, 900);
  };
  step();
  return { stop() { alive = false; cancelAnimationFrame(raf); } };
}

// ---------------------------------------------------------------- 02 the problem: 20 cards, two pipelines

function laneOf(c) {
  const r = (c.route || "").split(",");
  if (r.includes("verify")) return "strong";
  return { llm_small: "small", llm_medium: "medium", llm_strong: "strong", vision: "vision", calculator: "tool" }[c.first_tier] || "small";
}

function badges(c) {
  const r = (c.route || "").split(",");
  const b = [];
  if (r.includes("retrieve")) b.push("docs");
  if (r.includes("calculator")) b.push("calc");
  if (r.includes("verify")) b.push("verify");
  if (c.escalated) b.push("↑");
  return b;
}

function card(c, kind, i) {
  const el = h("span", { class: `st-card k-${kind}`, title: `${c.id} · ${c.category} · “${c.text}” · route: ${c.route}` },
    h("b", {}, c.id), ...badges(c).map((x) => h("i", {}, x)));
  setStyle(el, "--i", String(i));
  return el;
}

function meter(key, label, kind) {
  const f = K.fact(key);
  if (!f) return null;
  const st = K.statEl(key, "usd", { scale: 20, derived: "final-1 average per question × 20" });
  const bar = h("span", { class: `st-meter-fill k-${kind}` });
  return { el: h("div", { class: "st-meter" }, h("span", { class: "st-meter-k" }, label),
    h("span", { class: "st-meter-bar" }, bar), h("span", { class: "st-meter-v" }, st)), bar, value: f.value };
}

function buildCards(fig) {
  const ser = K.series("cards");
  const body = $("st-cards");
  if (!ser || !ser.data.length) return false;
  const cards = ser.data;
  const mS = meter("f1.cost.strong", "20 × average, always strong", "strong");
  const mA = meter("f1.cost.adaptive", "20 × average, NeuroRoute", "verify");
  const left = h("div", { class: "st-side" }, h("div", { class: "st-side-h" }, "Fixed pipeline", h("span", {}, "input → strong model → output")),
    h("div", { class: "st-bin k-strong" }, h("span", { class: "st-bin-k" }, "strong model"),
      h("div", { class: "st-bin-cards" }, cards.map((c, i) => card(c, "strong", i)))));
  const lanes = ["small", "medium", "strong", "tool", "vision"];
  const groups = Object.fromEntries(lanes.map((l) => [l, []]));
  cards.forEach((c, i) => groups[laneOf(c)].push(card(c, laneOf(c), i)));
  const right = h("div", { class: "st-side" }, h("div", { class: "st-side-h" }, "NeuroRoute", h("span", {}, "each question gets its own route")),
    h("div", { class: "st-lanes" }, lanes.filter((l) => groups[l].length).map((l) =>
      h("div", { class: `st-bin st-lane k-${l}` }, h("span", { class: "st-bin-k" }, l === "tool" ? "calculator" : `${l} model`),
        h("div", { class: "st-bin-cards" }, groups[l])))));
  // both meters on one scale, same width, one under the other: a shorter bar always means a smaller cost
  const meters = h("div", { class: "st-meters" }, mS && mS.el, mA && mA.el);
  clear(body).append(left, right, meters, h("p", { class: "st-legend" },
    "Badges: docs = searched our documents · calc = calculator · verify = checked by a second model · ↑ = escalated once. ",
    srcLine(ser)));
  const max = Math.max(mS ? mS.value : 0, mA ? mA.value : 0) || 1;
  STARTERS["st-ex-cards"] = () => {
    for (const m of [mS, mA]) if (m) setStyle(m.bar, "--w", (m.value / max).toFixed(4));
  };
  return true;
}

// ---------------------------------------------------------------- 03 the frontier, drawn stroke by stroke

function axes(W, H, m, xmax, ymin, ymax, xl, yl) {
  const X = (v) => m.l + (v / xmax) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - ymin) / (ymax - ymin)) * (H - m.t - m.b);
  const g = s("g", { class: "st-axes" });
  g.append(s("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b }), s("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b }));
  for (let k = 0; k <= 4; k++) {
    const v = ymin + (k * (ymax - ymin)) / 4;
    g.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }),
      s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, `${v.toFixed(0)}%`));
  }
  for (let k = 0; k <= 4; k++) {
    const v = (k * xmax) / 4;
    g.append(s("text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, K.formatFact(v, "usd")));
  }
  g.append(s("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "ax" }, xl),
    s("text", { x: 14, y: m.t - 10, class: "ax" }, yl));
  return { g, X, Y };
}

// [colour, label, label offset x, offset y, anchor]: placed by hand so the labels never collide
const POINT_STYLE = {
  "always-small": ["small", "always small", 10, 18, "start"], "always-medium": ["medium", "always medium", -10, -12, "end"],
  "always-strong": ["strong", "always strong", -10, 20, "end"], "v1 rules": ["verify", "NeuroRoute rules (v1)", 10, 20, "start"],
  "kNN+prior (learned)": ["learned", "learned, chosen λ", 12, 4, "start"], oracle: ["oracle", "oracle (hindsight)", 10, -12, "start"],
};

function buildFrontier(fig) {
  const ser = K.series("frontier");
  const body = $("st-frontier");
  if (!ser || !ser.data.points.length) return false;
  const W = widthOf(body), H = Math.round(Math.min(400, Math.max(300, W * 0.52)));
  const pts = ser.data.points, sweep = [...ser.data.sweep];
  const all = [...pts, ...sweep];
  const xmax = Math.max(...all.map((p) => p.cost)) * 1.12;
  const ymin = Math.floor(Math.min(...all.map((p) => p.accuracy)) - 2), ymax = Math.ceil(Math.max(...all.map((p) => p.accuracy)) + 1.5);
  const m = { l: 52, r: 16, t: 30, b: 44 };
  const root = svg(W, H, "st-frontier");
  const A = axes(W, H, m, xmax, ymin, ymax, "cost per question (estimated)", "accuracy (TEST)");
  root.append(A.g);
  // the oracle's ceiling
  const o = pts.find((p) => p.name === "oracle");
  let step = 0;
  if (o) {
    const ln = s("line", { x1: m.l, x2: W - m.r, y1: A.Y(o.accuracy), y2: A.Y(o.accuracy), class: "st-ceiling st-appear" });
    setStyle(ln, "--i", String(step++));
    root.append(ln);
  }
  // the learned router's sweep, sorted by cost, drawn as one stroke
  const seen = new Set();
  const curve = sweep.sort((a, b) => a.cost - b.cost).filter((p) => {
    const k = `${p.cost.toFixed(9)}|${p.accuracy}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  if (curve.length > 1) {
    const d = `M${curve.map((p) => `${A.X(p.cost).toFixed(1)},${A.Y(p.accuracy).toFixed(1)}`).join(" L")}`;
    const path = s("path", { d, class: "st-curve" });
    root.append(path);
    drawable(path);
  }
  for (const p of pts) {
    const [kind, label, dx0, dy, anchor0] = POINT_STYLE[p.name] || ["stage", p.name, 10, 4, "start"];
    const g = s("g", { class: `st-pt k-${kind} st-appear` });
    setStyle(g, "--i", String(step++));
    const x = A.X(p.cost), y = A.Y(p.accuracy);
    const text = `${label} · ${p.accuracy.toFixed(1)}%`, tw = text.length * 6.7;
    let anchor = anchor0, dx = dx0;
    if (anchor === "start" && x + dx + tw > W - m.r) { anchor = "end"; dx = -Math.abs(dx); }
    if (anchor === "end" && x + dx - tw < m.l) { anchor = "start"; dx = Math.abs(dx); }
    g.append(s("circle", { cx: x, cy: y, r: kind === "learned" || kind === "verify" ? 7 : 6 }),
      s("text", { x: x + dx, y: y + dy, "text-anchor": anchor, class: "halo" }, text));
    root.append(g);
  }
  clear(body).append(root, h("p", { class: "st-legend" },
    h("span", { class: "sw k-learned" }), "learned router as λ changes  ", h("span", { class: "sw k-oracle dash" }),
    "oracle ceiling (hindsight)  ", srcLine(ser)));
  return true;
}

// ---------------------------------------------------------------- 04 the six stages

function buildStages() {
  const tabs = [...document.querySelectorAll("#st-ex-stages .st-stage")];
  const panels = [...document.querySelectorAll("#st-ex-stages .st-panel")];
  if (!tabs.length) return;
  const pick = (name, focus) => {
    tabs.forEach((t) => {
      const on = t.dataset.stage === name;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
    });
    panels.forEach((p) => { p.hidden = p.dataset.stage !== name; });
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => pick(t.dataset.stage, false));
    t.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      pick(tabs[(i + d + tabs.length) % tabs.length].dataset.stage, true);
    });
    setStyle(t, "--i", String(i));
  });
  $("st-ex-stages").classList.add("is-tabs");
  pick("input", false);
}

// ---------------------------------------------------------------- 06 the lambda slider

function buildLambda(fig) {
  const ser = K.series("lambda_example");
  const body = $("st-lambda");
  if (!ser) return false;
  const L = ser.data;
  const slider = h("input", { type: "range", min: "0", max: "100", step: "1", id: "st-lam", "aria-label": "lambda: how much one dollar counts against accuracy" });
  const toSlider = (l) => (l > 1 ? Math.max(0, Math.min(100, Math.round(100 * (1 - Math.log10(l) / 5)))) : 100);
  slider.value = String(toSlider(L.lambda_default));
  const lamOut = h("span", { class: "st-lamv" });
  const pick = h("span", { class: "st-pick" });
  const rows = {};
  const pmax = 1, cmax = Math.max(...TIERS.map((t) => L.c[t])) || 1;
  for (const t of TIERS) {
    const pb = h("span", { class: "st-bar p" }), cb = h("span", { class: "st-bar c" }), sc = h("span", { class: "st-score" });
    setStyle(pb, "--w", (L.p[t] / pmax).toFixed(4));
    setStyle(cb, "--w", (L.c[t] / cmax).toFixed(4));
    rows[t] = { el: h("div", { class: `st-lrow k-${t}` }, h("span", { class: "st-lt" }, t),
      h("span", { class: "st-lcell" }, pb, h("span", { class: "st-lnum" }, `P(correct) ${L.p[t].toFixed(3)}`)),
      h("span", { class: "st-lcell" }, cb, h("span", { class: "st-lnum" }, `cost ${K.formatFact(L.c[t], "usd")}`)), sc), sc };
  }
  const update = () => {
    const lam = lambdaFromSlider(Number(slider.value));
    const win = chooseTier(L.p, L.c, lam);
    lamOut.textContent = `λ = ${lam >= 100 ? Math.round(lam).toLocaleString("en-US") : lam.toFixed(1)} per $`;
    pick.textContent = `${win} model`;
    pick.className = `st-pick k-${win}`;
    for (const t of TIERS) {
      rows[t].el.classList.toggle("win", t === win);
      rows[t].sc.textContent = `score ${(L.p[t] - lam * L.c[t]).toFixed(3)}`;
    }
  };
  slider.addEventListener("input", update);
  const def = h("button", { type: "button", class: "nr-btn nr-small" }, "λ chosen on dev");
  def.addEventListener("click", () => { slider.value = String(toSlider(L.lambda_default)); update(); });
  clear(body).append(
    h("p", { class: "st-lq" }, h("span", { class: "st-mono" }, "question"), ` “${L.question}”`),
    h("div", { class: "st-lhead" }, h("span", {}, "accuracy first"), slider, h("span", {}, "save money")),
    h("div", { class: "st-lstat" }, lamOut, def, h("span", { class: "st-mono" }, "the router picks"), pick),
    h("div", { class: "st-ltable" }, TIERS.map((t) => rows[t].el)),
    h("p", { class: "st-legend" }, "score = P(correct) − λ × cost; the highest score wins. ", srcLine(ser)));
  update();
  return true;
}

// ---------------------------------------------------------------- 07 the learning curve

function buildCurve(fig) {
  const ser = K.series("learning_curve");
  const body = $("st-curve");
  if (!ser || ser.data.length < 2) return false;
  const W = widthOf(body, 420), H = Math.round(Math.max(220, W * 0.55));
  const d = ser.data, v1 = K.fact("r.acc.v1"), or = K.fact("r.acc.oracle");
  const vals = [...d.map((p) => p.accuracy), v1 && v1.value, or && or.value].filter((x) => typeof x === "number");
  const ymin = Math.floor(Math.min(...vals) - 1.5), ymax = Math.ceil(Math.max(...vals) + 1);
  const xmax = Math.max(...d.map((p) => p.n_train));
  const m = { l: 46, r: 12, t: 24, b: 40 };
  const X = (v) => m.l + (v / xmax) * (W - m.l - m.r), Y = (v) => H - m.b - ((v - ymin) / (ymax - ymin)) * (H - m.t - m.b);
  const root = svg(W, H, "st-lc");
  const g = s("g", { class: "st-axes" });
  g.append(s("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b }), s("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b }));
  for (let k = 0; k <= 3; k++) {
    const v = ymin + (k * (ymax - ymin)) / 3;
    g.append(s("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, `${v.toFixed(0)}%`));
  }
  d.forEach((p) => g.append(s("text", { x: X(p.n_train), y: H - m.b + 16, "text-anchor": "middle" }, String(p.n_train))));
  g.append(s("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "ax" }, "training questions"));
  root.append(g);
  for (const [f, cls, label] of [[or, "k-oracle", "oracle"], [v1, "k-verify", "rules (v1)"]]) {
    if (!f) continue;
    root.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(f.value), y2: Y(f.value), class: `st-ref ${cls}` }),
      s("text", { x: W - m.r, y: Y(f.value) - 5, "text-anchor": "end", class: `st-reft ${cls}` }, `${label} ${f.value.toFixed(1)}%`));
  }
  const path = s("path", { d: `M${d.map((p) => `${X(p.n_train).toFixed(1)},${Y(p.accuracy).toFixed(1)}`).join(" L")}`, class: "st-curve" });
  root.append(path);
  drawable(path);
  d.forEach((p, i) => {
    const c = s("circle", { cx: X(p.n_train), cy: Y(p.accuracy), r: 4.5, class: "st-cpt st-appear" });
    setStyle(c, "--i", String(i + 2));
    root.append(c);
  });
  clear(body).append(root, h("p", { class: "st-legend" }, srcLine(ser)));
  return true;
}

// ---------------------------------------------------------------- 09 the architecture, drawing itself

const ARCH = [
  ["ui", "Web console · Streamlit", "the pages you are reading", "stage"],
  ["api", "FastAPI", "limits · access code", "stage"],
  ["router", "Router", "analyze · estimate · plan", "verify"],
  ["exec", "Executor", "DAG inside a LangGraph loop", "stage"],
  ["models", "Models", "text · vision · verify · audio", "strong"],
  ["tools", "Tools", "BM25 search · calculator", "tool"],
  ["traces", "Traces", "one JSON line per request", "stage"],
];

function buildArch(fig) {
  const body = $("st-arch");
  const W = widthOf(body);
  const narrow = W < 620;
  const bw = narrow ? Math.min(300, W - 40) : Math.floor((W - 60) / 4) - 14, bh = 58;
  const pos = {};
  if (narrow) {
    const x = (W - bw) / 2;
    ["ui", "api", "router", "exec"].forEach((id, i) => { pos[id] = [x, 10 + i * 86]; });
    pos.models = [10, 10 + 4 * 86]; pos.tools = [W - 10 - (W - 30) / 2, 10 + 4 * 86];
    pos.traces = [x, 10 + 5 * 86];
  } else {
    ["ui", "api", "router", "exec"].forEach((id, i) => { pos[id] = [10 + i * (bw + 22), 20]; });
    pos.models = [10 + 3 * (bw + 22) - bw - 22, 140]; pos.tools = [10 + 3 * (bw + 22), 140];
    pos.traces = [10 + 1 * (bw + 22), 140];
  }
  const boxW = (id) => (narrow && (id === "models" || id === "tools") ? (W - 30) / 2 : bw);
  const H = narrow ? 10 + 6 * 86 : 220;
  const root = svg(W, H, "st-arch");
  const arrows = narrow
    ? [["ui", "api"], ["api", "router"], ["router", "exec"], ["exec", "models"], ["exec", "tools"], ["models", "traces"], ["tools", "traces"]]
    : [["ui", "api"], ["api", "router"], ["router", "exec"], ["exec", "models"], ["exec", "tools"], ["exec", "traces"]];
  const c = (id, side) => {
    const [x, y] = pos[id], w = boxW(id);
    return { l: [x, y + bh / 2], r: [x + w, y + bh / 2], t: [x + w / 2, y], b: [x + w / 2, y + bh] }[side];
  };
  arrows.forEach(([a, b], i) => {
    let p1, p2;
    if (narrow) { p1 = c(a, "b"); p2 = c(b, "t"); } else if (pos[b][1] > pos[a][1]) { p1 = c(a, "b"); p2 = c(b, "t"); } else { p1 = c(a, "r"); p2 = c(b, "l"); }
    const my = (p1[1] + p2[1]) / 2;
    const d = narrow || pos[b][1] > pos[a][1] ? `M${p1[0]},${p1[1]} C${p1[0]},${my} ${p2[0]},${my} ${p2[0]},${p2[1] - 6}` : `M${p1[0]},${p1[1]} L${p2[0] - 6},${p2[1]}`;
    const path = s("path", { d, class: "st-arrow" });
    setStyle(path, "--i", String(i + 1));
    root.append(path);
    drawable(path);
  });
  ARCH.forEach(([id, title, sub, kind], i) => {
    const [x, y] = pos[id], w = boxW(id);
    const g = s("g", { class: `st-abox k-${kind} st-appear` });
    setStyle(g, "--i", String(i));
    g.append(s("rect", { x, y, width: w, height: bh }), s("text", { x: x + 12, y: y + 24, class: "t" }, title),
      s("text", { x: x + 12, y: y + 44, class: "sub" }, sub.length * 6.3 > w - 20 ? `${sub.slice(0, Math.max(6, Math.floor((w - 24) / 6.3)) - 1)}…` : sub));
    root.append(g);
  });
  clear(body).append(root);
  return true;
}

// ---------------------------------------------------------------- 10 the bill per 1,000 requests

function buildBill(fig) {
  const body = $("st-bill");
  const rows = [["adaptive", "NeuroRoute", "verify"], ["small", "always small", "small"], ["medium", "always medium", "medium"], ["strong", "always strong", "strong"]]
    .map(([k, label, kind]) => ({ k, label, kind, f: K.fact(`f1.per1000.${k}`) })).filter((r) => r.f);
  if (rows.length < 2) return false;
  const max = Math.max(...rows.map((r) => r.f.value)) || 1;
  const bars = [];
  clear(body).append(h("div", { class: "st-bill" }, rows.map((r) => {
    const fill = h("span", { class: `st-meter-fill k-${r.kind}` });
    bars.push([fill, r.f.value / max]);
    return h("div", { class: `st-meter ${r.k === "adaptive" ? "is-us" : ""}` }, h("span", { class: "st-meter-k" }, r.label),
      h("span", { class: "st-meter-bar" }, fill), h("span", { class: "st-meter-v" }, K.statEl(`f1.per1000.${r.k}`, "usd")));
  })));
  STARTERS["st-ex-bill"] = () => bars.forEach(([el, w], i) => later(() => setStyle(el, "--w", w.toFixed(4)), reducedMotion() ? 0 : i * 120));
  return true;
}
