// PATHWAY player: dashboard/assets/flow.js ported to a module that can run several times on one page.
// The markup (graph, legend, terminal, inspector) and all the data come from the server (dashboard/web_render.py,
// the same Python as the dashboard); this only plays it back, exactly like flow.js does in the dashboard.
//
// Modes:
//   "replay"  the dashboard's behaviour: waits until the block is on screen, replays the run, then particles flow
//   "final"   shows the finished run at once (the visitor just watched it live); REPLAY plays it again
//   "live"    a run in progress: steps light up as the server reports them (setLive)
//   "preview" the plan for what is typed: every planned step shown, nothing ran yet

import { reducedMotion } from "./dom.js";

const NS = "http://www.w3.org/2000/svg";
let uidCounter = 0;

// The graph's ids (arrow marker, particles) must be unique on the page: several pathways can exist at once.
function uniqueIds(svg) {
  const n = ++uidCounter;
  const marker = svg.querySelector("marker");
  if (marker) {
    const id = `arr-${n}`;
    marker.id = id;
    svg.querySelectorAll("[marker-end]").forEach((p) => p.setAttribute("marker-end", `url(#${id})`));
  }
  svg.querySelectorAll("pattern").forEach((p) => p.remove());   // the page's one #hatch pattern is used instead
  svg.id = `graph-${n}`;
}

export class Pathway {
  constructor(root, data, { mode = "replay", inspect = null } = {}) {
    this.root = root;
    this.D = data || { steps: [], termination: "", total: 0, inspect: {}, flow: [] };
    if (inspect) this.D.inspect = inspect;
    this.mode = mode;
    this.reduce = reducedMotion();
    this.svg = root.querySelector("svg");
    uniqueIds(this.svg);
    this.dots = this.svg.querySelector("g[id^='dots']") || this.svg.appendChild(document.createElementNS(NS, "g"));
    this.term = root.querySelector(".term-body");
    this.stateEl = root.querySelector(".state");
    this.insp = root.querySelector(".insp");
    this.lines = Array.from(this.term.children);
    this.timers = [];
    this.typing = Promise.resolve();
    this.runId = 0;
    this.flush = false;
    this.pinned = null;
    this.ambient = null;
    this.observer = null;
    this.bindHover();
    const replay = root.querySelector(".replay");
    if (replay) replay.addEventListener("click", () => { this.pinned = null; this.run(); });
    if (mode === "replay") this.startWhenVisible();
    else if (mode === "final") this.showFinal();
    else if (mode === "preview") this.showPreview();
    else if (mode === "live") this.reset(true);
  }

  sel(k) {
    return this.svg.querySelector(`[data-key="${CSS.escape(k)}"]`);
  }

  later(fn, ms) {
    this.timers.push(setTimeout(fn, ms));
  }

  static laneOf(el) {
    const m = (el.getAttribute("class") || "").match(/lane(\w)/);
    return m ? m[1] : "x";
  }

  destroy() {
    this.timers.forEach(clearTimeout);
    this.runId++;
    this.stopAmbient();
    if (this.observer) this.observer.disconnect();
  }

  // ------------------------------------------------------------------ state
  reset(quiet = false) {
    this.timers.forEach(clearTimeout);
    this.timers = [];
    this.runId++;
    this.flush = false;
    this.stopAmbient();
    this.typing = Promise.resolve();
    this.lines.forEach((ln) => {
      ln.classList.add("pending");
      ln.classList.remove("typing", "hl");
      const m = ln.querySelector(".m"), r = ln.querySelector(".r");
      if (m) m.textContent = "";
      if (r) r.textContent = "";
    });
    this.term.scrollTop = 0;
    this.dots.replaceChildren();
    this.svg.querySelectorAll(".node").forEach((g) => {
      ["st-executed", "st-skipped", "st-failed", "st-warn", "st-pending", "fire", "hl", "running"].forEach((c) => g.classList.remove(c));
      g.classList.add("ghost");
      g.classList.toggle("hidden", Pathway.laneOf(g) !== "x");
    });
    this.svg.querySelectorAll(".edge").forEach((p) => {
      ["st-executed", "st-skipped", "st-failed", "st-pending", "hot"].forEach((c) => p.classList.remove(c));
      p.classList.toggle("hidden", Pathway.laneOf(p) !== "x");
    });
    this.svg.querySelectorAll(".lanebox").forEach((b) => b.classList.add("hidden"));
    this.setNode("s:input", true);
    this.inspect("s:input", false);
    if (!quiet) this.stateEl.textContent = "REPLAYING";
  }

  showLane(i) {
    this.svg.querySelectorAll(".lane" + i).forEach((el) => el.classList.remove("hidden"));
  }

  setNode(key, quiet, status) {
    const g = this.sel(key);
    if (!g) return;
    g.classList.remove("ghost", "hidden", "running");
    g.classList.add("st-" + (status || g.dataset.final));
    if (!quiet && !this.reduce) {
      g.classList.remove("fire");
      void g.getBBox();
      g.classList.add("fire");
    }
  }

  setEdge(key) {
    const p = this.sel(key);
    if (!p) return;
    p.classList.remove("hidden", "hot");
    p.classList.add("st-" + p.dataset.final);
  }

  particle(key, ms, keepState) {
    const p = this.sel(key);
    if (!p || !p.getTotalLength) return;
    const len = p.getTotalLength();
    const esc = p.classList.contains("k-escalation");
    const halo = document.createElementNS(NS, "circle"), dot = document.createElementNS(NS, "circle");
    halo.setAttribute("r", "9");
    halo.setAttribute("class", "halo" + (esc ? " esc" : ""));
    dot.setAttribute("r", "4");
    dot.setAttribute("class", "dot" + (esc ? " esc" : ""));
    this.dots.appendChild(halo);
    this.dots.appendChild(dot);
    if (!keepState) p.classList.add("hot");
    const t0 = performance.now(), me = this.runId;
    const step = (now) => {
      if (me !== this.runId) { halo.remove(); dot.remove(); return; }
      const k = Math.min(1, (now - t0) / ms), e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const pt = p.getPointAtLength(len * e);
      dot.setAttribute("cx", pt.x); dot.setAttribute("cy", pt.y);
      halo.setAttribute("cx", pt.x); halo.setAttribute("cy", pt.y);
      if (k < 1) requestAnimationFrame(step);
      else { halo.remove(); dot.remove(); if (!keepState) this.setEdge(key); }
    };
    requestAnimationFrame(step);
  }

  // ------------------------------------------------------------------ terminal + inspector
  printLine(i, l, instant, budgetMs) {
    const me = this.runId;
    this.typing = this.typing.then(() => new Promise((done) => {
      if (me !== this.runId) return done();
      const div = this.lines[i];
      if (!div) return done();
      div.classList.remove("pending");
      const m = div.querySelector(".m"), r = div.querySelector(".r");
      if (instant || this.flush) { m.textContent = l.text; r.textContent = l.right; this.term.scrollTop = this.term.scrollHeight; return done(); }
      div.classList.add("typing");
      const cap = Math.min(250, budgetMs || 250);
      const per = Math.min(12, cap / Math.max(1, l.text.length));
      const t0 = performance.now();
      const tick = () => {
        if (me !== this.runId) return done();
        const n = this.flush ? l.text.length : Math.min(l.text.length, Math.floor((performance.now() - t0) / per) + 1);
        m.textContent = l.text.slice(0, n);
        this.term.scrollTop = this.term.scrollHeight;
        if (n < l.text.length) setTimeout(tick, 16);
        else { div.classList.remove("typing"); r.textContent = l.right; done(); }
      };
      tick();
    }));
  }

  inspect(key, flash) {
    const d = (this.D.inspect || {})[key];
    if (!d) return;
    this.root.querySelector(".insp-title").textContent = d.title;
    this.root.querySelector(".insp-sw").className = "sw insp-sw sw-" + (d.tier === "verify" ? "verify" : d.tier);
    const dl = this.root.querySelector(".insp-rows");
    dl.replaceChildren();
    d.rows.forEach(([k, v]) => {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = k;
      dd.textContent = v;
      dl.append(dt, dd);
    });
    this.root.querySelector(".insp-note").textContent = d.note || "";
    if (flash && !this.reduce) {
      this.insp.classList.remove("flash");
      void this.insp.offsetWidth;
      this.insp.classList.add("flash");
    }
  }

  highlight(key, on) {
    this.svg.querySelectorAll(".node.hl").forEach((g) => g.classList.remove("hl"));
    this.lines.forEach((ln) => ln.classList.remove("hl"));
    if (!on || !key) return;
    const g = this.sel(key);
    if (g) g.classList.add("hl");
    this.lines.forEach((ln) => { if (ln.dataset.node === key) ln.classList.add("hl"); });
  }

  bindHover() {
    this.svg.querySelectorAll(".node").forEach((g) => {
      const k = g.dataset.key;
      g.setAttribute("tabindex", "0");
      g.addEventListener("mouseenter", () => { this.highlight(k, true); this.inspect(k, false); });
      g.addEventListener("focus", () => { this.highlight(k, true); this.inspect(k, false); });
      g.addEventListener("mouseleave", () => { this.highlight(this.pinned, !!this.pinned); if (this.pinned) this.inspect(this.pinned, false); });
      const pin = () => { this.pinned = this.pinned === k ? null : k; this.highlight(this.pinned, !!this.pinned); this.inspect(k, true); };
      g.addEventListener("click", pin);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pin(); } });
    });
    this.bindLines();
  }

  bindLines() {
    this.lines.forEach((ln) => {
      const k = ln.dataset.node;
      if (!k) return;
      ln.addEventListener("mouseenter", () => { this.highlight(k, true); this.inspect(k, false); });
      ln.addEventListener("mouseleave", () => this.highlight(this.pinned, !!this.pinned));
    });
  }

  // ------------------------------------------------------------------ replay (as flow.js)
  apply(s, i, instant) {
    if (s.stage === "escalate" && !s.node) this.showLane(1);
    const travelMs = Math.max(160, s.dur * 0.6);
    const flowing = [];
    (s.edges || []).forEach((k) => {
      const p = this.sel(k);
      if (!p) return;
      if (instant || p.dataset.final !== "executed") this.setEdge(k);
      else { p.classList.remove("hidden"); flowing.push(k); }
    });
    flowing.forEach((k) => this.particle(k, travelMs, false));
    if (s.node) {
      const go = () => {
        this.setNode(s.node, instant);
        if (s.stage === "plan") this.showLane(0);
        if (!this.pinned) this.inspect(s.node, !instant);
      };
      if (instant) go(); else this.later(go, flowing.length ? travelMs : Math.min(120, s.dur * 0.3));
    }
    if (s.line) this.printLine(i, s.line, instant, s.dur * 0.7);
  }

  finish() {
    this.flush = true;
    this.D.steps.forEach((s, i) => {
      if (!s.line || !this.lines[i]) return;
      const div = this.lines[i];
      div.classList.remove("pending", "typing");
      div.querySelector(".m").textContent = s.line.text;
      div.querySelector(".r").textContent = s.line.right;
    });
    this.term.scrollTop = this.term.scrollHeight;
    this.stateEl.textContent = "DONE · " + String(this.D.termination || "").toUpperCase();
    if (!this.pinned) this.inspect("s:output", false);
    if (!this.reduce) this.startAmbient();
  }

  startAmbient() {
    this.stopAmbient();
    const flow = this.D.flow || [];
    if (!flow.length) return;
    const me = this.runId, gap = 150, ms = 620;
    const cycle = () => {
      if (me !== this.runId || !this.root.isConnected) return;
      if (this.onScreen()) flow.forEach((k, j) => setTimeout(() => { if (me === this.runId) this.particle(k, ms, true); }, j * gap));
      this.ambient = setTimeout(cycle, flow.length * gap + ms + 1400);
    };
    this.ambient = setTimeout(cycle, 900);
  }

  stopAmbient() {
    if (this.ambient) clearTimeout(this.ambient);
    this.ambient = null;
  }

  onScreen() {
    if (document.hidden) return false;
    const r = this.root.getBoundingClientRect();
    return r.bottom > 80 && r.top + 120 < window.innerHeight * 0.95 && r.width > 0;
  }

  run() {
    this.reset();
    if (this.reduce) {
      this.showLane(0);
      if (this.D.steps.some((s) => s.stage === "escalate")) this.showLane(1);
      this.D.steps.forEach((s, i) => this.apply(s, i, true));
      this.finish();
      return;
    }
    this.D.steps.forEach((s, i) => this.later(() => this.apply(s, i, false), s.t + 250));
    this.later(() => this.finish(), this.D.total + 450);
  }

  showFinal() {
    this.reset(true);
    this.showLane(0);
    if (this.D.steps.some((s) => s.stage === "escalate")) this.showLane(1);
    this.D.steps.forEach((s, i) => this.apply(s, i, true));
    this.finish();
  }

  startWhenVisible() {
    if (this.reduce) { this.run(); return; }
    this.reset(true);
    this.stateEl.textContent = "WAITING FOR YOU TO SCROLL HERE";
    this.observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        this.observer.disconnect();
        this.observer = null;
        this.run();
      }
    }, { threshold: 0.25 });
    this.observer.observe(this.root);
  }

  // ------------------------------------------------------------------ preview + live
  showPreview() {
    this.svg.querySelectorAll(".lanebox").forEach((b) => b.classList.remove("hidden"));
    this.svg.querySelectorAll(".node").forEach((g) => {
      const k = g.dataset.key;
      const reached = k === "s:input" || k === "s:analyze" || k === "s:plan";
      g.classList.toggle("ghost", !reached);
      if (reached) g.classList.add("st-executed");
    });
    this.svg.querySelectorAll(".edge").forEach((p) => p.classList.remove("hidden"));
    this.lines.forEach((ln) => ln.classList.remove("pending"));
    this.inspect("s:plan", false);
  }

  // live: {reached: Set of stage keys, running: Set of node keys, lane1: bool, statuses from data-final}
  setLive({ reached, running, lane1 }) {
    this.showLane(0);
    if (lane1) this.showLane(1);
    this.svg.querySelectorAll(".node").forEach((g) => {
      const k = g.dataset.key;
      const fin = g.dataset.final;
      const isStage = g.classList.contains("stage");
      const done = isStage ? reached.has(k) : fin !== "pending";
      const was = g.dataset.shown;
      ["st-executed", "st-skipped", "st-failed", "st-warn"].forEach((c) => g.classList.remove(c));
      g.classList.toggle("ghost", !done);
      g.classList.toggle("running", !done && running.has(k));
      if (done) {
        g.classList.add("st-" + fin);
        if (was !== "1" && !this.reduce) { g.classList.remove("fire"); void g.getBBox(); g.classList.add("fire"); }
        g.dataset.shown = "1";
      }
    });
    const nodeDone = (k) => {
      const g = this.sel(k);
      if (!g) return false;
      return g.classList.contains("stage") ? reached.has(k) : g.dataset.final !== "pending";
    };
    this.svg.querySelectorAll(".edge").forEach((p) => {
      const [src, dst] = p.dataset.key.split(">");
      ["st-executed", "st-skipped", "st-failed"].forEach((c) => p.classList.remove(c));
      if (nodeDone(src) && nodeDone(dst)) p.classList.add("st-" + p.dataset.final);
    });
  }

  // live terminal: lines built by the page from the run's events
  setLines(lines) {
    const frag = lines.map((l) => {
      const div = document.createElement("div");
      div.className = `ln ${l.cls || ""}${l.typing ? " typing" : ""}`;
      if (l.node) div.dataset.node = l.node;
      for (const [cls, text] of [["g", l.g], ["n", l.name], ["m", l.text], ["r", l.right || ""]]) {
        const span = document.createElement("span");
        span.className = cls;
        span.textContent = text;
        div.append(span);
      }
      return div;
    });
    this.term.replaceChildren(...frag);
    this.lines = frag;
    this.bindLines();
    this.term.scrollTop = this.term.scrollHeight;
  }
}
