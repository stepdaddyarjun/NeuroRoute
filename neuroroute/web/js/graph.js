// The pathway as a layered SVG graph (top to bottom). Nodes are keyed by id: a node that stays slides to its new
// place, a new node fades in, a removed node fades out (200 ms; instant with prefers-reduced-motion).
// Colours: the node's tier / tool kind (brand.css). States during a run: pending, running, ok, warn, fail, skipped.

import { s, clear, NODE_KIND, NODE_LABEL, CONDITION_LABEL, reducedMotion } from "./dom.js";

const NW = 176, NH = 64, GX = 18, GY = 44, PAD = 10;
const STATES = ["plan", "pending", "running", "ok", "warn", "fail", "skipped"];

export function layersOf(nodes) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const depth = new Map();
  const visit = (id, seen = new Set()) => {
    if (depth.has(id)) return depth.get(id);
    if (seen.has(id)) return 0;                       // never happens (the planner refuses cycles); stay safe
    seen.add(id);
    const deps = (byId.get(id).depends_on || []).filter((d) => byId.has(d));
    const d = deps.length ? 1 + Math.max(...deps.map((x) => visit(x, seen))) : 0;
    depth.set(id, d);
    return d;
  };
  nodes.forEach((n) => visit(n.id));
  const layers = [];
  nodes.forEach((n) => {
    const d = depth.get(n.id);
    (layers[d] = layers[d] || []).push(n.id);
  });
  return layers.filter(Boolean);
}

export function describePlan(nodes) {
  if (!nodes || !nodes.length) return "No plan yet.";
  const byId = new Map(nodes.map((n) => [n.id, n]));
  return "Plan: " + layersOf(nodes).map((layer) => layer.map((id) => {
    const n = byId.get(id);
    const c = CONDITION_LABEL[n.condition] || "";
    return (NODE_LABEL[n.type] || n.type) + (c ? ` (${c})` : "");
  }).join(" or ")).join(", then ") + ".";
}

function short(text, max = 25) {
  return text.length > max ? text.slice(0, max - 1) + "…" : text;
}

export class Graph {
  constructor(container) {
    this.container = container;
    this.svg = s("svg", { viewBox: "0 0 200 60", focusable: "false" });
    this.edgeLayer = s("g", { class: "edges" });
    this.nodeLayer = s("g", { class: "nodes" });
    this.svg.append(this.edgeLayer, this.nodeLayer);
    clear(container).append(this.svg);
    this.items = new Map();        // id -> {g, type, t2, title, base}
    this.nodes = [];
  }

  clearAll() {
    this.render([], null);
  }

  render(nodes, answerNode) {
    nodes = nodes || [];
    this.nodes = nodes;
    const layers = layersOf(nodes);
    const widest = Math.max(1, ...layers.map((l) => l.length));
    const W = widest * NW + (widest - 1) * GX + 2 * PAD;
    const H = Math.max(1, layers.length) * NH + Math.max(0, layers.length - 1) * GY + 2 * PAD;
    this.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    this.svg.setAttribute("width", String(W));
    this.svg.setAttribute("height", String(H));
    this.container.setAttribute("aria-label", describePlan(nodes));

    const pos = new Map();
    layers.forEach((layer, i) => {
      const lw = layer.length * NW + (layer.length - 1) * GX;
      const x0 = (W - lw) / 2;
      layer.forEach((id, j) => pos.set(id, { x: x0 + j * (NW + GX), y: PAD + i * (NH + GY) }));
    });

    // nodes: keep, move, add, remove
    const keep = new Set();
    for (const n of nodes) {
      const p = pos.get(n.id);
      let it = this.items.get(n.id);
      if (it && it.type !== n.type) {
        this._leave(it);
        this.items.delete(n.id);
        it = null;
      }
      if (!it) {
        it = this._create(n);
        this.items.set(n.id, it);
        it.g.style.transform = `translate(${p.x}px, ${p.y}px)`;
        this.nodeLayer.append(it.g);
        if (reducedMotion()) it.g.classList.remove("enter");
        else requestAnimationFrame(() => requestAnimationFrame(() => it.g.classList.remove("enter")));
      } else {
        it.g.style.transform = `translate(${p.x}px, ${p.y}px)`;
        this._setBase(it, n);
      }
      it.g.classList.toggle("answer", n.id === answerNode);
      keep.add(n.id);
    }
    for (const [id, it] of [...this.items]) {
      if (!keep.has(id)) {
        this._leave(it);
        this.items.delete(id);
      }
    }

    // edges: redrawn every time (they fade in)
    clear(this.edgeLayer);
    const byId = new Map(nodes.map((n) => [n.id, n]));
    for (const n of nodes) {
      for (const dep of n.depends_on || []) {
        const a = pos.get(dep), b = pos.get(n.id);
        if (!a || !b || !byId.has(dep)) continue;
        const x1 = a.x + NW / 2, y1 = a.y + NH, x2 = b.x + NW / 2, y2 = b.y;
        const my = (y1 + y2) / 2;
        const cond = n.condition && n.condition !== "always";
        this.edgeLayer.append(s("path", { class: cond ? "gedge cond" : "gedge",
          d: `M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}` }));
        if (cond) {
          this.edgeLayer.append(s("text", { class: "gedge-label", x: x2, y: y2 - 5, "text-anchor": "middle" },
            CONDITION_LABEL[n.condition] || n.condition));
        }
      }
    }
  }

  _create(n) {
    const kind = NODE_KIND[n.type] || "tool";
    const g = s("g", { class: `gnode enter k-${kind} s-plan`, "data-id": n.id });
    const title = s("title", {});
    const t2 = s("text", { class: "t2", x: 10, y: 37 });
    const t3 = s("text", { class: "t2", x: 10, y: 54 });
    g.append(title,
      s("rect", { class: "box", x: 0, y: 0, width: NW, height: NH }),
      s("rect", { class: "ring", x: -4, y: -4, width: NW + 8, height: NH + 8 }),
      s("text", { class: "t1", x: 10, y: 19 }, NODE_LABEL[n.type] || n.type),
      t2, t3);
    const it = { g, type: n.type, t2, t3, title, base: "" };
    this._setBase(it, n);
    return it;
  }

  _setBase(it, n) {
    const cond = CONDITION_LABEL[n.condition] || "";
    it.base = `${NODE_LABEL[n.type] || n.type} (${n.type}, ${n.id})` + (cond ? `: runs ${cond}` : ": always runs");
    it.title.textContent = it.base;
    if (it.g.classList.contains("s-plan")) {
      it.t2.textContent = n.id + (cond ? ` · ${cond}` : "");
      it.t3.textContent = "";
    }
  }

  _leave(it) {
    if (reducedMotion()) {
      it.g.remove();
      return;
    }
    it.g.classList.add("leave");
    setTimeout(() => it.g.remove(), 220);
  }

  // lines = {line2, line3, detail}: the two small text lines (cut to fit) and the full text for the hover title.
  // A line that is not given keeps what it shows.
  setState(id, state, lines = {}) {
    const it = this.items.get(id);
    if (!it) return;
    STATES.forEach((st) => it.g.classList.remove(`s-${st}`));
    it.g.classList.add(`s-${state}`);
    if (lines.line2 !== undefined) it.t2.textContent = short(lines.line2 || "");
    if (lines.line3 !== undefined) it.t3.textContent = short(lines.line3 || "");
    const extra = lines.detail || [lines.line2, lines.line3].filter(Boolean).join(" · ");
    it.title.textContent = it.base + (extra ? `\n${extra}` : "");
  }

  setAll(state) {
    for (const id of this.items.keys()) this.setState(id, state);
  }

  kinds() {
    return [...new Set(this.nodes.map((n) => NODE_KIND[n.type] || "tool"))];
  }
}
