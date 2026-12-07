// Small DOM helpers. Everything from the server or the user is put in the page as TEXT (textContent), never as
// HTML, so a question or an answer can never inject markup or script.

const SVG_NS = "http://www.w3.org/2000/svg";

function apply(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.setAttribute("class", Array.isArray(v) ? v.filter(Boolean).join(" ") : v);
    else if (k === "text") el.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "style") throw new Error("inline styles are blocked by the CSP: use a class");
    else el.setAttribute(k, v === true ? "" : String(v));
  }
}

function append(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
}

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  apply(el, attrs);
  append(el, kids);
  return el;
}

export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG_NS, tag);
  apply(el, attrs);
  append(el, kids);
  return el;
}

// Like el.append(...), but skips null / undefined / false (the native append would print "null").
export function add(el, ...kids) {
  append(el, kids);
  return el;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function $(id) {
  return document.getElementById(id);
}

export function show(el, on = true) {
  el.hidden = !on;
}

// ---------------------------------------------------------------- numbers

export const fmt = {
  usd(x) {
    if (x === null || x === undefined || Number.isNaN(x)) return "–";
    if (x === 0) return "$0";
    const a = Math.abs(x);
    if (a >= 1) return `$${x.toFixed(2)}`;
    if (a >= 0.01) return `$${x.toFixed(4)}`;
    return `$${x.toFixed(6)}`;
  },
  ms(x) {
    if (x === null || x === undefined || Number.isNaN(x)) return "–";
    if (x < 1) return "<1 ms";
    if (x < 1000) return `${Math.round(x)} ms`;
    return `${(x / 1000).toFixed(x < 10000 ? 2 : 1)} s`;
  },
  pct(x, digits = 1) {
    if (x === null || x === undefined || Number.isNaN(x)) return "–";
    return `${(x * 100).toFixed(digits)}%`;
  },
  int(x) {
    if (x === null || x === undefined) return "–";
    return Number(x).toLocaleString("en-US");
  },
  num(x, digits = 2) {
    if (x === null || x === undefined || Number.isNaN(x)) return "–";
    return Number(x).toFixed(digits);
  },
};

// Every number says what it is: "real" (measured on a real call), "estimated" (a prediction or reference price)
// or "mock" (mock mode: not real at all).
export function tag(kind) {
  const text = { real: "real", estimated: "estimated", mock: "mock" }[kind] || kind;
  return h("span", { class: `tag tag-${kind}`, title: TAG_TITLES[kind] || "" }, text);
}

const TAG_TITLES = {
  real: "measured on a real model call",
  estimated: "an estimate (planner predictions or reference prices), not a measurement",
  mock: "mock mode: fake models, numbers are not real",
};

export function val(text, kind) {
  return h("span", { class: "num" }, text, tag(kind));
}

// Tier / node colours: the same keys as brand.py (c-small, c-medium, c-strong, c-vision, c-tool, c-verify, c-audio).
export const NODE_KIND = {
  llm_small: "small", llm_medium: "medium", llm_strong: "strong", vision: "vision",
  retrieve: "tool", calculator: "tool", verify: "verify", transcribe: "audio",
};

export const NODE_LABEL = {
  llm_small: "small model", llm_medium: "medium model", llm_strong: "strong model", vision: "vision model",
  retrieve: "search handbook", calculator: "calculator", verify: "check answer", transcribe: "speech to text",
};

export const CONDITION_LABEL = {
  always: "",
  if_retrieval_relevant: "if docs found",
  if_retrieval_not_relevant: "if no docs",
  if_tool_succeeded: "if calc ok",
  if_tool_failed: "if calc failed",
};

export const TIER_OF = { llm_small: "small", llm_medium: "medium", llm_strong: "strong" };

export function reducedMotion() {
  return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function debounce(fn, ms) {
  let t = null;
  const d = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  d.cancel = () => clearTimeout(t);
  return d;
}
