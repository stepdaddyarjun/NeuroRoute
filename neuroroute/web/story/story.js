// STORY page (Prompt 4b): a long read in 10 chapters. The words are in index.html (readable without JavaScript);
// this module only fills in the numbers, draws the exhibits and runs the chapter rail.
//
// The number rule: every .stat names a fact in /story/facts.json (built by scripts/build_story_facts.py from the
// real result files). A missing fact HIDES its sentence or tile; nothing is ever filled with a made-up value.

import { $, h, reducedMotion } from "../js/dom.js";
import { getJSON } from "../js/api.js";
import * as ex from "./exhibits.js";
import * as xray from "./xray.js";

const CHAPTERS = ["hero", "problem", "hard", "built", "think", "decides", "proof", "ideas", "engineering", "impact"];
const KIND_TIP = {
  real: "real: measured or graded",
  estimated: "estimated: reference prices or a model estimate",
  mock: "MOCK: simulated models, not real",
};

let app = null;
let facts = null;          // the parsed facts.json, or {error}
let started = false;
let current = "hero";
const counted = new WeakSet();

// ---------------------------------------------------------------- formatting

export function formatFact(v, fmt) {
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  const n = (x, d) => x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  switch (fmt) {
    case "pct": return `${n(v, 1)}%`;
    case "pct0": return `${n(v, 0)}%`;
    case "int": return n(v, 0);
    case "dec1": return n(v, 1);
    case "dec2": return n(v, 2);
    case "pts": return `${v > 0 ? "+" : v < 0 ? "−" : ""}${n(Math.abs(v), 1)}`;
    case "ms": return `${n(v, v < 10 ? 2 : v < 100 ? 1 : 0)} ms`;
    case "usd": {
      const a = Math.abs(v);
      const d = a === 0 ? 0 : a >= 1 ? 2 : a >= 0.01 ? 3 : a >= 0.001 ? 4 : 6;
      return `${v < 0 ? "−" : ""}$${n(a, d)}`;
    }
    default: return String(v);
  }
}

export function fact(key) {
  return facts && facts.facts ? facts.facts[key] || null : null;
}

export function series(key) {
  return facts && facts.series ? facts.series[key] || null : null;
}

// A source marker: a small dot after a number; hover / focus shows the file it came from.
export function sourceMark(source, kind, extra) {
  const tip = `source: ${source} · ${KIND_TIP[kind] || kind}${extra ? ` · ${extra}` : ""}`;
  return h("span", { class: `st-src k-${kind}`, tabindex: "0", role: "note", "aria-label": tip, "data-tip": tip });
}

// Build a stat span from code (the exhibits use this so their numbers follow the same rule).
export function statEl(key, fmt, { scale = 1, derived = null } = {}) {
  const f = fact(key);
  if (!f) return null;
  const el = h("span", { class: "stat", "data-fact": key, "data-source": f.source, "data-fmt": fmt });
  if (scale !== 1) el.setAttribute("data-scale", String(scale));
  fillStat(el, derived);
  return el.parentElement || el;     // the .st-num wrapper (number + source marker)
}

function fillStat(el, derived) {
  const f = fact(el.dataset.fact);
  if (!f) return false;
  const scale = parseFloat(el.dataset.scale || "1");
  const v = typeof f.value === "number" ? f.value * scale : f.value;
  el.dataset.source = f.source;
  el.dataset.kind = f.kind;
  el.dataset.value = typeof v === "number" ? String(v) : "";
  el.textContent = formatFact(v, el.dataset.fmt);
  el.classList.toggle("is-mock", f.kind === "mock");
  el.classList.toggle("is-est", f.kind === "estimated");
  if (!(el.parentElement && el.parentElement.classList.contains("st-num"))) {
    // the number and its source marker never wrap apart
    const wrap = h("span", { class: "st-num" });
    el.before(wrap);
    wrap.append(el, sourceMark(f.source, f.kind, derived || (f.note || null)));
    if (f.kind === "mock") wrap.append(h("span", { class: "st-mocktag" }, "MOCK"));
  }
  return true;
}

function hideUnit(el) {
  const unit = el.closest(".st-unit") || el.closest("li, p, .st-tile, figcaption");
  if (unit) unit.hidden = true;
}

// Count a stat up from 0 when its chapter scrolls into view (ease-out, ~700 ms, staggered).
function countUp(el, delay) {
  if (counted.has(el)) return;
  counted.add(el);
  const to = parseFloat(el.dataset.value);
  if (reducedMotion() || !Number.isFinite(to) || to === 0) return;
  const fmt = el.dataset.fmt;
  const t0 = performance.now() + delay, D = 700;
  el.textContent = formatFact(0, fmt);
  const tick = (now) => {
    const k = Math.max(0, Math.min(1, (now - t0) / D)), e = 1 - Math.pow(1 - k, 3);
    el.textContent = formatFact(k >= 1 ? to : to * e, fmt);
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- the page

function fillAll(root) {
  root.querySelectorAll(".stat[data-fact]").forEach((el) => {
    if (!fillStat(el)) hideUnit(el);
  });
}

function watch(root) {
  const reduce = reducedMotion();
  const onIn = (el) => {
    el.classList.add("is-in");
    const stats = el.matches(".st-ch") ? el.querySelectorAll(".stat") : [];
    stats.forEach((s, i) => countUp(s, Math.min(i * 60, 420)));
    const fig = el.matches("figure.st-ex") ? el : null;
    if (fig) ex.start(fig.id);
  };
  if (reduce || !("IntersectionObserver" in window)) {
    root.querySelectorAll(".st-reveal, .st-ch, figure.st-ex").forEach(onIn);
    return;
  }
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      onIn(e.target);
      io.unobserve(e.target);
    }
  }, { rootMargin: "0px 0px -12% 0px", threshold: 0.12 });
  root.querySelectorAll(".st-reveal, .st-ch, figure.st-ex").forEach((el) => io.observe(el));

  // the rail: which chapter is in the middle of the screen
  const spy = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) setCurrent(e.target.dataset.ch);
  }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });
  root.querySelectorAll(".st-ch").forEach((el) => spy.observe(el));
}

function setCurrent(ch) {
  if (!ch || ch === current) return;
  current = ch;
  document.querySelectorAll(".st-rail a[data-ch]").forEach((a) => {
    if (a.dataset.ch === ch) a.setAttribute("aria-current", "step");
    else a.removeAttribute("aria-current");
  });
  if (app && app.page === "story") {
    const want = `#story/${ch}`;
    if (window.location.hash !== want && history.replaceState) history.replaceState(null, "", want);
  }
  xray.visible(ch === "think");
}

function onScroll() {
  const art = document.querySelector(".st-article");
  const bar = $("st-progress");
  if (!art || !bar || (app && app.page !== "story")) return;
  const r = art.getBoundingClientRect();
  const total = Math.max(1, r.height - window.innerHeight);
  const k = Math.max(0, Math.min(1, -r.top / total));
  bar.style.transform = `scaleY(${k.toFixed(4)})`;
}

function scrollToChapter(ch, smooth) {
  const el = $(`story-${ch}`);
  if (!el) return;
  el.scrollIntoView({ behavior: smooth && !reducedMotion() ? "smooth" : "auto", block: "start" });
}

function wireRail() {
  document.querySelectorAll(".st-rail a[data-ch]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      const ch = a.dataset.ch;
      scrollToChapter(ch, true);
      if (history.replaceState) history.replaceState(null, "", `#story/${ch}`);
    });
  });
  let ticking = false;
  window.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => { ticking = false; onScroll(); });
  }, { passive: true });
}

async function load() {
  const page = $("page-story");
  page.classList.add("st-js");
  try {
    facts = await getJSON("/story/facts.json");
  } catch {
    facts = { error: true, facts: {}, series: {} };
    const first = page.querySelector(".st-hero .st-lede");
    if (first) first.after(h("p", { class: "st-p st-warn" },
      "The numbers file could not be loaded, so the numbers are hidden. The text below is complete."));
  }
  fillAll(page);
  ex.init({ fact, series, statEl, sourceMark, formatFact, app });
  xray.init({ app, series });
  watch(page);
  onScroll();
}

// ---------------------------------------------------------------- page hooks (app.js)

export function init(theApp) {
  app = theApp;
  wireRail();
  document.addEventListener("nr-theme", () => ex.retheme());
}

export async function show(arg) {
  if (!started) {
    started = true;
    await load();
  }
  const ch = CHAPTERS.includes(arg) ? arg : null;
  // app.js scrolls to the top after show(); jump to the chapter on the next frame
  if (ch) requestAnimationFrame(() => requestAnimationFrame(() => scrollToChapter(ch, false)));
  xray.visible(current === "think");
  onScroll();
}

export function hide() {
  xray.visible(false);
  ex.pause();
}
