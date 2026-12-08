// Boot: the dashboard's top bar (brand, STORY / ROUTE / BENCHMARK / TRACES / OPS, API chip, Day/Night), the pages,
// server health (with the dashboard's "waking up" screen) and the mock bar. Final Prompt 4 redesign.

import { $, h, clear, show, insertHTML, routingLine } from "./dom.js";
import { getJSON, hasAccessCode } from "./api.js";
import * as store from "./store.js";
import * as route from "./route.js";
import * as bench from "./bench.js";
import * as traces from "./traces.js";
import * as ops from "./ops.js";
import * as traffic from "./traffic.js";
import * as story from "../story/story.js";

const PAGES = { story, route, benchmark: bench, traces, ops, traffic };
const TITLES = { story: "Story", route: "Route", benchmark: "Benchmark", traces: "Traces", ops: "Ops", traffic: "Your traffic" };
const WAKE_RETRY_MS = 3000;
const WAKE_MAX_MS = 120000;

export const app = {
  health: null,
  mock: false,
  page: null,
  listeners: [],
  resultMock: false,
  pageMock: {},
  onHealth(fn) {
    this.listeners.push(fn);
    if (this.health) fn(this.health);
  },
  needsCode() {
    return Boolean(this.health && this.health.public_demo && this.health.public_demo.access_code_required) && !hasAccessCode();
  },
  announce(text) {
    const el = $("sr-live");
    el.textContent = "";
    setTimeout(() => { el.textContent = text; }, 30);
  },
  // the mock bar marks mock data ON SCREEN (as the dashboard): on Route, a mock API or a mock result
  setMockBanner(on) {
    this.resultMock = Boolean(on);
    updateMockBar();
  },
  setPageMock(page, on) {
    this.pageMock[page] = Boolean(on);
    updateMockBar();
  },
};

function updateMockBar() {
  const p = app.page;
  const on = p === "route" ? app.mock || app.resultMock : Boolean(app.pageMock[p]);
  show($("mockbar"), on);
}

// ---------------------------------------------------------------- theme (☾ Night / ☀ Day, as the dashboard)

function currentTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

function applyTheme(t) {
  document.documentElement.setAttribute("data-theme", t);
  $("theme-btn").textContent = t === "dark" ? "☀ Day" : "☾ Night";
  $("hero-img").src = `/hero-${t}.svg`;
  document.dispatchEvent(new CustomEvent("nr-theme", { detail: t }));
}

function initTheme() {
  const saved = store.getTheme();
  const os = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  applyTheme(saved || os);
  $("theme-btn").addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    store.setTheme(next);
    applyTheme(next);
  });
}

// ---------------------------------------------------------------- pages (#story/<chapter>, #route, #benchmark, #traces/<id>, #ops)

function go(focus) {
  const raw = decodeURIComponent(window.location.hash.replace(/^#/, ""));
  const [first, ...rest] = raw.split("/");
  const name = Object.prototype.hasOwnProperty.call(PAGES, first) ? first : "route";
  const arg = rest.join("/") || null;
  for (const p of Object.keys(PAGES)) {
    show($(`page-${p}`), p === name);
    const link = document.querySelector(`.nr-nav a[data-page="${p}"]`);
    if (p === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (app.page && app.page !== name && PAGES[app.page].hide) PAGES[app.page].hide();
  app.page = name;
  updateMockBar();
  document.title = name === "route" ? "NeuroRoute" : `NeuroRoute · ${TITLES[name]}`;
  if (PAGES[name].show) PAGES[name].show(arg);
  if (focus) {
    window.scrollTo(0, 0);
    $("main").focus({ preventScroll: true });
  }
}

// ---------------------------------------------------------------- server health + status strip

function setChip(state) {
  const chip = clear($("api-chip"));
  if (state === "online") {
    const mode = app.mock ? "MOCK" : "REAL";
    chip.append(h("span", { class: "nr-dot" }), "API ONLINE", h("span", { class: `tag ${mode.toLowerCase()}` }, mode));
  } else {
    chip.append(h("span", { class: "nr-dot off" }), state === "waking" ? "WAKING UP" : "API OFFLINE");
  }
}

async function refreshStatus() {
  try {
    insertHTML($("status-strip"), (await getJSON("/ui/status")).html);
  } catch {
    /* the strip is informational; the chip already says whether the API answers */
  }
}

async function loadHealth() {
  const t0 = Date.now();
  for (;;) {
    try {
      const health = await getJSON("/health");
      app.health = health;
      app.mock = Boolean(health.mock);
      clear($("offline"));
      show($("input-area"), true);
      setChip("online");
      updateMockBar();
      app.listeners.forEach((fn) => fn(health));
      refreshStatus();
      return;
    } catch {
      const waited = Date.now() - t0;
      const off = clear($("offline"));
      show($("input-area"), false);
      if (waited < WAKE_MAX_MS) {
        setChip("waking");
        off.append(h("div", { class: "nr-fail" },
          h("div", { class: "ft" }, "Waking up the demo server (free hosting sleeps when idle), about a minute…"),
          h("div", { class: "fx" }, "This page checks again every 3 seconds and opens by itself when the server is ready.")),
        routingLine(`Waiting · ${Math.round(waited / 1000)} s`));
        await new Promise((r) => setTimeout(r, WAKE_RETRY_MS));
      } else {
        setChip("offline");
        const again = h("button", { class: "nr-btn", type: "button" }, "Try again");
        off.append(h("div", { class: "nr-fail" },
          h("div", { class: "ft" }, "The demo server didn't wake up this time."),
          h("div", { class: "fx" }, "It has been more than 2 minutes. The free host may still be restarting. Try again in a minute.")),
        again);
        await new Promise((resolve) => again.addEventListener("click", resolve, { once: true }));
        return loadHealth();
      }
    }
  }
}

// keep the status strip and the demo's daily count fresh while the page is open
function pollHealth() {
  setInterval(async () => {
    if (document.visibilityState !== "visible" || !app.health) return;
    try {
      app.health = await getJSON("/health");
      app.mock = Boolean(app.health.mock);
      setChip("online");
      updateMockBar();
      app.listeners.forEach((fn) => fn(app.health));
      refreshStatus();
    } catch {
      setChip("offline");
    }
  }, 30000);
}

// ---------------------------------------------------------------- start

function start() {
  initTheme();
  for (const mod of Object.values(PAGES)) if (mod.init) mod.init(app);
  window.addEventListener("hashchange", () => go(true));
  go(false);
  loadHealth().then(pollHealth);
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
else start();
