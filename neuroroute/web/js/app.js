// Boot: theme, pages (#live, #race, #proof, #ops, #runs, #how), server health, mock banner, settings dialog.

import { $, show } from "./dom.js";
import { getJSON, setAccessCode, hasAccessCode } from "./api.js";
import * as store from "./store.js";
import * as live from "./live.js";
import * as race from "./race.js";
import * as proof from "./proof.js";
import * as ops from "./ops.js";
import * as runs from "./runs.js";

const PAGES = { live, race, proof, ops, runs, how: null };

export const app = {
  health: null,
  mock: false,
  healthListeners: [],
  onHealth(fn) {
    this.healthListeners.push(fn);
    if (this.health) fn(this.health);
  },
  // The number label for a run's measurements: real or mock.
  get runKind() {
    return this.mock ? "mock" : "real";
  },
  needsCode() {
    return Boolean(this.health && this.health.public_demo && this.health.public_demo.access_code_required)
      && !hasAccessCode();
  },
  askForCode,
};

// ---------------------------------------------------------------- theme (auto -> light -> dark -> auto)

function applyTheme(t) {
  const root = document.documentElement;
  if (t) root.setAttribute("data-theme", t);
  else root.removeAttribute("data-theme");
  const btn = $("theme-btn");
  const name = t || "auto";
  btn.textContent = `Theme: ${name}`;
  btn.setAttribute("aria-label", t ? `Theme: ${t}. Click to change.` : "Theme: follows your computer. Click to change.");
}

function initTheme() {
  applyTheme(store.getTheme());
  $("theme-btn").addEventListener("click", () => {
    const now = store.getTheme();
    const next = now === null ? "light" : now === "light" ? "dark" : null;
    store.setTheme(next);
    applyTheme(next);
  });
}

// ---------------------------------------------------------------- pages

let current = null;

function route(focus) {
  const raw = decodeURIComponent(window.location.hash.replace(/^#/, ""));
  const [first, ...rest] = raw.split("/");
  const name = Object.prototype.hasOwnProperty.call(PAGES, first) ? first : "live";
  const arg = rest.join("/") || null;
  for (const p of Object.keys(PAGES)) {
    show($(`page-${p}`), p === name);
    const link = document.querySelector(`.nav a[data-page="${p}"]`);
    if (p === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (current && current !== name && PAGES[current] && PAGES[current].hide) PAGES[current].hide();
  current = name;
  if (PAGES[name] && PAGES[name].show) PAGES[name].show(arg);
  document.title = `NeuroRoute · ${document.querySelector(`.nav a[data-page="${name}"]`).textContent}`;
  if (focus) {
    const heading = $(`page-${name}`).querySelector("h1");
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: false });
    }
  }
}

// ---------------------------------------------------------------- server health

async function loadHealth() {
  const banner = $("offline-banner");
  let tries = 0;
  for (;;) {
    try {
      const health = await getJSON("/health");
      app.health = health;
      app.mock = Boolean(health.mock);
      show(banner, false);
      applyHealth(health);
      app.healthListeners.forEach((fn) => fn(health));
      return;
    } catch (e) {
      tries += 1;
      banner.textContent = tries === 1
        ? "Connecting to the NeuroRoute server… The free server may be waking up (about a minute)."
        : `Still waiting for the server (try ${tries}). It retries every 5 seconds; nothing else to do.`;
      show(banner, true);
      await new Promise((r) => setTimeout(r, 5000));
    }
  }
}

function applyHealth(health) {
  const chip = $("mode-chip");
  chip.classList.remove("real", "mock");
  if (health.mock) {
    chip.textContent = "MOCK";
    chip.classList.add("mock");
    chip.title = "Mock mode: fake models, no real calls, numbers are not real.";
  } else {
    chip.textContent = health.status === "ok" ? "REAL · free tier" : "REAL · degraded";
    chip.classList.add("real");
    chip.title = health.status === "ok" ? "Real models are configured (free tier: billed $0)."
      : "Some model roles are not set up; some questions may fail with a clear message.";
  }
  show($("mock-banner"), Boolean(health.mock));
  updateSettingsButton();
}

// ---------------------------------------------------------------- settings (access code, kept in memory only)

function settingsWhy() {
  const pd = (app.health && app.health.public_demo) || {};
  if (pd.access_code_required) {
    return "This demo needs an access code to run questions. The live preview, Proof, Ops and How it works pages " +
      "are open to everyone.";
  }
  if (pd.public_api) return "Optional: the team's access code lifts the per-visitor limits.";
  return "This server does not ask for an access code. You can leave this empty.";
}

function updateSettingsButton() {
  $("settings-btn").textContent = hasAccessCode() ? "Settings · code set" : "Settings";
}

function askForCode(reason) {
  const dlg = $("settings");
  $("settings-why").textContent = reason || settingsWhy();
  $("access-code").value = "";
  if (typeof dlg.showModal === "function") dlg.showModal();
  else dlg.setAttribute("open", "");
  $("access-code").focus();
}

function initSettings() {
  const dlg = $("settings");
  $("settings-btn").addEventListener("click", () => askForCode());
  // On submit (synchronous), not on "close" (which fires a moment later): the code is set before any next click.
  $("settings-form").addEventListener("submit", (e) => {
    const input = $("access-code");
    const action = e.submitter ? e.submitter.value : "save";
    if (action === "save" && input.value.trim()) setAccessCode(input.value);
    if (action === "forget") setAccessCode("");
    input.value = "";
    updateSettingsButton();
  });
  dlg.addEventListener("close", () => {
    $("access-code").value = "";
  });
}

// ---------------------------------------------------------------- start

function start() {
  initTheme();
  initSettings();
  for (const mod of Object.values(PAGES)) if (mod && mod.init) mod.init(app);
  window.addEventListener("hashchange", () => route(true));
  route(false);
  loadHealth();
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
else start();
