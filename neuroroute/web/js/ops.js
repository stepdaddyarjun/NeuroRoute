// OPS page: GET /ops/live every 5 s while the page is open and the tab is visible. Totals since the last restart;
// "No requests yet" when there are none. Never invents a number.

import { $, h, clear, fmt, tag } from "./dom.js";
import { getJSON, errorCard } from "./api.js";

const EVERY_MS = 5000;
let timer = null;
let active = false;

function tile(label, value, kind, note) {
  return h("div", { class: "panel tile" },
    h("div", { class: "label" }, label),
    h("div", { class: "big" }, value),
    kind ? tag(kind) : null,
    note ? h("div", { class: "small muted" }, note) : null);
}

function bars(title, counts) {
  const entries = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map((e) => e[1]));
  return h("div", { class: "panel" },
    h("h2", { class: "label" }, title),
    entries.length ? entries.map(([k, v]) => {
      const fill = h("div", { class: "bar-fill" });
      fill.style.width = `${(v / max) * 100}%`;
      return h("div", { class: "hbar" }, h("span", {}, k.replace(/^llm_/, "").replace(/_/g, " ")), h("div", { class: "bar" }, fill),
        h("span", { class: "num" }, String(v)));
    }) : h("p", { class: "small muted" }, "none yet"));
}

function since(iso, uptime) {
  const d = new Date(iso);
  const when = Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
  const up = uptime < 3600 ? `${Math.round(uptime / 60)} min` : `${(uptime / 3600).toFixed(1)} h`;
  return `since the last restart (${when}, ${up} ago)`;
}

export function render(o) {
  const body = clear($("ops-body"));
  const kind = o.mock ? "mock" : "real";
  body.append(h("p", {}, `This server ${o.mock ? "runs in MOCK mode (no real models)" : "calls real models"} with ` +
    `routing policy “${o.policy}”, ${since(o.since, o.uptime_s || 0)}.`));
  if (!o.requests) {
    body.append(h("p", { class: "panel" }, "No requests yet since the last restart. Run a question on the Live page " +
      "and it will show up here."));
    return;
  }
  const c = o.cost || {};
  body.append(h("div", { class: "tiles" },
    tile("requests", fmt.int(o.requests), null, `${fmt.int(o.cache_hits)} answered from the cache`),
    tile("median time", fmt.ms(o.latency_ms && o.latency_ms.p50), kind, `p95 ${fmt.ms(o.latency_ms && o.latency_ms.p95)}`),
    tile("spent", fmt.usd(c.estimated_spent_usd), o.mock ? "mock" : "estimated",
      `on ${fmt.int(c.requests_priced)} non-cached requests`),
    tile("always-strong would cost", fmt.usd(c.estimated_always_strong_usd), "estimated",
      `difference ${fmt.usd(c.estimated_difference_usd)} (a pre-run estimate, not measured)`)));
  if (c.note) body.append(h("p", { class: "small muted" }, c.note));
  body.append(h("div", { class: "grid2" }, bars("By mode", o.by_mode), bars("By category", o.by_category)),
    h("div", { class: "grid2" }, bars("By answering tier", o.by_tier), providers(o.providers)));
  const last = o.last_decisions || [];
  body.append(h("div", { class: "panel" },
    h("h2", { class: "label" }, `Last ${last.length} decisions`),
    h("div", { class: "tbl-wrap" }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, ...["time", "mode", "category", "tier", "steps", "time taken", "est. $", "stop"]
        .map((t) => h("th", { scope: "col" }, t)))),
      h("tbody", {}, ...last.map((d) => h("tr", {},
        h("td", {}, new Date(d.time).toLocaleTimeString()),
        h("td", {}, d.mode + (d.cached ? " (cache)" : "")),
        h("td", {}, (d.category || "").replace(/_/g, " ")),
        h("td", {}, d.tier || "–"),
        h("td", {}, (d.node_types || []).join(" → ")),
        h("td", { class: "n" }, fmt.ms(d.ms)),
        h("td", { class: "n" }, fmt.usd(d.estimated_cost_usd)),
        h("td", {}, (d.stop_rule || "").replace(/_/g, " ")))))))),
    h("p", { class: "small muted" }, o.privacy || ""));
}

function providers(p) {
  const entries = Object.entries(p || {});
  return h("div", { class: "panel" },
    h("h2", { class: "label" }, "Providers"),
    entries.length ? entries.map(([name, st]) => h("p", { class: "small" }, h("strong", {}, name), ": ",
      Object.entries(st || {}).map(([k, v]) => `${k.replace(/_/g, " ")} ${v === null ? "–" : v}`).join(" · ") || "ok"))
      : h("p", { class: "small muted" }, "No provider used yet (or mock mode)."));
}

async function poll() {
  if (!active) return;
  if (document.visibilityState === "visible") {
    try {
      const o = await getJSON("/ops/live");
      if (!active) return;
      render(o);
      $("ops-updated").textContent = `Updated ${new Date().toLocaleTimeString()}. Next update in 5 s.`;
    } catch (e) {
      if (!active) return;
      clear($("ops-body")).append(errorCard(e, "This page keeps trying every 5 seconds."));
    }
  }
  timer = setTimeout(poll, EVERY_MS);
}

export function init() {}

export function show() {
  if (active) return;
  active = true;
  poll();
}

export function hide() {
  active = false;
  clearTimeout(timer);
}
