// OPS page, in the dashboard's design: GET /ops/live every 5 s while the page is open and the tab is visible.
// Totals since the last restart; "No requests yet" when there are none. Never invents a number.

import { $, h, clear, fmt, tag, section, failCard, routingLine } from "./dom.js";
import { getJSON } from "./api.js";

const EVERY_MS = 5000;
let timer = null;
let active = false;

function metric(cap, value, sub, kind) {
  const small = String(value).length > 8 ? " small" : "";
  return h("div", { class: "nr-metric" }, h("span", { class: "cap" }, cap, kind ? tag(kind) : null),
    h("span", { class: `val${small}` }, value), h("span", { class: "sub" }, sub || " "));
}

function bars(title, counts, tone) {
  const entries = Object.entries(counts || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map((e) => e[1]));
  const total = entries.reduce((a, e) => a + e[1], 0);
  return h("div", { class: "nr-chartcard" },
    h("h3", { class: "nr-h3" }, "By ", h("em", {}, title)),
    entries.length ? entries.map(([k, v]) => {
      const fill = h("i");
      fill.style.width = `${(v / max) * 100}%`;
      fill.style.background = `var(--${tone(k)})`;
      return h("div", { class: "nr-sig" }, h("span", { class: "nm" }, k.replace(/^llm_/, "").replace(/_/g, " ").toUpperCase()),
        h("div", { class: "track" }, fill), h("span", { class: "v" }, String(v), h("small", {}, ` · ${fmt.pct(v / total, 0)}`)));
    }) : h("p", { class: "nr-hint" }, "None yet."));
}

const TIER_TONE = { small: "c-small", medium: "c-medium", strong: "c-strong", vision: "c-vision", audio: "c-audio" };
const MODE_TONE = { adaptive: "m-adaptive", baseline_strong: "m-baseline_strong", baseline_medium: "m-baseline_medium",
  baseline_small: "m-baseline_small" };

function since(iso, uptime) {
  const d = new Date(iso);
  const when = Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
  const up = uptime < 3600 ? `${Math.round(uptime / 60)} min` : `${(uptime / 3600).toFixed(1)} h`;
  return `since the last restart (${when}, ${up} ago)`;
}

function providers(p) {
  const entries = Object.entries(p || {});
  return h("div", { class: "nr-chartcard" },
    h("h3", { class: "nr-h3" }, "The ", h("em", {}, "providers")),
    entries.length ? entries.map(([name, s]) => h("div", { class: "nr-sig" }, h("span", { class: "nm" }, name.toUpperCase()),
      h("span", { class: "dt" }, Object.entries(s || {}).map(([k, v]) => `${k.replace(/_/g, " ")} ${v === null ? "none" : v}`).join(" · ") || "OK")))
      : h("p", { class: "nr-hint" }, "No provider used yet (or mock mode)."));
}

export function render(o) {
  const body = clear($("ops-body"));
  const kind = o.mock ? "mock" : "real";
  body.append(section(1, "Ops", { lead: "What this server ", emph: "has done", tail: ", live" }, true),
    h("p", { class: "nr-body" }, `This server ${o.mock ? "runs in MOCK mode (no real models)" : "calls real models"} with ` +
      `routing policy “${o.policy}”, ${since(o.since, o.uptime_s || 0)}.`));
  if (!o.requests) {
    body.append(h("p", { class: "nr-body" }, "No requests yet since the last restart. Route a question on the Route page " +
      "and it shows up here."), h("p", { class: "nr-caption", id: "ops-updated" }));
    return;
  }
  const c = o.cost || {};
  body.append(h("div", { class: "nr-metrics" },
    metric("REQUESTS", fmt.int(o.requests), `${fmt.int(o.cache_hits)} from the cache`),
    metric("MEDIAN TIME", fmt.ms(o.latency_ms && o.latency_ms.p50), `p95 ${fmt.ms(o.latency_ms && o.latency_ms.p95)}`, kind),
    metric("SPENT", fmt.usd(c.estimated_spent_usd), `on ${fmt.int(c.requests_priced)} non-cached requests`, o.mock ? "mock" : "estimated"),
    metric("ALWAYS-STRONG", fmt.usd(c.estimated_always_strong_usd), "pre-run estimate", "estimated"),
    metric("DIFFERENCE", fmt.usd(c.estimated_difference_usd), c.estimated_difference_usd < 0 ? "NeuroRoute cost more" : "NeuroRoute saved", "estimated")));
  if (c.note) body.append(h("p", { class: "nr-caption" }, c.note));
  body.append(section(2, "Mix", { lead: "Where the requests ", emph: "went", tail: "" }),
    h("div", { class: "nr-chartgrid" },
      bars("mode", o.by_mode, (k) => MODE_TONE[k] || "accent"),
      bars("category", o.by_category, () => "accent"),
      bars("answering tier", o.by_tier, (k) => TIER_TONE[k.replace(/^llm_/, "")] || "c-tool"),
      providers(o.providers)));
  const last = o.last_decisions || [];
  body.append(section(3, "Decisions", { lead: `The last ${last.length} `, emph: "routing decisions", tail: "" }),
    h("div", { class: "nr-tablewrap" }, h("table", { class: "nr-table" },
      h("thead", {}, h("tr", {}, ...["time", "mode", "category", "tier", "steps", "time taken", "est. $", "stop"]
        .map((t, i) => h("th", { scope: "col", class: i === 5 || i === 6 ? "num" : null }, t)))),
      h("tbody", {}, ...last.map((d) => h("tr", {},
        h("td", {}, new Date(d.time).toLocaleTimeString()),
        h("td", {}, (d.mode || "").replace(/_/g, " "), d.cached ? h("span", { class: "tag" }, "CACHED") : null),
        h("td", {}, (d.category || "").replace(/_/g, " ")),
        h("td", {}, d.tier || "none"),
        h("td", { class: "wrap" }, (d.node_types || []).map((t) => t.replace(/^llm_/, "")).join(" → ")),
        h("td", { class: "num" }, fmt.ms(d.ms)),
        h("td", { class: "num" }, fmt.usd(d.estimated_cost_usd)),
        h("td", {}, (d.stop_rule || "").replace(/_/g, " "))))))),
    h("p", { class: "nr-caption" }, o.privacy || ""),
    h("p", { class: "nr-caption", id: "ops-updated" }));
}

async function poll() {
  if (!active) return;
  if (document.visibilityState === "visible") {
    try {
      const o = await getJSON("/ops/live");
      if (!active) return;
      render(o);
      const up = $("ops-updated");
      if (up) up.textContent = `UPDATED ${new Date().toLocaleTimeString()} · NEXT UPDATE IN 5 S`;
    } catch (e) {
      if (!active) return;
      clear($("ops-body")).append(section(1, "Ops", { lead: "", emph: "Could not load", tail: " the live numbers." }, true),
        failCard(e && e.card), h("p", { class: "nr-caption" }, "This page keeps trying every 5 seconds."));
    }
  }
  timer = setTimeout(poll, EVERY_MS);
}

export function init() {}

export function show() {
  if (active) return;
  active = true;
  if (!$("ops-body").firstChild) $("ops-body").append(routingLine("Loading the live numbers"));
  poll();
}

export function hide() {
  active = false;
  clearTimeout(timer);
}
