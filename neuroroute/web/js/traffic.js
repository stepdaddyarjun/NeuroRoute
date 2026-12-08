// YOUR TRAFFIC page (Final Prompt 7): drop a CSV (column "prompt") or JSONL file, the server plans every prompt
// with the $0 planner (no model call), and this page shows the tier mix, tools, high-risk prompts and the projected
// bill vs always-small / -medium / -strong. Every cost is ESTIMATED at reference prices; accuracy is PREDICTED.
// The file is read in this browser and sent once; the server keeps it in memory only.

import { $, h, clear, fmt, tag, section, failCard, routingLine } from "./dom.js";
import { getJSON, postText } from "./api.js";

const MAX_BYTES = 1000000;
const SAMPLES = [
  { file: "/samples/support_desk_synthetic.csv", label: "Support desk", type: "text/csv", format: "csv" },
  { file: "/samples/tutoring_app_synthetic.jsonl", label: "Tutoring app", type: "application/x-ndjson", format: "jsonl" },
];
const TIERS = ["small", "medium", "strong", "tool_only"];
const TIER_TONE = { small: "c-small", medium: "c-medium", strong: "c-strong", tool_only: "c-tool" };
const TIER_NAME = { small: "SMALL", medium: "MEDIUM", strong: "STRONG", tool_only: "CALCULATOR ONLY" };
const NAMES = { neuroroute: "NeuroRoute", always_small: "Always small", always_medium: "Always medium",
  always_strong: "Always strong" };

let last = null;          // the last report (kept only in this page's memory)
let lastName = "";
let busy = false;
let exampleLoaded = false;
const ROWS_SHOWN = 50;

function volume() {
  const v = Math.round(Number($("traffic-volume").value));
  return Number.isFinite(v) && v >= 1 ? Math.min(v, 1000000000) : 100000;
}

function formatOf(name, text) {
  if (/\.jsonl?$/i.test(name)) return "jsonl";
  if (/\.csv$/i.test(name)) return "csv";
  const first = text.trimStart().charAt(0);
  return first === "{" || first === '"' ? "jsonl" : "csv";
}

async function send(text, name, format) {
  if (busy) return;
  busy = true;
  const out = clear($("traffic-result"));
  out.append(routingLine("Planning every prompt ($0, no model call)"));
  try {
    const type = format === "jsonl" ? "application/x-ndjson" : "text/csv";
    const q = `/replay/estimate?format=${format}&monthly_volume=${volume()}`;
    last = await postText(q, text, type);
    lastName = name;
    render();
  } catch (e) {
    clear(out).append(failCard(e && e.card));
  } finally {
    busy = false;
  }
}

// The built-in example (GET /replay/example): 12 fixed synthetic questions, planned once by the server, $0. Shown
// as soon as the page opens, so there is always something to look at; an upload or a sample replaces it.
async function loadExample() {
  if (busy) return;
  busy = true;
  const out = clear($("traffic-result"));
  out.append(routingLine("Loading the built-in example ($0, no model call)"));
  try {
    last = await getJSON("/replay/example");
    lastName = "the built-in example";
    exampleLoaded = true;
    render();
  } catch (e) {
    clear(out).append(failCard(e && e.card));
  } finally {
    busy = false;
  }
}

async function useFile(file) {
  if (!file) return;
  if (file.size > MAX_BYTES) {
    clear($("traffic-result")).append(failCard({
      title: "This file is too large.", explanation: `It is ${fmt.int(file.size)} bytes; the limit is 1 MB (1,000,000 bytes).`,
      what_to_try: "Send a sample of up to 2,000 prompts." }));
    return;
  }
  const text = await file.text();
  send(text, file.name, formatOf(file.name, text));
}

async function useSample(sample) {
  try {
    const resp = await fetch(sample.file, { cache: "no-store" });
    if (!resp.ok) throw new Error(String(resp.status));
    send(await resp.text(), `${sample.label} (synthetic example)`, sample.format);
  } catch {
    clear($("traffic-result")).append(failCard({ title: "The sample file could not be loaded.",
      explanation: "The server did not send it.", what_to_try: "Reload the page and try again." }));
  }
}

// ---------------------------------------------------------------- rendering

function metric(cap, value, sub, kind) {
  return h("div", { class: "nr-metric" }, h("span", { class: "cap" }, cap, kind ? tag(kind) : null),
    h("span", { class: `val${String(value).length > 8 ? " small" : ""}` }, value), h("span", { class: "sub" }, sub || " "));
}

function stackedBar(mix, total) {
  const bar = h("div", { class: "nr-stack", role: "img",
    "aria-label": TIERS.map((t) => `${TIER_NAME[t]} ${mix[t] || 0}`).join(", ") });
  const legend = h("div", { class: "nr-stacklegend" });
  for (const t of TIERS) {
    const n = mix[t] || 0;
    if (!n) continue;
    const seg = h("i", { class: `seg ${TIER_TONE[t]}`, title: `${TIER_NAME[t]}: ${n}` });
    seg.style.width = `${(n / total) * 100}%`;
    bar.append(seg);
    legend.append(h("span", {}, h("b", { class: `sw ${TIER_TONE[t]}` }), `${TIER_NAME[t]} ${fmt.int(n)} · ${fmt.pct(n / total, 0)}`));
  }
  return h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Answering ", h("em", {}, "tier mix")), bar, legend);
}

function scaled(s, key) {
  // monthly numbers follow the volume box without a new upload (they are per-1,000 numbers x volume)
  return (s[key] * volume()) / 1000;
}

function table(r) {
  const ours = r.strategies[0];
  const ourMonth = scaled(ours, "cost_per_1000_usd");
  const rows = r.strategies.map((s) => {
    const month = scaled(s, "cost_per_1000_usd");
    const diff = month - ourMonth;
    const acc = s.predicted_accuracy;
    let saving = "–";
    if (s.name !== "neuroroute") {
      saving = diff > 0 ? `${fmt.usd(diff)} cheaper` : diff < 0 ? `${fmt.usd(-diff)} MORE expensive` : "same";
    }
    return h("tr", { class: s.name === "neuroroute" ? "hl" : null },
      h("td", {}, NAMES[s.name] || s.name),
      h("td", { class: "num" }, fmt.usd(s.cost_per_1000_usd)),
      h("td", { class: "num" }, `${fmt.usd(s.cost_per_1000_p10_usd)} – ${fmt.usd(s.cost_per_1000_p90_usd)}`),
      h("td", { class: "num" }, fmt.usd(month)),
      h("td", { class: "num" }, `${fmt.usd(scaled(s, "cost_per_1000_p10_usd"))} – ${fmt.usd(scaled(s, "cost_per_1000_p90_usd"))}`),
      h("td", { class: "num" }, acc ? `${fmt.pct(acc.mean)} (${fmt.pct(acc.ci95_low)}–${fmt.pct(acc.ci95_high)})` : "–"),
      h("td", {}, saving));
  });
  const heads = ["strategy", "$ per 1,000", "10th–90th pct", `$ per month (${fmt.int(volume())})`, "10th–90th pct",
    "accuracy (predicted)", "NeuroRoute vs this"];
  return h("div", { class: "nr-tablewrap" }, h("table", { class: "nr-table" },
    h("thead", {}, h("tr", {}, ...heads.map((t, i) => h("th", { scope: "col", class: i >= 1 && i <= 5 ? "num" : null }, t)))),
    h("tbody", {}, ...rows)));
}

function routedTable(r) {
  const rows = r.rows.slice(0, ROWS_SHOWN);
  const heads = ["#", "question", "model tier", "tools", "high-risk words", "est. $"];
  return h("div", { class: "nr-tablewrap" }, h("table", { class: "nr-table" },
    h("thead", {}, h("tr", {}, ...heads.map((t, i) => h("th", { scope: "col", class: i === 5 ? "num" : null }, t)))),
    h("tbody", {}, ...rows.map((row) => h("tr", { class: row.high_risk ? "risk" : null },
      h("td", { class: "num" }, String(row.index + 1)),
      h("td", { class: "wrap" }, row.prompt || ""),
      h("td", {}, row.status !== "planned" ? row.status.replace(/_/g, " ")
        : h("span", { class: `nr-tierpill ${TIER_TONE[row.tier] || "c-tool"}` }, TIER_NAME[row.tier] || row.tier)),
      h("td", {}, (row.tools || []).join(", ") || "–"),
      h("td", {}, (row.triggers || []).join(", ") || "–"),
      h("td", { class: "num" }, row.estimated_cost_usd === undefined ? "–" : fmt.usd(row.estimated_cost_usd)))))),
  r.rows.length > ROWS_SHOWN
    ? h("p", { class: "nr-caption" }, `Showing the first ${ROWS_SHOWN} of ${fmt.int(r.rows.length)}; Download CSV has every row.`)
    : null);
}

function scaleLine(r) {
  const ours = r.strategies[0];
  const strong = r.strategies.find((s) => s.name === "always_strong");
  const medium = r.strategies.find((s) => s.name === "always_medium");
  const v = volume();
  const m = (s) => fmt.usd(scaled(s, "cost_per_1000_usd"));
  return h("div", { class: "nr-scale" },
    h("b", {}, "Scaled up: "),
    `at ${fmt.int(v)} requests a month with this same mix, NeuroRoute ≈ ${m(ours)} ` +
    `(${fmt.usd(scaled(ours, "cost_per_1000_p10_usd"))}–${fmt.usd(scaled(ours, "cost_per_1000_p90_usd"))}) vs ` +
    `always-strong ≈ ${m(strong)} and always-medium ≈ ${m(medium)} a month.`, tag("estimated"),
    h("span", { class: "nr-caption nr-nomargin" }, " Change “Requests per month” above to rescale."));
}

function render() {
  const r = last;
  const out = clear($("traffic-result"));
  if (!r) return;
  const c = r.counts;
  const ours = r.strategies[0];
  const strong = r.strategies.find((s) => s.name === "always_strong");
  const diffStrong = scaled(strong, "cost_per_1000_usd") - scaled(ours, "cost_per_1000_usd");
  if (r.example) {
    out.append(h("div", { class: "nr-examplebar", role: "note" },
      h("b", {}, "EXAMPLE · SYNTHETIC"), h("span", {}, r.example_label),
      h("span", { class: "sub" }, r.example_note || ""),
      h("span", { class: "sub" }, "Upload your own file above, or try a sample, to replace it.")));
  }
  out.append(
    section(2, "Result", { lead: "What ", emph: lastName || "your file", tail: " would cost" }),
    h("p", { class: "nr-body" }, `${fmt.int(c.planned)} prompts planned under routing policy “${r.policy}”` +
      (c.too_long_skipped ? `, ${fmt.int(c.too_long_skipped)} skipped (over ${fmt.int(c.max_chars)} characters)` : "") +
      (c.blank_skipped ? `, ${fmt.int(c.blank_skipped)} blank rows skipped` : "") +
      (c.failed ? `, ${fmt.int(c.failed)} could not be planned` : "") + ". Model calls made: 0."),
    h("div", { class: "nr-metrics" },
      metric("PROMPTS", fmt.int(c.planned), "planned, $0"),
      metric("HIGH-RISK", fmt.int(r.high_risk.count), `${fmt.pct(r.high_risk.share, 0)} get strong + verifier`),
      metric("NEUROROUTE / 1,000", fmt.usd(ours.cost_per_1000_usd), `${fmt.usd(ours.cost_per_1000_p10_usd)}–${fmt.usd(ours.cost_per_1000_p90_usd)}`, "estimated"),
      metric("VS ALWAYS-STRONG / MONTH", fmt.usd(Math.abs(diffStrong)), diffStrong >= 0 ? "NeuroRoute cheaper" : "NeuroRoute MORE expensive", "estimated")),
    h("div", { class: "nr-chartgrid" },
      stackedBar(r.tier_mix, Math.max(1, c.planned)),
      h("div", { class: "nr-chartcard" }, h("h3", { class: "nr-h3" }, "Tools and ", h("em", {}, "high-risk words")),
        h("p", { class: "nr-body" }, Object.entries(r.tools_used).map(([k, v]) => `${k} ${fmt.int(v)}`).join(" · ")),
        r.high_risk.trigger_words.length
          ? h("ul", { class: "nr-wordlist" }, ...r.high_risk.trigger_words.map((w) => h("li", {}, `“${w.word}” × ${fmt.int(w.count)}`)))
          : h("p", { class: "nr-hint" }, "No high-risk prompts found."))),
    section(3, "Routed", { lead: "How each question ", emph: "was routed", tail: "" }),
    routedTable(r),
    section(4, "Bill", { lead: "The projected ", emph: "bill", tail: "" }),
    scaleLine(r),
    table(r),
    h("p", { class: "nr-caption" }, `Cost: ${r.labels.cost}. Band: ${r.labels.band}. NeuroRoute: ${ours.note}` +
      (ours.verifier_cost_per_1000_usd ? `; of its ${fmt.usd(ours.cost_per_1000_usd)} per 1,000, ${fmt.usd(ours.verifier_cost_per_1000_usd)} is the verifier on high-risk prompts` : "") + "."),
    h("p", { class: "nr-caption" }, `Accuracy: ${r.labels.accuracy}; the range is a 95% bootstrap over your prompts, not the model's error.`),
    h("p", { class: "nr-caption" }, `Privacy: ${r.privacy}.`),
    h("div", { class: "nr-rowflex" },
      h("button", { class: "nr-btn", type: "button", onclick: () => download("json") }, "Download JSON"),
      h("button", { class: "nr-btn", type: "button", onclick: () => download("csv") }, "Download CSV")));
}

// ---------------------------------------------------------------- downloads (built in the browser)

function csvCell(v) {
  const s = Array.isArray(v) ? v.join(" ") : v === null || v === undefined ? "" : String(v);
  // a leading = + - @ would run as a formula in a spreadsheet: prefix it
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
}

function download(kind) {
  if (!last) return;
  let blob;
  if (kind === "json") {
    blob = new Blob([JSON.stringify({ ...last, monthly_volume_shown: volume() }, null, 1)], { type: "application/json" });
  } else {
    const cols = ["index", "status", "tier", "category", "score", "tools", "high_risk", "triggers", "model_calls",
      "estimated_cost_usd", "p_correct_predicted", "prompt"];
    const lines = [cols.join(","), ...last.rows.map((row) => cols.map((k) => csvCell(row[k])).join(","))];
    blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" });
  }
  const url = URL.createObjectURL(blob);
  const a = h("a", { href: url, download: `neuroroute-traffic-estimate.${kind}` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- page

export function init() {
  const body = $("traffic-body");
  const input = h("input", { id: "traffic-file", class: "nr-sr", type: "file", accept: ".csv,.jsonl,.json,.txt,text/csv,application/json" });
  const drop = h("label", { class: "nr-drop", for: "traffic-file", tabindex: "0" },
    h("b", {}, "Drop a CSV or JSONL file here"), h("span", {}, " or click to choose one"),
    h("small", {}, "CSV with a column named “prompt”, or JSONL lines like {\"prompt\": \"…\"} · max 2,000 prompts, 1 MB"));
  input.addEventListener("change", () => useFile(input.files && input.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    useFile(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]);
  });
  const vol = h("input", { id: "traffic-volume", type: "number", min: "1", max: "1000000000", step: "1000", value: "100000" });
  vol.addEventListener("input", () => render());
  body.append(
    section(1, "Your traffic", { lead: "What would NeuroRoute do with ", emph: "your", tail: " traffic?" }, true),
    h("p", { class: "nr-body" }, "Upload a sample of real prompts. Every prompt is planned by the same $0 planner as the " +
      "live preview: no model is called, nothing is stored. You get the tier mix, the tools, the high-risk prompts " +
      "and a projected bill vs sending everything to one model."),
    input, drop,
    h("div", { class: "nr-rowflex nr-gap" },
      h("label", { class: "nr-field" }, h("span", { class: "nr-flabel" }, "Requests per month"), vol),
      h("div", { class: "nr-chips" }, h("span", { class: "nr-label accent" }, "Try →"),
        ...SAMPLES.map((s) => h("button", { class: "nr-chipbtn", type: "button", onclick: () => useSample(s) },
          `${s.label} · synthetic example`)))),
    h("p", { class: "nr-caption" }, "The two samples are SYNTHETIC EXAMPLES written for this demo, not real customer traffic."),
    h("div", { id: "traffic-result", "aria-live": "polite" }));
}

export function show() {
  if (!exampleLoaded && !last) loadExample();
}
