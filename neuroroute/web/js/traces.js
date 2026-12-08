// TRACES page, in the dashboard's design (views/traces.py): the latest recorded requests, newest first, a search
// box, and the chosen one opened as the same chapters as the Route page (replayed from the trace, not re-run).
// Local server: GET /traces?limit=50. Public demo: only THIS browser's requests (ids + view tokens kept in this
// browser); the public API's list is off, so each one is opened with its own view token.

import { $, h, clear, show, debounce, insertHTML, section, failCard, routingLine } from "./dom.js";
import { getJSON, postJSON } from "./api.js";
import { Pathway } from "./pathway.js";
import * as store from "./store.js";

const LIMIT = 50;
const PRIVATE_NOTE = "Only your own requests are shown. The server forgets everything when it restarts.";
let app;
const st = { traces: [], selected: null, seq: 0, path: null, ids: [], labels: {} };

function pd() {
  return (app.health && app.health.public_demo) || {};
}

async function fetchTraces() {
  const p = pd();
  if (p.public_api) {
    const runs = store.getRuns().slice(0, LIMIT);
    const got = await Promise.all(runs.map(async (r) => {
      try {
        return (await getJSON(`/traces/${encodeURIComponent(r.id)}?token=${encodeURIComponent(r.token)}`)).trace;
      } catch (e) {
        if (e && e.status === 404) store.removeRun(r.id);     // forgotten after a restart
        return null;
      }
    }));
    return got.filter(Boolean);
  }
  if (p.enabled) {
    const ids = store.getRuns().map((r) => r.id);
    if (!ids.length) return [];
    const res = await getJSON(`/traces?limit=${LIMIT}&ids=${encodeURIComponent(ids.join(","))}`);
    const mine = new Set(ids);
    return (res.traces || []).filter((t) => mine.has(t.request_id));     // never trust the list alone
  }
  return (await getJSON(`/traces?limit=${LIMIT}`)).traces || [];
}

async function load() {
  const seq = ++st.seq;
  const head = $("traces-head");
  if (!app.health) {
    head.replaceChildren(routingLine("Waiting for the server"));
    app.onHealth(() => { if (app.page === "traces" && seq === st.seq) load(); });
    return;
  }
  if (!st.traces.length) head.replaceChildren(routingLine("Loading the traces"));
  let traces;
  try {
    traces = await fetchTraces();
  } catch (e) {
    if (seq !== st.seq) return;
    head.replaceChildren(section(1, "Traces", { lead: "", emph: "Could not load", tail: " the traces." }, true), failCard(e && e.card));
    clear($("traces-list"));
    clear($("trace-open"));
    show($("traces-search-wrap"), false);
    return;
  }
  if (seq !== st.seq) return;
  st.traces = traces;
  const isPublic = Boolean(pd().enabled);
  if (!traces.length) {
    head.replaceChildren(section(1, "Traces", { lead: "", emph: "No requests", tail: " recorded yet." }, true),
      h("p", { class: "nr-body" }, "Route something on the Route page and it appears here."),
      isPublic ? h("div", { class: "nr-caption" }, PRIVATE_NOTE) : "");
    clear($("traces-list"));
    clear($("trace-open"));
    show($("traces-search-wrap"), false);
    return;
  }
  head.replaceChildren(section(null, "Traces", { lead: `The last ${traces.length} `, emph: "recorded requests", tail: "" }, true),
    isPublic ? h("div", { class: "nr-caption" }, PRIVATE_NOTE) : "");
  show($("traces-search-wrap"), true);
  await renderList();
}

async function renderList() {
  const seq = ++st.seq;
  let res;
  try {
    res = await postJSON("/ui/traces", { traces: st.traces.slice(0, 60), query: $("traces-search").value, selected: st.selected });
  } catch (e) {
    if (seq === st.seq) $("traces-list").replaceChildren(failCard(e && e.card, { compact: true }));
    return;
  }
  if (seq !== st.seq) return;
  st.ids = res.ids || [];
  st.labels = res.labels || {};
  if (!st.ids.includes(st.selected)) st.selected = st.ids[0] || null;
  const list = $("traces-list");
  insertHTML(list, res.html);
  list.querySelectorAll("tr[data-rid]").forEach((tr) => {
    tr.classList.toggle("sel", tr.dataset.rid === st.selected);
    const pick = () => select(tr.dataset.rid);
    tr.addEventListener("click", pick);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  });
  if (!st.ids.length) { clear($("trace-open")); return; }
  const sel = h("select", { id: "trace-pick" }, ...st.ids.map((id) => {
    const o = h("option", { value: id }, st.labels[id] || id);
    if (id === st.selected) o.selected = true;
    return o;
  }));
  sel.addEventListener("change", () => select(sel.value));
  list.append(h("div", { class: "nr-casepick" },
    h("label", { class: "nr-field", for: "trace-pick" }, h("span", { class: "nr-flabel" }, "Open trace"), sel)));
  await openTrace();
}

function select(rid) {
  if (rid === st.selected) return;
  st.selected = rid;
  window.history.replaceState(null, "", `#traces/${encodeURIComponent(rid)}`);
  $("traces-list").querySelectorAll("tr[data-rid]").forEach((tr) => tr.classList.toggle("sel", tr.dataset.rid === rid));
  const pick = $("trace-pick");
  if (pick) pick.value = rid;
  openTrace();
}

async function openTrace() {
  const rec = st.traces.find((t) => t.request_id === st.selected);
  const box = $("trace-open");
  if (st.path) { st.path.destroy(); st.path = null; }
  if (!rec) { clear(box); return; }
  let view;
  try {
    view = await postJSON("/ui/result", { result: rec, can_retry: false });
  } catch (e) {
    box.replaceChildren(failCard(e && e.card, { compact: true }));
    return;
  }
  if (rec.request_id !== st.selected) return;
  clear(box);
  app.setPageMock("traces", view.mock);
  let note = rec.has_image ? " · THE IMAGE ITSELF IS NOT STORED IN TRACES" : "";
  if (rec.has_audio) note += " · THE AUDIO ITSELF IS NOT STORED (ONLY ITS TRANSCRIPT)";
  const time = (st.labels[rec.request_id] || "").split(" · ")[0];
  box.append(h("p", { class: "nr-meta" }, `TRACE ${rec.request_id}${time ? ` · ${time} UTC` : ""} · REPLAYED FROM THE TRACE FILE, NOT RE-RUN${note}`));
  for (const k of ["request", "pathway", "answer", "why", "confidence", "details"]) {
    const part = h("div", { "data-chapter": k });
    insertHTML(part, view.chapters[k] || "");
    box.append(part);
  }
  box.querySelectorAll("[data-act]").forEach((b) => b.remove());       // a recorded run: no retry buttons here
  st.path = new Pathway(box.querySelector(".nr-flow"), view.pathway, { mode: "replay" });
}

export function init(theApp) {
  app = theApp;
  $("traces-search").addEventListener("input", debounce(() => renderList(), 200));
}

export function show_page(arg) {
  if (arg) st.selected = arg;
  load();
}

export { show_page as show };

export function hide() {
  if (st.path) { st.path.destroy(); st.path = null; }
}
