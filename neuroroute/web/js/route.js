// ROUTE page, in the dashboard's design (views/route.py), made live:
//   typing      -> chapter 00 LIVE PREVIEW: the plan for what is typed ($0, no model called), on every keystroke
//   Route →     -> the run streams in: the pathway lights up step by step, the terminal prints each step
//   finished    -> chapters 01-07 exactly as the dashboard draws them (the server renders the same HTML)
//   Compare     -> NeuroRoute and the fixed pipeline run AT THE SAME TIME (live clocks), then chapter 06

import { $, h, add, clear, show, fmt, tag, debounce, insertHTML, section, failCard, routingLine } from "./dom.js";
import { getJSON, postJSON, stream, setAccessCode, hasAccessCode } from "./api.js";
import { Pathway } from "./pathway.js";
import * as store from "./store.js";

const TIERS = ["small", "medium", "strong"];
const LAMBDA_DECADES = 5;          // slider: lambda 100,000 (save money) ... 1 (accuracy first), log scale
const AUDIO_MAX_BYTES = 5_000_000;
const AUDIO_TYPES = { "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3",
  "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/webm": "webm", "audio/flac": "flac",
  "video/mp4": "mp4", "video/webm": "webm" };

let app;
const st = {
  preset: "normal", defaultPreset: "normal", threshold: 0.6, defaultThreshold: 0.6,
  image: null, audio: null, needsImage: false, recorder: null,
  preview: null, previewCtl: null, previewSeq: 0, previewPath: null, lambdaTouched: false, lambdaSlider: 60,
  busy: false, last: null, result: null, baseline: null, baselineError: null, resultPath: null,
};

// ---------------------------------------------------------------- the learned router (information only under v1)

export function chooseTier(p, c, lam) {
  // argmax_t p_t - lambda * c_t; ties go to the cheaper tier, then the lower tier (router_model.choose_tier)
  let best = null;
  TIERS.forEach((t, i) => {
    const key = [p[t] - lam * c[t], -c[t], -i];
    if (best === null || key[0] > best.key[0] + 1e-12 ||
        (Math.abs(key[0] - best.key[0]) <= 1e-12 && (key[1] > best.key[1] || (key[1] === best.key[1] && key[2] > best.key[2])))) {
      best = { key, t };
    }
  });
  return best.t;
}

export function lambdaFromSlider(t) {
  return Math.pow(10, LAMBDA_DECADES * (1 - t / 100));
}

function sliderFromLambda(l) {
  if (!(l > 1)) return 100;
  return Math.max(0, Math.min(100, Math.round(100 * (1 - Math.log10(l) / LAMBDA_DECADES))));
}

function roundLambda(l) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(l, 1))) - 1);
  return Math.round(l / p) * p;
}

function currentLambda() {
  if (st.lambdaTouched) return roundLambda(lambdaFromSlider(st.lambdaSlider));
  const L = st.preview && st.preview.learned;
  return L && typeof L.lambda === "number" ? L.lambda : null;
}

function guardedChoice(L, lam) {
  const learned = chooseTier(L.p, L.c, lam);
  const reason = L.reason || "";
  if (reason.startsWith("high_risk")) return { tier: "strong", guard: reason };
  if (reason.startsWith("code task") && TIERS.indexOf(learned) < TIERS.indexOf(L.guarded_tier || "medium")) {
    return { tier: L.guarded_tier || "medium", guard: reason };
  }
  return { tier: learned, guard: null };
}

// ---------------------------------------------------------------- settings + payload

function knobs(report) {
  const out = {};
  const msgs = [];
  const costRaw = $("max-cost").value.trim();
  if (costRaw) {
    const v = Number(costRaw);
    if (Number.isFinite(v) && v >= 0.0001 && v <= 0.01) out.max_cost_usd = v;
    else msgs.push("Max $ must be between 0.0001 and 0.01; it is ignored until then.");
  }
  const dlRaw = $("deadline").value.trim();
  if (dlRaw) {
    const v = Number(dlRaw);
    if (Number.isFinite(v) && v >= 1 && v <= 60) out.deadline_ms = Math.round(v * 1000);
    else msgs.push("The deadline must be between 1 and 60 seconds; it is ignored until then.");
  }
  if (report) $("knob-msg").textContent = msgs.join(" ");
  return out;
}

function payload(extra = {}) {
  const p = { text: $("prompt").value.trim(), budget_preset: st.preset, use_memory: $("use-memory").checked, ...knobs(false) };
  if (st.image) p.image_b64 = st.image.b64;
  if (st.audio) { p.audio_b64 = st.audio.b64; p.audio_format = st.audio.format; }
  if (Math.abs(st.threshold - st.defaultThreshold) > 1e-9) p.confidence_threshold = Math.round(st.threshold * 100) / 100;
  if (st.lambdaTouched) p.cost_penalty = currentLambda();
  return { ...p, ...extra };
}

function hint(text) {
  $("input-hint").textContent = text || "";
}

function setBusy(on) {
  st.busy = on;
  $("go-route").disabled = on;
  $("go-compare").disabled = on;
  document.querySelectorAll("#result [data-act], #run-live [data-act]").forEach((b) => { b.disabled = on; });
}

// ---------------------------------------------------------------- live preview (chapter 00, $0)

const schedulePreview = debounce(runPreview, 120);

async function runPreview() {
  if (st.previewCtl) st.previewCtl.abort();
  if (st.busy) return;
  const text = $("prompt").value;
  const seq = ++st.previewSeq;
  if (!text.trim()) {
    clearPreview();
    return;
  }
  const ctl = new AbortController();
  st.previewCtl = ctl;
  const body = { text, has_image: Boolean(st.image), has_audio: Boolean(st.audio), budget_preset: st.preset, ...knobs(true) };
  if (st.lambdaTouched) body.lambda = currentLambda();
  try {
    const res = await postJSON("/ui/preview", body, { signal: ctl.signal });
    if (seq !== st.previewSeq || st.busy) return;
    if (res.empty) { clearPreview(); return; }
    st.preview = res;
    if (!st.lambdaTouched && res.learned && typeof res.learned.lambda === "number") st.lambdaSlider = sliderFromLambda(res.learned.lambda);
    const box = $("preview");
    if (st.previewPath) st.previewPath.destroy();
    insertHTML(box, res.html);
    st.previewPath = new Pathway(box.querySelector(".nr-flow"), null, { mode: "preview", inspect: res.inspect });
    renderLearned();
  } catch (e) {
    if (e && e.name === "AbortError") return;
    if (e && e.card && e.card.type === "too_fast") return;            // the next keystroke catches up
    if (seq !== st.previewSeq) return;
    clear($("preview")).append(section(0, "Live preview", { lead: "The preview ", emph: "did not load" }, true),
      failCard(e && e.card, { compact: true }),
      h("div", { class: "nr-caption" }, "The preview is free: nothing was sent to a model."));
  }
}

function clearPreview() {
  st.preview = null;
  if (st.previewPath) st.previewPath.destroy();
  st.previewPath = null;
  clear($("preview"));
}

function renderLearned() {
  const box = document.querySelector("#preview .nr-learned-body");
  if (!box) return;
  const L = st.preview && st.preview.learned;
  clear(box);
  const head = document.querySelector("#preview .nr-learned h3");
  if (head) head.remove();
  if (!L) {
    box.append(h("h3", {}, "Not available"), h("p", {}, "The learned router's model file is not on this server."));
    return;
  }
  box.append(h("p", {}, L.used_for_routing
    ? "This server routes with the learned router (experimental)."
    : "Information only: this server routes with the v1 rules. This is what the experimental learned router would pick."));
  if (!L.applicable) {
    box.prepend(h("h3", {}, "Not applied"));
    box.append(h("p", {}, `Not applied to this question: ${L.reason}`));
    return;
  }
  const lam = currentLambda() === null ? L.lambda : currentLambda();
  const { tier, guard } = guardedChoice(L, lam);
  box.prepend(h("h3", {}, `${tier[0].toUpperCase()}${tier.slice(1)} model`));
  const rows = h("div", { class: "nr-tiers" });
  for (const t of TIERS) {
    const fill = h("i", { class: `bg-c-${t}` });
    fill.style.width = `${Math.round((L.p[t] || 0) * 100)}%`;
    rows.append(h("div", { class: t === tier ? "nr-tierrow chosen" : "nr-tierrow", "aria-current": t === tier ? "true" : null },
      h("span", {}, t), h("div", { class: "tr" }, fill), h("span", { class: "v" }, `${fmt.pct(L.p[t], 0)} · ${fmt.usd(L.c[t])}`)));
  }
  const slider = h("input", { type: "range", min: "0", max: "100", step: "1", id: "lambda", value: String(st.lambdaSlider),
    "aria-describedby": "lambda-val" });
  slider.addEventListener("input", () => {
    st.lambdaTouched = true;
    st.lambdaSlider = Number(slider.value);
    renderLearned();
    const again = document.getElementById("lambda");
    if (again) again.focus();
  });
  slider.addEventListener("change", () => schedulePreview());
  const reset = h("button", { class: "nr-link", type: "button" }, "reset");
  reset.addEventListener("click", () => { st.lambdaTouched = false; schedulePreview(); });
  add(box,
    h("div", { class: "item" }, h("div", { class: "t" }, "P(correct) and cost per tier"), tag("estimated"), rows),
    h("div", { class: "item nr-lambda" },
      h("label", { class: "t", for: "lambda" }, "How much is accuracy worth to you?"), slider,
      h("div", { class: "nr-proof-slider" }, h("div", { class: "ends" }, h("span", {}, "save money"), h("span", {}, "accuracy first"))),
      h("p", { id: "lambda-val" }, guard ? `Rule wins: ${guard}.` : `Picks ${tier} at λ = ${fmt.int(lam)} per $.`,
        st.lambdaTouched ? [" ", reset] : null)),
    h("div", { class: "rule" }, h("span", {}, "NOTE · "), L.note || ""));
  const nbs = L.neighbours || [];
  if (nbs.length) {
    const list = h("div", { class: "item" }, h("div", { class: "t" }, "Similar past questions"), tag("real"));
    for (const nb of nbs) {
      list.append(h("div", { class: "nr-nb" }, h("p", {}, nb.question),
        h("div", { class: "ticks" }, `similarity ${fmt.num(nb.similarity)} · `, ...TIERS.map((t) => {
          const o = (nb.outcomes || {})[t];
          if (!o) return h("span", {}, `${t} – `);
          return h("span", { class: o.correct ? "ok" : "bad" }, `${t} ${o.correct ? "✓" : "✗"} `);
        }))));
    }
    list.append(h("p", {}, "Training questions; ✓/✗ = how each tier really did on them."));
    box.append(list);
  }
}

// ---------------------------------------------------------------- image + audio

function readDataURL(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(new Error("read failed"));
    r.readAsDataURL(blob);
  });
}

async function setImage(blob, name, preview = true) {
  const pd = (app.health && app.health.public_demo) || {};
  const maxMb = pd.max_image_mb || 3;
  if (!/^image\/(png|jpeg|webp|gif)$/.test(blob.type)) { hint("Please choose a PNG, JPEG, WebP or GIF image."); return; }
  if (blob.size > maxMb * 1_000_000) {
    hint(`That image is ${(blob.size / 1_000_000).toFixed(1)} MB; the limit is ${maxMb} MB. Try a smaller image.`);
    return;
  }
  let url;
  try { url = await readDataURL(blob); } catch { hint("The browser could not read that file. Try another image."); return; }
  removeImage(false);
  st.image = { b64: url.slice(url.indexOf(",") + 1), url: URL.createObjectURL(blob), name };
  $("image-thumb").src = st.image.url;
  show($("image-attach"), true);
  show($("image-pop"), false);
  $("image-pop").open = false;
  hint("");
  if (preview) schedulePreview();
}

function removeImage(refresh = true) {
  if (st.image) URL.revokeObjectURL(st.image.url);
  st.image = null;
  $("image-file").value = "";
  show($("image-attach"), false);
  show($("image-pop"), true);
  if (refresh) schedulePreview();
}

async function setAudio(blob, name) {
  const fmtName = AUDIO_TYPES[(blob.type || "").split(";")[0].trim().toLowerCase()] ||
    ((name || "").includes(".") ? name.split(".").pop().toLowerCase() : null);
  if (blob.size > AUDIO_MAX_BYTES) {
    hint(`The recording is ${(blob.size / 1_000_000).toFixed(1)} MB; the limit is 5 MB. Record a shorter question.`);
    return;
  }
  if (!fmtName) { hint("This audio type is not supported. Use MP3, WAV, M4A, OGG, WEBM, FLAC or MP4."); return; }
  let url;
  try { url = await readDataURL(blob); } catch { hint("The browser could not read that recording."); return; }
  removeAudio(false);
  st.audio = { b64: url.slice(url.indexOf(",") + 1), format: fmtName, url: URL.createObjectURL(blob) };
  $("audio-player").src = st.audio.url;
  show($("audio-attach"), true);
  show($("audio-pop"), false);
  $("audio-pop").open = false;
  // the dashboard's Session 4 fix: a question already sent is cleared, so it isn't glued onto the recording
  const sent = st.last && st.last.payload.text;
  if (sent && $("prompt").value.trim() === sent.trim()) {
    $("prompt").value = "";
    hint("Previous question cleared, so your recording is sent on its own. You can still type extra context to send with it.");
  } else {
    hint("");
  }
  schedulePreview();
}

function removeAudio(refresh = true) {
  if (st.audio) URL.revokeObjectURL(st.audio.url);
  st.audio = null;
  $("audio-file").value = "";
  $("audio-player").removeAttribute("src");
  show($("audio-attach"), false);
  show($("audio-pop"), true);
  if (refresh) schedulePreview();
}

async function toggleRecord() {
  if (st.recorder) { st.recorder.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    hint("This browser can't record here (it needs https or localhost). Upload a file instead.");
    return;
  }
  let media;
  try {
    media = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    hint("The microphone was blocked. Allow it in the browser's address bar, or upload a file instead.");
    return;
  }
  const rec = new MediaRecorder(media);
  const chunks = [];
  const started = Date.now();
  st.recorder = rec;
  $("rec-btn").textContent = "■ Stop";
  const timer = setInterval(() => {
    const s = Math.round((Date.now() - started) / 1000);
    $("rec-state").textContent = `recording · ${s} s of 60`;
    if (s >= 60) rec.stop();
  }, 250);
  rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    clearInterval(timer);
    media.getTracks().forEach((t) => t.stop());
    st.recorder = null;
    $("rec-btn").textContent = "● Record";
    $("rec-state").textContent = "max 60 s";
    const blob = new Blob(chunks, { type: (rec.mimeType || "audio/webm").split(";")[0] });
    if (blob.size) setAudio(blob, "recording");
  };
  rec.start();
}

// ---------------------------------------------------------------- scenario chips (the dashboard's list)

async function loadScenarios() {
  let list = [];
  try {
    list = (await getJSON("/ui/scenarios")).scenarios || [];
  } catch {
    return;
  }
  const box = $("chips");
  for (const sc of list) {
    const b = h("button", { class: "nr-chipbtn", type: "button" }, sc.name.toUpperCase());
    b.addEventListener("click", () => pickScenario(sc));
    box.append(b);
  }
}

// A chip only fills in the question (and its image / budget): nothing is drawn until Route → (or until you edit
// the text, which shows the $0 plan preview).
async function pickScenario(sc) {
  if (st.previewCtl) st.previewCtl.abort();
  st.previewSeq++;
  clearPreview();
  $("prompt").value = sc.text;
  setPreset(sc.preset || st.defaultPreset);
  hint("");
  st.needsImage = Boolean(sc.image);
  if (sc.image) {
    try {
      const resp = await fetch(`/samples/${encodeURIComponent(sc.image)}`);
      if (!resp.ok) throw new Error();
      await setImage(await resp.blob(), sc.image, false);
    } catch {
      hint(`The scenario image ${sc.image} is missing.`);
    }
  } else {
    removeImage(false);
  }
  $("prompt").focus();
}

function setPreset(name) {
  st.preset = name;
  document.querySelectorAll("#preset-seg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === name)));
}

// ---------------------------------------------------------------- a run (live)

function freshRun(text, compare) {
  return {
    text, compare, rid: null, mock: Boolean(app.health && app.health.mock), t0: performance.now(),
    partial: { mode: "adaptive", input_text: text, has_image: Boolean(st.image), has_audio: Boolean(st.audio),
      node_results: [], evaluations: [], escalations: [], escalation_count: 0, plan: null, amended_plan: null,
      complexity: null },
    reached: new Set(["s:input"]), running: new Set(), lines: [], dirty: false, inflight: false, path: null,
    answerSummary: null, done: false, pathwayEl: null,
  };
}

function nodeKey(run, planId, nodeId) {
  const am = run.partial.amended_plan;
  return `a${am && am.plan_id === planId ? 1 : 0}:${nodeId}`;
}

function line(run, l) {
  run.lines = run.lines.filter((x) => !(x.typing && x.node === l.node && l.node));
  run.lines.push(l);
}

function onEvent(run, type, d) {
  const P = run.partial;
  switch (type) {
    case "run_started":
      run.rid = d.request_id;
      run.mock = Boolean(d.mock);
      P.request_id = d.request_id;
      P.mock = Boolean(d.mock);
      line(run, { g: ">", name: "run", text: `started · ${d.cached ? "answered from the cache" : (d.policy || "adaptive")}`, right: d.mock ? "MOCK" : "" });
      break;
    case "estimate":
      P.complexity = { score: d.score, category: d.category, reasons: d.reasons || [], needs_retrieval: d.needs_retrieval,
        needs_tool: d.needs_tool, needs_verification: d.needs_verification };
      run.reached.add("s:analyze");
      line(run, { g: ">", name: "analyze", text: `complexity ${fmt.num(d.score)} · ${String(d.category).replace(/_/g, " ")}` +
        (d.needs_retrieval ? " · needs retrieval" : "") + (d.needs_tool ? " · needs a tool" : ""), right: "" });
      break;
    case "plan":
      if (P.plan && d.plan.plan_id !== P.plan.plan_id) P.amended_plan = d.plan;
      else P.plan = d.plan;
      run.reached.add("s:plan");
      line(run, { g: ">", name: "plan", text: `${d.plan.nodes.length} nodes · budget ${(d.plan.budget || {}).preset || "?"}` +
        (d.plan.verification_required ? " · verifier" : ""), right: "" });
      run.dirty = true;
      break;
    case "node_started": {
      const k = nodeKey(run, d.plan_id, d.node_id);
      run.running.add(k);
      line(run, { g: "●", name: d.type, text: "running", right: "", typing: true, node: k, cls: "dim" });
      break;
    }
    case "node_finished":
    case "node_skipped": {
      const k = nodeKey(run, d.plan_id, d.node_id);
      run.running.delete(k);
      P.node_results.push({ node_id: d.node_id, type: d.type, status: d.status, model: d.model, model_label: d.model_label,
        latency_ms: d.latency_ms || 0, input_tokens: d.input_tokens || 0, output_tokens: d.output_tokens || 0,
        reasoning_tokens: d.reasoning_tokens, cost_usd: d.estimated_cost_usd || 0, reason: d.reason || "", error_type: d.error_type });
      if (d.status === "executed") {
        const toks = d.input_tokens || d.output_tokens ? ` · ${d.input_tokens}→${d.output_tokens} tok` +
          (d.reasoning_tokens ? ` (${d.reasoning_tokens} reasoning)` : "") : "";
        line(run, { g: "●", name: d.type, text: `${d.model_label || d.model || "tool"}${toks}` +
          (d.estimated_cost_usd ? ` · ${fmt.usd(d.estimated_cost_usd)}` : ""), right: fmt.ms(d.latency_ms), node: k, cls: "green" });
        const plan = nodeKey(run, d.plan_id, d.node_id).startsWith("a1") ? P.amended_plan : P.plan;
        if (plan && plan.answer_node === d.node_id && d.output_summary) run.answerSummary = { text: d.output_summary, type: d.type };
      } else if (d.status === "skipped") {
        line(run, { g: "○", name: d.type, text: `skipped · ${d.reason || ""}`, right: "", node: k, cls: "dim" });
      } else {
        line(run, { g: "✗", name: d.type, text: `failed · ${d.reason || d.error_type || ""}`, right: fmt.ms(d.latency_ms), node: k, cls: "red" });
      }
      run.dirty = true;
      break;
    }
    case "confidence": {
      P.evaluations.push({ plan_id: d.plan_id, score: d.score, threshold: d.threshold, accepted: d.accepted,
        blocking_failures: d.blocking_failures || [], failed_signals: d.failed_signals || [], reason: d.label || "", signals: [] });
      const k = P.amended_plan && P.amended_plan.plan_id === d.plan_id ? 1 : 0;
      run.reached.add(`s:check${k}`);
      const ok = d.accepted;
      line(run, { g: ok ? "✓" : "!", name: "check", text: d.score === null || d.score === undefined ? "no answer to score"
        : `confidence ${fmt.num(d.score)} ${d.score >= d.threshold ? "≥" : "<"} ${fmt.num(d.threshold)} · ${ok ? "accepted" : "not accepted"}` +
          ((d.blocking_failures || []).length ? ` · blocked by ${d.blocking_failures.join(", ")}` : ""), right: "", cls: ok ? "green" : "amber" });
      run.dirty = true;
      break;
    }
    case "escalation_decision": {
      const rec = { ...d };
      delete rec.amended_plan;
      P.escalations.push(rec);
      if (d.escalate && d.amended_plan) {
        P.amended_plan = d.amended_plan;
        P.escalation_count = 1;
        line(run, { g: "!", name: "escalate", text: `${d.action || "one tier up"}`, right: "", cls: "amber" });
      } else if (d.affordable === false) {
        line(run, { g: "!", name: "escalate", text: `not affordable · ${d.reason || ""}`, right: "", cls: "amber" });
      }
      run.dirty = true;
      break;
    }
    case "stop":
      P.termination_reason = d.termination_reason;
      run.reached.add("s:output");
      line(run, { g: "✓", name: "done", text: d.sentence || d.termination_reason, right: fmt.ms(performance.now() - run.t0) });
      run.dirty = true;
      break;
    default:
      break;
  }
  drawLive(run);
}

function liveTitle(run) {
  return run.done ? "finished" : `${fmt.ms(performance.now() - run.t0)}`;
}

function drawLive(run) {
  if (run.done) return;
  updateBudget(run);
  updateAnswerPeek(run);
  if (run.path) {
    run.path.setLive({ reached: run.reached, running: run.running, lane1: Boolean(run.partial.amended_plan) });
    run.path.setLines(run.lines);
  }
  if (run.dirty && run.partial.plan) relayout(run);
}

async function relayout(run) {
  if (run.inflight) return;
  run.inflight = true;
  run.dirty = false;
  try {
    const res = await postJSON("/ui/pathway", { partial: run.partial });
    if (run.done || !run.pathwayEl) return;
    if (run.path) run.path.destroy();
    insertHTML(run.pathwayEl, res.html);
    run.path = new Pathway(run.pathwayEl.querySelector(".nr-flow"), null, { mode: "live", inspect: res.inspect });
    run.path.setLive({ reached: run.reached, running: run.running, lane1: Boolean(run.partial.amended_plan) });
    run.path.setLines(run.lines);
  } catch {
    /* the live drawing is a nicety: the final chapters still come from the finished run */
  } finally {
    run.inflight = false;
    if (run.dirty && !run.done) relayout(run);
  }
}

function updateBudget(run) {
  const plan = run.partial.plan;
  if (!plan || !plan.budget || !run.budgetEl) return;
  const max = plan.budget.max_cost_usd;
  const spent = run.partial.node_results.reduce((a, r) => a + (r.cost_usd || 0), 0);
  const left = Math.max(0, max - spent);
  const fill = run.budgetEl.querySelector(".meter i");
  fill.style.width = `${Math.max(0, Math.min(1, left / max)) * 100}%`;
  fill.style.background = left / max < 0.25 ? "var(--c-warn)" : "var(--c-ok)";
  run.budgetEl.querySelector(".v").textContent = `${fmt.usd(left)} of ${fmt.usd(max)} left`;
}

function updateAnswerPeek(run) {
  if (!run.answerSummary || !run.peekEl || run.peekShown) return;
  run.peekShown = true;
  const tier = { llm_small: "small", llm_medium: "medium", llm_strong: "strong", vision: "vision" }[run.answerSummary.type] || "small";
  add(clear(run.peekEl),
    section(3, "Answer", { lead: "First words of the ", emph: "answer", tail: " (the full answer follows)" }),
    h("div", { class: `nr-answer ${tier}` },
      h("div", { class: "nr-anshead" }, h("span", { class: "nr-pill" }, "FIRST 200 CHARACTERS"),
        run.mock ? h("span", { class: "nr-pill warn" }, "MOCK OUTPUT") : null),
      h("div", { class: "nr-md" }, h("p", {}, run.answerSummary.text))));
}

function buildLiveBlock(run, compare) {
  const box = clear($("run-live"));
  run.stageEl = routingLine("Routing");
  run.pathwayEl = h("div", {}, routingLine("Estimating and planning (no model call yet)"));
  run.budgetEl = h("div", { class: "nr-budget" },
    h("div", { class: "lbl" }, h("span", {}, "Budget left (estimated cost)"), h("span", { class: "v" }, "–")),
    h("div", { class: "meter" }, h("i")));
  run.peekEl = h("div");
  add(box, section(2, "Pathway", { lead: "Running ", emph: "live", tail: "" }, true),
    h("div", { class: "nr-livebar" }, run.stageEl, run.budgetEl), run.pathwayEl, run.peekEl);
  if (compare) {
    run.vsEl = h("div", { class: "nr-vs" }, contenderLive("us"), contenderLive("them"));
    add(box, section(6, "Versus the fixed pipeline", { lead: "Racing ", emph: "side by side", tail: ", same question" }), run.vsEl,
      h("div", { class: "nr-caption" }, "Both started at the same moment. Fixed pipeline = always retrieve → strong model. " +
        "Cost = estimated cost at reference prices."));
  }
}

function contenderLive(side) {
  const us = side === "us";
  return h("div", { class: us ? "nr-contender us" : "nr-contender", "data-side": side },
    h("div", { class: "who" }, us ? ["Neuro", h("em", {}, "Route")] : "Fixed pipeline"),
    h("div", { class: "how" }, us ? "adaptive · live" : "always retrieve → strong model · live"),
    h("div", { class: "big" },
      h("div", {}, h("span", {}, "TIME"), h("strong", { class: "clock" }, "0 ms")),
      h("div", {}, h("span", {}, "EST. COST"), h("strong", { class: "cost" }, "$0")),
      h("div", {}, h("span", {}, "MODEL CALLS"), h("strong", { class: "calls" }, "0"))),
    h("div", { class: "state" }, "running"));
}

function raceTick(run, side, info) {
  if (!run.vsEl) return;
  const card = run.vsEl.querySelector(`[data-side="${side}"]`);
  if (!card) return;
  if (info.ms !== undefined) card.querySelector(".clock").textContent = fmt.ms(info.ms);
  if (info.cost !== undefined) card.querySelector(".cost").textContent = fmt.usd(info.cost);
  if (info.calls !== undefined) card.querySelector(".calls").textContent = String(info.calls);
  if (info.state) {
    const s = card.querySelector(".state");
    s.textContent = info.state;
    s.className = `state ${info.cls || ""}`;
  }
}

function startClock(run, side, getDone) {
  const t0 = performance.now();
  const id = setInterval(() => {
    if (getDone()) { clearInterval(id); return; }
    raceTick(run, side, { ms: performance.now() - t0 });
    if (side === "us" && run.stageEl && !run.done) {
      run.stageEl.childNodes[1].textContent = `Routing · ${fmt.ms(performance.now() - t0)}`;
    }
  }, 100);
  return t0;
}

async function go({ compare = false, fresh = false, baselineOnly = false } = {}) {
  if (st.busy) return;
  const p = baselineOnly && st.last ? { ...st.last.payload } : payload(fresh ? { no_cache: true } : {});
  if (!baselineOnly) {
    if (!p.text && !p.image_b64 && !p.audio_b64) { hint("Type a question, attach an image or record a question first."); return; }
    if (st.needsImage && !st.image) { hint("This scenario asks about an image: attach one with [ + IMAGE ] or pick the scenario again."); return; }
  }
  if (app.needsCode() && !hasAccessCode()) { showGate("Type the access code first."); return; }
  hint("");
  if (st.previewCtl) st.previewCtl.abort();
  st.previewSeq++;
  clearPreview();
  show($("hero"), false);
  clear($("error-block"));
  setBusy(true);
  if (baselineOnly) {
    await runBaseline(p, fresh);
    setBusy(false);
    return;
  }
  st.last = { payload: p, image: st.image ? { url: st.image.url } : null, compare };
  if (compare) { st.baseline = null; st.baselineError = null; }
  const run = freshRun(p.text, compare);
  buildLiveBlock(run, compare);
  app.announce("Routing your question.");
  let usDone = false, themDone = !compare;
  const t0 = startClock(run, "us", () => usDone);
  const tasks = [];
  tasks.push(stream("/route/stream?mode=adaptive", p, (type, d) => {
    onEvent(run, type, d);
    if (compare) {
      const P = run.partial;
      raceTick(run, "us", { cost: P.node_results.reduce((a, r) => a + (r.cost_usd || 0), 0),
        calls: P.node_results.filter((r) => r.status === "executed" && r.model).length });
    }
  }).then((final) => {
    usDone = true;
    raceTick(run, "us", { ms: performance.now() - t0, state: "finished", cls: "done" });
    return final;
  }, (e) => { usDone = true; raceTick(run, "us", { state: "did not finish", cls: "bad" }); throw e; }));
  if (compare) {
    const bp = baselinePayload(p);
    let bCost = 0, bCalls = 0;
    const tb = startClock(run, "them", () => themDone);
    tasks.push(stream("/route/stream?mode=baseline_strong", bp, (type, d) => {
      if (type === "node_finished" && d.status === "executed") {
        bCost += d.estimated_cost_usd || 0;
        if (d.model) bCalls += 1;
        raceTick(run, "them", { cost: bCost, calls: bCalls, state: `${d.type} finished` });
      } else if (type === "node_started") {
        raceTick(run, "them", { state: `${d.type} running` });
      }
    }).then((final) => {
      themDone = true;
      raceTick(run, "them", { ms: performance.now() - tb, state: "finished", cls: "done" });
      return final;
    }, (e) => { themDone = true; raceTick(run, "them", { state: "did not finish", cls: "bad" }); throw e; }));
  }
  const [us, them] = await Promise.allSettled(tasks);
  run.done = true;
  if (run.path) run.path.destroy();
  if (compare) {
    if (them.status === "fulfilled") { st.baseline = them.value; remember(them.value); }
    else { st.baseline = null; st.baselineError = errInfo(them.reason); }
  }
  if (us.status === "fulfilled") {
    st.result = us.value;
    remember(us.value);
    clear($("run-live"));
    await renderResult("final");
    app.announce("Finished. The answer is below.");
  } else {
    clear($("run-live"));
    showRunError(us.reason);
  }
  setBusy(false);
}

function baselinePayload(p) {
  const bp = { ...p };
  ["confidence_threshold", "budget_preset", "use_memory", "no_cache", "cost_penalty", "max_cost_usd", "deadline_ms"].forEach((k) => delete bp[k]);
  return bp;   // the fixed pipeline runs on the default budget and never uses routing memory (as the dashboard)
}

async function runBaseline(p, fresh) {
  const holder = $("compare-slot") || $("result");
  const bp = baselinePayload(p);
  if (fresh) bp.no_cache = true;
  const live = h("div", {}, routingLine("Running the fixed pipeline (retrieve → strong model)"));
  if (holder.id === "compare-slot") clear(holder).append(live); else holder.append(live);
  try {
    st.baseline = await stream("/route/stream?mode=baseline_strong", bp, () => {});
    st.baselineError = null;
    remember(st.baseline);
  } catch (e) {
    st.baseline = null;
    st.baselineError = errInfo(e);
  }
  live.remove();
  await renderResult("final");
}

function errInfo(e) {
  const card = (e && e.card) || {};
  return { kind: card.type || "unknown", message: card.detail || card.title || "", status: e && e.status, info: card };
}

function remember(body) {
  if (body && body.request_id && body.view_token) store.addRun(body.request_id, body.view_token);
}

function showRunError(e) {
  const card = e && e.card;
  if (card && card.type === "access_code_required") {
    setAccessCode("");
    showGate(hasAccessCode() ? "" : "That access code isn't right, or it's missing. The live preview, Benchmark, Traces and Ops pages work without one.");
  }
  const again = h("button", { class: "nr-btn", type: "button" }, "Try again");
  again.addEventListener("click", () => go({ compare: Boolean(st.last && st.last.compare) }));
  add(clear($("error-block")),
    h("div", { class: "nr-errhead" }, "■ THE REQUEST DID NOT COMPLETE · ANY EARLIER RESULT IS KEPT BELOW"),
    failCard(card), again);
  app.announce("The request did not complete.");
}

// ---------------------------------------------------------------- the finished run: chapters 01-07

async function renderResult(pathMode) {
  if (!st.result) return;
  let view;
  try {
    // the /route response doesn't echo the question: add what this page sent (as the dashboard's render_result)
    const sent = (st.last && st.last.payload) || {};
    const withInput = (r) => (r ? { ...r, input_text: r.input_text ?? sent.text ?? "", has_image: r.has_image ?? Boolean(sent.image_b64),
      has_audio: r.has_audio ?? Boolean(sent.audio_b64) } : r);
    view = await postJSON("/ui/result", { result: withInput(st.result), baseline: withInput(st.baseline),
      baseline_error: st.baselineError, can_retry: true });
  } catch (e) {
    add(clear($("result")), failCard(e && e.card));
    return;
  }
  if (st.resultPath) st.resultPath.destroy();
  const box = clear($("result"));
  const c = view.chapters;
  const order = ["request", "pathway", "answer", "why", "confidence"];
  const parts = {};
  for (const k of [...order, "compare", "details"]) {
    parts[k] = h("div", { "data-chapter": k });
    insertHTML(parts[k], c[k] || "");
  }
  order.forEach((k) => box.append(parts[k]));
  if (c.compare) {
    parts.compare.id = "compare-slot";
    box.append(parts.compare);
  } else {
    const slot = h("div", { id: "compare-slot", class: "nr-gap" });
    const btn = h("button", { class: "nr-btn", type: "button" }, "Compare with fixed pipeline");
    btn.addEventListener("click", () => go({ baselineOnly: true }));
    slot.append(h("div", { class: "nr-gap" }), btn);
    box.append(slot);
  }
  box.append(parts.details);
  const img = box.querySelector(".nr-reqimg");
  if (img && st.last && st.last.image) { img.src = st.last.image.url; img.hidden = false; }
  if (view.mock) app.setMockBanner(true);
  st.resultPath = new Pathway(box.querySelector(".nr-flow"), view.pathway, { mode: pathMode });
  const link = h("p", { class: "nr-meta" }, `TRACE ${view.request_id} · `,
    h("a", { href: `#traces/${view.request_id}` }, "open it on the Traces page"));
  parts.pathway.append(link);
  box.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", () => act(b.dataset.act)));
}

function act(what) {
  if (what === "run-fresh" || what === "fresh-us") go({ fresh: true });
  else if (what === "retry-route" || what === "retry-us") go();
  else if (what === "fresh-them") go({ baselineOnly: true, fresh: true });
  else if (what === "retry-them") go({ baselineOnly: true });
}

// ---------------------------------------------------------------- access code (DEMO_REQUIRE_ACCESS)

function showGate(msg) {
  show($("access-gate"), true);
  $("access-hint").textContent = msg || "";
  $("access-code").focus();
}

function initGate() {
  $("access-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = $("access-code").value.trim();
    $("access-code").value = "";
    if (!v) { $("access-hint").textContent = "Type the code first."; return; }
    setAccessCode(v);           // kept in this page's memory only: never stored, never shown
    show($("access-gate"), false);
    hint("Code set. It is checked when you press Route.");
  });
}

// ---------------------------------------------------------------- page

function onHealth(health) {
  const presets = health.budget_presets || ["normal"];
  st.defaultPreset = health.default_budget_preset || "normal";
  const seg = clear($("preset-seg"));
  for (const name of presets) {
    const b = h("button", { type: "button", "data-v": name, "aria-pressed": "false" }, name);
    b.addEventListener("click", () => { setPreset(name); schedulePreview(); });
    seg.append(b);
  }
  if (!presets.includes(st.preset)) st.preset = st.defaultPreset;
  setPreset(st.preset);
  const th = health.confidence_thresholds || {};
  if (st.defaultThreshold !== Number(th.default ?? 0.6)) {
    st.defaultThreshold = Number(th.default ?? 0.6);
    st.threshold = st.defaultThreshold;
    $("threshold").value = String(st.threshold);
  }
  updateThreshold(th);
  $("use-memory").checked = $("use-memory").dataset.touched ? $("use-memory").checked : health.memory_enabled !== false;
  const pd = health.public_demo || {};
  $("image-max").textContent = String(pd.max_image_mb || 3);
  $("limits-cap").textContent = pd.enabled
    ? `PUBLIC DEMO · QUESTIONS UP TO ${(pd.max_text_chars || 2000).toLocaleString("en-US")} CHARACTERS · IMAGES UP TO ${pd.max_image_mb || 3} MB · AUDIO UP TO 60 S / 5 MB` +
      (pd.client_per_minute ? ` · ${pd.client_per_minute} QUESTIONS PER MINUTE, ${pd.client_per_day} PER DAY PER VISITOR` : "")
    : "";
  $("prompt").maxLength = Math.min(pd.max_text_chars || 8000, 8000);
  const audioOn = Boolean(health.audio && health.audio.enabled);
  show($("audio-off"), !audioOn);
  $("rec-btn").disabled = !audioOn;
  $("audio-file").disabled = !audioOn;
  if (app.needsCode() && !hasAccessCode()) show($("access-gate"), true);
}

function updateThreshold(th) {
  $("threshold-val").textContent = st.threshold.toFixed(2);
  $("threshold-cap").textContent = `THRESHOLD ${st.threshold.toFixed(2)} · CONFIG DEFAULT ${th.default ?? "?"}, HIGH-RISK ${th.high_risk ?? "?"} (USED WHEN UNCHANGED)`;
}

export function init(theApp) {
  app = theApp;
  initGate();
  $("prompt").addEventListener("input", () => { st.needsImage = st.needsImage && Boolean(st.image); schedulePreview(); });
  $("prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); go(); }
  });
  $("go-route").addEventListener("click", () => go());
  $("go-compare").addEventListener("click", () => go({ compare: true }));
  $("image-file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setImage(f, f.name); });
  $("rm-image").addEventListener("click", () => { st.needsImage = false; removeImage(); });
  $("audio-file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setAudio(f, f.name); });
  $("rm-audio").addEventListener("click", () => removeAudio());
  $("rec-btn").addEventListener("click", toggleRecord);
  $("threshold").addEventListener("input", () => {
    st.threshold = Number($("threshold").value);
    updateThreshold((app.health && app.health.confidence_thresholds) || {});
  });
  $("use-memory").addEventListener("change", () => { $("use-memory").dataset.touched = "1"; });
  ["max-cost", "deadline"].forEach((id) => $(id).addEventListener("input", schedulePreview));
  // one popover open at a time; Escape or a click outside closes it
  const pops = Array.from(document.querySelectorAll(".nr-pop"));
  pops.forEach((p) => p.addEventListener("toggle", () => { if (p.open) pops.forEach((q) => { if (q !== p) q.open = false; }); }));
  document.addEventListener("click", (e) => pops.forEach((p) => { if (p.open && !p.contains(e.target)) p.open = false; }));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") pops.forEach((p) => { if (p.open) { p.open = false; p.querySelector("summary").focus(); } });
  });
  loadScenarios();
  app.onHealth(onHealth);
}

function showPage() {
  if (!st.result && !st.busy) show($("hero"), true);
}

export { showPage as show };
