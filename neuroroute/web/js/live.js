// LIVE page: type -> $0 preview (/plan/live) on every keystroke -> RUN streams the real run (/route/stream).

import { $, h, s, add, clear, show, fmt, tag, val, NODE_KIND, NODE_LABEL, debounce } from "./dom.js";
import { postJSON, stream, errorCard, hasAccessCode } from "./api.js";
import { Graph, describePlan } from "./graph.js";
import * as store from "./store.js";

const MAX_CHARS = 2000;
const TIERS = ["small", "medium", "strong"];
const LAMBDA_DECADES = 5;          // slider: lambda 100,000 (left, save money) ... 1 (right, accuracy first)

export const SAMPLES = {
  hi: { text: "hi" },
  math: { text: "what is 18% of 2,450?" },
  handbook: { text: "How many vacation days do employees get per year?" },
  risk: { text: "An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should HR do?" },
  image: { text: "Which quarter has the highest value in this bar chart, and what is that value?",
    image: "/samples/bar_chart.png" },
};

// What each estimator feature means, in plain words (feature names from neuroroute/analysis/estimator.py).
const FEATURES = {
  image: ["image", () => "An image is attached, so only the vision model may look at it."],
  math: ["calculation", (e) => `It contains a calculation (${e}), so the calculator is used.`],
  many_numbers: ["many numbers", (e) => `It has many numbers (${e}).`],
  multi_step: ["several steps", (e) => `It asks for several steps (${e}).`],
  multi_step_extra: ["several steps", () => "More than one kind of multi-step wording."],
  several_questions: ["several questions", (e) => `It asks more than one thing (${e}).`],
  high_stakes_domain: ["high-stakes topic", (e) => `It touches a high-stakes topic: ${e}.`],
  high_stakes_intent: ["asks for advice", (e) => `It asks for advice or a decision: ${e}.`],
  code: ["code", (e) => `It is about code (${e}).`],
  generative_task: ["writing task", (e) => `It asks to write or create something (${e}).`],
  ambiguity: ["vague", (e) => `It is vague or open-ended (${e}).`],
  retrieval: ["handbook match", () => "It matches the company handbook, so the handbook is searched first."],
  length: ["length", (e) => `It is long (${e}); length is only a weak signal.`],
};

let app;
let graph;
let graphAmended = null;
const st = {
  image: null,            // {dataUrl, url, name, size}
  audio: null,            // {b64, format, seconds, size, url}
  recorder: null,
  preview: null,
  previewText: "",
  previewCtl: null,
  previewSeq: 0,
  lambdaTouched: false,
  running: false,
  graphDirty: false,
  runCtl: null,
};

// ---------------------------------------------------------------- lambda (the learned router's cost penalty)

function lambdaFromSlider(t) {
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
  if (st.lambdaTouched) return roundLambda(lambdaFromSlider(Number($("k-lambda").value)));
  const L = st.preview && st.preview.learned;
  return L && typeof L.lambda === "number" ? L.lambda : null;
}

// argmax_t p_t - lambda * c_t; ties go to the cheaper tier, then the lower tier (as in router_model.choose_tier).
export function chooseTier(p, c, lam) {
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

// The rules that beat the learned choice (same reasons as router_model.guarded_tier, read from the server's reason).
function guardedChoice(L, lam) {
  const learned = chooseTier(L.p, L.c, lam);
  const reason = L.reason || "";
  if (reason.startsWith("high_risk")) return { tier: "strong", guard: reason };
  if (reason.startsWith("code task") && TIERS.indexOf(learned) < TIERS.indexOf(L.guarded_tier || "medium")) {
    return { tier: L.guarded_tier || "medium", guard: reason };
  }
  return { tier: learned, guard: null };
}

// ---------------------------------------------------------------- knobs

function knobs(report = true) {
  const out = {};
  const msgs = [];
  const preset = $("k-preset").value;
  if (preset) out.budget_preset = preset;
  const costRaw = $("k-cost").value.trim();
  if (costRaw) {
    const v = Number(costRaw);
    if (Number.isFinite(v) && v >= 0.0001 && v <= 0.01) out.max_cost_usd = v;
    else msgs.push("Max $ must be between 0.0001 and 0.01; it is ignored until then.");
  }
  const dlRaw = $("k-deadline").value.trim();
  if (dlRaw) {
    const v = Number(dlRaw);
    if (Number.isFinite(v) && v >= 1 && v <= 60) out.deadline_ms = Math.round(v * 1000);
    else msgs.push("The deadline must be between 1 and 60 seconds; it is ignored until then.");
  }
  if (st.lambdaTouched) out.lambda = currentLambda();
  if (report) $("knob-msg").textContent = msgs.join(" ");
  return out;
}

function updateLambdaLabel() {
  const lam = currentLambda();
  const L = st.preview && st.preview.learned;
  const policyV1 = !(L && L.used_for_routing);
  let text = lam === null ? "λ = preset" : `λ = ${fmt.int(lam)} per $`;
  if (!st.lambdaTouched && L && L.lambda_source) text += ` (${L.lambda_source})`;
  text += ". Low λ = pay more for accuracy.";
  if (policyV1) text += " This server routes with the v1 rules, so λ only moves the learned router's view.";
  $("k-lambda-val").textContent = text;
  show($("k-lambda-reset"), st.lambdaTouched);
}

// ---------------------------------------------------------------- preview ($0, every keystroke)

const schedulePreview = debounce(runPreview, 120);

async function runPreview() {
  if (st.previewCtl) st.previewCtl.abort();
  if (st.running) return;
  const text = $("q").value;
  if (!text.trim()) {
    st.previewSeq += 1;
    renderEmpty();
    return;
  }
  const ctl = new AbortController();
  st.previewCtl = ctl;
  const seq = ++st.previewSeq;
  try {
    const body = { text, has_image: Boolean(st.image), has_audio: Boolean(st.audio), ...knobs() };
    const res = await postJSON("/plan/live", body, { signal: ctl.signal });
    if (seq !== st.previewSeq || st.running) return;
    if (res.empty) {
      renderEmpty();
      return;
    }
    st.preview = res;
    st.previewText = text;
    renderPreview(res, text);
  } catch (e) {
    if (e && e.name === "AbortError") return;
    if (e && e.card && e.card.type === "too_fast") return;          // the next keystroke catches up
    if (seq !== st.previewSeq) return;
    clear($("xray-error")).append(errorCard(e, "The preview is free: nothing was sent to a model."));
  }
}

function renderEmpty() {
  st.preview = null;
  clear($("xray-error"));
  show($("xray-empty"), true);
  show($("free-tag"), false);
  show($("echo-wrap"), false);
  show($("card"), false);
  show($("card-empty"), true);
  if (!st.running) {
    freshGraph();
    clear($("graph-legend"));
  }
  updateLambdaLabel();
}

function freshGraph() {
  graph = new Graph($("graph-main"));
  st.graphDirty = false;
}

function renderLegend(g) {
  const names = { small: "small model", medium: "medium model", strong: "strong model", vision: "vision model",
    tool: "tool (handbook, calculator)", verify: "answer check", audio: "speech to text" };
  clear($("graph-legend")).append(...g.kinds().map((k) => h("span", { class: `k-${k}` }, names[k] || k)));
}

function renderPreview(res, text) {
  clear($("xray-error"));
  show($("xray-empty"), false);
  show($("free-tag"), res.model_calls_made === 0);
  if (st.graphDirty) freshGraph();
  graph.render(res.plan.nodes, res.plan.answer_node);
  renderLegend(graph);
  renderEcho(res, text);
  renderCard(res);
  if (!st.lambdaTouched && res.learned && typeof res.learned.lambda === "number") {
    $("k-lambda").value = String(sliderFromLambda(res.learned.lambda));
  }
  updateLambdaLabel();
}

function featureKind(name, res) {
  const types = new Set(res.plan.nodes.map((n) => n.type));
  const answer = res.plan.nodes.find((n) => n.id === res.plan.answer_node);
  const answerKind = answer ? NODE_KIND[answer.type] || "small" : "small";
  if (name === "retrieval" && types.has("retrieve")) return "tool";
  if ((name === "math" || name === "many_numbers") && types.has("calculator")) return "tool";
  if (name.startsWith("high_stakes") && types.has("verify")) return "verify";
  if (name === "image" && types.has("vision")) return "vision";
  return answerKind;
}

function renderEcho(res, text) {
  const cps = Array.from(text);               // spans count characters (code points), like Python
  const spans = [];
  for (const f of res.features || []) {
    for (const [a, b] of f.spans || []) spans.push({ a, b, f });
  }
  spans.sort((x, y) => x.a - y.a || y.b - x.b);
  const out = [];
  let pos = 0;
  for (const sp of spans) {
    if (sp.a < pos || sp.a >= cps.length) continue;               // overlapping: keep the first
    const b = Math.min(sp.b, cps.length);
    if (sp.a > pos) out.push(cps.slice(pos, sp.a).join(""));
    const name = (FEATURES[sp.f.name] || [sp.f.name])[0];
    const kind = featureKind(sp.f.name, res);
    out.push(h("mark", { class: `trig k-${kind}`, tabindex: "0",
      title: `${name} (${sp.f.name}, +${fmt.num(sp.f.weight)}) → ${kind === "tool" ? "a tool step" : kind}` },
      cps.slice(sp.a, b).join("")));
    pos = b;
  }
  if (pos < cps.length) out.push(cps.slice(pos).join(""));
  clear($("echo")).append(...out);
  show($("echo-wrap"), spans.length > 0);
}

function gauge(score) {
  const svg = $("gauge");
  const len = Math.PI * 50;
  clear(svg).append(
    s("path", { class: "g-track", d: "M10 62 A50 50 0 0 1 110 62" }),
    s("path", { class: "g-val", d: "M10 62 A50 50 0 0 1 110 62", "stroke-dasharray": len.toFixed(2),
      "stroke-dashoffset": (len * (1 - Math.max(0, Math.min(1, score)))).toFixed(2) }),
    s("text", { class: "g-num", x: 60, y: 60, "text-anchor": "middle" }, fmt.num(score)));
}

const CATEGORY = {
  trivial: "Trivial", simple: "Simple", moderate: "Moderate", complex: "Complex", high_risk: "High-risk",
};

function renderCard(res) {
  show($("card-empty"), false);
  show($("card"), true);
  gauge(res.score);
  $("cat").textContent = CATEGORY[res.category] || res.category;
  $("task").textContent = `difficulty score ${fmt.num(res.score)} of 1 · ${String(res.task_type || "").replace(/_/g, " ")}`;

  const ol = clear($("reasons"));
  const feats = [...(res.features || [])].sort((a, b) => b.weight - a.weight).slice(0, 4);
  if (!feats.length) ol.append(h("li", {}, "No difficulty signals: a plain, short question."));
  for (const f of feats) {
    const [, say] = FEATURES[f.name] || [f.name, (e) => `${f.name}: ${e}`];
    ol.append(h("li", {}, say(f.evidence || ""), " ", h("span", { class: "w" }, `+${fmt.num(f.weight)}`)));
  }
  ol.append(h("li", { class: "muted" }, describePlan(res.plan.nodes)));

  const est = res.estimate || {};
  const p = est.plan || {}, a = est.always_strong || {};
  const grid = clear($("estimate"));
  const saving = a.cost_usd > 0 ? 1 - p.cost_usd / a.cost_usd : null;
  grid.append(
    h("span", { class: "h" }, ""), h("span", { class: "h" }, "this plan"), h("span", { class: "h" }, "always-strong"),
    h("span", {}, "cost"), h("span", { class: "num" }, fmt.usd(p.cost_usd)), h("span", { class: "num" }, fmt.usd(a.cost_usd)),
    h("span", {}, "time"), h("span", { class: "num" }, fmt.ms(p.latency_p50_ms)), h("span", { class: "num" }, fmt.ms(a.latency_p50_ms)),
    h("span", {}, "model calls"), h("span", { class: "num" }, fmt.int(p.model_calls)), h("span", { class: "num" }, fmt.int(a.model_calls)),
  );
  const sum = saving === null ? "" : saving > 0.005 ? `About ${fmt.pct(saving, 0)} cheaper than always-strong`
    : saving < -0.005 ? `About ${fmt.pct(-saving, 0)} more than always-strong` : "About the same cost as always-strong";
  grid.append(h("span", { class: "small" }, ""), h("span", { class: "small" }, sum, " ", tag("estimated")),
    h("span", { class: "small muted" }, p.prices_known === false ? "some prices unknown" : ""));

  const bl = $("budget-line");
  bl.className = res.budget_feasible === false ? "small card amber" : "small";
  bl.textContent = res.budget_line || "";
  if (res.deadline_ok_estimated === false) {
    bl.append(h("br"), "The deadline may be too short for this plan (estimated).");
    bl.className = "small card amber";
  }
  renderLearned();
  $("notes-line").textContent = [res.memory_note, res.audio_note].filter(Boolean).join(" ");
}

function renderLearned() {
  const box = $("learned");
  const L = st.preview && st.preview.learned;
  clear(box);
  show(box, Boolean(L));
  if (!L) return;
  box.append(h("h3", { class: "label small-label" }, "Learned router"),
    h("p", { class: "small" }, L.used_for_routing
      ? "This server routes with the learned router (experimental)."
      : "Information only: this server routes with the v1 rules. This is what the experimental learned router would pick."));
  if (!L.applicable) {
    box.append(h("p", { class: "small muted" }, `Not applied to this question: ${L.reason}`));
    return;
  }
  const lam = currentLambda() === null ? L.lambda : currentLambda();
  const { tier, guard } = guardedChoice(L, lam);
  box.append(h("p", { class: "small" }, "P(correct) and cost per tier ", tag("estimated")));
  for (const t of TIERS) {
    const fill = h("div", { class: `k-${t}` });
    fill.style.width = `${Math.round((L.p[t] || 0) * 100)}%`;
    box.append(h("div", { class: t === tier ? "tier-row chosen" : "tier-row", "aria-current": t === tier ? "true" : null },
      h("span", {}, t), h("div", { class: "tier-bar" }, fill),
      h("span", { class: "num small" }, `${fmt.pct(L.p[t], 0)} · ${fmt.usd(L.c[t])}`)));
  }
  box.append(h("p", { class: "small" }, guard ? `Rule wins: ${guard}.` : `Picks ${tier} at λ = ${fmt.int(lam)} per $.`));
  box.append(h("p", { class: "small muted" }, L.note || ""));
  const nbs = L.neighbours || [];
  if (nbs.length) {
    box.append(h("h3", { class: "label small-label" }, "Similar past questions"),
      h("p", { class: "small muted" }, "Training questions; ✓/✗ = how each tier REALLY did on them ", tag("real")));
    for (const nb of nbs) {
      box.append(h("div", { class: "nb" },
        h("p", { class: "nb-q" }, nb.question),
        h("div", { class: "ticks" }, `similarity ${fmt.num(nb.similarity)} · `, ...TIERS.map((t) => {
          const o = (nb.outcomes || {})[t];
          if (!o) return h("span", {}, `${t} – `);
          return h("span", { class: o.correct ? "tick-ok" : "tick-no" }, `${t} ${o.correct ? "✓" : "✗"} `);
        }))));
    }
  }
}

// ---------------------------------------------------------------- image + voice

function attachMsg(text) {
  $("attach-msg").textContent = text || "";
}

function readDataURL(blob) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(new Error("read failed"));
    r.readAsDataURL(blob);
  });
}

async function setImage(file) {
  attachMsg("");
  const pd = (app.health && app.health.public_demo) || {};
  const maxMb = pd.max_image_mb || 3;
  if (!/^image\/(png|jpeg|webp|gif)$/.test(file.type)) {
    attachMsg("Please choose a PNG, JPEG, WebP or GIF image.");
    return;
  }
  if (file.size > maxMb * 1_000_000) {
    attachMsg(`That image is ${(file.size / 1_000_000).toFixed(1)} MB; the limit is ${maxMb} MB. Try a smaller or compressed image.`);
    return;
  }
  const vision = app.health && app.health.roles && app.health.roles.vision;
  if (vision && !vision.ready) {
    attachMsg("Images need the vision model, which isn't set up on this server. Text questions still work.");
    return;
  }
  let dataUrl;
  try {
    dataUrl = await readDataURL(file);
  } catch {
    attachMsg("The browser could not read that file. Try another image.");
    return;
  }
  removeImage(false);
  st.image = { dataUrl, url: URL.createObjectURL(file), name: file.name, size: file.size };
  $("img-thumb").src = st.image.url;
  $("img-meta").textContent = `${file.name} · ${(file.size / 1000).toFixed(0)} KB`;
  show($("img-preview"), true);
  schedulePreview();
}

function removeImage(refresh = true) {
  if (st.image) URL.revokeObjectURL(st.image.url);
  st.image = null;
  $("img-thumb").removeAttribute("src");
  show($("img-preview"), false);
  if (refresh) schedulePreview();
}

function audioFormat(mime) {
  if (/webm/.test(mime)) return "webm";
  if (/ogg/.test(mime)) return "ogg";
  if (/mp4|m4a|aac/.test(mime)) return "mp4";
  if (/mpeg|mp3/.test(mime)) return "mp3";
  if (/wav/.test(mime)) return "wav";
  return "webm";
}

async function toggleRecording() {
  if (st.recorder) {
    st.recorder.stop();
    return;
  }
  attachMsg("");
  const audio = (app.health && app.health.audio) || {};
  if (!audio.enabled) {
    attachMsg("Voice input isn't set up on this server. Type your question instead.");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
    attachMsg("This browser can't record audio here. Try Chrome, Edge or Firefox (the page must be https or localhost).");
    return;
  }
  let mic;
  try {
    mic = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    attachMsg("Microphone access was blocked. Allow it in the browser's address bar, then try again.");
    return;
  }
  const maxS = Math.min(60, audio.max_seconds || 60);
  const maxMb = audio.max_mb || 5;
  const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]
    .find((m) => window.MediaRecorder.isTypeSupported(m)) || "";
  const rec = new window.MediaRecorder(mic, mime ? { mimeType: mime } : {});
  const chunks = [];
  const t0 = performance.now();
  const btn = $("mic-btn");
  const tick = setInterval(() => {
    btn.textContent = `Stop recording (${Math.floor((performance.now() - t0) / 1000)} s of ${maxS} s)`;
  }, 250);
  const limit = setTimeout(() => rec.state !== "inactive" && rec.stop(), maxS * 1000);
  rec.ondataavailable = (e) => e.data && e.data.size && chunks.push(e.data);
  rec.onstop = async () => {
    clearInterval(tick);
    clearTimeout(limit);
    mic.getTracks().forEach((t) => t.stop());
    st.recorder = null;
    btn.textContent = "Record voice";
    btn.setAttribute("aria-pressed", "false");
    const seconds = Math.min(maxS, (performance.now() - t0) / 1000);
    const blob = new Blob(chunks, { type: rec.mimeType || mime || "audio/webm" });
    if (blob.size > maxMb * 1_000_000) {
      attachMsg(`The recording is ${(blob.size / 1_000_000).toFixed(1)} MB; the limit is ${maxMb} MB. Record a shorter one.`);
      return;
    }
    if (blob.size === 0) {
      attachMsg("Nothing was recorded. Check the microphone and try again.");
      return;
    }
    const dataUrl = await readDataURL(blob);
    removeAudio(false);
    st.audio = { b64: dataUrl.slice(dataUrl.indexOf(",") + 1), format: audioFormat(blob.type), seconds,
      size: blob.size, url: URL.createObjectURL(blob) };
    $("audio-player").src = st.audio.url;
    $("audio-meta").textContent = `${seconds.toFixed(0)} s recorded (${st.audio.format}). It is turned into text when you run.`;
    show($("audio-preview"), true);
    schedulePreview();
  };
  st.recorder = rec;
  btn.setAttribute("aria-pressed", "true");
  btn.textContent = `Stop recording (0 s of ${maxS} s)`;
  rec.start();
}

function removeAudio(refresh = true) {
  if (st.audio) URL.revokeObjectURL(st.audio.url);
  st.audio = null;
  $("audio-player").removeAttribute("src");
  show($("audio-preview"), false);
  if (refresh) schedulePreview();
}

async function useSample(key) {
  const sample = SAMPLES[key];
  if (!sample) return;
  $("q").value = sample.text;
  updateCount();
  removeAudio(false);
  removeImage(false);
  if (sample.image) {
    try {
      const resp = await fetch(sample.image);
      const blob = await resp.blob();
      await setImage(new File([blob], sample.image.split("/").pop(), { type: blob.type || "image/png" }));
    } catch {
      attachMsg("The sample image could not be loaded. Add your own image instead.");
    }
  }
  $("q").focus();
  schedulePreview();
}

function updateCount() {
  $("q-count").textContent = `${$("q").value.length} / ${$("q").getAttribute("maxlength") || MAX_CHARS}`;
}

// ---------------------------------------------------------------- run (/route/stream)

function announce(text) {
  $("announcer").textContent = text;
}

function nodeLines(d, kind) {
  const tok = (d.input_tokens || 0) + (d.output_tokens || 0);
  const r = d.reasoning_tokens ? ` (${fmt.int(d.reasoning_tokens)} reasoning)` : "";
  const model = d.model_label || d.model || "";
  const line2 = model ? model.replace(/^mock:/, "mock ") : (d.reason || "");
  const line3 = `${tok ? `${fmt.int(tok)} tok · ` : ""}${fmt.usd(d.estimated_cost_usd)} · ${fmt.ms(d.latency_ms)}`;
  const detail = [
    model ? `model: ${model}` : null,
    tok ? `tokens: ${fmt.int(d.input_tokens)} in, ${fmt.int(d.output_tokens)} out${r} (${kind})` : null,
    `cost: ${fmt.usd(d.estimated_cost_usd)} (${kind === "mock" ? "mock" : "estimated at reference prices"})`,
    `time: ${fmt.ms(d.latency_ms)} (${kind})`,
    d.reason ? `why: ${d.reason}` : null,
  ].filter(Boolean).join("\n");
  return { line2, line3, detail };
}

function logStep(text, cls) {
  $("step-log").append(h("li", { class: cls || null }, text));
}

function resetRunArea() {
  show($("run-area"), true);
  ["answer-box", "conf-box", "esc-card", "graph-amended-wrap", "stop-line", "trace-link"].forEach((id) => show($(id), false));
  clear($("step-log"));
  clear($("run-metrics"));
  clear($("run-error"));
  clear($("answer"));
  $("answer-note").textContent = "";
  $("run-state").textContent = "starting…";
  $("budget-text").textContent = "";
  $("budget-bar").style.width = "100%";
  $("budget-bar").classList.remove("low");
  graphAmended = null;
  show($("free-tag"), false);               // the graph now shows a real run, not the $0 preview
}

function updateBudget(ctx) {
  if (!ctx.maxCost) return;
  const left = Math.max(0, 1 - ctx.spent / ctx.maxCost);
  const bar = $("budget-bar");
  bar.style.width = `${(left * 100).toFixed(1)}%`;
  bar.classList.toggle("low", left < 0.25);
  clear($("budget-text")).append(`${fmt.usd(ctx.spent)} of ${fmt.usd(ctx.maxCost)} used`,
    tag(app.mock ? "mock" : "estimated"));
}

function showAmended(ctx, plan) {
  if (ctx.amendedId === plan.plan_id) return;          // drawn once, whichever event brings it first
  ctx.amendedId = plan.plan_id;
  show($("graph-amended-wrap"), true);
  graphAmended = new Graph($("graph-amended"));
  graphAmended.render(plan.nodes, plan.answer_node);
  graphAmended.setAll("pending");
  ctx.graph = graphAmended;
  ctx.answerNode = plan.answer_node;
  logStep(`Escalated: ${describePlan(plan.nodes)}`);
}

function onEvent(ctx, type, d) {
  const kind = app.runKind;
  switch (type) {
    case "run_started":
      $("run-state").textContent = d.cached ? "answered from the cache" : "running";
      break;
    case "analysis":
      ctx.transcribed = Boolean(d.transcribed);
      if (d.transcribed) logStep("Your recording was turned into text.");
      break;
    case "plan": {
      const plan = d.plan;
      if (plan.amends_plan_id) {
        showAmended(ctx, plan);
      } else {
        freshGraph();
        st.graphDirty = true;
        graph.render(plan.nodes, plan.answer_node);
        graph.setAll("pending");
        renderLegend(graph);
        ctx.graph = graph;
        ctx.maxCost = plan.budget && plan.budget.max_cost_usd;
        updateBudget(ctx);
        logStep(describePlan(plan.nodes));
      }
      ctx.answerNode = plan.answer_node;
      for (const n of plan.nodes) {
        if (n.type === "transcribe" && ctx.transcribed) ctx.graph.setState(n.id, "ok", { line2: "transcribed" });
      }
      break;
    }
    case "node_started":
      ctx.running.set(d.node_id, { start: performance.now(), graph: ctx.graph });
      ctx.graph.setState(d.node_id, "running", { line2: d.role ? `${d.role} model` : "", line3: "running · 0 ms" });
      break;
    case "node_finished": {
      const run = ctx.running.get(d.node_id);
      ctx.running.delete(d.node_id);
      const ok = d.status === "executed";
      const state = !ok ? "fail" : d.error_type ? "warn" : "ok";
      const lines = nodeLines(d, kind);
      (run ? run.graph : ctx.graph).setState(d.node_id, state, lines);
      ctx.spent += d.estimated_cost_usd || 0;
      updateBudget(ctx);
      const label = NODE_LABEL[d.type] || d.type;
      logStep(`${label}: ${ok ? "done" : "failed"} in ${fmt.ms(d.latency_ms)}` +
        (d.model_label ? ` · ${d.model_label}` : "") +
        ((d.input_tokens || d.output_tokens) ? ` · ${fmt.int(d.input_tokens)} in / ${fmt.int(d.output_tokens)} out tokens` : "") +
        (d.reasoning_tokens ? ` (${fmt.int(d.reasoning_tokens)} reasoning)` : "") +
        ` · ${fmt.usd(d.estimated_cost_usd)} [${kind === "mock" ? "mock" : "estimated $"}]` +
        (d.error_type ? ` · problem: ${d.error_type}` : ""), state);
      announce(`${label} ${ok ? "finished" : "failed"} in ${fmt.ms(d.latency_ms)}.`);
      if (d.node_id === ctx.answerNode && ok && d.output_summary) {
        show($("answer-box"), true);
        $("answer-note").textContent = "The answer step finished. First 200 characters below; the full answer " +
          "appears when the run ends.";
        $("answer").textContent = d.output_summary;
        announce("The answer step finished.");
      }
      break;
    }
    case "node_skipped":
      ctx.graph.setState(d.node_id, "skipped", { line2: "skipped", line3: "", detail: d.reason });
      logStep(`${NODE_LABEL[d.type] || d.type}: skipped (${d.reason})`, "skipped");
      break;
    case "confidence": {
      show($("conf-box"), true);
      const fill = $("conf-fill");
      fill.style.width = `${Math.round((d.score || 0) * 100)}%`;
      fill.classList.toggle("low", !d.accepted);
      $("conf-mark").style.left = `${Math.round((d.threshold || 0) * 100)}%`;
      const blocking = (d.blocking_failures || []).map((x) => String(x).replace(/_/g, " "));
      const failed = (d.failed_signals || []).map((x) => String(x).replace(/_/g, " "));
      const why = d.accepted ? "accepted"
        : d.score < d.threshold ? `below the bar, not accepted${failed.length ? ` (${failed.join(", ")})` : ""}`
          : `not accepted: a required check failed${blocking.length ? ` (${blocking.join(", ")})` : ""}`;
      clear($("conf-text")).append(`${fmt.num(d.score)} against the bar ${fmt.num(d.threshold)}: `, why,
        " · heuristic confidence (not a calibrated probability) ", tag(kind));
      break;
    }
    case "escalation_decision":
      if (d.escalate) {
        const card = clear($("esc-card"));
        add(card, h("p", { class: "card-title" }, "Escalation: trying once more, one step up"),
          h("p", {}, `Why: ${(d.failed_signals || []).map((x) => String(x).replace(/_/g, " ")).join(", ") || "the answer was not accepted"}.`),
          d.action ? h("p", {}, `Fix: ${d.action}.`) : null,
          d.estimate ? h("p", { class: "small" }, `The amended plan: ~${fmt.usd(d.estimate.cost_usd)}, ` +
            `${d.estimate.model_calls} model call(s) `, tag("estimated"), ` · ${d.reason || ""}`) : null);
        show(card, true);
        announce("Escalating to a stronger plan.");
        if (d.amended_plan) showAmended(ctx, d.amended_plan);
      } else if (d.affordable === false) {
        const card = clear($("esc-card"));
        add(card, h("p", { class: "card-title" }, "No escalation: the budget can't pay for it"),
          h("p", {}, d.reason || ""));
        show(card, true);
      }
      break;
    case "stop":
      $("stop-line").textContent = d.sentence || "";
      show($("stop-line"), Boolean(d.sentence));
      break;
    default:
      break;
  }
}

function renderFinal(ctx, f) {
  const kind = f.mock ? "mock" : "real";
  if (!ctx.answerNode && f.plan) {                         // cached: no live events, draw the stored plan
    freshGraph();
    st.graphDirty = true;
    graph.render(f.plan.nodes, f.plan.answer_node);
    renderLegend(graph);
    const byId = new Map((f.node_results || []).map((r) => [r.node_id, r]));
    for (const n of f.plan.nodes) {
      const r = byId.get(n.id);
      if (r) graph.setState(n.id, r.status === "skipped" ? "skipped" : r.status === "executed" ? "ok" : "fail",
        { line2: "from the cache", line3: "" });
    }
  }
  show($("answer-box"), true);
  $("answer").textContent = f.final_answer || "";
  const notes = [];
  if (f.cached) notes.push(`Answered from the cache (${(f.cache && f.cache.age_text) || "earlier"}): 0 model calls, $0.`);
  if (f.low_confidence) notes.push("Low confidence: treat this answer with care.");
  if (f.abstained) notes.push("NeuroRoute could not produce an answer it trusts.");
  $("answer-note").textContent = notes.join(" ");
  if (f.error_info) $("run-error").append(errorCard({ card: f.error_info }));
  if (f.stop_decision && f.stop_decision.sentence) {
    $("stop-line").textContent = f.stop_decision.sentence;
    show($("stop-line"), true);
  }
  const m = f.metrics || {};
  const om = f.cached ? f.original_metrics || {} : null;
  const metrics = clear($("run-metrics"));
  add(metrics,
    h("div", {}, "Time ", val(fmt.ms(m.total_latency_ms), kind), " · model calls ", val(fmt.int(m.model_calls), kind),
      " · tokens ", val(`${fmt.int(m.input_tokens)} in / ${fmt.int(m.output_tokens)} out`, kind),
      m.reasoning_tokens ? [" (", fmt.int(m.reasoning_tokens), " reasoning)"] : null),
    h("div", {}, "Cost ", val(fmt.usd(m.estimated_cost_usd), f.mock ? "mock" : "estimated"),
      " at reference prices · billed ", val(fmt.usd(m.billed_cost_usd), kind)),
    om ? h("div", { class: "muted" }, `The original run took ${fmt.ms(om.total_latency_ms)} and an estimated ` +
      `${fmt.usd(om.estimated_cost_usd)}.`) : null,
    (f.notes || []).length ? h("div", { class: "muted" }, "Notes: " + f.notes.map((n) => n.text).join(" · ")) : null);
  const saved = store.addRun(f.request_id, f.view_token);
  const link = $("trace-link");
  link.href = `#runs/${encodeURIComponent(f.request_id)}`;
  link.textContent = saved ? "Open the full trace →" : "Open the full trace → (this browser can't save it for later)";
  show(link, true);
  $("run-state").textContent = `finished in ${fmt.ms(m.total_latency_ms)}`;
  announce(`Answer ready. ${f.stop_decision ? f.stop_decision.sentence : ""}`);
}

async function run() {
  if (st.running) return;
  const text = $("q").value;
  if (!text.trim() && !st.image && !st.audio) {
    $("run-msg").textContent = "Type a question, add an image or record your voice first.";
    return;
  }
  if (st.image && !text.trim()) {
    $("run-msg").textContent = "Add a question about the image too.";
    return;
  }
  if (app.needsCode()) {
    app.askForCode("This demo needs an access code to run questions. The live preview stays free without one.");
    return;
  }
  $("run-msg").textContent = "";
  const body = { text, ...knobs() };
  if ($("k-nocache").checked) body.no_cache = true;
  if (st.image) body.image_b64 = st.image.dataUrl;
  if (st.audio) {
    body.audio_b64 = st.audio.b64;
    body.audio_format = st.audio.format;
  }
  schedulePreview.cancel();
  if (st.previewCtl) st.previewCtl.abort();
  st.running = true;
  const btn = $("run-btn");
  btn.disabled = true;
  btn.firstChild.textContent = "Running… ";
  resetRunArea();
  const ctx = { spent: 0, maxCost: null, answerNode: null, graph, running: new Map(), transcribed: false };
  const ticker = setInterval(() => {
    const now = performance.now();
    for (const [id, r] of ctx.running) r.graph.setState(id, "running", { line3: `running · ${fmt.ms(now - r.start)}` });
  }, 100);
  const ctl = new AbortController();
  st.runCtl = ctl;
  try {
    const final = await stream("/route/stream?mode=adaptive", body, (type, d) => onEvent(ctx, type, d),
      { signal: ctl.signal });
    renderFinal(ctx, final);
  } catch (e) {
    if (!(e && e.name === "AbortError")) {
      for (const [id, r] of ctx.running) r.graph.setState(id, "fail", { line3: "stopped" });
      $("run-state").textContent = "stopped";
      let extra = null;
      if (e && e.card && e.card.type === "access_code_required") {
        extra = hasAccessCode() ? "The code you typed was not accepted. Check it under Settings (top right)."
          : "Open Settings (top right) to type the code.";
      }
      $("run-error").append(errorCard(e, extra));
      announce(`The run stopped: ${(e && e.card && e.card.title) || "error"}`);
    }
  } finally {
    clearInterval(ticker);
    ctx.running.clear();
    st.running = false;
    st.runCtl = null;
    btn.disabled = false;
    btn.firstChild.textContent = "Run ";
  }
}

// ---------------------------------------------------------------- setup

function onHealth(health) {
  const pd = health.public_demo || {};
  const max = Math.min(MAX_CHARS, pd.max_text_chars || MAX_CHARS);
  $("q").setAttribute("maxlength", String(max));
  $("race-q").setAttribute("maxlength", String(max));
  updateCount();
  const sel = clear($("k-preset"));
  for (const p of health.budget_presets || []) {
    sel.append(h("option", { value: p, selected: p === health.default_budget_preset ? true : null },
      p === health.default_budget_preset ? `${p} (default)` : p));
  }
  const audio = health.audio || {};
  const mic = $("mic-btn");
  mic.disabled = !audio.enabled;
  mic.title = audio.enabled ? `Up to ${Math.min(60, audio.max_seconds || 60)} s` : "Voice input isn't set up on this server";
  schedulePreview();
}

export function init(a) {
  app = a;
  freshGraph();
  const q = $("q");
  q.addEventListener("input", () => {
    updateCount();
    schedulePreview();
  });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      run();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("page-live").hidden && e.target !== q
        && !(e.target && e.target.closest && e.target.closest("dialog, #page-race"))) {
      e.preventDefault();
      run();
    }
  });
  $("run-btn").addEventListener("click", run);
  $("img-input").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (f) setImage(f);
  });
  $("img-remove").addEventListener("click", () => removeImage());
  $("mic-btn").addEventListener("click", toggleRecording);
  $("audio-remove").addEventListener("click", () => removeAudio());
  $("samples").addEventListener("click", (e) => {
    const b = e.target.closest("[data-sample]");
    if (b) useSample(b.getAttribute("data-sample"));
  });
  for (const id of ["k-preset", "k-cost", "k-deadline", "k-nocache"]) $(id).addEventListener("input", schedulePreview);
  $("k-lambda").addEventListener("input", () => {
    st.lambdaTouched = true;
    updateLambdaLabel();
    renderLearned();                   // the highlighted tier moves at once; the preview catches up
    schedulePreview();
  });
  $("k-lambda-reset").addEventListener("click", () => {
    st.lambdaTouched = false;
    updateLambdaLabel();
    schedulePreview();
  });
  updateLambdaLabel();
  app.onHealth(onHealth);
}
