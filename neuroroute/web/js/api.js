// Talking to the NeuroRoute API (same origin). Errors always become a plain-English card
// {title, explanation, what_to_try}: the API already sends one; network problems get one here. Never a stack trace.

import { h } from "./dom.js";

let accessCode = "";

export function setAccessCode(code) {
  accessCode = (code || "").trim();
}

export function hasAccessCode() {
  return accessCode.length > 0;
}

export class ApiError extends Error {
  constructor(card, status = 0) {
    super(card.title || "Request failed");
    this.card = card;
    this.status = status;
  }
}

const OFFLINE_CARD = {
  type: "api_unreachable",
  title: "Can't reach the NeuroRoute server.",
  explanation: "The page could not connect. The free server may be waking up (this takes about a minute), or your " +
    "connection dropped.",
  what_to_try: "Wait a moment, then try again. Reload the page if it keeps happening.",
};

const STREAM_CLOSED_CARD = {
  type: "stream_closed",
  title: "The live connection closed before the run finished.",
  explanation: "The server stopped sending updates. The run may still have finished and been saved.",
  what_to_try: "Look under My runs in a moment, or run the question again.",
};

function headers(json) {
  const out = { Accept: json ? "application/json" : "text/event-stream" };
  if (json !== null) out["Content-Type"] = "application/json";
  if (accessCode) out["X-Demo-Code"] = accessCode;
  return out;
}

async function errorFrom(resp) {
  let body = null;
  try {
    body = await resp.json();
  } catch {
    body = null;
  }
  if (body && body.title) return new ApiError(body, resp.status);
  return new ApiError({
    type: "http_" + resp.status,
    title: resp.status >= 500 ? "The server had a problem." : "The server refused this request.",
    explanation: `It answered with status ${resp.status}.`,
    what_to_try: "Try again in a moment.",
  }, resp.status);
}

async function send(path, opts) {
  let resp;
  try {
    resp = await fetch(path, { credentials: "same-origin", cache: "no-store", ...opts });
  } catch (e) {
    if (e && e.name === "AbortError") throw e;
    throw new ApiError(OFFLINE_CARD, 0);
  }
  if (!resp.ok) throw await errorFrom(resp);
  return resp;
}

export async function getJSON(path, { signal } = {}) {
  const resp = await send(path, { method: "GET", headers: { Accept: "application/json" }, signal });
  return resp.json();
}

export async function postJSON(path, body, { signal } = {}) {
  const resp = await send(path, { method: "POST", headers: headers(true), body: JSON.stringify(body), signal });
  return resp.json();
}

// POST + Server-Sent Events (EventSource can only GET). onEvent(type, data) for every event; resolves with the
// `final` event's data, rejects with ApiError on an `error` event, a refused request or a connection that ends early.
// Final Prompt 7: send a file's text as the request body (the traffic replay). The file never leaves this request.
export async function postText(path, text, contentType, { signal } = {}) {
  const hdrs = { Accept: "application/json", "Content-Type": contentType };
  if (accessCode) hdrs["X-Demo-Code"] = accessCode;
  const resp = await send(path, { method: "POST", headers: hdrs, body: text, signal });
  return resp.json();
}

export async function stream(path, body, onEvent, { signal } = {}) {
  const resp = await send(path, { method: "POST", headers: headers(false), body: JSON.stringify(body), signal });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (e) {
      if (e && e.name === "AbortError") throw e;
      throw new ApiError(STREAM_CLOSED_CARD, 0);
    }
    if (chunk.done) break;
    buf += decoder.decode(chunk.value, { stream: true }).replace(/\r\n/g, "\n");
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      let type = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue;                 // heartbeat comment
        if (line.startsWith("event:")) type = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (!data.length) continue;
      let parsed;
      try {
        parsed = JSON.parse(data.join("\n"));
      } catch {
        continue;
      }
      onEvent(type, parsed);
      if (type === "final") return parsed;
      if (type === "error") throw new ApiError(parsed, parsed.status_code || 0);
    }
  }
  throw new ApiError(STREAM_CLOSED_CARD, 0);
}

// The card for any error. `extra` = an optional line of what to do next on this page.
export function errorCard(err, extra) {
  const card = err && err.card ? err.card : {
    title: "Something unexpected went wrong in this page.",
    explanation: "The browser could not finish the step.",
    what_to_try: "Reload the page and try again.",
  };
  return h("div", { class: "card error", role: "alert" },
    h("p", { class: "card-title" }, card.title || "Something went wrong."),
    card.explanation ? h("p", {}, card.explanation) : null,
    card.what_to_try ? h("p", {}, h("strong", {}, "What to do: "), card.what_to_try) : null,
    extra ? h("p", { class: "small" }, extra) : null);
}
