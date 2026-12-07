// localStorage holds ONLY three things: this browser's run ids, their view tokens, and the theme choice.
// Never question text, answers or the access code. Every access is wrapped in try/catch: private windows and
// strict privacy settings can block storage, and the page must keep working without it.

const THEME_KEY = "neuroroute.theme";
const RUNS_KEY = "neuroroute.runs";
const MAX_RUNS = 50;
const ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const TOKEN_RE = /^[A-Za-z0-9_-]{8,64}$/;

export function getTheme() {
  try {
    const v = window.localStorage.getItem(THEME_KEY);
    return v === "light" || v === "dark" ? v : null;
  } catch {
    return null;
  }
}

export function setTheme(v) {
  try {
    if (v === "light" || v === "dark") window.localStorage.setItem(THEME_KEY, v);
    else window.localStorage.removeItem(THEME_KEY);
  } catch {
    /* storage blocked: the choice lasts until the page is closed */
  }
}

export function getRuns() {
  try {
    const raw = JSON.parse(window.localStorage.getItem(RUNS_KEY) || "[]");
    if (!Array.isArray(raw)) return [];
    return raw.filter((r) => r && ID_RE.test(r.id) && TOKEN_RE.test(r.token)).map((r) => ({ id: r.id, token: r.token }));
  } catch {
    return [];
  }
}

export function addRun(id, token) {
  if (!ID_RE.test(id || "") || !TOKEN_RE.test(token || "")) return false;
  try {
    const runs = [{ id, token }, ...getRuns().filter((r) => r.id !== id)].slice(0, MAX_RUNS);
    window.localStorage.setItem(RUNS_KEY, JSON.stringify(runs));
    return true;
  } catch {
    return false;
  }
}

export function removeRun(id) {
  try {
    window.localStorage.setItem(RUNS_KEY, JSON.stringify(getRuns().filter((r) => r.id !== id)));
  } catch {
    /* ignore */
  }
}

export function clearRuns() {
  try {
    window.localStorage.removeItem(RUNS_KEY);
  } catch {
    /* ignore */
  }
}

export function tokenFor(id) {
  const r = getRuns().find((x) => x.id === id);
  return r ? r.token : null;
}
