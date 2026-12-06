"""VIEW 1 - ROUTE: input, then the result told as numbered chapters 01..07."""
from __future__ import annotations

import base64
import hmac
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard import viewmodel as vm
from dashboard.api_client import START_COMMAND, ApiError
from dashboard.components import ui
from dashboard.components.flow import build_pathway

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "images"
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "gif"]
# Session 2: voice input. Same list and limit as config/settings.yaml (the API checks again and has the last word).
AUDIO_TYPES = ["mp3", "wav", "m4a", "ogg", "webm", "flac", "mp4", "mpeg", "mpga"]
AUDIO_MAX_BYTES = 5_000_000
AUDIO_MIME = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3",
              "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/webm": "webm",
              "audio/flac": "flac", "video/mp4": "mp4", "video/webm": "webm"}


# Session 3, public demo: the per-visitor soft cap and the optional access code live in the DASHBOARD's environment
# (the access code is never sent to the API or shown).
# Session 4: NEUROROUTE_PUBLIC_DEMO too, so the dashboard knows it is the public link even while the API is down.
DASHBOARD_ENV = ("DEMO_SESSION_LIMIT", "DEMO_ACCESS_CODE", "NEUROROUTE_PUBLIC_DEMO")


def dashboard_env(name: str) -> str | None:
    """One of DASHBOARD_ENV: the process environment first (the host), else the repo's .env. Only these names are
    read from .env (never the API keys); NEUROROUTE_SKIP_DOTENV=1 skips .env."""
    assert name in DASHBOARD_ENV
    value = os.environ.get(name)
    if value is None and os.environ.get("NEUROROUTE_SKIP_DOTENV", "").strip().lower() not in ("1", "true", "yes"):
        from dotenv import dotenv_values
        path = ROOT / ".env"
        value = dotenv_values(path).get(name) if path.is_file() else None
    return value


def session_limit() -> int:
    try:
        return max(1, int(dashboard_env("DEMO_SESSION_LIMIT") or vm.DEFAULT_SESSION_LIMIT))
    except ValueError:
        return vm.DEFAULT_SESSION_LIMIT


def access_code() -> str:
    return (dashboard_env("DEMO_ACCESS_CODE") or "").strip()


def public_host() -> bool:
    """NEUROROUTE_PUBLIC_DEMO from the dashboard's own environment (used only while /health can't say)."""
    return (dashboard_env("NEUROROUTE_PUBLIC_DEMO") or "").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------- demo scenarios (read from the P4 script)

def scenarios() -> list[dict[str, Any]]:
    """The demo requests of scripts/demo_scenarios.py, never retyped here."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.demo_scenarios import SCENARIOS
    by_name = {name: text for name, text, _, _ in SCENARIOS if text}
    handbook = by_name.get("handbook (2 docs)", "")
    return [{"name": name, "text": text or handbook, "image": image, "preset": preset}
            for name, text, image, preset in SCENARIOS]


# ---------------------------------------------------------------- state helpers

def _ss() -> Any:
    return st.session_state


def _default_threshold(health: dict | None) -> float:
    th = (health or {}).get("confidence_thresholds") or {}
    return float(th.get("default", 0.6))


def _init_state(health: dict | None) -> None:
    ss = _ss()
    ss.setdefault("prompt", "")
    ss.setdefault("image", None)          # {"name", "bytes"}
    ss.setdefault("uploader_n", 0)
    ss.setdefault("audio", None)          # {"name", "bytes", "format"} (Session 2)
    ss.setdefault("audio_n", 0)
    ss.setdefault("preset", (health or {}).get("default_budget_preset", "normal"))
    if "threshold" not in ss:
        ss.threshold = _default_threshold(health)
    for k in ("pending", "result", "result_req", "baseline", "error", "baseline_error", "hint"):
        ss.setdefault(k, None)
    ss.setdefault("needs_image", False)
    ss.setdefault("pending_baseline", False)
    ss.setdefault("use_memory", bool((health or {}).get("memory_enabled", True)))   # P12 toggle, default on
    # Session 3: public demo. The API says whether this is the public link; the visitor's own request ids (for the
    # Traces view) and the times of their routed requests (the soft cap) are kept for this browser session only.
    ss.public_demo = vm.demo_view(health)["public"]
    ss.setdefault("my_ids", [])
    ss.setdefault("demo_times", [])
    ss.setdefault("demo_unlocked", False)


def _session_ok(need: int) -> bool:
    """Public demo only: may this visitor send `need` more model-calling requests (Compare = 2)? If not, the
    session_limit card is shown and nothing is sent. Counted at click time."""
    ss = _ss()
    if not ss.get("public_demo"):
        return True
    now = time.time()
    view = vm.session_limit_view(ss.get("demo_times") or [], now=now, limit=session_limit(), need=need)
    if view is not None:
        ss.error = {"kind": "session_limit", "message": view["raw"], "status": None, "info": None, "view": view}
        return False
    ss.demo_times = [*(ss.get("demo_times") or []), *([now] * need)]
    return True


def _remember(result: dict | None) -> None:
    """Keep this browser session's request ids: in the public demo, Traces shows only these."""
    rid = (result or {}).get("request_id")
    if rid and rid not in _ss().my_ids:
        _ss().my_ids.append(rid)

def _pick_scenario(sc: dict[str, Any], default_preset: str) -> None:
    ss = _ss()
    ss.prompt = sc["text"]
    ss.preset = sc["preset"] or default_preset
    ss.hint = None
    ss.needs_image = bool(sc["image"])
    if sc["image"]:
        path = IMAGES / sc["image"]
        ss.image = {"name": sc["image"], "bytes": path.read_bytes()} if path.exists() else None
        if not path.exists():
            ss.hint = f"The scenario image data/images/{sc['image']} is missing. Run scripts/make_test_images.py."
    else:
        ss.image = None
        ss.uploader_n += 1


def _uploaded(key: str) -> None:
    f = _ss().get(key)
    if f is not None:
        _ss().image = {"name": f.name, "bytes": f.getvalue()}
        _ss().hint = None


def _remove_image() -> None:
    ss = _ss()
    ss.image = None
    ss.uploader_n += 1


def audio_format(name: str | None, mime: str | None) -> str | None:
    """'question.MP3' -> 'mp3'; a recording with no usable name -> from its type (st.audio_input gives audio/wav)."""
    ext = (name or "").rsplit(".", 1)[-1].lower() if "." in (name or "") else ""
    if ext in AUDIO_TYPES:
        return ext
    return AUDIO_MIME.get((mime or "").split(";")[0].strip().lower())


AUDIO_CLEARED_HINT = ("Previous question cleared, so your recording is sent on its own. You can still type extra "
                      "context to send with it.")


def _audio_added(key: str) -> None:
    """A recording (st.audio_input) or an uploaded file. Too large -> the plain card, no request is sent."""
    ss = _ss()
    f = ss.get(key)
    if f is None:
        return
    data = f.getvalue()
    if len(data) > AUDIO_MAX_BYTES:
        ss.audio = None
        ss.audio_n += 1
        ss.error = {"kind": "http", "status": None, "info": {"type": "audio_too_large"},
                    "message": f"the recording is {len(data):,} bytes; the limit is {AUDIO_MAX_BYTES:,} (5 MB)"}
        return
    ss.audio = {"name": getattr(f, "name", "") or "recording.wav", "bytes": data,
                "format": audio_format(getattr(f, "name", ""), getattr(f, "type", "")) or "wav"}
    ss.hint = None
    # Session 4 fix: typed text + transcript are sent together, so a question left in the box from the LAST request
    # would be glued onto the recording ("who is elon musk" + "what day is it today"). Clear it when it was already
    # sent; text typed since then is kept as extra context.
    sent = (ss.get("last_pending") or {}).get("text")
    typed = (ss.get("prompt") or "").strip()
    if typed and sent and typed == sent.strip():
        ss.prompt = ""
        ss.hint = AUDIO_CLEARED_HINT


def _remove_audio() -> None:
    ss = _ss()
    ss.audio = None
    ss.audio_n += 1


def _submit(compare: bool, health: dict | None) -> None:
    ss = _ss()
    text = (ss.prompt or "").strip()
    ss.hint = None
    if not text and not ss.image and not ss.get("audio"):
        ss.hint = "Type a question, attach an image or record a question first."
        return
    if ss.needs_image and not ss.image:
        ss.hint = "This scenario asks about an image: attach one with [ + IMAGE ] or pick the scenario again."
        return
    if not _session_ok(2 if compare else 1):
        return
    payload: dict[str, Any] = {"text": text, "budget_preset": ss.preset, "use_memory": bool(ss.use_memory)}
    if ss.image:
        payload["image_b64"] = base64.b64encode(ss.image["bytes"]).decode("ascii")
    if ss.get("audio"):
        payload["audio_b64"] = base64.b64encode(ss.audio["bytes"]).decode("ascii")
        payload["audio_format"] = ss.audio["format"]
    if abs(float(ss.threshold) - _default_threshold(health)) > 1e-9:
        payload["confidence_threshold"] = round(float(ss.threshold), 2)
    ss.pending = {"payload": payload, "text": text, "image": ss.image, "audio": ss.get("audio"), "compare": compare}
    ss.error = None


def _retry() -> None:
    ss = _ss()
    if ss.get("last_pending"):
        if not _session_ok(2 if ss.last_pending.get("compare") else 1):
            return
        ss.pending = ss.last_pending
        ss.error = None


def _retry_route_only(no_cache: bool = False) -> None:
    """Try again (or Run fresh) for the NeuroRoute side only: the fixed-pipeline result, if any, is kept."""
    ss = _ss()
    last = ss.get("last_pending")
    if not last:
        return
    if not _session_ok(1):
        return
    payload = dict(last["payload"])
    if no_cache:
        payload["no_cache"] = True
    ss.pending = {**last, "payload": payload, "compare": False, "keep_baseline": True}
    ss.error = None


def _run_fresh_baseline() -> None:
    if not _session_ok(1):
        return
    _ss().pending_baseline = "fresh"
    _ss().baseline_error = None


def _busy() -> bool:
    """A request is waiting to run: the Route and Compare buttons are disabled (no double-click)."""
    ss = _ss()
    return bool(ss.get("pending") or ss.get("pending_baseline"))


def _ask_baseline() -> None:
    if not _session_ok(1):
        return
    _ss().pending_baseline = True
    _ss().baseline_error = None


# ---------------------------------------------------------------- input area

TIER_COLOR = {"small": "c-small", "medium": "c-medium", "strong": "c-strong", "vision": "c-vision", "tool": "c-tool",
              "audio": "c-audio",
              "verify": "c-verify", "ok": "c-ok", "warn": "c-warn", "esc": "c-esc", "stage": "ink"}


def _swatch(tier: str) -> str:
    return f'<b class="sw" style="background:var(--{TIER_COLOR.get(tier, "c-tool")})"></b>'


def _hero() -> None:
    theme = ui.current_theme()
    steps = "".join(f'<span>{s}</span>' + ('<span class="arrow">→</span>' if i < 4 else "")
                    for i, s in enumerate(["Estimate", "Plan", "Execute", "Check", "Escalate"]))
    st.html(f'<div class="nr-heroblock nr-fade"><div>'
            '<span class="nr-kicker">Adaptive inference router</span>'
            '<h1 class="nr-hero">Every input gets <em>its own pathway.</em></h1>'
            '<p class="nr-lede">NeuroRoute <b>estimates</b> how hard a request is, <b>plans</b> a small graph of '
            'models and tools, <b>checks</b> its confidence and <b>escalates</b> only when it must.</p>'
            f'<div class="nr-steps">{steps}</div></div>'
            '<div class="nr-art"><div class="bar"><i style="background:#FF5F57"></i><i style="background:#FEBC2E"></i>'
            '<i style="background:#28C840"></i><span class="t">neuroroute.route(x)</span></div>'
            f'<img src="{ui.hero_art(theme)}" alt="animated network: the router sends each input to one of three '
            'model tiers">'
            '<div class="foot"><span><b style="background:var(--c-small)"></b>small</span>'
            '<span><b style="background:var(--c-medium)"></b>medium</span>'
            '<span><b style="background:var(--c-strong)"></b>strong</span>'
            '<span class="r">the three model tiers</span></div></div></div>')


def _offline(message: str) -> None:
    st.html('<div class="nr-sec first"><div class="nr-kick"><span class="n">!!</span><span class="k">API OFFLINE</span>'
            '<span class="r"></span></div></div>')
    ui.failure_card(vm.error_view("api_unreachable", message), retry_key="retry_health", on_retry=lambda: None)
    st.html('<div class="nr-caption">To start it locally (second terminal, repo root):</div>')
    ui.mono_block(START_COMMAND)


def _input_area(health: dict) -> None:
    ss = _ss()
    with st.container(key="nr_input"):
        st.text_area("Request", key="prompt", placeholder="Ask anything…", label_visibility="collapsed",
                     height=104)
    with st.container(key="nr_controls", horizontal=True, vertical_alignment="center", gap="small"):
        if ss.image:
            st.image(ss.image["bytes"], width=44)
            st.button("× Remove image", key="rm_image", type="tertiary", on_click=_remove_image)
        else:
            with st.popover("+ Image"):
                key = f"uploader_{ss.uploader_n}"
                st.file_uploader("Image (PNG, JPG, WEBP, GIF · max 3 MB)", type=IMAGE_TYPES, key=key,
                                 on_change=_uploaded, args=(key,))
        if ss.get("audio"):
            st.audio(ss.audio["bytes"], format=f"audio/{ss.audio['format']}", width=220)
            st.button("× Remove audio", key="rm_audio", type="tertiary", on_click=_remove_audio)
        else:
            with st.popover("+ Audio"):
                rec = f"recorder_{ss.audio_n}"
                st.audio_input("Record a question", key=rec, on_change=_audio_added, args=(rec,))
                up = f"audio_upload_{ss.audio_n}"
                st.file_uploader("Or upload (MP3, WAV, M4A, OGG, WEBM, FLAC, MP4 · max 5 MB, 60 s)", type=AUDIO_TYPES,
                                 key=up, on_change=_audio_added, args=(up,))
        with st.popover("Settings"):
            presets = health.get("budget_presets") or ["normal"]
            st.segmented_control("Budget preset", presets, key="preset", required=True)
            st.slider("Confidence threshold", 0.30, 0.95, step=0.05, key="threshold", format="%.2f")
            th = health.get("confidence_thresholds") or {}
            st.html(f'<div class="nr-caption">THRESHOLD {float(ss.threshold):.2f} · CONFIG DEFAULT '
                    f'{th.get("default", "?")}, HIGH-RISK {th.get("high_risk", "?")} (USED WHEN UNCHANGED)</div>')
            st.toggle("Use routing memory", key="use_memory")
            st.html('<div class="nr-caption">ON: SIMILAR PAST REQUESTS MAY MOVE THE STARTING TIER ONE STEP, AND THIS '
                    'REQUEST IS REMEMBERED. OFF: NEITHER READ NOR WRITTEN.</div>')
        st.space("stretch")
        st.button("Compare with fixed pipeline", key="go_compare", on_click=_submit, args=(True, health),
                  disabled=_busy())
        st.button("Route →", key="go_route", type="primary", on_click=_submit, args=(False, health),
                  disabled=_busy())
    if ss.get("public_demo"):
        limit = vm.demo_view(health)["max_text_chars"] or 2000
        st.html(f'<div class="nr-caption">PUBLIC DEMO · QUESTIONS UP TO {limit:,} CHARACTERS · IMAGES UP TO 3 MB · '
                f'AUDIO UP TO 60 S / 5 MB · {session_limit()} QUESTIONS PER VISITOR PER 10 MIN</div>')
    if ss.hint:
        ui.hint(ss.hint)
    default_preset = health.get("default_budget_preset", "normal")
    with st.container(key="nr_chips", horizontal=True, vertical_alignment="center", gap="small"):
        st.html('<span class="nr-label accent">Try →</span>', width="content")
        for i, sc in enumerate(scenarios()):
            st.button(sc["name"].upper(), key=f"chip_{i}", on_click=_pick_scenario, args=(sc, default_preset))


def _run_pending(client: Any) -> None:
    ss = _ss()
    pend = ss.pending
    if not pend:
        return
    ss.pending = None
    ss.last_pending = pend
    slot = st.empty()
    slot.html(ui.routing_line(_stage(client, pend)))
    try:
        res = vm.normalize(client.route(pend["payload"]))
        _remember(res)
        res["input_text"] = pend["text"]
        ss.result, ss.result_req = res, pend
        if not pend.get("keep_baseline"):
            ss.baseline, ss.baseline_error = None, None
        ss.pending_baseline = bool(pend.get("compare"))
    except ApiError as exc:
        ss.error = exc.as_dict()
    finally:
        slot.empty()
    st.rerun()       # draw the page again with the buttons enabled (they were disabled while this ran)


def _stage(client: Any, pend: dict) -> str:
    """'Routing… calling the strong model', from the /plan dry run (no model call). Any problem -> 'Routing'."""
    payload = pend["payload"]
    if payload.get("audio_b64"):
        return vm.stage_text(None, has_audio=True)
    plan = getattr(client, "plan", None)
    if plan is None:
        return "Routing"
    try:
        return vm.stage_text(plan({k: v for k, v in payload.items() if k != "no_cache"}))
    except ApiError:
        return "Routing"


def _status_strip(health: dict | None) -> None:
    """API reachable, REAL or MOCK, and each provider OK / busy / not configured (never a key)."""
    ss = _ss()
    recent = (((ss.get("error") or {}).get("info") or {}).get("type")
              or ((ss.get("result") or {}).get("error_info") or {}).get("type"))
    items = vm.status_strip(health, {"kind": recent} if recent else None)
    st.html('<div class="nr-status">' + "".join(
        f'<span>{ui.esc(i["label"])} <b class="{i["tone"]}">{ui.esc(i["value"])}</b></span>' for i in items)
        + "</div>")


def _error_block() -> None:
    err = _ss().error
    if not err:
        return
    st.html('<div class="nr-errhead">■ THE REQUEST DID NOT COMPLETE · ANY EARLIER RESULT IS KEPT BELOW</div>')
    ui.failure_card(vm.api_error_view(err), retry_key="retry", on_retry=_retry)


# ---------------------------------------------------------------- result chapters

def _mime(data: bytes) -> str:
    if data[:4] == bytes([0x89, 0x50, 0x4E, 0x47]):
        return "image/png"
    if data[:3] == bytes([0xFF, 0xD8, 0xFF]):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    return "application/octet-stream"


def _request_section(res: dict, req: dict | None) -> None:
    ui.section(1, "Request", "", first=True)
    tv = vm.title_view(res.get("input_text") or "")
    img = (req or {}).get("image")
    pic = ""
    if img:
        b64 = base64.b64encode(img["bytes"]).decode("ascii")
        pic = f'<img src="data:{_mime(img["bytes"])};base64,{b64}" alt="attached image">'
    audio = vm.audio_view(res)
    empty = "(voice question)" if audio else "(image only)"
    st.html(f'<div class="nr-req"><h2 class="nr-title{" italic" if tv["question"] else ""}">'
            f'{ui.esc(tv["text"] or empty)}</h2>{pic}</div>')
    if (heard := vm.heard_line(res)) is not None:      # exactly what the router received from the recording
        st.html(f'<div class="nr-heard">{ui.esc(heard)}</div>')
    ev = vm.final_evaluation(res)
    cx = res.get("complexity") or {}
    a_type, _ = vm.answer_model(res)
    meters = {"COMPLEXITY": {"value": cx.get("score"), "color": TIER_COLOR.get(vm.TIER.get(a_type, ""), "accent")},
              "CONFIDENCE": {"value": res.get("confidence"), "tick": (ev or {}).get("threshold"),
                             "color": "c-warn" if res.get("low_confidence") else "c-ok"}}
    metrics = vm.metric_strip(res)
    for m in metrics:
        if m["label"] == "CONFIDENCE" and res.get("low_confidence"):
            m["tone"] = "warn"
        if m["label"] == "ESCALATIONS" and res.get("escalation_count"):
            m["tone"] = "warn"
    ui.metric_strip(metrics, meters)


def _pathway_section(res: dict, models: dict) -> None:
    ui.section(2, "Pathway", vm.pathway_headline(res))
    doc, height = build_pathway(res, models, ui.current_theme())
    st.iframe(doc, height=height)      # fixed height computed from the layout: never clipped, never a gap


def _answer_section(res: dict, can_retry: bool = False) -> None:
    a_type, a_model = vm.answer_model(res)
    av = vm.answer_view(res)
    ui.section(3, "Answer", vm.answer_headline(res))
    if av["failure"]:
        with st.container(key="nr_answer_card_warn"):
            if av["mock"]:
                st.html('<div class="nr-anshead"><span class="nr-pill warn">MOCK OUTPUT</span></div>')
            ui.failure_card(av["failure"], retry_key="retry_answer" if can_retry else None, on_retry=_retry_route_only)
        return
    tier = vm.TIER.get(a_type, "tool")
    key = "nr_answer_card_warn" if av["warning"] else f"nr_answer_card_{tier if tier in TIER_COLOR else 'small'}"
    with st.container(key=key):
        pills = [f'<span class="nr-pill">{_swatch(tier)}{ui.esc(vm.TIER_LABEL.get(a_type, a_type or "model"))}</span>']
        if a_model:
            pills.append(f'<span class="nr-pill quiet">{ui.esc(a_model)}</span>')
        if res.get("escalation_count"):
            pills.append('<span class="nr-pill warn">after 1 escalation</span>')
        pills.append(ui.tag_pills(av["tags"]))      # cached, retried, backup model, not verified, ...
        if av["mock"]:
            pills.append('<span class="nr-pill warn">MOCK OUTPUT</span>')
        head = '<div class="nr-anshead">' + "".join(pills) + "</div>"
        for line in av.get("notes") or []:
            cls = "nr-notice" if line.startswith("Backup used") else "nr-caption"
            head += f'<div class="{cls}">{ui.esc(line)}</div>'
        if av["warning"]:
            head += f'<div class="nr-warn">▲ {ui.esc(av["warning"])}</div>'
        st.html(head)
        if av["cached"] and can_retry:
            st.button("Run fresh", key="run_fresh", on_click=_retry_route_only, args=(True,), disabled=_busy(),
                      help="Ask the models again instead of reusing the cached answer")
        st.markdown(av["text"])
        if av["tools"]:
            st.html('<div class="nr-tools">' + "".join(f'<div class="nr-tool">{ui.esc(t)}</div>' for t in av["tools"])
                    + "</div>")


def _why_section(res: dict, models: dict) -> None:
    cards = vm.why_cards(res, models)
    if not cards:
        return
    ui.section(4, "Why this path", {"lead": "Why it took ", "emph": "this path", "tail": ""})
    out = []
    for i, c in enumerate(cards):
        tone = TIER_COLOR.get(c["tone"], "accent")
        body = f'<p>{ui.esc(c["text"])}</p>' if c["text"] else ""
        for it in c["items"]:
            rule = f'<div class="rule"><span>RULE · </span>{ui.esc(it["rule"])}</div>' if it.get("rule") else ""
            body += f'<div class="item"><div class="t">{ui.esc(it["title"])}</div><p>{ui.esc(it["text"])}</p>{rule}</div>'
        rule = f'<div class="rule"><span>RULE · </span>{ui.esc(c["rule"])}</div>' if c.get("rule") else ""
        sub = f'<div class="sub">{ui.esc(c["sub"])}</div>' if c.get("sub") else ""
        out.append(f'<div class="nr-card" style="--tone:var(--{tone});animation-delay:{i * 90}ms">'
                   f'<div class="stripe"></div><div class="in"><div class="kk"><b></b>{ui.esc(c["kicker"])}</div>'
                   f'<h3>{ui.esc(c["headline"])}</h3>{sub}{body}{rule}</div></div>')
    st.html('<div class="nr-cards">' + "".join(out) + "</div>")


def _confidence_section(res: dict) -> None:
    cv = vm.confidence_view(res)
    if not cv:
        return
    ui.section(5, "Confidence", vm.confidence_headline(cv))
    score, thr = cv["score"] or 0.0, cv["threshold"] or 0.0
    ring_col = "var(--c-ok)" if cv["accepted"] else "var(--c-warn)"
    verdict = ('<span class="nr-pill ok">ACCEPTED</span>' if cv["accepted"]
               else '<span class="nr-pill warn">NOT ACCEPTED</span>')
    ring = (f'<div class="nr-ringbox"><div class="nr-ring"><div class="donut" style="--p:{score:.4f};--rc:{ring_col}">'
            f'</div><b class="tick" style="transform:rotate({thr * 360:.1f}deg)" title="threshold {thr:.2f}"></b>'
            f'<div class="mid"><span class="score"{ui.count_attrs(score, 2)}>{score:.2f}</span>'
            f'<span class="of">THRESHOLD {thr:.2f}</span></div></div>{verdict}</div>')
    rows = []
    for e in cv["earlier"]:
        rows.append(f'<div class="nr-earlier"><b>FIRST ATTEMPT · {e["score"]:.2f}</b> · {ui.esc(e["reason"])}</div>')
    for i, s in enumerate(cv["signals"]):
        v = s["value"] or 0.0
        failed = s["passed"] is False
        flag = ""
        if failed:
            flag = f'<span class="flag">{"BLOCKING · " if s["blocking"] else ""}FAILED</span>'
        rows.append(f'<div class="nr-sig{" fail" if failed else ""}" style="animation-delay:{i * 50}ms">'
                    f'<span class="nm">{ui.esc(s["name"])}{flag}</span>'
                    f'<div class="track"><i class="nr-grow" style="width:{v * 100:.1f}%;animation-delay:{i * 50}ms"></i></div>'
                    f'<span class="v">{v:.2f} <small>× {s["weight"]:g}</small></span>'
                    f'<span class="dt">{ui.esc(s["detail"])}</span></div>')
    na = ""
    if cv["not_applicable"]:
        na = ('<div class="nr-na"><span class="lbl">NOT APPLICABLE HERE ·</span>'
              + "".join(f'<span class="nr-pill quiet">{ui.esc(n)}</span>' for n in cv["not_applicable"]) + "</div>")
    st.html(f'<div class="nr-conf">{ring}<div><div class="nr-sigs">{"".join(rows)}</div>{na}'
            f'<p class="nr-note" style="margin:18px 0 0 0">Heuristic confidence, not a calibrated probability.</p>'
            f'<div class="nr-caption" style="margin-top:4px">{ui.esc(cv["reason"])}</div></div></div>'
            + ui.COUNT_UP_JS, unsafe_allow_javascript=True)


def _model_chips(r: dict) -> str:
    seen, chips = set(), []
    for x in r.get("node_results") or []:
        if x["status"] == "executed" and x.get("model"):
            name = vm.model_label(x)
            if (name, x["type"]) in seen:
                continue
            seen.add((name, x["type"]))
            chips.append(f'<span class="nr-pill">{_swatch(vm.TIER.get(x["type"], "tool"))}{ui.esc(name)}'
                         f'<span style="opacity:.6">{ui.esc(x["type"])}</span></span>')
    return "".join(chips) or '<span class="nr-pill quiet">no model answered</span>'


def _contender(r: dict, us: bool) -> str:
    m = vm.run_metrics(r)          # a cached side shows its ORIGINAL run's numbers, never $0 / instant
    who = 'Neuro<em>Route</em>' if us else "Fixed pipeline"
    how = (f"adaptive · {((r.get('plan') or {}).get('budget') or {}).get('preset', '?')} budget" if us
           else "always retrieve → strong model")
    if r.get("cached"):
        how += f" · CACHED: original run from {vm.cache_age(r)} ago"
    if vm.is_failed(r):
        how += " · DID NOT ANSWER"
    return (f'<div class="nr-contender{" us" if us else ""}"><div class="who">{who}</div>'
            f'<div class="how">{ui.esc(how)}</div><div class="chips">{_model_chips(r)}</div><div class="big">'
            f'<div><span>LATENCY</span><strong>{ui.esc(vm.fmt_ms(m.get("total_latency_ms")))}</strong></div>'
            f'<div><span>EST. COST</span><strong>{ui.esc(vm.fmt_usd(m.get("estimated_cost_usd")))}</strong></div>'
            f'<div><span>MODEL CALLS</span><strong>{ui.esc(vm.fmt_int(m.get("model_calls")))}</strong></div>'
            f'</div></div>')


def _compare_section(res: dict, client: Any) -> None:
    ss = _ss()
    if not (ss.baseline or ss.pending_baseline or ss.baseline_error):
        st.html('<div style="margin-top:44px"></div>')
        st.button("Compare with fixed pipeline", key="go_compare_under", on_click=_ask_baseline, disabled=_busy())
        return
    if ss.pending_baseline:
        fresh = ss.pending_baseline == "fresh"
        ss.pending_baseline = False
        slot = st.empty()
        slot.html(ui.routing_line("Running the fixed pipeline (retrieve → strong model)"))
        try:
            payload = dict((ss.result_req or {}).get("payload") or {"text": res.get("input_text", "")})
            payload.pop("confidence_threshold", None)
            payload.pop("budget_preset", None)       # the fixed pipeline runs on the default budget
            payload.pop("use_memory", None)          # baselines never use routing memory
            payload.pop("no_cache", None)
            if fresh:
                payload["no_cache"] = True
            ss.baseline = vm.normalize(client.baseline(payload, "baseline_strong"))
            _remember(ss.baseline)
            ss.baseline_error = None
        except ApiError as exc:
            ss.baseline, ss.baseline_error = None, exc.as_dict()
        finally:
            slot.empty()
        st.rerun()       # buttons were disabled while the fixed pipeline ran
    if ss.baseline_error and not ss.baseline:
        fv = vm.api_error_view(ss.baseline_error) or vm.error_view("unknown")
        ui.section(6, "Versus the fixed pipeline", {"lead": "The fixed pipeline did not run: ", "emph": fv["title"],
                                                    "tail": ""})
        ui.failure_card(fv, retry_key="retry_baseline", on_retry=_ask_baseline)
        return
    base = ss.baseline
    ui.section(6, "Versus the fixed pipeline", vm.compare_headline(res, base))
    rows = []
    for i, r in enumerate(vm.compare_rows(res, base)):
        cls = "nr-delta better" if r["better"] else "nr-delta"
        rows.append(f'<div class="nr-row"><span class="lbl">{r["label"]}</span><div class="bars">'
                    f'<div class="b us"><span class="who">NR</span><div class="tr"><i class="nr-grow" '
                    f'style="width:{r["a_frac"] * 100:.1f}%;animation-delay:{i * 70}ms"></i></div>'
                    f'<span class="num">{ui.esc(r["a_text"])}</span></div>'
                    f'<div class="b them"><span class="who">FIXED</span><div class="tr"><i class="nr-grow" '
                    f'style="width:{r["b_frac"] * 100:.1f}%;animation-delay:{i * 70 + 40}ms"></i></div>'
                    f'<span class="num">{ui.esc(r["b_text"])}</span></div></div>'
                    f'<span class="{cls}">{ui.esc(r["delta"])}</span></div>')
    fair = vm.like_for_like_note(res, base)       # a backup model answered a side: say so above the numbers
    st.html((f'<div class="nr-notice">{ui.esc(fair)}</div>' if fair else "")
            + f'<div class="nr-vs">{_contender(res, True)}{_contender(base, False)}</div>'
            f'<div class="nr-cmp">{"".join(rows)}</div>'
            '<div class="nr-caption">Fixed pipeline = always retrieve → strong model, default budget. '
            'Green = NeuroRoute lower; outlined = same or higher. Cost = estimated cost at reference prices.</div>')
    with st.container(key="nr_compare_answers"):
        st.html('<div class="nr-label" style="margin:26px 0 10px 0">The two answers, side by side</div>')
        c1, c2 = st.columns(2, gap="medium")
        sides = ((c1, "NEUROROUTE", res, "us", _retry_route_only, (), (True,)),
                 (c2, "FIXED PIPELINE", base, "them", _ask_baseline, (), None))
        for col, label, r, k, again, args, fresh_args in sides:
            with col, st.container(key=f"nr_cmp_ans_{k}"):
                pills = f'<span class="nr-pill">{label}</span>'
                fv = vm.failure_view(r)
                backup = None if fv else vm.backup_notice(r)
                if not fv:
                    pills += ui.tag_pills([t for t in vm.answer_tags(r)
                                           if not (backup and t["type"] == "fallback_used")])
                st.html(f'<div class="nr-anshead">{pills}</div>'
                        + (f'<div class="nr-notice">{ui.esc(backup)}</div>' if backup else ""))
                if fv:      # never a bare "No answer.": say WHICH side failed and why, with its own Try again
                    st.html(f'<div class="nr-label">{"NeuroRoute" if k == "us" else "The fixed pipeline"} did '
                            'not answer</div>')
                    ui.failure_card(fv, retry_key=f"retry_cmp_{k}", on_retry=again, args=args, compact=True)
                else:
                    if r.get("cached"):
                        if k == "us":
                            st.button("Run fresh", key="run_fresh_us", on_click=_retry_route_only, args=fresh_args,
                                      disabled=_busy())
                        else:
                            st.button("Run fresh", key="run_fresh_them", on_click=_run_fresh_baseline,
                                      disabled=_busy())
                    st.markdown(vm.CITATION.sub(lambda m: f"`[{m.group(1)}]`", r.get("final_answer") or ""))


def _details_section(res: dict) -> None:
    ui.section(7, "Node details", {"lead": "Every node, ", "emph": "every token", "tail": ""})
    rows = vm.node_rows(res)
    num = {"tokens in", "tokens out", "latency ms", "est. cost $"}
    head = "".join(f'<th class="{"num" if c in num else ""}">{ui.esc(c)}</th>' for c in rows[0]) if rows else ""
    body = []
    for r in rows:
        cells = []
        for c, v in r.items():
            if c == "type":
                cells.append(f'<td>{_swatch(vm.TIER.get(v, "tool"))}{ui.esc(v)}</td>')
            elif c == "status":
                cells.append(f'<td><span class="nr-st {ui.esc(v)}">{ui.esc(v)}</span></td>')
            elif c == "est. cost $":
                cells.append(f'<td class="num">{v:.6f}</td>')
            elif c == "latency ms":
                cells.append(f'<td class="num">{v:,.1f}</td>')
            elif c in num:
                cells.append(f'<td class="num">{v:,}</td>')
            else:
                cells.append(f'<td>{ui.esc(v)}</td>')
        body.append(f'<tr class="{"esc" if r["plan"] == "escalation" else ""}">' + "".join(cells) + "</tr>")
    st.html(f'<div class="nr-tablewrap"><table class="nr-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')
    st.html('<div style="height:14px"></div>')
    with st.expander("Raw plan JSON"):
        plans = {"plan": res.get("plan") or {}}
        if res.get("amended_plan"):
            plans["amended_plan (escalation)"] = res["amended_plan"]
        st.html(f'<pre class="nr-json">{ui.esc(json.dumps(plans, indent=2, ensure_ascii=False))}</pre>')


def render_result(res: dict, models: dict, req: dict | None = None, client: Any = None) -> None:
    """Chapters 01-07. Reused by the Traces view (client=None hides the compare chapter)."""
    _request_section(res, req)
    _pathway_section(res, models)
    _answer_section(res, can_retry=client is not None)
    _why_section(res, models)
    _confidence_section(res)
    if client is not None:
        _compare_section(res, client)
    _details_section(res)


# ---------------------------------------------------------------- access code (optional, Session 3)

def _unlock() -> None:
    ss = _ss()
    typed = (ss.get("access_code_input") or "").strip()
    if typed and hmac.compare_digest(typed.encode(), access_code().encode()):
        ss.demo_unlocked, ss.hint = True, None
    else:
        ss.hint = "That access code isn't right. The Benchmark and Traces pages work without one."
    ss.access_code_input = ""


def _access_gate() -> None:
    """DEMO_ACCESS_CODE is set: ask for it once per browser session before routing. Benchmark stays open."""
    st.html('<div style="margin-top:22px"></div><p class="nr-body">This demo asks for an access code before it '
            'routes questions. The Benchmark page is open to everyone.</p>')
    with st.container(key="nr_access", horizontal=True, vertical_alignment="bottom", gap="small"):
        st.text_input("Access code", key="access_code_input", type="password")
        st.button("Unlock", key="unlock", type="primary", on_click=_unlock)
    if _ss().hint:
        ui.hint(_ss().hint)


# ---------------------------------------------------------------- page

def render(ctx: dict[str, Any]) -> None:
    health, client = ctx.get("health"), ctx["client"]
    _init_state(health)
    ss = _ss()
    if ss.result is None and ss.pending is None:
        _hero()
    if health is None:
        _offline(ctx.get("health_error") or "")
    _status_strip(health)
    if health is not None and access_code() and not ss.demo_unlocked:
        _access_gate()
    elif health is not None:
        st.html('<div style="margin-top:22px"></div>')
        _input_area(health)
        _run_pending(client)
        _error_block()
    if ss.result:
        render_result(ss.result, ctx.get("models") or {}, ss.result_req, client if health else None)
