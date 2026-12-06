"""NeuroRoute dashboard entry point.

  .\\.venv\\Scripts\\python.exe -m streamlit run dashboard\\app.py

Talks to the FastAPI server over HTTP only (NEUROROUTE_API_URL, default http://127.0.0.1:8000).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import api_client, viewmodel as vm  # noqa: E402
from dashboard.components import ui  # noqa: E402
from dashboard.views import benchmark, route, traces  # noqa: E402

st.set_page_config(page_title="NeuroRoute", layout="wide", initial_sidebar_state="collapsed")

# Night mode: kept in session state and mirrored in the URL (?theme=dark) so a reload keeps it.
if "theme" not in st.session_state:
    st.session_state.theme = "dark" if st.query_params.get("theme") == "dark" else "light"


def _toggle_theme() -> None:
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
    if st.session_state.theme == "dark":
        st.query_params["theme"] = "dark"
    elif "theme" in st.query_params:
        del st.query_params["theme"]


ui.inject_theme()

# Keep widget values when the user switches views (Streamlit drops state of widgets that are not on screen).
for _k in ("prompt", "preset", "threshold", "bench_run", "bench_mode", "bench_cat", "bench_outcome", "bench_esc",
           "bench_case", "trace_q", "trace_sel"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]

client = api_client.get_client()
health, health_error = None, None
try:
    health = client.health()
except api_client.ApiError as exc:
    health_error = exc.message
if health is not None:      # Session 3: wait longer than the API's worst case (retries, backup, escalation)
    client.route_timeout = vm.route_timeout(health)

ctx = {"client": client, "health": health, "health_error": health_error, "models": vm.role_models(health)}

pages = {
    "route": st.Page(lambda: route.render(ctx), title="Route", url_path="route", default=True),
    "benchmark": st.Page(lambda: benchmark.render(ctx), title="Benchmark", url_path="benchmark"),
    "traces": st.Page(lambda: traces.render(ctx), title="Traces", url_path="traces"),
}
current = st.navigation(list(pages.values()), position="hidden")
# The banner marks mock data ON SCREEN: on the Route view that is a mock API or a mock result. The Benchmark
# and Traces views show their own banner for a mock run / mock trace (their data does not depend on the API mode).
ctx["mock_banner"] = current.url_path == pages["route"].url_path and bool(
    (health or {}).get("mock") or (st.session_state.get("result") or {}).get("mock"))


def top_bar() -> None:
    with st.container(key="nr_topbar", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.html(ui.brand_html(), width="content")
        with st.container(key="nr_nav", horizontal=True, vertical_alignment="center", width="content", gap="small"):
            for name, page in pages.items():
                on = page.url_path == current.url_path
                with st.container(key=f"nr_navlink_{'on' if on else 'off'}_{name}", width="content"):
                    st.page_link(page, label=name.upper())
            if health is not None:
                mode = "MOCK" if health.get("mock") else "REAL"
                chip = (f'<span class="nr-chip"><span class="nr-dot"></span>API ONLINE'
                        f'<span class="tag {mode.lower()}">{mode}</span></span>')
            else:
                chip = '<span class="nr-chip"><span class="nr-dot off"></span>API OFFLINE</span>'
            st.html(chip, width="content")
            with st.container(key="nr_theme", width="content"):
                dark = ui.current_theme() == "dark"
                st.button("☀ Day" if dark else "☾ Night", key="theme_toggle", on_click=_toggle_theme,
                          help="Switch between day and night mode")


top_bar()
if ctx["mock_banner"]:
    st.html('<div class="nr-mockbar">■ MOCK MODE: simulated outputs, excluded from benchmark claims</div>')

current.run()
