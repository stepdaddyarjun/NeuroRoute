# Deploy (Render free tier)

The live site, <https://neuroroute-final.onrender.com>, is one free Render web service described in
[`render.yaml`](../render.yaml), a Render "Blueprint". There is no `.env` file on the host: every setting comes
from `render.yaml`, and the two keys are typed into the Render dashboard.

## What render.yaml sets up

| setting | value |
|---|---|
| service | `neuroroute-final`, web, plan `free`, runtime `python` |
| branch | `final` (pushing to `final` redeploys the live site) |
| build | `pip install -r requirements.txt` |
| start | `python scripts/start_hosted.py` |
| health check | `/health` |
| Python | `PYTHON_VERSION=3.12.6` |
| secrets | `GROQ_API_KEY`, `GEMINI_API_KEY` (`sync: false`, no value in the file) |

With `NEUROROUTE_UI=console`, `scripts/start_hosted.py` starts **one process**: uvicorn on `0.0.0.0:$PORT`, serving
the API and the web console together. There is no Streamlit on this service.

## Steps

1. Push the repository to GitHub. `.env` is git-ignored and never pushed.
2. Sign in at <https://render.com>. The GitHub sign-in is easiest.
3. Click **New** -> **Blueprint** and pick this repository. Allow Render to see it if asked.
4. Render reads `render.yaml` and shows the service `neuroroute-final`, plan **Free**, branch `final`.
5. Render asks for the two secrets. Paste `GROQ_API_KEY` and `GEMINI_API_KEY` from your `.env`.
6. Click **Apply** and wait for the build. Installing the packages takes a few minutes the first time. The log
   shows `[start_hosted] starting the API + web console on 0.0.0.0:...` and the service turns **Live**.
7. Open the URL Render shows. `/health` should report real mode, never a key.

## Environment variables

`render.yaml` copies `.env.example` with these differences:

- `NEUROROUTE_MOCK=false`: real calls.
- `STRONG_LLM_REASONING_EFFORT=high`, as in the final-1 benchmark. `.env.example` uses `medium`; see
  [RESULTS.md](RESULTS.md#model-ladder-and-pricing-assumptions).
- `NEUROROUTE_FALLBACK=true` and Gemini `*_FALLBACK_*` backups (`gemini-3-flash-preview`) for every chat role. They
  are used only when Groq is busy or down. Voice (AUDIO) has no backup.
- Public-demo settings:
  - `NEUROROUTE_PUBLIC_DEMO=true`: shared limits and smaller inputs. See
    [OPERATIONS.md](OPERATIONS.md#public-demo-limits).
  - `NEUROROUTE_UI=console`: one process, as above.
  - `NEUROROUTE_PUBLIC_API=true`: the API faces the internet directly, with per-client limits.
  - `NEUROROUTE_TRUST_PROXY=true`: Render's proxy is trusted, so the visitor is the first `X-Forwarded-For`
    value.
- `DEMO_REQUIRE_ACCESS=false`: an open demo. The hackathon is online, so judges cannot be sent a code privately.
  To require a code, set it to `true` and add a `DEMO_ACCESS_CODE` secret in the Render dashboard.
- `GROQ_RPM=25`, `GEMINI_RPM=10`: client-side throttle per provider.

Empty settings from `.env.example`, such as `OPENAI_COMPATIBLE_*`, are left out: unset and empty mean the same.

## Good to know

- **Sleeping.** A free service sleeps after 15 minutes with no visitors. The next visitor waits about a minute while
  it wakes up. 750 free hours per month cover one service running all month.
- **Files reset.** The host's disk is wiped on every restart, redeploy and sleep. Traces, routing memory and the
  demo's request counts start empty again. The benchmark pages are not affected: their files are in the repository.
- **Logs.** Render dashboard -> the service -> **Logs**. Lines starting with `[start_hosted]` come from the start
  script, which prints names, ports and exit codes, never values. Keys are never printed.
- **Change a setting.** Render dashboard -> service -> **Environment** -> edit -> **Save changes**. The service
  restarts. Changing `render.yaml` on `final` and pushing also works.
- **Cost.** Every question on the live site uses your free Groq tier.

## Rehearse it locally

The same single-process setup on your own computer, in mock mode ($0, no calls):

```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; $env:NEUROROUTE_PUBLIC_DEMO="true"; $env:NEUROROUTE_UI="console"; $env:NEUROROUTE_PUBLIC_API="true"; $env:DEMO_REQUIRE_ACCESS="true"; $env:DEMO_ACCESS_CODE="pick-one"; $env:PORT="8601"; .\.venv\Scripts\python.exe scripts\start_hosted.py
```

Then open <http://localhost:8601>. Ctrl+C stops it. This command also turns the access code on, so you can test that
path.

## Streamlit mode (the v1 layout)

Without `NEUROROUTE_UI`, `scripts/start_hosted.py` runs the original two-process layout: the API on
`127.0.0.1:8000`, private, and the Streamlit dashboard on the public port. If either process stops, it stops the
other so the host restarts the service. The v1 submission was hosted this way. To try it locally (mock, no calls):

```powershell
$env:NEUROROUTE_MOCK = "true"; $env:PORT = "8601"; .\.venv\Scripts\python.exe scripts\start_hosted.py
```

Then open <http://localhost:8601>. Ctrl+C stops both processes. In this mode the dashboard shows "Waking up the
demo server..." until the API is up, then opens by itself.
