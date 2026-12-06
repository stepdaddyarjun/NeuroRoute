"""Day-1 smoke test: one tiny call per model role, to check that every model name works.

Examples (PowerShell, repo root):
  .\\.venv\\Scripts\\python.exe scripts\\smoke_test_models.py
  .\\.venv\\Scripts\\python.exe scripts\\smoke_test_models.py --roles small,strong
  .\\.venv\\Scripts\\python.exe scripts\\smoke_test_models.py --try medium=qwen/qwen3-32b --try verifier=openai/gpt-oss-120b
  .\\.venv\\Scripts\\python.exe scripts\\smoke_test_models.py --try vision=gemini:gemini-2.5-flash
  .\\.venv\\Scripts\\python.exe scripts\\smoke_test_models.py --list-models groq

Step 1 lists the model ids of every provider that has a key (GET /models, free).
Step 2 sends one tiny chat call per role with the role's reasoning effort (*_REASONING_EFFORT) and its configured
output limit (config/settings.yaml); text roles get a one-line arithmetic question (so the effort shows up as
reasoning tokens), VISION gets a generated red-square image. The table shows effort, reasoning tokens (when the
provider reports them) and whether the reply was cut off (TRUNCATED).
Cost: 5 chat calls (one per role), each roughly 50-1500 tokens, plus 1 free model-list request per provider with a
key. On free tiers that is $0.
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.adapters.base import build_messages  # noqa: E402
from neuroroute.adapters.factory import create_adapter  # noqa: E402
from neuroroute.core.config import (PROVIDER_SPECS, UNSET_MODEL, ConfigError, ProviderConfig,  # noqa: E402
                                    RoleConfig, Settings, load_settings)
from neuroroute.core.redact import redact  # noqa: E402
from neuroroute.core.schemas import CHAT_ROLES, CallStatus, ModelRole  # noqa: E402

FAMILIES = ("llama", "qwen", "gpt-oss", "gemini", "gemma", "mistral", "mixtral", "deepseek", "kimi", "claude")


def model_family(model: str) -> str:
    name = model.lower()
    return next((f for f in FAMILIES if f in name), name.split("/")[-1].split("-")[0])


def red_square_data_url() -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 20, 20)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def apply_overrides(settings: Settings, tries: list[str]) -> Settings:
    roles = dict(settings.roles)
    for item in tries:
        role_name, sep, target = item.partition("=")
        if not sep or not target:
            raise SystemExit(f"--try expects ROLE=MODEL or ROLE=PROVIDER:MODEL, got {item!r}")
        role = ModelRole(role_name.strip().lower())
        provider, colon, model = target.partition(":")
        if colon and provider in PROVIDER_SPECS:
            roles[role] = RoleConfig(role=role, provider=provider, model=model,
                                     reasoning_effort=roles[role].reasoning_effort)
        else:
            roles[role] = RoleConfig(role=role, provider=roles[role].provider, model=target,
                                     reasoning_effort=roles[role].reasoning_effort)
    return settings.model_copy(update={"roles": roles})


def fetch_model_ids(pc: ProviderConfig) -> tuple[list[str] | None, str | None]:
    """GET /models for one provider. Returns (ids, None) or (None, redacted error)."""
    import openai
    client = openai.OpenAI(base_url=pc.base_url, api_key=pc.api_key.get_secret_value(), timeout=30, max_retries=0)
    try:
        return sorted(m.id for m in client.models.list()), None
    except Exception as exc:  # noqa: BLE001
        return None, redact(f"{type(exc).__name__}: {exc}")[:200]


def list_models(settings: Settings, provider: str) -> int:
    pc = settings.providers.get(provider)
    if pc is None:
        print(f"unknown provider {provider!r}; use one of {list(PROVIDER_SPECS)}")
        return 2
    if pc.api_key is None or not pc.base_url:
        print(f"cannot list models: set {pc.key_env}" + (f" and {pc.base_url_env}" if pc.base_url_env else ""))
        return 2
    ids, err = fetch_model_ids(pc)
    if ids is None:
        print(f"list failed: {err}")
        return 1
    print(f"{len(ids)} models available on {provider} (listing models is free):")
    for i in ids:
        print("  ", i)
    return 0


def list_all_providers(settings: Settings) -> None:
    """Step 1 of the smoke test: list model ids for every provider that has a key."""
    print("=== Step 1: models offered by each provider that has a key (free, no tokens) ===")
    if settings.mock:
        print("  skipped in MOCK mode (no network)")
        return
    for pc in settings.providers.values():
        if pc.api_key is None or not pc.base_url:
            print(f"- {pc.name}: no key ({pc.key_env} not set) - skipped")
            continue
        ids, err = fetch_model_ids(pc)
        if ids is None:
            print(f"- {pc.name}: FAIL listing models: {err}")
        else:
            print(f"- {pc.name}: {len(ids)} models")
            print(textwrap.fill(", ".join(ids), width=110, initial_indent="    ", subsequent_indent="    "))


def run(settings: Settings, roles: list[ModelRole]) -> int:
    print("\n=== Step 2: one tiny chat call per role (VISION gets a generated red-square image) ===")
    print("MODE:", "MOCK (no real calls; outputs start with [MOCK])" if settings.mock
          else f"REAL - up to {len(roles)} tiny API call(s) (free tier: $0); roles with config errors are skipped")
    print("reasoning = reasoning tokens reported by the provider (part of 'out'; n/a = not reported). "
          "TRUNCATED = the reply hit the output limit.")
    rows = []
    failures = 0
    for role in roles:
        rc = settings.roles[role]
        try:
            adapter = create_adapter(role, settings)
        except ConfigError as exc:
            rows.append((role.value, rc.provider, rc.model, rc.reasoning_effort or "-", "CONFIG ERROR", "-", "-", "-",
                         str(exc)))
            failures += 1
            continue
        if role == ModelRole.vision:
            msgs = build_messages("What colour is this square? Answer with one word.",
                                  image_data_url=red_square_data_url())
            expect = "red"
        else:
            msgs = build_messages("What is 17 * 23? Reply with just the number.")
            expect = "391"
        # the role's own output limit (max_tokens=None), so a high effort is tested with the limit it really gets
        res = adapter.complete(msgs, temperature=0)
        if res.status == CallStatus.ok and res.text:
            verdict = "OK" if expect in res.text.lower() else "OK (unexpected reply)"
            if res.truncated:
                verdict += " TRUNCATED"
            detail = res.text.replace("\n", " ")[:60]
        else:
            verdict = "FAIL" + (" TRUNCATED" if res.truncated else "")
            failures += 1
            detail = (res.error or ("empty reply (cut off at the output limit)" if res.truncated
                                    else "empty reply"))[:160]
        rows.append((role.value, rc.provider, adapter.model, res.reasoning_effort or "-", verdict,
                     f"{res.latency_ms:.0f}", f"{res.input_tokens}/{res.output_tokens}",
                     "n/a" if res.reasoning_tokens is None else str(res.reasoning_tokens), detail))

    headers = ("role", "provider", "model", "effort", "status", "ms", "tok in/out", "reasoning", "reply / error")
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers) - 1)]
    for r in [headers, *rows]:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)) + "  " + redact(str(r[-1])))

    strong, verifier = settings.roles[ModelRole.strong].model, settings.roles[ModelRole.verifier].model
    if ModelRole.verifier in roles and UNSET_MODEL not in (strong, verifier) \
            and model_family(strong) == model_family(verifier):
        print(f"WARNING: VERIFIER ({verifier}) is the same family as STRONG ({strong}); pick a different family.")
    print(f"\n{len(rows) - failures}/{len(rows)} roles OK")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roles", default=",".join(r.value for r in CHAT_ROLES),
                    help="comma-separated roles (default: all)")
    ap.add_argument("--try", dest="tries", action="append", default=[],
                    help="test a candidate without editing .env: ROLE=MODEL or ROLE=PROVIDER:MODEL")
    ap.add_argument("--list-models", metavar="PROVIDER", help="only list the model names one provider offers")
    ap.add_argument("--no-list", action="store_true", help="skip step 1 (listing models)")
    args = ap.parse_args(argv)

    settings = load_settings()
    if args.list_models:
        return list_models(settings, args.list_models)
    if not args.no_list:
        list_all_providers(settings)
    settings = apply_overrides(settings, args.tries)
    roles = [ModelRole(r.strip().lower()) for r in args.roles.split(",") if r.strip()]
    return run(settings, roles)


if __name__ == "__main__":
    raise SystemExit(main())
