"""Load configuration from .env (models, keys, mock flag) and config/settings.yaml (tunables).

Design rules:
- Mock mode is explicit (NEUROROUTE_MOCK=true). It is never switched on automatically.
- With mock off, using a role whose key/model/base URL is missing raises ConfigError that names
  the exact env var to fix.
- Keys are stored as SecretStr and registered for redaction, so they never print.
- Reliability session: a role may name a BACKUP (*_FALLBACK_PROVIDER / *_FALLBACK_MODEL). It is used only when the
  main provider is busy or down (429 / 5xx / timeout / connection), never for a bad key or a bad request, never
  mock. NEUROROUTE_FALLBACK=false switches it off; the benchmark always switches it off.
- Session 2: a 6th role AUDIO (AUDIO_PROVIDER / AUDIO_MODEL, speech-to-text, no reasoning effort, no backup). It is
  OPTIONAL: text and image requests never need it. An audio request without it fails with audio_not_configured
  (in mock mode too: setting AUDIO_* is how voice input is switched on).
- Session 3: NEUROROUTE_PUBLIC_DEMO=true turns on the public-link protection (global per-minute / per-day request
  limits, smaller input caps, admin endpoints off). Locally it stays false and nothing changes.
- Final Prompt 3: NEUROROUTE_PUBLIC_API=true = the API itself faces the internet (the website talks to FastAPI
  directly). It switches on everything NEUROROUTE_PUBLIC_DEMO does PLUS per-client limits (DEMO_CLIENT_PER_MINUTE /
  DEMO_CLIENT_PER_DAY; client = socket address, or the first X-Forwarded-For value only when
  NEUROROUTE_TRUST_PROXY=true), view tokens for traces, no /docs, no trace list. DEMO_ACCESS_CODE (a secret,
  redacted) in the X-Demo-Code header lifts ONLY the per-client limits. DEMO_MAX_STREAMS caps open streams.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from neuroroute.core.redact import register_secret
from neuroroute.core.schemas import CHAT_ROLES, ComplexityCategory, ModelRole, NodeType

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = ROOT / "config" / "settings.yaml"
DEFAULT_PRICING_PATH = ROOT / "config" / "pricing.yaml"
DEFAULT_CONFIDENCE_PATH = ROOT / "config" / "confidence.yaml"
UNSET_MODEL = "CHOOSE_AFTER_SMOKE_TEST"


class ConfigError(RuntimeError):
    """A clear, user-fixable configuration problem."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- providers / roles

class ProviderSpec(_Strict):
    name: str
    base_url: str | None
    base_url_env: str | None = None
    key_env: str
    rpm_env: str
    default_rpm: int


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "groq": ProviderSpec(name="groq", base_url="https://api.groq.com/openai/v1",
                         key_env="GROQ_API_KEY", rpm_env="GROQ_RPM", default_rpm=25),
    "gemini": ProviderSpec(name="gemini", base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                           key_env="GEMINI_API_KEY", rpm_env="GEMINI_RPM", default_rpm=10),
    "openai_compatible": ProviderSpec(name="openai_compatible", base_url=None,
                                      base_url_env="OPENAI_COMPATIBLE_BASE_URL",
                                      key_env="OPENAI_COMPATIBLE_API_KEY",
                                      rpm_env="OPENAI_COMPATIBLE_RPM", default_rpm=30),
}

ROLE_ENV_PREFIX: dict[ModelRole, str] = {
    ModelRole.small: "SMALL_LLM",
    ModelRole.medium: "MEDIUM_LLM",
    ModelRole.strong: "STRONG_LLM",
    ModelRole.vision: "VISION_LLM",
    ModelRole.verifier: "VERIFIER_LLM",
    ModelRole.audio: "AUDIO",            # AUDIO_PROVIDER / AUDIO_MODEL (Session 2)
}
OPTIONAL_ROLES = {ModelRole.audio}
AUDIO_SETUP_HINT = "add AUDIO_PROVIDER=groq and AUDIO_MODEL=whisper-large-v3-turbo to .env"


class ProviderConfig(_Strict):
    name: str
    base_url: str | None
    key_env: str
    base_url_env: str | None = None
    rpm: int
    api_key: SecretStr | None = None


# Groq reasoning efforts (https://console.groq.com/docs/reasoning, checked 2026-12-04).
REASONING_EFFORTS = ("none", "default", "low", "medium", "high")
# Families with a narrower set. Any other model: the value is sent as is (the provider decides).
EFFORTS_BY_FAMILY = {"gpt-oss": ("low", "medium", "high"),
                     "qwen3": ("none", "default", "low", "medium", "high")}


def is_gpt_oss(model: str) -> bool:
    return "gpt-oss" in model.lower()


def short_model_name(model: str) -> str:
    """'mock:openai/gpt-oss-120b' -> 'gpt-oss-120b'."""
    return model.removeprefix("mock:").rsplit("/", 1)[-1]


def model_label(model: str, effort: str | None) -> str:
    """Display name of a role: model + effort, e.g. 'gpt-oss-120b · high' (pricing stays by model id)."""
    name = short_model_name(model)
    return f"{name} · {effort}" if effort else name


class RoleConfig(_Strict):
    role: ModelRole
    provider: str
    model: str
    reasoning_effort: str | None = None   # *_REASONING_EFFORT; None/empty = not sent
    fallback_provider: str | None = None  # *_FALLBACK_PROVIDER; None = no backup for this role
    fallback_model: str | None = None     # *_FALLBACK_MODEL (no reasoning effort is sent to the backup)
    provider_set: bool = True             # *_PROVIDER was given (chat roles default to groq; AUDIO must name it)

    @property
    def has_fallback(self) -> bool:
        return bool(self.fallback_provider and self.fallback_model)

    @property
    def env_prefix(self) -> str:
        return ROLE_ENV_PREFIX[self.role]

    @property
    def label(self) -> str:
        return model_label(self.model, self.reasoning_effort)

    def effort_problem(self) -> str | None:
        e = self.reasoning_effort
        if e is None:
            return None
        allowed = next((v for fam, v in EFFORTS_BY_FAMILY.items() if fam in self.model.lower()), REASONING_EFFORTS)
        if e not in allowed:
            return (f"{self.env_prefix}_REASONING_EFFORT={e!r} is not accepted for {self.model} "
                    f"(use one of: {', '.join(allowed)}, or leave it empty)")
        return None


# ---------------------------------------------------------------- settings.yaml sections

class AdapterSettings(_Strict):
    timeout_s: float = 30
    max_retries: int = Field(default=2, ge=0, le=2)
    backoff_base_s: float = 1.0
    backoff_max_s: float = 20
    max_queue_wait_s: float = 20     # reliability: a longer wait for a free slot fails fast as "rate_limited"
    quota_after_s: float = 300       # a 429 asking to wait longer than this = a daily/long quota ("quota_exhausted")
    default_max_tokens: int = 512
    max_tokens_by_role: dict[str, int] = Field(default_factory=dict)
    temperature: float = 0.2

    def max_tokens_for(self, role: str) -> int:
        return self.max_tokens_by_role.get(role, self.default_max_tokens)


class AnalyzerSettings(_Strict):
    max_image_bytes: int = 3_000_000
    max_text_chars: int = 8000


AUDIO_FORMATS = ("flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm")


class AudioSettings(_Strict):
    """Session 2: limits for voice input, checked BEFORE any call (WAV length too; other formats after transcription)."""
    max_mb: float = Field(default=5, gt=0, le=25)          # Groq's free tier allows 25 MB
    max_seconds: float = Field(default=60, gt=0, le=3600)
    no_speech_prob: float = Field(default=0.6, ge=0, le=1)  # every segment above this = no speech
    language: str | None = Field(default="en", max_length=8)  # ISO-639-1 hint; None = auto-detect
    formats: list[str] = Field(default_factory=lambda: list(AUDIO_FORMATS))

    @property
    def max_bytes(self) -> int:
        return int(self.max_mb * 1_000_000)


class EstimatorSettings(_Strict):
    weights: dict[str, float]
    length_long_words: int
    length_very_long_words: int
    many_numbers_count: int
    category_bounds: dict[str, float]
    retrieval_probe_gate: float


class TokenEstimate(_Strict):
    input: int
    output: int


class PlannerSettings(_Strict):
    tiers: dict[ComplexityCategory, NodeType]
    code_min_tier: NodeType
    retrieval_top_k: dict[str, int]
    token_estimates: dict[str, TokenEstimate]
    context_tokens_per_chunk: int


class BudgetPresetSettings(_Strict):
    max_model_calls: int
    max_escalations: int
    max_total_tokens: int
    max_cost_usd: float
    latency_deadline_ms: int


class RetrievalSettings(_Strict):
    docs_dir: str = "data/docs"
    chunk_max_words: int = Field(default=120, ge=20)
    chunk_overlap_paragraphs: int = Field(default=1, ge=0)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    score_weight: float = Field(default=0.6, ge=0, le=1)
    relevance_threshold: float = Field(default=0.35, ge=0, le=1)
    max_context_chars: int = 3500
    # Sub-question check (P4): a part of a multi-part question counts as MISSED when the top-k chunks cover
    # less than part_missed_below of its words but the top part_check_k chunks cover at least part_found_at.
    part_check_k: int = Field(default=6, ge=1, le=20)
    part_missed_below: float = Field(default=0.34, ge=0, le=1)
    part_found_at: float = Field(default=0.67, ge=0, le=1)


class CalculatorSettings(_Strict):
    max_expression_chars: int = 200
    max_exponent: int = 100
    max_abs_result: float = 1e15
    max_nodes: int = 60


class EscalationSettings(_Strict):
    enabled: bool = True
    widen_top_k: int = Field(default=6, ge=1, le=20)   # retrieval top_k after a "retrieval missed something" signal


class MemorySettings(_Strict):
    """P10 routing memory: learn the starting tier from NeuroRoute's own past requests (no benchmark labels)."""
    enabled: bool = True                 # per request: RouteRequest.use_memory overrides this
    dir: str = "data/memory"             # real.jsonl / mock.jsonl (never mixed); NEUROROUTE_MEMORY_DIR overrides
    min_similarity: float = Field(default=0.55, ge=0, le=1)
    top_k: int = Field(default=5, ge=1, le=50)
    min_support: int = Field(default=2, ge=1)
    step_down_min_confidence: float = Field(default=0.8, ge=0, le=1)
    max_records: int = Field(default=5000, ge=10)
    idf_prior_records: int = Field(default=100, ge=0)   # IDF smoothing: background of N pseudo-records


POLICIES = ("v1", "learned", "learned+voc")   # Final Prompt 6: learned+voc = learned tier + VoC escalation


class RouterSettings(_Strict):
    """Final Prompt 2: the learned routing layer. Policy "v1" (the rules) is unchanged and stays available."""
    default_policy: str = "v1"           # NEUROROUTE_POLICY overrides; v1 | learned
    model_file: str = ""                 # models/router/router-<data hash>.json (JSON only, never pickle)
    # Final Prompt 6: the learned confidence (+ the VoC lambda presets): models/confidence/confidence-<hash>.json.
    # Policy "learned+voc" decides with it; under the other policies it is shown as information when the file exists.
    confidence_model_file: str = ""
    cost_penalty_min: float = Field(default=0.0, ge=0)        # a request's cost_penalty (lambda) must be in this
    cost_penalty_max: float = Field(default=100000.0, ge=0)   # range (USD^-1); presets come from the model file

    @model_validator(mode="after")
    def _check(self) -> "RouterSettings":
        if self.default_policy not in POLICIES:
            raise ValueError(f"router.default_policy must be one of {POLICIES}")
        if self.cost_penalty_min > self.cost_penalty_max:
            raise ValueError("router.cost_penalty_min must be <= cost_penalty_max")
        return self


class ConfidenceSettings(_Strict):
    """config/confidence.yaml - heuristic confidence (not a calibrated probability)."""
    threshold: dict[str, float]
    weights: dict[str, float]
    fail_below: float = Field(ge=0, le=1)
    blocking: list[str]
    verifier_values: dict[str, float]
    verifier_must_support: list[str] = Field(default_factory=list)
    retrieval_relevance_full: float = Field(gt=0, le=1)
    overlap_min_terms: int = Field(ge=1)
    overlap_full: float = Field(gt=0, le=1)
    hedge_phrases: list[str]
    # P9: hedges that blame the retrieved context (classify a failed hedge for the pathway repair)
    context_miss_phrases: list[str] = Field(default_factory=list)

    def threshold_for(self, category: str) -> float:
        return self.threshold.get(category, self.threshold["default"])


class AppSettings(_Strict):
    adapter: AdapterSettings
    analyzer: AnalyzerSettings
    estimator: EstimatorSettings
    planner: PlannerSettings
    budgets: dict[str, BudgetPresetSettings]
    retrieval: RetrievalSettings = RetrievalSettings()
    calculator: CalculatorSettings = CalculatorSettings()
    escalation: EscalationSettings = EscalationSettings()
    memory: MemorySettings = MemorySettings()
    router: RouterSettings = RouterSettings()
    audio: AudioSettings = AudioSettings()
    confidence: ConfidenceSettings


class PublicDemoSettings(_Strict):
    """Session 3: protection for the public demo link. Only used when enabled (NEUROROUTE_PUBLIC_DEMO=true)."""
    enabled: bool = False
    max_requests_per_minute: int = Field(default=6, ge=1)    # DEMO_MAX_REQUESTS_PER_MINUTE (model-calling requests)
    max_requests_per_day: int = Field(default=300, ge=1)     # DEMO_MAX_REQUESTS_PER_DAY (UTC day)
    max_text_chars: int = 2000
    max_image_mb: float = 3
    max_audio_mb: float = 5
    max_audio_seconds: float = 60
    # Final Prompt 3: the public-safe API
    public_api: bool = False                                 # NEUROROUTE_PUBLIC_API (implies enabled)
    trust_proxy: bool = False                                # NEUROROUTE_TRUST_PROXY
    client_per_minute: int = Field(default=4, ge=1)          # DEMO_CLIENT_PER_MINUTE
    client_per_day: int = Field(default=40, ge=1)            # DEMO_CLIENT_PER_DAY
    max_streams: int = Field(default=4, ge=1)                # DEMO_MAX_STREAMS (open /route/stream connections)
    access_code: SecretStr | None = None                     # DEMO_ACCESS_CODE (lifts per-client limits only)
    # Final Prompt 4: DEMO_REQUIRE_ACCESS (public API only): model-calling requests need the right X-Demo-Code. With no
    # code configured, every model-calling request is refused (fails closed).
    require_code: bool = False


# ---------------------------------------------------------------- top-level

class Settings(_Strict):
    mock: bool
    roles: dict[ModelRole, RoleConfig]
    providers: dict[str, ProviderConfig]
    app: AppSettings
    default_budget_preset: str
    pricing_path: Path
    fallback_enabled: bool = True     # NEUROROUTE_FALLBACK; the benchmark always runs with it OFF
    policy: str = "v1"                # NEUROROUTE_POLICY (Final Prompt 2): v1 = rules | learned = learned tier
    public_demo: PublicDemoSettings = PublicDemoSettings()

    def fallback_problems(self, role: ModelRole) -> list[str]:
        """Why the role's backup cannot be used (empty list = usable, or no backup configured)."""
        rc = self.roles[role]
        if not (rc.fallback_provider or rc.fallback_model):
            return []
        p = rc.env_prefix
        if not rc.has_fallback:
            return [f"{p}_FALLBACK_PROVIDER and {p}_FALLBACK_MODEL must both be set (or both left empty)"]
        if rc.fallback_provider not in self.providers:
            return [f"{p}_FALLBACK_PROVIDER={rc.fallback_provider!r} is not a known provider "
                    f"(use one of: {', '.join(PROVIDER_SPECS)})"]
        pc = self.providers[rc.fallback_provider]
        problems = []
        if pc.api_key is None:
            problems.append(f"Missing {pc.key_env} (needed by the backup {p}_FALLBACK_PROVIDER={rc.fallback_provider})")
        if not pc.base_url:
            problems.append(f"Missing {pc.base_url_env} (needed by the backup {p}_FALLBACK_PROVIDER)")
        return problems

    def role_problems(self, role: ModelRole) -> list[str]:
        """Everything that would stop a REAL call for this role (empty list = ready)."""
        rc = self.roles[role]
        problems: list[str] = []
        if role == ModelRole.audio and (rc.model == UNSET_MODEL or not rc.provider_set):
            missing = [v for v, ok in (("AUDIO_PROVIDER", rc.provider_set), ("AUDIO_MODEL", rc.model != UNSET_MODEL))
                       if not ok]
            return [f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set: voice input is off "
                    f"({AUDIO_SETUP_HINT})"]
        if rc.provider not in self.providers:
            return [f"{rc.env_prefix}_PROVIDER={rc.provider!r} is not a known provider "
                    f"(use one of: {', '.join(PROVIDER_SPECS)})"]
        if not rc.model or rc.model == UNSET_MODEL:
            problems.append(f"{rc.env_prefix}_MODEL is not set (still {UNSET_MODEL!r}). "
                            f"Run scripts/smoke_test_models.py, pick a model and set it in .env")
        if (p := rc.effort_problem()) is not None:
            problems.append(p)
        pc = self.providers[rc.provider]
        if pc.api_key is None:
            problems.append(f"Missing {pc.key_env} (needed because {rc.env_prefix}_PROVIDER={rc.provider}). "
                            f"Add it to .env, or set NEUROROUTE_MOCK=true to run without real calls")
        if not pc.base_url:
            problems.append(f"Missing {pc.base_url_env} (needed because {rc.env_prefix}_PROVIDER={rc.provider})")
        return problems

    def require_role(self, role: ModelRole) -> tuple[RoleConfig, ProviderConfig]:
        """Return the role's config for a real call, or raise ConfigError naming the env var to fix."""
        problems = self.role_problems(role)
        if problems:
            raise ConfigError("; ".join(problems))
        rc = self.roles[role]
        return rc, self.providers[rc.provider]

    def real_mode_problems(self) -> dict[str, list[str]]:
        """Problems of the chat roles (AUDIO is optional: see audio_problems)."""
        return {r.value: p for r in CHAT_ROLES if (p := self.role_problems(r))}

    def audio_problems(self) -> list[str]:
        """Why an audio request cannot be transcribed. Mock mode needs no key, but AUDIO_* must still be set."""
        if self.mock:
            rc = self.roles[ModelRole.audio]
            probs = self.role_problems(ModelRole.audio)
            return probs if (rc.model == UNSET_MODEL or not rc.provider_set) else []
        return self.role_problems(ModelRole.audio)

    def model_for(self, role: ModelRole) -> str:
        return self.roles[role].model

    def label_for(self, role: ModelRole) -> str:
        return self.roles[role].label


def worst_case_request_s(settings: Settings) -> float:
    """The longest one /route or /baseline request can take, from the config (Session 3: the dashboard's HTTP
    timeout must be longer than this, or a slow-but-working request would look like a failure).

    One provider request, worst case: every attempt waits the longest queue slot and hits the timeout, with the
    longest backoff between attempts. One model CALL can be 2 such requests (empty-answer retry) plus 1 on the
    backup (fallback). No new call starts after the budget's latency deadline, so a request is at most: the
    transcription + the largest deadline + one call that started just before it (escalation included)."""
    a = settings.app.adapter
    one_request = (a.max_retries + 1) * (a.max_queue_wait_s + a.timeout_s) + a.max_retries * a.backoff_max_s
    one_call = 3 * one_request
    deadline_s = max(b.latency_deadline_ms for b in settings.app.budgets.values()) / 1000
    return round(one_request + deadline_s + one_call, 1)


def _int_env(get, name: str, default: int) -> int:
    raw = get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None
    if value <= 0:
        raise ConfigError(f"{name} must be > 0")
    return value


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_app_settings(path: Path = DEFAULT_SETTINGS_PATH,
                      confidence_path: Path = DEFAULT_CONFIDENCE_PATH) -> AppSettings:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    with open(confidence_path, encoding="utf-8") as fh:
        data["confidence"] = yaml.safe_load(fh)
    return AppSettings.model_validate(data)


def load_settings(env: Mapping[str, str] | None = None, *,
                  settings_path: Path = DEFAULT_SETTINGS_PATH,
                  pricing_path: Path = DEFAULT_PRICING_PATH) -> Settings:
    """Build Settings. With env=None, reads .env (unless NEUROROUTE_SKIP_DOTENV=1) + os.environ."""
    if env is None:
        if not _truthy(os.environ.get("NEUROROUTE_SKIP_DOTENV")):
            load_dotenv(ROOT / ".env", override=False)
        env = os.environ

    def get(name: str) -> str | None:
        v = env.get(name)
        v = v.strip() if v is not None else None
        return v or None

    providers: dict[str, ProviderConfig] = {}
    for spec in PROVIDER_SPECS.values():
        key = get(spec.key_env)
        register_secret(key)
        rpm_raw = get(spec.rpm_env)
        try:
            rpm = int(rpm_raw) if rpm_raw else spec.default_rpm
        except ValueError:
            raise ConfigError(f"{spec.rpm_env} must be a whole number, got {rpm_raw!r}") from None
        if rpm <= 0:
            raise ConfigError(f"{spec.rpm_env} must be > 0")
        providers[spec.name] = ProviderConfig(
            name=spec.name,
            base_url=get(spec.base_url_env) if spec.base_url_env else spec.base_url,
            base_url_env=spec.base_url_env,
            key_env=spec.key_env,
            rpm=rpm,
            api_key=SecretStr(key) if key else None,
        )

    roles: dict[ModelRole, RoleConfig] = {}
    for role, prefix in ROLE_ENV_PREFIX.items():
        if role == ModelRole.audio:     # speech-to-text: no reasoning effort, no backup model
            roles[role] = RoleConfig(role=role, provider=(get("AUDIO_PROVIDER") or "groq").lower(),
                                     model=get("AUDIO_MODEL") or UNSET_MODEL,
                                     provider_set=get("AUDIO_PROVIDER") is not None)
            continue
        effort = (get(f"{prefix}_REASONING_EFFORT") or "").lower() or None
        if effort is not None and effort not in REASONING_EFFORTS:
            raise ConfigError(f"{prefix}_REASONING_EFFORT={effort!r} must be one of {', '.join(REASONING_EFFORTS)} "
                              "or empty (not sent)")
        roles[role] = RoleConfig(
            role=role,
            provider=(get(f"{prefix}_PROVIDER") or "groq").lower(),
            model=get(f"{prefix}_MODEL") or UNSET_MODEL,
            reasoning_effort=effort,
            fallback_provider=(get(f"{prefix}_FALLBACK_PROVIDER") or "").lower() or None,
            fallback_model=get(f"{prefix}_FALLBACK_MODEL"),
        )

    app = load_app_settings(settings_path)
    preset = get("NEUROROUTE_BUDGET_PRESET") or "normal"
    if preset not in app.budgets:
        raise ConfigError(f"NEUROROUTE_BUDGET_PRESET={preset!r} is not one of {sorted(app.budgets)}")

    fallback_raw = get("NEUROROUTE_FALLBACK")
    policy = (get("NEUROROUTE_POLICY") or app.router.default_policy).lower()
    if policy not in POLICIES:
        raise ConfigError(f"NEUROROUTE_POLICY={policy!r} is not one of {', '.join(POLICIES)}")
    if policy in ("learned", "learned+voc"):
        mf = app.router.model_file
        if not mf or not (ROOT / mf).is_file():
            raise ConfigError(f"NEUROROUTE_POLICY={policy} needs the router model file (config/settings.yaml "
                              f"router.model_file = {mf!r} not found); build it with scripts/train_router.py")
    if policy == "learned+voc":
        cf = app.router.confidence_model_file
        if not cf or not (ROOT / cf).is_file():
            raise ConfigError(f"NEUROROUTE_POLICY=learned+voc needs the confidence model file (config/settings.yaml "
                              f"router.confidence_model_file = {cf!r} not found); build it with "
                              "scripts/train_confidence.py")
    public_api = _truthy(get("NEUROROUTE_PUBLIC_API"))
    code = get("DEMO_ACCESS_CODE")
    register_secret(code)
    public = PublicDemoSettings(enabled=_truthy(get("NEUROROUTE_PUBLIC_DEMO")) or public_api,
                                max_requests_per_minute=_int_env(get, "DEMO_MAX_REQUESTS_PER_MINUTE", 6),
                                max_requests_per_day=_int_env(get, "DEMO_MAX_REQUESTS_PER_DAY", 300),
                                public_api=public_api, trust_proxy=_truthy(get("NEUROROUTE_TRUST_PROXY")),
                                client_per_minute=_int_env(get, "DEMO_CLIENT_PER_MINUTE", 4),
                                client_per_day=_int_env(get, "DEMO_CLIENT_PER_DAY", 40),
                                max_streams=_int_env(get, "DEMO_MAX_STREAMS", 4),
                                access_code=SecretStr(code) if code else None,
                                require_code=public_api and _truthy(get("DEMO_REQUIRE_ACCESS")))
    return Settings(mock=_truthy(get("NEUROROUTE_MOCK")), roles=roles, providers=providers, app=app,
                    default_budget_preset=preset, pricing_path=pricing_path,
                    fallback_enabled=True if fallback_raw is None else _truthy(fallback_raw),
                    policy=policy, public_demo=public)
