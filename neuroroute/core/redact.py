"""Remove anything that looks like an API key from text, objects and log records."""
from __future__ import annotations

import logging
import re
import threading
from typing import Any

REDACTED = "[REDACTED]"

_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),                    # Groq
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                 # Google / Gemini
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),                  # OpenAI-style
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)((?:api[_-]?key|authorization|x-goog-api-key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]{8,}"),
]

_known: set[str] = set()
_lock = threading.Lock()


def register_secret(value: str | None) -> None:
    """Remember an exact secret value (e.g. a loaded API key) so it is always redacted."""
    if value and len(value) >= 8:
        with _lock:
            _known.add(value)


def redact(text: str) -> str:
    if not text:
        return text
    with _lock:
        known = sorted(_known, key=len, reverse=True)
    for secret in known:
        text = text.replace(secret, REDACTED)
    for pat in _PATTERNS:
        if pat.groups:
            text = pat.sub(lambda m: m.group(1) + REDACTED, text)
        else:
            text = pat.sub(REDACTED, text)
    return text


# Whole field names only: "api_key", "access_token", "client_secret" -> redacted,
# but counters like "input_tokens" / "max_total_tokens" are NOT secrets.
_SENSITIVE_KEY = re.compile(
    r"(?i)^(?:.*[_\-])?(api[_\-]?key|authorization|token|access[_\-]?token|auth[_\-]?token|secret|password)$")


# Final Prompt 3: the per-response view token is MEANT for the client (it only opens that one trace); it is not a
# provider credential. Exactly this key name is exempt from the whole-value rule (its text is still scanned).
_NOT_SENSITIVE_KEYS = frozenset({"view_token"})


def redact_obj(obj: Any) -> Any:
    """Recursively redact strings inside dicts / lists / tuples.
    Values under sensitive-looking keys (api_key, token, ...) are always fully redacted."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: (REDACTED if isinstance(k, str) and k not in _NOT_SENSITIVE_KEYS and _SENSITIVE_KEY.search(k)
                    and v not in (None, "")
                    else redact_obj(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_obj(v) for v in obj)
    return obj


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        return True


def install_log_redaction(logger: logging.Logger | None = None) -> None:
    """Attach the redacting filter to every handler of the given (default: root) logger."""
    logger = logger or logging.getLogger()
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)
    for handler in logger.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(RedactingFilter())
