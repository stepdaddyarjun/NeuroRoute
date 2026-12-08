"""Final Prompt 7: a drop-in OpenAI-compatible endpoint (helpers; the routes live in api/main.py).

  POST /v1/chat/completions   model "neuroroute-auto". Text only, no streaming (stream=true -> 400). The LAST user
                              message is the question (earlier messages are not sent to the router: NeuroRoute
                              answers single questions). Optional request header X-NeuroRoute-Lambda (= lambda /
                              cost_penalty). Same validation, demo limits, answer cache, caps and redaction as /route
                              (it runs through the same code path).
  GET  /v1/models             one model: neuroroute-auto.
Response headers: X-NeuroRoute-Route (the executed steps, e.g. retrieve>llm_medium), X-NeuroRoute-Cost-USD
(estimated at reference prices), X-NeuroRoute-P-Correct (the learned confidence of the final answer, calibrated on
dev; "unknown" when there is none), X-NeuroRoute-Request-Id, X-NeuroRoute-Mock.
Public API mode: every /v1 request needs the access code as "Authorization: Bearer <code>" (no code configured =
refused: fails closed). Errors use OpenAI's shape {"error": {message, type, code}} plus NeuroRoute's plain card.
"""
from __future__ import annotations

import hmac
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MODEL_ID = "neuroroute-auto"
MAX_MESSAGES = 100
HEADER_PREFIX = "X-NeuroRoute-"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    """OpenAI's chat request. Unknown OpenAI parameters (temperature, max_tokens, user, ...) are accepted and
    ignored: the router picks the model and its settings."""
    model_config = ConfigDict(extra="ignore")
    model: str = Field(max_length=100)
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    stream: bool | None = False
    n: int | None = Field(default=None, ge=1, le=1)


class ChatInputError(ValueError):
    def __init__(self, message: str, code: str = "invalid_request_error", status: int = 400,
                 param: str | None = None) -> None:
        super().__init__(message)
        self.code, self.status, self.param = code, status, param


def message_text(m: ChatMessage) -> str:
    """The text of one message; any non-text part (image, audio, file) -> ChatInputError (text only)."""
    if m.content is None:
        return ""
    if isinstance(m.content, str):
        return m.content
    parts = []
    for p in m.content:
        if p.get("type") != "text" or not isinstance(p.get("text"), str):
            raise ChatInputError("only text content is supported on /v1/chat/completions (no images, audio or "
                                 "files); use POST /route for images and audio", param="messages")
        parts.append(p["text"])
    return "\n".join(parts)


def question_of(req: ChatRequest) -> str:
    if req.stream:
        raise ChatInputError("streaming is not supported: send stream=false (or leave it out). NeuroRoute's "
                             "event stream is POST /route/stream", code="stream_not_supported", param="stream")
    if req.model != MODEL_ID:
        raise ChatInputError(f"unknown model {req.model[:100]!r}; the only model is {MODEL_ID!r}",
                             code="model_not_found", status=404, param="model")
    for m in req.messages:
        message_text(m)                       # text only, in every message
    users = [m for m in req.messages if m.role == "user"]
    if not users:
        raise ChatInputError("messages needs at least one user message", param="messages")
    text = message_text(users[-1])
    if not text.strip():
        raise ChatInputError("the last user message is empty", code="input_empty", param="messages")
    return text


def parse_lambda(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        v = float(raw)
    except ValueError:
        raise ChatInputError("X-NeuroRoute-Lambda must be a number (per US dollar)", param="X-NeuroRoute-Lambda") \
            from None
    if v != v or v in (float("inf"), float("-inf")):
        raise ChatInputError("X-NeuroRoute-Lambda must be a finite number", param="X-NeuroRoute-Lambda")
    return v


def bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip() or None


def bearer_ok(token: str | None, code: str | None) -> bool:
    if not token or not code:
        return False
    return hmac.compare_digest(token.encode("utf-8"), code.encode("utf-8"))


def openai_error(message: str, code: str, *, kind: str = "invalid_request_error", param: str | None = None,
                 card: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"error": {"message": message, "type": kind, "param": param, "code": code}}
    if card is not None:
        out["neuroroute"] = card
    return out


def from_route_error(body: dict[str, Any], status: int) -> dict[str, Any]:
    """A /route-style error body -> OpenAI's error shape (the plain card is kept under "neuroroute")."""
    info = body.get("error_info") or {k: body.get(k) for k in ("type", "title", "explanation", "what_to_try",
                                                               "retry_after_s") if body.get(k) is not None}
    message = " ".join(x for x in (info.get("title"), info.get("explanation"), info.get("what_to_try")) if x) \
        or str(body.get("detail") or "request failed")
    kind = ("rate_limit_error" if status == 429 else "authentication_error" if status in (401, 403)
            else "server_error" if status >= 500 else "invalid_request_error")
    return openai_error(message, str(info.get("type") or body.get("error") or "error"), kind=kind,
                        card={"error": body.get("error"), "detail": body.get("detail"), "error_info": info})


def route_chain(body: dict[str, Any]) -> str:
    steps = [n["type"] for n in body.get("node_results") or [] if n.get("status") == "executed"]
    return ">".join(steps) or "none"


def p_correct(body: dict[str, Any]) -> float | None:
    learned = (body.get("evaluation") or {}).get("learned") or {}
    p = learned.get("probability")
    return float(p) if isinstance(p, (int, float)) else None


def completion(body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The /route JSON -> (OpenAI chat.completion, response headers)."""
    m = body.get("metrics") or {}
    cost = float(m.get("estimated_cost_usd") or 0.0)
    p = p_correct(body)
    rid = str(body.get("request_id"))
    headers = {
        f"{HEADER_PREFIX}Route": route_chain(body),
        f"{HEADER_PREFIX}Cost-USD": f"{cost:.8f}",
        f"{HEADER_PREFIX}P-Correct": "unknown" if p is None else f"{p:.4f}",
        f"{HEADER_PREFIX}Request-Id": rid,
        f"{HEADER_PREFIX}Mock": "true" if body.get("mock") else "false",
    }
    pin, pout = int(m.get("input_tokens") or 0), int(m.get("output_tokens") or 0)
    out = {
        "id": f"chatcmpl-{rid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": body.get("final_answer")},
                     "finish_reason": "stop", "logprobs": None}],
        "usage": {"prompt_tokens": pin, "completion_tokens": pout, "total_tokens": pin + pout},
        "neuroroute": {
            "request_id": rid, "view_token": body.get("view_token"), "mock": bool(body.get("mock")),
            "route": headers[f"{HEADER_PREFIX}Route"], "models_invoked": m.get("models_invoked", []),
            "model_calls": m.get("model_calls", 0),
            "estimated_cost_usd": cost, "cost_note": m.get("cost_note"),
            "p_correct": p, "p_correct_label": "learned confidence, calibrated on dev (not used for routing under "
                                               "policy v1)" if p is not None else None,
            "confidence": body.get("confidence"), "confidence_label": body.get("confidence_label"),
            "low_confidence": body.get("low_confidence"), "termination_reason": body.get("termination_reason"),
            "cached": body.get("cached", False),
            "stop": (body.get("stop_decision") or {}).get("sentence"),
        },
    }
    return out, headers


def models_list() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "neuroroute"}]}
