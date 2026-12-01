"""Common model-adapter interface + message helpers."""
from __future__ import annotations

import re
from typing import Any, Protocol

from neuroroute.core.schemas import LLMCallResult, ModelRole

Message = dict[str, Any]

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ImageNotAllowedError(ValueError):
    """Raised when an image is about to be sent to a non-vision role."""


class ModelAdapter(Protocol):
    role: ModelRole
    provider: str
    model: str
    mock: bool

    def complete(self, messages: list[Message], *, max_tokens: int | None = None,
                 temperature: float | None = None, json_mode: bool = False) -> LLMCallResult: ...


def build_messages(user_text: str, *, system: str | None = None,
                   image_data_url: str | None = None) -> list[Message]:
    """Chat messages in OpenAI format. An image becomes a base64 data-URL content part."""
    messages: list[Message] = []
    if system:
        messages.append({"role": "system", "content": system})
    if image_data_url:
        messages.append({"role": "user", "content": [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]})
    else:
        messages.append({"role": "user", "content": user_text})
    return messages


def contains_image(messages: list[Message]) -> bool:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") == "image_url" for p in content):
            return True
    return False


def guard_image(role: ModelRole, messages: list[Message]) -> None:
    """Images may ONLY go to the vision role (brief 4H)."""
    if role != ModelRole.vision and contains_image(messages):
        raise ImageNotAllowedError(f"images may only be sent to VISION_LLM, not the {role.value} role")


def message_text(messages: list[Message]) -> str:
    parts: list[str] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(p.get("text", "") for p in content if isinstance(p, dict))
    return "\n".join(parts)


def clean_output(text: str | None) -> str:
    """Strip <think>...</think> reasoning blocks some models (e.g. Qwen3) emit."""
    return _THINK.sub("", text or "").strip()
