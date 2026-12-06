"""Session 2: test recordings built with the stdlib `wave` module (no files, no network)."""
from __future__ import annotations

import base64
import io
import math
import struct
import wave

from tests.conftest import env

AUDIO_ENV = {"AUDIO_PROVIDER": "groq", "AUDIO_MODEL": "whisper-large-v3-turbo"}


def audio_env(**overrides: str) -> dict[str, str]:
    """conftest.env() + the AUDIO role (voice input switched on)."""
    return env(**{**AUDIO_ENV, **overrides})


def wav_bytes(seconds: float, *, amplitude: float = 0.5, rate: int = 16000) -> bytes:
    """A mono 16-bit PCM WAV: a 440 Hz sine tone (amplitude > 0) or digital silence (amplitude 0)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(seconds * rate)
        w.writeframes(b"".join(struct.pack("<h", int(amplitude * 32767 * math.sin(2 * math.pi * 440 * i / rate)))
                               for i in range(n)))
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


TONE_2S = wav_bytes(2.0)
SILENCE_2S = wav_bytes(2.0, amplitude=0.0)
TONE_B64 = b64(TONE_2S)
SILENCE_B64 = b64(SILENCE_2S)
LONG_WAV_B64 = b64(wav_bytes(61.0, rate=1000))      # 61 s, but small (1 kHz) so the test stays fast
