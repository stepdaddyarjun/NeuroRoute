"""Session 2: check a recording BEFORE any model call (stdlib only: base64, wave, struct).

In plain words:
- the request carries audio_b64 (plain base64 or a data URL) and audio_format (mp3, wav, ...). When the format is
  left out, the data URL's type is used (audio/wav -> wav, audio/webm -> webm, ...).
- rejected before any call: an unknown format or undecodable data (audio_invalid), more than audio.max_mb
  (audio_too_large), and a WAV recording longer than audio.max_seconds (audio_too_long; read with `wave`).
- other formats (mp3, webm, ...) would need a decoder library to measure, so their length is checked AFTER
  transcription, from the transcript's timestamps.
The decoded bytes only live in memory for the one transcription call: they are never written to a trace, the
routing memory or a log.
"""
from __future__ import annotations

import base64
import binascii
import io
import struct
import wave
from dataclasses import dataclass, field

from neuroroute.analysis.analyzer import InputError
from neuroroute.core.config import AudioSettings

MIME_FORMAT = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/vnd.wave": "wav",
               "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
               "audio/m4a": "m4a", "audio/ogg": "ogg", "audio/webm": "webm", "audio/flac": "flac",
               "audio/x-flac": "flac", "video/mp4": "mp4", "video/webm": "webm", "audio/mpga": "mpga"}


@dataclass
class AudioInput:
    data: bytes = field(repr=False)     # never printed, never stored
    fmt: str
    size: int
    duration_s: float | None            # known before the call only for WAV

    @property
    def filename(self) -> str:
        return f"audio.{self.fmt}"


def _format(raw_format: str | None, mime: str | None) -> str | None:
    if raw_format:
        f = raw_format.strip().lower().lstrip(".")
        if "/" in f:                     # someone sent a MIME type as the format
            return MIME_FORMAT.get(f.split(";")[0], f.rsplit("/", 1)[-1])
        return f
    if mime:
        return MIME_FORMAT.get(mime.split(";")[0].strip().lower())
    return None


def _riff_duration(data: bytes) -> float | None:
    """Duration of a RIFF/WAVE file from its header (byte rate + data size). Also works for float / extensible WAV
    that the `wave` module refuses. None if the header can't be read."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos, byte_rate, data_size = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt " and size >= 12 and body + 12 <= len(data):
            byte_rate = struct.unpack("<I", data[body + 8:body + 12])[0]
        elif cid == b"data":
            data_size = min(size, len(data) - body)   # a recorder may leave the size unfinished
            break
        pos = body + size + (size & 1)
    if not byte_rate or data_size is None:
        return None
    return data_size / byte_rate


def wav_duration(data: bytes) -> float:
    """Seconds of audio in a WAV file. Raises InputError(audio_invalid) when it is not a readable WAV."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            rate = w.getframerate()
            if rate > 0:
                return w.getnframes() / rate
    except (wave.Error, EOFError, struct.error):
        pass
    seconds = _riff_duration(data)
    if seconds is None:
        raise InputError("the audio says it is WAV but is not a readable WAV file", kind="audio_invalid")
    return seconds


def decode_audio(audio_b64: str, audio_format: str | None, settings: AudioSettings) -> AudioInput:
    """Decode and check a recording. Raises InputError (audio_invalid / audio_too_large / audio_too_long)."""
    payload, mime = audio_b64.strip(), None
    if payload.startswith("data:"):
        head, _, payload = payload.partition(",")
        mime = head[5:].split(";")[0]
    fmt = _format(audio_format, mime)
    if not fmt or fmt not in settings.formats:
        shown = fmt or "unknown"
        raise InputError(f"audio format {shown!r} is not supported (use one of: {', '.join(settings.formats)})",
                         kind="audio_invalid")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise InputError("the audio is not valid base64", kind="audio_invalid") from None
    if not data:
        raise InputError("the audio is empty", kind="audio_invalid")
    if len(data) > settings.max_bytes:
        raise InputError(f"the audio is {len(data)} bytes; the limit is {settings.max_bytes} "
                         f"({settings.max_mb:g} MB)", kind="audio_too_large", limit=settings.max_bytes,
                         length=len(data))
    duration = None
    if fmt == "wav":
        duration = wav_duration(data)
        if duration > settings.max_seconds:
            raise InputError(f"the recording is {duration:.1f} s long; the limit is {settings.max_seconds:g} s",
                             kind="audio_too_long", limit=int(settings.max_seconds), length=round(duration))
    return AudioInput(data=data, fmt=fmt, size=len(data), duration_s=duration)
