"""Trace logger: one JSON line per request in data/traces/YYYY-MM-DD.jsonl (UTC date).

Everything is passed through key redaction before it touches the disk.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from neuroroute.core.config import ROOT
from neuroroute.core.redact import redact_obj
from neuroroute.core.schemas import Trace

DEFAULT_TRACE_DIR = ROOT / "data" / "traces"


class TraceLogger:
    def __init__(self, trace_dir: Path | str | None = None) -> None:
        self.dir = Path(trace_dir or os.environ.get("NEUROROUTE_TRACE_DIR") or DEFAULT_TRACE_DIR)
        self._lock = threading.Lock()

    def path_for(self, when: datetime | None = None) -> Path:
        when = when or datetime.now(timezone.utc)
        return self.dir / f"{when:%Y-%m-%d}.jsonl"

    def write(self, trace: Trace) -> Path:
        record = redact_obj(json.loads(trace.model_dump_json()))
        line = json.dumps(record, ensure_ascii=False)
        path = self.path_for()
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return path

    def recent(self, limit: int = 20) -> list[dict]:
        """Newest first, across day files."""
        if not self.dir.exists():
            return []
        out: list[dict] = []
        for path in sorted(self.dir.glob("*.jsonl"), reverse=True):
            with open(path, encoding="utf-8") as fh:
                lines = [ln for ln in fh.read().splitlines() if ln.strip()]
            for ln in reversed(lines):
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
                if len(out) >= limit:
                    return out
        return out

    def find(self, request_id: str) -> dict | None:
        """One trace by request id (newest day file first), or None. Read-only."""
        if not self.dir.exists() or not request_id:
            return None
        needle = json.dumps(request_id)            # the id as it appears in the JSON line
        for path in sorted(self.dir.glob("*.jsonl"), reverse=True):
            with open(path, encoding="utf-8") as fh:
                for ln in fh:
                    if needle not in ln:
                        continue
                    try:
                        rec = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("request_id") == request_id:
                        return rec
        return None
