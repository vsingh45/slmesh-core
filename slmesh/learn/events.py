"""Durable feedback log: one JSON line per piece of feedback on a request.

`LabelStore` keeps only explicit labels (the input to fine-tuning). This log also keeps the implicit signals
(accepted, dismissed, undone, reported) and the reward they were turned into, keyed by the request id of the trace
in `learn.log`, so a router can later be trained from real use (see learn/replay.py and docs/AGL_RL_DESIGN.md).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class FeedbackLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def add(self, request_id: str, event: str | None = None, reward: float | None = None,
            label: str | None = None) -> None:
        rec: dict[str, Any] = {"ts": time.time(), "request_id": request_id}
        for k, v in (("event", event), ("reward", reward), ("label", label)):
            if v is not None:
                rec[k] = v
        with self._lock, open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def rows(self) -> list[dict[str, Any]]:
        """All complete rows; a half-written last line (a crash mid-append) is ignored."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
