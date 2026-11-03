"""Adapter protocol and Node wrapper.

An Adapter hides one model family's quirks (template, roles, stop tokens,
output format). A Node = adapter + backend + concrete model name + card.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from ..backends.base import Backend, BackendError
from ..bus import Context
from ..types import Message, ModelCard, Step, StepResult


class Adapter(Protocol):
    kind: str
    stop: list[str] | None

    def format(self, step: Step, ctx: Context) -> list[Message]: ...
    def parse(self, raw: str) -> dict[str, Any]: ...


_THINK = re.compile(r"<think>.*?</think>", re.S)
_JSON = re.compile(r"\{.*\}", re.S)


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of model text. Small models wrap JSON
    in prose or code fences, so be forgiving."""
    text = strip_think(text).replace("```json", "").replace("```", "")
    m = _JSON.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def clamp01(x: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return default


@dataclass
class Node:
    name: str
    model: str
    adapter: Adapter
    backend: Backend
    card: ModelCard
    temperature: float = 0.0
    max_tokens: int = 256

    def run(self, step: Step, ctx: Context) -> StepResult:
        messages = self.adapter.format(step, ctx)
        try:
            comp = self.backend.chat(self.model, messages, temperature=self.temperature,
                                     max_tokens=self.max_tokens, stop=self.adapter.stop)
        except BackendError as e:
            return StepResult(node=self.name, output={}, cost=0.0, ok=False, error=str(e))
        try:
            parsed = self.adapter.parse(comp.text)
            ok, err = True, None
        except Exception as e:  # parse failures are data, not crashes
            parsed, ok, err = {}, False, f"parse error: {e}"
        return StepResult(node=self.name, output=parsed, raw=comp.text,
                          cost=self.card.cost_units, latency_ms=comp.latency_ms, ok=ok, error=err)
