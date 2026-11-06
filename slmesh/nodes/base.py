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
    samples: int = 1                 # k > 1: self-consistency confidence (judge nodes only)
    sample_temperature: float = 0.7  # temperature for the k samples

    def run(self, step: Step, ctx: Context) -> StepResult:
        messages = self.adapter.format(step, ctx)
        if self.samples > 1:
            return self._run_sampled(messages)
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

    def _run_sampled(self, messages: list[Message]) -> StepResult:
        """Self-consistency: ask k times at temperature > 0 (seeds 0..k-1, so the run is
        reproducible) and report confidence = share of the k samples that agree with the
        majority label. A failed or unparseable sample counts against agreement, so
        unreliable nodes get low confidence. Cost and latency are the sum over samples.
        The model's own stated confidences are kept as `stated_confidence` (mean)."""
        parsed: list[dict[str, Any]] = []
        raws, latency, last_err = [], 0.0, None
        for i in range(self.samples):
            try:
                comp = self.backend.chat(self.model, messages, temperature=self.sample_temperature,
                                         max_tokens=self.max_tokens, stop=self.adapter.stop, seed=i)
            except BackendError as e:
                last_err = str(e)
                continue
            latency += comp.latency_ms
            raws.append(comp.text)
            try:
                out = self.adapter.parse(comp.text)
            except Exception as e:  # noqa: BLE001
                last_err = f"parse error: {e}"
                continue
            if "label" in out:
                parsed.append(out)
            else:
                last_err = "sampling needs a judge adapter that returns a label"
        cost = self.card.cost_units * self.samples
        if not parsed:
            return StepResult(node=self.name, output={}, raw=raws[0] if raws else "", cost=cost,
                              latency_ms=latency, ok=False, error=last_err or "no valid samples")
        votes: dict[str, int] = {}
        for o in parsed:
            votes[o["label"]] = votes.get(o["label"], 0) + 1
        label = max(sorted(votes), key=lambda k: votes[k])  # ties: alphabetical, deterministic
        pick = next(o for o in parsed if o["label"] == label)
        out = {**pick, "label": label, "confidence": votes[label] / self.samples,
               "stated_confidence": sum(o["confidence"] for o in parsed) / len(parsed),
               "samples_ok": len(parsed)}
        return StepResult(node=self.name, output=out, raw=raws[0], cost=cost, latency_ms=latency)
