"""Core data types shared across SLMesh."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Message = dict[str, str]  # {"role": ..., "content": ...}


@dataclass
class ModelCard:
    id: str
    vendor: str = "unknown"
    params: str = "?"
    min_memory: str = "?"
    capabilities: list[str] = field(default_factory=list)
    input: str = "text"
    output: str = "text"
    template: str = "chatml"
    license: str = "unknown"
    cost_units: float = 1.0  # relative cost per call, used by routers and evals

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelCard":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class Step:
    """One unit of work the planner assigns to a node."""
    node: str            # node name in mesh.yaml (e.g. "classify")
    task: str            # what to do (e.g. "classify_message")
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    node: str
    output: dict[str, Any]          # parsed, structured output
    raw: str = ""                   # raw model text
    cost: float = 0.0
    latency_ms: float = 0.0
    ok: bool = True
    error: str | None = None


@dataclass
class Trace:
    """Everything that happened for one request. This is what gets logged,
    evaluated, and (optionally) sent to Agent Lightning as a rollout."""
    request_id: str
    input: str
    route: str = ""
    steps: list[StepResult] = field(default_factory=list)
    verdict: str | None = None      # e.g. "scam" / "benign"
    confidence: float | None = None
    answer: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    shape: str = ""  # route, cascade or cooperate
    propensity: float | None = None  # probability the planner had of picking this route (set when exploring)

    @property
    def cost(self) -> float:
        return sum(s.cost for s in self.steps)

    @property
    def latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "request_id": self.request_id,
            "input": self.input,
            "route": self.route,
            "shape": self.shape,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "answer": self.answer,
            "actions": self.actions,
            "cost": round(self.cost, 4),
            "latency_ms": round(self.latency_ms, 2),
            "steps": [
                {"node": s.node, "output": s.output, "cost": s.cost,
                 "latency_ms": round(s.latency_ms, 2), "ok": s.ok, "error": s.error}
                for s in self.steps
            ],
        }
        if self.propensity is not None:
            d["propensity"] = round(self.propensity, 6)
        return d
