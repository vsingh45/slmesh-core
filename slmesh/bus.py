"""Context bus: the one shared record that nodes read from and write to."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import StepResult


@dataclass
class Context:
    user_text: str
    results: dict[str, StepResult] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def put(self, result: StepResult) -> None:
        self.results[result.node] = result

    def get(self, node: str) -> dict[str, Any] | None:
        r = self.results.get(node)
        return r.output if r and r.ok else None

    def summary(self) -> str:
        """Compact text view of upstream results, for nodes that need it."""
        parts = []
        for name, r in self.results.items():
            if r.ok:
                parts.append(f"[{name}] {r.output}")
        return "\n".join(parts)
