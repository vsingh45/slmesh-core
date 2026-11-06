"""Backend interface: where model weights actually run. SLMesh never reimplements inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..types import Message


@dataclass
class Completion:
    text: str
    latency_ms: float


class Backend(Protocol):
    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None) -> Completion: ...


class BackendError(RuntimeError):
    pass
