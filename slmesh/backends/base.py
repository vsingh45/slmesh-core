"""Backend interface: where model weights actually run. SLMesh never reimplements inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..types import Message


@dataclass
class Completion:
    text: str
    latency_ms: float
    logprobs: list[dict] | None = None  # per generated token: {token, logprob, top_logprobs: [...]}


class Backend(Protocol):
    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None) -> Completion: ...
    # Backends that can return token logprobs also accept `logprobs: int` (how many top alternatives);
    # Node passes it only to nodes configured with `confidence: logprobs`.


class BackendError(RuntimeError):
    pass
