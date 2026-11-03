"""Agent Lightning wiring (v0.3 target — scaffold, not yet verified end-to-end).

How SLMesh fits Agent Lightning v1.0's "train with the real harness" model:

1. The Agent Lightning runner starts an OpenAI-compatible proxy and exposes its
   URL to the agent process (its examples read it from AGL_OPENAI_BASE_URL).
2. In mesh.yaml, mark the backend that serves the model you want to train with
   `trainable: true` and set `learn: {mode: agent-lightning}`. SLMesh then sends
   that backend's calls through the proxy, so the trainer sees real rollouts.
3. After each request, report the reward for that rollout.

TODO before relying on this: check the Agent Lightning v1.0 docs for the exact
reward-reporting API and rollout-ID handshake, then fill in `report_reward`.
Until then, rewards are written to a JSONL file the trainer can ingest.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..types import Trace

AGL_ENV = "AGL_OPENAI_BASE_URL"


def proxy_active() -> bool:
    return bool(os.environ.get(AGL_ENV))


class RolloutLog:
    """Append-only (trace, reward) records — the training data for the router."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def write(self, trace: Trace, reward: float, source: str = "explicit") -> None:
        rec = {"ts": time.time(), "reward": reward, "reward_source": source, **trace.to_dict()}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def report_reward(trace: Trace, reward: float, log: RolloutLog | None = None) -> None:
    """Send the reward to Agent Lightning if its proxy is active; always log locally."""
    if log:
        log.write(trace, reward)
    if proxy_active():
        # Placeholder: wire to the Agent Lightning v1.0 reward API here.
        pass
