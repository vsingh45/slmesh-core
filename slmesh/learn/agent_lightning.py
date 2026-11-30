"""Agent Lightning wiring (v0.3 target — scaffold, not yet verified end-to-end).

How SLMesh fits Agent Lightning v1.0's "train with the real harness" model:

1. The Agent Lightning runner starts an OpenAI-compatible proxy and exposes its
   URL to the agent process (its examples read it from AGL_OPENAI_BASE_URL).
2. In mesh.yaml, mark the backend that serves the model you want to train with
   `trainable: true` and set `learn: {mode: agent-lightning}`. SLMesh then sends
   that backend's calls through the proxy, so the trainer sees real rollouts.
3. After each request, report the reward for that rollout.

Status: the old scaffold's placeholder is replaced. `report_reward` now posts the reward to AGL_EVENT_URL with the Bearer key AGL_KEY (the way
Agent Lightning's calc_x example does), and only inside a process Agent Lightning started for a rollout, where AGL_OPENAI_BASE_URL is that rollout's
proxy URL (so reading it once at start-up is correct there, and wrong in a long-running server). For training the router itself use
`learn/agl_router.py` and the `agl-rl` trainer. This scaffold has not been run inside Agent Lightning; the router's own run status is in docs/agent-lightning.md.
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
    url, key = os.environ.get("AGL_EVENT_URL"), os.environ.get("AGL_KEY")
    if proxy_active() and url and key:
        from .agl_router import post_reward
        post_reward(url, key, reward)
