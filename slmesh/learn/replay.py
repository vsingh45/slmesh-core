"""Offline replay: turn logged requests and their feedback into rollouts a router can be trained or scored on.

A rollout is one logged request: the message, the route the logging planner used, the probability it had of using it
(if it explored), and the reward that the feedback maps to (learn/rewards.py: accepted +1, reported +1, dismissed +0.3,
undone -1, or a label-based reward, each minus the cost of what was run). The reward is only known for the logged route.
Everything here is plain Python; training on these rollouts happens elsewhere (docs/AGL_RL_DESIGN.md).

Two ways to use a reward that exists for one route only:
  matched: a new policy gets the logged reward when it picks the logged route, and None (unknown) otherwise;
  ips:     inverse-propensity weighting, reward / propensity when the routes match and 0 otherwise. Unbiased only if
           the logged propensities are right and every route had a chance of being logged (see planner/explore.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from ..types import StepResult, Trace
from .events import FeedbackLog
from .rewards import IMPLICIT, RewardConfig, explicit_reward, implicit_reward


@dataclass(frozen=True)
class Rollout:
    request_id: str
    text: str
    logged_route: str
    reward: float
    cost: float
    propensity: float | None = None
    event: str | None = None
    label: str | None = None


def _trace(row: dict) -> Trace:
    """A minimal Trace rebuilt from a logged trace dict: enough for the reward functions (verdict and cost)."""
    t = Trace(request_id=row["request_id"], input=row.get("input", ""), route=row.get("route", ""),
              verdict=row.get("verdict"), confidence=row.get("confidence"))
    t.steps = [StepResult(node="logged", output={}, cost=float(row.get("cost", 0.0)))]
    return t


def load_rollouts(traces_path: str | Path, events_path: str | Path,
                  cfg: RewardConfig = RewardConfig()) -> tuple[list[Rollout], dict[str, int]]:
    """Join the trace log (learn.log) with the feedback log (learn.events) on request_id. If a request has several
    feedback rows the last one wins. Returns (rollouts, how many rows were skipped and why)."""
    traces: dict[str, dict] = {}
    for line in Path(traces_path).read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        traces[row["request_id"]] = row
    latest: dict[str, dict] = {}
    for ev in FeedbackLog(events_path).rows():
        latest[ev["request_id"]] = ev
    skipped = {"no_trace": 0, "no_verdict": 0, "no_usable_feedback": 0}
    out = []
    for rid, ev in latest.items():
        row = traces.get(rid)
        if row is None:
            skipped["no_trace"] += 1
            continue
        if row.get("verdict") is None:
            skipped["no_verdict"] += 1
            continue
        tr = _trace(row)
        if ev.get("label") in ("scam", "benign"):
            reward = explicit_reward(tr, ev["label"], cfg)
        elif ev.get("event") in IMPLICIT:
            reward = implicit_reward(tr, ev["event"], cfg)
        elif ev.get("reward") is not None:
            reward = float(ev["reward"])
        else:
            skipped["no_usable_feedback"] += 1
            continue
        out.append(Rollout(rid, row["input"], row["route"], reward, float(row.get("cost", 0.0)),
                           row.get("propensity"), ev.get("event"), ev.get("label")))
    return out, skipped


def replay_reward(route: str, r: Rollout, mode: str = "matched") -> float | None:
    """The reward a policy that picked `route` for this logged request can be credited with."""
    if mode not in ("matched", "ips"):
        raise ValueError(f"unknown replay mode {mode!r}; use 'matched' or 'ips'")
    if route != r.logged_route:
        return None if mode == "matched" else 0.0
    if mode == "matched":
        return r.reward
    if not r.propensity or r.propensity <= 0:
        raise ValueError(f"request {r.request_id} has no logged propensity; run with learn.explore to log it")
    return r.reward / r.propensity


def ips_value(policy: Callable[[str], dict[str, float]], rollouts: Iterable[Rollout],
              self_normalised: bool = False) -> float:
    """Estimated mean reward of `policy` (text -> {route: probability}) from logged rollouts.
    Plain IPS is unbiased but noisy; self-normalised IPS divides by the summed weights instead of n (biased, steadier)."""
    num, wsum, n = 0.0, 0.0, 0
    for r in rollouts:
        if not r.propensity or r.propensity <= 0:
            raise ValueError(f"request {r.request_id} has no logged propensity")
        w = policy(r.text).get(r.logged_route, 0.0) / r.propensity
        num += w * r.reward
        wsum += w
        n += 1
    if n == 0:
        raise ValueError("no rollouts")
    return num / wsum if self_normalised and wsum > 0 else num / n


def to_tasks(rollouts: Iterable[Rollout], path: str | Path) -> int:
    """Write rollouts as a task file (one JSON object per line) for a trainer that replays them."""
    n = 0
    with open(path, "w") as f:
        for r in rollouts:
            f.write(json.dumps({"request_id": r.request_id, "text": r.text, "logged_route": r.logged_route,
                                "logged_reward": r.reward, "propensity": r.propensity, "event": r.event}) + "\n")
            n += 1
    return n
