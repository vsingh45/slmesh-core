"""Reward functions. One number per finished request.

Asymmetric on purpose: missing a scam (false negative) is much worse for the
user than a false alarm, and cost is a soft penalty.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Trace


@dataclass
class RewardConfig:
    correct: float = 1.0
    false_alarm: float = 0.0        # said scam, was benign
    missed_scam: float = -1.0       # said benign, was scam
    cost_weight: float = 0.3        # penalty per cost_ref units spent
    cost_ref: float = 40.0          # one big-model call ≈ full cost penalty


def explicit_reward(trace: Trace, truth: str, cfg: RewardConfig = RewardConfig()) -> float:
    """Ground truth is known (labelled data, or the user confirmed it)."""
    if trace.verdict == truth:
        base = cfg.correct
    elif truth == "scam":
        base = cfg.missed_scam
    else:
        base = cfg.false_alarm
    return base - cfg.cost_weight * (trace.cost / cfg.cost_ref)


# Implicit signals from the app. Each maps to an estimate of "was the verdict right".
IMPLICIT = {
    "accepted": 1.0,      # user followed the advice (blocked / ignored the message)
    "dismissed": 0.3,     # closed the alert without acting — weak signal
    "undone": -1.0,       # user undid the block / marked "this is my real bank"
    "reported": 1.0,      # user also reported it as scam
}


def implicit_reward(trace: Trace, event: str, cfg: RewardConfig = RewardConfig()) -> float:
    if event not in IMPLICIT:
        raise ValueError(f"unknown feedback event '{event}'. Known: {sorted(IMPLICIT)}")
    return IMPLICIT[event] - cfg.cost_weight * (trace.cost / cfg.cost_ref)
