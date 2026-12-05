"""Planner interface and the named judging routes.

A *route* is a judging strategy: which nodes decide the verdict, in what order.
After the verdict, the mesh always runs the post-steps (act, explain) if configured.
"""
from __future__ import annotations

from typing import Protocol

from ..bus import Context

# Routes the planners can choose from. Kept small on purpose: a learned router
# over a handful of meaningful strategies is easier to train and to explain.
ROUTES = {
    "small":     "classifier only",
    "small>sec": "classifier, then security model decides",
    "sec":       "security model only",
    "big":       "escalate straight to the big generalist",
    "cascade":   "classifier; if unsure, security; if still unsure, big",
}


# Routes that fixed planners and the mesh understand but the learned pre-router does not pick
# from (adding them to ROUTES would change its action set and invalidate earlier results).
NODE_ROUTE = "node:"  # "node:<name>": a router that names one node (slmesh auto)
GATED_ROUTE = "small>sec?esc"
EXTRA_ROUTES = {
    GATED_ROUTE: "first stage, then security; escalate only if security is unsure, "
                 "and the escalation model may flip the verdict only if more confident than security",
}


class Planner(Protocol):
    name: str

    def choose(self, ctx: Context) -> str: ...
    def update(self, ctx: Context, route: str, reward: float) -> None: ...


class FixedPlanner:
    """Always uses one route. Baselines B-small, B-sec, B-big."""

    def __init__(self, route: str):
        if route not in ROUTES and route not in EXTRA_ROUTES:
            raise ValueError(f"unknown route {route}")
        self.route = route
        self.name = f"fixed:{route}"

    def choose(self, ctx: Context) -> str:
        return self.route

    def update(self, ctx: Context, route: str, reward: float) -> None:
        pass
