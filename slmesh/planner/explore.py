"""Epsilon exploration around any planner, with the probability of each choice recorded.

Logged feedback only tells you how the route that was actually used turned out. If the logging planner always picks
the same route for similar messages, no other route is ever observed, and a router trained from the log can only copy
it. With probability `epsilon` this wrapper picks a route uniformly at random instead, and stores the probability it had
of choosing the route it used (`trace.propensity`), which off-policy estimates need (learn/replay.py). It is off by
default: every exploratory request is served by a possibly worse route, a real cost to real users.

The recorded probability is exact when the wrapped planner is deterministic (fixed, rules); for a planner that breaks
ties at random (the LinUCB bandit) it is an approximation.
"""
from __future__ import annotations

import numpy as np

from ..bus import Context
from .base import ROUTES


class ExploringPlanner:
    def __init__(self, inner, epsilon: float = 0.1, routes: list[str] | None = None, seed: int = 0):
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        self.inner = inner
        self.epsilon = float(epsilon)
        self.routes = list(routes or ROUTES)
        self.rng = np.random.default_rng(seed)
        self.name = f"explore({inner.name}, eps={self.epsilon})"

    def choose(self, ctx: Context) -> str:
        base = self.inner.choose(ctx)
        k = len(self.routes)
        route = self.routes[int(self.rng.integers(k))] if self.rng.random() < self.epsilon else base
        explore_mass = self.epsilon / k if route in self.routes else 0.0
        ctx.meta["propensity"] = ((1.0 - self.epsilon) if route == base else 0.0) + explore_mass
        return route

    def update(self, ctx: Context, route: str, reward: float) -> None:
        self.inner.update(ctx, route, reward)

    def __getattr__(self, name: str):  # decide(), freeze(), save() ... belong to the wrapped planner
        return getattr(self.inner, name)
