"""Learned router v0: a LinUCB contextual bandit over routes.

Why a bandit first: it learns online from one reward per request, needs no GPU,
and gives a strong, interpretable baseline. The RL-trained LLM router (via
Agent Lightning) is the next step and must beat this.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..bus import Context
from .base import ROUTES
from .features import FEATURE_NAMES, featurize


class LinUCBPlanner:
    def __init__(self, routes: list[str] | None = None, alpha: float = 0.6,
                 learn_online: bool = True, seed: int = 0):
        self.routes = routes or list(ROUTES)
        self.alpha = alpha
        self.learn_online = learn_online
        d = len(FEATURE_NAMES)
        self.A = {r: np.eye(d) for r in self.routes}
        self.b = {r: np.zeros(d) for r in self.routes}
        self.rng = np.random.default_rng(seed)
        self.name = f"linucb(alpha={alpha}{'' if learn_online else ',frozen'})"

    def _x(self, ctx: Context) -> np.ndarray:
        x = ctx.meta.get("_x")
        if x is None:
            x = featurize(ctx.user_text)
            ctx.meta["_x"] = x
        return x

    def scores(self, ctx: Context) -> dict[str, float]:
        x = self._x(ctx)
        out = {}
        for r in self.routes:
            A_inv = np.linalg.inv(self.A[r])
            theta = A_inv @ self.b[r]
            out[r] = float(theta @ x + self.alpha * np.sqrt(x @ A_inv @ x))
        return out

    def choose(self, ctx: Context) -> str:
        s = self.scores(ctx)
        best = max(s.values())
        ties = [r for r, v in s.items() if abs(v - best) < 1e-9]
        return str(self.rng.choice(ties))

    def update(self, ctx: Context, route: str, reward: float) -> None:
        if not self.learn_online:
            return
        x = self._x(ctx)
        self.A[route] += np.outer(x, x)
        self.b[route] += reward * x

    def freeze(self) -> None:
        self.learn_online = False
        self.alpha = 0.0  # pure exploitation once frozen
        self.name = self.name.replace(")", ",frozen)") if "frozen" not in self.name else self.name

    # --- persistence: the router weights are the shippable artifact -------- #
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "routes": self.routes, "alpha": self.alpha, "features": FEATURE_NAMES,
            "A": {r: self.A[r].tolist() for r in self.routes},
            "b": {r: self.b[r].tolist() for r in self.routes},
        }))

    @classmethod
    def load(cls, path: str | Path, learn_online: bool = False) -> "LinUCBPlanner":
        d = json.loads(Path(path).read_text())
        if d["features"] != FEATURE_NAMES:
            raise ValueError("router was trained with different features; retrain or pin versions")
        p = cls(d["routes"], d["alpha"], learn_online)
        p.A = {r: np.array(v) for r, v in d["A"].items()}
        p.b = {r: np.array(v) for r, v in d["b"].items()}
        return p
