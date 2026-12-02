"""Topic planner: send a request to the security model only when it is about security, by topic, whatever the small model thinks.

The cascade (`planner: rules`) asks the small classifier first and moves on to the security model only when the small model is
unsure; that is a confidence rule, not a topic rule. This planner decides before any model is called: a TF-IDF + logistic
regression model (the tool's `tfidf-lr` JSON, numpy only at serving time) gives p(security topic); at or above `threshold`
the request takes route `hit` (default "sec": the security model only), otherwise route `miss` (default "small": the
classifier only, the security model is never called).

    planner: { type: topic, model: topic_router/model.json, threshold: 0.5 }

Train the model with scripts/train_topic_router.py (or any tfidf-lr JSON where the positive class means "security topic").
"""
from __future__ import annotations

from pathlib import Path

from ..backends.tfidf import TfidfLRBackend
from ..bus import Context
from .base import EXTRA_ROUTES, ROUTES


class TopicPlanner:
    name = "topic"

    def __init__(self, model: str | Path, threshold: float = 0.5, hit: str = "sec", miss: str = "small"):
        for r in (hit, miss):
            if r not in ROUTES and r not in EXTRA_ROUTES:
                raise ValueError(f"unknown route {r}")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.model = TfidfLRBackend(model)
        self.threshold, self.hit, self.miss = float(threshold), hit, miss

    def choose(self, ctx: Context) -> str:
        p = self.model.prob_positive(ctx.user_text)
        ctx.meta["topic_p"] = p
        return self.hit if p >= self.threshold else self.miss

    def update(self, ctx: Context, route: str, reward: float) -> None:
        pass
