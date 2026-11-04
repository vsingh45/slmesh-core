"""Post-classification learned router.

The pre-router (`LinUCBPlanner`) must choose a route before any model runs, so it
only sees weak text features. This planner always runs the classifier first and
then learns, from the classifier's label and confidence plus the text features,
whether to STOP (trust the classifier), call the SECURITY model, or ESCALATE to
the big model. It learns the escalation policy that the rules cascade hard-codes
as confidence thresholds, and it does not assume confidence is calibrated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..bus import Context
from .features import FEATURE_NAMES, featurize

POST_ROUTE = "post"
ACTIONS = ("stop", "security", "escalate")
BUCKETS = (0.6, 0.8, 0.95)  # upper edges: [<0.6, 0.6-0.8, 0.8-0.95, >=0.95]
POST_FEATURE_NAMES = (FEATURE_NAMES + ["cls_scam", "cls_conf"]
                      + [f"conf_b{i}" for i in range(4)] + [f"scam_x_b{i}" for i in range(4)])


def bucket(conf: float) -> int:
    return sum(conf >= e for e in BUCKETS)


def featurize_post(text: str, label: str | None, conf: float | None) -> np.ndarray:
    """Text features + classifier label/confidence. label=None (classifier failed) gives
    all-zero classifier features, so the policy learns a separate 'no signal' behaviour."""
    base = featurize(text)
    extra = np.zeros(2 + 4 + 4)
    if label is not None and conf is not None:
        b = bucket(conf)
        extra[0] = float(label == "scam")
        extra[1] = conf
        extra[2 + b] = 1.0
        if label == "scam":
            extra[6 + b] = 1.0
    return np.concatenate([base, extra])


class PostClassPlanner:
    def __init__(self, alpha: float = 0.6, learn_online: bool = True, seed: int = 0):
        self.alpha = alpha
        self.learn_online = learn_online
        d = len(POST_FEATURE_NAMES)
        self.A = {a: np.eye(d) for a in ACTIONS}
        self.b = {a: np.zeros(d) for a in ACTIONS}
        self.rng = np.random.default_rng(seed)
        self.name = f"post-linucb(alpha={alpha}{'' if learn_online else ',frozen'})"

    # --- Planner protocol: the pre-step is fixed, the learning happens in decide() --- #
    def choose(self, ctx: Context) -> str:
        return POST_ROUTE

    def decide(self, ctx: Context, available: list[str] | tuple[str, ...] = ACTIONS) -> str:
        """Pick the next action after the classifier ran (its result is on the bus)."""
        cls = ctx.get("classify")
        x = featurize_post(ctx.user_text, cls and cls["label"], cls and cls["confidence"])
        scores = {}
        for a in available:
            A_inv = np.linalg.inv(self.A[a])
            scores[a] = float((A_inv @ self.b[a]) @ x + self.alpha * np.sqrt(x @ A_inv @ x))
        best = max(scores.values())
        ties = [a for a, v in scores.items() if abs(v - best) < 1e-9]
        action = str(self.rng.choice(ties))
        ctx.meta["_post_x"], ctx.meta["_post_action"] = x, action
        return action

    def update(self, ctx: Context, route: str, reward: float) -> None:
        if not self.learn_online or "_post_action" not in ctx.meta:
            return
        x, a = ctx.meta["_post_x"], ctx.meta["_post_action"]
        self.A[a] += np.outer(x, x)
        self.b[a] += reward * x

    def freeze(self) -> None:
        self.learn_online = False
        self.alpha = 0.0
        if "frozen" not in self.name:
            self.name = self.name.replace(")", ",frozen)")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "alpha": self.alpha, "features": POST_FEATURE_NAMES,
            "A": {a: self.A[a].tolist() for a in ACTIONS}, "b": {a: self.b[a].tolist() for a in ACTIONS}}))

    @classmethod
    def load(cls, path: str | Path, learn_online: bool = False) -> "PostClassPlanner":
        d = json.loads(Path(path).read_text())
        if d["features"] != POST_FEATURE_NAMES:
            raise ValueError("router was trained with different features; retrain or pin versions")
        p = cls(d["alpha"], learn_online)
        p.A = {a: np.array(v) for a, v in d["A"].items()}
        p.b = {a: np.array(v) for a, v in d["b"].items()}
        return p
