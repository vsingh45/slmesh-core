"""One guard for every learner (tfidf online updates and fine-tuning alike).

A guard is a fixed, labelled set that learning never trains on. A candidate model replaces the
live one only if, on the guard, log-loss does not rise by more than `tol` and neither class's
recall drops by more than `tol`. Rules that keep the check meaningful:
  - at least MIN_SIZE items and both classes present (a 30-item guard flips on one message),
  - tol >= 1/len(guard) (a tolerance below one item's worth would reject noise),
  - frozen after construction: feedback and training data never enter it, and training data
    near-duplicate (Jaccard >= 0.8) to a guard text is dropped.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable, Sequence

MIN_SIZE = 100
JACCARD = 0.8
_TOK = re.compile(r"(?u)\b\w\w+\b")
_EPS = 1e-9


def token_set(text: str) -> frozenset[str]:
    return frozenset(_TOK.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class NearDup:
    """Near-duplicate test against a fixed reference set of texts (guard and/or test)."""

    def __init__(self, texts: Iterable[str], threshold: float = JACCARD):
        self.sets = [token_set(t) for t in texts]
        self.threshold = threshold

    def __call__(self, text: str) -> bool:
        s = token_set(text)
        return any(jaccard(s, r) >= self.threshold for r in self.sets)


class Guard:
    def __init__(self, items: Sequence[tuple[str, str]], tol: float = 0.01, min_size: int = MIN_SIZE):
        self.items = tuple((t, y) for t, y in items)
        n = len(self.items)
        if n < min_size:
            raise ValueError(f"guard set has {n} items; at least {min_size} are required")
        if tol < 1.0 / n - _EPS:
            raise ValueError(f"tol={tol} is below one item's worth (1/{n}={1.0 / n:.4f})")
        self.pos = sum(y == "scam" for _, y in self.items)
        if self.pos == 0 or self.pos == n:
            raise ValueError("guard set must contain both scam and benign items")
        self.tol = tol
        self.texts = tuple(t for t, _ in self.items)
        self.near = NearDup(self.texts)

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> "Guard":
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        return cls([(r["text"], r["label"]) for r in rows], **kw)

    @property
    def sha(self) -> str:
        blob = json.dumps(sorted(self.items), ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def metrics(self, p_scam: Sequence[float]) -> dict[str, float]:
        """p_scam[i] is the model's probability that guard item i is a scam."""
        if len(p_scam) != len(self.items):
            raise ValueError("need one probability per guard item")
        ll = tp = tn = 0.0
        for p, (_, y) in zip(p_scam, self.items):
            p = min(max(float(p), 1e-12), 1 - 1e-12)
            if y == "scam":
                ll -= math.log(p); tp += p >= 0.5
            else:
                ll -= math.log(1 - p); tn += p < 0.5
        n = len(self.items)
        return {"logloss": ll / n, "scam_recall": tp / self.pos, "benign_recall": tn / (n - self.pos)}

    def accepts(self, old: dict[str, float], new: dict[str, float]) -> bool:
        return (new["logloss"] <= old["logloss"] + self.tol + _EPS
                and new["scam_recall"] >= old["scam_recall"] - self.tol - _EPS
                and new["benign_recall"] >= old["benign_recall"] - self.tol - _EPS)
