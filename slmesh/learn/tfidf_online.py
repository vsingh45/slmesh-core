"""Guarded online learning for the tfidf-lr node.

Labelled feedback is applied to a *candidate* copy of the model. The candidate replaces the live
model only if it does not get worse on a fixed guard set (a small labelled set that is never
trained on). Every accepted update is saved as a numbered snapshot, so a bad batch can be rolled
back and the running version is always known. Implicit feedback (no label) is ignored here.
"""
from __future__ import annotations

from pathlib import Path

from ..backends.tfidf import TfidfLRBackend


def guard_score(model: TfidfLRBackend, guard: list[tuple[str, str]]) -> tuple[float, float]:
    """(accuracy, scam recall) on the guard set; recall is the safety-critical number."""
    ok = sum((model.pos if model.prob_positive(t) >= 0.5 else model.neg) == y for t, y in guard)
    pos = [(t, y) for t, y in guard if y == model.pos]
    rec = sum(model.prob_positive(t) >= 0.5 for t, _ in pos) / len(pos) if pos else 1.0
    return ok / len(guard), rec


class OnlineTfidf:
    def __init__(self, model: TfidfLRBackend, guard: list[tuple[str, str]],
                 snapshot_dir: str | Path | None = None, batch: int = 20, lr: float = 0.5,
                 tol: float = 0.01):
        if not guard:
            raise ValueError("a non-empty guard set is required")
        self.model, self.guard, self.batch, self.lr, self.tol = model, guard, batch, lr, tol
        self.dir = Path(snapshot_dir) if snapshot_dir else None
        self.version = 0
        self.buffer: list[tuple[str, str]] = []
        self.accepted = self.rejected = 0
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.model.save(self.dir / "v0.json")

    def feedback(self, text: str, label: str | None) -> bool | None:
        """Add one labelled example. Returns True/False when a batch was accepted/rejected."""
        if label is None:
            return None
        self.buffer.append((text, label))
        return self.flush() if len(self.buffer) >= self.batch else None

    def flush(self) -> bool | None:
        if not self.buffer:
            return None
        cand = self.model.copy()
        for text, label in self.buffer:
            cand.update(text, label, lr=self.lr)
        self.buffer = []
        acc0, rec0 = guard_score(self.model, self.guard)
        acc1, rec1 = guard_score(cand, self.guard)
        if acc1 >= acc0 - self.tol and rec1 >= rec0 - self.tol:
            self.model.coef, self.model.intercept = cand.coef, cand.intercept
            self.version += 1
            self.accepted += 1
            if self.dir:
                self.model.save(self.dir / f"v{self.version}.json")
            return True
        self.rejected += 1
        return False

    def rollback(self, version: int) -> None:
        if not self.dir:
            raise ValueError("no snapshot_dir configured")
        old = TfidfLRBackend(self.dir / f"v{version}.json")
        self.model.coef, self.model.intercept = old.coef, old.intercept
