"""Guarded online learning for the tfidf-lr node.

Labelled feedback is applied to a *candidate* copy of the model. The candidate replaces the live
model only if the shared Guard (learn/guard.py) accepts it. Every accepted update is saved as a
numbered snapshot, so a bad batch can be rolled back. Implicit feedback (no label) is ignored, and
feedback that near-duplicates a guard text is not trained on, so the guard stays a fair test.
"""
from __future__ import annotations

from pathlib import Path

from ..backends.tfidf import TfidfLRBackend
from .guard import Guard


def guard_metrics(model: TfidfLRBackend, guard: Guard) -> dict[str, float]:
    return guard.metrics([model.prob_positive(t) for t in guard.texts])


class OnlineTfidf:
    def __init__(self, model: TfidfLRBackend, guard: Guard, snapshot_dir: str | Path | None = None,
                 batch: int = 20, lr: float = 0.5):
        self.model, self.guard, self.batch, self.lr = model, guard, batch, lr
        self.dir = Path(snapshot_dir) if snapshot_dir else None
        self.version = 0
        self.buffer: list[tuple[str, str]] = []
        self.accepted = self.rejected = self.skipped = 0
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.model.save(self.dir / "v0.json")

    def feedback(self, text: str, label: str | None) -> bool | None:
        """Add one labelled example. Returns True/False when a batch was accepted/rejected."""
        if label is None:
            return None
        if self.guard.near(text):
            self.skipped += 1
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
        if self.guard.accepts(guard_metrics(self.model, self.guard), guard_metrics(cand, self.guard)):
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
