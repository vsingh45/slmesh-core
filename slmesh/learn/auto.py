"""Opt-in automatic retraining while the mesh serves (learn.tune.auto: true).

After each labelled feedback, if the tuner is due (at least min_new new labels since the last run) and no run is
in progress, one guard-gated tuning run starts in a background thread. If the guard accepts the candidate, the live
node switches to it; if not, the live node is unchanged. Every run is a numbered entry in the tune registry, so
`slmesh tune status` shows it and `slmesh tune rollback N` undoes it.

Evidence and its limit (research blocks L7-L9, REAL Banking77 data, simulated label noise): with correct labels this
learns as well as training on everything at once; with 20% wrong labels it beats no guard on average, but in about 1
of 20 streams the guard still accepted a version that was worse on the test set. Hence off by default, and meant for
labels you trust.
Only trainers that can serve their own artifact in-process (today: tfidf-lr) are supported.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from typing import Any, Callable

from .tune import Tuner


class AutoRetrainer:
    def __init__(self, tuner: Tuner, log: Callable[[str], None] = print, lock: Any = None):
        if not hasattr(tuner.trainer, "serve"):
            raise ValueError(f"learn.tune.auto needs a trainer that can serve its artifact; "
                             f"'{tuner.trainer.name}' cannot (use slmesh tune run instead)")
        self.tuner, self.log = tuner, log
        self.request_lock = lock  # the mesh's request lock: the model is never swapped mid-request
        self.served: int | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last: dict[str, Any] | None = None
        self.error: str | None = None
        self._failed_at: int | None = None  # label count when the last run failed (no registry entry is written)

    def apply_active(self) -> None:
        """Serve the registry's active version (0 = the untuned model)."""
        t = self.tuner
        art = t.registry["versions"][t.active - 1]["artifact"] if t.active else None
        with self.request_lock if self.request_lock is not None else nullcontext():
            t.trainer.serve(t.node, art)
        self.served = t.active

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def notify(self) -> bool:
        """Start a background run if one is due and none is running. Returns True if one started."""
        with self._lock:
            if self.running:
                return False
            due = self.tuner.due()  # also reloads the registry from disk
            if self.served is not None and self.tuner.active != self.served:
                self.log(f"slmesh: registry says v{self.tuner.active} (rollback from the CLI?); serving it now")
                self.apply_active()
            if not due:
                return False
            # after a failed run, wait for min_new more labels instead of retrying on every label
            if (self._failed_at is not None
                    and self.tuner.store.count() - self._failed_at < self.tuner.min_new):
                return False
            self._thread = threading.Thread(target=self._run, name="slmesh-retrain", daemon=True)
            self._thread.start()
            return True

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        t0 = time.perf_counter()
        n_rows = self.tuner.store.count()
        try:
            e = self.tuner.tune()
            if e["accepted"]:
                self.apply_active()
        except Exception as ex:  # a failed run must never take the server down
            self.error, self._failed_at = f"{type(ex).__name__}: {ex}", n_rows
            self.log(f"slmesh: automatic retraining failed: {self.error}; "
                     f"will retry after {self.tuner.min_new} more labels")
            return
        self.last, self.error, self._failed_at = e, None, None
        b, a = e["guard_before"], e["guard_after"]
        self.log(f"slmesh: retrained {self.tuner.node.name} v{e['v']} on {e['n_examples']} examples in "
                 f"{time.perf_counter() - t0:.1f}s: {'ACCEPTED' if e['accepted'] else 'rejected'} "
                 f"(guard log-loss {b['logloss']:.3f} -> {a['logloss']:.3f}); serving v{self.tuner.active}")
