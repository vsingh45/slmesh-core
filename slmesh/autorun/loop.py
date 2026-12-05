"""Keep learning while serving: every labelled feedback updates the bandit at once and is kept; after `auto.min_new` new ones a batch
round (bake-off of the new rows, nodes, router, guard) runs in the background, and the mesh switches only to what the guard accepted."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping

from ..types import Trace
from .bakeoff import reward
from .data import HeldOut, is_correct, item_id
from .pipeline import Deps, Setup, deployed_mesh, prepare, train_round


class AutoLoop:
    def __init__(self, setup: Setup, mesh, deps: Deps):
        self.s, self.mesh, self.deps = setup, mesh, deps
        self.min_new = int(setup.opts.get("min_new", 200))
        self.path = setup.work / "feedback.jsonl"
        self.state_path = setup.work / "bandit.json"
        self.used = int(setup.opts.get("_used", 0)) or self._count()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        split = json.loads((setup.work / "split.json").read_text())
        metrics = [r["metric"] for r in split["train"]]
        self.metric = max(set(metrics), key=metrics.count) if metrics else "label"
        if self.state_path.exists():
            mesh.planner.bandit.table = json.loads(self.state_path.read_text())
        mesh.planner.on_update = self._save_bandit
        mesh.autoloop = self

    def _save_bandit(self) -> None:
        self.state_path.write_text(json.dumps(self.mesh.planner.bandit.table))

    def _count(self) -> int:
        return len(self.path.read_text().splitlines()) if self.path.exists() else 0

    def feedback(self, ctx, trace: Trace, answer: str | None = None, reward_value: float | None = None,
                 domain: str | None = None, metric: str | None = None) -> float | None:
        """`answer` is the right answer. Returns the reward given to the bandit."""
        row = None
        if answer is not None:
            hit = self.mesh.planner.bandit.fallback.topic_hit(ctx.user_text)
            domain = domain or self.s.specialists.get(hit, "general")
            row = {"id": item_id(ctx.user_text), "text": ctx.user_text, "answer": str(answer), "domain": domain, "task": domain,
                   "metric": metric or self.metric}
            if reward_value is None:
                node = self.mesh.nodes[trace.route.split(":", 1)[1]]
                got = trace.verdict if trace.verdict is not None else trace.answer
                reward_value = reward({"correct": is_correct({"answer": got}, row), "cost": node.card.cost_units})
        if reward_value is not None:
            self.mesh.planner.update(ctx, trace.route, float(reward_value))
        if row is not None:
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self.notify()
        return reward_value

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def notify(self) -> bool:
        n = self._count()
        if self.running or n - self.used < self.min_new:
            return False
        self.used = n
        self._thread = threading.Thread(target=self.retrain, name="slmesh-auto", daemon=True)
        self._thread.start()
        return True

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def merged_split(self) -> Mapping[str, Any]:
        """The saved split with the feedback rows added to train (never to guard or test, and nothing near-duplicate to them)."""
        sp = json.loads((self.s.work / "split.json").read_text())
        held = HeldOut([r["text"] for r in sp["guard"] + sp["test"]], [r["text"] for part in sp.values() for r in part])
        train = {r["id"]: r for r in sp["train"]}
        for line in self.path.read_text().splitlines() if self.path.exists() else []:
            r = json.loads(line)
            if not held(r["text"]):
                train[r["id"]] = r  # the latest answer for a text wins
        sp["train"] = list(train.values())
        return sp

    def retrain(self) -> None:
        try:
            s = prepare(self.s.config, self.deps, self.s.router_model, self.s.opts.get("_trainer"))
            report = train_round(s, self.merged_split(), self.deps)
            new = deployed_mesh(s, self.deps)
            new.planner.bandit.table = self.mesh.planner.bandit.table
            with self.mesh.lock:
                self.mesh.nodes = new.nodes
                new.planner.mesh = self.mesh
                new.planner.on_update = self._save_bandit
                self.mesh.planner = new.planner
            self.error = None
            self.deps.out(f"slmesh auto: batch round done, version {report['version']}, live router {report['live_router']}")
        except Exception as e:  # a failed round never takes the server down
            self.error = f"{type(e).__name__}: {e}"
            self.s.registry.decision("batch round", False, self.error)
            self.deps.out(f"slmesh auto: batch round failed, still serving the same version: {self.error}")
