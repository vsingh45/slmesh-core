"""The guard for a router: same job as learn/guard.py, but the thing being checked is a route choice.

A classifier guard holds labelled messages and compares p(scam). A router guard holds labelled messages **and what every
route would have produced for each of them** (its verdict and its cost). A candidate router is scored by looking up, for
each guard message, the outcome of the route it picks, and turning that into the same reward the trainer uses
(learn/rewards.py: right or wrong, minus a cost term). It replaces the live router only if, against the current one:
  - mean reward does not drop by more than `tol`,
  - recall of scam messages and of benign messages each do not drop by more than `tol`, and
  - mean cost does not rise by more than `cost_tol` (relative). Accuracy alone is not enough: a router that always escalates
    can keep accuracy and triple the cost. Set cost_tol=None to switch this check off.
Rules that keep the check meaningful are the classifier guard's: at least MIN_SIZE messages, both classes present,
tol >= 1/len(guard), frozen after construction, and training data near-duplicate to a guard text is dropped (`texts`, `near`).

The Tuner calls guard.metrics(scorer(artifact)), so a router scorer returns one route name per guard message in place of
p(scam). `collect_outcomes` measures the outcome table by running each route on the guard messages with the real mesh.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..types import StepResult, Trace
from .guard import MIN_SIZE, NearDup
from .rewards import RewardConfig, explicit_reward

_EPS = 1e-9
Outcome = Mapping[str, Any]  # {"verdict": "scam" | "benign" | None, "cost": float}


def _trace(verdict: str | None, cost: float) -> Trace:
    t = Trace(request_id="guard", input="", verdict=verdict)
    t.steps = [StepResult(node="guard", output={}, cost=float(cost))]
    return t


class RewardGuard:
    def __init__(self, items: Sequence[Mapping[str, Any]], cfg: RewardConfig = RewardConfig(), tol: float = 0.02,
                 cost_tol: float | None = 0.10, min_size: int = MIN_SIZE):
        self.items = tuple(dict(i) for i in items)
        n = len(self.items)
        if n < min_size:
            raise ValueError(f"reward guard has {n} items; at least {min_size} are required")
        if tol < 1.0 / n - _EPS:
            raise ValueError(f"tol={tol} is below one item's worth (1/{n}={1.0 / n:.4f})")
        if cost_tol is not None and cost_tol < 0:
            raise ValueError("cost_tol must be >= 0 or None")
        self.labels = tuple(i["label"] for i in self.items)
        if any(y not in ("scam", "benign") for y in self.labels):
            raise ValueError("every guard label must be 'scam' or 'benign'")
        self.pos = sum(y == "scam" for y in self.labels)
        if self.pos == 0 or self.pos == n:
            raise ValueError("reward guard must contain both scam and benign items")
        self.routes = tuple(sorted(self.items[0]["routes"]))
        if len(self.routes) < 2:
            raise ValueError("every guard item needs the outcome of at least two routes")
        for i, it in enumerate(self.items):
            if tuple(sorted(it["routes"])) != self.routes:
                raise ValueError(f"guard item {i} has outcomes for different routes than item 0")
            for r, o in it["routes"].items():
                if "cost" not in o or o.get("verdict") not in ("scam", "benign", None):
                    raise ValueError(f"guard item {i}, route {r}: needs cost and a verdict of scam, benign or null")
        self.cfg, self.tol, self.cost_tol = cfg, tol, cost_tol
        self.texts = tuple(i["text"] for i in self.items)
        self.near = NearDup(self.texts)

    @classmethod
    def from_jsonl(cls, path: str | Path, **kw) -> "RewardGuard":
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        return cls(rows, **kw)

    def to_jsonl(self, path: str | Path) -> None:
        with open(path, "w") as f:
            for it in self.items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    @property
    def sha(self) -> str:
        blob = json.dumps({"items": self.items, "cfg": dataclasses.asdict(self.cfg)}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def _outcome(self, i: int, route: str) -> Outcome:
        try:
            return self.items[i]["routes"][route]
        except KeyError:
            raise ValueError(f"route {route!r} (guard item {i}) has no recorded outcome; known routes: {list(self.routes)}")

    def metrics(self, routes: Sequence[str]) -> dict[str, float]:
        """routes[i] is the route the router picks for guard item i."""
        if len(routes) != len(self.items):
            raise ValueError("need one route per guard item")
        reward = cost = tp = tn = 0.0
        for i, r in enumerate(routes):
            o = self._outcome(i, r)
            y = self.labels[i]
            reward += explicit_reward(_trace(o["verdict"], o["cost"]), y, self.cfg)
            cost += float(o["cost"])
            tp += y == "scam" and o["verdict"] == "scam"
            tn += y == "benign" and o["verdict"] == "benign"
        n = len(self.items)
        return {"reward": reward / n, "cost": cost / n, "scam_recall": tp / self.pos, "benign_recall": tn / (n - self.pos)}

    def accepts(self, old: dict[str, float], new: dict[str, float]) -> bool:
        ok = (new["reward"] >= old["reward"] - self.tol - _EPS
              and new["scam_recall"] >= old["scam_recall"] - self.tol - _EPS
              and new["benign_recall"] >= old["benign_recall"] - self.tol - _EPS)
        if self.cost_tol is not None:
            ok = ok and new["cost"] <= old["cost"] * (1.0 + self.cost_tol) + _EPS
        return ok

    def reference(self) -> dict[str, dict[str, float]]:
        """Metrics of each fixed route and of an oracle that picks the best route per message: the yardsticks a
        candidate router is read against (the oracle is an upper bound no router can reach)."""
        out = {r: self.metrics([r] * len(self.items)) for r in self.routes}
        best = []
        for i, y in enumerate(self.labels):
            best.append(max(self.routes, key=lambda r: explicit_reward(
                _trace(self._outcome(i, r)["verdict"], self._outcome(i, r)["cost"]), y, self.cfg)))
        out["oracle"] = self.metrics(best)
        return out


def collect_outcomes(mesh, labelled: Sequence[tuple[str, str]], routes: Sequence[str]) -> list[dict[str, Any]]:
    """Run every route on every labelled message with the real mesh and record verdict and cost. This calls the models
    len(labelled) x len(routes) times; do it once and keep the file (RewardGuard.to_jsonl). Learning and logging on the
    mesh are switched off for these runs so the measurement does not feed back into anything."""
    from ..planner.base import FixedPlanner
    rows = []
    for text, label in labelled:
        outcomes = {}
        for r in routes:
            probe = dataclasses.replace(mesh, planner=FixedPlanner(r), log_path=None, labels=None, online=None,
                                        auto=None, events=None)
            trace, _ = probe.run(text)
            outcomes[r] = {"verdict": trace.verdict, "cost": round(trace.cost, 4)}
        rows.append({"text": text, "label": label, "routes": outcomes})
    return rows


class RouteChoiceGuard:
    """The guard for a router that names one node (slmesh auto). Items: {"id", "text", "domain", "routes": {node: {"correct", "cost"}}}.
    `specialists` maps a node to the domain it is for. A candidate replaces the live router only if its mean reward on the guard is
    higher, it sends at most `max_misroute` of the off-domain items to a specialist, and its 95th-percentile decision time is within
    `latency_ms`. Reward = correct - cost_weight * cost / cost_ref (learn/rewards.py)."""

    def __init__(self, items: Sequence[Mapping[str, Any]], specialists: Mapping[str, str], cfg: RewardConfig = RewardConfig(),
                 max_misroute: float = 0.02, latency_ms: float = 1500.0, min_size: int = MIN_SIZE):
        self.items, self.specialists = tuple(items), dict(specialists)
        if len(self.items) < min_size:
            raise ValueError(f"router guard has {len(self.items)} items; at least {min_size} are required")
        self.cfg, self.max_misroute, self.latency_ms = cfg, float(max_misroute), float(latency_ms)

    def metrics(self, choices: Sequence[str], latencies: Sequence[float] | None = None) -> dict[str, float]:
        if len(choices) != len(self.items):
            raise ValueError("need one node per guard item")
        reward = correct = cost = 0.0
        off = wrong = on = hit = 0
        for item, node in zip(self.items, choices):
            if node not in item["routes"]:
                raise ValueError(f"node {node!r} has no recorded outcome")
            o = item["routes"][node]
            correct += bool(o["correct"])
            cost += o["cost"]
            reward += (self.cfg.correct if o["correct"] else 0.0) - self.cfg.cost_weight * o["cost"] / self.cfg.cost_ref
            domains = set(self.specialists.values())
            if node in self.specialists and item["domain"] != self.specialists[node]:
                wrong += 1
            off += item["domain"] not in domains
            if item["domain"] in domains:
                on += 1
                hit += self.specialists.get(node) == item["domain"]
        n = len(self.items)
        # misroute: of all items a specialist is not for, how many went to a specialist that is not for them
        outside = off if off else n
        lat = sorted(latencies or [0.0])
        return {"reward": reward / n, "accuracy": correct / n, "cost": cost / n, "misroute": wrong / outside,
                "specialist_share": hit / on if on else 0.0, "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))]}

    def problems(self, m: Mapping[str, float]) -> list[str]:
        out = []
        if m["misroute"] > self.max_misroute + _EPS:
            out.append(f"sends {m['misroute']:.1%} of off-task items to a specialist (limit {self.max_misroute:.0%})")
        if m["latency_p95_ms"] > self.latency_ms:
            out.append(f"decision time p95 {m['latency_p95_ms']:.0f} ms is over the {self.latency_ms:.0f} ms budget")
        return out

    def accepts(self, old: Mapping[str, float], new: Mapping[str, float]) -> tuple[bool, str]:
        why = self.problems(new)
        if new["reward"] <= old["reward"] + _EPS:
            why.append(f"reward {new['reward']:.4f} does not beat the live router's {old['reward']:.4f}")
        return (not why, "; ".join(why) or f"reward {old['reward']:.4f} -> {new['reward']:.4f}")
