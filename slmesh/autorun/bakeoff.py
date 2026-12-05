"""Run every answering node once on every example; cache what happened. Everything downstream (routing labels, rewards, guards) reads
this table, so no node is ever run twice on the same text."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..bus import Context
from ..learn.rewards import RewardConfig
from ..types import Step
from .data import is_correct

NON_ANSWERING = ("function_call", "explain")


def answering_nodes(mesh) -> list[str]:
    return [n for n, node in mesh.nodes.items() if node.adapter.kind not in NON_ANSWERING]


def strongest(mesh, names: Sequence[str]) -> str:
    """The most capable node: a general (non-specialist) node with the highest cost; ties go to the later one in the file."""
    general = [n for n in names if mesh.nodes[n].adapter.kind != "security"] or list(names)
    return max(reversed(list(general)), key=lambda n: mesh.nodes[n].card.cost_units)


def _key(node, row) -> str:
    return f"{node.name}|{node.model}|{type(node.adapter).__name__}|{row['id']}"


def run_bakeoff(mesh, rows: Sequence[Mapping[str, Any]], cache: str | Path, nodes: Sequence[str] | None = None,
                log: Callable[[str], None] = lambda s: None) -> dict[str, dict[str, dict]]:
    """{item id: {node: {correct, ok, cost, latency_ms, confidence}}}. A failed call (server down, unparsable) counts as wrong."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                r = json.loads(line)
                seen[r["key"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    names = list(nodes or answering_nodes(mesh))
    table: dict[str, dict[str, dict]] = {r["id"]: {} for r in rows}
    with open(cache, "a") as f:
        for name in names:  # one node at a time, so a server that holds one model is not reloaded for every item
            node, done = mesh.nodes[name], 0
            cached = getattr(node.backend, "cacheable", True)  # a tfidf-lr node is instant and changes under the same name
            for row in rows:
                k = _key(node, row)
                rec = seen.get(k) if cached else None
                if rec is None:
                    res = node.run(Step(node=name, task=node.adapter.kind, payload={}), Context(user_text=row["text"]))
                    if not res.ok and (res.error or "").find("parse error") < 0:
                        raise RuntimeError(f"node '{name}' did not answer: {res.error}")  # infrastructure failure: never cached as wrong
                    rec = {"key": k, "ok": res.ok, "correct": bool(res.ok and is_correct(res.output, row)),
                           "cost": node.card.cost_units, "latency_ms": round(res.latency_ms, 2),
                           "confidence": res.output.get("confidence") if res.ok else None}
                    if cached:
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        seen[k] = rec
                    done += 1
                    if done % 100 == 0:
                        log(f"bake-off {name}: {done} new answers")
                table[row["id"]][name] = {x: rec[x] for x in ("ok", "correct", "cost", "latency_ms", "confidence")}
    return table


def reward(outcome: Mapping[str, Any], cfg: RewardConfig = RewardConfig()) -> float:
    return (cfg.correct if outcome["correct"] else 0.0) - cfg.cost_weight * outcome["cost"] / cfg.cost_ref


def best_route(outcomes: Mapping[str, Mapping[str, Any]], strong: str) -> str:
    """The cheapest node that was right (the strongest one among equally cheap); if none was right, the strongest node."""
    right = [n for n, o in outcomes.items() if o["correct"]]
    return min(right, key=lambda n: (outcomes[n]["cost"], n != strong)) if right else strong


def strongest_by_domain(rows: Sequence[Mapping[str, Any]], table: Mapping[str, Mapping], default: str) -> dict[str, str]:
    """{domain: the node with the highest bake-off accuracy on it}; ties go to the higher cost, then to `default`."""
    stats = skill_table([{**r, "task": r["domain"]} for r in rows], table)
    return {d: max(s, key=lambda n: (round(s[n]["accuracy"], 9), s[n]["cost"], n == default)) for d, s in stats.items()}


def skill_table(rows: Sequence[Mapping[str, Any]], table: Mapping[str, Mapping]) -> dict[str, dict[str, dict[str, float]]]:
    """{task: {node: {n, accuracy, cost}}}"""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for r in rows:
        for node, o in table[r["id"]].items():
            s = out.setdefault(r["task"], {}).setdefault(node, {"n": 0, "accuracy": 0.0, "cost": o["cost"]})
            s["n"] += 1
            s["accuracy"] += (float(o["correct"]) - s["accuracy"]) / s["n"]
    return out
