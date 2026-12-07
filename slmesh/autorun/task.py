"""`slmesh auto` for a label mesh (`auto: {mode: task}`): examples {text, label} -> train the cheap node, choose the cascade threshold on dev,
check on a guard set, deploy a numbered version, and serve it. Same code for every domain; nothing here knows what the labels mean.

mesh.yaml: auto: {mode: task, cheap: NODE, strong: NODE, dev: 100, guard: 100, cost_weight: 0.3, seed: 0}. The cheap node uses a
tfidf-multi backend. Reward of an item = correct - cost_weight * cost / (cost of both nodes). A new version goes live only if its guard
reward is not below the live version's."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Callable

import yaml

from ..backends.tfidf_multi import train
from ..config import build_mesh
from ..types import Step
from ..bus import Context
from .deploy import WORK, Registry

MODE = "task"
KEYS = {"mode", "cheap", "strong", "dev", "guard", "cost_weight", "seed", "work"}
GRID = [i / 20 for i in range(21)] + [1.01]  # 0: never ask the strong node; 1.01: always


def is_task(config: str | Path) -> bool:
    try:
        return ((yaml.safe_load(Path(config).read_text()) or {}).get("auto") or {}).get("mode") == MODE
    except Exception:  # missing, not YAML, or not a mapping: not a task mesh
        return False


def _settings(config: Path) -> tuple[dict, dict]:
    cfg = yaml.safe_load(config.read_text())
    opts = {"dev": 100, "guard": 100, "cost_weight": 0.3, "seed": 0, "work": WORK, **cfg["auto"]}
    if set(opts) - KEYS:
        raise ValueError(f"auto: unknown settings {sorted(set(opts) - KEYS)}")
    for role in ("cheap", "strong"):
        if opts.get(role) not in (cfg.get("nodes") or {}):
            raise ValueError(f"auto.{role} must name a node of this mesh")
    if cfg["backends"][cfg["nodes"][opts["cheap"]]["backend"]].get("type") != "tfidf-multi":
        raise ValueError("auto.cheap must use a tfidf-multi backend")
    return cfg, opts


def read_rows(path: str | Path) -> list[dict]:
    """{text, label} per line; a repeated text counts once, the last label wins."""
    out: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        text, label = str(r.get("text") or "").strip(), str(r.get("label") or "").strip()
        if not text or not label:
            raise ValueError(f"{path}:{n}: every example needs `text` and `label`")
        out[" ".join(text.lower().split())] = (text, label)
    return [{"text": t, "label": lab} for t, lab in out.values()]


def applied(cfg: dict, opts: dict, state: dict) -> dict:
    """The mesh file with a deployed version's model, examples and threshold put in."""
    out = copy.deepcopy(cfg)
    cheap, strong = opts["cheap"], opts["strong"]
    backend = out["nodes"][cheap]["backend"]
    out["backends"][backend] = {**out["backends"][backend], "path": state["nodes"][cheap]["path"]}
    if out["nodes"][strong].get("shortlist"):
        out["nodes"][strong]["shortlist"]["examples"] = state["nodes"][strong]["path"]
    out["planner"] = {"type": "cascade", "nodes": [cheap, strong], "threshold": state["threshold"]}
    out["post"] = []
    return out


def _answers(mesh, opts: dict, rows: list[dict]) -> list[dict]:
    """Ask both nodes about every row once; thresholds are then tried on these answers without asking again."""
    out = []
    for r in rows:
        got = {}
        for role in ("cheap", "strong"):
            node = mesh.nodes[opts[role]]
            res = node.run(Step(node=opts[role], task=node.adapter.kind, payload={}), Context(user_text=r["text"]))
            got[role] = res
        out.append({"label": r["label"], **got})
    return out


def score(answers: list[dict], threshold: float, weight: float) -> dict:
    total = hit = escalated = cost = 0.0
    for a in answers:
        c, s = a["cheap"], a["strong"]
        price = c.cost + s.cost or 1.0
        used, pick = c.cost, c
        if not c.ok or c.output["confidence"] < threshold:
            used, escalated = c.cost + s.cost, escalated + 1
            pick = s if s.ok or not c.ok else c
        right = bool(pick.ok) and str(pick.output.get("answer", "")).lower() == a["label"].lower()
        hit, cost, total = hit + right, cost + used, total + right - weight * used / price
    n = len(answers)
    return {"reward": total / n, "accuracy": hit / n, "escalated": escalated / n, "cost": cost / n}


def run(config: str | Path, data: str | Path, out: Callable[[str], None] = print) -> bool:
    """Train and, if the guard allows, deploy. True if the new version went live."""
    config = Path(config).resolve()
    cfg, opts = _settings(config)
    rows = read_rows(data)
    random.Random(opts["seed"]).shuffle(rows)
    n_guard, n_dev = int(opts["guard"]), int(opts["dev"])
    guard, dev, rest = rows[:n_guard], rows[n_guard:n_guard + n_dev], rows[n_guard + n_dev:]
    if len(rest) < 100 or len(guard) < 30 or len(dev) < 30:
        raise ValueError(f"too few examples: {len(rows)} (guard {n_guard} and dev {n_dev}, then at least 100 to train)")
    registry = Registry(config.parent / opts["work"])
    live = registry.active()
    folder = registry.work / "task" / f"v{len(registry.load()['versions']) + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
    (folder / "cheap.json").write_text(json.dumps(train(rest, opts["seed"])))
    state = {"config": config.name, "live": MODE, "threshold": 0.0, "routers": {"fallback": {"topics": {}}},
             "nodes": {opts["cheap"]: {"path": str(folder / "cheap.json")}, opts["strong"]: {"path": str(folder / "examples.jsonl")}}}
    mesh = build_mesh(applied(cfg, opts, state), config.parent, auto=False)
    out(f"examples: train {len(rest)}, dev {len(dev)}, guard {len(guard)}; asking both nodes about {len(dev) + len(guard)} of them")
    w = float(opts["cost_weight"])
    on_dev = _answers(mesh, opts, dev)
    if not any(a["strong"].ok for a in on_dev):
        raise ValueError(f"node '{opts['strong']}' answered none of the dev items: {on_dev[0]['strong'].error}")
    state["threshold"] = max(GRID, key=lambda t: (score(on_dev, t, w)["reward"], -t))
    on_guard = _answers(mesh, opts, guard)
    new = score(on_guard, state["threshold"], w)
    for name, t in (("cheap node only", 0.0), ("strong node always", 1.01), ("cascade", state["threshold"])):
        s = score(on_guard, t, w)
        out(f"  guard, {name:20} reward {s['reward']:.3f}  accuracy {s['accuracy']:.3f}  escalated {s['escalated']:.0%}")
    if live is not None:
        old_mesh = build_mesh(applied(cfg, opts, live["state"]), config.parent, auto=False)
        old = score(_answers(old_mesh, opts, guard), live["state"]["threshold"], w)
        if new["reward"] < old["reward"]:
            registry.decision("task", False, f"guard reward {new['reward']:.3f} below live {old['reward']:.3f}")
            out(f"not deployed: version {live['v']} stays live (guard reward {old['reward']:.3f} against {new['reward']:.3f})")
            return False
    state["guard"] = new
    registry.decision("task", True, f"guard reward {new['reward']:.3f}, threshold {state['threshold']}")
    v = registry.add(state, config)
    out(f"deployed version {v} (threshold {state['threshold']})")
    return True


def load(config: str | Path):
    """The deployed mesh."""
    config = Path(config).resolve()
    cfg, opts = _settings(config)
    reg = config.parent / opts["work"] / "registry.json"
    e = Registry(reg.parent).active() if reg.exists() else None
    if e is None or e["state"].get("config") != config.name:
        raise ValueError(f"nothing is deployed for {config.name} yet; run: slmesh auto {config} --data <examples>")
    return build_mesh(applied(cfg, opts, e["state"]), config.parent, auto=False)
