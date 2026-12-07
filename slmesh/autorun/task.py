"""`slmesh auto` for a label mesh (`auto: {mode: task}`): examples {text, label} -> train the cheap node, choose the cascade threshold on dev,
check on a guard set, deploy a numbered version, and serve it. Same code for every domain; nothing here knows what the labels mean.

mesh.yaml: auto: {mode: task, cheap: NODE, strong: NODE, dev: 100, guard: 100, cost_weight: 0.3, seed: 0}. The cheap node uses a
tfidf-multi backend. Reward of an item = correct - cost_weight * cost / (cost of both nodes). A new version goes live only if its guard
reward is not below the live version's.

Defences against bad feedback labels (all off unless set), for retraining from labels you do not fully trust:
- guard_file: a trusted {text, label} file that is the guard set on every run and is never trained on;
- per_class: {min_items: 20, max_drop: 0.02}: also reject a version that loses more than max_drop recall on any label with that many guard items;
- trusted: [source, ...]: rows whose `source` is listed are used as they are; other rows are dropped, unless
- check_labels: true: an untrusted row is kept if the strong node, asked itself, gives the same label.
`slmesh rollback` goes back to an earlier version. no_guard: true deploys every version (for ablations only).
These do not help if the guard file or the `source` field can be written by the attacker.

With `mask: true` in the mesh, example texts are masked (slmesh/masking.py) before anything is trained on or saved. The data file you pass in is yours
and is not changed."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Callable

import yaml

from ..backends.tfidf_multi import train
from ..config import build_mesh
from ..masking import mask
from ..types import Step
from ..bus import Context
from .deploy import WORK, Registry

MODE = "task"
KEYS = {"mode", "cheap", "strong", "dev", "guard", "cost_weight", "seed", "work", "guard_file", "per_class", "trusted", "check_labels", "no_guard"}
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


def read_rows(path: str | Path, trusted: list | None = None) -> list[dict]:
    """{text, label[, source]} per line; a repeated text counts once and the last row wins - except that with `trusted` a row from an
    unlisted source never replaces a trusted one (else resubmitting a text with another label would overwrite or delete it)."""
    out: dict[str, tuple] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        text, label = str(r.get("text") or "").strip(), str(r.get("label") or "").strip()
        if not text or not label:
            raise ValueError(f"{path}:{n}: every example needs `text` and `label`")
        old = out.get(_key(text))
        if trusted is not None and old and old[2] in trusted and r.get("source") not in trusted:
            continue
        out[_key(text)] = (text, label, r.get("source"))
    return [{"text": t, "label": lab, **({"source": src} if src is not None else {})} for t, lab, src in out.values()]


def _masked(cfg: dict, rows: list[dict]) -> list[dict]:
    return [{**r, "text": mask(r["text"])} for r in rows] if cfg.get("mask") else rows


def _key(text: str) -> str:
    return " ".join(text.lower().split())


def _ask(mesh, name: str, text: str):
    node = mesh.nodes[name]
    return node.run(Step(node=name, task=node.adapter.kind, payload={}), Context(user_text=text))


def _says(res, label: str) -> bool:
    return bool(res.ok) and str(res.output.get("answer", "")).lower() == label.lower()


def recalls(answers: list[dict], threshold: float, min_items: int) -> dict[str, float]:
    """Recall of the cascade per label that has at least min_items answers."""
    got: dict[str, list[bool]] = {}
    for a in answers:
        c, s = a["cheap"], a["strong"]
        up = not c.ok or c.output["confidence"] < threshold
        got.setdefault(a["label"], []).append(_says(s if up and (s.ok or not c.ok) else c, a["label"]))
    return {label: sum(v) / len(v) for label, v in got.items() if len(v) >= min_items}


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
        out.append({"label": r["label"], **{role: _ask(mesh, opts[role], r["text"]) for role in ("cheap", "strong")}})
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


def _state(config: Path, opts: dict, folder: Path) -> dict:
    return {"config": config.name, "live": MODE, "threshold": 0.0, "routers": {"fallback": {"topics": {}}},
            "nodes": {opts["cheap"]: {"path": str(folder / "cheap.json")}, opts["strong"]: {"path": str(folder / "examples.jsonl")}}}


def run(config: str | Path, data: str | Path, out: Callable[[str], None] = print) -> bool:
    """Train and, if the guard allows, deploy. True if the new version went live."""
    config = Path(config).resolve()
    cfg, opts = _settings(config)
    rows = _masked(cfg, read_rows(data, opts.get("trusted")))
    random.Random(opts["seed"]).shuffle(rows)
    n_guard, n_dev = int(opts["guard"]), int(opts["dev"])
    if opts.get("guard_file"):
        guard = _masked(cfg, read_rows(config.parent / opts["guard_file"]))
        held = {_key(r["text"]) for r in guard}
        rows = [r for r in rows if _key(r["text"]) not in held]
        n_guard = 0
    else:
        guard = rows[:n_guard]
    pool, untrusted = rows[n_guard:], []
    if opts.get("trusted") is not None:  # only listed sources are taken on trust; filtered before dev is drawn
        ok = set(opts["trusted"])
        pool, untrusted = [r for r in pool if r.get("source") in ok], [r for r in pool if r.get("source") not in ok]
    dev, rest = pool[:n_dev], pool[n_dev:]
    if len(rest) < 100 or len(guard) < 30 or len(dev) < 30:
        raise ValueError(f"too few examples: {len(rows)} (guard {n_guard} and dev {n_dev}, then at least 100 to train)")
    registry = Registry(config.parent / opts["work"])
    live = registry.active()
    folder = registry.work / "task" / f"v{len(registry.load()['versions']) + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
    if untrusted and opts.get("check_labels"):
        # the strong node reads its shortlist examples from `rest`, which holds trusted rows only at this point
        (folder / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
        (folder / "cheap.json").write_text(json.dumps(train(rest, opts["seed"])))
        checker = build_mesh(applied(cfg, opts, _state(config, opts, folder)), config.parent, auto=False)
        agreed = [r for r in untrusted if _says(_ask(checker, opts["strong"], r["text"]), r["label"])]
        out(f"label check: {len(agreed)} of {len(untrusted)} untrusted rows kept")
        rest = rest + agreed
        (folder / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
    elif untrusted:
        out(f"{len(untrusted)} rows from untrusted sources dropped")
    (folder / "cheap.json").write_text(json.dumps(train(rest, opts["seed"])))
    state = _state(config, opts, folder)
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
    if live is not None and not opts.get("no_guard"):
        old_mesh = build_mesh(applied(cfg, opts, live["state"]), config.parent, auto=False)
        old_answers = _answers(old_mesh, opts, guard)
        old = score(old_answers, live["state"]["threshold"], w)
        why = f"guard reward {new['reward']:.3f} below live {old['reward']:.3f}" if new["reward"] < old["reward"] else ""
        if not why and opts.get("per_class"):
            rule = {"min_items": 20, "max_drop": 0.02, **opts["per_class"]}
            before = recalls(old_answers, live["state"]["threshold"], rule["min_items"])
            after = recalls(on_guard, state["threshold"], rule["min_items"])
            lost = [f"{k} {before[k]:.2f}->{after[k]:.2f}" for k in before if k in after and before[k] - after[k] > rule["max_drop"] + 1e-9]
            why = "recall lost on " + ", ".join(lost[:5]) if lost else ""
        if why:
            registry.decision("task", False, why)
            out(f"not deployed: version {live['v']} stays live ({why})")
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
