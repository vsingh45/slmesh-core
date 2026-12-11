"""`slmesh auto mesh.yaml --data examples.jsonl`, step by step: hardware and disk, models, split, bake-off, nodes, router, guard,
deploy, summary. Serving and continued learning are in loop.py. Everything that touches a machine goes through `Deps`, so every
hardware path can be tested with stubs."""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from .. import models as M
from ..backends import OllamaBackend, TfidfLRBackend
from ..config import build_mesh, load_card
from ..engines import detect_hardware
from ..learn.reward_guard import RouteChoiceGuard
from ..nodes import Node, make_adapter
from . import trainers as T
from .bakeoff import (answering_nodes, reward, run_bakeoff, skill_table, strongest,
                      strongest_by_domain)
from .data import HeldOut, read_examples, split
from .deploy import WORK, Registry
from .hardware import ROUTER_BASE, Plan, interpreter, plan as make_plan
from .router import (T_GRID, AutoPlanner, FallbackRouter, LearnedRouter, SecondCheckRouter, SkillTableRouter, describe_nodes, first_pass, keep_threshold,
                     system_prompt, timed)

SPLIT_SEED = 0
ROUTING = "routing"  # auto.mode of a mesh made by the simple mode (routing.py)
LOCAL_OLLAMA = "http://localhost:11434"
SMALL_BASES = ("qwen3:0.6b",)  # small nodes whose training weights are known; others need auto.node_base


def _ollama_backend(url: str = LOCAL_OLLAMA):
    return OllamaBackend(url, False, 4096)


@dataclass
class Deps:
    hardware: Callable = detect_hardware
    interpreter: Callable = interpreter
    lora: Callable = T.lora
    apo: Callable = T.apo
    agl: Callable = T.agl_rl
    tfidf: Callable | None = None            # factory for the tfidf-lr trainer (None: the real one)
    ollama_backend: Callable = _ollama_backend
    pull: Callable = M.pull
    cached: Callable = M.cached
    hf_size: Callable = M.hf_size
    ollama_size: Callable = M.ollama_size
    free: Callable = M.free_bytes
    ask: Callable = input
    interactive: bool | None = None
    run: Callable = subprocess.run
    out: Callable = print
    get: Callable = M.http_get_json          # GET on an OpenAI-compatible server (routing mode's check)
    sklearn: Callable = lambda: importlib.util.find_spec("sklearn") is not None


@dataclass
class Setup:
    config: Path
    cfg: dict
    mesh: Any
    work: Path
    registry: Registry
    plan: Plan
    hardware: str
    specialists: dict[str, str]
    router_model: str | None
    opts: dict = field(default_factory=dict)


def specialists_of(cfg: Mapping, mesh) -> dict[str, str]:
    """node -> domain. From `auto.specialists` if given, else every node with a security adapter is for domain `security`."""
    given = (cfg.get("auto") or {}).get("specialists")
    if given is not None:
        unknown = [n for n in given if n not in mesh.nodes]
        if unknown:
            raise ValueError(f"auto.specialists names unknown nodes: {unknown}")
        return dict(given)
    return {n: "security" for n, node in mesh.nodes.items() if node.adapter.kind == "security"}


def prepare(config: str | Path, deps: Deps, router_model: str | None = None, trainer: str | None = None) -> Setup:
    config = Path(config)
    cfg = yaml.safe_load(config.read_text())
    mesh = build_mesh({**cfg, "planner": "rules"}, config.parent, auto=False)
    if len(answering_nodes(mesh)) < 2:
        raise ValueError("slmesh auto needs at least two nodes that can answer a request")
    hw = deps.hardware()
    opts = dict(cfg.get("auto") or {})
    work = (config.parent / opts.get("work", WORK)).resolve()  # saved model paths must not depend on the current folder
    return Setup(config, cfg, mesh, work, Registry(work), make_plan(hw, trainer), hw.describe(), specialists_of(cfg, mesh),
                 router_model or (cfg.get("router") or {}).get("model"), opts)


def router_base(s: Setup) -> str | None:
    return s.router_model or ROUTER_BASE.get(s.plan.router_trainer)


def apo_router_model(s: Setup) -> str:
    return s.router_model if s.router_model and ":" in s.router_model else "qwen3:0.6b"


def missing_models(s: Setup, deps: Deps) -> tuple[list[tuple[str, int | None]], list[str]]:
    """((target, size) to pull, notes about things that cannot be pulled)."""
    want, notes = [], []
    for name, n in s.cfg["nodes"].items():
        b = s.cfg["backends"][n["backend"]]
        if b.get("type") == "ollama":
            state = deps.cached(f"ollama:{n['model']}", b.get("base_url", LOCAL_OLLAMA))
            if state is None:
                notes.append(f"Ollama does not answer at {b.get('base_url', LOCAL_OLLAMA)}; start it")
            elif not state:
                want.append(f"ollama:{n['model']}")
    base = router_base(s)
    if s.plan.router_trainer == "apo":  # APO tunes the prompt of a router model that Ollama serves
        model = apo_router_model(s)
        if deps.cached(f"ollama:{model}", LOCAL_OLLAMA) is False:
            want.append(f"ollama:{model}")
    if s.plan.router_trainer in ROUTER_BASE and base and not deps.cached(f"hf:{base}"):
        want.append(f"hf:{base}")
    out = []
    for t in dict.fromkeys(want):
        kind, _, name = t.partition(":")
        out.append((t, (deps.hf_size if kind == "hf" else deps.ollama_size)(name)))
    return out, notes


def pull_models(s: Setup, deps: Deps) -> None:
    want, notes = missing_models(s, deps)
    for n in notes:
        deps.out(f"  note: {n}")
    if not want:
        deps.out("  all models are on this machine")
        return
    total = sum(sz or 0 for _, sz in want)
    unknown = any(sz is None for _, sz in want)
    for t, sz in want:
        deps.out(f"  missing: {t} ({M.fmt_bytes(sz)})")
    if total > M.BIG_DOWNLOAD or unknown:
        tty = sys.stdin.isatty() if deps.interactive is None else deps.interactive
        size = f"{M.fmt_bytes(total)}{' plus unknown sizes' if unknown else ''}"
        if not tty or deps.ask(f"Download {size} in total? [y/N] ").strip().lower() not in ("y", "yes"):
            raise RuntimeError(f"not downloading {size} without a yes; fetch with `slmesh models pull <target>` and run again")
    for t, _ in want:
        if deps.pull(t, yes=True, out=deps.out) != 0:
            raise RuntimeError(f"could not download {t}")


def load_split(s: Setup, data: str | Path) -> dict[str, list[dict]]:
    """The split is made once and kept: the guard and test sets never change under a deployed mesh."""
    path = s.work / "split.json"
    rows = read_examples(data)
    if path.exists():
        old = json.loads(path.read_text())
        known = {r["id"] for part in old.values() for r in part}
        held = HeldOut([r["text"] for r in old["guard"] + old["test"]], [r["text"] for r in rows])
        old["train"] += [r for r in rows if r["id"] not in known and not held(r["text"])]
    else:
        old = split(rows, SPLIT_SEED)
    path.write_text(json.dumps(old))
    return old


def _node_copy(node: Node, model: str, backend) -> Node:
    return replace(node, model=model, backend=backend)


def apply_nodes(mesh, nodes_state: Mapping[str, Mapping], deps: Deps) -> None:
    """Make the mesh use the node versions recorded in a state."""
    for name, c in nodes_state.items():
        if c["kind"] == "tfidf":
            card = load_card("tfidf-lr")
            if name in mesh.nodes:
                mesh.nodes[name] = replace(mesh.nodes[name], backend=TfidfLRBackend(c["path"]))
            else:
                mesh.nodes[name] = Node(name=name, model="tfidf-lr", adapter=make_adapter("tfidf_lr"), backend=TfidfLRBackend(c["path"]),
                                        card=card)
        else:
            mesh.nodes[name] = _node_copy(mesh.nodes[name], c["model"], deps.ollama_backend())


def bake(s: Setup, rows: Sequence[Mapping], deps: Deps, names: Sequence[str] | None = None) -> dict:
    return run_bakeoff(s.mesh, rows, s.work / "bakeoff.jsonl", names, log=deps.out)


def _accuracy(table: Mapping, rows: Sequence[Mapping], node: str) -> float:
    return sum(table[r["id"]][node]["correct"] for r in rows) / len(rows) if rows else 0.0


def first_node_of(mesh) -> str | None:
    return next((n for n, node in mesh.nodes.items() if isinstance(node.backend, TfidfLRBackend)), None)


def small_node_of(s: Setup) -> str | None:
    c = [n for n in answering_nodes(s.mesh) if n not in s.specialists and not isinstance(s.mesh.nodes[n].backend, TfidfLRBackend)]
    return min(c, key=lambda n: s.mesh.nodes[n].card.cost_units) if c else None


def train_nodes(s: Setup, sp: Mapping, run_dir: Path, deps: Deps, nodes_state: dict, report: dict) -> None:
    """tfidf-lr always; LoRA on the small node where the hardware allows. Each goes live only if it beats the current one on guard."""
    notes = report.setdefault("nodes", [])
    # tfidf-lr node
    kw = {"factory": deps.tfidf} if deps.tfidf else {}
    art, why = T.tfidf_node(sp["train"], run_dir, **kw)
    if art is None:
        notes.append(why)
    else:
        current = first_node_of(s.mesh)
        name = current or "tfidf"
        guard = [r for r in sp["guard"] if r["answer"] in ("scam", "benign")]
        cand = TfidfLRBackend(art)
        score = lambda b: sum((b.prob_positive(r["text"]) >= 0.5) == (r["answer"] == "scam") for r in guard)  # noqa: E731
        new, old = score(cand), score(s.mesh.nodes[current].backend) if current else -1
        ok = bool(guard) and new > old
        msg = f"guard {new}/{len(guard)} right" + (f" against {old} for the current one" if current else " (there was none before)")
        s.registry.decision(f"node {name}", ok, msg)
        notes.append(f"{why}; {'live' if ok else 'rejected'}: {msg}")
        if ok:
            nodes_state[name] = {"kind": "tfidf", "path": str(art)}
            apply_nodes(s.mesh, {name: nodes_state[name]}, deps)
    # LoRA on the small node
    small = small_node_of(s)
    if s.plan.node_trainer is None:
        notes.append(f"LoRA skipped: {s.plan.node_skip}")
        return
    if small is None:
        notes.append("LoRA skipped: there is no small language-model node that is not a specialist")
        return
    base = s.opts.get("node_base") or (ROUTER_BASE[s.plan.node_trainer] if s.cfg["nodes"][small]["model"] in SMALL_BASES else None)
    if base is None:
        notes.append(f"LoRA on {small} skipped: its training weights are not known; set auto.node_base")
        return
    py = deps.interpreter(s.plan.node_trainer, s.opts.get("python"))
    if py is None:
        notes.append(f"LoRA on {small} skipped: no Python with the {s.plan.node_trainer} libraries")
        return
    node = s.mesh.nodes[small]
    from ..bus import Context
    from ..types import Step
    judge = node.adapter.kind == "classifier" or type(node.adapter).__name__ == "GeneralistJudge"
    ex = [{"messages": node.adapter.format(Step(node=small, task=node.adapter.kind, payload={}), Context(user_text=r["text"])),
           "completion": json.dumps({"label": r["answer"], "confidence": 1.0}) if judge else r["answer"]} for r in sp["train"]]
    tag = f"slmesh-{s.config.parent.name.lower()}-{small}-{run_dir.name}"
    try:
        got = deps.lora(s.plan.node_trainer, base, py, ex, run_dir / f"node-{small}", tag, s.opts.get("lora"))
        cand = _node_copy(node, got["ollama_model"], deps.ollama_backend())
        old_table = bake(s, sp["guard"], deps, [small])
        probe = replace(s.mesh, nodes={**s.mesh.nodes, small: cand})
        new_table = run_bakeoff(probe, sp["guard"], s.work / "bakeoff.jsonl", [small])
    except (RuntimeError, OSError, ValueError) as e:
        s.registry.decision(f"node {small}", False, f"LoRA failed: {e}")
        notes.append(f"LoRA on {small} failed, the untuned node stays: {e}")
        return
    old, new = _accuracy(old_table, sp["guard"], small), _accuracy(new_table, sp["guard"], small)
    ok = new > old
    msg = f"guard accuracy {old:.3f} -> {new:.3f}"
    s.registry.decision(f"node {small}", ok, msg, model=got["ollama_model"])
    notes.append(f"LoRA ({s.plan.node_trainer}) on {small}: {'live' if ok else 'rejected'}, {msg}")
    if ok:
        nodes_state[small] = {"kind": "ollama", "model": got["ollama_model"]}
        apply_nodes(s.mesh, {small: nodes_state[small]}, deps)
    else:
        deps.run(["ollama", "rm", got["ollama_model"]], capture_output=True)


def _items(rows: Sequence[Mapping], table: Mapping, first_conf: Mapping) -> list[dict]:
    return [{"id": r["id"], "text": r["text"], "domain": r["domain"], "routes": table[r["id"]], "first_conf": first_conf.get(r["id"])}
            for r in rows]


def evaluate(router, items: Sequence[Mapping], guard: RouteChoiceGuard, first_node, keep_conf) -> dict:
    choices, ms = timed(router, items, first_node, keep_conf)
    return {**guard.metrics(choices, ms), "choices": dict(Counter(choices))}


def _guard(s: Setup, items: Sequence[Mapping]) -> RouteChoiceGuard:
    return RouteChoiceGuard(items, s.specialists, latency_ms=float(s.opts.get("latency_ms", 1500.0)))


def build_routers(s: Setup, sp: Mapping, table: Mapping, run_dir: Path, deps: Deps, report: dict) -> dict[str, Any]:
    """Fallback, bandit and (if it can be trained) the learned router, plus the shared thresholds."""
    mesh, names = s.mesh, answering_nodes(s.mesh)
    strong = strongest(mesh, [n for n in names if n not in s.specialists] or names)
    by_domain = strongest_by_domain(sp["train"], table, strong)
    first = first_node_of(mesh)
    rows = [r for k in ("train", "dev", "guard") for r in sp[k]]
    confs = {}
    if first:
        for r in rows + sp["test"]:
            res = first_pass(mesh, first, r["text"])
            confs[r["id"]] = res.output.get("confidence") if res else None
    keep = keep_threshold([confs.get(r["id"]) for r in sp["dev"]], [table[r["id"]][first]["correct"] for r in sp["dev"]]) if first else None
    kw = {"factory": deps.tfidf} if deps.tfidf else {}
    topics, thresholds, notes = T.topic_models(sp["train"], sp["dev"], s.specialists, run_dir, **kw)
    report.setdefault("router_notes", []).extend(notes)
    if first:
        report["router_notes"].append(f"{first} keeps requests it is at least {keep} sure about" if keep is not None
                                      else f"{first} keeps nothing: it is not right 99% of the time on dev at any confidence")
    dev = _items(sp["dev"], table, confs)
    cheap_first = first if first else None

    def dev_reward(conf_t):
        r = FallbackRouter(topics, thresholds, strong, cheap_first, conf_t)
        return sum(reward(it["routes"][r.pick(it["text"], it["first_conf"])]) for it in dev) / len(dev)
    options: list[float | None] = [None] + ([x for x in T_GRID if x >= 0.5] if cheap_first else [])
    conf_t = max(options, key=dev_reward)
    default = strong
    if not cheap_first:  # without a first-pass confidence the fallback's other requests go to the best general node on dev
        general = [n for n in names if n not in s.specialists]
        default = max(general or names, key=lambda n: sum(reward(it["routes"][n]) for it in dev))
    fallback = FallbackRouter(topics, thresholds, default, cheap_first, conf_t)
    bandit = SkillTableRouter(fallback, names, specialists=s.specialists)
    for r in sp["train"]:  # the skill table starts from what the bake-off saw
        c = confs.get(r["id"])
        for n in bandit.allowed(bandit.bucket(r["text"], c)):
            bandit.update(r["text"], c, n, reward(table[r["id"]][n]))
    system = system_prompt(describe_nodes(mesh, names))
    report["strongest_by_domain"] = by_domain
    learned, used = train_router(s, sp, table, confs, system, names, strong, by_domain, fallback, run_dir, deps, report)
    return {"fallback": fallback, "bandit": bandit, "learned": learned, "trainer_used": used, "system": system, "confs": confs,
            "keep": keep, "first": first, "strong": strong, "names": names}


def train_router(s, sp, table, confs, system, names, strong, by_domain, fallback, run_dir, deps, report):
    notes = report.setdefault("router_notes", [])
    kind = s.plan.router_trainer
    if kind == "none":
        notes.append("no learned router: --trainer none")
        return None, "none"
    tag = f"slmesh-{s.config.parent.name.lower()}-router-{run_dir.name}"
    py = deps.interpreter(kind, s.opts.get("python"))
    if py is None:
        notes.append(f"no learned router: no Python with the {kind} libraries")
        return None, "none"
    ex = T.router_examples(sp["train"], table, confs, system, by_domain)
    try:
        if kind in ("mlx-lora", "peft-lora"):
            got = deps.lora(kind, router_base(s), py, ex, run_dir / "router", tag, s.opts.get("lora"))
            return LearnedRouter(deps.ollama_backend(), got["ollama_model"], system, names, fallback), kind
        if kind == "apo":
            base = apo_router_model(s)
            tasks = T.agl_tasks(sp["train"], table, confs, system, names)
            dev = T.agl_tasks(sp["dev"], table, confs, system, names)
            prompt = deps.apo(tasks, dev, system, py, LOCAL_OLLAMA + "/v1", base, s.mesh.nodes[strong].model, run_dir / "apo")
            return LearnedRouter(deps.ollama_backend(), base, prompt, names, fallback), "apo"
        # agl-rl: supervised LoRA first, then reinforcement learning from it
        got = deps.lora("peft-lora", router_base(s), py, ex, run_dir / "router", tag, s.opts.get("lora"))
        lora_router = LearnedRouter(deps.ollama_backend(), got["ollama_model"], system, names, fallback)
        try:
            out = deps.agl(T.agl_tasks(sp["train"], table, confs, system, names), router_base(s), run_dir / "agl")
        except RuntimeError as e:
            notes.append(f"Agent Lightning RL did not run, the supervised router is the candidate: {e}")
            return lora_router, "peft-lora"
        merged = Path(out) / "merged"
        if not (merged / "config.json").exists():
            notes.append(f"Agent Lightning RL ran but left no merged model at {merged}; the supervised router is the candidate")
            return lora_router, "peft-lora"
        name = tag + "-rl"
        (merged.parent / "Modelfile").write_text(f"FROM {merged.resolve()}\n")
        if deps.run(["ollama", "create", name, "-f", str(merged.parent / "Modelfile")], capture_output=True).returncode != 0:
            notes.append("the RL router could not be imported into Ollama; the supervised router is the candidate")
            return lora_router, "peft-lora"
        return LearnedRouter(deps.ollama_backend(), name, system, names, fallback), "agl-rl"
    except (RuntimeError, OSError, ValueError) as e:
        s.registry.decision("learned router", False, f"{kind} failed: {e}")
        notes.append(f"{kind} failed, no learned router this round: {e}")
        return None, "none"


def router_from_state(state: Mapping, kind: str, deps: Deps):
    f = state["routers"]["fallback"]
    fallback = FallbackRouter(f["topics"], f["thresholds"], f["default"], f["first"], f["conf_t"])
    if kind == "fallback":
        return fallback
    spec = state["routers"][kind]
    if kind == "bandit":
        return SkillTableRouter(fallback, spec["names"], copy.deepcopy(spec["table"]), spec["specialists"], spec["min_n"])
    return LearnedRouter(deps.ollama_backend(), spec["model"], spec["system"], spec["names"], fallback)


def train_round(s: Setup, sp: Mapping, deps: Deps) -> dict[str, Any]:
    """Bake-off, nodes, router, guard, deploy. Used for the first run and for every later batch."""
    reg = s.registry
    previous = reg.active()
    nodes_state = copy.deepcopy(previous["state"]["nodes"]) if previous else {}
    apply_nodes(s.mesh, nodes_state, deps)
    run_dir = s.work / f"run{len(list(s.work.glob('run*'))) + 1}"
    run_dir.mkdir(parents=True)
    report: dict[str, Any] = {"hardware": s.hardware, "plan": s.plan.why, "split": {k: len(v) for k, v in sp.items()}}
    rows = [r for k in ("train", "dev", "guard") for r in sp[k]]
    deps.out(f"4. bake-off: {len(answering_nodes(s.mesh))} nodes on {len(rows)} examples (cached answers are reused)")
    table = bake(s, rows, deps)
    deps.out("5. training nodes")
    train_nodes(s, sp, run_dir, deps, nodes_state, report)
    table = bake(s, rows, deps)  # picks up accepted node versions and a new tfidf node; everything else is cached
    report["skills"] = skill_table(sp["train"], table)
    deps.out("6. training the router")
    r = build_routers(s, sp, table, run_dir, deps, report)
    deps.out("7. guard check")
    dev, guard_items = _items(sp["dev"], table, r["confs"]), _items(sp["guard"], table, r["confs"])
    guard = _guard(s, guard_items)
    if previous:  # the retrained fallback is a trained part too: it replaces the old one only if it is better on the guard
        old = router_from_state(previous["state"], "fallback", deps)
        before = evaluate(old, guard_items, guard, r["first"], r["keep"])
        after = evaluate(r["fallback"], guard_items, guard, r["first"], r["keep"])
        ok, why = guard.accepts(before, after)
        reg.decision("fallback router", ok, why)
        if not ok:
            r["fallback"] = r["bandit"].fallback = old
            if r["learned"] is not None:
                r["learned"].fallback = old
    candidates = {k: r[k] for k in ("fallback", "bandit", "learned") if r[k] is not None}
    report["router_dev"] = {k: evaluate(v, dev, _guard_any(s, dev), r["first"], r["keep"]) for k, v in candidates.items()}
    report["router_guard"] = {k: evaluate(v, guard_items, guard, r["first"], r["keep"]) for k, v in candidates.items()}
    (run_dir / "candidates.json").write_text(json.dumps({  # every candidate, also the ones the guard will reject
        "routers": {k: v.spec() for k, v in candidates.items()}, "keep_conf": r["keep"], "first_node": r["first"],
        "fallback_node": r["strong"], "nodes": nodes_state, "trainer": r["trainer_used"]}, indent=1))
    live, live_metrics = "fallback", report["router_guard"]["fallback"]
    previous_kept = False
    if previous and previous["state"]["live"] != "fallback":
        old = router_from_state(previous["state"], previous["state"]["live"], deps)
        m = evaluate(old, guard_items, guard, r["first"], r["keep"])
        if not guard.problems(m) and m["reward"] > live_metrics["reward"]:
            live, live_metrics, previous_kept = previous["state"]["live"], m, True
    for kind in ("bandit", "learned"):
        if kind not in candidates:
            continue
        ok, why = guard.accepts(live_metrics, report["router_guard"][kind])
        reg.decision(f"{kind} router", ok, why, against=live)
        report.setdefault("guard", []).append(f"{kind} router {'accepted' if ok else 'rejected'}: {why}")
        if ok:
            live, live_metrics, previous_kept = kind, report["router_guard"][kind], False
    routers = {"fallback": r["fallback"].spec(), "bandit": r["bandit"].spec()}
    if r["learned"] is not None:
        routers["learned"] = r["learned"].spec()
    if previous_kept:
        routers[live] = previous["state"]["routers"][live]
    if r["learned"] is not None and live != "learned" and not previous_kept:
        if r["trainer_used"] != "apo":  # a rejected router's weights are removed; an APO router is only a prompt
            deps.run(["ollama", "rm", r["learned"].model], capture_output=True)
        routers.pop("learned", None)
    state = {"live": live, "routers": routers, "nodes": nodes_state, "keep_conf": r["keep"], "first_node": r["first"],
             "fallback_node": r["strong"], "specialists": s.specialists, "trainer": r["trainer_used"], "guard": live_metrics,
             "config": s.config.name}
    deps.out("8. deploying")
    report["version"] = reg.add(state, s.config)
    report["live_router"], report["trainer_used"] = live, r["trainer_used"]
    (run_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report


def _guard_any(s: Setup, items):
    return RouteChoiceGuard(items, s.specialists, latency_ms=float(s.opts.get("latency_ms", 1500.0)), min_size=1)


def routing_router(s: Setup, state: Mapping, out: Callable = print) -> FallbackRouter:
    """The router of a routing-mode version, limited to the specialists the mesh file has now."""
    f = state["routers"]["fallback"]
    topics = {n: p for n, p in f["topics"].items() if n in s.specialists and n in s.mesh.nodes}
    gone = sorted(set(f["topics"]) - set(topics))
    if gone:
        out(f"  note: the saved router knows specialist(s) that {s.config.name} no longer has ({', '.join(gone)}); "
            "their requests stay on the general model")
    default = s.opts.get("default", f["default"])
    return FallbackRouter(topics, f["thresholds"], default)


def with_second_check(s: Setup, mesh, router: FallbackRouter):
    """`auto.second_check` in the mesh file: ask a node about every request the topic models would leave on the general model."""
    opt = s.opts.get("second_check")
    if not opt:
        return router
    where = f"{s.config.name}: auto.second_check"
    if not isinstance(opt, Mapping) or opt.get("node") not in mesh.nodes or not isinstance(opt.get("about"), Mapping):
        raise ValueError(f"{where} needs `node:` (a node of this mesh) and `about:` (specialist: what it is for)")
    about = {str(k): str(v) for k, v in opt["about"].items() if k != router.default}
    unknown = sorted(set(about) - set(router.models))
    if unknown or not about:
        raise ValueError(f"{where}.about names {', '.join(unknown) or 'no specialist'}; use: {', '.join(router.models)}")
    node = mesh.nodes[opt["node"]]
    return SecondCheckRouter(router, node.backend, node.model, about, str(opt["about"].get(router.default, "")))


def deployed_mesh(s: Setup, deps: Deps):
    """The mesh as the active version describes it, with the auto planner."""
    e = s.registry.active()
    if e is None:
        raise ValueError("nothing is deployed yet; run slmesh auto with --data first")
    state = e["state"]
    if (state.get("mode") == ROUTING) != (s.opts.get("mode") == ROUTING):
        raise ValueError(f"version {e['v']} in {s.work} was deployed by the other mode of slmesh auto than {s.config.name} describes")
    mesh = build_mesh({**s.cfg, "planner": "rules"}, s.config.parent, auto=False)
    if state.get("mode") == ROUTING:
        router = routing_router(s, state, deps.out)
        mesh.planner = AutoPlanner(mesh, with_second_check(s, mesh, router), None, router.default)
        mesh.post = []
        return mesh
    apply_nodes(mesh, state["nodes"], deps)
    bandit = router_from_state(state, "bandit", deps)
    live = bandit if state["live"] == "bandit" else router_from_state(state, state["live"], deps)
    mesh.planner = AutoPlanner(mesh, live, bandit, state["fallback_node"], state["first_node"], state["keep_conf"])
    mesh.post = []
    return mesh


def load_deployment(config: str | Path, deps: Deps | None = None) -> tuple[Setup, Any] | None:
    """(setup, mesh) as `slmesh auto` deployed it next to this mesh file, for `slmesh up` and `slmesh run`; None if it never did.
    Reads only: nothing is created for a mesh that `slmesh auto` never saw."""
    config = Path(config)
    cfg = yaml.safe_load(config.read_text())
    opts = cfg.get("auto") or {}
    registry = config.parent / opts.get("work", WORK) / "registry.json"
    e = Registry(registry.parent).active() if registry.exists() else None
    if e is not None and e["state"].get("config", config.name) != config.name:
        e = None  # another mesh file in the same folder
    if e is None:
        if opts.get("mode") == ROUTING:
            raise ValueError(f"nothing is deployed for {config} yet; run: slmesh auto {config} --data <examples>")
        return None
    deps = deps or Deps()
    s = prepare(config, deps, None, "none")
    return s, deployed_mesh(s, deps)


def summary(report: Mapping, url: str | None) -> str:
    lines = ["", "slmesh auto: summary", f"  hardware : {report['hardware']}", f"  plan     : {report['plan']}",
             f"  examples : " + ", ".join(f"{k} {v}" for k, v in report["split"].items()),
             f"  trainer used for the router: {report['trainer_used']}", "  nodes:"]
    lines += [f"    - {n}" for n in report.get("nodes", [])]
    lines += [f"    - {n}" for n in report.get("router_notes", [])]
    lines.append("  routers on dev (reward, off-task sent to a specialist, p95 decision time):")
    for k, m in report["router_dev"].items():
        lines.append(f"    {k:9} {m['reward']:.4f}  {m['misroute']:.1%}  {m['latency_p95_ms']:.0f} ms")
    lines.append("  guard:")
    lines += [f"    - {g}" for g in report.get("guard", ["no candidate to compare with the fallback"])]
    lines.append(f"  live router: {report['live_router']} (version {report['version']}; slmesh rollback <mesh.yaml> N goes back)")
    lines.append(f"  endpoint : {url}" if url else "  endpoint : not started (--no-serve)")
    return "\n".join(lines)


def run_auto(config: str | Path, data: str | Path | None, deps: Deps | None = None, router_model: str | None = None,
             trainer: str | None = None) -> tuple[Setup, dict | None]:
    deps = deps or Deps()
    s = prepare(config, deps, router_model, trainer)
    s.work.mkdir(parents=True, exist_ok=True)
    free = deps.free(s.work)
    deps.out(f"1. this machine: {s.hardware}; {M.fmt_bytes(free)} free disk\n   {s.plan.why}")
    if free < M.LOW_DISK:
        deps.out("   warning: little free disk; training and export need a few GB")
    deps.out("2. models")
    pull_models(s, deps)
    if data is None:
        if s.registry.active() is None:
            raise ValueError("the first run needs --data examples.jsonl")
        return s, None
    deps.out("3. splitting the examples")
    sp = load_split(s, data)
    deps.out("   " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()))
    return s, train_round(s, sp, deps)


__all__ = ["Deps", "run_auto", "train_round", "deployed_mesh", "load_deployment", "summary", "prepare", "load_split"]
