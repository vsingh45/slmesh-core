"""Load mesh.yaml into a running Mesh, and produce slmesh.lock."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .backends import OllamaBackend, OpenAICompatBackend, SimulatedBackend, TfidfLRBackend
from .engines import OPENAI_ENGINES
from .mesh import CascadeConfig, Mesh
from .nodes import Node, make_adapter
from .planner import make_planner
from .skills import read_skill
from .types import ModelCard

CARDS_DIR = Path(__file__).parent / "cards"
AGL_ENV = "AGL_OPENAI_BASE_URL"  # set by the Agent Lightning runner


def load_card(card_id: str) -> ModelCard:
    p = CARDS_DIR / f"{card_id}.yaml"
    if not p.exists():
        return ModelCard(id=card_id)
    return ModelCard.from_dict(yaml.safe_load(p.read_text()))


def list_cards() -> list[ModelCard]:
    return [load_card(p.stem) for p in sorted(CARDS_DIR.glob("*.yaml"))]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _make_backend(spec: dict[str, Any], base_dir: Path, seed: int, learn_mode: str):
    t = spec.get("type", "openai")
    if t == "ollama":
        return OllamaBackend(spec.get("base_url", "http://localhost:11434"), spec.get("think"),
                             spec.get("num_ctx"))
    if t == "openai" or t in OPENAI_ENGINES:  # llama-cpp, mlx, vllm, sglang: OpenAI-compatible servers with their default ports
        url = spec.get("base_url", f"http://localhost:{OPENAI_ENGINES.get(t, 8080)}/v1")
        if learn_mode == "agent-lightning" and spec.get("trainable") and os.environ.get(AGL_ENV):
            url = os.environ[AGL_ENV]  # route trainable calls through the AGL proxy
        return OpenAICompatBackend(url, spec.get("api_key"), spec.get("api_key_env"))
    if t == "tfidf-multi":
        from .backends.tfidf_multi import TfidfMultiBackend
        return TfidfMultiBackend(base_dir / spec["path"])
    if t == "tfidf-lr":
        return TfidfLRBackend(base_dir / spec["path"])
    if t == "simulated":
        oracle = read_jsonl(base_dir / spec["oracle"])
        return SimulatedBackend(oracle, seed=seed)
    raise ValueError(f"unknown backend type {t}")


def _confidence(name: str, n: dict[str, Any]) -> str:
    c = n.get("confidence", "stated")
    if c not in ("stated", "logprobs"):
        raise ValueError(f"node '{name}': confidence must be 'stated' or 'logprobs', got {c!r}")
    if c == "logprobs" and int(n.get("samples", 1)) > 1:
        raise ValueError(f"node '{name}': confidence 'logprobs' cannot be combined with samples > 1")
    return c


def _make_online(spec: dict[str, Any], backends: dict, base_dir: Path):
    """learn.tfidf: {backend, guard (jsonl of text/label, >=100 items, never trained on), snapshot_dir, batch, lr, tol}"""
    from .learn.tfidf_online import OnlineTfidf
    be = backends.get(spec.get("backend"))
    if not isinstance(be, TfidfLRBackend):
        raise ValueError("learn.tfidf.backend must name a tfidf-lr backend")
    from .learn.guard import Guard
    guard = Guard.from_jsonl(base_dir / spec["guard"], tol=float(spec.get("tol", 0.01)))
    snap = spec.get("snapshot_dir")
    return OnlineTfidf(be, guard, snapshot_dir=(base_dir / snap) if snap else None,
                       batch=int(spec.get("batch", 20)), lr=float(spec.get("lr", 0.5)))


def build_mesh(cfg: dict[str, Any], base_dir: str | Path = ".", seed: int = 0,
               planner_override: str | dict | None = None, auto: bool = True) -> Mesh:
    """auto=False builds the mesh without arming learn.tune.auto (the `slmesh tune` and `slmesh run` commands)."""
    base_dir = Path(base_dir)
    learn = cfg.get("learn") or {}
    if isinstance(learn, str):
        learn = {"mode": learn}
    mode = learn.get("mode", "off")
    backends = {name: _make_backend(spec, base_dir, seed, mode)
                for name, spec in (cfg.get("backends") or {}).items()}
    nodes = {}
    for name, n in (cfg.get("nodes") or {}).items():
        if n["backend"] not in backends:
            raise ValueError(f"node '{name}' uses undefined backend '{n['backend']}'")
        card = load_card(n.get("card", n["model"]))
        extra = {}
        if n.get("skill"):
            if n["adapter"] != "answer":
                raise ValueError(f"node '{name}': a skill file needs `adapter: answer`; '{n['adapter']}' has its own instructions")
            extra["skill"] = read_skill(base_dir / n["skill"])  # relative to the mesh file
        if n.get("lookup"):
            if n["adapter"] != "answer" or n["lookup"] != "nvd":
                raise ValueError(f"node '{name}': `lookup: nvd` works only with `adapter: answer`")
            from .lookup import NvdLookup
            spec = (cfg.get("lookup") or {}).get("nvd") or {}
            extra["lookup"] = NvdLookup(base_dir / spec.get("cache", ".slmesh/nvd"), online=bool(spec.get("online", False)),
                                        ttl_days=float(spec.get("ttl_days", 7)))
        if n.get("shortlist") or n["adapter"] == "shortlist":
            if n["adapter"] != "shortlist" or not isinstance(n.get("shortlist"), dict):
                raise ValueError(f"node '{name}': `adapter: shortlist` and a `shortlist:` mapping go together")
            from .shortlist import read_shortlist
            extra["shortlist"] = read_shortlist(n["shortlist"], base_dir)
        if n.get("cwe_examples"):
            if n["adapter"] != "security_cwe":
                raise ValueError(f"node '{name}': `cwe_examples` works only with `adapter: security_cwe`")
            from .cwe import CweShortlist
            rows = [json.loads(line) for line in open(base_dir / n["cwe_examples"]) if line.strip()]
            extra["shortlist"] = CweShortlist(rows)  # rows: {"description": ..., "cwe": "CWE-79"}
        nodes[name] = Node(name=name, model=n["model"], adapter=make_adapter(n["adapter"], **extra),
                           backend=backends[n["backend"]], card=card,
                           temperature=n.get("temperature", 0.0), max_tokens=n.get("max_tokens", 256),
                           samples=int(n.get("samples", 1)), confidence=_confidence(name, n),
                           sample_temperature=float(n.get("sample_temperature", 0.7)))
    casc = CascadeConfig(**(cfg.get("cascade") or {}))
    log = learn.get("log")
    online = None
    if learn.get("tfidf"):
        online = _make_online(learn["tfidf"], backends, base_dir)
    labels = None
    if learn.get("labels"):
        from .learn.tune import LabelStore
        labels = LabelStore(base_dir / learn["labels"])
    spec = planner_override or cfg.get("planner", "rules")
    if isinstance(spec, dict) and spec.get("type") == "topic" and spec.get("model"):
        spec = {**spec, "model": str(Path(base_dir) / spec["model"])}  # relative to the mesh file, like the other paths
    planner = make_planner(spec, seed)
    if learn.get("explore"):  # opt-in: serve a random route with this probability and log its propensity
        from .planner.explore import ExploringPlanner
        planner = ExploringPlanner(planner, float(learn["explore"]), seed=seed)
    events = None
    if learn.get("events"):
        from .learn.events import FeedbackLog
        events = FeedbackLog(base_dir / learn["events"])
    mesh = Mesh(nodes=nodes, planner=planner,
                cascade=casc, post=cfg.get("post", ["act", "explain"]),
                log_path=(base_dir / log) if log else None, online=online, labels=labels, events=events, mask=bool(cfg.get("mask", False)))
    tune = learn.get("tune")
    if isinstance(tune, dict) and (tune.get("auto") or (tune.get("trainer") or {}).get("type") == "tfidf-lr"):
        _serve_tuned(cfg, base_dir, mesh, tune, arm=auto)
    return mesh


def _serve_tuned(cfg: dict[str, Any], base_dir: Path, mesh: Mesh, tune: dict[str, Any], arm: bool = True) -> None:
    """Serve the active tuned version of an in-process node (tfidf-lr), and arm learn.tune.auto if it is on."""
    from .learn import trainers  # noqa: F401  (registers the optional trainers)
    from .learn.auto import AutoRetrainer
    from .learn.tune import build_tuner
    tuner = build_tuner(cfg, base_dir, mesh)
    if tuner.trainer.name == "tfidf-lr" and not isinstance(tuner.node.backend, TfidfLRBackend):
        raise ValueError(f"the tfidf-lr trainer needs node '{tuner.node.name}' to use a tfidf-lr backend")
    if mesh.online is not None and mesh.online.model is tuner.node.backend:
        raise ValueError("learn.tfidf (online updates) and learn.tune train the same model; pick one")
    if not hasattr(tuner.trainer, "serve"):
        if tune.get("auto") and arm:
            raise ValueError(f"learn.tune.auto needs a trainer that can serve its artifact; '{tuner.trainer.name}' "
                             "cannot. Set auto: false and use slmesh tune run (and tune serve for mlx-lora)")
        return
    auto = AutoRetrainer(tuner, lock=mesh.lock)
    auto.apply_active()
    if tune.get("auto") and arm:
        mesh.auto = auto


def load_mesh(path: str | Path, **kw) -> Mesh:
    path = Path(path)
    return build_mesh(yaml.safe_load(path.read_text()), path.parent, **kw)


def make_lock(path: str | Path) -> dict[str, Any]:
    """Pin everything that a trained router implicitly depends on."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]  # noqa: E731
    adapters_src = (Path(__file__).parent / "nodes" / "adapters.py").read_text()
    lock = {
        "slmesh_version": __version__,
        "mesh_sha": h(json.dumps(cfg, sort_keys=True)),
        "adapters_sha": h(adapters_src),
        "nodes": {},
    }
    for name, n in (cfg.get("nodes") or {}).items():
        cp = CARDS_DIR / f"{n.get('card', n['model'])}.yaml"
        lock["nodes"][name] = {"model": n["model"], "adapter": n["adapter"],
                               "card_sha": h(cp.read_text()) if cp.exists() else None}
        if n.get("skill"):
            lock["nodes"][name]["skill_sha"] = h(read_skill(path.parent / n["skill"]))
    tune = (cfg.get("learn") or {}).get("tune") if isinstance(cfg.get("learn"), dict) else None
    if tune:
        from .learn.tune import lock_entry
        e = lock_entry(path.parent / tune["dir"])
        if e is not None:
            lock["tuned"] = {tune["node"]: e}
    planner = cfg.get("planner")
    if isinstance(planner, dict) and planner.get("load"):
        lock["router_sha"] = h((path.parent / planner["load"]).read_text())
    if isinstance(planner, dict) and planner.get("type") == "topic" and planner.get("model"):
        lock["router_sha"] = h((path.parent / planner["model"]).read_text())
    from .integrity import fingerprints
    lock["files"] = fingerprints(path)
    return lock
