"""Training steps of `slmesh auto`: the fallback topic models (TF-IDF, always), a tfidf-lr node, a LoRA on the small node, and the
router. Weight training and export reuse learn/trainers (mlx-lora, peft-lora, agl-rl); this module only builds their examples."""
from __future__ import annotations

import json
import os
import random
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..backends.tfidf import TfidfLRBackend
from ..learn.rewards import RewardConfig
from ..learn.trainers.agl_rl import AglRlTrainer
from ..learn.trainers.mlx_lora import MlxLoraTrainer
from ..learn.trainers.peft_lora import PeftLoraTrainer
from ..learn.trainers.tfidf_full import TfidfFullTrainer
from .bakeoff import best_route, reward
from .router import T_GRID, router_messages, system_prompt

MAX_FALSE_ON_DEV = 0.01


def _xy(texts: Sequence[str], positive: Sequence[bool]) -> list[dict]:
    return [{"messages": [{"role": "user", "content": t}], "completion": json.dumps({"label": "scam" if p else "benign"})}
            for t, p in zip(texts, positive)]


def topic_models(train: Sequence[Mapping], dev: Sequence[Mapping], specialists: Mapping[str, str], out: Path,
                 factory: Callable = TfidfFullTrainer) -> tuple[dict[str, Path], dict[str, float], list[str]]:
    """One TF-IDF "is this request in the specialist's domain?" model per specialist. Threshold: the lowest on the grid at which at
    most 1% of off-domain dev requests are taken. A specialist with fewer than 20 examples on either side gets no model."""
    paths, thresholds, notes = {}, {}, []
    for node, domain in specialists.items():
        pos = [r["domain"] == domain for r in train]
        if min(sum(pos), len(pos) - sum(pos)) < 20:
            notes.append(f"no topic model for {node}: fewer than 20 training examples inside or outside domain '{domain}'")
            continue
        art = factory({"seed": 0}).train(_xy([r["text"] for r in train], pos), out / f"topic-{node}")
        m = TfidfLRBackend(art)
        off = [m.prob_positive(r["text"]) for r in dev if r["domain"] != domain]
        t = next((t for t in T_GRID if not off or sum(p >= t for p in off) / len(off) <= MAX_FALSE_ON_DEV), None)
        if t is None:
            notes.append(f"no topic threshold for {node}: off-domain dev requests cannot be kept under {MAX_FALSE_ON_DEV:.0%}")
            continue
        paths[node], thresholds[node] = art, t
    return paths, thresholds, notes


def tfidf_node(train: Sequence[Mapping], out: Path, factory: Callable = TfidfFullTrainer) -> tuple[Path | None, str]:
    """The tfidf-lr node: it can learn scam / benign judgements (the tool's TF-IDF format is binary)."""
    rows = [r for r in train if r["answer"] in ("scam", "benign")]
    if min(sum(r["answer"] == "scam" for r in rows), sum(r["answer"] == "benign" for r in rows)) < 20:
        return None, "tfidf-lr node skipped: it learns scam/benign labels only, and there are fewer than 20 of each"
    art = factory({"seed": 0}).train(_xy([r["text"] for r in rows], [r["answer"] == "scam" for r in rows]), out / "tfidf-node")
    return art, f"tfidf-lr node trained on {len(rows)} scam/benign examples"


def router_examples(rows: Sequence[Mapping], table: Mapping, first_conf: Mapping[str, float | None], system: str, strong: str,
                    max_ratio: float = 3.0, seed: int = 0) -> list[dict]:
    """(request -> best route). No node may outnumber the rarest chosen node by more than max_ratio (the extra rows are dropped)."""
    ex = [{"messages": router_messages(system, r["text"], first_conf.get(r["id"])), "completion": best_route(table[r["id"]], strong)}
          for r in rows]
    counts = Counter(e["completion"] for e in ex)
    cap = int(max_ratio * min(counts.values())) if len(counts) > 1 else len(ex)
    cap = max(cap, 50)
    random.Random(seed).shuffle(ex)
    kept: Counter = Counter()
    out = []
    for e in ex:
        if kept[e["completion"]] < cap:
            kept[e["completion"]] += 1
            out.append(e)
    return out


def lora(kind: str, base: str, python: str, examples: list[dict], out: Path, name: str, opts: Mapping[str, Any] | None = None,
         run: Callable = subprocess.run) -> dict[str, Any]:
    """Train a LoRA and import it into Ollama as `name`. Returns {"adapter", "ollama_model"}."""
    cls = {"mlx-lora": MlxLoraTrainer, "peft-lora": PeftLoraTrainer}[kind]
    trainer = cls({"model": base, "python": python, "bare_labels": True, **(opts or {})})
    adapter = trainer.train(examples, out)
    trainer.export_ollama(adapter, out / "serve", name, run=run)
    return {"adapter": str(adapter), "ollama_model": name}


def agl_tasks(rows: Sequence[Mapping], table: Mapping, first_conf: Mapping, system: str, names: Sequence[str],
              cfg: RewardConfig = RewardConfig()) -> list[dict]:
    """Rewards come from the cached bake-off, so training never calls a node."""
    out = []
    for r in rows:
        m = router_messages(system, r["text"], first_conf.get(r["id"]))
        out.append({"text": m[1]["content"], "router_system": m[0]["content"], "routes": ",".join(names),
                    "route_rewards": json.dumps({n: round(reward(table[r["id"]][n], cfg), 6) for n in names}, sort_keys=True)})
    return out


def agl_rl(tasks: list[dict], base: str, out: Path, trainer_factory: Callable = AglRlTrainer) -> Path:
    """Agent Lightning + verl GRPO starting from `base` (the merged LoRA router when there is one). Returns the output folder; raises on
    a machine that cannot train, after writing the files."""
    return trainer_factory({"model": base, "reward_mode": "nodes", "lora_rank": None}).train(tasks, out)


def apo(tasks: list[dict], dev_tasks: list[dict], prompt: str, python: str, base_url: str, router_model: str, optimizer_model: str,
        out: Path, rounds: int = 2, run: Callable = subprocess.run) -> str:
    """Agent Lightning APO on the router prompt. Returns the best prompt it found."""
    out.mkdir(parents=True, exist_ok=True)
    as_task = lambda t: {"user": t["text"], "route_rewards": json.loads(t["route_rewards"]), "invalid": -1.0}  # noqa: E731
    spec = {"base_url": base_url, "api_key": "local", "router_model": router_model, "optimizer_model": optimizer_model, "prompt": prompt,
            "train": [as_task(t) for t in tasks], "val": [as_task(t) for t in dev_tasks], "out": str(out / "prompt.json"),
            "rounds": rounds, "beam": 2, "branch": 2}
    with open(out / "apo.log", "w") as f:
        r = run([python, str(Path(__file__).with_name("_apo_run.py"))], input=json.dumps(spec), text=True, stdout=f, stderr=subprocess.STDOUT,
                env={**os.environ, "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES"})  # macOS: APO's runners are forked
    if r.returncode != 0 or not (out / "prompt.json").exists():
        raise RuntimeError(f"APO failed (exit {r.returncode}); see {out / 'apo.log'}")
    return json.loads((out / "prompt.json").read_text())["prompt"]


__all__ = ["topic_models", "tfidf_node", "router_examples", "lora", "agl_tasks", "agl_rl", "apo", "system_prompt"]
