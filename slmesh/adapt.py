"""`slmesh adapt MESH NODE run|accept|rollback|status`: teach one model of the mesh your own question -> answer examples with a LoRA adapter.

Which model is trained comes from the mesh file (any MLX model folder or Hugging Face id: Qwen, Cisco Foundation-Sec, Llama, Gemma ...;
an 8-bit or 4-bit copy trains as QLoRA):

  adapt:
    security: {model: /path/to/cisco-8bit, python: /path/to/venv/bin/python, system: "You are a security analyst."}

`run` trains a new version and scores it on examples held out from your file, old model against new, and writes a side-by-side page. It
never goes live by itself: a person reads the page and runs `accept N`. Training and generation run in subprocesses of `python`, so the
tool itself needs no ML packages. Versions are kept, so `rollback` always works.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import yaml

QUESTION_KEYS = ("question", "prompt", "text", "input")
ANSWER_KEYS = ("answer", "completion", "response", "label", "output")
GENERATE = Path(__file__).with_name("_adapt_generate.py")


def read_pairs(path: str | Path) -> list[tuple[str, str]]:
    """(question, answer) rows from a .csv or .jsonl. Columns: question|prompt|text|input and answer|completion|response|label|output."""
    path = Path(path).expanduser()
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    out = []
    for n, r in enumerate(rows, 1):
        q = next((str(r[k]).strip() for k in QUESTION_KEYS if r.get(k)), "")
        a = next((str(r[k]).strip() for k in ANSWER_KEYS if r.get(k)), "")
        if not q or not a:
            raise ValueError(f"{path}, row {n}: needs a question ({'/'.join(QUESTION_KEYS)}) and an answer ({'/'.join(ANSWER_KEYS)})")
        out.append((q, a))
    return out


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def split(pairs: list[tuple[str, str]], test_frac: float = 0.2) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(training, held out). Decided by the question's text, so it never changes between runs; repeated questions are dropped,
    and so is any training question that is a near copy (Jaccard >= 0.8) of a held-out one."""
    from .learn.tune import NearDup
    seen, train, test = set(), [], []
    for q, a in pairs:
        if _norm(q) in seen:
            continue
        seen.add(_norm(q))
        (test if hashlib.sha256(_norm(q).encode()).digest()[0] / 256 < test_frac else train).append((q, a))
    near = NearDup([q for q, _ in test])
    kept = [p for p in train if not near(p[0])]
    split.dropped = len(train) - len(kept)  # reported by train_version
    return kept, test


def f1(pred: str, ref: str) -> float:
    a, b = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not a or not b or not common:
        return float(a == b)
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def run_cmd(cmd: list[str], stdin: str | None = None, log: Path | None = None, env: dict | None = None) -> str:
    """Run a subprocess; return its stdout. Training output goes to `log`."""
    if log:
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if r.returncode:
            raise RuntimeError(f"training failed (exit {r.returncode}); see {log}")
        return ""
    r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"command failed: {r.stderr[-400:]}")
    return r.stdout


class Adapters:
    """The versions of one node: <dir>/<node>/vN/{adapter, report.json, compare.md} and active.json."""

    def __init__(self, root: str | Path, node: str):
        self.dir = Path(root).expanduser() / node
        self.dir.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[int]:
        return sorted(int(p.name[1:]) for p in self.dir.glob("v*") if p.name[1:].isdigit())

    def active(self) -> int | None:
        f = self.dir / "active.json"
        return json.loads(f.read_text()).get("active") if f.exists() else None

    def _set(self, n: int | None) -> None:
        (self.dir / "active.json").write_text(json.dumps({"active": n, "previous": self.active()}) + "\n")

    def report(self, n: int) -> dict:
        return json.loads((self.dir / f"v{n}" / "report.json").read_text())

    def adapter_path(self, n: int | None = None) -> Path | None:
        n = self.active() if n is None else n
        return self.dir / f"v{n}" / "adapter" if n else None

    def accept(self, n: int, force: bool = False) -> str:
        if n not in self.versions():
            raise ValueError(f"there is no version {n} (have {self.versions()})")
        rep = self.report(n)
        if rep["f1_after"] < rep["f1_before"] and not force:
            raise ValueError(f"version {n} scored lower than the untuned model on the held-out examples "
                             f"({rep['f1_after']:.3f} against {rep['f1_before']:.3f}); add --force to use it anyway")
        self._set(n)
        return f"version {n} is now active"

    def rollback(self, to: int | None = None) -> str:
        if to is not None and to not in self.versions():
            raise ValueError(f"there is no version {to} (have {self.versions()})")
        self._set(to)
        return f"version {to} is now active" if to else "no adapter is active: the untuned model is used"


def settings_for(mesh_file: str | Path, node: str) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(mesh_file).read_text()) or {}
    opts = (cfg.get("adapt") or {}).get(node)
    if not isinstance(opts, dict) or not opts.get("model"):
        raise ValueError(f"{mesh_file} has no `adapt: {node}: {{model: ...}}`; add the model (an MLX folder or Hugging Face id) to train")
    return opts


def train_version(opts: dict[str, Any], pairs: list[tuple[str, str]], store: Adapters, *, epochs: int = 3, batch_size: int = 4,
                  num_layers: int = 8, learning_rate: float = 1e-4, max_seq_length: int = 1024, test_frac: float = 0.2,
                  run: Callable = run_cmd, say: Callable[[str], None] = print) -> int:
    train, test = split(pairs, test_frac)
    if len(train) < 8 or len(test) < 4:
        why = (f" {split.dropped} training examples were dropped for being near copies of held-out ones (the test must not be answerable by "
               "memorising); if your questions follow one template, vary their wording") if getattr(split, "dropped", 0) else ""
        raise ValueError(f"too few examples: {len(train)} to train on and {len(test)} held out (from {len(pairs)}); "
                         f"a few hundred is a good start, 50 the least.{why}")
    n = (store.versions() or [0])[-1] + 1
    vdir = store.dir / f"v{n}"
    (vdir / "data").mkdir(parents=True)
    python, model, system = opts.get("python", sys.executable), opts["model"], opts.get("system")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"} if not opts.get("allow_download") else None

    def chat(q: str, a: str) -> dict:
        return {"messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q},
                                                                                         {"role": "assistant", "content": a}]}
    rnd = random.Random(0)
    shuffled = list(train)
    rnd.shuffle(shuffled)
    n_val = max(batch_size, len(shuffled) // 10)
    val, tr = shuffled[:n_val], shuffled[n_val:]
    for name, rows in (("train", tr), ("valid", val)):
        (vdir / "data" / f"{name}.jsonl").write_text("".join(json.dumps(chat(q, a)) + "\n" for q, a in rows))
    iters = max(1, math.ceil(epochs * len(tr) / batch_size))
    say(f"version {n}: training {model} on {len(tr)} examples ({iters} steps), {len(test)} held out")
    run([python, "-m", "mlx_lm.lora", "--model", model, "--train", "--data", str(vdir / "data"), "--adapter-path", str(vdir / "adapter"),
         "--iters", str(iters), "--batch-size", str(batch_size), "--num-layers", str(num_layers), "--learning-rate", str(learning_rate),
         "--mask-prompt", "--max-seq-length", str(max_seq_length), "--seed", "0", "--steps-per-eval", str(max(1, iters // 4)),
         "--save-every", str(iters)], log=vdir / "train.log", env=env)

    def answers(adapter: Path | None) -> list[str]:
        spec = {"model": model, "adapter": str(adapter) if adapter else None, "prompts": [q for q, _ in test], "system": system,
                "max_tokens": int(opts.get("max_tokens", 200))}
        return json.loads(run([python, str(GENERATE)], stdin=json.dumps(spec), env=env))
    say("scoring the untuned and the tuned model on the held-out examples")
    before, after = answers(None), answers(vdir / "adapter")
    mean = lambda xs: sum(xs) / len(xs)
    report = {"version": n, "model": model, "train": len(tr), "held_out": len(test), "epochs": epochs, "steps": iters,
              "f1_before": mean([f1(p, a) for p, (_, a) in zip(before, test)]), "f1_after": mean([f1(p, a) for p, (_, a) in zip(after, test)]),
              "exact_before": mean([_norm(p) == _norm(a) for p, (_, a) in zip(before, test)]),
              "exact_after": mean([_norm(p) == _norm(a) for p, (_, a) in zip(after, test)])}
    (vdir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (vdir / "answers.json").write_text(json.dumps([{"question": q, "reference": a, "untuned": b, "tuned": t}
                                                   for (q, a), b, t in zip(test, before, after)], indent=1) + "\n")
    page = [f"# {opts['model']}, version {n}: untuned against tuned, on {len(test)} examples held out of your file\n",
            f"Similarity to your answers (F1): {report['f1_before']:.3f} -> {report['f1_after']:.3f}. "
            f"Exactly the same as your answer: {report['exact_before']:.1%} -> {report['exact_after']:.1%}.\n",
            "Read these before `accept`: the numbers only count words in common.\n"]
    for (q, ref), b, a in list(zip(test, before, after))[:40]:
        page.append(f"**Question:** {q}\n\n- your answer: {ref}\n- untuned: {b}\n- tuned: {a}\n")
    (vdir / "compare.md").write_text("\n".join(page))
    say(f"similarity {report['f1_before']:.3f} -> {report['f1_after']:.3f}; read {vdir / 'compare.md'}, then `slmesh adapt ... accept {n}`")
    return n


def serve_command(opts: dict[str, Any], adapter: Path | None, port: int = 8080) -> list[str]:
    cmd = [opts.get("python", sys.executable), "-m", "mlx_lm.server", "--model", opts["model"], "--port", str(port)]
    return cmd + (["--adapter-path", str(adapter)] if adapter else [])
