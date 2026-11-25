"""LoRA fine-tuning with Apple's mlx-lm (optional; needs an interpreter that has mlx_lm).

Config (learn.tune.trainer):
  {type: mlx-lora, model: <HF id or path of the MLX base>, python: /path/to/python (has mlx_lm),
   epochs: 3, batch_size: 4, num_layers: 8, learning_rate: 1.0e-4, val_frac: 0.15, seed: 0,
   max_seq_length: 1024, labels: [scam, benign], allow_download: false}
`allow_download` (default false): the training and scoring subprocesses run with HF_HUB_OFFLINE=1, so a base model that is not already on
this machine is a clear error and never a silent download. Fetch it with `slmesh models pull hf:<model>`, or set allow_download: true.
`labels` may hold any label set (e.g. [allow, deny, review]); score_multiclass() then returns a
probability per label (softmax over each label's completion log-prob, read from the model's logits).
Everything runs in subprocesses of `python`, so the tool's own environment needs no ML packages.
Hyperparameters are fixed in the config before a run; the guard and test sets are never trained on
(Tuner enforces that), and the validation slice comes from the training examples only.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from ...bus import Context
from ...types import Step
from ..tune import register_trainer

SCORER = Path(__file__).with_name("_mlx_score.py")
COMPLETIONS = {lab: json.dumps({"label": lab, "confidence": 1.0}) for lab in ("scam", "benign")}


class MlxLoraTrainer:
    name = "mlx-lora"
    scorer_path = SCORER                       # subclasses (peft-lora) point these at their own scripts
    adapter_file = "adapters.safetensors"      # the file that proves a training run wrote an adapter
    fuse_name = "mlx_lm.fuse"

    def __init__(self, opts: dict[str, Any]):
        if "model" not in opts:
            raise ValueError("mlx-lora trainer needs `model` (MLX base weights, HF id or path)")
        self.model = opts["model"]
        self.python = opts.get("python", sys.executable)
        self.epochs = int(opts.get("epochs", 3))
        self.batch_size = int(opts.get("batch_size", 4))
        self.num_layers = int(opts.get("num_layers", 8))
        self.lr = float(opts.get("learning_rate", 1e-4))
        self.val_frac = float(opts.get("val_frac", 0.15))
        self.seed = int(opts.get("seed", 0))
        self.max_seq = int(opts.get("max_seq_length", 1024))
        self.allow_download = bool(opts.get("allow_download", False))
        self.labels = list(opts.get("labels", ["scam", "benign"]))
        if len(set(self.labels)) < 2:
            raise ValueError("labels needs at least two distinct labels")
        # bare_labels: the assistant turn is just the label word, so the training loss is on the label
        # instead of being dominated by constant JSON tokens (the default keeps the JSON completion).
        self.bare = bool(opts.get("bare_labels", False))
        self.completions = {lab: (lab if self.bare else json.dumps({"label": lab, "confidence": 1.0}))
                            for lab in self.labels}

    def _env(self) -> dict[str, str] | None:
        """Environment for the model subprocesses: offline from the Hugging Face hub unless downloads are allowed."""
        return None if self.allow_download else {**os.environ, "HF_HUB_OFFLINE": "1"}

    # -- training ------------------------------------------------------------------------- #
    def prepare(self, examples: list[dict], data_dir: Path) -> tuple[int, int]:
        """Write mlx-lm chat data ({"messages": [..., assistant]}) with a train/valid split."""
        ex = list(examples)
        random.Random(self.seed).shuffle(ex)
        # mlx-lm needs at least batch_size examples in each split; with too little data the
        # validation set falls back to a slice of train (loss is then only a sanity check).
        n_val = max(self.batch_size, int(len(ex) * self.val_frac)) if len(ex) >= 4 * self.batch_size else 0
        val, tr = ex[:n_val], ex[n_val:]
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in (("train", tr), ("valid", val or tr[:self.batch_size])):
            with open(data_dir / f"{name}.jsonl", "w") as f:
                for e in rows:
                    f.write(json.dumps({"messages": e["messages"] + [
                        {"role": "assistant", "content": e["completion"]}]}) + "\n")
        return len(tr), len(val)

    def command(self, data_dir: Path, adapter_dir: Path, n_train: int) -> list[str]:
        iters = max(1, math.ceil(self.epochs * n_train / self.batch_size))
        return [self.python, "-m", "mlx_lm.lora", "--model", self.model, "--train", "--data", str(data_dir),
                "--adapter-path", str(adapter_dir), "--iters", str(iters), "--batch-size", str(self.batch_size),
                "--num-layers", str(self.num_layers), "--learning-rate", str(self.lr), "--mask-prompt",
                "--max-seq-length", str(self.max_seq), "--seed", str(self.seed),
                "--steps-per-eval", str(max(1, iters // 4)), "--save-every", str(iters)]

    def train(self, examples: list[dict], out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        n_train, _ = self.prepare(examples, out_dir / "data")
        adapter = out_dir / "adapter"
        log = out_dir / "train.log"
        with open(log, "w") as f:
            r = subprocess.run(self.command(out_dir / "data", adapter, n_train), stdout=f,
                               stderr=subprocess.STDOUT, env=self._env())
        if r.returncode != 0 or not (adapter / self.adapter_file).exists():
            raise RuntimeError(f"{self.name} training failed (exit {r.returncode}); see {log}")
        return adapter

    # -- scoring (probabilities from the model's own logits) -------------------------------- #
    def scorer_options(self) -> dict[str, Any]:
        """Extra keys for the scorer's stdin spec (subclasses add device and dtype)."""
        return {}

    def _run_scorer(self, items: Sequence[list[dict]], adapter: Path | None) -> dict[str, Any]:
        spec = {"model": self.model, "adapter": str(adapter) if adapter else None,
                "items": [{"messages": m} for m in items], "completions": self.completions,
                **self.scorer_options()}
        r = subprocess.run([self.python, str(self.scorer_path)], input=json.dumps(spec), capture_output=True,
                           text=True, env=self._env())
        if r.returncode != 0:
            raise RuntimeError(f"{self.name} scoring failed: {r.stderr[-400:]}")
        return json.loads(r.stdout)

    def score_messages(self, items: Sequence[list[dict]], adapter: Path | None) -> list[float]:
        return self._run_scorer(items, adapter)["p_scam"]

    def score_multiclass(self, items: Sequence[list[dict]], adapter: Path | None) -> list[dict[str, float]]:
        """Per item, {label: probability} over self.labels (softmax of completion log-probs)."""
        probs = self._run_scorer(items, adapter)["probs"]
        return [{lab: probs[lab][i] for lab in self.labels} for i in range(len(items))]

    def score_texts(self, node, texts: Sequence[str], adapter: Path | None) -> list[float]:
        step = Step(node=node.name, task=node.adapter.kind, payload={})
        msgs = [node.adapter.format(step, Context(user_text=t)) for t in texts]
        return self.score_messages(msgs, adapter)

    def make_scorer(self, node, guard) -> Callable[[Path | None], Sequence[float]]:
        return lambda adapter: self.score_texts(node, guard.texts, adapter)

    def fuse_command(self, adapter: Path, fused: Path) -> list[str]:
        return [self.python, "-m", "mlx_lm.fuse", "--model", self.model, "--adapter-path", str(adapter),
                "--save-path", str(fused)]

    # -- serving: fuse the adapter into the base model and import it into Ollama ------------ #
    def export_ollama(self, adapter: Path, out_dir: Path, name: str, ollama: str = "ollama",
                      keep_fused: bool = False, run: Callable = subprocess.run) -> dict[str, Any]:
        """`mlx_lm.fuse` (HF safetensors), then `ollama create NAME` from them, the path checked by hand in research
        block I (Ollama verdicts matched MLX on 100/100 guard messages). GGUF is not used: `mlx_lm.fuse --export-gguf`
        refuses Qwen3. Ollama copies the weights into its own store, so the fused copy (about 1.2 GB for Qwen3-0.6B)
        is deleted afterwards unless keep_fused."""
        import shutil
        out_dir = Path(out_dir)
        fused = out_dir / "fused"
        out_dir.mkdir(parents=True, exist_ok=True)
        log = out_dir / "serve.log"
        steps = [self.fuse_command(adapter, fused),
                 [ollama, "create", name, "-f", str(out_dir / "Modelfile")]]
        with open(log, "w") as f:
            r = run(steps[0], stdout=f, stderr=subprocess.STDOUT, env=self._env())
            if r.returncode != 0:
                raise RuntimeError(f"{self.fuse_name} failed (exit {r.returncode}); see {log}")
            (out_dir / "Modelfile").write_text(f"FROM {fused.resolve()}\n")
            r = run(steps[1], stdout=f, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                raise RuntimeError(f"ollama create failed (exit {r.returncode}); see {log}")
        if not keep_fused:
            shutil.rmtree(fused, ignore_errors=True)
        return {"ollama_model": name, "adapter": str(adapter), "log": str(log), "kept_fused": keep_fused}


register_trainer("mlx-lora", MlxLoraTrainer)
