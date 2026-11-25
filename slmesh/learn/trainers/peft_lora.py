"""Cross-platform LoRA fine-tuning with Hugging Face transformers + peft (optional extra `peft`).

Drop-in sibling of `mlx-lora`: same options, same defaults (Qwen3-0.6B, LoRA on all linear layers of the last
`num_layers`=8 blocks, 3 epochs, batch 4, learning rate 1e-4, rank 8, scale 20), same training data, and the same scoring
(each label's probability is read from the model's own logits), so a guard compares like with like across trainers. It runs
on CUDA, Apple MPS or CPU (`device: auto` picks cuda, then mps, then cpu).

Config (learn.tune.trainer):
  {type: peft-lora, model: Qwen/Qwen3-0.6B (HF id or local path), python: /path/to/python (has torch, transformers, peft),
   device: auto|cuda|mps|cpu, dtype: auto|float32|bfloat16|float16, rank: 8, scale: 20,
   epochs: 3, batch_size: 4, num_layers: 8, learning_rate: 1.0e-4, val_frac: 0.15, seed: 0, max_seq_length: 1024,
   labels: [scam, benign], bare_labels: false, allow_download: false}
Everything runs in subprocesses of `python`, so the tool's own environment needs no ML packages.
Differences from mlx-lora that cannot be removed: different numerics (torch vs MLX), and batches are reshuffled each epoch
instead of length-bucketed, so the two trainers' adapters are not identical for the same seed.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..tune import register_trainer
from .mlx_lora import MlxLoraTrainer

HERE = Path(__file__).parent


class PeftLoraTrainer(MlxLoraTrainer):
    """Shares data preparation, label handling, scoring plumbing and Ollama export with MlxLoraTrainer; only the
    training command, the scorer script, the adapter file and the merge step differ."""
    name = "peft-lora"
    scorer_path = HERE / "_peft_score.py"
    adapter_file = "adapter_model.safetensors"
    fuse_name = "peft merge"

    def __init__(self, opts: dict[str, Any]):
        opts = dict(opts)
        opts.setdefault("model", "Qwen/Qwen3-0.6B")
        super().__init__(opts)
        self.device = str(opts.get("device", "auto"))
        self.dtype = str(opts.get("dtype", "auto"))
        self.rank = int(opts.get("rank", 8))
        self.scale = float(opts.get("scale", 20.0))

    def scorer_options(self) -> dict[str, Any]:
        return {"device": self.device, "dtype": self.dtype}

    def command(self, data_dir: Path, adapter_dir: Path, n_train: int) -> list[str]:
        iters = max(1, math.ceil(self.epochs * n_train / self.batch_size))
        return [self.python, str(HERE / "_peft_train.py"), "--model", self.model, "--data", str(data_dir),
                "--adapter-path", str(adapter_dir), "--iters", str(iters), "--batch-size", str(self.batch_size),
                "--num-layers", str(self.num_layers), "--learning-rate", str(self.lr),
                "--max-seq-length", str(self.max_seq), "--seed", str(self.seed),
                "--steps-per-eval", str(max(1, iters // 4)), "--rank", str(self.rank), "--scale", str(self.scale),
                "--device", self.device, "--dtype", self.dtype]

    def fuse_command(self, adapter: Path, fused: Path) -> list[str]:
        return [self.python, str(HERE / "_peft_merge.py"), "--model", self.model, "--adapter", str(adapter),
                "--save-path", str(fused), "--dtype", "bfloat16" if self.dtype == "auto" else self.dtype]


register_trainer("peft-lora", PeftLoraTrainer)
