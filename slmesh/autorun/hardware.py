"""Which trainers `slmesh auto` uses on this machine, and which interpreter has their libraries."""
from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..engines import Hardware

TRAINERS = ("mlx-lora", "peft-lora", "agl-rl", "apo", "none")
NEEDS = {"mlx-lora": "import mlx_lm", "peft-lora": "import torch, transformers, peft", "apo": "from agentlightning import APO; import openai, poml",
         "agl-rl": "import torch, transformers, peft"}
ROUTER_BASE = {"mlx-lora": "mlx-community/Qwen3-0.6B-bf16", "peft-lora": "Qwen/Qwen3-0.6B", "agl-rl": "Qwen/Qwen3-0.6B"}


@dataclass(frozen=True)
class Plan:
    node_trainer: str | None   # LoRA trainer for the small node, or None
    router_trainer: str        # mlx-lora | peft-lora | agl-rl | apo | none
    why: str                   # one sentence for the summary
    node_skip: str = ""        # why no LoRA, if there is none


def plan(hw: Hardware, override: str | None = None) -> Plan:
    if override and override not in TRAINERS:
        raise ValueError(f"--trainer must be one of {', '.join(TRAINERS)}")
    if override:
        node = {"mlx-lora": "mlx-lora", "peft-lora": "peft-lora", "agl-rl": "peft-lora"}.get(override)
        return Plan(node, override, f"--trainer {override} was given", "" if node else f"--trainer {override} trains no node weights")
    if hw.apple_silicon:
        return Plan("mlx-lora", "mlx-lora", "Apple silicon: supervised LoRA with mlx-lora")
    if hw.nvidia and hw.os == "linux":
        return Plan("peft-lora", "agl-rl", "Linux with an NVIDIA GPU: LoRA with peft, then Agent Lightning + verl GRPO for the router")
    if hw.nvidia:
        return Plan("peft-lora", "peft-lora", "NVIDIA GPU, but verl needs Linux: supervised LoRA with peft")
    why = "CPU only" if not hw.amd else "AMD GPU (no tested trainer)"
    return Plan(None, "apo", f"{why}: no weight training; Agent Lightning APO on the router prompt and a skill-table bandit",
                f"{why}: LoRA training is skipped")


def interpreter(trainer: str, configured: str | None = None, run: Callable = subprocess.run,
                candidates: Sequence[str] | None = None) -> str | None:
    """A Python that can import what `trainer` needs: the configured one, else this one, else python3 variants and ~/slmesh-work venvs."""
    if candidates is None:
        found = [configured] if configured else [sys.executable, shutil.which("python3.11"), shutil.which("python3")]
        if not configured:
            found += [str(p) for p in sorted(Path.home().glob("slmesh-work/venv-*/bin/python"))]
        candidates = [c for c in found if c]
    for py in dict.fromkeys(candidates):
        try:
            if run([py, "-c", NEEDS[trainer]], capture_output=True, text=True, timeout=180).returncode == 0:
                return py
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None
