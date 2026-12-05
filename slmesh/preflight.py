"""Pre-flight check: is everything a mesh needs actually here? Read-only; it never downloads or changes anything.

Checks, from the mesh.yaml alone:
  - each node's server answers and has the model (Ollama: /api/tags; OpenAI-compatible server such as llama-server: /models);
    a tfidf-lr node's model file exists; a simulated node's oracle file exists;
  - the trainer's base model is on this machine (a local folder, or in the Hugging Face cache), its interpreter exists, and with deep=True
    that it can import its libraries (mlx_lm, or torch + transformers + peft);
  - free disk where models are stored, and whether `ollama` is installed when `tune serve` is possible.
Each problem comes with the command that fixes it. Statuses: ok, missing, unreachable (these fail `slmesh doctor`), warn and info (they do not).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import models as M
from .engines import ENGINES, OPENAI_ENGINES, Hardware, detect_hardware, recommend

PROBLEMS = ("missing", "unreachable")
TRAINER_IMPORTS = {"mlx-lora": "import mlx_lm", "peft-lora": "import torch, transformers, peft"}


@dataclass
class Finding:
    status: str          # ok | missing | unreachable | warn | info
    what: str            # e.g. "node classify -> ollama:qwen3:0.6b"
    detail: str = ""
    fix: str = ""


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    @property
    def problems(self) -> list[Finding]:
        return [f for f in self.findings if f.status in PROBLEMS]

    @property
    def ok(self) -> bool:
        return not self.problems

    def render(self, only_problems: bool = False) -> str:
        mark = {"ok": "ok     ", "missing": "MISSING", "unreachable": "DOWN   ", "warn": "warn   ", "info": "info   "}
        lines = []
        for f in self.findings:
            if only_problems and f.status in ("ok", "info"):
                continue
            lines.append(f"[{mark[f.status]}] {f.what}" + (f": {f.detail}" if f.detail else ""))
            if f.fix and f.status != "ok":
                lines.append(f"          fix: {f.fix}")
        return "\n".join(lines)


def node_findings(cfg: dict, base: Path, get: Callable = M.http_get_json) -> list[Finding]:
    out, seen = [], set()
    backends = cfg.get("backends") or {}
    for name, n in (cfg.get("nodes") or {}).items():
        b = backends.get(n.get("backend"), {})
        kind, model = b.get("type", "openai"), n.get("model", "")
        if kind == "ollama":
            url = b.get("base_url", "http://localhost:11434")
            key = ("ollama", url, model)
            if key in seen:
                continue
            seen.add(key)
            what = f"node {name} -> ollama {model}"
            have = M.ollama_installed(url, get)
            if have is None:
                out.append(Finding("unreachable", what, f"no answer from Ollama at {url}",
                                   "start Ollama (open the app, or run `ollama serve`)"))
            elif model in have or (":" not in model and f"{model}:latest" in have):
                out.append(Finding("ok", what, "installed"))
            else:
                out.append(Finding("missing", what, "Ollama is running but does not have this model",
                                   f"slmesh models pull ollama:{model}"))
        elif kind == "openai" or kind in OPENAI_ENGINES:
            url = b.get("base_url", f"http://localhost:{OPENAI_ENGINES.get(kind, 8080)}/v1").rstrip("/")
            what = f"node {name} -> server {url} model {model}"
            key = b.get("api_key") or (os.environ.get(b["api_key_env"]) if b.get("api_key_env") else None)
            try:
                data = get(f"{url}/models", timeout=2.0, headers={"Authorization": f"Bearer {key}"} if key else None)
                ids = [m.get("id", "") for m in data.get("data", [])]
            except Exception:
                out.append(Finding("unreachable", what, f"no answer from {url}/models",
                                   "start the server: " + (ENGINES[kind].launch if kind in ENGINES
                                                           else "for example `llama-server -m <file.gguf> --port <port> --jinja`")))
                continue
            if model in ids or len(ids) == 1:
                out.append(Finding("ok", what, "server is up" + ("" if model in ids else f" (serves {ids[0]!r}; the model field is usually ignored)")))
            else:
                out.append(Finding("warn", what, f"server is up but does not list {model!r}" + (f" (it lists {ids[:3]})" if ids else "")))
        elif kind == "tfidf-lr":
            p = base / b.get("path", "")
            out.append(Finding("ok" if p.exists() else "missing", f"node {name} -> tfidf-lr {p.name}",
                               "found" if p.exists() else f"{p} does not exist",
                               "train it: slmesh tune <mesh.yaml> import <file>, then slmesh tune <mesh.yaml> run"))
        elif kind == "simulated":
            p = base / b.get("oracle", "")
            out.append(Finding("ok" if p.exists() else "missing", f"node {name} -> simulated oracle {p.name}",
                               "found" if p.exists() else f"{p} does not exist"))
    return out


def _trainer_findings(cfg: dict, deep: bool, size_fn: Callable) -> list[Finding]:
    spec = ((cfg.get("learn") or {}).get("tune") or {}) if isinstance(cfg.get("learn"), dict) else {}
    t = spec.get("trainer") or {}
    kind = t.get("type")
    if kind not in TRAINER_IMPORTS:
        return []
    out = []
    model = t.get("model") or ("Qwen/Qwen3-0.6B" if kind == "peft-lora" else None)
    what = f"trainer {kind} base model {model}"
    if model:
        if M.hf_cached(model):
            out.append(Finding("ok", what, "on this machine"))
        else:
            size = size_fn(model)
            big = f" (more than {M.fmt_bytes(M.BIG_DOWNLOAD)}: a large download)" if size and size > M.BIG_DOWNLOAD else ""
            allow = t.get("allow_download", False)
            out.append(Finding("missing", what, f"not downloaded; {'up to ' if size else ''}{M.fmt_bytes(size)}{big}"
                                                + ("" if not allow else "; allow_download is on, so training will fetch it"),
                               f"slmesh models pull hf:{model}"))
    py = t.get("python", sys.executable)
    if not Path(py).exists() and not shutil.which(py):
        out.append(Finding("missing", f"trainer {kind} interpreter", f"{py} not found", "set learn.tune.trainer.python to a Python that has the training libraries"))
    elif deep:
        r = subprocess.run([py, "-c", TRAINER_IMPORTS[kind]], capture_output=True, text=True, timeout=120)
        out.append(Finding("ok" if r.returncode == 0 else "missing", f"trainer {kind} libraries in {py}",
                           "import works" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["import failed"])[-1],
                           "pip install 'slmesh[peft]'" if kind == "peft-lora" else "pip install mlx-lm"))
    if not shutil.which("ollama"):
        out.append(Finding("info", "ollama command", "not on PATH; `slmesh tune ... serve` needs Ollama installed", "https://ollama.com/download"))
    return out


def _hardware_finding(hw: Hardware) -> Finding:
    names = ", ".join(e.name for e, _ in recommend(hw)[:3])
    return Finding("info", "this machine", f"{hw.describe()}; engines to consider: {names} (see `slmesh engines`)")


def check(cfg: dict[str, Any], base_dir: str | Path = ".", *, deep: bool = False, get: Callable = M.http_get_json,
          size_fn: Callable = M.hf_size, free_fn: Callable = M.free_bytes, hardware: Hardware | None = None) -> Report:
    rep = Report()
    rep.findings.append(_hardware_finding(hardware or detect_hardware()))
    rep.findings += node_findings(cfg, Path(base_dir), get)
    rep.findings += _trainer_findings(cfg, deep, size_fn)
    free = free_fn(M.hf_cache_dir())
    rep.findings.append(Finding("warn" if free < M.LOW_DISK else "ok", "disk for models", f"{M.fmt_bytes(free)} free at {M.hf_cache_dir()}",
                                "free some space before any download" if free < M.LOW_DISK else ""))
    return rep


def trainer_blocker(cfg: dict[str, Any], size_fn: Callable = M.hf_size) -> str | None:
    """A message if training would have to download the base model and the config does not allow it; else None."""
    spec = ((cfg.get("learn") or {}).get("tune") or {}) if isinstance(cfg.get("learn"), dict) else {}
    t = spec.get("trainer") or {}
    if t.get("type") not in TRAINER_IMPORTS or t.get("allow_download"):
        return None
    model = t.get("model") or ("Qwen/Qwen3-0.6B" if t.get("type") == "peft-lora" else None)
    if not model or M.hf_cached(model):
        return None
    size = size_fn(model)
    return (f"the trainer's base model {model} is not on this machine ({'up to ' if size else ''}{M.fmt_bytes(size)} to download). "
            f"Download it yourself with `slmesh models pull hf:{model}`, or set learn.tune.trainer.allow_download: true to let training fetch it")
