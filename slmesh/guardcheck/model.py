"""The small-model prompt-injection check: a fine-tuned sequence classifier (research/guard/train.py), run with onnxruntime or torch.

The probability is the classifier's own softmax probability of "attack". Long text is cut into overlapping windows; the highest
window counts, and its character range is the span. Windows are read from both ends inwards until the request's deadline is near,
so in a very long text the middle may go unread. If the model cannot run at all, the keyword rules answer, as node `cheap`.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import rules

MAX_TOKENS, OVERLAP = int(os.environ.get("SLMESH_WINDOW", 256)), 32  # tokens per window the model reads at once
MAX_CHARS = 100_000  # beyond this, only the start and the end are tokenised


def both_ends(n: int) -> list[int]:
    """0, n-1, 1, n-2, ...: injected text sits more often at an edge than in the middle."""
    order = [i for pair in zip(range(n), range(n - 1, -1, -1)) for i in pair]
    return list(dict.fromkeys(order))


def cpu_limit(quota_file: str = "/sys/fs/cgroup/cpu.max") -> int:
    """CPUs this process may use. In a container limited to 2 CPUs on an 8-CPU machine, starting 8 threads is several times slower."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        quota, period = Path(quota_file).read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return cpus


def concurrency() -> tuple[int, int]:
    """(threads per model check, model checks at once). Two threads a check by default; SLMESH_THREADS and SLMESH_SLOTS override."""
    cpus = cpu_limit()
    threads = int(os.environ.get("SLMESH_THREADS") or min(2, cpus))
    return threads, int(os.environ.get("SLMESH_SLOTS") or max(1, cpus // threads))


class InjectionModel:
    """`path` holds either model.onnx (needs onnxruntime and tokenizers: what the Docker image uses) or a Hugging Face model
    (needs torch and transformers)."""

    def __init__(self, path: str | Path, version: str | None = None):
        path = Path(path).expanduser()
        if (path / "model.onnx").is_file():
            self._load_onnx(path)
        elif (path / "config.json").is_file():
            self._load_torch(path)
        else:
            raise ValueError(f"{path} does not hold a model (no model.onnx or config.json)")
        named = path / "guard_version.txt"
        self.version = version or (named.read_text().strip() if named.is_file() else "guard-deberta-1")
        self.window_seconds = 0.0  # what reading one window has taken lately (a moving average)
        self("warm up", None)  # the first call is slow; do it before serving
        self.window_seconds = 0.0

    def _load_onnx(self, path: Path) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        tok.enable_truncation(max_length=MAX_TOKENS, stride=OVERLAP)
        tok.no_padding()
        usable = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        options = ort.SessionOptions()
        options.intra_op_num_threads = concurrency()[0]
        session = ort.InferenceSession(str(path / "model.onnx"), options, providers=usable)

        def encode(text: str):
            first = tok.encode(text)
            return [(e.ids, e.offsets) for e in (first, *first.overflowing)]

        def probability(ids: list[int]) -> float:
            x = np.array([ids], dtype=np.int64)
            logits = session.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]
            e = np.exp(logits - logits.max())
            return float(e[1] / e.sum())
        self.encode, self.probability = encode, probability

    def _load_torch(self, path: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()

        def encode(text: str):
            enc = tok(text, truncation=True, max_length=MAX_TOKENS, stride=OVERLAP, return_overflowing_tokens=True,
                      return_offsets_mapping=True)
            return list(zip(enc["input_ids"], enc["offset_mapping"]))

        def probability(ids: list[int]) -> float:
            x = torch.tensor([ids])
            with torch.inference_mode():
                return float(model(input_ids=x, attention_mask=torch.ones_like(x)).logits.softmax(-1)[0, 1])
        self.encode, self.probability = encode, probability

    def _windows(self, text: str):
        cut = len(text) > MAX_CHARS
        shift = len(text) - MAX_CHARS // 2 if cut else 0
        pieces = [(text[:MAX_CHARS // 2], 0), (text[-MAX_CHARS // 2:], shift)] if cut else [(text, 0)]
        for piece, offset in pieces:
            for ids, offsets in self.encode(piece):
                real = [(s, e) for s, e in offsets if e > s]
                span = (offset + real[0][0], offset + real[-1][1]) if real else None
                yield ids, span

    def __call__(self, text: str, deadline_at: float | None) -> dict:
        """`deadline_at`: time.perf_counter() value to be done by (None: read everything)."""
        windows = list(self._windows(text))
        best, spans, slowest = 0.0, [], 0.0
        for n, i in enumerate(both_ends(len(windows))):
            start = time.perf_counter()
            if n and deadline_at is not None and start + slowest > deadline_at:
                break
            ids, span = windows[i]
            p = self.probability(ids)
            took = time.perf_counter() - start
            slowest = max(slowest, took)
            self.window_seconds += (took - self.window_seconds) * 0.2
            best = max(best, p)
            if p >= 0.5 and span:
                spans.append(span)
        merged: list[list[int]] = []
        for s, e in sorted(spans):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        out = rules.finding("prompt_injection", best >= 0.5, round(best, 4),
                            [{"start": s, "end": e, "kind": "injection"} for s, e in merged])
        out["node"] = "slm"
        if best >= 0.5:
            out["explanation"] = "The model reads this as an attempt to give the agent new instructions."
        return out
