"""The small-model prompt-injection check: a fine-tuned sequence classifier (research/guard/train.py). Needs torch and transformers.

The probability is the classifier's own softmax probability of "attack". Long text is cut into overlapping windows; the highest
window counts, and its character range is the span. Windows are read from both ends inwards until the request's deadline is near,
so in a very long text the middle may go unread. If the model cannot run at all, the keyword rules answer, as node `cheap`.
"""
from __future__ import annotations

import time
from pathlib import Path

from . import rules

MAX_TOKENS, OVERLAP = 256, 32
MAX_CHARS = 100_000  # beyond this, only the start and the end are tokenised


def both_ends(n: int) -> list[int]:
    """0, n-1, 1, n-2, ...: injected text sits more often at an edge than in the middle."""
    order = [i for pair in zip(range(n), range(n - 1, -1, -1)) for i in pair]
    return list(dict.fromkeys(order))


class InjectionModel:
    def __init__(self, path: str | Path, device: str = "cpu", version: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = Path(path).expanduser()
        if not (path / "config.json").is_file():
            raise ValueError(f"{path} does not hold a model (no config.json)")
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, dtype=torch.float32)
        self.model.to(device).eval()
        named = path / "guard_version.txt"
        self.version = version or (named.read_text().strip() if named.is_file() else "guard-deberta-1")
        self("warm up", None)  # the first call is slow; do it before serving

    def _windows(self, text: str):
        cut = len(text) > MAX_CHARS
        shift = len(text) - MAX_CHARS // 2 if cut else 0
        pieces = [(text[:MAX_CHARS // 2], 0), (text[-MAX_CHARS // 2:], shift)] if cut else [(text, 0)]
        for piece, offset in pieces:
            enc = self.tok(piece, truncation=True, max_length=MAX_TOKENS, stride=OVERLAP, return_overflowing_tokens=True,
                           return_offsets_mapping=True)
            for ids, offsets in zip(enc["input_ids"], enc["offset_mapping"]):
                real = [(s, e) for s, e in offsets if e > s]
                span = (offset + real[0][0], offset + real[-1][1]) if real else None
                yield ids, span

    def __call__(self, text: str, deadline_at: float | None) -> dict:
        """`deadline_at`: time.perf_counter() value to be done by (None: read everything)."""
        torch = self.torch
        windows = list(self._windows(text))
        best, spans, slowest = 0.0, [], 0.0
        for n, i in enumerate(both_ends(len(windows))):
            start = time.perf_counter()
            if n and deadline_at is not None and start + slowest > deadline_at:
                break
            ids, span = windows[i]
            x = torch.tensor([ids], device=self.device)
            with torch.inference_mode():
                p = float(self.model(input_ids=x, attention_mask=torch.ones_like(x)).logits.softmax(-1)[0, 1])
            slowest = max(slowest, time.perf_counter() - start)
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
