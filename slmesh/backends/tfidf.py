"""A non-LLM 'model': TF-IDF + logistic regression, run with numpy only.

Training needs scikit-learn (see research/train_tfidf.py, optional extra `research`); the
exported JSON holds the vocabulary, idf weights and coefficients, so inference needs no
sklearn and no pickle. The backend answers in the classifier JSON format
({"label": ..., "confidence": ...}) so the normal `tfidf_lr` adapter parses it.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

from ..types import Message
from .base import BackendError, Completion


class TfidfLRBackend:
    cacheable = False  # deterministic and instant; experiment caches need not store it

    def __init__(self, path: str | Path):
        try:
            m = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise BackendError(f"cannot load tfidf-lr model {path}: {e}") from e
        if m.get("type") != "tfidf-lr":
            raise BackendError(f"{path} is not a tfidf-lr model")
        self.vocab: dict[str, int] = m["vocab"]
        self.idf = np.asarray(m["idf"], dtype=float)
        self.coef = np.asarray(m["coef"], dtype=float)
        self.intercept = float(m["intercept"])
        self.lo, self.hi = m["ngram_range"]
        self.lowercase = m.get("lowercase", True)
        self.sublinear = m.get("sublinear_tf", True)
        self.pattern = re.compile(m.get("token_pattern", r"(?u)\b\w\w+\b"))
        self.neg, self.pos = m["classes"]  # classes[1] is the positive ("scam") class

    def prob_positive(self, text: str) -> float:
        toks = self.pattern.findall(text.lower() if self.lowercase else text)
        counts: dict[int, int] = {}
        for n in range(self.lo, self.hi + 1):
            for i in range(len(toks) - n + 1):
                j = self.vocab.get(" ".join(toks[i:i + n]))
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
        if not counts:
            z = self.intercept
        else:
            idx = np.fromiter(counts, dtype=int)
            tf = np.fromiter(counts.values(), dtype=float)
            if self.sublinear:
                tf = 1.0 + np.log(tf)
            x = tf * self.idf[idx]
            norm = float(np.linalg.norm(x))
            z = float(self.coef[idx] @ (x / norm)) + self.intercept if norm > 0 else self.intercept
        return 1.0 / (1.0 + math.exp(-z))

    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None) -> Completion:
        t0 = time.perf_counter()
        p = self.prob_positive(messages[-1]["content"])
        label, conf = (self.pos, p) if p >= 0.5 else (self.neg, 1.0 - p)
        return Completion(text=json.dumps({"label": label, "confidence": round(conf, 4)}),
                          latency_ms=(time.perf_counter() - t0) * 1000)
