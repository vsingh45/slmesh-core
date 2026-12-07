"""The cheap node for any set of labels: TF-IDF + multinomial logistic regression. Inference is numpy only; `train` needs scikit-learn.
It replies {"label": ..., "confidence": ...}, confidence being the probability of the chosen label (uncalibrated)."""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

from ..types import Message
from .base import BackendError, Completion

PATTERN = r"(?u)\b\w\w+\b"


def train(rows: list[dict], seed: int = 0, max_features: int = 30000) -> dict:
    """rows {text, label} -> the model as plain JSON (no pickle)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    if len({r["label"] for r in rows}) < 3:
        raise ValueError("tfidf-multi needs at least 3 labels")
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=max_features, token_pattern=PATTERN)
    clf = LogisticRegression(C=10, max_iter=2000, random_state=seed).fit(vec.fit_transform([r["text"] for r in rows]),
                                                                         [r["label"] for r in rows])
    return {"type": "tfidf-multi", "classes": [str(c) for c in clf.classes_], "vocab": {t: int(i) for t, i in vec.vocabulary_.items()},
            "idf": [round(float(x), 6) for x in vec.idf_], "coef": [[round(float(x), 5) for x in row] for row in clf.coef_],
            "intercept": [float(x) for x in clf.intercept_]}


class TfidfMultiBackend:
    cacheable = False

    def __init__(self, path: str | Path):
        try:
            m = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise BackendError(f"cannot load tfidf-multi model {path}: {e}") from e
        if m.get("type") != "tfidf-multi":
            raise BackendError(f"{path} is not a tfidf-multi model")
        self.classes, self.vocab = m["classes"], m["vocab"]
        self.idf, self.coef = np.asarray(m["idf"]), np.asarray(m["coef"])
        self.intercept = np.asarray(m["intercept"])
        self.pattern = re.compile(PATTERN)

    def probabilities(self, text: str) -> np.ndarray:
        toks = self.pattern.findall(text.lower())
        counts: dict[int, int] = {}
        for gram in toks + [a + " " + b for a, b in zip(toks, toks[1:])]:
            j = self.vocab.get(gram)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        z = self.intercept.copy()
        if counts:
            idx = np.fromiter(counts, dtype=int)
            x = np.array([1 + math.log(counts[j]) for j in idx]) * self.idf[idx]
            z = z + self.coef[:, idx] @ (x / np.linalg.norm(x))
        e = np.exp(z - z.max())
        return e / e.sum()

    def chat(self, model: str, messages: list[Message], **_) -> Completion:
        start = time.perf_counter()
        text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        p = self.probabilities(text)
        i = int(p.argmax())
        reply = json.dumps({"label": self.classes[i], "confidence": float(p[i])})
        return Completion(text=reply, latency_ms=(time.perf_counter() - start) * 1000)
