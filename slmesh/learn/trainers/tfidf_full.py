"""Full retraining of a tfidf-lr node from all labelled feedback (optional; needs scikit-learn).

Config (learn.tune.trainer): {type: tfidf-lr, C_grid: [0.3, 1, 3, 10, 30, 100, 300, 1000], folds: 5, seed: 0,
                             target_acc: 0.995}
Procedure (research block L7): TF-IDF over word 1-2 grams (sublinear tf, lowercase), logistic regression with C picked
by stratified k-fold cross-validated log-loss on the training examples only, then refit on all of them. The artifact is
the tool's tfidf-lr JSON, so serving needs numpy only. Unlike learn.tfidf (per-batch SGD on a fixed vocabulary), every
run rebuilds the vocabulary from scratch.
Each artifact also carries a suggested cascade threshold (`cascade.small_conf`), picked as in research block L6: the
smallest t in 0.50..0.99 at which the out-of-fold accuracy on items with confidence >= t reaches target_acc. It uses
the training labels only, never the guard or test sets, and is a suggestion: the mesh config is not changed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from ...backends.tfidf import TfidfLRBackend
from ..tune import register_trainer

C_GRID = [0.3, 1, 3, 10, 30, 100, 300, 1000]
T_GRID = [round(0.50 + 0.01 * i, 2) for i in range(50)]


def suggest_threshold(p_scam: Sequence[float], y: Sequence[int], target_acc: float = 0.995) -> dict[str, Any] | None:
    """Smallest t with accuracy >= target_acc on items whose confidence max(p, 1-p) is >= t (None if none)."""
    pairs = [(max(p, 1 - p), (p >= 0.5) == bool(lab)) for p, lab in zip(p_scam, y)]
    for t in T_GRID:
        kept = [ok for c, ok in pairs if c >= t]
        if kept and sum(kept) / len(kept) >= target_acc:
            return {"small_conf": t, "coverage": round(len(kept) / len(pairs), 4),
                    "oof_acc": round(sum(kept) / len(kept), 4), "target_acc": target_acc}
    return None


def examples_to_xy(examples: list[dict]) -> tuple[list[str], list[int]]:
    """SFT examples from export_sft (tfidf_lr adapter: the user turn is the raw text) -> texts, 1 = scam."""
    texts = [e["messages"][-1]["content"] for e in examples]
    labels = [1 if json.loads(e["completion"])["label"] == "scam" else 0 for e in examples]
    return texts, labels


class TfidfFullTrainer:
    name = "tfidf-lr"

    def __init__(self, opts: dict[str, Any]):
        self.c_grid = [float(c) for c in opts.get("C_grid", C_GRID)]
        self.folds = int(opts.get("folds", 5))
        self.seed = int(opts.get("seed", 0))
        self.target_acc = float(opts.get("target_acc", 0.995))

    def train(self, examples: list[dict], out_dir: Path) -> Path:
        try:
            import numpy as np
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold, cross_val_predict
            from sklearn.pipeline import make_pipeline
        except ImportError as e:
            raise RuntimeError("the tfidf-lr trainer needs scikit-learn (pip install 'slmesh[train]')") from e
        texts, y = examples_to_xy(examples)
        y = np.asarray(y)
        minority = int(min(y.sum(), len(y) - y.sum()))
        folds = min(self.folds, minority)
        if folds < 2:
            raise ValueError("tfidf-lr retraining needs at least 2 labelled examples of each class")
        kw = dict(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
        cv = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
        best = None
        for C in self.c_grid:
            pipe = make_pipeline(TfidfVectorizer(**kw), LogisticRegression(C=C, max_iter=2000))
            p = cross_val_predict(pipe, texts, y, cv=cv, method="predict_proba")[:, 1]
            p = np.clip(p, 1e-12, 1 - 1e-12)
            ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            if best is None or ll < best[0]:
                best = (ll, C, p)
        vec = TfidfVectorizer(**kw)
        lr = LogisticRegression(C=best[1], max_iter=2000).fit(vec.fit_transform(texts), y)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        art = out_dir / "model.json"
        art.write_text(json.dumps({
            "type": "tfidf-lr", "version": 1, "classes": ["benign", "scam"], "ngram_range": [1, 2],
            "lowercase": True, "sublinear_tf": True, "token_pattern": vec.token_pattern,
            "vocab": {k: int(v) for k, v in vec.vocabulary_.items()}, "idf": vec.idf_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
            "trained": {"C": best[1], "cv_logloss": round(best[0], 6), "n": len(texts), "folds": folds,
                        "suggested_cascade": suggest_threshold(best[2].tolist(), y.tolist(), self.target_acc)}}))
        return art

    def make_scorer(self, node, guard) -> Callable[[Path | None], Sequence[float]]:
        base = getattr(node, "base_backend", None) or node.backend  # None = the untuned model from the config

        def score(artifact: Path | None) -> list[float]:
            model = base if artifact is None else TfidfLRBackend(artifact)
            return [model.prob_positive(t) for t in guard.texts]
        return score

    def serve(self, node, artifact: Path | None) -> None:
        """Make `node` answer with `artifact` (None = the untuned model from the config)."""
        if not hasattr(node, "base_backend"):
            node.base_backend = node.backend
        node.backend = node.base_backend if artifact is None else TfidfLRBackend(artifact)


register_trainer("tfidf-lr", TfidfFullTrainer)
