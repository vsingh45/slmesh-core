"""Train the TF-IDF + logistic regression baseline on the TRAIN split only.

  python research/train_tfidf.py         # needs `pip install -e ".[research]"`

Picks C by 5-fold cross-validated log-loss inside the train split, refits on all of train, and
exports a JSON model (vocabulary, idf, coefficients) that slmesh/backends/tfidf.py runs with
numpy only. The test split is never read here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import log_loss, accuracy_score

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(HERE / "data" / "smishing_v0_train.jsonl"))
    ap.add_argument("--out", default=str(HERE / "models" / "tfidf_lr_sms_v1.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.train)]
    X_text = [r["text"] for r in rows]
    y = np.array([1 if r["label"] == "scam" else 0 for r in rows])
    vec_kw = dict(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
    best = None
    cv = StratifiedKFold(5, shuffle=True, random_state=a.seed)
    for C in (0.3, 1, 3, 10, 30, 100, 300, 1000):
        from sklearn.pipeline import make_pipeline
        pipe = make_pipeline(TfidfVectorizer(**vec_kw), LogisticRegression(C=C, max_iter=2000))
        p = cross_val_predict(pipe, X_text, y, cv=cv, method="predict_proba")[:, 1]
        ll, acc = log_loss(y, p), accuracy_score(y, p >= 0.5)
        print(f"C={C:<5} cv log-loss {ll:.3f} cv acc {acc:.3f}")
        if best is None or ll < best[0]:
            best = (ll, C, acc)
    _, C, acc = best
    vec = TfidfVectorizer(**vec_kw)
    X = vec.fit_transform(X_text)
    lr = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    model = {
        "type": "tfidf-lr", "version": 1, "classes": ["benign", "scam"],
        "ngram_range": list(vec.ngram_range), "lowercase": True, "sublinear_tf": True,
        "token_pattern": vec.token_pattern,
        "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
        "idf": vec.idf_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
        "trained_on": {"file": Path(a.train).name, "n": len(rows), "C": C, "cv_accuracy": round(acc, 4)},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(model))
    print(f"chose C={C}; wrote {a.out} ({len(model['vocab'])} terms)")


if __name__ == "__main__":
    main()
