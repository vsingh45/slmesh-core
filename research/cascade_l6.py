"""TF-IDF-first cascade on the REAL Banking77 security view (pre-registered in PLAN.md block L6).

TF-IDF answers when its confidence (larger class probability) is >= t; otherwise the LoRA answer is used. The LoRA
probabilities are the cached scores from block L5 (no model is run). t is chosen ONLY from 5-fold out-of-fold TF-IDF
probabilities on security_train: the smallest t in 0.50..0.99 whose out-of-fold accuracy on items with confidence >= t is
at least 0.995. The test sets are then scored once with that t.
  python research/cascade_l6.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "banking77_v1"
CACHE = Path.home() / "slmesh-work" / "banking77_lora" / "security"
LABELS = ["other", "security"]  # sklearn's sorted class order
TARGET = 0.995
GRID = [round(0.50 + 0.01 * i, 2) for i in range(50)]


def rd(p):
    return [json.loads(line) for line in open(p)]


def pipe():  # same settings as baseline_tfidf_l.py
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                         LogisticRegression(C=10, max_iter=2000))


def lora(tag, n):
    probs = [p for line in open(CACHE / f"scores_{tag}.jsonl") for p in json.loads(line)]
    assert len(probs) == n, (tag, len(probs), n)
    return [max(p, key=p.get) for p in probs]


def m(y, pred):
    return {"acc": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4)}


def main():
    train = rd(DATA / "security_train.jsonl")
    X, y = [r["text"] for r in train], np.array([r["label"] for r in train])
    oof = cross_val_predict(pipe(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
    conf, pred = oof.max(axis=1), np.array(LABELS)[oof.argmax(axis=1)]
    t = None
    for g in GRID:
        keep = conf >= g
        if keep.any() and (pred[keep] == y[keep]).mean() >= TARGET:
            t = g
            break
    out = {"REAL_DATA": True, "block": "L6", "target_oof_acc": TARGET, "t": t,
           "oof_at_t": None if t is None else {"coverage": round(float((conf >= t).mean()), 4),
                                                "acc": round(float((pred[conf >= t] == y[conf >= t]).mean()), 4)}}
    if t is None:
        out["result"] = "no t reached the target; cascade not run (as registered)"
    else:
        model = pipe().fit(X, y)
        for tag in ("test", "test_heldout_intent"):
            rows = rd(DATA / f"security_{tag}.jsonl")
            yt = [r["label"] for r in rows]
            p = model.predict_proba([r["text"] for r in rows])
            tc, tp = p.max(axis=1), list(np.array(LABELS)[p.argmax(axis=1)])
            lp = lora(tag, len(rows))
            casc = [a if c >= t else b for a, b, c in zip(tp, lp, tc)]
            kept = tc >= t
            sweep = {}
            for g in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
                cg = [a if c >= g else b for a, b, c in zip(tp, lp, tc)]
                sweep[str(g)] = {**m(yt, cg), "escalated": round(float((tc < g).mean()), 4)}
            out[tag] = {"n": len(rows), "tfidf_only": m(yt, tp), "lora_only": m(yt, lp), "cascade": m(yt, casc),
                        "escalated_share": round(float((~kept).mean()), 4),
                        "tfidf_acc_on_items_it_answers": round(float(np.mean(np.array(tp)[kept] == np.array(yt)[kept])), 4),
                        "sweep_descriptive_only": sweep}
        te, ho = out["test"], out["test_heldout_intent"]
        out["criterion_1"] = bool(te["cascade"]["acc"] >= te["lora_only"]["acc"] - 0.002 and te["escalated_share"] <= 0.5)
        out["criterion_2"] = bool(ho["cascade"]["macro_f1"] >= ho["lora_only"]["macro_f1"] - 0.02)
    body = json.dumps(out, indent=1)
    (HERE / "results" / "block_l6_cascade.json").write_text(body)
    print(body)


if __name__ == "__main__":
    main()
