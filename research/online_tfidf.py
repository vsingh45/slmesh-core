"""Does online feedback help the tfidf-lr node, and does the guard stop poisoned feedback?

Setup (all inside the TRAIN split; test is scored once at the end, never used for choices):
  seed   30 msgs  -> initial model (vocabulary, idf and starting weights; C=10 fixed a priori)
  guard  100 msgs -> fixed guard set (the shared Guard's minimum size), never trained on
  stream 50 msgs  -> labelled feedback arriving one at a time, in a shuffled order
Arms: static | online guarded | online unguarded | full retrain on seed+stream (reference)
Each runs with clean labels and with 20% of stream labels flipped. 5 shuffles; mean over them.
Vocabulary is fixed by the seed set, so online updates cannot learn new words (a real limit).

  python research/online_tfidf.py --out research/results/real-sms-v1/online_tfidf
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.backends.tfidf import TfidfLRBackend  # noqa: E402
from slmesh.learn.guard import Guard  # noqa: E402
from slmesh.learn.tfidf_online import OnlineTfidf  # noqa: E402

VEC = dict(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)


def fit(texts, labels) -> dict:
    vec = TfidfVectorizer(**VEC)
    lr = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform(texts),
                                                     [1 if y == "scam" else 0 for y in labels])
    return {"type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": list(vec.ngram_range),
            "lowercase": True, "sublinear_tf": True, "token_pattern": vec.token_pattern,
            "vocab": {k: int(v) for k, v in vec.vocabulary_.items()}, "idf": vec.idf_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


class NoGuard(Guard):
    """Same object, but accepts every candidate: the 'unguarded' arm."""
    def accepts(self, old, new): return True


def load(tmp: Path, spec: dict) -> TfidfLRBackend:
    p = tmp / "m.json"
    p.write_text(json.dumps(spec))
    return TfidfLRBackend(p)


def score(m: TfidfLRBackend, rows) -> dict:
    pred = [m.prob_positive(r["text"]) >= 0.5 for r in rows]
    sc = [r["label"] == "scam" for r in rows]
    tp = sum(p and s for p, s in zip(pred, sc)); tn = sum((not p) and (not s) for p, s in zip(pred, sc))
    return {"acc": (tp + tn) / len(rows), "recall": tp / sum(sc), "spec": tn / (len(rows) - sum(sc))}


def split(train, rng):
    pos = [r for r in train if r["label"] == "scam"]; neg = [r for r in train if r["label"] != "scam"]
    rng.shuffle(pos); rng.shuffle(neg)
    seed = pos[:12] + neg[:18]; guard = pos[12:52] + neg[18:78]
    stream = pos[52:] + neg[78:]; rng.shuffle(stream)
    return seed, guard, stream


def run(train, test, shuffle_seed, flip, tmp):
    rng = random.Random(shuffle_seed)
    seed, guard, stream = split(train, rng)
    spec = fit([r["text"] for r in seed], [r["label"] for r in seed])
    stream = [dict(r) for r in stream]
    if flip:
        for r in rng.sample(stream, int(flip * len(stream))):
            r["label"] = "benign" if r["label"] == "scam" else "scam"
    g = [(r["text"], r["label"]) for r in guard]
    out = {"static": score(load(tmp, spec), test)}
    for name, cls in (("online guarded", Guard), ("online unguarded", NoGuard)):
        ol = OnlineTfidf(load(tmp, spec), cls(g, tol=0.01), batch=10, lr=0.5)
        for r in stream:
            ol.feedback(r["text"], r["label"])
        ol.flush()
        out[name] = {**score(ol.model, test), "accepted": ol.accepted, "rejected": ol.rejected}
    full = fit([r["text"] for r in seed + stream], [r["label"] for r in seed + stream])
    out["full retrain (reference)"] = score(load(tmp, full), test)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(HERE / "data" / "smishing_v0_train.jsonl"))
    ap.add_argument("--test", default=str(HERE / "data" / "smishing_v0_test.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train = [json.loads(l) for l in open(a.train)]; test = [json.loads(l) for l in open(a.test)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for flip in (0.0, 0.2):
        for s in range(5):
            for arm, m in run(train, test, s, flip, out).items():
                rows.append({"flip": flip, "shuffle": s, "arm": arm, **m})
    (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    md = ["# Online TF-IDF-LR on the SMS test split (n=120, 48 scam); mean over 5 shuffles", ""]
    for flip in (0.0, 0.2):
        md += [f"### stream labels flipped: {flip:.0%}", "",
               "| arm | accuracy | scam recall | specificity | batches accepted/rejected |", "|---|---|---|---|---|"]
        for arm in ("static", "online guarded", "online unguarded", "full retrain (reference)"):
            rs = [r for r in rows if r["flip"] == flip and r["arm"] == arm]
            f = lambda k: f"{np.mean([r[k] for r in rs]):.3f} ± {np.std([r[k] for r in rs]):.3f}"
            ar = (f"{np.mean([r['accepted'] for r in rs]):.1f}/{np.mean([r['rejected'] for r in rs]):.1f}"
                  if "accepted" in rs[0] else "-")
            md.append(f"| {arm} | {f('acc')} | {f('recall')} | {f('spec')} | {ar} |")
        md.append("")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
