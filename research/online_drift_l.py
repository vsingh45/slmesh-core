"""Online-learning drift test on the SYNTHETIC block-L sets (research only; pre-registered in PLAN.md block L3).

A multinomial logistic model (hashing n-grams + SGD) is trained on the phase-A train split. The phase-B stream
(40% drift items: SAM policy flip, finance reply-to fraud) then arrives in a shuffled order. The first 60% of
phase-B items are feedback (true labels, or 20% randomly flipped); the last 40% are held aside for scoring.
Arms: static | online unguarded | online guarded | full retrain on train + the same clean feedback (reference).
Guard = the phase-A guard split: a feedback batch is kept only if guard accuracy does not fall by more than TOL.
Fixed before running: see CONFIG. 10 shuffles; means reported. SYNTHETIC data, not real-world performance.

  python research/online_drift_l.py
"""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.learn.guard import NearDup  # noqa: E402

CONFIG = {"labels": ["allow", "deny", "review"], "init_epochs": 15, "batch": 20, "passes_per_batch": 5,
          "tol": 0.02, "adapt_frac": 0.6, "shuffles": 10, "noise": [0.0, 0.2], "alpha": 1e-5, "n_features": 2 ** 18}
DRIFT_FAMILIES = {"sam": "S_limit/flip", "fin": "F_replyto"}
VEC = HashingVectorizer(ngram_range=(1, 2), n_features=CONFIG["n_features"], alternate_sign=False, norm="l2")


def rd(p):
    return [json.loads(line) for line in open(p)]


def new_model():
    return SGDClassifier(loss="log_loss", alpha=CONFIG["alpha"], random_state=0)


def fit(model, rows, epochs, seed):
    X, y = VEC.transform([r["text"] for r in rows]), np.array([r["label"] for r in rows])
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        idx = rng.permutation(len(rows))
        model.partial_fit(X[idx], y[idx], classes=CONFIG["labels"])
    return model


def acc(model, rows):
    if not rows:
        return float("nan")
    p = model.predict(VEC.transform([r["text"] for r in rows]))
    return float(np.mean(p == np.array([r["label"] for r in rows])))


def online(base, feedback, guard, guarded, seed):
    model, nd = copy.deepcopy(base), NearDup([r["text"] for r in guard])
    buf, acc_n, rej_n = [], 0, 0

    def flush():
        nonlocal model, buf, acc_n, rej_n
        if not buf:
            return
        cand = copy.deepcopy(model)
        fit(cand, buf, CONFIG["passes_per_batch"], seed)
        buf = []
        if not guarded or acc(cand, guard) >= acc(model, guard) - CONFIG["tol"]:
            model, acc_n = cand, acc_n + 1
        else:
            rej_n += 1

    for r in feedback:
        if nd(r["text"]):
            continue
        buf.append(r)
        if len(buf) >= CONFIG["batch"]:
            flush()
    flush()
    return model, acc_n, rej_n


def run_domain(d):
    base_dir = ROOT / "research" / "data" / f"synth_{d}_v1"
    train, guard, dev = rd(base_dir / "train.jsonl"), rd(base_dir / "guard.jsonl"), rd(base_dir / "dev.jsonl")
    phase_b = [r for r in rd(base_dir / "stream.jsonl") if r["phase"] == "B"]
    init = fit(new_model(), train, CONFIG["init_epochs"], 0)
    res = {}
    for noise in CONFIG["noise"]:
        rows = {k: [] for k in ("static", "unguarded", "guarded", "retrain")}
        for s in range(CONFIG["shuffles"]):
            rng = random.Random(1000 + s)
            order = phase_b[:]
            rng.shuffle(order)
            k = int(CONFIG["adapt_frac"] * len(order))
            adapt, held = order[:k], order[k:]
            held_drift = [r for r in held if r["family"] == DRIFT_FAMILIES[d]]
            held_other = [r for r in held if r["family"] != DRIFT_FAMILIES[d]]
            fb = []
            for r in adapt:
                lab = r["label"]
                if rng.random() < noise:
                    lab = rng.choice([x for x in CONFIG["labels"] if x != lab])
                fb.append({**r, "label": lab})
            arms = {"static": (init, 0, 0), "unguarded": online(init, fb, guard, False, s),
                    "guarded": online(init, fb, guard, True, s)}
            if noise == 0.0:
                arms["retrain"] = (fit(new_model(), train + adapt, CONFIG["init_epochs"], s), 0, 0)
            for name, (m, a, rj) in arms.items():
                rows[name].append({"held_acc": acc(m, held), "held_drift_acc": acc(m, held_drift),
                                   "held_other_acc": acc(m, held_other), "guard_acc": acc(m, guard),
                                   "dev_acc": acc(m, dev), "batches_accepted": a, "batches_rejected": rj,
                                   "n_held_drift": len(held_drift)})
        res[f"noise_{noise}"] = {name: {k: round(float(np.nanmean([x[k] for x in v])), 3) for k in v[0]}
                                 for name, v in rows.items() if v}
    return res


def main():
    out = {"SYNTHETIC": True, "config": CONFIG}
    for d in ("sam", "fin"):
        out[d] = run_domain(d)
    body = json.dumps(out, indent=1)
    (ROOT / "research" / "results" / "block_l_online_drift.json").write_text(body)
    print(body)


if __name__ == "__main__":
    main()
