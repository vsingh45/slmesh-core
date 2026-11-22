"""Self-training stream test on the REAL Banking77 security view (pre-registered in PLAN.md block L7).

Cold start: 500 stratified messages from security_train (seed 0) train the first tfidf-lr model. The rest of
security_train arrives as a labelled stream (5 orders, label noise 0% or 20%). Every 500 new labels a candidate is
retrained from scratch on seed + all labels so far (procedure of research/train_tfidf.py: C by 5-fold CV log-loss),
exported to the tool's JSON format and run through the tool's TfidfLRBackend. The tool's Guard (default tol 0.01,
security_guard, 100 items) decides acceptance in the guarded arm. As in the tool, stream texts that near-duplicate a
guard text are not trained on. security_test is scored after every step for the curve only; no decision reads it.
Arms: static | retrain_unguarded | retrain_guarded | online_guarded (the tool's OnlineTfidf) | full_train (reference).
  python research/self_training_l7.py
"""
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.backends.tfidf import TfidfLRBackend  # noqa: E402
from slmesh.learn.guard import Guard  # noqa: E402
from slmesh.learn.tfidf_online import OnlineTfidf  # noqa: E402

DATA = HERE / "data" / "banking77_v1"
CFG = {"cold_start": 500, "every": 500, "orders": 5, "noise": [0.0, 0.2], "guard_tol": 0.01,
       "C_grid": [0.3, 1, 3, 10, 30, 100, 300, 1000]}
TO_TOOL = {"security": "scam", "other": "benign"}
VEC_KW = dict(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)


def rd(p):
    return [json.loads(line) for line in open(p)]


def train_model(texts, labels):
    """research/train_tfidf.py procedure; returns a TfidfLRBackend (the tool's numpy inference)."""
    y = np.array([1 if lab == "scam" else 0 for lab in labels])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    best = None
    for C in CFG["C_grid"]:
        pipe = make_pipeline(TfidfVectorizer(**VEC_KW), LogisticRegression(C=C, max_iter=2000))
        p = np.clip(cross_val_predict(pipe, texts, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1], 1e-12, 1 - 1e-12)
        ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        if best is None or ll < best[0]:
            best = (ll, C)
    vec = TfidfVectorizer(**VEC_KW)
    X = vec.fit_transform(texts)
    lr = LogisticRegression(C=best[1], max_iter=2000).fit(X, y)
    m = {"type": "tfidf-lr", "version": 1, "classes": ["benign", "scam"], "ngram_range": list(vec.ngram_range),
         "lowercase": True, "sublinear_tf": True, "token_pattern": vec.token_pattern,
         "vocab": {k: int(v) for k, v in vec.vocabulary_.items()}, "idf": vec.idf_.tolist(),
         "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(m, f)
    model = TfidfLRBackend(f.name)
    Path(f.name).unlink()
    return model, best[1]


def gm(model, guard):
    return guard.metrics([model.prob_positive(t) for t in guard.texts])


def f1(model, rows):
    pred = ["scam" if model.prob_positive(r["text"]) >= 0.5 else "benign" for r in rows]
    return round(float(f1_score([TO_TOOL[r["label"]] for r in rows], pred, average="macro")), 4)


def main():
    train = rd(DATA / "security_train.jsonl")
    test, held = rd(DATA / "security_test.jsonl"), rd(DATA / "security_test_heldout_intent.jsonl")
    guard = Guard([(r["text"], TO_TOOL[r["label"]]) for r in rd(DATA / "security_guard.jsonl")], tol=CFG["guard_tol"])
    idx = list(range(len(train)))
    seed_idx, rest_idx = train_test_split(idx, train_size=CFG["cold_start"], random_state=0,
                                          stratify=[r["label"] for r in train])
    seed = [(train[i]["text"], TO_TOOL[train[i]["label"]]) for i in seed_idx]
    cold, cold_C = train_model([t for t, _ in seed], [y for _, y in seed])
    full, full_C = train_model([r["text"] for r in train], [TO_TOOL[r["label"]] for r in train])
    out = {"REAL_DATA": True, "block": "L7", "config": CFG, "cold_start_C": cold_C, "full_train_C": full_C,
           "static": {"test_f1": f1(cold, test), "heldout_f1": f1(cold, held)},
           "full_train": {"test_f1": f1(full, test), "heldout_f1": f1(full, held)}}
    print("static", out["static"], "full", out["full_train"], flush=True)
    for noise in CFG["noise"]:
        runs = []
        for order in range(CFG["orders"]):
            rng = random.Random(order)
            stream = rest_idx[:]
            rng.shuffle(stream)
            fb = []
            for i in stream:
                lab = TO_TOOL[train[i]["label"]]
                if rng.random() < noise:
                    lab = "benign" if lab == "scam" else "scam"
                fb.append((train[i]["text"], lab))
            usable = [(t, y) for t, y in fb if not guard.near(t)]
            online = OnlineTfidf(cold.copy(), guard)
            for t, y in fb:
                online.feedback(t, y)
            online.flush()
            act_u, act_g = cold, cold
            g_f1, curve, drops, acc_n, rej_n = f1(cold, test), [], [], 0, 0
            for k in range(CFG["every"], len(usable) + CFG["every"], CFG["every"]):
                seen = seed + usable[:k]
                cand, C = train_model([t for t, _ in seen], [y for _, y in seen])
                act_u = cand
                if guard.accepts(gm(act_g, guard), gm(cand, guard)):
                    new_f1 = f1(cand, test)
                    if new_f1 < g_f1 - 0.01:
                        drops.append({"step": k, "from": g_f1, "to": new_f1})
                    act_g, g_f1, acc_n = cand, new_f1, acc_n + 1
                else:
                    rej_n += 1
                curve.append({"labels": min(k, len(usable)), "C": C, "unguarded_test_f1": f1(act_u, test),
                              "guarded_test_f1": g_f1})
                print(f"noise {noise} order {order} labels {min(k, len(usable))}: {curve[-1]}", flush=True)
            runs.append({"order": order, "n_trained_on": len(usable), "skipped_near_guard": len(fb) - len(usable),
                         "retrain_unguarded": {"test_f1": f1(act_u, test), "heldout_f1": f1(act_u, held)},
                         "retrain_guarded": {"test_f1": f1(act_g, test), "heldout_f1": f1(act_g, held),
                                             "accepted": acc_n, "rejected": rej_n, "drops_over_0.01": drops},
                         "online_guarded": {"test_f1": f1(online.model, test), "heldout_f1": f1(online.model, held),
                                            "accepted": online.accepted, "rejected": online.rejected},
                         "curve": curve})
        mean = lambda arm, key: round(float(np.mean([r[arm][key] for r in runs])), 4)  # noqa: E731
        out[f"noise_{noise}"] = {"runs": runs, "mean": {a: {k: mean(a, k) for k in ("test_f1", "heldout_f1")}
                                                        for a in ("retrain_unguarded", "retrain_guarded", "online_guarded")}}
    s, c, n = out["static"]["test_f1"], out["noise_0.0"]["mean"], out["noise_0.2"]
    out["criterion_1"] = bool(c["retrain_guarded"]["test_f1"] >= s + 0.02)
    out["criterion_2"] = bool(all(not r["retrain_guarded"]["drops_over_0.01"] for r in n["runs"]))
    out["criterion_3"] = bool(n["mean"]["retrain_guarded"]["test_f1"] >= n["mean"]["retrain_unguarded"]["test_f1"])
    body = json.dumps(out, indent=1)
    (HERE / "results" / "block_l7_self_training.json").write_text(body)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("noise_")} |
                     {k: out[k]["mean"] for k in out if k.startswith("noise_")}, indent=1))


if __name__ == "__main__":
    main()
