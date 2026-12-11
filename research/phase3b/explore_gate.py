"""EXPLORATORY, after Phase 3: can a better "when to ask" signal than the cheap node's confidence be found?
Uses ONLY the 300 development rows per domain and their saved Phase 3 answers. No test item is read, no model is called.
Every number is cross-validated on those 300 rows (10 folds): gate and threshold are fitted on 270, applied to the other 30.
    PYTHONPATH=research/phase3 python research/phase3b/explore_gate.py"""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import common as C

FOLDS = 10
out = {"label": "REAL data and models; EXPLORATORY, development rows only"}


def features(rows, cheap, second_answers, use_second):
    labels = sorted({a["answer"] for a in cheap})
    X = []
    for r, c, s in zip(rows, cheap, second_answers):
        words = r["text"].split()
        x = [c["conf"], c["conf"] ** 2, np.log1p(len(words)), np.mean([len(w) for w in words]) if words else 0.0]
        x += [float(c["answer"] == lab) for lab in labels]  # some labels are wrong more often than others
        if use_second:
            x.append(float(str(c["answer"]).lower() == str(s["answer"]).strip().lower()))
        X.append(x)
    return np.array(X, float)


def crossval(n, fit_and_apply):
    order = np.random.default_rng(0).permutation(n)
    ask = np.zeros(n, bool)
    for k in range(FOLDS):
        test = order[k::FOLDS]
        train = np.setdiff1d(order, test)
        ask[test] = fit_and_apply(train, test)
    return ask


for d in C.DOMAINS:
    rows = C.pools(d)[1]
    names = ["cheap", "strong", "tuned"]
    a = {n: C.answers(d, n, "dev", rows) for n in names}
    ok = {n: np.array([C.right(r) for r in a[n]], float) for n in names}
    cost = {n: a[n][0]["cost"] for n in names}
    total = cost["cheap"] + cost["strong"]
    conf = np.array([r["conf"] for r in a["cheap"]])
    n = len(rows)
    out[d] = {"rows": n, "accuracy": {k: float(v.mean()) for k, v in ok.items()}}
    base = ok["cheap"] - C.WEIGHT * cost["cheap"] / total
    for second in ("strong", "tuned"):
        price = C.WEIGHT * cost[second] / total
        gain = ok[second] - ok["cheap"] - price  # what asking is worth on each row

        def score(ask, extra_cost=0.0):
            diff = np.where(ask, gain, 0.0) - extra_cost
            return {"asked": float(ask.mean()), "accuracy": float(np.where(ask, ok[second], ok["cheap"]).mean()),
                    "reward_gain_over_cheap": float(diff.mean()), "ci95": C.interval(diff)}

        def threshold(train, test):
            best = max(C.task.GRID, key=lambda t: (np.where(conf[train] < t, gain[train], 0).sum(), -t))
            return conf[test] < best

        gates = {"confidence threshold (current)": score(crossval(n, threshold))}
        X = features(rows, a["cheap"], a["tuned"], use_second=False)
        for name, make in (("learned gate, linear", lambda: Ridge(alpha=3.0)),
                           ("learned gate, forest", lambda: RandomForestRegressor(200, min_samples_leaf=15, random_state=0, n_jobs=-1))):
            gates[name] = score(crossval(n, lambda tr, te: make().fit(X[tr], gain[tr]).predict(X[te]) > 0))
        if second == "strong":  # also run the tuned 0.6B on doubtful rows and use whether it agrees
            doubtful = conf < 0.9
            X2 = features(rows, a["cheap"], a["tuned"], use_second=True)
            ask = crossval(n, lambda tr, te: (Ridge(alpha=3.0).fit(X2[tr], gain[tr]).predict(X2[te]) > 0) & doubtful[te])
            extra = np.where(doubtful, C.WEIGHT * cost["tuned"] / total, 0.0).mean()
            gates["agreement with tuned 0.6B"] = score(ask, extra)
        perfect = gain > 0
        gates["perfect gate (upper limit)"] = score(perfect)
        out[d][f"cheap then {second}"] = gates
        print(f"\n{d}: cheap ({ok['cheap'].mean():.3f}) then {second} ({ok[second].mean():.3f})")
        for name, g in gates.items():
            print(f"  {name:32} asked {g['asked']:5.1%}  accuracy {g['accuracy']:.3f}  reward gain {g['reward_gain_over_cheap']:+.4f}"
                  f"  ({g['ci95'][0]:+.4f} to {g['ci95'][1]:+.4f})")

(C.ROOT / "research/phase3b/explore_gate.json").write_text(json.dumps(out, indent=1) + "\n")
