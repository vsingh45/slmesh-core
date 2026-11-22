"""Paired-bootstrap acceptance rule test on the REAL Banking77 security view (pre-registered in PLAN.md block L9).

Setup as block L8 (research/self_training_l8.py): cold start 500, a 1,000-item trusted guard, retraining every 500 labels,
stream texts near-duplicating either guard dropped, noise 0% / 20%; 20 orders. Every arm sees the same candidates:
  unguarded | A: the tool's Guard rule on security_guard (100 items, tol 0.01) |
  R1000 (primary): rule R on the 1,000-item guard | R100: rule R on the 100-item guard.
Rule R: d = guard macro-F1(candidate) - guard macro-F1(live) at threshold 0.5; 1,000 paired bootstrap resamples of guard
items (numpy seed = label count at that step); accept if d > 0 and the 5th percentile of the resampled d is >= -0.01.
security_test is scored for reporting only.
  python research/self_training_l9.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from self_training_l7 import DATA, TO_TOOL, f1, gm, rd, train_model  # noqa: E402
from slmesh.learn.guard import Guard  # noqa: E402

CFG = {"cold_start": 500, "guard_size": 1000, "every": 500, "orders": 20, "noise": [0.0, 0.2],
       "bootstrap": 1000, "quantile": 0.05, "margin": 0.01, "primary": "R1000"}
ARMS = ("A", "R1000", "R100")


def macro_f1_rows(y, pred):
    """Macro-F1 per row; y, pred are (B, n) boolean arrays (True = scam)."""
    out = 0.0
    for pos_y, pos_p in ((y, pred), (~y, ~pred)):
        tp = (pos_y & pos_p).sum(1)
        denom = pos_y.sum(1) + pos_p.sum(1)
        out = out + np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return out / 2


def rule_r(y, live_pred, cand_pred, seed):
    d = macro_f1_rows(y[None], cand_pred[None])[0] - macro_f1_rows(y[None], live_pred[None])[0]
    idx = np.random.default_rng(seed).integers(0, len(y), (CFG["bootstrap"], len(y)))
    boot = macro_f1_rows(y[idx], cand_pred[idx]) - macro_f1_rows(y[idx], live_pred[idx])
    return bool(d > 0 and np.quantile(boot, CFG["quantile"]) >= -CFG["margin"])


def preds(model, texts):
    return np.array([model.prob_positive(t) >= 0.5 for t in texts])


def main():
    train = rd(DATA / "security_train.jsonl")
    test, held = rd(DATA / "security_test.jsonl"), rd(DATA / "security_test_heldout_intent.jsonl")
    labels = [r["label"] for r in train]
    seed_idx, rest_idx = train_test_split(list(range(len(train))), train_size=CFG["cold_start"], random_state=0,
                                          stratify=labels)
    g_idx, stream_idx = train_test_split(rest_idx, train_size=CFG["guard_size"], random_state=0,
                                         stratify=[labels[i] for i in rest_idx])
    big = [(train[i]["text"], TO_TOOL[train[i]["label"]]) for i in g_idx]
    small = [(r["text"], TO_TOOL[r["label"]]) for r in rd(DATA / "security_guard.jsonl")]
    g_small, g_big = Guard(small, tol=0.01), Guard(big, tol=0.001)
    sets = {"R1000": ([t for t, _ in big], np.array([y == "scam" for _, y in big])),
            "R100": ([t for t, _ in small], np.array([y == "scam" for _, y in small]))}
    near = lambda t: g_small.near(t) or g_big.near(t)  # noqa: E731
    seed = [(train[i]["text"], TO_TOOL[train[i]["label"]]) for i in seed_idx]
    cold, cold_C = train_model([t for t, _ in seed], [y for _, y in seed])
    s_f1 = f1(cold, test)
    out = {"REAL_DATA": True, "block": "L9", "config": CFG, "cold_start_C": cold_C, "stream_size": len(stream_idx),
           "static": {"test_f1": s_f1, "heldout_f1": f1(cold, held)}}
    print("static", out["static"], flush=True)
    for noise in CFG["noise"]:
        runs = []
        for order in range(CFG["orders"]):
            rng = random.Random(order)
            stream = stream_idx[:]
            rng.shuffle(stream)
            fb = []
            for i in stream:
                lab = TO_TOOL[train[i]["label"]]
                if rng.random() < noise:
                    lab = "benign" if lab == "scam" else "scam"
                fb.append((train[i]["text"], lab))
            usable = [(t, y) for t, y in fb if not near(t)]
            act = {a: cold for a in ARMS}
            state = {"A": gm(cold, g_small), **{a: preds(cold, sets[a][0]) for a in sets}}
            cur = {a: s_f1 for a in ARMS}
            acc = {a: 0 for a in ARMS}
            drops = {a: [] for a in ARMS}
            unguarded, curve = cold, []
            for k in range(CFG["every"], len(usable) + CFG["every"], CFG["every"]):
                step = min(k, len(usable))
                seen = seed + usable[:k]
                cand, C = train_model([t for t, _ in seen], [y for _, y in seen])
                unguarded, c_f1 = cand, f1(cand, test)
                new = {"A": gm(cand, g_small), **{a: preds(cand, sets[a][0]) for a in sets}}
                ok = {"A": g_small.accepts(state["A"], new["A"]),
                      **{a: rule_r(sets[a][1], state[a], new[a], step) for a in sets}}
                for a in ARMS:
                    if ok[a]:
                        if c_f1 < cur[a] - 0.01:
                            drops[a].append({"step": step, "from": cur[a], "to": c_f1})
                        act[a], state[a], cur[a], acc[a] = cand, new[a], c_f1, acc[a] + 1
                curve.append({"labels": step, "C": C, "candidate_test_f1": c_f1, **dict(cur)})
                print(f"noise {noise} order {order}: {curve[-1]}", flush=True)
            runs.append({"order": order, "n_trained_on": len(usable), "skipped_near_guard": len(fb) - len(usable),
                         "unguarded": {"test_f1": f1(unguarded, test), "heldout_f1": f1(unguarded, held)},
                         **{a: {"test_f1": cur[a], "heldout_f1": f1(act[a], held), "accepted": acc[a],
                                "rejected": len(curve) - acc[a], "drops_over_0.01": drops[a]} for a in ARMS},
                         "curve": curve})

        def summary(rs):
            mean = lambda arm, key: round(float(np.mean([r[arm][key] for r in rs])), 4)  # noqa: E731
            return {"mean": {a: {k: mean(a, k) for k in ("test_f1", "heldout_f1")} for a in ("unguarded", *ARMS)},
                    "orders_with_a_drop": {a: sum(bool(r[a]["drops_over_0.01"]) for r in rs) for a in ARMS}}
        out[f"noise_{noise}"] = {"runs": runs, **summary(runs),
                                 "orders_0_9": summary(runs[:10]), "orders_10_19": summary(runs[10:])}
    p, c, n = CFG["primary"], out["noise_0.0"]["mean"], out["noise_0.2"]
    out["criterion_1"] = bool(n["orders_with_a_drop"][p] == 0)
    out["criterion_2"] = bool(c[p]["test_f1"] >= c["unguarded"]["test_f1"] - 0.02)
    out["criterion_3"] = bool(n["mean"][p]["test_f1"] >= n["mean"]["unguarded"]["test_f1"])
    (HERE / "results" / "block_l9_paired_rule.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("noise_")} |
                     {k: {kk: out[k][kk] for kk in ("mean", "orders_with_a_drop")}
                      for k in out if k.startswith("noise_")}, indent=1))


if __name__ == "__main__":
    main()
