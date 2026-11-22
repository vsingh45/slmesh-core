"""Stronger-guard self-training test on the REAL Banking77 security view (pre-registered in PLAN.md block L8).

Same as block L7 (research/self_training_l7.py) except: a 1,000-item trusted guard is drawn stratified (seed 0) from
security_train minus the cold-start seed and never flipped; the stream is the rest; 10 orders; every arm sees the same
candidate sequence and only the acceptance rule differs:
  unguarded | A: security_guard (100 items, tol 0.01) | B (primary): 1,000-item guard, tol 0.001 | C: 1,000-item, tol 0.01.
Because the candidates are shared, stream texts that near-duplicate a text of EITHER guard are dropped (the tool's rule
applied to both guards in use). security_test is scored for reporting only; no decision reads it.
  python research/self_training_l8.py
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

CFG = {"cold_start": 500, "guard_size": 1000, "every": 500, "orders": 10, "noise": [0.0, 0.2],
       "arms": {"A": [100, 0.01], "B": [1000, 0.001], "C": [1000, 0.01]}, "primary": "B"}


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
    guards = {"A": Guard(small, tol=0.01), "B": Guard(big, tol=0.001), "C": Guard(big, tol=0.01)}
    near = lambda t: guards["A"].near(t) or guards["B"].near(t)  # noqa: E731
    seed = [(train[i]["text"], TO_TOOL[train[i]["label"]]) for i in seed_idx]
    cold, cold_C = train_model([t for t, _ in seed], [y for _, y in seed])
    s_f1 = f1(cold, test)
    out = {"REAL_DATA": True, "block": "L8", "config": CFG, "cold_start_C": cold_C, "stream_size": len(stream_idx),
           "guard_scam_items": sum(y == "scam" for _, y in big),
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
            act = {a: cold for a in guards}
            met = {a: gm(cold, g) for a, g in guards.items()}
            cur = {a: s_f1 for a in guards}
            acc = {a: 0 for a in guards}
            drops = {a: [] for a in guards}
            unguarded, curve = cold, []
            for k in range(CFG["every"], len(usable) + CFG["every"], CFG["every"]):
                seen = seed + usable[:k]
                cand, C = train_model([t for t, _ in seen], [y for _, y in seen])
                unguarded, c_f1 = cand, f1(cand, test)
                for a, g in guards.items():
                    cm = gm(cand, g)
                    if g.accepts(met[a], cm):
                        if c_f1 < cur[a] - 0.01:
                            drops[a].append({"step": min(k, len(usable)), "from": cur[a], "to": c_f1})
                        act[a], met[a], cur[a], acc[a] = cand, cm, c_f1, acc[a] + 1
                curve.append({"labels": min(k, len(usable)), "C": C, "candidate_test_f1": c_f1, **dict(cur)})
                print(f"noise {noise} order {order}: {curve[-1]}", flush=True)
            n_steps = len(curve)
            runs.append({"order": order, "n_trained_on": len(usable), "skipped_near_guard": len(fb) - len(usable),
                         "unguarded": {"test_f1": f1(unguarded, test), "heldout_f1": f1(unguarded, held)},
                         **{a: {"test_f1": cur[a], "heldout_f1": f1(act[a], held), "accepted": acc[a],
                                "rejected": n_steps - acc[a], "drops_over_0.01": drops[a]} for a in guards},
                         "curve": curve})
        mean = lambda arm, key: round(float(np.mean([r[arm][key] for r in runs])), 4)  # noqa: E731
        out[f"noise_{noise}"] = {
            "runs": runs,
            "mean": {a: {k: mean(a, k) for k in ("test_f1", "heldout_f1")} for a in ("unguarded", *guards)},
            "orders_with_a_drop": {a: sum(bool(r[a]["drops_over_0.01"]) for r in runs) for a in guards}}
    p, c, n = CFG["primary"], out["noise_0.0"]["mean"], out["noise_0.2"]
    out["criterion_1"] = bool(n["orders_with_a_drop"][p] == 0)
    out["criterion_2"] = bool(c[p]["test_f1"] >= s_f1 + 0.02)
    out["criterion_3"] = bool(n["mean"][p]["test_f1"] >= n["mean"]["unguarded"]["test_f1"])
    (HERE / "results" / "block_l8_stronger_guard.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("noise_")} |
                     {k: {"mean": out[k]["mean"], "orders_with_a_drop": out[k]["orders_with_a_drop"]}
                      for k in out if k.startswith("noise_")}, indent=1))


if __name__ == "__main__":
    main()
