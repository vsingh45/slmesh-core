"""Interference-aware guard test on the SYNTHETIC block-L sets (pre-registered in PLAN.md block L4).

Same stream, shuffles, learner, guard and TOL as research/online_drift_l.py (block L3). One change is tested:
REPLAY. Each candidate update fits the feedback batch plus an equal number of items sampled from the phase-A
train split, so the update is less able to overwrite old behaviour. Replay items come from train only (never the guard).
Arms: static | unguarded | guarded (both reproduced from L3) | unguarded+replay | guarded+replay.
  python research/guard_replay_l.py
"""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import online_drift_l as L3  # noqa: E402
from slmesh.learn.guard import NearDup  # noqa: E402

CFG = L3.CONFIG
REPLAY_RATIO = 1  # replay items per feedback item; fixed in PLAN.md before the run


def online_replay(base, feedback, guard, train, guarded, seed):
    model, nd = copy.deepcopy(base), NearDup([r["text"] for r in guard])
    rng = random.Random(seed)
    buf, acc_n, rej_n = [], 0, 0

    def flush():
        nonlocal model, buf, acc_n, rej_n
        if not buf:
            return
        cand = copy.deepcopy(model)
        batch = buf + rng.sample(train, REPLAY_RATIO * len(buf))
        L3.fit(cand, batch, CFG["passes_per_batch"], seed)
        buf = []
        if not guarded or L3.acc(cand, guard) >= L3.acc(model, guard) - CFG["tol"]:
            model, acc_n = cand, acc_n + 1
        else:
            rej_n += 1

    for r in feedback:
        if nd(r["text"]):
            continue
        buf.append(r)
        if len(buf) >= CFG["batch"]:
            flush()
    flush()
    return model, acc_n, rej_n


def run_domain(d):
    base_dir = L3.ROOT / "research" / "data" / f"synth_{d}_v1"
    train, guard, dev = L3.rd(base_dir / "train.jsonl"), L3.rd(base_dir / "guard.jsonl"), L3.rd(base_dir / "dev.jsonl")
    phase_b = [r for r in L3.rd(base_dir / "stream.jsonl") if r["phase"] == "B"]
    init = L3.fit(L3.new_model(), train, CFG["init_epochs"], 0)
    res = {}
    for noise in CFG["noise"]:
        rows = {k: [] for k in ("static", "unguarded", "guarded", "unguarded+replay", "guarded+replay")}
        for s in range(CFG["shuffles"]):
            rng = random.Random(1000 + s)  # same shuffles and noise draws as L3
            order = phase_b[:]
            rng.shuffle(order)
            k = int(CFG["adapt_frac"] * len(order))
            adapt, held = order[:k], order[k:]
            drift_f = L3.DRIFT_FAMILIES[d]
            held_drift = [r for r in held if r["family"] == drift_f]
            held_other = [r for r in held if r["family"] != drift_f]
            fb = []
            for r in adapt:
                lab = r["label"]
                if rng.random() < noise:
                    lab = rng.choice([x for x in CFG["labels"] if x != lab])
                fb.append({**r, "label": lab})
            arms = {"static": (init, 0, 0), "unguarded": L3.online(init, fb, guard, False, s),
                    "guarded": L3.online(init, fb, guard, True, s),
                    "unguarded+replay": online_replay(init, fb, guard, train, False, s),
                    "guarded+replay": online_replay(init, fb, guard, train, True, s)}
            for name, (m, a, rj) in arms.items():
                rows[name].append({"held_drift_acc": L3.acc(m, held_drift), "held_other_acc": L3.acc(m, held_other),
                                   "held_acc": L3.acc(m, held), "guard_acc": L3.acc(m, guard), "dev_acc": L3.acc(m, dev),
                                   "batches_accepted": a, "batches_rejected": rj})
        res[f"noise_{noise}"] = {n: {k: round(float(np.nanmean([x[k] for x in v])), 3) for k in v[0]} for n, v in rows.items()}
    return res


def main():
    out = {"SYNTHETIC": True, "config": {**CFG, "replay_ratio": REPLAY_RATIO}}
    for d in ("sam", "fin"):
        out[d] = run_domain(d)
    prev = json.load(open(L3.ROOT / "research" / "results" / "block_l_online_drift.json"))
    for d in ("sam", "fin"):  # sanity: the reproduced arms must equal the L3 run
        for noise, arms in out[d].items():
            for a in ("static", "unguarded", "guarded"):
                for k in ("held_drift_acc", "guard_acc", "dev_acc"):
                    assert abs(arms[a][k] - prev[d][noise][a][k]) < 1e-9, (d, noise, a, k)
    out["reproduces_L3"] = True
    body = json.dumps(out, indent=1)
    (L3.ROOT / "research" / "results" / "block_l_guard_replay.json").write_text(body)
    print(body)


if __name__ == "__main__":
    main()
