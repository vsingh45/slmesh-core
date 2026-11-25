"""Block M2 stage 0 (PLAN.md): assign Banking77's 77 intents to 6 folds, one security intent per fold. REAL data, CC BY 4.0.
  python3.11 research/make_router_folds.py
Deterministic (seeded). Uses no model outcome. Writes research/data/banking77_v1/router_folds.json: for each fold its intents,
and how many messages (train file / test file, de-duplicated as in make_banking77.py) belong to it.
"""
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_banking77 import SECURITY, read  # noqa: E402

SEED = 20261124
K = 6
OUT = HERE / "data" / "banking77_v1" / "router_folds.json"


def main():
    train, test = read("train"), read("test")
    intents = sorted({r["intent"] for r in train + test})
    assert len(intents) == 77 and SECURITY <= set(intents)
    rng = random.Random(SEED)
    sec = sorted(SECURITY)
    rng.shuffle(sec)
    other = sorted(set(intents) - SECURITY)
    rng.shuffle(other)
    sizes = [13, 13, 13, 13, 13, 12]  # sums to 77
    folds = [[s] for s in sec]  # one security intent per fold
    it = iter(other)
    for f in range(K):
        while len(folds[f]) < sizes[f]:
            folds[f].append(next(it))
    assert sum(map(len, folds)) == 77 and not list(it)
    of = {i: f for f, fold in enumerate(folds) for i in fold}
    ntr = collections.Counter(of[r["intent"]] for r in train)
    nte = collections.Counter(of[r["intent"]] for r in test)
    out = {"seed": SEED, "k": K, "folds": [
        {"fold": f, "intents": sorted(folds[f]), "security_intents": sorted(set(folds[f]) & SECURITY),
         "n_train_file": ntr[f], "n_test_file": nte[f]} for f in range(K)]}
    OUT.write_text(json.dumps(out, indent=1))
    for r in out["folds"]:
        print(r["fold"], len(r["intents"]), r["security_intents"], r["n_train_file"], r["n_test_file"],
              "total", r["n_train_file"] + r["n_test_file"])


if __name__ == "__main__":
    main()
