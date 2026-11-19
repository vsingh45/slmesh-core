"""Fresh evaluation sets for the LoRA-first cascade study (PLAN.md block J, step B).

  dev   : choose cascade thresholds here (never reported as a result)
  eval2 : read once, after thresholds are fixed

Rows come from the Mishra & Soni corpus (spam dropped, as in make_real_dataset.py) and must not be
in smishing_v0 (train/test) or the guard set, nor near-duplicates (Jaccard >= 0.8) of any of them
or of each other. The corpus repeats scam templates, so the scam pool is the binding limit; the
script fails loudly if it cannot fill the requested sizes.

  python research/make_eval_sets.py --dry-run     # report pool sizes only
  python research/make_eval_sets.py               # writes research/data/smishing_{dev,eval2}_v1.jsonl
  python research/make_eval_sets.py --check       # re-verify disjointness of all five sets

Scam pool after the filters is 259, so the sizes used are dev 59 scam / 141 benign and eval2
200 / 400 (--dev-scam 59 --dev-benign 141); the defaults ask for more scams than exist.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.learn.guard import NearDup, token_set  # noqa: E402

SRC = HERE / "data" / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv"
USED = ("smishing_v0_train", "smishing_v0_test", "smishing_guard_v1")


def pools(seed: int) -> dict[str, list[str]]:
    used = [json.loads(l)["text"] for f in USED for l in open(HERE / "data" / f"{f}.jsonl")]
    blocked, seen = NearDup(used), set(used)
    raw: dict[str, list[str]] = {"scam": [], "benign": []}
    with open(SRC, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            lab, text = r["LABEL"].strip().lower(), r["TEXT"].strip()
            if lab == "spam" or text in seen:
                continue
            seen.add(text)
            raw["scam" if lab == "smishing" else "benign"].append(text)
    rng, out = random.Random(seed), {}
    for lab, texts in raw.items():
        rng.shuffle(texts)
        keep, picked = [], NearDup([])
        for t in texts:  # greedy: also drop near-duplicates of rows already kept in this pool
            if blocked(t) or picked(t):
                continue
            picked.sets.append(token_set(t))
            keep.append(t)
        out[lab] = keep
    return out


def check() -> int:
    """Exact and near-duplicate (Jaccard >= 0.8) overlap between every pair of sets, and inside dev/eval2."""
    names = list(USED) + ["smishing_dev_v1", "smishing_eval2_v1"]
    sets = {n: [json.loads(l)["text"] for l in open(HERE / "data" / f"{n}.jsonl")] for n in names}
    bad = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            exact, nd = len(set(sets[a]) & set(sets[b])), NearDup(sets[b])
            near = sum(nd(t) for t in sets[a])
            note = "  (known: train/test near-duplicates, see block F)" if (a, b) == (USED[0], USED[1]) else ""
            print(f"{a} vs {b}: exact {exact}, near {near}{note}")
            bad += (exact > 0 or near > 0) and not note
    for n in names[-2:]:
        nd, dup = NearDup([]), 0
        for t in sets[n]:
            dup += nd(t)
            nd.sets.append(token_set(t))
        print(f"{n} within-set near-duplicates: {dup}")
        bad += dup > 0
    print("OK: all new sets are disjoint" if not bad else f"PROBLEM: {bad} overlaps")
    return int(bad > 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dev-scam", type=int, default=70)
    ap.add_argument("--dev-benign", type=int, default=130)
    ap.add_argument("--eval-scam", type=int, default=200)
    ap.add_argument("--eval-benign", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(check())
    p = pools(a.seed)
    need = {"scam": a.dev_scam + a.eval_scam, "benign": a.dev_benign + a.eval_benign}
    print({k: f"{len(p[k])} available, {need[k]} requested" for k in p})
    if a.dry_run:
        return
    short = {k: (len(p[k]), need[k]) for k in p if len(p[k]) < need[k]}
    if short:
        raise SystemExit(f"not enough fresh rows (available, requested): {short}")
    sets = {"dev": (p["scam"][:a.dev_scam] + p["benign"][:a.dev_benign]),
            "eval2": (p["scam"][a.dev_scam:need["scam"]] + p["benign"][a.dev_benign:need["benign"]])}
    labels = {t: "scam" for t in p["scam"]} | {t: "benign" for t in p["benign"]}
    rng = random.Random(a.seed)
    for name, texts in sets.items():
        rng.shuffle(texts)
        rows = [{"id": f"{name}{i:04d}", "text": t, "label": labels[t]} for i, t in enumerate(texts)]
        path = HERE / "data" / f"smishing_{name}_v1.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        sha = hashlib.sha256(json.dumps(sorted((r["text"], r["label"]) for r in rows)).encode()).hexdigest()[:16]
        print(f"wrote {path.name}: {len(rows)} items ({sum(r['label'] == 'scam' for r in rows)} scam), sha {sha}")


if __name__ == "__main__":
    main()
