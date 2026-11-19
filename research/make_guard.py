"""Build the guard set for fine-tuning: 100 labelled messages from the corpus that are NOT in
smishing_v0 (train or test) and not near-duplicates (Jaccard >= 0.8) of any train/test text or of
each other. It is used only to accept or reject a tuned model, never to train or to report results.

  python research/make_guard.py        # writes research/data/smishing_guard_v1.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.learn.guard import NearDup  # noqa: E402

SRC = HERE / "data" / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scam", type=int, default=40)
    ap.add_argument("--n-benign", type=int, default=60)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default=str(HERE / "data" / "smishing_guard_v1.jsonl"))
    a = ap.parse_args()

    used = [json.loads(l)["text"] for f in ("smishing_v0_train.jsonl", "smishing_v0_test.jsonl")
            for l in open(HERE / "data" / f)]
    near_used = NearDup(used)
    pools: dict[str, list[str]] = {"scam": [], "benign": []}
    seen = set(used)
    with open(SRC, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            lab, text = r["LABEL"].strip().lower(), r["TEXT"].strip()
            if lab == "spam" or text in seen:
                continue
            seen.add(text)
            pools["scam" if lab == "smishing" else "benign"].append(text)
    rng = random.Random(a.seed)
    out, skipped = [], 0
    for lab, n in (("scam", a.n_scam), ("benign", a.n_benign)):
        rng.shuffle(pools[lab])
        picked = NearDup([])
        for t in pools[lab]:
            if len([o for o in out if o["label"] == lab]) >= n:
                break
            if near_used(t) or picked(t):
                skipped += 1
                continue
            picked.sets.append(__import__("slmesh.learn.guard", fromlist=["token_set"]).token_set(t))
            out.append({"id": f"g{len(out):03d}", "text": t, "label": lab})
    Path(a.out).write_text("\n".join(json.dumps(o) for o in out) + "\n")
    print(f"wrote {a.out}: {len(out)} items "
          f"({sum(o['label'] == 'scam' for o in out)} scam); skipped {skipped} near-duplicates")


if __name__ == "__main__":
    main()
