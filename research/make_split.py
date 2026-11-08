"""Stratified train/test split of a labelled jsonl (default: smishing_v0).

  python research/make_split.py            # 60/40, seed 0 -> smishing_v0_train.jsonl / smishing_v0_test.jsonl

Train is for fitting anything (learned routers, the TF-IDF model); test is only for scoring.
Also reports near-duplicate leakage: the share of test messages whose closest train message has
word-set Jaccard similarity >= 0.8 (templated smishing makes this non-trivial).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def words(t: str) -> set[str]:
    return set(re.findall(r"\w+", t.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE / "data" / "smishing_v0.jsonl"))
    ap.add_argument("--test-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src)]
    rng = random.Random(a.seed)
    train, test = [], []
    for lab in ("scam", "benign"):
        grp = [r for r in rows if r["label"] == lab]
        rng.shuffle(grp)
        k = round(len(grp) * a.test_frac)
        test += grp[:k]
        train += grp[k:]
    rng.shuffle(train), rng.shuffle(test)
    stem = Path(a.src).with_suffix("")
    for name, part in (("train", train), ("test", test)):
        Path(f"{stem}_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in part) + "\n")
        n_s = sum(r["label"] == "scam" for r in part)
        print(f"{name}: {len(part)} items ({n_s} scam, {len(part) - n_s} benign)")
    tw = [words(r["text"]) for r in train]
    near = 0
    for r in test:
        w = words(r["text"])
        best = max((len(w & v) / max(1, len(w | v)) for v in tw), default=0.0)
        near += best >= 0.8
    print(f"test messages with a near-duplicate (Jaccard >= 0.8) in train: {near}/{len(test)}")


if __name__ == "__main__":
    main()
