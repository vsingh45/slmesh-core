"""Write the 100-item hand-check file for the SYNTHETIC SAM/finance sets (PLAN.md block L).

Two files, so the label does not anchor the reader:
  research/synth/review_100.csv      id, domain, text, your_label (blank), notes (blank)
  research/synth/review_100_key.csv  id, split, phase, family, rule, assigned_label, ambiguous, facts

Fill `your_label` with allow / deny / review from the text alone, then compare with the key. The
rules the labels come from are in research/synth/facts.py (label_sam, label_fin); the policy changes of
phase B are in its module docstring. 50 items per domain, stratified over label and family, with
phase-B and held-out-family items over-represented on purpose.

  python research/synth/review.py        # needs a finished `build.py write`
"""
from __future__ import annotations

import collections
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SEED = 20261121


def load(domain_dir: str) -> list[dict]:
    rows = []
    for sp in ("train", "dev", "guard", "test_heldout", "stream"):
        rows += [json.loads(l) for l in open(DATA / domain_dir / f"{sp}.jsonl")]
    return rows


def pick(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Round-robin over (label, family) buckets so every family is represented before any repeats."""
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[(r["label"], r["family"], r["phase"])].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    rng.shuffle(keys)
    out = []
    while len(out) < n and any(buckets.values()):
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop())
    return out


def main() -> None:
    rng = random.Random(SEED)
    chosen = []
    for d in ("synth_sam_v1", "synth_fin_v1"):
        chosen += pick(load(d), 50, rng)
    rng.shuffle(chosen)
    with open(HERE / "review_100.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "domain", "text", "your_label", "notes"])
        for r in chosen:
            w.writerow([r["id"], r["domain"], r["text"], "", ""])
    with open(HERE / "review_100_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "phase", "family", "rule", "assigned_label", "ambiguous", "facts"])
        for r in chosen:
            w.writerow([r["id"], r["split"], r["phase"], r["family"], r["rule"], r["label"], r["ambiguous"],
                        json.dumps(r["facts"], ensure_ascii=False)])
    print(collections.Counter((r["domain"], r["label"]) for r in chosen))


if __name__ == "__main__":
    main()
