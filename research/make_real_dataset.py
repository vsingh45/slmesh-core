"""Convert the Mishra & Soni SMS phishing corpus into the experiment format.

  python research/make_real_dataset.py            # writes research/data/smishing_v0.jsonl

Source: research/data/smishing_mishra_soni/raw/Dataset_5971.csv (CC BY 4.0, see README there).

Label mapping (a judgment call, recorded in the output name and README):
  smishing -> scam      ham -> benign      spam -> DROPPED
"spam" is mostly promotional marketing: neither a scam nor clearly benign for a
scam-triage task, so it is excluded rather than forced into either class.
Rows are de-duplicated on text. Sampling is seeded; the default 40% scam share
matches the synthetic set's scam-heavy mix. `difficulty` is unknown for real data
and is set to "n/a" (measure_skills then reports easy/hard cells as empty).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="total messages (0 = keep everything)")
    ap.add_argument("--scam-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "data" / "smishing_v0.jsonl"))
    a = ap.parse_args()

    seen, scam, ham, dropped = set(), [], [], {"spam": 0, "dupe": 0}
    with open(SRC, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            lab, text = r["LABEL"].strip().lower(), r["TEXT"].strip()
            if lab == "spam":
                dropped["spam"] += 1
                continue
            if text in seen:
                dropped["dupe"] += 1
                continue
            seen.add(text)
            (scam if lab == "smishing" else ham).append(text)

    rng = random.Random(a.seed)
    rng.shuffle(scam), rng.shuffle(ham)
    if a.n:
        ns = min(len(scam), round(a.n * a.scam_share))
        scam, ham = scam[:ns], ham[: a.n - ns]
    items = [{"text": t, "label": "scam", "difficulty": "n/a", "category": "smishing"} for t in scam] + \
            [{"text": t, "label": "benign", "difficulty": "n/a", "category": "ham"} for t in ham]
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["id"] = f"sm{i:04d}"
    Path(a.out).write_text("\n".join(json.dumps({k: it[k] for k in ("id", "text", "label", "difficulty", "category")})
                                     for it in items) + "\n")
    print(f"wrote {a.out}: {len(items)} items ({len(scam)} scam, {len(ham)} benign); dropped {dropped}")


if __name__ == "__main__":
    main()
