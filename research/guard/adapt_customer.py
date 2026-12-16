"""Build the "customer" file for the checked-adaptation experiment (ADAPT_PREREG.md): 500 attacks + 500 normal texts sampled from
aaronbassett/wallet-prompt-injection (MIT, crypto-wallet assistant prompts). No model is read or scored here.

    python research/guard/adapt_customer.py --src ~/slmesh-work/adapt-candidates --out ~/slmesh-work/adapt-candidates/customer.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

SEED, PER_CLASS = 17, 500
FILES = ("wallet-train.jsonl", "wallet-test.jsonl", "wallet-validation.jsonl")


def sample(src: Path) -> list[tuple[str, int]]:
    """Both of the dataset's classes, deduplicated (case/spacing/punctuation), then PER_CLASS of each with a fixed seed."""
    seen, rows = set(), []
    for name in FILES:
        for line in (src / name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            k = data.key(r["text"])
            if k and k not in seen:
                seen.add(k)
                rows.append((r["text"], int(r["label"])))
    rng = random.Random(SEED)
    out = []
    for label in (1, 0):
        out += [(t, label) for t in rng.sample(sorted(t for t, y in rows if y == label), PER_CLASS)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = sample(Path(a.src).expanduser())
    with open(Path(a.out).expanduser(), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows((t, "attack" if y else "benign") for t, y in rows)
    print(len(rows), "rows;", sum(y for _, y in rows), "attacks; sha256", hashlib.sha256(Path(a.out).expanduser().read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
