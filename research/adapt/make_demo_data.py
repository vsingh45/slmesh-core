"""Builds the two demo files for `slmesh adapt` (400 security and 400 finance rows, question,answer) from the Phase 3 training pools.
    HF_HUB_OFFLINE=1 python research/adapt/make_demo_data.py OUT_DIR"""
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3"))
import common as C  # noqa: E402

out = Path(sys.argv[1]).expanduser()
out.mkdir(parents=True, exist_ok=True)
for domain in ("security", "finance"):
    rows = C.pools(domain)[0]
    random.Random(0).shuffle(rows)
    with open(out / f"{domain}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])
        for r in rows[:400]:
            w.writerow([r["text"][:900], r["label"]])
    print(domain, "400 rows")
