"""Banking77 (REAL data) splits for the second-domain study. License: CC BY 4.0.

Source: PolyAI Banking77 (Casanueva et al., 2020), the original CSVs from
github.com/PolyAI-LDN/task-specific-datasets (banking_data/{train,test}.csv), identical to the
Hugging Face dataset PolyAI/banking77, whose card reads "Creative Commons Attribution 4.0
International". 10,003 train and 3,080 test customer queries, 77 intents. This is real data (queries
written by crowd workers for a banking domain), unlike research/synth, which is synthetic.

Two views are written to research/data/banking77_v1/:
  multiclass_{train,val,test}.jsonl   : official test untouched; val is 15% of official train, stratified
  security_{train,guard,test,test_heldout_intent}.jsonl : a BINARY task DERIVED BY US from the intents.
        label "security" = the query is about a payment/withdrawal the customer does not recognise, a
        compromised card, or a lost/stolen card or phone; label "other" = every other intent. Which
        intents count is a judgment call (SECURITY below), not part of Banking77.
        test_heldout_intent holds out two security intents and five other intents (seeded) that never
        appear in train or guard, the analogue of the held-out families in synth.

NOTE: the current MLX trainer and the Guard are binary scam/benign. The multiclass view needs a
multi-class scorer before it can be trained; the security view can be trained as is.

  python research/make_banking77.py          # writes the files and a manifest
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.learn.guard import NearDup  # noqa: E402

RAW = HERE / "data" / "banking77" / "raw"
OUT = HERE / "data" / "banking77_v1"
SEED = 20261120
SECURITY = {
    "card_payment_not_recognised", "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised",
    "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
}
HELDOUT_SECURITY = ["cash_withdrawal_not_recognised", "lost_or_stolen_phone"]
N_HELDOUT_OTHER = 5
GUARD_SIZE = 100
GUARD_SECURITY = 40


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read(name: str) -> list[dict]:
    rows, seen = [], set()
    with open(RAW / f"{name}.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t = " ".join(r["text"].split())
            if t and (t, r["category"]) not in seen:
                seen.add((t, r["category"]))
                rows.append({"text": t, "intent": r["category"]})
    return rows


def write(path: Path, rows: list[dict], manifest: dict) -> None:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(body)
    manifest[path.name] = {"n": len(rows), "sha256": sha(body),
                           "labels": dict(collections.Counter(r["label"] for r in rows).most_common(5))}


def main() -> None:
    rng = random.Random(SEED)
    train, test = read("train"), read("test")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"source": "PolyAI Banking77, CC BY 4.0", "seed": SEED, "real_data": True,
                      "raw_sha256": {n: sha((RAW / f"{n}.csv").read_text()) for n in ("train", "test")}}

    # multiclass view: official test untouched, stratified 15% validation from official train
    by_intent = collections.defaultdict(list)
    for r in train:
        by_intent[r["intent"]].append(r)
    mtrain, mval = [], []
    for intent, rs in sorted(by_intent.items()):
        rng.shuffle(rs)
        k = max(1, round(0.15 * len(rs)))
        mval += rs[:k]
        mtrain += rs[k:]
    for name, rows in (("train", mtrain), ("val", mval), ("test", test)):
        write(OUT / f"multiclass_{name}.jsonl",
              [{"id": f"b77m-{name}-{i:05d}", "text": r["text"], "label": r["intent"]} for i, r in enumerate(rows)], manifest)

    # binary security view
    intents = sorted({r["intent"] for r in train})
    others = [i for i in intents if i not in SECURITY]
    held_other = sorted(rng.sample(others, N_HELDOUT_OTHER))
    held = set(HELDOUT_SECURITY) | set(held_other)
    lab = lambda r: "security" if r["intent"] in SECURITY else "other"  # noqa: E731
    pool = [r for r in train if r["intent"] not in held]
    heldout_rows = [r for r in train + test if r["intent"] in held]
    test_rows = [r for r in test if r["intent"] not in held]

    pool_by = {"security": [r for r in pool if lab(r) == "security"], "other": [r for r in pool if lab(r) == "other"]}
    for v in pool_by.values():
        rng.shuffle(v)
    guard = pool_by["security"][:GUARD_SECURITY] + pool_by["other"][:GUARD_SIZE - GUARD_SECURITY]
    rest = pool_by["security"][GUARD_SECURITY:] + pool_by["other"][GUARD_SIZE - GUARD_SECURITY:]
    blocked = NearDup([r["text"] for r in guard + heldout_rows + test_rows])
    train_rows = [r for r in rest if not blocked(r["text"])]
    manifest["security_dropped_near_dup_from_train"] = len(rest) - len(train_rows)
    manifest["security_intents"] = sorted(SECURITY)
    manifest["heldout_intents"] = sorted(held)
    manifest["derived_label_note"] = "security/other grouping is ours, not part of Banking77"
    rng.shuffle(train_rows)
    for name, rows in (("train", train_rows), ("guard", guard), ("test", test_rows), ("test_heldout_intent", heldout_rows)):
        write(OUT / f"security_{name}.jsonl",
              [{"id": f"b77s-{name}-{i:05d}", "text": r["text"], "label": lab(r), "intent": r["intent"]} for i, r in enumerate(rows)],
              manifest)
    (OUT / "banking77_v1_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k.endswith(".jsonl")}, indent=1))
    print("held-out intents:", sorted(held), "| near-dup drops from train:", manifest["security_dropped_near_dup_from_train"])


if __name__ == "__main__":
    main()
