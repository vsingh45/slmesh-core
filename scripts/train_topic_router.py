"""Train the topic router (slmesh/planner/topic.py): cybersecurity topic against everything else. Needs scikit-learn.
  python scripts/train_topic_router.py DATA_DIR OUT_DIR [--exclude routing_test_questions.jsonl]
DATA_DIR holds (all public, none committed): cm/CyberMetric-2000-v1.json (CyberMetric, question texts), dolly.jsonl
(databricks-dolly-15k, instructions), and the repo's research/data copies of the SMS phishing set (Mishra & Soni, CC BY 4.0)
and Banking77 (CC BY 4.0). Pool, fixed here before any training: cyber = 1,500 CyberMetric questions + every SMS labelled
smishing; other = 1,500 Banking77 train messages (all 77 intents, including the lost/stolen/unrecognised ones) + 1,500 Dolly
instructions without a security word + 600 ham SMS. Seed 0. A random 20% of the pool is held out and never trained on; the
model deployed is trained on the other 80% (no refit). Any text in the --exclude file is removed from the pool first.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SECURITY_WORDS = re.compile(r"\b(secur|hack|malware|phish|passw|encrypt|vulnerab|cyber|attack|firewall|virus|ransom|breach|fraud|scam)",
                            re.I)
SIZES = {"cybermetric": 1500, "banking77": 1500, "dolly": 1500, "ham": 600}


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def build_pool(data: Path, exclude: set[str], seed: int = 0) -> tuple[list[tuple[str, int, str]], dict]:
    """Returns (text, 1 = security topic, source) triples and counts. `exclude` holds normalised texts to leave out."""
    rng = random.Random(seed)
    root = ROOT / "research" / "data"
    cm = [q["question"] for q in json.load(open(data / "cm" / "CyberMetric-2000-v1.json"))["questions"]]
    sms = list(csv.DictReader(open(root / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv", encoding="latin-1")))
    smish = [r["TEXT"] for r in sms if r["LABEL"].lower() == "smishing"]
    ham = [r["TEXT"] for r in sms if r["LABEL"] == "ham"]
    b77 = [json.loads(line)["text"] for line in open(root / "banking77_v1" / "multiclass_train.jsonl")]
    dolly_all = [json.loads(line)["instruction"] for line in open(data / "dolly.jsonl")]
    dolly = [d for d in dolly_all if not SECURITY_WORDS.search(d)]
    ok = lambda t: norm(t) not in exclude  # noqa: E731
    pick = lambda xs, n: rng.sample([x for x in xs if ok(x)], n)  # noqa: E731
    pool = ([(t, 1, "cybermetric") for t in pick(cm, SIZES["cybermetric"])] + [(t, 1, "smishing") for t in smish if ok(t)]
            + [(t, 0, "banking77") for t in pick(b77, SIZES["banking77"])] + [(t, 0, "dolly") for t in pick(dolly, SIZES["dolly"])]
            + [(t, 0, "ham") for t in pick(ham, SIZES["ham"])])
    return pool, {"dolly_dropped_for_security_words": len(dolly_all) - len(dolly), "dolly_total": len(dolly_all),
                  "excluded_texts_removed": sum(norm(t) in exclude for t in cm + smish + ham + b77 + dolly_all)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--exclude", nargs="*", default=[], help="JSONL files whose texts are removed from the pool and the extra file")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--extra", default=None, help="JSONL of text/label (security|other) written for this task; 80% trained on, 20% held out")
    ap.add_argument("--extra-weight", type=int, default=5, help="each extra training message is repeated this many times")
    a = ap.parse_args()
    from slmesh.backends.tfidf import TfidfLRBackend
    from slmesh.learn.trainers.tfidf_full import TfidfFullTrainer
    exclude = {norm(json.loads(line)["text"]) for f in a.exclude for line in open(f)}
    pool, notes = build_pool(Path(a.data_dir), exclude)
    rng = random.Random(0)
    rng.shuffle(pool)
    cut = int(len(pool) * 0.8)
    train, held = pool[:cut], pool[cut:]
    if a.extra:
        xs = [json.loads(line) for line in open(a.extra)]
        xs = [x for x in xs if norm(x["text"]) not in exclude]
        random.Random(1).shuffle(xs)
        k = int(len(xs) * 0.8)
        lab = lambda x: 1 if x["label"] == "security" else 0  # noqa: E731
        train += [(x["text"], lab(x), "synthetic") for x in xs[:k] for _ in range(a.extra_weight)]
        held += [(x["text"], lab(x), "synthetic") for x in xs[k:]]
        notes["extra"] = {"file": Path(a.extra).name, "messages": len(xs), "trained_on": k, "repeated": a.extra_weight,
                          "held_out": len(xs) - k}
    ex = [{"messages": [{"role": "user", "content": t}], "completion": json.dumps({"label": "scam" if y else "benign"})} for t, y, _ in train]
    out = Path(a.out_dir)
    art = TfidfFullTrainer({"seed": 0}).train(ex, out)
    model = TfidfLRBackend(art)
    pred = [model.prob_positive(t) >= a.threshold for t, _, _ in held]
    tp = sum(p and y for p, (_, y, _) in zip(pred, held))
    fp = sum(p and not y for p, (_, y, _) in zip(pred, held))
    pos, neg = sum(y for _, y, _ in held), sum(not y for _, y, _ in held)
    by_source = {}
    for p, (_, y, s) in zip(pred, held):
        by_source.setdefault(s, [0, 0])
        by_source[s][0] += int(p == bool(y))
        by_source[s][1] += 1
    report = {"threshold": a.threshold, "pool": {s: sum(1 for _, _, x in pool if x == s) for s in sorted({x for _, _, x in pool})},
              "train": len(train), "held_out": len(held), "held_out_recall": tp / pos, "held_out_false_alarm": fp / neg,
              "held_out_accuracy_by_source": {s: round(c / n, 4) for s, (c, n) in by_source.items()}, **notes,
              "NOTE": "held out from the same sources: says nothing about hand-written incident-style messages"}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
