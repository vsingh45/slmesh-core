"""Prepare the data of the three domain templates (examples/{finance,security,health}). Training rows only: no test split is read.
Writes examples/<domain>/data/{examples.jsonl, cheap.json[, definitions.json]} (not committed; licences in docs/PHASE3_DATA.md).
Run from the repository root; needs scikit-learn and the raw files under ~/slmesh-work."""
import csv
import json
from pathlib import Path

from slmesh.backends.tfidf_multi import train

ROOT, WORK = Path(__file__).resolve().parents[2], Path.home() / "slmesh-work"
read = lambda p: [json.loads(line) for line in open(p)]


def finance():
    return [{"text": r["text"], "label": r["label"]} for r in read(ROOT / "research/data/banking77_v1/multiclass_train.jsonl")], None


def health():
    raw = WORK / "phase3/raw/medical"
    names = {r["condition_label"]: r["condition_name"] for r in csv.DictReader(open(raw / "medical_tc_labels.csv"))}
    return [{"text": r["medical_abstract"], "label": names[r["condition_label"]]}
            for r in csv.DictReader(open(raw / "medical_tc_train.csv"))], None


def security():
    rows = [{"text": r["description"], "label": r["cwe"]} for r in read(WORK / "l16-data/lora_train_cves.jsonl")]
    return rows, json.loads((ROOT / "slmesh/data/cwe.json").read_text())


if __name__ == "__main__":
    for name, load in (("finance", finance), ("health", health), ("security", security)):
        rows, definitions = load()
        out = ROOT / "examples" / name / "data"
        out.mkdir(parents=True, exist_ok=True)
        (out / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "cheap.json").write_text(json.dumps(train(rows)))
        if definitions:
            (out / "definitions.json").write_text(json.dumps(definitions))
        print(name, len(rows), "rows,", len({r["label"] for r in rows}), "labels")
