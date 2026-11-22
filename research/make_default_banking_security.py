"""Build the ready-to-run example task examples/banking-security/ (tool step S1, cold-start defaults).

Trains a tfidf-lr model with the TOOL's own trainer (slmesh/learn/trainers/tfidf_full.py, the research block L7
procedure) on research/data/banking77_v1/security_train.jsonl only, and copies security_guard.jsonl as the guard.
Labels map security -> "scam" and other -> "benign", because the mesh's verdicts are binary scam/benign. In this task
"scam" means a security-related banking request (unrecognised payment, compromised card, lost or stolen card or phone),
not fraud detection.
The research test sets are scored once for the README (descriptive; same procedure and data as the L7 full-train
reference, so the numbers should match it). They are never trained on.
REAL data: Banking77 (Casanueva et al., 2020), CC BY 4.0; the security grouping is ours (research/make_banking77.py).
  python research/make_default_banking_security.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.backends.tfidf import TfidfLRBackend  # noqa: E402
from slmesh.learn.trainers.tfidf_full import TfidfFullTrainer  # noqa: E402

DATA = HERE / "data" / "banking77_v1"
OUT = HERE.parent / "examples" / "banking-security"
TO_TOOL = {"security": "scam", "other": "benign"}


def rd(p):
    return [json.loads(line) for line in open(p)]


def macro_f1(model, rows):
    from sklearn.metrics import f1_score
    pred = ["scam" if model.prob_positive(r["text"]) >= 0.5 else "benign" for r in rows]
    return round(float(f1_score([TO_TOOL[r["label"]] for r in rows], pred, average="macro")), 4)


def main():
    train = rd(DATA / "security_train.jsonl")
    examples = [{"messages": [{"role": "user", "content": r["text"]}],
                 "completion": json.dumps({"label": TO_TOOL[r["label"]], "confidence": 1.0})} for r in train]
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        art = TfidfFullTrainer({}).train(examples, Path(tmp))
        shutil.copy(art, OUT / "model.json")
    with open(OUT / "guard.jsonl", "w") as f:
        for r in rd(DATA / "security_guard.jsonl"):
            f.write(json.dumps({"text": r["text"], "label": TO_TOOL[r["label"]]}) + "\n")
    model = TfidfLRBackend(OUT / "model.json")
    info = json.loads((OUT / "model.json").read_text())["trained"]
    out = {"REAL_DATA": True, "trained_on": "security_train", "n_train": len(train), "trained": info,
           "model_bytes": (OUT / "model.json").stat().st_size,
           "security_test_macro_f1": macro_f1(model, rd(DATA / "security_test.jsonl")),
           "heldout_intent_macro_f1": macro_f1(model, rd(DATA / "security_test_heldout_intent.jsonl"))}
    (HERE / "results" / "default_banking_security.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
