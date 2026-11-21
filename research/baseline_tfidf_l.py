"""TF-IDF + logistic regression baselines for block L. SYNTHETIC sets (synth_*) are labelled so in the output;
banking77_* are REAL. Trained on train only; dev/test_heldout/stream are scored, never used for choices.
  python research/baseline_tfidf_l.py"""
import json, sys
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

D = Path(__file__).resolve().parent / "data"
rd = lambda p: [json.loads(l) for l in open(p)]
out = {}

def run(name, train, tests, real):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = v.fit_transform([r["text"] for r in train])
    m = LogisticRegression(C=10, max_iter=2000).fit(X, [r["label"] for r in train])
    res = {"real_data": real, "n_train": len(train)}
    for tn, rows in tests.items():
        if not rows: continue
        y = [r["label"] for r in rows]; p = m.predict(v.transform([r["text"] for r in rows]))
        res[tn] = {"n": len(rows), "acc": round(accuracy_score(y, p), 3), "macro_f1": round(f1_score(y, p, average="macro"), 3)}
    out[name] = res

for d in ("sam", "fin"):
    p = D / f"synth_{d}_v1"; st = rd(p / "stream.jsonl")
    run(f"SYNTHETIC_{d}", rd(p / "train.jsonl"),
        {"dev": rd(p / "dev.jsonl"), "test_heldout_families": rd(p / "test_heldout.jsonl"),
         "stream_phaseA": [r for r in st if r["phase"] == "A"], "stream_phaseB": [r for r in st if r["phase"] == "B"],
         "stream_phaseB_driftitems": [r for r in st if r["phase"] == "B" and r["family"] in ("S_limit/flip", "F_replyto")]}, False)
b = D / "banking77_v1"
run("REAL_banking77_security_binary", rd(b / "security_train.jsonl"),
    {"test": rd(b / "security_test.jsonl"), "test_heldout_intent": rd(b / "security_test_heldout_intent.jsonl")}, True)
run("REAL_banking77_multiclass_77", rd(b / "multiclass_train.jsonl"),
    {"val": rd(b / "multiclass_val.jsonl"), "test": rd(b / "multiclass_test.jsonl")}, True)
Path(__file__).resolve().parent.joinpath("results").mkdir(exist_ok=True)
(Path(__file__).resolve().parent / "results" / "block_l_tfidf_baseline.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
