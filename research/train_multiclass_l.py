"""Multi-class LoRA (mlx-lm, Qwen3-0.6B) on the SYNTHETIC block-L sets, 3 labels: allow / deny / review.
Trains on train only; hyperparameters are fixed per VARIANT before the run; dev/test/stream scored once.
  python research/train_multiclass_l.py sam|fin [v1|v2]
v1: JSON completion, 3 epochs (first run).  v2: bare-label completion, 10 epochs (pre-registered in PLAN.md block L2).
Adapter and logs go to ~/slmesh-work/ (outside iCloud Documents, which evicts files); the results json
is copied to research/results/. SYNTHETIC data: scores measure learning of invented rules, not real-world performance."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402

LABELS = ["allow", "deny", "review"]
BASE_HYPER = {"batch_size": 4, "num_layers": 8, "learning_rate": 1e-4, "seed": 0, "max_seq_length": 1024}
VARIANTS = {"v1": {"epochs": 3, "bare_labels": False}, "v2": {"epochs": 10, "bare_labels": True}}
POLICY = {
    "sam": ("You triage software licence requests.", "allow = approve, deny = refuse, review = needs a human because information is missing."),
    "fin": ("You triage payment and invoice emails for accounts payable.", "allow = legitimate, deny = fraud, review = needs a human because information is missing."),
}


def system(d, variant):
    intro, legend = POLICY[d]
    if variant == "v1":
        return intro + " Answer with JSON {\"label\": \"allow\"|\"deny\"|\"review\", \"confidence\": number}. " + legend
    return intro + " Answer with exactly one word: allow, deny or review. " + legend


def rd(p):
    return [json.loads(line) for line in open(p)]


def macro_f1(y, p):
    fs = []
    for lab in LABELS:
        tp = sum(a == lab and b == lab for a, b in zip(y, p))
        fp = sum(a != lab and b == lab for a, b in zip(y, p))
        fn = sum(a == lab and b != lab for a, b in zip(y, p))
        fs.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(fs) / len(fs)


def main(d, variant="v1"):
    base = ROOT / "research" / "data" / f"synth_{d}_v1"
    out = Path.home() / "slmesh-work" / "block_l_lora" / f"{d}_{variant}"
    out.mkdir(parents=True, exist_ok=True)
    hyper = {**BASE_HYPER, **VARIANTS[variant]}
    tr = MlxLoraTrainer({"model": "mlx-community/Qwen3-0.6B-bf16", "python": "/opt/homebrew/bin/python3.11",
                         "labels": LABELS, **hyper})
    msgs = lambda text: [{"role": "system", "content": system(d, variant)}, {"role": "user", "content": text}]  # noqa: E731
    train = rd(base / "train.jsonl")
    ex = [{"messages": msgs(r["text"]), "completion": tr.completions[r["label"]]} for r in train]
    t0 = time.time()
    adapter = tr.train(ex, out)
    train_s = time.time() - t0
    st = rd(base / "stream.jsonl")
    sets = {"dev": rd(base / "dev.jsonl"), "test_heldout_families": rd(base / "test_heldout.jsonl"),
            "stream_phaseA": [r for r in st if r["phase"] == "A"], "stream_phaseB": [r for r in st if r["phase"] == "B"],
            "stream_phaseB_driftitems": [r for r in st if r["phase"] == "B" and r["family"] in ("S_limit/flip", "F_replyto")]}
    res = {"SYNTHETIC": True, "domain": d, "variant": variant, "n_train": len(train), "hyper": hyper,
           "train_seconds": round(train_s)}
    train_major = Counter(r["label"] for r in train).most_common(1)[0][0]
    for name, rows in sets.items():
        y = [r["label"] for r in rows]
        res[name] = {"n": len(rows), "majority_class_acc": round(sum(a == train_major for a in y) / len(y), 3)}
        for tag, ad in (("base_untuned", None), ("lora", adapter)):
            probs = tr.score_multiclass([msgs(r["text"]) for r in rows], ad)
            pred = [max(p, key=p.get) for p in probs]
            res[name][tag] = {"acc": round(sum(a == b for a, b in zip(y, pred)) / len(y), 3),
                              "macro_f1": round(macro_f1(y, pred), 3), "pred_counts": dict(Counter(pred))}
    body = json.dumps(res, indent=1)
    (out / "results.json").write_text(body)
    suffix = "" if variant == "v1" else f"_{variant}"
    (ROOT / "research" / "results" / f"block_l_lora_{d}{suffix}.json").write_text(body)
    print(body)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "v1")
