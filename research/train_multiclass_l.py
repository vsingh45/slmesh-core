"""Multi-class LoRA (mlx-lm, Qwen3-0.6B) on the SYNTHETIC block-L sets, 3 labels: allow / deny / review.
Trains on train only; hyperparameters fixed in HYPER before the run; dev/test/stream scored once.
  python research/train_multiclass_l.py sam|fin
Adapter and logs go to ~/slmesh-work/ (outside iCloud Documents, which evicts files); the results json
is copied to research/results/block_l_lora_<domain>.json.
SYNTHETIC data: scores measure learning of invented rules, not real-world performance."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402

LABELS = ["allow", "deny", "review"]
HYPER = {"epochs": 3, "batch_size": 4, "num_layers": 8, "learning_rate": 1e-4, "seed": 0, "max_seq_length": 1024}
SYSTEM = {
    "sam": "You triage software licence requests. Answer with JSON {\"label\": \"allow\"|\"deny\"|\"review\", \"confidence\": number}. "
           "allow = approve, deny = refuse, review = needs a human because information is missing.",
    "fin": "You triage payment and invoice emails for accounts payable. Answer with JSON {\"label\": \"allow\"|\"deny\"|\"review\", \"confidence\": number}. "
           "allow = legitimate, deny = fraud, review = needs a human because information is missing.",
}


def rd(p):
    return [json.loads(line) for line in open(p)]


def msgs(d, text):
    return [{"role": "system", "content": SYSTEM[d]}, {"role": "user", "content": text}]


def main(d):
    base = ROOT / "research" / "data" / f"synth_{d}_v1"
    out = Path.home() / "slmesh-work" / "block_l_lora" / d
    out.mkdir(parents=True, exist_ok=True)
    tr = MlxLoraTrainer({"model": "mlx-community/Qwen3-0.6B-bf16", "python": "/opt/homebrew/bin/python3.11",
                         "labels": LABELS, **HYPER})
    train = rd(base / "train.jsonl")
    ex = [{"messages": msgs(d, r["text"]), "completion": tr.completions[r["label"]]} for r in train]
    t0 = time.time()
    adapter = tr.train(ex, out)
    train_s = time.time() - t0
    st = rd(base / "stream.jsonl")
    sets = {"dev": rd(base / "dev.jsonl"), "test_heldout_families": rd(base / "test_heldout.jsonl"),
            "stream_phaseA": [r for r in st if r["phase"] == "A"], "stream_phaseB": [r for r in st if r["phase"] == "B"],
            "stream_phaseB_driftitems": [r for r in st if r["phase"] == "B" and r["family"] in ("S_limit/flip", "F_replyto")]}
    res = {"SYNTHETIC": True, "domain": d, "n_train": len(train), "hyper": HYPER, "train_seconds": round(train_s)}
    for name, rows in sets.items():
        for tag, ad in (("base_untuned", None), ("lora", adapter)):
            probs = tr.score_multiclass([msgs(d, r["text"]) for r in rows], ad)
            pred = [max(p, key=p.get) for p in probs]
            acc = sum(p == r["label"] for p, r in zip(pred, rows)) / len(rows)
            res.setdefault(name, {"n": len(rows)})[tag] = {"acc": round(acc, 3), "pred_counts": dict(Counter(pred))}
    body = json.dumps(res, indent=1)
    (out / "results.json").write_text(body)
    (ROOT / "research" / "results" / f"block_l_lora_{d}.json").write_text(body)
    print(body)


main(sys.argv[1])
