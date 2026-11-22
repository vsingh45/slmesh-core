"""LoRA (mlx-lm, Qwen3-0.6B) on Banking77, REAL data (CC BY 4.0). Pre-registered in PLAN.md block L5.
  python research/train_banking77_lora.py security|multiclass [--seed S]
--seed (block L10) changes only mlx-lm's seed and the validation-slice shuffle; S=0 is L5 and keeps L5's paths.
security  : binary view derived by us (labels security/other); scored on security_test and test_heldout_intent.
multiclass: 77 intents, completion = the intent name with spaces; scored on the OFFICIAL test (3,079).
Trains on the train file only; official test and held-out intents are scored once. Adapter, logs and the
partial-score cache go to ~/slmesh-work/ (outside iCloud Documents); results json to research/results/.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402

DATA = ROOT / "research" / "data" / "banking77_v1"
WORK = Path.home() / "slmesh-work" / "banking77_lora"
HYPER = {"epochs": 2, "batch_size": 8, "num_layers": 8, "learning_rate": 1e-4, "seed": 0, "max_seq_length": 256,
         "val_frac": 0.05, "bare_labels": True}
SYSTEM = {
    "security": "You triage customer messages for a bank. Answer with exactly one word: security if the customer reports "
                "a payment or withdrawal they do not recognise, a compromised card, or a lost or stolen card or phone; "
                "otherwise other.",
    "multiclass": "Classify the customer's banking message into one intent. Answer with exactly the intent name.",
}


def rd(p):
    return [json.loads(line) for line in open(p)]


def name_of(intent):
    return intent.replace("_", " ")


def score_chunks(tr, d, rows, adapter, tag, sub):
    """Score in chunks of 300 items; each chunk is cached so a crash does not lose finished work."""
    cache = WORK / sub / f"scores_{tag}.jsonl"
    done = [json.loads(line) for line in open(cache)] if cache.exists() else []
    msgs = lambda t: [{"role": "system", "content": SYSTEM[d]}, {"role": "user", "content": t}]  # noqa: E731
    for i in range(sum(len(c) for c in done), len(rows), 300):
        probs = tr.score_multiclass([msgs(r["text"]) for r in rows[i:i + 300]], adapter)
        with open(cache, "a") as f:
            f.write(json.dumps(probs) + "\n")
        done.append(probs)
        print(f"{tag}: scored {min(i + 300, len(rows))}/{len(rows)}", flush=True)
    return [p for c in done for p in c]


def metrics(y, pred, probs=None, k=5):
    m = {"n": len(y), "acc": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4)}
    if probs is not None:
        top = [sorted(p, key=p.get, reverse=True)[:k] for p in probs]
        m[f"top{k}_acc"] = round(float(np.mean([a in t for a, t in zip(y, top)])), 4)
    return m


def main(d, seed=0):
    sub = d if seed == 0 else f"{d}_seed{seed}"
    hyper = {**HYPER, "seed": seed}
    WORK.joinpath(sub).mkdir(parents=True, exist_ok=True)
    if d == "security":
        train = rd(DATA / "security_train.jsonl")
        labels = ["security", "other"]
        lab = lambda r: r["label"]  # noqa: E731
        tests = {"test": rd(DATA / "security_test.jsonl"), "test_heldout_intent": rd(DATA / "security_test_heldout_intent.jsonl")}
    else:
        train = rd(DATA / "multiclass_train.jsonl")
        labels = sorted({name_of(r["label"]) for r in train})
        lab = lambda r: name_of(r["label"])  # noqa: E731
        tests = {"test_official": rd(DATA / "multiclass_test.jsonl")}
    tr = MlxLoraTrainer({"model": "mlx-community/Qwen3-0.6B-bf16", "python": "/opt/homebrew/bin/python3.11",
                         "labels": labels, **hyper})
    msgs = lambda t: [{"role": "system", "content": SYSTEM[d]}, {"role": "user", "content": t}]  # noqa: E731
    adapter_dir = WORK / sub / "adapter"
    t0 = time.time()
    if (adapter_dir / "adapters.safetensors").exists():
        adapter, train_s = adapter_dir, None
    else:
        adapter = tr.train([{"messages": msgs(r["text"]), "completion": tr.completions[lab(r)]} for r in train], WORK / sub)
        train_s = round(time.time() - t0)
    res = {"REAL_DATA": True, "view": d, "n_train": len(train), "n_labels": len(labels), "hyper": hyper, "train_seconds": train_s}
    for name, rows in tests.items():
        probs = score_chunks(tr, d, rows, adapter, name, sub)
        y = [lab(r) for r in rows]
        pred = [max(p, key=p.get) for p in probs]
        res[name] = metrics(y, pred, probs if d == "multiclass" else None)
        res[name]["pred_counts_top"] = dict(Counter(pred).most_common(5))
    body = json.dumps(res, indent=1)
    (WORK / sub / "results.json").write_text(body)
    tag = "" if seed == 0 else f"_seed{seed}"
    (ROOT / "research" / "results" / f"banking77_lora_{d}{tag}.json").write_text(body)
    print(body)


if __name__ == "__main__":
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    main(sys.argv[1], seed)
