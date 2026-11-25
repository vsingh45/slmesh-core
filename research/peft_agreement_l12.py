"""Block L12 (PLAN.md): do mlx-lora and peft-lora agree on the smishing guard set? Pre-registered; one run.
  ~/slmesh-work/venv-peft/bin/python research/peft_agreement_l12.py
A: base model, no training: both scorers on the 100 guard texts.  B: each trainer trains once on the same examples with
the same hyperparameters, then scores the guard.  C (reference only): a second mlx-lora run with seed 1.
Needs: /opt/homebrew python 3.11 with mlx_lm, and the venv with torch, transformers, peft. REAL data (SMS Spam Collection
subset; see research/data/README). Adapters and scores cache to ~/slmesh-work/l12/ so a crash resumes (not a re-run).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.config import load_mesh  # noqa: E402
from slmesh.learn.guard import Guard  # noqa: E402
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402
from slmesh.learn.trainers.peft_lora import PeftLoraTrainer  # noqa: E402
from slmesh.learn.tune import export_sft  # noqa: E402

DATA = ROOT / "research" / "data"
WORK = Path.home() / "slmesh-work" / "l12"
BASE = "mlx-community/Qwen3-0.6B-bf16"  # the same weights for both trainers (local HF cache)
MLX_PY = "/opt/homebrew/opt/python@3.11/bin/python3.11"
HYPER = {"epochs": 3, "batch_size": 4, "num_layers": 8, "learning_rate": 1e-4, "val_frac": 0.15, "seed": 0}
CRITERIA = {"A1_base_decision_agreement_min": 0.98, "A2_base_median_abs_logit_diff_max": 0.25,
            "B1_adapter_decision_agreement_min": 0.95, "B2_accuracy_gap_max": 0.03}


def rd(p):
    return [json.loads(line) for line in open(p)]


def cached(name, fn):
    f = WORK / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    v = fn()
    f.write_text(json.dumps(v))
    return v


def logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def agree(a, b):
    return float(np.mean([(x >= 0.5) == (y >= 0.5) for x, y in zip(a, b)]))


def acc(p, y):
    return float(np.mean([(x >= 0.5) == (t == "scam") for x, t in zip(p, y)]))


def logloss(p, y):
    return float(np.mean([-math.log(min(max(x if t == "scam" else 1 - x, 1e-9), 1.0)) for x, t in zip(p, y)]))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    node = load_mesh(ROOT / "research" / "mesh.sms.tune.yaml").nodes["classify"]
    guard = Guard.from_jsonl(DATA / "smishing_guard_v1.jsonl")
    y = [lab for _, lab in guard.items]
    test_texts = [r["text"] for r in rd(DATA / "smishing_v0_test.jsonl")]
    rows = [{"text": r["text"], "label": r["label"], "source": "explicit"} for r in rd(DATA / "smishing_v0_train.jsonl")]
    examples = export_sft(node, rows, holdout=list(guard.texts) + test_texts)
    mk = {"mlx": lambda s=0: MlxLoraTrainer({"model": BASE, "python": MLX_PY, **HYPER, "seed": s}),
          "peft": lambda s=0: PeftLoraTrainer({"model": BASE, "python": sys.executable, **HYPER, "seed": s})}
    out = {"REAL_DATA": True, "n_train": len(examples), "n_guard": len(y), "hyper": HYPER, "criteria": CRITERIA}

    # A: base model, no adapter
    base = {k: cached(f"base_{k}", lambda k=k: mk[k]().score_texts(node, guard.texts, None)) for k in mk}
    d = [abs(logit(a) - logit(b)) for a, b in zip(base["mlx"], base["peft"])]
    out["A_base"] = {"decision_agreement": agree(base["mlx"], base["peft"]), "median_abs_logit_diff": float(np.median(d)),
                     "max_abs_logit_diff": float(np.max(d)), "acc_mlx": acc(base["mlx"], y), "acc_peft": acc(base["peft"], y)}

    # B: trained adapters (one run each) and C: mlx seed 1 as the noise floor
    scores = {}
    for tag, kind, seed in (("mlx", "mlx", 0), ("peft", "peft", 0), ("mlx_s1", "mlx", 1)):
        tr = mk[kind](seed)
        adapter = WORK / tag / "adapter"
        if not (adapter / tr.adapter_file).exists():
            tr.train(examples, WORK / tag)
        scores[tag] = cached(f"tuned_{tag}", lambda tr=tr, adapter=adapter: tr.score_texts(node, guard.texts, adapter))
    p = scores
    out["B_trained"] = {"decision_agreement_mlx_vs_peft": agree(p["mlx"], p["peft"]),
                        "acc": {k: acc(v, y) for k, v in p.items()}, "logloss": {k: logloss(v, y) for k, v in p.items()},
                        "disagree_idx_mlx_vs_peft": [i for i, (a, b) in enumerate(zip(p["mlx"], p["peft"]))
                                                     if (a >= 0.5) != (b >= 0.5)]}
    out["C_reference"] = {"decision_agreement_mlx_seed0_vs_seed1": agree(p["mlx"], p["mlx_s1"])}
    c = CRITERIA
    out["verdicts"] = {
        "A1": out["A_base"]["decision_agreement"] >= c["A1_base_decision_agreement_min"],
        "A2": out["A_base"]["median_abs_logit_diff"] <= c["A2_base_median_abs_logit_diff_max"],
        "B1": out["B_trained"]["decision_agreement_mlx_vs_peft"] >= c["B1_adapter_decision_agreement_min"],
        "B2": abs(out["B_trained"]["acc"]["mlx"] - out["B_trained"]["acc"]["peft"]) <= c["B2_accuracy_gap_max"]}
    (ROOT / "research" / "results" / "block_l12_peft_agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
