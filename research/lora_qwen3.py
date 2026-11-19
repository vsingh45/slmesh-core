"""Score LoRA-tuned Qwen3-0.6B on the held-out SMS test split, against base Qwen3-0.6B (same
logit-based probability) and the TF-IDF-LR baseline. The test split is read only here, after
training and the guard decision are final. Nothing is tuned on it; there is one run.

  python research/lora_qwen3.py --config research/mesh.sms.tune.yaml --out research/results/real-sms-v1/lora
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from measure_skills import auroc, ece, wilson  # noqa: E402
from slmesh.backends.tfidf import TfidfLRBackend  # noqa: E402
from slmesh.config import load_mesh  # noqa: E402
from slmesh.learn.guard import jaccard, token_set  # noqa: E402
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402


def metrics(p: list[float], rows: list[dict]) -> dict:
    y = [r["label"] == "scam" for r in rows]
    pred = [x >= 0.5 for x in p]
    n, ns = len(rows), sum(y)
    tp = sum(a and b for a, b in zip(pred, y)); tn = sum((not a) and (not b) for a, b in zip(pred, y))
    conf_ok = [(max(x, 1 - x), a == b) for x, a, b in zip(p, pred, y)]
    pos = [x for x, b in zip(p, y) if b]; neg = [x for x, b in zip(p, y) if not b]
    roc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
    ll = -sum(math.log(min(max(x, 1e-12), 1 - 1e-12)) if b else math.log(1 - min(max(x, 1e-12), 1 - 1e-12))
              for x, b in zip(p, y)) / n
    return {"n": n, "accuracy": (tp + tn) / n, "acc_ci95": [round(v, 3) for v in wilson(tp + tn, n)],
            "miss_rate": 1 - tp / ns, "scam_recall_ci95": [round(v, 3) for v in wilson(tp, ns)],
            "false_alarm_rate": 1 - tn / (n - ns), "log_loss": ll, "roc_auc_scam": roc,
            "conf_ece": ece(conf_ok), "conf_auroc": auroc(conf_ok)}


def train_texts(adapter: str) -> list[str]:
    """Message texts the LoRA was trained on, read back from the data written for the run."""
    d = Path(adapter).parent / "data"
    out = []
    for f in ("train.jsonl", "valid.jsonl"):
        for l in open(d / f):
            c = json.loads(l)["messages"][-2]["content"]
            out.append(c[c.index("Message:\n") + 9:c.index("\n\nIs this message a scam")])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--test", default=str(HERE / "data" / "smishing_v0_test.jsonl"))
    ap.add_argument("--tfidf", default=str(HERE / "models" / "tfidf_lr_sms_v1.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    spec = cfg["learn"]["tune"]
    base = Path(a.config).parent
    mesh = load_mesh(a.config)
    node = mesh.nodes[spec["node"]]
    reg = json.loads((base / spec["dir"] / "registry.json").read_text())
    if not reg["active"]:
        raise SystemExit("no accepted version: nothing to evaluate")
    ver = reg["versions"][reg["active"] - 1]
    trainer = MlxLoraTrainer({k: v for k, v in spec["trainer"].items() if k != "type"})
    rows = [json.loads(l) for l in open(a.test)]
    texts = [r["text"] for r in rows]
    lr = TfidfLRBackend(a.tfidf)
    probs = {"LoRA-Qwen3-0.6B": trainer.score_texts(node, texts, Path(ver["artifact"])),
             "base Qwen3-0.6B (logit)": trainer.score_texts(node, texts, None),
             "TF-IDF-LR": [lr.prob_positive(t) for t in texts]}
    seen = [token_set(t) for t in set(train_texts(ver["artifact"]))]
    overlap = [max(jaccard(token_set(t), s) for s in seen) for t in texts]
    low = [i for i, m in enumerate(overlap) if m < 0.5]  # no training text shares half its tokens
    out = {"adapter": ver["artifact"], "adapter_sha": ver["artifact_sha"], "train_data_sha": ver["train_data_sha"],
           "guard_sha": ver["guard_sha"], "n_train_examples": ver["n_examples"],
           "guard_before": ver["guard_before"], "guard_after": ver["guard_after"],
           "arms": {k: metrics(v, rows) for k, v in probs.items()},
           "low_overlap_subset": {"n": len(low), "rule": "max Jaccard to any training text < 0.5",
                                  "arms": {k: metrics([v[i] for i in low], [rows[i] for i in low])
                                           for k, v in probs.items()}},
           "per_item": [{"id": r["id"], "label": r["label"], "max_jaccard_to_train": round(overlap[i], 3),
                         **{k: round(v[i], 4) for k, v in probs.items()}} for i, r in enumerate(rows)]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "test_scores.json").write_text(json.dumps(out, indent=2))
    hdr = ("| arm | accuracy [95% CI] | miss | false alarm | log-loss | ROC-AUC | conf ECE | conf AUROC |\n"
           "|---|---|---|---|---|---|---|---|\n")
    def table(arms):
        return hdr + "".join(f"| {k} | {m['accuracy']:.3f} {m['acc_ci95']} | {m['miss_rate']:.3f} | "
                             f"{m['false_alarm_rate']:.3f} | {m['log_loss']:.3f} | {m['roc_auc_scam']:.3f} | "
                             f"{m['conf_ece']:.3f} | {m['conf_auroc']:.3f} |\n" for k, m in arms.items())
    md = (f"### All test messages (n={len(rows)})\n\n" + table(out["arms"]) +
          f"\n### Low-overlap subset (n={len(low)}; max Jaccard to any training text < 0.5)\n\n" +
          table(out["low_overlap_subset"]["arms"]))
    (Path(a.out) / "test_scores.json").write_text(json.dumps(out, indent=2))
    (Path(a.out) / "test_scores.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
