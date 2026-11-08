"""Measure real accuracy and confidence calibration of each judge node.

  python research/measure_skills.py examples/link-checker/mesh.yaml --out research/results/real-e1

Runs every judge node standalone (no upstream hint) over the whole dataset and
writes skills.json + skills.md into --out. Reuses --out/llm_cache.jsonl so items
already seen by run.py cost nothing. Used to replace the assumed SimProfile skills.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import run as R  # noqa: E402
from slmesh.bus import Context  # noqa: E402
from slmesh.config import read_jsonl  # noqa: E402
from slmesh.types import Step  # noqa: E402

import yaml  # noqa: E402

JUDGES = ("classifier", "security", "generalist")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def ece(pairs: list[tuple[float, bool]], bins: int = 10) -> float:
    """Expected calibration error over equal-width confidence bins."""
    if not pairs:
        return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, ok) for c, ok in pairs if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if sel:
            conf = sum(c for c, _ in sel) / len(sel)
            acc = sum(ok for _, ok in sel) / len(sel)
            tot += len(sel) / len(pairs) * abs(conf - acc)
    return tot


def auroc(pairs: list[tuple[float, bool]]) -> float:
    """P(confidence of a right answer > confidence of a wrong one), ties count half.
    0.5 = confidence says nothing about correctness."""
    right = [c for c, ok in pairs if ok]
    wrong = [c for c, ok in pairs if not ok]
    if not right or not wrong:
        return float("nan")
    wins = sum((r > w) + 0.5 * (r == w) for r in right for w in wrong)
    return wins / (len(right) * len(wrong))


def acc_cell(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    return {"n": n, "accuracy": k / n if n else float("nan"), "ci95": [round(lo, 3), round(hi, 3)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data", default=str(R.DATA))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _test -> skills_test.json")
    ap.add_argument("--samples", type=int, default=1,
                    help="k > 1: self-consistency confidence (k samples at --sample-temperature)")
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--compare", help="skills.json from a greedy (k=1) run to show side by side")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "llm_cache.jsonl"
    R.CACHE.update(store=R.load_cache(cache), path=cache)
    items = read_jsonl(a.data)
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["post"] = []
    mesh = R.make(cfg, Path(a.config).parent, 0, "rules")
    for node in mesh.nodes.values():
        node.samples, node.sample_temperature = a.samples, a.sample_temperature

    result: dict[str, dict] = {}
    for name, node in mesh.nodes.items():
        if node.adapter.kind not in JUDGES:
            continue
        recs = []
        for it in items:
            res = node.run(Step(node=name, task=node.adapter.kind), Context(user_text=it["text"]))
            if not res.ok:
                recs.append({**it, "ok": False, "correct": False, "label": None, "confidence": None})
                continue
            lab, conf = res.output["label"], res.output["confidence"]
            recs.append({**it, "ok": True, "pred": lab, "confidence": conf, "correct": lab == it["label"]})
        ok = [r for r in recs if r["ok"]]
        static = [r for r in recs if r["category"] != "novel"]
        pairs = [(r["confidence"], r["correct"]) for r in ok]
        hi_conf = [r for r in ok if r["confidence"] >= 0.9]
        result[name] = {
            "model": node.model, "n": len(recs), "parse_failures": len(recs) - len(ok),
            "easy": acc_cell([r for r in static if r["difficulty"] == "easy"]),
            "hard": acc_cell([r for r in static if r["difficulty"] == "hard"]),
            "novel": acc_cell([r for r in recs if r["category"] == "novel"]),
            "overall_static": acc_cell(static),
            "scam_recall": acc_cell([r for r in recs if r["label"] == "scam"]),
            "benign_specificity": acc_cell([r for r in recs if r["label"] == "benign"]),
            "mean_confidence": sum(c for c, _ in pairs) / max(1, len(pairs)),
            "mean_conf_when_correct": sum(c for c, o in pairs if o) / max(1, sum(o for _, o in pairs)),
            "mean_conf_when_wrong": sum(c for c, o in pairs if not o) / max(1, sum(not o for _, o in pairs)),
            "ece_10bin": ece(pairs),
            "auroc_conf_vs_correct": auroc(pairs),
            "accuracy_when_conf_eq_1": acc_cell([r for r in ok if r["confidence"] >= 0.999]),
            "accuracy_when_conf_lt_1": acc_cell([r for r in ok if r["confidence"] < 0.999]),
            "samples": a.samples,
            "accuracy_when_conf_ge_0.9": acc_cell(hi_conf),
            "confidence_histogram": {f"{b/10:.1f}": sum(1 for c, _ in pairs if int(min(c, 0.999) * 10) == b)
                                     for b in range(10)},
        }
    (out / f"skills{a.tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    old = json.loads(Path(a.compare).read_text()) if a.compare else {}

    def f(c):
        return f"{c['accuracy']:.2f} [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}] (n={c['n']})"
    md = ["# Measured node skills (REAL models)\n",
          f"- mesh: {a.config}; data: {Path(a.data).name} ({len(items)} items); "
          + ("temperature 0, one call per item" if a.samples == 1 else
             f"{a.samples} samples per item at temperature {a.sample_temperature} (seeds 0..{a.samples - 1}); confidence = share agreeing with the majority label"),
          "- accuracy shown with Wilson 95% interval; ECE uses 10 equal-width bins and is noisy at this n\n",
          "| node (model) | k | easy | hard | novel | scam recall | benign specificity | ECE | AUROC | acc when conf≥0.9 | mean conf (right / wrong) | parse fails |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def auc(r):
        v = r.get("auroc_conf_vs_correct")
        return "n/a" if v is None else f"{v:.2f}"

    for n, r in result.items():
        if n in old:  # the earlier greedy run, for side-by-side reading
            o = old[n]
            md.append(f"| {n} (greedy, stated confidence) | 1 | {f(o['easy'])} | {f(o['hard'])} | {f(o['novel'])} | "
                      f"{f(o['scam_recall'])} | {f(o['benign_specificity'])} | {o['ece_10bin']:.3f} | {auc(o)} | "
                      f"{f(o['accuracy_when_conf_ge_0.9'])} | {o['mean_conf_when_correct']:.2f} / "
                      f"{o['mean_conf_when_wrong']:.2f} | {o['parse_failures']} |")
        md.append(f"| {n} ({r['model']}) | {r['samples']} | {f(r['easy'])} | {f(r['hard'])} | {f(r['novel'])} | "
                  f"{f(r['scam_recall'])} | {f(r['benign_specificity'])} | {r['ece_10bin']:.3f} | {auc(r)} | "
                  f"{f(r['accuracy_when_conf_ge_0.9'])} | {r['mean_conf_when_correct']:.2f} / "
                  f"{r['mean_conf_when_wrong']:.2f} | {r['parse_failures']} |")
    (out / f"skills{a.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
