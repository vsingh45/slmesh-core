"""LoRA-first cascade study (PLAN.md block J, step C). Protocol fixed before any run.

  --stage dev    run every arm and the threshold sweeps on smishing_dev_v1, then apply the threshold
                 rule and write dev_choice.json
  --stage eval2  read dev_choice.json, run the final arms on smishing_eval2_v1 ONCE (refuses to run
                 again if eval2_records.json exists)

Threshold rule (fixed in advance): in each sweep family (LoRA-first cascade over small_conf, LoRA-first
gated route over esc_below), take the setting with the lowest dev cost whose dev miss rate is no higher
than that family's always-escalate setting (threshold 1.01); ties go to the higher threshold.
Models run at temperature 0 and every call is cached on disk, so a restart resumes where it stopped.

  python research/cascade_study.py --stage dev   --out research/results/real-sms-v1/cascade
  python research/cascade_study.py --stage eval2 --out research/results/real-sms-v1/cascade
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402
from measure_skills import wilson  # noqa: E402
from slmesh.config import read_jsonl  # noqa: E402

LORA, LR = HERE / "mesh.sms.lora.yaml", HERE / "mesh.sms.lr.yaml"
SMALL_SWEEP = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]
ESC_SWEEP = [0.0, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]
GATED = "fixed:small>sec?esc"


def fixed_arms() -> list[tuple]:
    return [("B-lora", LORA, "fixed:small", None), ("B-lr", LR, "fixed:small", None),
            ("B-sec", LORA, "fixed:sec", None),
            ("LR-first cascade @0.85", LR, "rules", {"small_conf": 0.85, "sec_conf": 0.75})]


def sweep_arms() -> list[tuple]:
    return ([(f"LoRA-first cascade @{s}", LORA, "rules", {"small_conf": s, "sec_conf": 0.75}) for s in SMALL_SWEEP] +
            [(f"LoRA-first gated @{e}", LORA, GATED, {"esc_below": e, "small_conf": 0.85, "sec_conf": 0.75})
             for e in ESC_SWEEP])


def load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    cfg["post"] = []  # judging only
    return cfg


def run_arm(name, mesh_path, planner, cascade, items) -> dict:
    mesh = R.make(load_cfg(mesh_path), mesh_path.parent, 0, planner, cascade)
    recs = R.run_stream(mesh, items, seed=0)
    for r, it in zip(recs, items):
        r["id"] = it["id"]
    return {"arm": name, "planner": planner, "cascade": cascade, "records": recs}


def metrics(recs: list[dict]) -> dict:
    n = len(recs)
    scams = [r for r in recs if r["truth"] == "scam"]
    ben = [r for r in recs if r["truth"] != "scam"]
    miss = sum(r["verdict"] != "scam" for r in scams)
    fa = sum(r["verdict"] == "scam" for r in ben)
    err = miss + fa
    lat = sorted(r["latency_ms"] for r in recs)
    return {"n": n, "n_scam": len(scams), "misses": miss, "false_alarms": fa, "errors": err,
            "accuracy": 1 - err / n, "miss_rate": miss / len(scams), "miss_ci95": [round(v, 3) for v in wilson(miss, len(scams))],
            "false_alarm_rate": fa / len(ben), "fa_ci95": [round(v, 3) for v in wilson(fa, len(ben))],
            "cost_per_req": sum(r["cost"] for r in recs) / n,
            "security_rate": sum("security" in r["nodes"] for r in recs) / n,
            "escalation_rate": sum("escalate" in r["nodes"] for r in recs) / n,
            "p95_ms": lat[int(0.95 * (n - 1))]}


def choose(dev: dict[str, dict]) -> dict:
    """The fixed threshold rule, applied per sweep family."""
    out = {}
    for fam, prefix, sweep in (("cascade", "LoRA-first cascade @", SMALL_SWEEP), ("gated", "LoRA-first gated @", ESC_SWEEP)):
        ref = dev[f"{prefix}{max(sweep)}"]["miss_rate"]
        ok = [(dev[f"{prefix}{t}"]["cost_per_req"], -t, t) for t in sweep if dev[f"{prefix}{t}"]["miss_rate"] <= ref + 1e-12]
        out[fam] = {"threshold": min(ok)[2], "reference_miss": ref, "candidates": len(ok)}
    return out


def table(rows: dict[str, dict]) -> str:
    h = ("| arm | n | accuracy | miss [95% CI] | false alarm [95% CI] | errors | cost | sec rate | esc rate | p95 ms |\n"
         "|---|---|---|---|---|---|---|---|---|---|\n")
    return h + "".join(f"| {k} | {m['n']} | {m['accuracy']:.3f} | {m['miss_rate']:.3f} {m['miss_ci95']} | "
                       f"{m['false_alarm_rate']:.3f} {m['fa_ci95']} | {m['errors']} | {m['cost_per_req']:.2f} | "
                       f"{m['security_rate']:.2f} | {m['escalation_rate']:.2f} | {m['p95_ms']:.0f} |\n"
                       for k, m in rows.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "eval2"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R.CACHE.update(store=R.load_cache(out / "llm_cache.jsonl"), path=out / "llm_cache.jsonl")
    name = "smishing_dev_v1" if a.stage == "dev" else "smishing_eval2_v1"
    items = [{**it, "category": "n/a"} for it in read_jsonl(HERE / "data" / f"{name}.jsonl")]
    t0 = time.time()
    if a.stage == "dev":
        arms = fixed_arms() + sweep_arms()
    else:
        if (out / "eval2_records.json").exists():
            raise SystemExit("eval2 was already read once; refusing to run again (results are in eval2_records.json)")
        choice = json.loads((out / "dev_choice.json").read_text())
        c, g = choice["cascade"]["threshold"], choice["gated"]["threshold"]
        arms = fixed_arms() + [(f"LoRA-first cascade @{c}", LORA, "rules", {"small_conf": c, "sec_conf": 0.75}),
                               (f"LoRA-first gated @{g}", LORA, GATED, {"esc_below": g, "small_conf": 0.85, "sec_conf": 0.75})]
    results = []
    for arm in arms:
        print(f"[{time.time() - t0:6.0f}s] {a.stage}: {arm[0]} ...", flush=True)
        results.append(run_arm(*arm, items))
        (out / f"{a.stage}_records.partial.json").write_text(json.dumps(results))
    rows = {r["arm"]: metrics(r["records"]) for r in results}
    (out / f"{a.stage}_records.json").write_text(json.dumps(results))
    (out / f"{a.stage}_metrics.json").write_text(json.dumps(rows, indent=2))
    md = [f"# Cascade study, {a.stage} ({name}, n={len(items)}, {sum(i['label'] == 'scam' for i in items)} scam)", "",
          f"runtime {time.time() - t0:.0f}s; temperature 0; cost units: LoRA/Qwen3 1, security 8, escalate 8, LR 0.05", "",
          table(rows)]
    if a.stage == "dev":
        choice = choose(rows)
        (out / "dev_choice.json").write_text(json.dumps(choice, indent=2))
        md += ["", "Threshold rule applied on dev:", "```", json.dumps(choice, indent=2), "```"]
    (out / f"{a.stage}_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
