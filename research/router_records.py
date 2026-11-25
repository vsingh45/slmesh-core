"""Turn the recorded cascade-study arms (research/results/real-sms-v1/cascade/{dev,eval2}_records.json) into the outcome
table a RewardGuard needs: for each message, the verdict and cost of each route. REAL data, nothing re-run.

The recorded arms cover these routes only (checked 2026-11-24): small, sec, cascade at several thresholds and the gated
route small>sec?esc. They contain NO runs of `big` or `small>sec`, so a router trained on this table chooses among the
routes in ROUTE_ARMS, not among all five of slmesh.planner.ROUTES.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASCADE = ROOT / "results" / "real-sms-v1" / "cascade"
DATA = ROOT / "data"
SPLITS = {"dev": "smishing_dev_v1.jsonl", "eval2": "smishing_eval2_v1.jsonl"}
# route name -> the recorded arm that supplies it (thresholds are the dev-chosen ones, results/.../dev_choice.json: 0.6)
ROUTE_ARMS = {"small": "B-lora", "sec": "B-sec", "cascade": "LoRA-first cascade @0.6", "gated": "LoRA-first gated @0.6"}


def route_table(split: str, route_arms: dict[str, str] = ROUTE_ARMS) -> list[dict]:
    """Guard-format rows: {"text", "label", "routes": {route: {"verdict", "cost"}}} for every message in the split."""
    arms = {a["arm"]: a for a in json.load(open(CASCADE / f"{split}_records.json"))}
    missing = [a for a in route_arms.values() if a not in arms]
    if missing:
        raise KeyError(f"arms not recorded for split {split!r}: {missing}")
    text = {r["id"]: r for r in map(json.loads, open(DATA / SPLITS[split]))}
    by_arm = {route: {r["id"]: r for r in arms[arm]["records"]} for route, arm in route_arms.items()}
    ids = [r["id"] for r in arms[next(iter(route_arms.values()))]["records"]]
    rows = []
    for i in ids:
        truths = {by_arm[r][i]["truth"] for r in route_arms}
        if truths != {text[i]["label"]}:
            raise ValueError(f"label mismatch for {i}: records say {truths}, data says {text[i]['label']}")
        rows.append({"id": i, "text": text[i]["text"], "label": text[i]["label"],
                     "routes": {r: {"verdict": by_arm[r][i]["verdict"], "cost": by_arm[r][i]["cost"]} for r in route_arms}})
    return rows
