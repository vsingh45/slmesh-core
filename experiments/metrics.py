"""Metrics over a list of (trace, truth) records."""
from __future__ import annotations

from collections import Counter
from statistics import mean

import numpy as np


def summarize(records: list[dict]) -> dict:
    """records: dicts with keys verdict, truth, cost, latency_ms, route, nodes (list), category."""
    n = len(records)
    if n == 0:
        return {}
    scams = [r for r in records if r["truth"] == "scam"]
    benign = [r for r in records if r["truth"] == "benign"]
    correct = sum(r["verdict"] == r["truth"] for r in records)
    missed = sum(r["verdict"] != "scam" for r in scams)
    false_alarm = sum(r["verdict"] == "scam" for r in benign)
    tp = len(scams) - missed
    prec = tp / max(1, tp + false_alarm)
    rec = tp / max(1, len(scams))
    lat = np.array([r["latency_ms"] for r in records])
    routes = Counter(r["route"] for r in records)
    return {
        "n": n,
        "accuracy": correct / n,
        "scam_recall": rec,
        "miss_rate": missed / max(1, len(scams)),          # key safety metric (FN rate)
        "false_alarm_rate": false_alarm / max(1, len(benign)),
        "f1": 2 * prec * rec / max(1e-9, prec + rec),
        "cost_per_req": mean(r["cost"] for r in records),
        "escalation_rate": mean("escalate" in r["nodes"] for r in records),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "routes": dict(routes),
    }


def mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = [r[key] for r in rows if key in r]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))
