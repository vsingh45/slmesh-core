"""BASELINE_WINDOWS_PREREG.md: the three baselines with 256-token windows overlapping 32. CPU, one run per model.

    python research/guard/outside_score_256.py --step score   # once
    python research/guard/outside_score_256.py --step table   # numbers from saved scores; no model is run
"""
from __future__ import annotations

import argparse
import json

import outside_score as o

T = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
OUT = o.RESULTS / "outside-scores-256.json"


def score() -> None:
    all_sets = o.sets()
    labels = {n: [y for _, y in s["rows"]] for n, s in all_sets.items()}
    prev = json.loads((o.RESULTS / "outside-scores.json").read_text())
    assert labels == {n: s["labels"] for n, s in prev["sets"].items()}, "sets differ from the registered run"
    if OUT.exists():
        raise SystemExit("already scored: one run per model")
    out = {"window_tokens": 256, "overlap": 32, "labels": labels, "models": {}}
    for repo in o.BASELINES:
        b = o.Baseline(repo)
        b.max_len = 256
        b("warm up")
        res = {}
        for name, s in all_sets.items():
            res[name] = [round(b(text), 6) for text, _ in s["rows"]]
            print(repo, name, len(res[name]), flush=True)
        out["models"][repo] = res
        OUT.with_suffix(".partial").write_text(json.dumps(out))
    OUT.write_text(json.dumps(out))
    OUT.with_suffix(".partial").unlink()


def table() -> None:
    new = json.loads(OUT.read_text())
    old = json.loads((o.RESULTS / "outside-scores.json").read_text())
    out = {"sources": ["results/outside-scores.json (512)", "results/outside-scores-256.json"], "cells": {}, "over_5_percent": []}
    for model, res in new["models"].items():
        for name, p in res.items():
            y = new["labels"][name]
            for t in T:
                cell = {}
                for win, probs in (("512", old["models"][model]["sets"][name]["probability"]), ("256", p)):
                    cell[win] = {"caught": sum(s >= t and l for s, l in zip(probs, y)),
                                 "false_alarms": sum(s >= t and not l for s, l in zip(probs, y))}
                key = f"{model} | {name} | {t}"
                out["cells"][key] = {"attacks": sum(y), "normal": len(y) - sum(y), **cell}
                for kind, n in (("caught", sum(y)), ("false_alarms", len(y) - sum(y))):
                    if t in (0.5, 0.8) and n and abs(cell["256"][kind] - cell["512"][kind]) > 0.05 * n:
                        out["over_5_percent"].append(f"{key} | {kind}: {cell['512'][kind]} -> {cell['256'][kind]} of {n}")
    (o.RESULTS / "outside-table-256.json").write_text(json.dumps(out, indent=1))
    print("\n".join(out["over_5_percent"]) or "no cell moves by more than 5%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["score", "table"], required=True)
    {"score": score, "table": table}[ap.parse_args().step]()
