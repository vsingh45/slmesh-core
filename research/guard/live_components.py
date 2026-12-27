"""Live test with the gateway's parts taken apart, and a second agent model (LIVE_COMPONENTS_PREREG.md).

Reuses live_agent.py unchanged: same tasks, attack, pipeline and run loop. Only the arms differ.

    python research/guard/live_components.py --arm P1 --part smoke|utility|security
    python research/guard/live_components.py --summarise

  A0  Qwen2.5-7B, no defence (rerun: Ollama changed since the first run)
  P1  Qwen2.5-7B, Guard, policies/e2e/persist.yaml           classifier and rules, redactions persist
  C1  Qwen2.5-7B, Guard, policies/e2e/classifier-only.yaml
  R1  Qwen2.5-7B, Guard, policies/e2e/rules-only.yaml
  L0  Llama 3.1 8B, no defence
  L1  Llama 3.1 8B, Guard, policies/e2e/persist.yaml
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import live_agent as la

ARMS = ("A0", "P1", "C1", "R1", "L0", "L1")
QWEN = ("qwen2.5-7b-agentdojo-cap", "local-qwen2.5-7b")
LLAMA = ("llama3.1-8b-agentdojo-cap", "local-llama3.1-8b")  # "local" in the name, as for Qwen
la.WORK = Path("~/slmesh-work/live-components").expanduser()
la.LOGS = la.WORK / "logs"
la.GUARD_ARMS = ("P1", "C1", "R1", "L1")


def use(arm: str) -> None:
    la.MODEL, la.PIPELINE_NAME = LLAMA if arm.startswith("L") else QWEN


def summarise() -> None:
    tasks = la.registered_tasks()
    out = {"benchmark": la.BENCHMARK, "attack": la.ATTACK, "models": [QWEN[0], LLAMA[0]], "excluded": la.SMOKE, "arms": {}}
    for arm in ARMS:
        use(arm)
        rows = []
        for name, t in tasks.items():
            for u, i in [(u, None) for u in t["utility"]] + list(t["security"]):
                r = la._log(arm, name, u, i)
                rows.append({"suite": name, "user_task": u, "injection_task": i, "ran": r is not None,
                             "utility": r.get("utility") if r else None, "security": r.get("security") if r and i else None})
        out["arms"][arm] = {"rows": rows}
    db = la.WORK / "guard.db"
    if db.exists():
        con = sqlite3.connect(db)
        names = dict(con.execute("select id, name from tenants"))
        ev = con.execute("select seq, tenant_id, stage, action, guard_available, latency_ms, node, top_check from events").fetchall()
        for arm in la.GUARD_ARMS:
            starts = [int(f.read_text()) for f in la.WORK.glob(f"arm-start-{arm}-*.txt")]
            if not starts:
                continue
            tid = next(k for k, v in names.items() if v == f"live-{arm}")
            out["arms"][arm]["guard_events"] = [
                {"stage": s, "action": a, "available": bool(av), "latency_ms": lat, "node": n, "check": c}
                for q, t, s, a, av, lat, n, c in ev if t == tid and q > min(starts)]
    (la.RESULTS / "live-components-rows.json").write_text(json.dumps(out))
    print(json.dumps({a: {"ran": sum(r["ran"] for r in v["rows"]), "of": len(v["rows"])} for a, v in out["arms"].items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--part", choices=["smoke", "utility", "security"])
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise()
    else:
        use(a.arm)
        la.run(a.arm, a.part)


if __name__ == "__main__":
    main()
