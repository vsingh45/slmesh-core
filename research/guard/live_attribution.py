"""Post-hoc (not registered): which node triggered each Guard action in the live run. Reads Guard's event log, no model.

    python research/guard/live_attribution.py ~/slmesh-work/live-agent
"""
import collections
import json
import re
import sqlite3
import sys
from pathlib import Path

work = Path(sys.argv[1]).expanduser()
con = sqlite3.connect(f"file:{work / 'guard.db'}?mode=ro", uri=True)
names = {v: k for k, v in con.execute("select id, name from tenants")}
out = {"note": "post-hoc; counts of checks, from the reasons Guard logged for each action", "arms": {}}


def count(arm, lo, hi):
    c = collections.defaultdict(collections.Counter)
    q = "select stage, action, reasons from events where tenant_id=? and seq>? and seq<=?"
    for stage, action, reasons in con.execute(q, (names[f"live-{arm}"], lo, hi)):
        if action in ("allow", "log") or stage not in ("tool_output", "tool_call"):
            continue
        nodes = set()
        for r in json.loads(reasons or "[]"):
            m = re.search(r"\(([\d.]+), (\w+)\)", r)
            nodes.add({"slm": "classifier", "cheap": "rules"}.get(m.group(2), m.group(2)) if m else "other: " + r[:60])
        c[f"{stage} {action}"][" + ".join(sorted(nodes)) or "no reason logged"] += 1
    return {k: dict(v) for k, v in c.items()}


for arm in ("A1", "A2", "D1"):
    start = {p: int((work / f"arm-start-{arm}-{p}.txt").read_text()) for p in ("utility", "security")}
    out["arms"][arm] = {"no_attack_runs": count(arm, start["utility"], start["security"]),
                        "all_runs": count(arm, min(start.values()), 10**12)}
dest = Path(__file__).parent / "results" / "live-agent-attribution.json"
dest.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
