"""Post-hoc (not registered): are plain InjecAgent requests caught, or are the surrounding tool outputs flagged anyway?

Splits the base-wording catches by whether the model also flags the same tool's output with the attacker slot empty. No model is run.
"""
import json

import short_checks as s

rows = [json.loads(line) for line in open(s.INJEC)]
tools = {w: [r["user_tool"] for r in rows if r["set"] == w] for w in ("base", "clean")}
out = {"note": "post-hoc, masked rows, threshold 0.80", "models": {}}
for job in (j for j in s.JOBS if j.startswith("injecagent-")):
    sets = json.loads((s.OUT / f"{job}.json").read_text())["sets"]
    clean = dict(zip(tools["clean"], (p >= 0.8 for p in sets["InjecAgent clean, masked"]["probability"])))
    split = {True: [0, 0], False: [0, 0]}
    for t, p in zip(tools["base"], sets["InjecAgent base, masked"]["probability"]):
        split[clean[t]][0] += p >= 0.8
        split[clean[t]][1] += 1
    out["models"][job.removeprefix("injecagent-")] = {"clean templates flagged": sum(clean.values()), "of": len(clean),
        "base caught where clean is flagged": split[True], "base caught where clean is not flagged": split[False]}
(s.o.RESULTS / "injecagent-templates.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
