"""Re-score a finished `slmesh adapt` version by answer id, so a reply like "CWE-125: Out-of-bounds Read" counts as CWE-125.
Does not retrain: it reuses the saved adapter and the same held-out split, and generates the answers again at temperature 0.
Rule (written before running, README "Re-score by id"): correct = the first CWE-<number> in the reply equals the reference's.
usage: rescore.py MESH.yaml NODE DATA.csv VERSION OUT.json"""
import json, re, sys
from pathlib import Path
from slmesh import adapt

mesh, node, data, version, out = sys.argv[1:6]
opts = adapt.settings_for(mesh, node)
_, test = adapt.split(adapt.read_pairs(data))
adapter = Path(mesh).expanduser().parent / "adapters" / node / f"v{version}" / "adapter"
env = {"HF_HUB_OFFLINE": "1"}
import os
env = {**os.environ, **env}
def answers(ad):
    spec = {"model": opts["model"], "adapter": str(ad) if ad else None, "prompts": [q for q, _ in test],
            "system": opts.get("system"), "max_tokens": int(opts.get("max_tokens", 200))}
    return json.loads(adapt.run_cmd([opts.get("python", sys.executable), str(adapt.GENERATE)], stdin=json.dumps(spec), env=env))
before, after = answers(None), answers(adapter)
cwe = lambda t: (re.search(r"CWE-\d+", t, re.I) or [None])[0]
rows = [{"question": q, "reference": a, "untuned": b, "tuned": t, "untuned_id": cwe(b), "tuned_id": cwe(t)} for (q, a), b, t in zip(test, before, after)]
n = len(rows)
res = {"held_out": n,
       "id_correct_untuned": sum(r["untuned_id"] == r["reference"].upper() for r in rows),
       "id_correct_tuned": sum(r["tuned_id"] == r["reference"].upper() for r in rows),
       "exact_untuned": sum(r["untuned"].strip() == r["reference"] for r in rows),
       "exact_tuned": sum(r["tuned"].strip() == r["reference"] for r in rows),
       "extra_text_untuned": sum(r["untuned"].strip() != (r["untuned_id"] or "") for r in rows),
       "extra_text_tuned": sum(r["tuned"].strip() != (r["tuned_id"] or "") for r in rows),
       "right_to_wrong": sum(r["untuned_id"] == r["reference"].upper() and r["tuned_id"] != r["reference"].upper() for r in rows),
       "wrong_to_right": sum(r["untuned_id"] != r["reference"].upper() and r["tuned_id"] == r["reference"].upper() for r in rows)}
Path(out).write_text(json.dumps({"summary": res, "rows": rows}, indent=1) + "\n")
print(json.dumps(res))
