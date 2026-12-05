# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""How much of other security text (not in the examples) the deployed router takes. Exploratory."""
import json, pathlib, sys, glob
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy"))
from slmesh.autorun.router import FallbackRouter
reg = json.loads(pathlib.Path(".slmesh/registry.json").read_text())
spec = next(v for v in reg["versions"] if v["v"] == 1)["state"]["routers"]["fallback"]
r = FallbackRouter(spec["topics"], spec["thresholds"], spec["default"])
print("threshold", spec["thresholds"])
cm = json.load(open(H / "route-data/cm/CyberMetric-2000-v1.json"))["questions"]
q = [x["question"] for x in cm]
mcq = [x["question"] + "\n" + "\n".join(f"{k}) {x['answers'][k]}" for k in "ABCD") for x in cm]
for name, xs in (("CyberMetric question only", q), ("CyberMetric with options", mcq)):
    print(name, f"{sum(r.topic_hit(t) == 'security' for t in xs)}/{len(xs)}")
