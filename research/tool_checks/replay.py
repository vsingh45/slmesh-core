# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""Replay of today's feedback with the guard fix. Exploratory: the same feedback that showed the problem, not a new test."""
import json, pathlib, random, sys
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy"))
from slmesh.autorun.pipeline import Deps
from slmesh.autorun.routing import retrain, render
from slmesh.backends.tfidf import TfidfLRBackend
s, rep = retrain("mesh.yaml", Deps(out=print, interactive=False))
print(render(rep))
cm = json.load(open(H / "route-data/cm/CyberMetric-2000-v1.json"))["questions"]
sent = {x["question"] for x in random.Random(3).sample(cm, 55)}
rest = [x["question"] for x in cm if x["question"] not in sent]
spec = s.registry.active()["state"]["routers"]["fallback"]
b = TfidfLRBackend(spec["topics"]["security"])
print("live version", s.registry.active()["v"], "| unseen CyberMetric to security:", sum(b.prob_positive(t) >= spec["thresholds"]["security"] for t in rest), "/", len(rest))
test = [json.loads(l) for l in open(H / "l18/test.jsonl") if json.loads(l)["source"] in ("dolly", "ham", "mmlu", "banking77")]
print("L18 non-security to security:", sum(b.prob_positive(r["text"]) >= spec["thresholds"]["security"] for r in test), "/", len(test))
