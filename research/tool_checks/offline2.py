# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""The retrained (rejected) router against the live one on CyberMetric questions that were not sent as feedback. Exploratory."""
import json, pathlib, sys, random
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy"))
from slmesh.autorun.router import FallbackRouter
from slmesh.backends.tfidf import TfidfLRBackend
cm = json.load(open(H / "route-data/cm/CyberMetric-2000-v1.json"))["questions"]
sent = {x["question"] for x in random.Random(3).sample(cm, 55)}
rest = [x["question"] for x in cm if x["question"] not in sent]
held = [json.loads(l)["text"] for l in open("held.jsonl")]
for run in ("run1", "run2"):
    m = f".slmesh/{run}/topic-security/model.json"
    rep = json.loads(pathlib.Path(f".slmesh/{run}/report.json").read_text())
    b = TfidfLRBackend(m)
    print(run, "accepted", rep["accepted"], "| unseen CyberMetric to security:", sum(b.prob_positive(t) >= 0.5 for t in rest), "/", len(rest),
          "| everyday held-out to security:", sum(b.prob_positive(t) >= 0.5 for t in held), "/", len(held))
