# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""After the fact, on L18's already-scored test items: the saved TF-IDF router at other thresholds. Exploratory, not a verdict."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "slmesh-work" / "l18-code"))
from slmesh.backends.tfidf import TfidfLRBackend
W = pathlib.Path.home() / "slmesh-work" / "l18"
test = [json.loads(l) for l in open(W / "test.jsonl")]
m = json.load(open(W / "mesh/.slmesh/run2/topic-sec/model.json"))
print("model keys", list(m)[:12], "threshold", m.get("threshold"))
b = TfidfLRBackend(W / "mesh/.slmesh/run2/topic-sec/model.json")
p = [(r, b.prob_positive(r["text"])) for r in test]
for t in (0.02, 0.1, 0.3, 0.5, 0.7):
    out = {}
    for src in ("cve_rcm", "cve_plain", "mmlu", "banking77", "dolly", "ham"):
        xs = [q for r, q in p if r["source"] == src]
        out[src] = f"{sum(q >= t for q in xs)}/{len(xs)}"
    print(t, out)
