# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""After the fact, exploratory, not a verdict: Phase 1's TF-IDF router trained on L18's own split, measured on L18's already-scored test items."""
import json, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path.home() / "slmesh-work" / "main-copy"))
from slmesh.autorun.trainers import topic_models
from slmesh.autorun.routing import MIN_THRESHOLD
from slmesh.autorun.router import FallbackRouter
W = pathlib.Path.home() / "slmesh-work" / "l18"
sp = json.loads((W / "mesh/.slmesh/split.json").read_text())
test = [json.loads(l) for l in open(W / "test.jsonl")]
topics, thr, notes = topic_models(sp["train"], sp["dev"], {"sec": "security"}, pathlib.Path(tempfile.mkdtemp()), floor=MIN_THRESHOLD)
r = FallbackRouter(topics, thr, "big")
print("threshold", thr, notes)
for src in ("cve_rcm", "cve_plain", "mmlu", "banking77", "dolly", "ham"):
    xs = [x for x in test if x["source"] == src]
    print(src, f"{sum(r.topic_hit(x['text']) == 'sec' for x in xs)}/{len(xs)} to specialist")
