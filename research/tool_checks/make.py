# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""Build a text,domain examples file from real local data for a try-out of `slmesh auto` simple mode; keeps back unused items to send live."""
import csv, json, pathlib, random, sys
H = pathlib.Path.home() / "slmesh-work"
ROOT = H / "main-copy"
sys.path[:0] = [str(ROOT), str(ROOT / "research"), str(ROOT / "scripts")]
from train_topic_router import SECURITY_WORDS
rng = random.Random(7)
norm = lambda t: " ".join(t.lower().split())
ex = [json.loads(l) for l in open(H / "l18/mesh/examples.jsonl")]
test = [json.loads(l) for l in open(H / "l18/test.jsonl")]
used = {norm(r["text"]) for r in ex + test}
dolly = [d for d in (json.loads(x)["instruction"] for x in open(H / "route-data/dolly.jsonl")) if not SECURITY_WORDS.search(d) and norm(d) not in used]
sms = list(csv.DictReader(open(ROOT / "research/data/smishing_mishra_soni/raw/Dataset_5971.csv", encoding="latin-1")))
ham = sorted({r["TEXT"] for r in sms if r["LABEL"] == "ham" and norm(r["TEXT"]) not in used})
rng.shuffle(dolly); rng.shuffle(ham)
rows = [{"text": r["text"], "domain": r["domain"]} for r in ex] + [{"text": t, "domain": "general"} for t in dolly[:300] + ham[:300]]
rng.shuffle(rows)
(H / "phase1-real/examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
held = [{"text": t, "domain": "general", "source": s} for s, ts in (("dolly", dolly[300:303]), ("ham", ham[300:303])) for t in ts]
(H / "phase1-real/held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
from collections import Counter
print(Counter(r["domain"] for r in rows))
