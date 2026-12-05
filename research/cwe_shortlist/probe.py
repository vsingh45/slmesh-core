"""Development only: how often is the official CWE among the top k of a TF-IDF classifier trained on local labelled CVEs? No model server, no download."""
import json, pathlib, re, sys, glob
from collections import Counter
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy")); sys.path.insert(0, str(H / "main-copy/research"))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from slmesh.autorun.data import HeldOut
import l16_data as D
read = lambda p: [json.loads(l) for l in open(p)]
norm = lambda t: " ".join(t.lower().split())
dev = read(H / "l17/data/cve_dev.jsonl")
used = {r["id"].split(":", 1)[1] for r in dev + read(H / "l17/data/cve_test.jsonl")}
lora = read(H / "l16-data/lora_train_cves.jsonl"); fresh = read(H / "l16-data/fresh_cves.jsonl")
used |= {r["id"] for r in lora + fresh}
l18 = [r for r in read(H / "l18/mesh/.slmesh/split.json".replace("split.json", "../examples.jsonl")) if r["source"].startswith("cve")] if False else \
      [r for n in ("mesh/examples.jsonl", "test.jsonl") for r in read(H / "l18" / n) if r.get("source", "").startswith("cve")]
l18text = " \x00 ".join(norm(r["text"]) for r in l18)
bench = D.ctibench_ids(); ctitext = norm(" ".join(r["Prompt"] for n in D.TSVS for r in D.load_tsv(n)))
pool, free, in18 = {}, [], []
for f in sorted((H / "l16-data/nvd/fresh_cves").glob("*.json")):
    for r in json.load(open(f)):
        if r["id"] in used or r["id"] in bench or r["id"] in pool: continue
        d = norm(r["description"]); pool[r["id"]] = r
        if d in ctitext: continue
        (in18 if d in l18text else free).append(r)
print("NVD record keys", list(next(iter(pool.values()))), "| never used:", len(free), "| used by L18:", len(in18))
print("older files:", len(lora), list(lora[0])[:8])
train = [(r["description"], r.get("cwe") or r.get("gt")) for r in lora + fresh + in18]
held = HeldOut([r["bare"] for r in dev] + [r["description"] for r in free], [t for t, _ in train])
train = [(t, y) for t, y in train if not held(t)]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
X = vec.fit_transform([t for t, _ in train]); y = [c for _, c in train]
clf = LogisticRegression(C=10, max_iter=3000).fit(X, y)
P = clf.predict_proba(vec.transform([r["bare"] for r in dev])); order = np.argsort(-P, axis=1); cls = clf.classes_
print("train rows", len(train), "classes", len(cls), "| dev", len(dev), "| dev labels never seen in training", sum(r["gt"] not in set(cls) for r in dev))
for k in (1, 3, 5, 10, 15, 20):
    print("official ID in top", k, round(float(np.mean([dev[i]["gt"] in cls[order[i, :k]] for i in range(len(dev))])), 3))
ans = {}
for f in ("l17/answers/cisco.jsonl",):
    for r in read(H / f): ans[r["id"]] = r["raw"]
hit = [r for r in dev if r["id"] in ans]
last = lambda s: (re.findall(r"CWE-\d+", s) or [None])[-1]
if hit: print("Cisco alone on dev", round(sum(last(ans[r["id"]]) == r["gt"] for r in hit) / len(hit), 3), "of", len(hit))
else: print("no saved Cisco answers for dev")

print("--- dates")
for n, rs in (("lora_train", lora), ("fresh L16", fresh), ("L18", in18), ("never used", free), ("dev", [pool_ for pool_ in []])):
    if rs: p = sorted(r["published"][:10] for r in rs); print(n, len(rs), p[0], "to", p[-1])
older = [(r["description"], r["cwe"]) for r in lora]
older = [(t, c) for t, c in older if not held(t)]
v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2); X2 = v2.fit_transform([t for t, _ in older])
c2 = LogisticRegression(C=10, max_iter=3000).fit(X2, [c for _, c in older])
P = c2.predict_proba(v2.transform([r["bare"] for r in dev])); o = np.argsort(-P, axis=1)
print("older CVEs only:", len(older), {k: round(float(np.mean([dev[i]["gt"] in c2.classes_[o[i, :k]] for i in range(len(dev))])), 3) for k in (1, 5, 10, 15)})
