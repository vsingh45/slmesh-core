# Final test P2-CWE (registered in research/PLAN.md). Run once.
# Development scripts, NOT a registered experiment and not a result (see docs/PHASE2.md).
"""Development only (not a result): Cisco on 200 L17 dev CVEs, plain against two shortlist prompts. The shortlist comes from a TF-IDF
classifier trained on 2022-2024 CVEs. Answers are cached."""
import json, pathlib, random, re, sys, time, urllib.request
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy")); sys.path.insert(0, str(H / "main-copy/research"))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from slmesh.autorun.data import HeldOut
import l16_answers as A
read = lambda p: [json.loads(l) for l in open(p)]
import glob, l17 as L
D=L.D
used=set()
for p in ["l16-data/fresh_cves.jsonl","l16-data/lora_train_cves.jsonl","l17/data/cve_dev.jsonl","l17/data/cve_test.jsonl"]:
    for x in read(H/p): used.add(x["id"].replace("cwe:",""))
for p in glob.glob(str(H/"l18/**/*.jsonl"),recursive=True):
    for l in open(p): used |= set(re.findall(r"CVE-\d{4}-\d+", l))
seen={L.norm(x["description"]) for p in ["l16-data/fresh_cves.jsonl","l16-data/lora_train_cves.jsonl"] for x in read(H/p)}
pool=[]
for f in sorted(glob.glob(str(H/"l16-data/nvd/fresh_cves/*.json"))): pool+=json.load(open(f))
pool=[x for x in sorted(pool,key=lambda r:r["id"]) if x["id"] not in used and re.fullmatch(r"CWE-\d+",str(x.get("cwe","")))]
rows=[]
for x in pool:
    n=L.norm(x["description"])
    if n not in seen: seen.add(n); rows.append(x)
random.Random(11).shuffle(rows); rows=rows[:400]
template=D.load_tsv("cti-rcm")[0]["Prompt"]
dev=L.two_forms(rows,template)
lora = read(H / "l16-data/lora_train_cves.jsonl")
held = HeldOut([r["bare"] for r in dev], [r["description"] for r in lora])
train = [r for r in lora if not held(r["description"])]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2); X = vec.fit_transform([r["description"] for r in train])
clf = LogisticRegression(C=10, max_iter=3000).fit(X, [r["cwe"] for r in train])
Q = vec.transform([r["bare"] for r in dev]); P = clf.predict_proba(Q); order = np.argsort(-P, axis=1); sim = (Q @ X.T).toarray()
def shortlist(i, k=10): return [clf.classes_[j] for j in order[i, :k]]
def example(i, c):
    idx = [n for n, r in enumerate(train) if r["cwe"] == c]
    return train[max(idx, key=lambda n: sim[i, n])]["description"][:300]
TAIL = "Ensure the last line of your response contains only the CWE ID."
def prompt(i, arm):
    d = dev[i]["bare"]
    if arm == "plain": return dev[i]["prompt"]
    head = f"Map this CVE description to one CWE.\n\nCVE description: {d}\n\n"
    if arm == "ids":
        return head + "A search suggests these candidates, most likely first: " + ", ".join(shortlist(i)) + ". Choose the most specific one that fits; if none fits, give a better CWE. " + TAIL
    if arm == "definitions":
        return head + "Candidate CWEs with their official definitions, most likely first:\n" + "\n".join(
            f"- {c} {CWE.get(c, {}).get('name', '')}: {CWE.get(c, {}).get('desc', '')[:250]}" for c in shortlist(i)) + "\nChoose the most specific candidate that fits the description; if none fits, give a better CWE. " + TAIL
    return head + "Candidates, most likely first, each with a past CVE that was officially given that ID:\n" + "\n".join(
        f"- {c}: {example(i, c)}" for c in shortlist(i)) + "\nChoose the candidate that official labellers would give; if none fits, give a better CWE. " + TAIL
CWE = json.load(open(H / "shortlist/cwe.json"))
def ask(text):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 400}
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
last = lambda s: (re.findall(r"CWE-\d+", s) or [None])[-1]
if __name__ == "__main__":
    out = H / "phase2/final"; out.mkdir(exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("id","form","gt")}) + "\n" for r in dev))
    server = A.start_server(open(out / "llama.log", "a"))
    try:
        cache = out / "answers.jsonl"
        done = {(r["arm"], r["id"]): r for r in read(cache)} if cache.exists() else {}
        with open(cache, "a") as f:
            for arm in ("plain", "definitions"):
                for i, r in enumerate(dev):
                    if (arm, r["id"]) not in done:
                        rec = {"arm": arm, "id": r["id"], "raw": ask(prompt(i, arm))}
                        f.write(json.dumps(rec) + "\n"); f.flush(); done[(arm, r["id"])] = rec
        hit = {a: np.array([last(done[(a, r["id"])]["raw"]) == r["gt"] for r in dev], float) for a in ("plain", "definitions")}
        diff = hit["definitions"] - hit["plain"]; rng = np.random.default_rng(0)
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res = {"n": len(dev), "plain": hit["plain"].mean(), "definitions": hit["definitions"].mean(), "gain": diff.mean(), "ci95": [lo, hi],
               "classifier_alone": float(np.mean([shortlist(i, 1)[0] == r["gt"] for i, r in enumerate(dev)])),
               "classifier_top10": float(np.mean([r["gt"] in shortlist(i) for i, r in enumerate(dev)])),
               "by_form": {f: {a: float(np.mean([h for h, r in zip(hit[a], dev) if r["form"] == f])) for a in hit} for f in ("rcm", "plain")},
               "pass": bool(diff.mean() >= 0.03 and lo > 0), "REAL_DATA": True, "REAL_MODELS": True, "SIMULATED": False}
        (out / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    finally:
        server.terminate(); server.wait(timeout=60)
