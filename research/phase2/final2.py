# Final test P2-CWE2 (registered in research/PLAN.md). Run once.
# Final test P2-CWE (registered in research/PLAN.md). Run once.
# Development scripts, NOT a registered experiment and not a result (see docs/PHASE2.md).
"""Development only (not a result): Cisco on 200 L17 dev CVEs, plain against two shortlist prompts. The shortlist comes from a TF-IDF
classifier trained on 2022-2024 CVEs. Answers are cached."""
import json, pathlib, random, re, sys, time, urllib.request
H = pathlib.Path.home() / "slmesh-work"
sys.path.insert(0, str(H / "main-copy")); sys.path.insert(0, str(H / "main-copy/research"))
import numpy as np
from slmesh.autorun.data import HeldOut
from slmesh.cwe import CweShortlist
import l16_answers as A
read = lambda p: [json.loads(l) for l in open(p)]
import glob, l17 as L
D = L.D
used = set()
for p in ["l16-data/fresh_cves.jsonl", "l16-data/lora_train_cves.jsonl", "l17/data/cve_dev.jsonl", "l17/data/cve_test.jsonl"]:
    for x in read(H / p): used.add(x["id"].replace("cwe:", ""))
for p in glob.glob(str(H / "l18/**/*.jsonl"), recursive=True):
    for l in open(p): used |= set(re.findall(r"CVE-\d{4}-\d+", l))
for x in read(H / "phase2/final/items.jsonl"): used.add(x["id"].replace("cwe:", ""))
seen = {L.norm(x["description"]) for p in ["l16-data/fresh_cves.jsonl", "l16-data/lora_train_cves.jsonl"] for x in read(H / p)}
pool = []
for f in sorted(glob.glob(str(H / "l16-data/nvd/fresh_cves/*.json"))): pool += json.load(open(f))
pool = [x for x in sorted(pool, key=lambda r: r["id"]) if x["id"] not in used and re.fullmatch(r"CWE-\d+", str(x.get("cwe", "")))]
rows = []
for x in pool:
    n = L.norm(x["description"])
    if n not in seen: seen.add(n); rows.append(x)
random.Random(12).shuffle(rows); rows = rows[:400]
dev = L.two_forms(rows, D.load_tsv("cti-rcm")[0]["Prompt"])
lora = read(H / "l16-data/lora_train_cves.jsonl")
held = HeldOut([r["bare"] for r in dev], [r["description"] for r in lora])
train = [r for r in lora if not held(r["description"])]
SL = CweShortlist([{"description": r["description"], "cwe": r["cwe"]} for r in train])
def prompt(i, arm): return dev[i]["prompt"] if arm == "plain" else SL.prompt(dev[i]["bare"])
last = lambda s: (re.findall(r"CWE-\d+", s) or [None])[-1]
def ask_cisco(text):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 400}
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]
def ask_qwen(text):
    body = {"model": "qwen2.5:7b-instruct", "messages": [{"role": "user", "content": text}], "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 400}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"]
def run(done, f, arm, ask):
    for i, r in enumerate(dev):
        if (arm, r["id"]) not in done:
            rec = {"arm": arm, "id": r["id"], "raw": ask(prompt(i, "plain" if arm == "C" else "defs"))}
            f.write(json.dumps(rec) + "\n"); f.flush(); done[(arm, r["id"])] = rec
    print(arm, "done", flush=True)
if __name__ == "__main__":
    out = H / "phase2/final2"; out.mkdir(exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("id", "form", "gt")}) + "\n" for r in dev))
    cache = out / "answers.jsonl"
    done = {(r["arm"], r["id"]): r for r in read(cache)} if cache.exists() else {}
    with open(cache, "a") as f:
        run(done, f, "B", ask_qwen)
        server = A.start_server(open(out / "llama.log", "a"))
        try:
            run(done, f, "C", ask_cisco); run(done, f, "A", ask_cisco)
        finally:
            server.terminate(); server.wait(timeout=60)
    hit = {a: np.array([last(done[(a, r["id"])]["raw"]) == r["gt"] for r in dev], float) for a in "ABC"}
    rng = np.random.default_rng(0)
    def ci(d): b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]; return [float(x) for x in np.percentile(b, [2.5, 97.5])]
    d1, d2 = hit["A"] - hit["C"], hit["A"] - hit["B"]
    res = {"n": len(dev), "cisco_plain": hit["C"].mean(), "cisco_shortlist": hit["A"].mean(), "qwen_shortlist": hit["B"].mean(),
           "Q1_gain": d1.mean(), "Q1_ci95": ci(d1), "Q1_pass": bool(d1.mean() >= 0.03 and ci(d1)[0] > 0),
           "Q2_cisco_minus_qwen": d2.mean(), "Q2_ci95": ci(d2),
           "shortlist_top1": float(np.mean([SL.top(r["bare"], 1)[0] == r["gt"] for r in dev])),
           "shortlist_top10": float(np.mean([r["gt"] in SL.top(r["bare"], 10) for r in dev])),
           "REAL_DATA": True, "REAL_MODELS": True, "SIMULATED": False}
    (out / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
