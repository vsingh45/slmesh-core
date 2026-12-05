# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
"""Send 55 real security questions (CyberMetric) and mark each as security, to trigger a feedback retrain."""
import json, pathlib, random
from ask import *
cm = json.load(open(pathlib.Path.home() / "slmesh-work/route-data/cm/CyberMetric-2000-v1.json"))["questions"]
picked = random.Random(3).sample(cm, 55)
routes, sent = {}, 0
for x in picked:
    c, d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": x["question"]}], "max_tokens": 40})
    if c != 200: print(c, d); continue
    m = d["slmesh"]; routes[m["route"]] = routes.get(m["route"], 0) + 1
    f = post("/v1/feedback", {"request_id": m["request_id"], "domain": "security"}); sent += f[0] == 200
    if sent % 10 == 0: print(sent, routes, flush=True)
print("done", sent, routes, flush=True)
