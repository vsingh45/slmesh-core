# Exploratory check behind paper section V-J; not registered. Paths point to local working folders under ~/slmesh-work.
import json, sys, time, urllib.request
URL = "http://127.0.0.1:8700"
def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=400) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, e.read().decode()[:400]
def ask(text, verbose=False):
    t = time.time(); c, d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 200})
    if c != 200: print(c, d); return None
    meta = d.get("slmesh", {})
    if verbose: print("FULL META", json.dumps(meta)[:700])
    print(f"\n> {text[:110]}\n  model={d.get('model')} route={meta.get('route', meta.get('node'))} {time.time()-t:.1f}s\n  {d['choices'][0]['message']['content'].strip()[:260]!r}")
    return meta
