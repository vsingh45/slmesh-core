"""Smoke test of the Agent Lightning integration on one machine, no GPU: a real agl-server, a real agl-controller (local runner) and the real LLM
proxy, with a stub model behind the proxy. Two rollouts run slmesh.learn.agl_router:RouterAgent as a subprocess; each must post one reward
equal to its table value (0.9925 and 0.85). Does NOT cover the verl trainer, ray, torch or a GPU.
Usage: <python>=3.12 with agentlightning installed> scripts/agl_smoke.py"""
import json, os, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
VENV=sys.executable            # run with a Python >= 3.12 that has agentlightning installed
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.dirname(HERE)
SRV="http://127.0.0.1:8099"
SEEN=[]                       # chat_template_kwargs of each request as it reached the model, after the proxy
class Up(BaseHTTPRequestHandler):
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        txt=body["messages"][-1]["content"]
        SEEN.append(body.get("chat_template_kwargs"))
        word="big" if "hard" in txt else "small"
        out=json.dumps({"id":"x","object":"chat.completion","model":"stub","choices":[{"index":0,"message":{"role":"assistant","content":word},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self,*a): pass
threading.Thread(target=HTTPServer(("127.0.0.1",9101),Up).serve_forever,daemon=True).start()
env={**os.environ,"PYTHONPATH":REPO}
logs=open(os.environ.get("AGL_SMOKE_LOG","agl_smoke.log"),"w")
srv=subprocess.Popen([VENV,os.path.join(HERE,"agl_launch.py"),"agentlightning.server","host=127.0.0.1","port=8099","default_proxy.model_name=stub","hydra.run.dir=.","hydra.output_subdir=null"],stdout=logs,stderr=logs,env=env)
ctl=subprocess.Popen([VENV,os.path.join(HERE,"agl_launch.py"),"agentlightning.controller","runner_type=local",f"agl_server.url={SRV}","local_runner.poll_interval=1","hydra.run.dir=.","hydra.output_subdir=null"],stdout=logs,stderr=logs,env=env)
def call(method,path,body=None):
    r=urllib.request.Request(SRV+path,data=None if body is None else json.dumps(body).encode(),method=method,headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r,timeout=10).read())
try:
    for _ in range(40):
        try: call("GET","/healthz"); break
        except Exception: time.sleep(0.5)
    print("health", call("GET","/healthz"))
    print("model", call("POST","/api/models",[{"model":"stub","endpoint":"http://127.0.0.1:9101/v1"}]))
    sys.path.insert(0, REPO)
    from slmesh.learn.agl_router import ENV_MAPS            # the trainer's own map, so a wrong one fails here
    cfg={"local":{"agent_class":"slmesh.learn.agl_router:RouterAgent","env_map":ENV_MAPS["table"]}}
    from slmesh.learn.agl_data import table_tasks          # the real builder: its rows are what a task file holds, passed whole as the rollout input
    verdicts = lambda small, big: {"small": {"verdict": small, "cost": 1.0}, "big": {"verdict": big, "cost": 20.0}}
    tasks=table_tasks([{"text":"hello there","label":"benign","routes":verdicts("benign","benign")},
                       {"text":"hard case","label":"scam","routes":verdicts("benign","scam")}])
    rs=call("POST","/api/rollouts",[{"input":t,"config":cfg,"rollout_id":f"r{i}"} for i,t in enumerate(tasks)])
    print("created",[r["rollout_id"] for r in rs])
    for _ in range(60):
        st={r["rollout_id"]:r["status"]["state"] for r in call("GET","/api/rollouts?state_in=queuing&state_in=running&state_in=succeeded&state_in=failed&limit=50")}
        if all(s in("succeeded","failed") for s in st.values()): break
        time.sleep(1)
    print("states",st)
    print("model received chat_template_kwargs",SEEN)
    for rid in st:
        ev=call("GET",f"/api/rollouts/{rid}/events")
        print(rid,[(e["event_type"],e["data"].get("value", e["data"].get("status"))) for e in ev])
finally:
    ctl.terminate(); srv.terminate(); time.sleep(1); ctl.kill(); srv.kill()
