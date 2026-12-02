"""Routing smoke test: run every message of a routing test file through a mesh and check which nodes it reached.
  python scripts/route_check.py examples/security-routing/mesh.yaml examples/security-routing/routing_test_questions.jsonl OUT.json
A message counts as "sent to Cisco" when the `security` node appears in its trace. Each line of the test file has
text, expect ("security" or "other") and kind. SYNTHETIC messages written by hand: a demo of the tool, not evidence for a paper.
Starts the llama-server for the `security` node itself (port 8081) and stops it at the end.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
GGUF = Path.home() / "slmesh-models" / "foundation-sec-1.1-8b-instruct-q4_k_m.gguf"
PORT = 8081


def start_server(log):
    proc = subprocess.Popen(["llama-server", "-m", str(GGUF), "--jinja", "--host", "127.0.0.1", "--port", str(PORT),
                             "-c", "4096", "-np", "1"], stdout=log, stderr=log)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited while starting")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
            return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("llama-server did not become healthy")


def score(rows: list[dict]) -> dict:
    """rows: dicts with expect, reached (nodes called). Returns the counts that matter."""
    sec = [r for r in rows if r["expect"] == "security"]
    oth = [r for r in rows if r["expect"] == "other"]
    hit = sum("security" in r["reached"] for r in sec)
    false = sum("security" in r["reached"] for r in oth)
    return {"n": len(rows), "security_total": len(sec), "security_sent_to_cisco": hit,
            "other_total": len(oth), "other_sent_to_cisco": false,
            "route_accuracy": (hit + len(oth) - false) / len(rows) if rows else 0.0}


def main(mesh_path: str, test_path: str, out_path: str):
    from slmesh.config import load_mesh
    tests = [json.loads(line) for line in open(test_path)]
    log = open(Path(out_path).with_suffix(".server.log"), "a")
    proc = start_server(log)
    rows = []
    try:
        mesh = load_mesh(mesh_path)
        for t in tests:
            start = time.time()
            trace, _ = mesh.run(t["text"])
            rows.append({**t, "route": trace.route, "reached": [s.node for s in trace.steps],
                         "verdict": trace.verdict, "confidence": trace.confidence,
                         "errors": [f"{s.node}: {s.error}" for s in trace.steps if not s.ok],
                         "seconds": round(time.time() - start, 2)})
            print(t["id"], t["expect"], "->", rows[-1]["reached"], rows[-1]["verdict"], rows[-1]["confidence"], flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    out = {"SYNTHETIC": True, "mesh": mesh_path, "test_file": test_path, "summary": score(rows), "rows": rows}
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
