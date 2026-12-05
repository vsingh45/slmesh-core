"""OpenAI-compatible HTTP endpoint for a mesh (stdlib only).

POST /v1/chat/completions   — runs the mesh on the last user message
GET  /v1/models             — lists the mesh as one model
POST /v1/feedback           — {"request_id": ..., "reward": float, "label": "scam"|"benign"} (either) for learning
                              (`slmesh auto`, routing mode: {"request_id": ..., "domain": where the request belonged};
                              advanced mode also takes {"answer": the right answer, "domain": ..., "metric": ...})
"""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .learn.rewards import IMPLICIT
from .mesh import Mesh


def make_handler(mesh: Mesh, model_name: str = "mesh"):
    lock = mesh.lock         # planners are not thread-safe; serialize runs (and automatic model swaps)
    pending: dict[str, tuple] = {}  # request_id -> (ctx, trace) awaiting feedback

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                return self._send(200, {"object": "list", "data": [
                    {"id": model_name, "object": "model", "owned_by": "slmesh"}]})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = self._body()
            except json.JSONDecodeError:
                return self._send(400, {"error": "invalid JSON"})
            path = self.path.rstrip("/")
            if path == "/v1/chat/completions":
                msgs = body.get("messages") or []
                user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
                if not user:
                    return self._send(400, {"error": "no user message"})
                with lock:
                    trace, ctx = mesh.run(user)
                    pending[trace.request_id] = (ctx, trace)
                    if len(pending) > 10_000:
                        pending.pop(next(iter(pending)))
                return self._send(200, {
                    "id": f"chatcmpl-{trace.request_id}", "object": "chat.completion",
                    "created": int(time.time()), "model": model_name,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": trace.answer}}],
                    "slmesh": trace.to_dict(),
                })
            if path == "/v1/feedback":
                rid, reward, label = body.get("request_id"), body.get("reward"), body.get("label")
                event = body.get("event")
                if getattr(mesh.autoloop, "routing", False):
                    return self._route_feedback(rid, body.get("domain"))
                if mesh.autoloop is not None:
                    return self._auto_feedback(rid, reward, body.get("answer", label), body)
                if (reward is None and label is None and event is None) or (
                        reward is not None and not isinstance(reward, (int, float))) or (
                        label is not None and label not in ("scam", "benign")) or (
                        event is not None and event not in IMPLICIT):
                    return self._send(400, {"error": "unknown request_id, or bad reward/label/event"})
                with lock:  # check and pop together: a repeated request_id gets a 400, not a crash
                    got = pending.pop(rid, None)
                    if got is not None:
                        mesh.feedback(got[0], got[1], None if reward is None else float(reward), label, event)
                if got is None:
                    return self._send(400, {"error": "unknown request_id, or bad reward/label/event"})
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

    def _auto_feedback(self, rid, reward, answer, body):
        if (reward is None and answer is None) or (reward is not None and not isinstance(reward, (int, float))) or (
                answer is not None and not isinstance(answer, str)) or body.get("metric") not in (None, "label", "letter", "cwe", "exact"):
            return self._send(400, {"error": "send a numeric reward and/or the right answer as a string"})
        with lock:
            got = pending.pop(rid, None)
            if got is not None:
                given = mesh.autoloop.feedback(got[0], got[1], answer, None if reward is None else float(reward),
                                               body.get("domain"), body.get("metric"))
        if got is None:
            return self._send(400, {"error": "unknown request_id"})
        return self._send(200, {"ok": True, "reward": given})

    def _route_feedback(self, rid, domain):
        domains = mesh.autoloop.domains
        if not isinstance(domain, str) or domain.strip().lower() not in domains:
            return self._send(400, {"error": f"send the right domain of the request, one of: {', '.join(domains)}"})
        with lock:
            got = pending.pop(rid, None)
            if got is not None:
                stored = mesh.autoloop.feedback(got[0], got[1], domain)
        if got is None:
            return self._send(400, {"error": "unknown request_id"})
        return self._send(200, {"ok": True, "domain": stored})

    Handler._route_feedback = _route_feedback
    Handler._auto_feedback = _auto_feedback
    return Handler


def serve(mesh: Mesh, host: str = "127.0.0.1", port: int = 8700, model_name: str = "mesh"):
    srv = ThreadingHTTPServer((host, port), make_handler(mesh, model_name))
    print(f"SLMesh serving http://{host}:{port}/v1  (model='{model_name}', planner={mesh.planner.name})")
    if mesh.auto is not None:
        t = mesh.auto.tuner
        print(f"automatic retraining ON for node '{t.node.name}': every {t.min_new} new labels, guard-gated; "
              f"serving v{t.active}")
        mesh.auto.notify()  # labels may already be waiting from an earlier session
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
