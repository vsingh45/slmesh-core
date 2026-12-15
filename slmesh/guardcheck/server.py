"""The detection service SLMesh Guard calls (its CONTRACT.md, v1). Stdlib only.

POST /v1/guard/check   — how risky is this text or tool call; needs `Authorization: Bearer <SLMESH_SERVICE_TOKEN>`
GET  /v1/health        — {"status": "ok", "model_version": ...}

It only reports findings. Guard decides whether to allow, redact, hold or block. Request text is never logged.
"""
from __future__ import annotations

import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from . import rules

STAGES = ("input", "tool_output", "tool_call", "output")
MAX_BODY = 2_000_000  # bytes


class Invalid(ValueError):
    """A request that does not have the contract's shape (HTTP 422)."""


def parse_request(raw: bytes) -> dict[str, Any]:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise Invalid("the body is not JSON") from None
    if not isinstance(body, dict):
        raise Invalid("the body must be a JSON object")
    for key in ("request_id", "tenant_id"):
        if not isinstance(body.get(key), str) or not body[key]:
            raise Invalid(f"`{key}` must be a non-empty string")
    if body.get("stage") not in STAGES:
        raise Invalid(f"`stage` must be one of {', '.join(STAGES)}")
    if not isinstance(body.get("text"), str):
        raise Invalid("`text` must be a string")
    tool = body.get("tool")
    if tool is not None and not (isinstance(tool, dict) and isinstance(tool.get("name"), str)
                                 and isinstance(tool.get("arguments", {}), dict)):
        raise Invalid("`tool` must have a string `name` and an object `arguments`")
    checks = body.get("checks", list(rules.CHECKS))
    if not isinstance(checks, list) or any(c not in rules.CHECKS for c in checks):
        raise Invalid(f"`checks` must be a list from {', '.join(rules.CHECKS)}")
    escalate = body.get("allow_escalation", True)
    if not isinstance(escalate, bool):
        raise Invalid("`allow_escalation` must be true or false")
    deadline = body.get("deadline_ms", 180)
    if type(deadline) is not int or not 1 <= deadline <= 60_000:
        raise Invalid("`deadline_ms` must be a whole number from 1 to 60000")
    return {**body, "tool": tool, "checks": list(dict.fromkeys(checks)), "allow_escalation": escalate, "deadline_ms": deadline}


class Overloaded(Exception):
    """No model slot became free in time. The caller gets 503, so Guard applies its fail mode."""


class Detector:
    """Runs the requested checks. `model` (guardcheck.model.InjectionModel) replaces the keyword rules for prompt injection.
    `tool_model`, if given, reads tool calls (stage `tool_call`) instead of `model` (research/guard/SPLIT_PREREG.md).

    `slots` is how many model checks run at once (None: no limit). A check that cannot start in time for its deadline is refused
    instead of queued: queued work outlives the caller's timeout, and an overloaded service then never catches up. It is refused,
    not answered with the keyword rules, so that flooding the service cannot switch the model off."""

    def __init__(self, model: Callable[[str, float], dict] | None = None, slots: int | None = None,
                 tool_model: Callable[[str, float], dict] | None = None):
        self.model, self.version = model, model.version if model else rules.VERSION
        self.tool_model = tool_model
        if tool_model is not None:  # one label for the pair, on /v1/health and on every answer
            self.version = f"{self.version}+{tool_model.version}"
        self._slots = threading.BoundedSemaphore(slots) if slots else None

    def injection(self, text: str, deadline_at: float, stage: str = "input") -> dict:
        model = self.tool_model if stage == "tool_call" and self.tool_model is not None else self.model
        if model is None:
            return rules.prompt_injection(text)
        if self._slots is not None:
            wait = deadline_at - time.perf_counter() - getattr(model, "window_seconds", 0.0)  # room for one window
            if not (self._slots.acquire(timeout=wait) if wait > 0 else self._slots.acquire(blocking=False)):
                raise Overloaded
        try:
            return model(text, deadline_at)
        except Exception:  # the rules still answer, labelled as the node that did
            return rules.prompt_injection(text)
        finally:
            if self._slots is not None:
                self._slots.release()

    def check(self, req: dict) -> dict[str, Any]:
        t0 = time.perf_counter()
        text, stage, tool, findings = req["text"], req["stage"], req["tool"], []
        for check in req["checks"]:
            if check == "prompt_injection":
                # leave a fifth of the budget for the other checks and the way back
                findings.append(self.injection(text, t0 + req["deadline_ms"] * 0.8 / 1000, stage))
            elif check == "secrets_pii":
                findings.append(rules.secrets_pii(text))
            elif check == "exfiltration":
                findings.append(rules.exfiltration(text, stage))
            elif tool is not None and stage == "tool_call":  # dangerous_tool_call makes no sense otherwise
                findings.append(rules.dangerous_tool_call(tool["name"]))
        return {"request_id": req["request_id"], "model_version": self.version,
                "latency_ms": int((time.perf_counter() - t0) * 1000), "findings": findings, "escalated": False}


def make_handler(detector: Detector, token: str):
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # seconds a client may take to send its request

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # quiet: nothing about requests is written anywhere
            pass

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/health":
                return self._send(200, {"status": "ok", "model_version": detector.version})
            self._send(404, {"detail": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/guard/check":
                return self._send(404, {"detail": "not found"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_BODY:
                return self._send(413, {"detail": f"send at most {MAX_BODY} bytes, with a Content-Length"})
            raw = self.rfile.read(size)
            given = (self.headers.get("Authorization") or "").encode("latin-1", "replace")
            if not hmac.compare_digest(given, expected):
                return self._send(401, {"detail": "bad or missing service token"})
            try:
                req = parse_request(raw)
            except Invalid as e:
                return self._send(422, {"detail": str(e)})
            try:
                result = detector.check(req)
            except Overloaded:
                return self._send(503, {"detail": "overloaded: the check could not start before its deadline"})
            except Exception:  # Guard treats any non-200 as "unavailable" and applies its fail mode
                return self._send(500, {"detail": "the check failed"})
            self._send(200, result)

    return Handler


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


def serve(token: str, host: str = "127.0.0.1", port: int = 8000, detector: Detector | None = None) -> None:
    detector = detector or Detector()
    srv = Server((host, port), make_handler(detector, token))
    print(f"SLMesh core guard check on http://{host}:{port}/v1/guard/check  (model_version={detector.version})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
