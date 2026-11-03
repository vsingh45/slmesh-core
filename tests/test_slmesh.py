import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from slmesh.bus import Context
from slmesh.config import build_mesh, load_mesh, make_lock, read_jsonl
from slmesh.learn.rewards import explicit_reward, implicit_reward
from slmesh.nodes.adapters import (FG_PREAMBLE, FoundationSecAnalyzer, FunctionGemmaActor,
                                   GemmaExplainer, QwenClassifier)
from slmesh.planner.learned import LinUCBPlanner
from slmesh.types import Step, Trace, StepResult

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "link-checker" / "sample_messages.jsonl"
SIM = ROOT / "examples" / "link-checker" / "mesh.sim.yaml"
ITEMS = read_jsonl(DATA)


# ---------------- adapters ---------------- #
def test_qwen_strips_think_and_parses_json():
    out = QwenClassifier().parse('<think>\nlong reasoning\n</think>\n{"label": "scam", "confidence": 0.91}')
    assert out == {"label": "scam", "confidence": 0.91}


def test_qwen_falls_back_on_prose():
    out = QwenClassifier().parse("This looks like phishing to me.")
    assert out["label"] == "scam" and out["confidence"] == 0.5


def test_qwen_appends_no_think():
    msgs = QwenClassifier().format(Step("classify", "x"), Context("hello"))
    assert msgs[-1]["content"].endswith("/no_think")


def test_foundation_sec_parses_fenced_json():
    raw = '```json\n{"verdict": "malicious", "confidence": 0.8, "indicators": ["lookalike domain"]}\n```'
    out = FoundationSecAnalyzer().parse(raw)
    assert out["label"] == "scam" and out["indicators"] == ["lookalike domain"]


def test_functiongemma_uses_developer_role_with_preamble():
    msgs = FunctionGemmaActor().format(Step("act", "function_call", {"verdict": "scam"}), Context("x"))
    assert msgs[0]["role"] == "developer"
    assert msgs[0]["content"].startswith(FG_PREAMBLE)
    assert "<start_function_declaration>declaration:block_sender" in msgs[0]["content"]


def test_functiongemma_parses_native_calls():
    raw = ("<start_function_call>call:flag_link{url:<escape>http://bad.xyz/a,b<escape>}<end_function_call>"
           "<start_function_call>call:block_sender{sender:unknown}<end_function_call>")
    calls = FunctionGemmaActor().parse(raw)["calls"]
    assert calls[0] == {"name": "flag_link", "arguments": {"url": "http://bad.xyz/a,b"}}
    assert calls[1] == {"name": "block_sender", "arguments": {"sender": "unknown"}}


def test_functiongemma_parses_json_fallback():
    calls = FunctionGemmaActor().parse('{"name": "no_action", "arguments": {}}')["calls"]
    assert calls == [{"name": "no_action", "arguments": {}}]


def test_gemma_has_no_system_role():
    msgs = GemmaExplainer().format(Step("explain", "explain", {"verdict": "scam"}), Context("x"))
    assert all(m["role"] != "system" for m in msgs)


# ---------------- data ---------------- #
def test_sample_ids_unique_and_no_substring_collisions():
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    texts = [i["text"] for i in ITEMS]
    assert not any(a != b and a in b for a in texts for b in texts)


# ---------------- mesh ---------------- #
def _sim(planner="rules", cascade=None, seed=0):
    import yaml
    cfg = yaml.safe_load(SIM.read_text())
    if cascade:
        cfg["cascade"] = cascade
    return build_mesh(cfg, SIM.parent, seed=seed, planner_override=planner)


def test_mesh_end_to_end_produces_verdict_actions_and_answer():
    mesh = _sim()
    scams = [i for i in ITEMS if i["label"] == "scam" and i["difficulty"] == "easy"]
    hits = 0
    for it in scams:
        trace, _ = mesh.run(it["text"])
        assert trace.verdict in ("scam", "benign") and trace.answer
        if trace.verdict == "scam":
            hits += 1
            assert trace.actions, "scam verdict should trigger an action"
    assert hits / len(scams) > 0.7


def test_cascade_threshold_above_one_always_consults_security():
    mesh = _sim(cascade={"small_conf": 1.01, "sec_conf": 0.0})
    for it in ITEMS[:20]:
        trace, _ = mesh.run(it["text"])
        assert [s.node for s in trace.steps][:2] == ["classify", "security"]


def test_fixed_big_uses_only_escalate_for_judging():
    mesh = _sim(planner="fixed:big")
    trace, _ = mesh.run(ITEMS[0]["text"])
    judge = [s.node for s in trace.steps if s.node not in ("act", "explain")]
    assert judge == ["escalate"]


def test_lock_pins_nodes():
    lock = make_lock(SIM)
    assert set(lock["nodes"]) == {"classify", "security", "act", "explain", "escalate"}
    assert lock["adapters_sha"]


# ---------------- learning ---------------- #
def test_linucb_learns_feature_dependent_route():
    p = LinUCBPlanner(routes=["small", "big"], alpha=0.3, seed=0)
    url_ctx = lambda: Context("verify your login at http://x-secure.co now")  # noqa: E731
    chat_ctx = lambda: Context("see you at lunch")  # noqa: E731
    for _ in range(200):
        c = url_ctx(); r = p.choose(c); p.update(c, r, 1.0 if r == "big" else 0.0)
        c = chat_ctx(); r = p.choose(c); p.update(c, r, 1.0 if r == "small" else 0.0)
    p.freeze()
    assert p.choose(url_ctx()) == "big"
    assert p.choose(chat_ctx()) == "small"


def test_linucb_save_load_roundtrip(tmp_path):
    p = LinUCBPlanner(seed=1)
    c = Context("hello http://a.co")
    p.update(c, "sec", 1.0)
    p.save(tmp_path / "r.json")
    q = LinUCBPlanner.load(tmp_path / "r.json")
    assert np.allclose(p.A["sec"], q.A["sec"]) and not q.learn_online


def test_reward_is_asymmetric():
    t = Trace("r", "x", verdict="benign")
    t.steps = [StepResult("classify", {}, cost=1.0)]
    missed = explicit_reward(t, "scam")
    t.verdict = "scam"
    false_alarm = explicit_reward(t, "benign")
    assert missed < false_alarm < explicit_reward(t, "scam")
    with pytest.raises(ValueError):
        implicit_reward(t, "nonsense")


# ---------------- server ---------------- #
def test_server_chat_and_feedback():
    from http.server import ThreadingHTTPServer
    from slmesh.server import make_handler
    mesh = _sim(planner="learned")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mesh))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=10).read())
    try:
        r = post("/chat/completions", {"model": "mesh", "messages": [
            {"role": "user", "content": ITEMS[0]["text"]}]})
        assert r["choices"][0]["message"]["content"]
        rid = r["slmesh"]["request_id"]
        assert post("/feedback", {"request_id": rid, "reward": 1.0}) == {"ok": True}
        models = json.loads(urllib.request.urlopen(base + "/models", timeout=10).read())
        assert models["data"][0]["id"] == "mesh"
    finally:
        srv.shutdown()
