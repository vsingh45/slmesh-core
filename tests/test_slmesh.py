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
        r2 = post("/chat/completions", {"model": "mesh", "messages": [
            {"role": "user", "content": ITEMS[1]["text"]}]})
        rid2 = r2["slmesh"]["request_id"]
        with pytest.raises(urllib.error.HTTPError):  # label must be scam|benign
            post("/feedback", {"request_id": rid2, "label": "maybe"})
        assert post("/feedback", {"request_id": rid2, "label": "scam"}) == {"ok": True}
        models = json.loads(urllib.request.urlopen(base + "/models", timeout=10).read())
        assert models["data"][0]["id"] == "mesh"
    finally:
        srv.shutdown()


# ---------------- post-classification learned router ---------------- #
from slmesh.planner.post import ACTIONS, POST_FEATURE_NAMES, PostClassPlanner, featurize_post  # noqa: E402


def _sim_cfg():
    import yaml
    return yaml.safe_load(SIM.read_text())


def _ctx_with_cls(text, label, conf):
    ctx = Context(text)
    ctx.put(StepResult(node="classify", output={"label": label, "confidence": conf}))
    return ctx


def test_post_features_encode_label_confidence_and_bucket():
    x = featurize_post("hi", "scam", 0.97)
    assert len(x) == len(POST_FEATURE_NAMES)
    f = dict(zip(POST_FEATURE_NAMES, x))
    assert f["cls_scam"] == 1 and f["conf_b3"] == 1 and f["scam_x_b3"] == 1 and f["conf_b0"] == 0
    none = dict(zip(POST_FEATURE_NAMES, featurize_post("hi", None, None)))
    assert none["cls_scam"] == 0 and none["cls_conf"] == 0 and none["conf_b3"] == 0


def test_post_planner_learns_when_to_stop_and_when_to_escalate():
    p = PostClassPlanner(alpha=0.3, seed=0)
    # confident-scam verdicts: stopping is right; low-confidence benign verdicts: security is right.
    for _ in range(300):
        c1 = _ctx_with_cls("a", "scam", 0.99)
        a = p.decide(c1)
        p.update(c1, "post", 1.0 if a == "stop" else 0.2)
        c2 = _ctx_with_cls("b", "benign", 0.55)
        a = p.decide(c2)
        p.update(c2, "post", 1.0 if a == "security" else -0.5)
    p.freeze()
    assert p.decide(_ctx_with_cls("a", "scam", 0.99)) == "stop"
    assert p.decide(_ctx_with_cls("b", "benign", 0.55)) == "security"


def test_post_planner_respects_available_actions_and_save_load(tmp_path):
    p = PostClassPlanner(seed=1)
    for _ in range(20):
        assert p.decide(_ctx_with_cls("x", "benign", 0.9), ["stop", "security"]) in ("stop", "security")
    ctx = _ctx_with_cls("x", "benign", 0.9)
    a = p.decide(ctx)
    p.update(ctx, "post", 1.0)
    p.save(tmp_path / "r.json")
    q = PostClassPlanner.load(tmp_path / "r.json")
    assert all(np.allclose(p.A[k], q.A[k]) and np.allclose(p.b[k], q.b[k]) for k in ACTIONS)
    assert a in ACTIONS


def test_post_route_in_mesh_runs_classifier_first_and_learns():
    mesh = build_mesh(_sim_cfg(), SIM.parent, seed=0, planner_override="learned-post")
    for it in ITEMS[:12]:
        trace, ctx = mesh.run(it["text"])
        assert trace.route == "post" and trace.steps[0].node == "classify"
        assert ctx.meta["_post_action"] in ACTIONS
        assert trace.verdict in ("scam", "benign")
        mesh.feedback(ctx, trace, explicit_reward(trace, it["label"]))
    assert any(np.abs(b).sum() > 0 for b in mesh.planner.b.values())


def test_post_route_without_escalate_node_never_escalates():
    cfg = _sim_cfg()
    del cfg["nodes"]["escalate"]
    mesh = build_mesh(cfg, SIM.parent, seed=0, planner_override="learned-post")
    for it in ITEMS[:12]:
        trace, ctx = mesh.run(it["text"])
        assert ctx.meta["_post_action"] != "escalate" and "escalate" not in [s.node for s in trace.steps]


# ---------------- self-consistency sampling ---------------- #
class _ScriptedBackend:
    """Returns scripted replies in order; records the sampling args it was called with."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, model, messages, *, temperature=0.0, max_tokens=256, stop=None, seed=None):
        from slmesh.backends.base import Completion
        self.calls.append((temperature, seed))
        return Completion(text=self.replies[len(self.calls) - 1], latency_ms=10.0)


def _node(replies, samples):
    from slmesh.nodes.base import Node
    from slmesh.types import ModelCard
    be = _ScriptedBackend(replies)
    return Node("classify", "m", QwenClassifier(), be, ModelCard(id="x", cost_units=1.0),
                samples=samples, sample_temperature=0.7), be


def _j(label, conf=0.9):
    return json.dumps({"label": label, "confidence": conf})


def test_samples_confidence_is_majority_share_and_cost_scales():
    n, be = _node([_j("scam"), _j("scam"), _j("benign"), _j("scam"), _j("scam")], 5)
    r = n.run(Step("classify", "x"), Context("hello"))
    assert r.ok and r.output["label"] == "scam" and r.output["confidence"] == pytest.approx(0.8)
    assert r.output["stated_confidence"] == pytest.approx(0.9) and r.cost == 5.0
    assert be.calls == [(0.7, i) for i in range(5)]  # temperature > 0, distinct reproducible seeds


def test_samples_unparseable_sample_counts_against_agreement():
    n, _ = _node([_j("scam"), "garbage", _j("scam"), _j("scam")], 4)
    r = n.run(Step("classify", "x"), Context("hello"))
    assert r.output["label"] == "scam" and r.output["confidence"] == pytest.approx(0.75)


def test_samples_all_failed_gives_failed_step():
    n, _ = _node(["x", "y", "z"], 3)
    assert not n.run(Step("classify", "x"), Context("hello")).ok


def test_single_sample_keeps_greedy_path():
    n, be = _node([_j("benign", 0.7)], 1)
    r = n.run(Step("classify", "x"), Context("hello"))
    assert r.output["confidence"] == 0.7 and be.calls == [(0.0, None)]


# ---------------- security-gated cascade (route small>sec?esc) ---------------- #
from slmesh.mesh import CascadeConfig, Mesh  # noqa: E402
from slmesh.nodes.adapters import GeneralistJudge  # noqa: E402
from slmesh.nodes.base import Node  # noqa: E402
from slmesh.planner import ROUTES, FixedPlanner, make_planner  # noqa: E402
from slmesh.types import ModelCard  # noqa: E402

GATED = "small>sec?esc"


class _Fixed:
    def __init__(self, text):
        self.text, self.n = text, 0

    def chat(self, model, messages, **kw):
        from slmesh.backends.base import Completion
        self.n += 1
        if self.text is None:
            from slmesh.backends.base import BackendError
            raise BackendError("down")
        return Completion(text=self.text, latency_ms=1.0)


def _gated(cls_out, sec_out, esc_out, esc_below=0.8, with_escalate=True):
    def lab(label, conf):
        return None if label is None else json.dumps({"label": label, "confidence": conf})

    def vlab(label, conf):
        return None if label is None else json.dumps({"verdict": "malicious" if label == "scam" else "benign",
                                                       "confidence": conf, "indicators": []})
    be = {"classify": _Fixed(lab(*cls_out)), "security": _Fixed(vlab(*sec_out)),
          "escalate": _Fixed(lab(*esc_out))}
    ad = {"classify": QwenClassifier(), "security": FoundationSecAnalyzer(), "escalate": GeneralistJudge()}
    nodes = {n: Node(n, "m", ad[n], be[n], ModelCard(id=n, cost_units=c))
             for n, c in (("classify", 1.0), ("security", 8.0), ("escalate", 8.0))
             if n != "escalate" or with_escalate}
    mesh = Mesh(nodes=nodes, planner=FixedPlanner(GATED), cascade=CascadeConfig(esc_below=esc_below), post=[])
    return mesh, be


def test_gated_route_is_not_in_the_pre_router_action_set():
    assert GATED not in ROUTES
    assert make_planner(f"fixed:{GATED}").route == GATED


def test_gated_confident_security_never_calls_escalate():
    mesh, be = _gated(("benign", 0.9), ("scam", 0.9), ("benign", 1.0))
    trace, _ = mesh.run("x")
    assert trace.verdict == "scam" and be["escalate"].n == 0 and trace.cost == 9.0


def test_gated_unsure_security_can_be_flipped_by_a_more_confident_escalation():
    mesh, be = _gated(("benign", 0.9), ("scam", 0.6), ("benign", 0.95))
    trace, _ = mesh.run("x")
    assert be["escalate"].n == 1 and trace.verdict == "benign" and trace.cost == 17.0


def test_gated_less_confident_escalation_cannot_flip():
    mesh, be = _gated(("benign", 0.9), ("scam", 0.6), ("benign", 0.5))
    trace, _ = mesh.run("x")
    assert be["escalate"].n == 1 and trace.verdict == "scam"  # escalation was paid for, verdict kept


def test_gated_agreeing_escalation_keeps_the_verdict():
    mesh, _ = _gated(("benign", 0.9), ("scam", 0.6), ("scam", 0.99))
    assert mesh.run("x")[0].verdict == "scam"


def test_gated_threshold_controls_escalation():
    mesh, be = _gated(("benign", 0.9), ("scam", 0.85), ("benign", 0.99), esc_below=0.9)
    assert mesh.run("x")[0].verdict == "benign" and be["escalate"].n == 1
    mesh, be = _gated(("benign", 0.9), ("scam", 0.85), ("benign", 0.99), esc_below=0.8)
    assert mesh.run("x")[0].verdict == "scam" and be["escalate"].n == 0


def test_gated_falls_back_when_security_fails_or_no_escalate_node():
    mesh, _ = _gated(("benign", 0.9), (None, 0), ("scam", 0.7))
    assert mesh.run("x")[0].verdict == "scam"  # escalate takes over
    mesh, _ = _gated(("benign", 0.9), ("scam", 0.6), ("benign", 0.99), with_escalate=False)
    assert mesh.run("x")[0].verdict == "scam"
