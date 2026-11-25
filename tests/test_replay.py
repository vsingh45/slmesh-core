"""Feedback events, exploration with logged propensities, and offline replay (no GPU, no model)."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from test_slmesh import ITEMS, _sim

from slmesh.bus import Context
from slmesh.learn.events import FeedbackLog
from slmesh.learn.replay import Rollout, ips_value, load_rollouts, replay_reward, to_tasks
from slmesh.learn.rewards import RewardConfig, implicit_reward
from slmesh.planner import ROUTES, FixedPlanner
from slmesh.planner.explore import ExploringPlanner
from slmesh.server import make_handler
from slmesh.types import Trace


def test_feedback_log_roundtrip_and_torn_tail(tmp_path):
    log = FeedbackLog(tmp_path / "e.jsonl")
    assert log.rows() == []
    log.add("a", event="accepted", reward=0.9)
    log.add("b", label="scam")
    with open(log.path, "a") as f:
        f.write('{"request_id": "c", "ev')  # a crash mid-write
    rows = log.rows()
    assert [r["request_id"] for r in rows] == ["a", "b"] and rows[0]["event"] == "accepted" and "reward" not in rows[1]


def test_mesh_feedback_event_becomes_reward_and_is_logged(tmp_path):
    mesh = _sim(planner="learned")
    mesh.events = FeedbackLog(tmp_path / "e.jsonl")
    trace, ctx = mesh.run(ITEMS[0]["text"])
    mesh.feedback(ctx, trace, event="undone")
    row = mesh.events.rows()[0]
    assert row["request_id"] == trace.request_id and row["event"] == "undone"
    assert row["reward"] == pytest.approx(implicit_reward(trace, "undone"))
    with pytest.raises(ValueError):
        mesh.feedback(ctx, trace, event="nonsense")
    assert len(mesh.events.rows()) == 1  # the bad event recorded nothing


def test_server_accepts_event_and_rejects_unknown_ones(tmp_path):
    mesh = _sim(planner="learned")
    mesh.events = FeedbackLog(tmp_path / "e.jsonl")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mesh))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=10).read())
    try:
        rid = post("/chat/completions", {"messages": [{"role": "user", "content": ITEMS[0]["text"]}]})["slmesh"]["request_id"]
        with pytest.raises(urllib.error.HTTPError):
            post("/feedback", {"request_id": rid, "event": "liked"})
        assert post("/feedback", {"request_id": rid, "event": "accepted"}) == {"ok": True}  # still pending after the 400
        assert mesh.events.rows()[0]["event"] == "accepted"
    finally:
        srv.shutdown()


def test_exploring_planner_propensities_are_exact_and_sum_to_one():
    inner = FixedPlanner("small")
    p = ExploringPlanner(inner, epsilon=0.2, seed=3)
    k = len(ROUTES)
    seen = {}
    for _ in range(4000):
        ctx = Context(user_text="x")
        route = p.choose(ctx)
        seen.setdefault(route, ctx.meta["propensity"])
        assert ctx.meta["propensity"] == pytest.approx(seen[route])
    assert seen["small"] == pytest.approx(0.8 + 0.2 / k)
    assert all(v == pytest.approx(0.2 / k) for r, v in seen.items() if r != "small")
    assert set(seen) == set(ROUTES)
    assert seen["small"] + sum(v for r, v in seen.items() if r != "small") == pytest.approx(1.0)


def test_exploring_planner_validates_and_delegates():
    with pytest.raises(ValueError):
        ExploringPlanner(FixedPlanner("small"), epsilon=1.5)
    p = ExploringPlanner(FixedPlanner("small"), 0.0)
    assert p.choose(Context(user_text="x")) == "small" and p.route == "small"  # attribute falls through to the inner planner


def test_trace_records_propensity_only_when_exploring():
    plain, _ = _sim(planner="rules").run(ITEMS[0]["text"])
    assert plain.propensity is None and "propensity" not in plain.to_dict()
    mesh = _sim(planner="rules")
    mesh.planner = ExploringPlanner(mesh.planner, 0.3, seed=1)
    t, _ = mesh.run(ITEMS[0]["text"])
    assert 0 < t.propensity <= 1 and t.to_dict()["propensity"] == pytest.approx(t.propensity, abs=1e-6)


def _logs(tmp_path, rows):
    tr, ev = tmp_path / "runs.jsonl", FeedbackLog(tmp_path / "e.jsonl")
    with open(tr, "w") as f:
        for r in rows:
            f.write(json.dumps({"request_id": r["id"], "input": r["text"], "route": r["route"], "verdict": r.get("verdict", "scam"),
                                "cost": r.get("cost", 4.0), **({"propensity": r["p"]} if "p" in r else {})}) + "\n")
    for r in rows:
        if "event" in r or "label" in r:
            ev.add(r["id"], event=r.get("event"), label=r.get("label"))
    return tr, ev.path


def test_load_rollouts_joins_logs_and_prices_each_kind_of_feedback(tmp_path):
    tr, ev = _logs(tmp_path, [
        {"id": "1", "text": "a", "route": "small", "cost": 4.0, "event": "accepted", "p": 0.5},
        {"id": "2", "text": "b", "route": "big", "cost": 40.0, "event": "undone"},
        {"id": "3", "text": "c", "route": "small", "verdict": "benign", "label": "scam"},
        {"id": "4", "text": "d", "route": "small"},                      # no feedback at all
    ])
    FeedbackLog(ev).add("zzz", event="accepted")                         # feedback with no trace
    FeedbackLog(ev).add("2", event="dismissed")                          # the last row for a request wins
    cfg = RewardConfig()
    rolls, skipped = load_rollouts(tr, ev, cfg)
    by = {r.request_id: r for r in rolls}
    assert set(by) == {"1", "2", "3"} and skipped["no_trace"] == 1
    assert by["1"].reward == pytest.approx(1.0 - 0.3 * 4.0 / 40.0) and by["1"].propensity == 0.5
    assert by["2"].event == "dismissed" and by["2"].reward == pytest.approx(0.3 - 0.3 * 40.0 / 40.0)
    assert by["3"].reward == pytest.approx(-1.0 - 0.3 * 4.0 / 40.0)      # said benign, label says scam: missed scam


def test_replay_reward_modes():
    r = Rollout("1", "t", "small", reward=0.8, cost=4.0, propensity=0.5)
    assert replay_reward("small", r) == 0.8 and replay_reward("big", r) is None
    assert replay_reward("small", r, "ips") == pytest.approx(1.6) and replay_reward("big", r, "ips") == 0.0
    with pytest.raises(ValueError):
        replay_reward("small", Rollout("2", "t", "small", 0.8, 4.0), "ips")  # no propensity logged
    with pytest.raises(ValueError):
        replay_reward("small", r, "other")


def test_ips_recovers_the_value_of_a_policy_that_was_never_the_logging_policy():
    """Bandit with 2 routes. Logging policy is uniform, so propensity = 0.5. Route 'a' pays 1.0 and 'b' pays 0.0 for every
    message, so the policy 'always a' is worth 1.0 and 'always b' is worth 0.0, though the log was made by neither."""
    rng = np.random.default_rng(0)
    rolls = []
    for i in range(4000):
        route = "a" if rng.random() < 0.5 else "b"
        rolls.append(Rollout(str(i), f"m{i}", route, 1.0 if route == "a" else 0.0, 1.0, propensity=0.5))
    assert ips_value(lambda t: {"a": 1.0, "b": 0.0}, rolls) == pytest.approx(1.0, abs=0.05)
    assert ips_value(lambda t: {"a": 0.0, "b": 1.0}, rolls) == pytest.approx(0.0, abs=1e-9)
    assert ips_value(lambda t: {"a": 0.5, "b": 0.5}, rolls) == pytest.approx(0.5, abs=0.05)
    assert ips_value(lambda t: {"a": 1.0, "b": 0.0}, rolls, self_normalised=True) == pytest.approx(1.0)


def test_to_tasks_writes_one_json_line_per_rollout(tmp_path):
    n = to_tasks([Rollout("1", "t", "small", 0.8, 4.0, 0.5, "accepted")], tmp_path / "t.jsonl")
    row = json.loads((tmp_path / "t.jsonl").read_text())
    assert n == 1 and row == {"request_id": "1", "text": "t", "logged_route": "small", "logged_reward": 0.8,
                              "propensity": 0.5, "event": "accepted"}


def test_config_wires_events_and_explore():
    import yaml
    from test_slmesh import SIM
    from slmesh.config import build_mesh
    cfg = yaml.safe_load(SIM.read_text())
    cfg["learn"] = {"events": "events.jsonl", "explore": 0.25, "log": "runs.jsonl"}
    mesh = build_mesh(cfg, SIM.parent, planner_override="rules")  # nothing is written until feedback arrives
    assert isinstance(mesh.planner, ExploringPlanner) and mesh.planner.epsilon == 0.25
    assert mesh.events is not None and mesh.events.path.name == "events.jsonl"
    cfg["learn"] = {}
    plain = build_mesh(cfg, SIM.parent, planner_override="rules")
    assert plain.events is None and not isinstance(plain.planner, ExploringPlanner)
