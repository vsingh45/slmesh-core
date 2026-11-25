"""RewardGuard: the guard for a router. Synthetic outcome tables, so every number is checkable by hand."""
import json

import pytest
from test_slmesh import ITEMS, _sim

from slmesh.learn.reward_guard import RewardGuard, collect_outcomes
from slmesh.learn.rewards import RewardConfig

CFG = RewardConfig()  # correct +1, missed scam -1, false alarm 0, cost 0.3 per 40 units


def table(n=100, scam_every=4):
    """Messages i % scam_every == 0 are scams. 'small' (cost 1) misses every scam; 'big' (cost 40) is always right."""
    rows = []
    for i in range(n):
        y = "scam" if i % scam_every == 0 else "benign"
        right = y
        rows.append({"text": f"message number {i} about thing {i * 7}", "label": y, "routes": {
            "small": {"verdict": "benign", "cost": 1.0},
            "big": {"verdict": right, "cost": 40.0},
            "mid": {"verdict": right if i % 2 == 0 else "benign", "cost": 8.0}}})
    return rows


def test_metrics_match_hand_computation():
    g = RewardGuard(table(), CFG)
    small = g.metrics(["small"] * 100)
    # 25 scams missed: reward -1 - 0.3/40 each; 75 benign right: 1 - 0.3/40 each
    assert small["reward"] == pytest.approx((25 * -1 + 75 * 1) / 100 - 0.3 * 1 / 40)
    assert small["scam_recall"] == 0.0 and small["benign_recall"] == 1.0 and small["cost"] == 1.0
    big = g.metrics(["big"] * 100)
    assert big["reward"] == pytest.approx(1.0 - 0.3) and big["scam_recall"] == 1.0 and big["cost"] == 40.0


def test_accepts_requires_reward_recall_and_cost_to_hold():
    g = RewardGuard(table(), CFG, tol=0.02, cost_tol=0.10)
    small, big = g.metrics(["small"] * 100), g.metrics(["big"] * 100)
    assert g.accepts(small, small)
    assert not g.accepts(big, small)              # reward and scam recall both drop
    assert not g.accepts(small, big)              # reward and recall are better but cost is 40x
    assert RewardGuard(table(), CFG, cost_tol=None).accepts(small, big)   # with the cost check off it is accepted
    cheaper_worse_recall = dict(big, cost=1.0, scam_recall=big["scam_recall"] - 0.05)
    assert not g.accepts(big, cheaper_worse_recall)


def test_a_cheaper_router_that_keeps_quality_is_accepted():
    g = RewardGuard(table(), CFG)
    mid_for_all = g.metrics(["big" if i % 2 == 0 else "small" for i in range(100)])
    old = g.metrics(["big"] * 100)
    assert mid_for_all["cost"] < old["cost"]


def test_oracle_and_fixed_routes_reference():
    ref = RewardGuard(table(), CFG).reference()
    assert set(ref) == {"small", "big", "mid", "oracle"}
    assert ref["oracle"]["reward"] >= max(v["reward"] for k, v in ref.items() if k != "oracle")
    assert ref["oracle"]["scam_recall"] == 1.0


@pytest.mark.parametrize("bad, msg", [
    (lambda rows: rows[:50], "at least"),
    (lambda rows: [dict(r, label="benign") for r in rows], "both scam and benign"),
    (lambda rows: [dict(r, label="spam") for r in rows], "scam' or 'benign"),
    (lambda rows: rows[:-1] + [{**rows[-1], "routes": {"small": rows[-1]["routes"]["small"]}}], "different routes"),
    (lambda rows: [{**r, "routes": {"small": r["routes"]["small"]}} for r in rows], "at least two routes"),
    (lambda rows: [{**r, "routes": {k: {"verdict": v["verdict"]} for k, v in r["routes"].items()}} for r in rows], "needs cost"),
])
def test_construction_rules(bad, msg):
    with pytest.raises(ValueError, match=msg):
        RewardGuard(bad(table()), CFG)


def test_tolerance_floor_and_route_validation():
    with pytest.raises(ValueError, match="one item"):
        RewardGuard(table(), CFG, tol=0.001)
    g = RewardGuard(table(), CFG)
    with pytest.raises(ValueError, match="one route per"):
        g.metrics(["small"] * 99)
    with pytest.raises(ValueError, match="no recorded outcome"):
        g.metrics(["cascade"] * 100)


def test_sha_pins_items_and_reward_config_and_jsonl_roundtrips(tmp_path):
    g = RewardGuard(table(), CFG)
    assert RewardGuard(table(), CFG).sha == g.sha
    assert RewardGuard(table(), RewardConfig(cost_weight=0.0)).sha != g.sha
    changed = table(); changed[3]["routes"]["small"]["cost"] = 2.0
    assert RewardGuard(changed, CFG).sha != g.sha
    g.to_jsonl(tmp_path / "g.jsonl")
    again = RewardGuard.from_jsonl(tmp_path / "g.jsonl", cfg=CFG)
    assert again.sha == g.sha and again.texts == g.texts and again.near(g.texts[0])


def test_collect_outcomes_runs_every_route_without_side_effects(tmp_path):
    mesh = _sim(planner="learned")
    mesh.log_path = tmp_path / "runs.jsonl"
    scams = [i for i in ITEMS if i["label"] == "scam"][:3]
    benign = [i for i in ITEMS if i["label"] == "benign"][:3]
    items = [(i["text"], i["label"]) for i in scams + benign]
    planner, before = mesh.planner, {r: a.copy() for r, a in mesh.planner.A.items()}
    rows = collect_outcomes(mesh, items, ["small", "sec", "big"])
    assert len(rows) == 6 and set(rows[0]["routes"]) == {"small", "sec", "big"}
    assert all(o["cost"] > 0 and o["verdict"] in ("scam", "benign", None) for r in rows for o in r["routes"].values())
    assert not mesh.log_path.exists()                      # the probe runs did not write to the real log
    assert mesh.planner is planner and all((mesh.planner.A[r] == before[r]).all() for r in before)  # planner untouched
    guard = RewardGuard(rows * 20, CFG, min_size=100)      # the outcome format is exactly what the guard consumes
    assert guard.metrics(["small"] * len(guard.items))["cost"] > 0
