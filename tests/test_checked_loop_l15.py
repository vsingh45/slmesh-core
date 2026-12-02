"""Block L15 stage 2 (research/checked_loop_l15.py): the four registered rules and the pairing check against L14."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import checked_loop_l15 as L15  # noqa: E402

STATIC = {"stable": {"f1": 0.80}, "drift": {"f1": 0.50}}


def run(stable, drift, harmful=False):
    return {"final": {"stable": {"f1": stable}, "drift": {"f1": drift}}, "drops": {"stable": [3] if harmful else []}}


def make(c15_stable=0.85, c15_drift=0.80, n_drift=0.80, c15_harm=(), clean_n_drift=0.90):
    """20 orders; small order-dependent wiggle so the intervals have width."""
    w = lambda i: 0.001 * (i % 5)  # noqa: E731
    n = range(20)
    return {"0.0": {"N": [run(0.94, clean_n_drift + w(i)) for i in n], "C": [run(0.92, 0.88) for _ in n],
                    "CL": [run(0.9, 0.7) for _ in n], "C15": [run(0.93, 0.90) for _ in n], "CL15": [run(0.9, 0.8) for _ in n]},
            "0.2": {"N": [run(0.80 + w(i), n_drift + w(i)) for i in n], "C": [run(0.88, 0.78) for _ in n],
                    "CL": [run(0.85, 0.75) for _ in n],
                    "C15": [run(c15_stable + w(i), c15_drift + w(i), harmful=i in c15_harm) for i in n],
                    "CL15": [run(0.85, 0.79) for _ in n]}}


def test_all_four_rules_met():
    v = L15.judge(make(), STATIC)
    assert v["S1"]["met"] and v["S2"]["met"] and v["S3"]["met"] is True and v["S4"]["met"] and v["all_met"]


def test_s1_needs_the_gain_and_an_interval_above_zero():
    v = L15.judge(make(c15_stable=0.815), STATIC)   # +0.015: below the +0.02 bar
    assert not v["S1"]["met"] and not v["all_met"]
    assert L15.judge(make(c15_stable=0.84), STATIC)["S1"]["mean"] == pytest.approx(0.04)


def test_s2_one_harmful_acceptance_in_any_order_fails_it():
    v = L15.judge(make(c15_harm=(7,)), STATIC)
    assert v["S2"]["orders_with_harmful_acceptance_by_C15"] == [7] and not v["S2"]["met"] and not v["all_met"]


def test_s3_is_not_tested_when_clean_drift_gain_is_below_0_05():
    v = L15.judge(make(clean_n_drift=0.52), STATIC)
    assert v["S3"]["informative"] is False and v["S3"]["met"] is None and not v["all_met"]
    low = L15.judge(make(c15_drift=0.60, n_drift=0.60), STATIC)   # gain 0.10 < half of the clean gain 0.40
    assert low["S3"]["met"] is False


def test_s4_is_the_new_drift_rule_that_l14_failed():
    assert not L15.judge(make(c15_drift=0.754), STATIC)["S4"]["met"]     # -0.046, L14's value
    assert L15.judge(make(c15_drift=0.785), STATIC)["S4"]["met"]         # -0.015: within -0.02
    assert not L15.judge(make(c15_drift=0.775), STATIC)["S4"]["met"]     # -0.025: beyond it


def test_fixed_readings_are_reported():
    v = L15.judge(make(), STATIC)
    assert set(v["C15_minus_L14_C"]) == {"stable", "drift"} and v["user_labels_added_nothing_CL15_within_0.01"] is False
    assert v["price_of_checking_clean_C15_minus_N"]["stable"] == pytest.approx(-0.01)


def test_pairing_check_stops_on_a_different_set_or_cold_model():
    old = json.loads((ROOT / "research" / "results" / "block_l14_loop.json").read_text())
    L15.same_as_l14(old["sizes"], old["static"])      # identical: passes
    with pytest.raises(SystemExit):
        L15.same_as_l14({**old["sizes"], "stream_a": old["sizes"]["stream_a"] + 1}, old["static"])
    bumped = {**old["static"], "stable": {**old["static"]["stable"], "f1": old["static"]["stable"]["f1"] + 0.0001}}
    with pytest.raises(SystemExit):
        L15.same_as_l14(old["sizes"], bumped)


def test_new_arms_use_l14s_label_rules_with_the_new_verdicts():
    from checked_loop_l14 import kept_label
    assert kept_label("C15"[:-2], "scam", "scam", None) == "scam" and kept_label("C15"[:-2], "scam", "benign", None) is None
    assert kept_label("CL15"[:-2], "scam", "benign", None) == "benign"
