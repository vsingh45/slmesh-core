"""Block L14 stage 1 (research/checked_loop_l14.py): streams, label checks, kept-label statistics, the guarded loop and the verdicts."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import checked_loop_l14 as L  # noqa: E402


def items(prefix, n, drift=False):
    return [{"key": f"{prefix}:{i}", "text": f"{prefix} {i}", "truth": "scam" if i % 4 == 0 else "benign", "drift": drift} for i in range(n)]


def test_stream_keeps_a_before_b_and_the_same_order_at_both_noise_levels():
    a, b = items("a", 400), items("b", 200, True)
    clean, noisy = L.make_stream(a, b, 3, 0.0), L.make_stream(a, b, 3, 0.2)
    assert [x["key"] for x in clean] == [x["key"] for x in noisy] and [x["phase"] for x in clean] == ["A"] * 400 + ["B"] * 200
    assert all(x["user"] == x["truth"] for x in clean)
    assert 0.14 < sum(x["user"] != x["truth"] for x in noisy) / 600 < 0.26
    assert [x["key"] for x in L.make_stream(a, b, 4, 0.0)] != [x["key"] for x in clean]
    assert a == items("a", 400)                                                      # inputs are not reordered in place


@pytest.mark.parametrize("arm,user,cisco,small,want", [
    ("N", "scam", "benign", "benign", "scam"), ("C", "scam", "scam", "benign", "scam"), ("C", "scam", "benign", "scam", None),
    ("C", "benign", None, "benign", None), ("S", "benign", "scam", "benign", "benign"), ("S", "scam", "scam", "benign", None),
    ("CL", "benign", "scam", "benign", "scam"), ("CL", "scam", None, "scam", None)])
def test_kept_label(arm, user, cisco, small, want):
    assert L.kept_label(arm, user, cisco, small) == want


def test_kept_stats():
    s = [{"truth": "scam", "user": "scam", "drift": True}, {"truth": "scam", "user": "scam", "drift": True},
         {"truth": "benign", "user": "scam", "drift": False}, {"truth": "benign", "user": "benign", "drift": False},
         {"truth": "scam", "user": "benign", "drift": True}]
    k = L.kept_stats(s, ["scam", None, "scam", "benign", "benign"])
    assert k["share_kept"] == 0.8 and k["security_share_of_kept"] == 0.5 and k["wrong_share_security"] == 0.5
    assert k["wrong_share_other"] == 0.5 and k["correct_new_security_labels"] == 2 and k["correct_new_security_rejected_share"] == 0.5


class Fake:
    def __init__(self, words):
        self.words = words

    def prob_positive(self, text):
        return 0.9 if text.split()[0] in self.words else 0.1


class FakeGuard:
    texts = ("x", "y")

    def __init__(self, decisions):
        self.decisions = iter(decisions)

    def metrics(self, p):
        return {}

    def accepts(self, old, new):
        return next(self.decisions)


def test_evaluate():
    rows = [{"text": "s a", "truth": "scam"}, {"text": "b b", "truth": "scam"}, {"text": "s c", "truth": "benign"},
            {"text": "b d", "truth": "benign"}]
    assert L.evaluate(Fake({"s"}), rows) == {"f1": 0.5, "security_recall": 0.5, "false_alarm": 0.5}


def test_loop_trains_on_kept_labels_only_and_records_harmful_acceptances():
    tests = {"stable": [{"text": "s 1", "truth": "scam"}, {"text": "b 1", "truth": "benign"}],
             "drift": [{"text": "d 1", "truth": "scam"}, {"text": "b 2", "truth": "benign"}]}
    stream = [{"text": f"m{i}", "phase": "A" if i < 4 else "B"} for i in range(5)]
    seen, models = [], iter([Fake({"s", "d"}), Fake(set()), Fake({"s"})])

    def train(pairs):
        seen.append([t for t, _ in pairs])
        return next(models)
    out = L.run_loop(stream, ["benign", None, "scam", None, "benign"], [("cold", "benign")], Fake({"s"}), FakeGuard([True, True, False]),
                     tests, train, every=2)
    assert seen == [["cold", "m0"], ["cold", "m0", "m2"], ["cold", "m0", "m2", "m4"]]          # last partial batch included
    assert out["accepted"] == 2 and out["rejected"] == 1 and out["final"]["stable"]["f1"] < 0.5
    assert [d["step"] for d in out["drops"]["stable"]] == [4] and out["curve"][-1]["phase"] == "B"


def _runs(c_stable, n_stable, c_drift, n_clean_drift, bad=False):
    def r(st, dr, drop=False):
        return {"final": {"stable": {"f1": st}, "drift": {"f1": dr}}, "drops": {"stable": [1] if drop else [], "drift": []}}
    noisy = {"N": [r(n_stable + 0.001 * (i % 2), 0.6) for i in range(20)], "C": [r(c_stable, c_drift, bad and i == 7) for i in range(20)],
             "CL": [r(c_stable - 0.05, c_drift) for _ in range(20)], "S": [r(c_stable, c_drift) for _ in range(20)]}
    clean = {a: [r(0.9, n_clean_drift) for _ in range(20)] for a in ("N", "C", "CL", "S")}
    return {"0.2": noisy, "0.0": clean}


def test_verdicts():
    static = {"drift": {"f1": 0.5}}
    v = L.judge(_runs(0.85, 0.80, 0.70, 0.80), static)
    assert v["S1"]["met"] and v["S2"]["met"] and v["S3"]["met"] and v["all_met"]
    assert not v["user_labels_added_nothing_CL_within_0.01"] and v["large_checker_added_nothing_S_within_0.01"]
    assert not L.judge(_runs(0.81, 0.80, 0.70, 0.80), static)["S1"]["met"]                 # gain below 0.02
    b = L.judge(_runs(0.85, 0.80, 0.70, 0.80, bad=True), static)
    assert b["S2"]["orders_with_harmful_acceptance_by_C"] == [7] and not b["all_met"]
    assert L.judge(_runs(0.85, 0.80, 0.64, 0.80), static)["S3"]["met"] is False            # 0.14 < half of 0.30
    u = L.judge(_runs(0.85, 0.80, 0.70, 0.53), static)
    assert u["S3"]["met"] is None and not u["all_met"]                                     # clean gain below 0.05


def test_stage1_sets():
    s = L.load_sets()
    assert (len(s["cold"]), len(s["a"]), len(s["b"]), len(s["drift_test"]), len(s["stable_test"])) == (500, 4000, 1236, 618, 2799)
    keys = [x["key"] for k in ("cold", "a", "b", "drift_test") for x in s[k]]
    assert len(keys) == len(set(keys)) and sum(x["drift"] for x in s["b"]) == 618
