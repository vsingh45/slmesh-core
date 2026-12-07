import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("p3b", Path(__file__).parents[1] / "research/phase3/baselines.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
CORRECT, PRICE = {"weak": [1, 0, 0], "strong": [1, 1, 0]}, {"weak": 1.0, "strong": 9.0}


def test_single_and_oracle():
    assert B.single(CORRECT, PRICE, "weak").mean() == pytest.approx((0.97 - 0.03 - 0.03) / 3)
    assert B.oracle(CORRECT, PRICE).tolist() == pytest.approx([0.97, 1 - 0.27, -0.03])


def test_router_threshold_is_chosen_by_reward():
    score = [0.1, 0.9, 0.2]
    t = B.best_threshold(score, CORRECT, PRICE, "weak", "strong")
    assert B.routed(score, t, CORRECT, PRICE, "weak", "strong").mean() == pytest.approx(B.oracle(CORRECT, PRICE).mean())
