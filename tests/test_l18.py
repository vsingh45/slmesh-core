"""Block L18 scoring (SIMULATED items)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import l18  # noqa: E402

ITEMS = [{"domain": "security", "source": "cve_rcm"}] * 100 + [{"domain": "general", "source": "mmlu"}] * 100
REWARDS = [{"sec": 0.9, "big": 0.0}] * 100 + [{"sec": 0.0, "big": 0.9}] * 100
RIGHT = ["sec"] * 100 + ["big"] * 100


def test_shown_only_with_all_three_criteria():
    out = l18.score(ITEMS, {"learned": RIGHT, "fallback": ["big"] * 200}, REWARDS)
    assert out["verdict"] == "shown" and out["best_baseline"] == "fallback" and abs(out["routers"]["oracle"]["reward"] - 0.9) < 1e-9
    low = ["big"] * 10 + RIGHT[10:]
    assert l18.score(ITEMS, {"learned": low, "fallback": ["big"] * 200}, REWARDS)["verdict"] == "not shown"
    leak = RIGHT[:100] + ["sec"] * 3 + RIGHT[103:]
    assert not l18.score(ITEMS, {"learned": leak, "fallback": ["big"] * 200}, REWARDS)["criteria"]["misroute"]
    assert not l18.score(ITEMS, {"learned": RIGHT, "fallback": RIGHT}, REWARDS)["criteria"]["gain"]
    assert l18.score(ITEMS, {"fallback": RIGHT}, REWARDS)["verdict"].startswith("not shown")


def test_ungraded_items_count_for_routing_only():
    out = l18.score(ITEMS + [{"domain": "general", "source": "ham"}], {"learned": RIGHT + ["sec"], "fallback": RIGHT + ["big"]},
                    REWARDS + [None])
    assert out["graded"] == 200 and out["routers"]["learned"]["non_security_by_source"]["ham"] == 1.0


def test_prompts_put_the_request_first():
    assert l18.banking_prompt("my card", ["a", "b"]).startswith("Customer message: my card")
    assert l18.mmlu_prompt("why?", ["1", "2", "3", "4"]).endswith("D) 4")


def test_weekly_quota():
    weeks = {"a": [1] * 100, "b": [1] * 2, "c": []}
    assert l18.weekly_quota(weeks, 12) == 10
    assert l18.weekly_quota(weeks, 1000) == 100
