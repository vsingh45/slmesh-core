"""Block L16 stage 2 script (research/l16_stage2.py): the router pool, the split and the mixed-stream accuracy. No model is run and
nothing is trained."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "scripts")]
import l16_answers as A  # noqa: E402
import l16_data as D  # noqa: E402
import l16_stage2 as S  # noqa: E402


def test_the_pool_drops_test_texts_and_security_texts_seen_in_a_prompt():
    security = {"cve_description": ["a unique flaw", "seen flaw"], "cybermetric": [("wrapped: asked before", "asked before")]}
    other = {"dolly": [f"d{i}" for i in range(18)] + ["A Test  Message", "seen flaw"]}
    synth = [{"text": f"s{i}", "label": "security" if i % 2 else "other"} for i in range(10)]
    train, held, removed = S.build_pool(security, other, synth, {"a test message"}, "x seen flaw y asked before z")
    assert removed == {"equal_to_a_test_message": 1, "found_in_a_ctibench_or_fresh_prompt": 2}
    texts = [t for t, _, _ in train + held]
    assert "a unique flaw" in texts and "A Test  Message" not in texts and "wrapped: asked before" not in texts
    assert ("seen flaw", 0, "dolly") in train + held                       # only security texts are checked against the prompts
    pool_train = [x for x in train if x[2] != "synthetic"]
    assert len(pool_train) == int(20 * 0.8) and len(held) == (20 - 16) + 2
    assert sum(x[2] == "synthetic" for x in train) == 8 * S.EXTRA_WEIGHT


def test_a_held_out_synthetic_message_is_never_trained_on():
    synth = [{"text": f"s{i}", "label": "other"} for i in range(50)]
    train, held, _ = S.build_pool({}, {}, synth, set(), "")
    assert not {t for t, _, _ in train} & {t for t, _, _ in held} and len(held) == 10


def test_mixed_accuracy_weighs_the_two_groups_equally():
    sec = [(True, 1.0, 0.0), (False, 1.0, 0.0)]
    oth = [(False, 0.0, 1.0)] * 6
    out = S.mixed_accuracy(sec, oth)
    assert out["routed_mesh"] == {"security_items": 0.5, "mmlu_heldout": 1.0, "equal_weight": 0.75}
    assert out["always_cisco"]["equal_weight"] == 0.5 and out["always_qwen"]["equal_weight"] == 0.5


@pytest.mark.skipif(not (D.DATA / "cti-mcq.tsv").exists(), reason="CTIBench files not downloaded")
def test_the_check_items_are_fixed():
    for task, _ in S.CHECKS:
        a = S.check_items(task)
        assert len(a) == 50 and a == S.check_items(task) and len({i["id"] for i in a}) == 50
        assert a[0]["id"] in {i["id"] for i in A.items_for(task)}
