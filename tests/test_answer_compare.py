"""scripts/answer_compare.py: selection of routed messages, blinding, and the pre-written decision rule."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("answer_compare", ROOT / "scripts" / "answer_compare.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


def test_only_correctly_routed_security_messages_are_selected_with_unique_ids():
    res = [{"rows": [{"id": "s1", "text": "a", "expect": "security", "reached": ["security"]},
                     {"id": "s2", "text": "b", "expect": "security", "reached": ["classify"]},
                     {"id": "o1", "text": "c", "expect": "other", "reached": ["security"]}]},
           {"rows": [{"id": "s1", "text": "d", "expect": "security", "reached": ["classify", "security"]}]}]
    assert ac.routed_security(res) == [{"id": "f0-s1", "text": "a"}, {"id": "f1-s1", "text": "d"}]


def test_blinding_hides_the_model_and_the_key_recovers_it():
    items = [{"id": f"m{i}", "text": f"t{i}"} for i in range(20)]
    ans = {"cisco": {i["id"]: f"C{i['id']}" for i in items}, "general": {i["id"]: f"G{i['id']}" for i in items}}
    rows, key = ac.blind(items, ans)
    assert {k for k in key.values()} == {"A", "B"}   # shuffled, not always the same side
    for r in rows:
        cisco_side = key[r["id"]]
        assert r[cisco_side].startswith("C") and r["A" if cisco_side == "B" else "B"].startswith("G")
    assert ac.blind(items, ans)[1] == key             # seeded: reproducible


def test_decision_rule_needs_sixty_percent_and_a_small_p_value():
    assert ac.tally(["cisco"] * 17 + ["general"] * 23)["cisco_better"] is False
    t = ac.tally(["cisco"] * 28 + ["general"] * 12)
    assert t["cisco_better"] is True and t["sign_test_p"] < 0.05
    assert ac.tally(["cisco"] * 6 + ["general"] * 3)["cisco_better"] is False   # 67% but p too large
    assert ac.sign_test(17, 23) == ac.tally(["cisco"] * 17 + ["general"] * 23)["sign_test_p"] and ac.sign_test(0, 0) == 1.0
