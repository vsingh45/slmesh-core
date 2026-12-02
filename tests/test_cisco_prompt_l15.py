"""Block L15 stages 0 and 1 (research/cisco_prompt_l15.py): fresh sets, the three fixed prompts, the choice rule and the gate."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import cisco_gate_l14 as G  # noqa: E402
import cisco_prompt_l15 as P  # noqa: E402

DATA = ROOT / "research" / "data" / "banking77_v1"
needs_data = pytest.mark.skipif(not (DATA / "security_train.jsonl").exists(), reason="Banking77 files not present")


@pytest.fixture(scope="module")
def real():
    train, held = G.rd(DATA / "security_train.jsonl"), G.rd(DATA / "security_test_heldout_intent.jsonl")
    return train, held, G.split_sets(train, held), P.fresh_sets(train, held)


@needs_data
def test_fresh_sets_have_the_registered_sizes_and_touch_no_l14_set(real):
    train, held, l14, fresh = real
    assert (len(fresh["dev"]), len(fresh["confirm"]), len(fresh["drift_test"])) == (1000, 1282, 618)
    assert not set(fresh["dev"]) & set(fresh["confirm"])
    used = set(l14["cold_start"]) | set(l14["gate"]) | set(l14["stream_a"])
    assert not (set(fresh["dev"]) | set(fresh["confirm"])) & used
    from sklearn.model_selection import train_test_split
    extra, _ = train_test_split(l14["unused_train"], train_size=618, random_state=17,
                                stratify=[train[i]["label"] for i in l14["unused_train"]])  # stream B's familiar half
    assert not (set(fresh["dev"]) | set(fresh["confirm"])) & set(extra)
    assert sum(train[i]["label"] == "security" for i in fresh["dev"] + fresh["confirm"]) == 127   # the count in the plan
    assert fresh["drift_test"] == l14["drift_test"]
    assert sum(held[i]["label"] == "security" for i in fresh["drift_test"]) == 181


@needs_data
def test_examples_come_from_the_cold_start_only_and_never_from_new_intents(real):
    train, held, l14, _ = real
    ex = P.examples(train, l14["cold_start"])
    assert ex == P.examples(train, l14["cold_start"])
    assert len(ex) == 8 and sorted(lab for _, lab in ex) == ["other"] * 4 + ["security"] * 4
    cold_texts = {train[i]["text"]: train[i]["intent"] for i in l14["cold_start"]}
    assert all(t in cold_texts for t, _ in ex)
    sec_intents = {cold_texts[t] for t, lab in ex if lab == "security"}
    assert len(sec_intents) == 4 and not sec_intents & {"cash_withdrawal_not_recognised", "lost_or_stolen_phone"}
    assert not {t for t, _ in ex} & {r["text"] for r in held}


def test_three_fixed_prompts_in_the_registered_order():
    train = [{"text": f"t{i}", "intent": ("lost_or_stolen_card" if i % 2 else "top_up"), "label": "security" if i % 2 else "other"}
             for i in range(60)]
    prompts = P.build_prompts(train, list(range(60)))
    assert [p["id"] for p in prompts] == ["P0", "P1", "P2"]
    p0, p1, p2 = prompts
    assert p0["system"] == G.SYSTEM and p1["system"] == p2["system"] == P.P1_SYSTEM and not p0["examples"] and not p1["examples"]
    assert P.length(p0) < P.length(p1) < P.length(p2)
    assert "direct debit" in P.P1_SYSTEM and "exactly one word" in P.P1_SYSTEM


def test_messages_put_the_examples_as_chat_turns_before_the_question():
    p = {"id": "X", "system": "S", "examples": [("a", "security"), ("b", "other")]}
    m = P.messages(p, "q")
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[-1]["content"] == "q" and m[2]["content"] == "security" and P.messages({"system": "S", "examples": []}, "q")[0]["content"] == "S"


def test_choice_rule_is_false_alarm_cap_then_recall_then_shorter_prompt():
    prompts = [{"id": "P0", "system": "x", "examples": []}, {"id": "P1", "system": "xxxx", "examples": []},
               {"id": "P2", "system": "xxxx", "examples": [("y", "other")]}]
    r = lambda rec, fa: {"recall": rec, "false_alarm": fa}  # noqa: E731
    assert P.choose({"P0": r(0.5, 0.0), "P1": r(0.7, 0.01), "P2": r(0.9, 0.03)}, prompts) == "P1"      # P2 is over the cap
    assert P.choose({"P0": r(0.5, 0.0), "P1": r(0.7, 0.02), "P2": r(0.7, 0.02)}, prompts) == "P1"      # cap is inclusive; tie to shorter
    assert P.choose({"P0": r(0.5, 0.03), "P1": r(0.7, 0.05), "P2": r(0.9, 0.04)}, prompts) is None


def test_gate_needs_all_four_criteria():
    ok_c, ok_d = {"recall": 0.80, "false_alarm": 0.01}, {"recall": 0.75, "false_alarm": 0.01}
    assert P.judge(ok_c, ok_d)["gate_pass"]
    assert not P.judge({**ok_c, "recall": 0.74}, ok_d)["G2"]
    assert not P.judge(ok_c, {**ok_d, "recall": 0.69})["G3"] and not P.judge(ok_c, {**ok_d, "recall": 0.69})["gate_pass"]
    assert P.judge(ok_c, {**ok_d, "recall": 0.70})["G3"]
    assert not P.judge({**ok_c, "false_alarm": 0.021}, ok_d)["G4"] and not P.judge(ok_c, {**ok_d, "false_alarm": 0.021})["G4"]
    assert not P.judge({"recall": 0.80, "false_alarm": 0.30}, ok_d)["G1"]   # too many false alarms: kept labels not clean enough


def test_stage_two_refuses_unless_the_gate_passed(tmp_path):
    f = tmp_path / "gate.json"
    with pytest.raises(SystemExit):
        P.load_chosen(f)
    f.write_text(json.dumps({"chosen": "P1", "verdict": {"gate_pass": False}}))
    with pytest.raises(SystemExit):
        P.load_chosen(f)
    f.write_text(json.dumps({"chosen": None, "verdict": {"gate_pass": False, "reason": "none"}}))
    with pytest.raises(SystemExit):
        P.load_chosen(f)
    f.write_text(json.dumps({"chosen": "P2", "verdict": {"gate_pass": True}}))
    assert P.load_chosen(f) == "P2"
