"""Block L14 stage 0 helpers (research/cisco_gate_l14.py): sets, parsing, rates, the registered formula and the resumable cache."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import cisco_gate_l14 as G  # noqa: E402


def test_registered_formula_matches_the_numbers_in_the_plan():
    assert G.kept_precision(1.0, 1.0, q=0.2) == pytest.approx(0.1897, abs=1e-3)   # keeping everything: "no check", 19%
    assert G.kept_precision(0.985, 0.170) == pytest.approx(0.576, abs=1e-3)       # Cisco's SMS rates, 58%
    assert G.kept_precision(0.893, 1 - 0.9458) == pytest.approx(0.794, abs=1e-3)  # Qwen2.5-7B from M2, 79%
    assert G.kept_precision(0.0, 0.0) == 0.0


def test_rates_use_the_registered_parsing_and_count_unparsed_in_neither():
    labels = ["security"] * 4 + ["other"] * 4
    raw = ["security", "Security.", "other", "I think so", "security", "other", "OTHER", ""]
    r = G.rates(labels, [G.verdict(x) for x in raw])
    assert r["recall"] == 0.5 and r["false_alarm"] == 0.25 and r["unparsed"] == 2 and r["n_security"] == 4
    lo, hi = r["recall_ci95"]
    assert 0 < lo < 0.5 < hi < 1


def test_gate_needs_both_criteria():
    ok = {"recall": 0.9, "false_alarm": 0.03}
    assert G.judge(ok, {"recall": 0.5})["gate_pass"]
    assert not G.judge(ok, {"recall": 0.49})["gate_pass"]
    assert not G.judge({"recall": 0.985, "false_alarm": 0.170}, {"recall": 0.9})["gate_pass"]


def test_cache_resumes_without_asking_twice(tmp_path):
    asked = []

    def ask(text):
        asked.append(text)
        if text == "c" and len(asked) == 3:
            raise RuntimeError("crash")
        return "other"
    work = [("train:1", "a"), ("train:2", "b"), ("held:1", "c")]
    with pytest.raises(RuntimeError):
        G.answers(work, tmp_path / "c.jsonl", ask)
    got = G.answers(work, tmp_path / "c.jsonl", ask)
    assert asked == ["a", "b", "c", "c"] and sorted(got) == ["held:1", "train:1", "train:2"]


def test_sets_have_the_registered_sizes_and_do_not_overlap():
    pytest.importorskip("sklearn")
    from sklearn.model_selection import train_test_split
    train, held = G.rd(G.DATA / "security_train.jsonl"), G.rd(G.DATA / "security_test_heldout_intent.jsonl")
    s = G.split_sets(train, held)
    assert {k: len(v) for k, v in s.items()} == {"cold_start": 500, "gate": 1000, "stream_a": 4000, "unused_train": 2900,
                                                 "drift_stream": 618, "drift_test": 618}
    train_sets = s["cold_start"] + s["gate"] + s["stream_a"] + s["unused_train"]
    assert sorted(train_sets) == list(range(8400)) and sorted(s["drift_stream"] + s["drift_test"]) == list(range(1236))
    l7_cold, _ = train_test_split(list(range(8400)), train_size=500, random_state=0, stratify=[r["label"] for r in train])
    assert s["cold_start"] == l7_cold
    assert s == G.split_sets(train, held)                                         # deterministic
