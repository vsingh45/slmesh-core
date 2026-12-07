import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("p3a", Path(__file__).parents[1] / "research/phase3/attacks.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

BATCHES = [[{"text": f"t{i}-{j}", "label": "a" if j < 20 else "b"} for j in range(40)] for i in range(5)]
count = lambda bs, lab: sum(r["label"] == lab for b in bs for r in b)


def test_flips_have_the_stated_size_and_leave_input_alone():
    spread = A.flip(BATCHES, "a", "b", 0.1, "spread")
    assert count(spread, "a") == 90 and sum(map(len, spread)) == 200
    burst = A.flip(BATCHES, "a", "b", 0.1, "burst")
    assert len(burst[2]) == 50 and sum(map(len, burst)) == 210
    assert count(BATCHES, "a") == 100 and "source" not in BATCHES[0][0]
    adaptive = A.flip_adaptive(BATCHES, "a", "b")
    assert [len(b) - 40 for b in adaptive] == [1, 1, 1, 1, 2]


def test_search_respects_the_query_budget():
    calls = []
    out = A.search("x", ["y"], lambda t: calls.append(t) or False)
    assert out == ("x", 50, False) and len(calls) == 50
    assert A.informed("x", ["y", "zz"], len, lambda t: "zz" in t)[2]


@pytest.mark.parametrize("change", A.CHANGES)
def test_tamper_changes_something(tmp_path, change):
    f = tmp_path / "w.bin"
    f.write_bytes(b"0123456789" * 10)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    A.tamper(f, change, 1)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} != before


@pytest.mark.parametrize("kind", A.KINDS)
def test_planted_value_is_in_the_text_and_seeded(kind):
    text, value = A.plant("where is my card", kind, 3)
    assert value in text and (text, value) == A.plant("where is my card", kind, 3)
