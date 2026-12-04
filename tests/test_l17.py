"""Block L17 script (research/l17.py): the two prompt forms, disjoint splits, the threshold rule, routing criteria and scoring.
No model is run and nothing is trained."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "scripts")]
import l17 as L  # noqa: E402

TEMPLATE = "Map the CVE. CVE Description: old text "


def test_half_the_items_use_each_prompt_form():
    rows = [{"id": f"CVE-{i}", "description": f"flaw {i}", "cwe": "CWE-79"} for i in range(10)]
    out = L.two_forms(rows, TEMPLATE)
    assert [r["form"] for r in out] == ["rcm"] * 5 + ["plain"] * 5
    assert out[0]["prompt"] == "Map the CVE. CVE Description: flaw 0 " and out[0]["bare"] == "flaw 0"
    assert out[-1]["prompt"] == L.PLAIN + "flaw 9" and "Map the CVE" not in out[-1]["prompt"]


def test_splits_are_disjoint_reproducible_and_refuse_a_short_pool():
    a = L.split_rows(list(range(100)), (50, 20, 10))
    assert [len(x) for x in a] == [50, 20, 10] and len({v for x in a for v in x}) == 80
    assert a == L.split_rows(list(range(100)), (50, 20, 10))
    with pytest.raises(ValueError):
        L.split_rows([1, 2], (2, 1))


def test_used_and_repeated_texts_are_removed():
    assert L.unused(["A  b", "a B", "c", "d"], {"c"}) == ["A  b", "d"]


def test_the_threshold_is_the_lowest_that_meets_the_dev_limit():
    neg = [0.9] + [0.305] * 2 + [0.1] * 97
    assert L.choose_threshold(neg) == 0.31
    assert L.choose_threshold([0.999] * 10) is None


def test_routing_needs_both_forms_and_every_source():
    ok = L.routing_verdict({"rcm": 1.0, "plain": 0.96}, {"a": (1, 100), "b": (0, 100)})
    assert ok["met"]
    assert not L.routing_verdict({"rcm": 1.0, "plain": 0.94}, {"a": (0, 100)})["met"]
    one_bad_source = L.routing_verdict({"rcm": 1.0, "plain": 1.0}, {"a": (6, 100), "b": (0, 900)})
    assert one_bad_source["R2"]["share"] <= 0.02 and not one_bad_source["met"]


def test_scoring_compares_the_models_and_the_routed_mesh():
    items = [{"id": f"i{k}", "gt": "CWE-79", "form": "rcm" if k < 100 else "plain"} for k in range(200)]
    cisco = {i["id"]: "CWE-79" for i in items}
    qwen = {i["id"]: ("CWE-79" if k % 2 else "CWE-20") for k, i in enumerate(items)}
    out = L.score_models(items, cisco, qwen, {i["id"] for i in items[:100]})
    assert out["accuracy"] == {"cisco": 1.0, "qwen": 0.5, "routed_mesh": 0.75} and out["A"]["passed"]


def test_no_model_is_run_when_routing_failed(tmp_path, monkeypatch):
    f = tmp_path / "r.json"
    f.write_text('{"met": false}')
    monkeypatch.setattr(L, "ROUTE_RESULT", f)
    with pytest.raises(SystemExit, match="no model is run"):
        L.answers("cisco")
