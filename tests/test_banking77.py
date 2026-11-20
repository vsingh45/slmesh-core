"""Banking77 derived splits: held-out intents never reach training; guard is big enough and two-class."""
import json
from pathlib import Path

import pytest

D = Path(__file__).resolve().parent.parent / "research" / "data" / "banking77_v1"
pytestmark = pytest.mark.skipif(not (D / "banking77_v1_manifest.json").exists(), reason="run research/make_banking77.py")


def rows(name):
    return [json.loads(l) for l in open(D / f"security_{name}.jsonl")]


def test_heldout_intents_not_in_train_guard_or_test():
    held = set(json.loads((D / "banking77_v1_manifest.json").read_text())["heldout_intents"])
    for name in ("train", "guard", "test"):
        assert not held & {r["intent"] for r in rows(name)}
    assert held == {r["intent"] for r in rows("test_heldout_intent")}


def test_guard_and_text_disjointness():
    g = {r["text"] for r in rows("guard")}
    assert len(g) >= 100 and {r["label"] for r in rows("guard")} == {"security", "other"}
    assert not g & {r["text"] for r in rows("train")}
    assert not {r["text"] for r in rows("test")} & {r["text"] for r in rows("train")}


def test_official_test_untouched_in_multiclass():
    assert len(list(open(D / "multiclass_test.jsonl"))) >= 3079
