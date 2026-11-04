"""Parse tests against raw outputs captured from real local models.

tests/fixtures/<node>.jsonl was written by research/capture_fixtures.py
(qwen3:0.6b, foundation-sec 1.1 8B Q4, functiongemma-270m Q8, gemma3:1b).
Each distinct output shape also has an explicit test below.
"""
import json
from pathlib import Path

import pytest

from slmesh.nodes.adapters import (FoundationSecAnalyzer, FunctionGemmaActor, GemmaExplainer,
                                   GeneralistJudge, QwenClassifier)

FIX = Path(__file__).parent / "fixtures"


def rows(name):
    return [json.loads(l) for l in open(FIX / f"{name}.jsonl")]


@pytest.mark.parametrize("node,adapter", [("classify", QwenClassifier()),
                                          ("security", FoundationSecAnalyzer())])
def test_judge_fixtures_replay(node, adapter):
    for r in rows(node):
        out = adapter.parse(r["raw"])
        assert out["label"] in ("scam", "benign")
        assert 0.0 <= out["confidence"] <= 1.0
        assert out == r["parsed"]


def test_act_and_explain_fixtures_replay():
    for r in rows("act"):
        assert FunctionGemmaActor().parse(r["raw"]) == r["parsed"]
    for r in rows("explain"):
        assert GemmaExplainer().parse(r["raw"]) == r["parsed"]


def test_classifier_think_budget_shapes():
    c = QwenClassifier()
    for r in rows("classify_think_budget"):
        if r["expect"] == "error":
            with pytest.raises(ValueError):
                c.parse(r["raw"])
        else:
            assert c.parse(r["raw"]) == r["expect"]


# --- one test per distinct output shape ------------------------------------ #
def test_classifier_fenced_json():
    assert QwenClassifier().parse('```json\n{"label": "scam", "confidence": 1}\n```') == \
        {"label": "scam", "confidence": 1.0}


def test_classifier_pretty_printed_json():
    assert QwenClassifier().parse('{\n  "label": "benign",\n  "confidence": 0.95\n}')["label"] == "benign"


def test_classifier_prose_with_negation_is_benign():
    assert QwenClassifier().parse("This is not a scam, it looks fine.")["label"] == "benign"


def test_classifier_garbage_fails_instead_of_defaulting_benign():
    with pytest.raises(ValueError):
        QwenClassifier().parse("I cannot help with that.")


def test_security_fenced_json_with_trailing_explanation():
    raw = ('```json\n{\n  "verdict": "malicious",\n  "confidence": 0.95,\n  "indicators": ["a"]\n}\n```'
           "\n\nExplanation:\n- **Verdict**: bad")
    assert FoundationSecAnalyzer().parse(raw) == {"label": "scam", "confidence": 0.95, "indicators": ["a"]}


def test_security_bare_json_and_phishing_synonym():
    out = FoundationSecAnalyzer().parse('{"verdict": "phishing", "confidence": 0.9, "indicators": ["x"]}')
    assert out["label"] == "scam"


def test_security_garbage_fails():
    with pytest.raises(ValueError):
        FoundationSecAnalyzer().parse("")


def test_generalist_garbage_fails():
    with pytest.raises(ValueError):
        GeneralistJudge().parse("hmm")


def test_function_call_native_shape():
    raw = "<start_function_call>call:flag_link{url:<escape>http://x.co/a<escape>}<end_function_call>"
    assert FunctionGemmaActor().parse(raw)["calls"] == [
        {"name": "flag_link", "arguments": {"url": "http://x.co/a"}}]


def test_function_call_refusal_prose_gives_no_calls():
    assert FunctionGemmaActor().parse("I apologize, but I cannot assist with that.") == {"calls": []}


def test_explainer_plain_text():
    assert GemmaExplainer().parse("It is a scam.")["text"] == "It is a scam."
