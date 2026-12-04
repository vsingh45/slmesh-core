"""Answer modes of the security node: the request goes through unchanged and the answer is a letter, a CWE id or a CVSS vector.
No model is run; the backend is a stub."""
import json
import sys
from pathlib import Path

import pytest

from slmesh.backends.base import Completion
from slmesh.bus import Context
from slmesh.config import build_mesh
from slmesh.nodes.adapters import make_adapter
from slmesh.types import Step

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import ctibench_l16 as C  # noqa: E402
import l16_answers as A  # noqa: E402

VECTOR = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"


def test_the_request_is_the_only_message():
    msgs = make_adapter("security_cwe").format(Step(node="security", task="security", payload={}), Context(user_text="CVE text"))
    assert msgs == [{"role": "user", "content": "CVE text"}]


@pytest.mark.parametrize("kind,raw,want", [("security_mcq", "B", "B"), ("security_mcq", "The answer is C.", "C"),
                                           ("security_cwe", "CWE-20 at first, then\nCWE-79", "CWE-79"),
                                           ("security_cvss", f"Reasoning.\n{VECTOR}", VECTOR)])
def test_answers_are_extracted(kind, raw, want):
    assert make_adapter(kind).parse(raw) == {"label": want, "answer": want, "confidence": 0.0}


@pytest.mark.parametrize("kind,raw", [("security_mcq", "I cannot tell"), ("security_cwe", "no weakness named"),
                                      ("security_cvss", "CVSS:3.1/AV:X/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")])
def test_an_unusable_answer_fails_the_step(kind, raw):
    with pytest.raises(ValueError):
        make_adapter(kind).parse(raw)


def test_a_mesh_returns_the_answer_and_skips_the_scam_follow_ups():
    seen = {}

    class Stub:
        def chat(self, model, messages, **kw):
            seen.update(kw, messages=messages)
            return Completion(text="CWE-89", latency_ms=1.0)

    mesh = build_mesh({"backends": {"sec": {"type": "openai"}},
                       "nodes": {"security": {"model": "m", "backend": "sec", "adapter": "security_cwe", "max_tokens": 512},
                                 "explain": {"model": "m", "backend": "sec", "adapter": "explain"}},
                       "planner": "rules", "post": ["explain"]})
    mesh.nodes["security"].backend = Stub()
    trace, _ = mesh.run("Which weakness is this?")
    assert trace.verdict == "CWE-89" and trace.answer == "CWE-89"
    assert [s.node for s in trace.steps] == ["security"]
    assert seen["max_tokens"] == 512 and seen["temperature"] == 0.0 and seen["messages"][0]["content"] == "Which weakness is this?"


@pytest.mark.skipif(not (A.WORK / "meta_cisco.json").exists(), reason="L16 answers not present")
def test_the_tool_parses_every_cached_cisco_answer_like_the_scorer():
    def scorer_cvss(raw):
        v = C.parse_vector(raw)
        return None if v is None else {k: v[k] for k in C.CVSS_FIELDS}

    def tool(kind, raw):
        try:
            return make_adapter(kind).parse(raw)["answer"]
        except ValueError:
            return None

    for task, kind in (("mcq", "security_mcq"), ("rcm", "security_cwe"), ("vsp", "security_cvss")):
        for line in open(A.WORK / f"cisco_{task}.jsonl"):
            raw = json.loads(line)["raw"]
            got = tool(kind, raw)
            if kind == "security_mcq":
                assert got == C.parse_letter(raw)
            elif kind == "security_cwe":
                assert got == C.parse_cwe(raw)
            else:
                assert (None if got is None else dict(p.split(":") for p in got.split("/")[1:])) == scorer_cvss(raw)
