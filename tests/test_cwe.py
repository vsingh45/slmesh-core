import json

import pytest

from slmesh.bus import Context
from slmesh.config import build_mesh
from slmesh.cwe import CweShortlist
from slmesh.nodes.adapters import SecurityWeakness

DEFS = {"CWE-79": {"name": "Cross-site Scripting", "desc": "The product does not neutralize user input placed in a web page."},
        "CWE-89": {"name": "SQL Injection", "desc": "The product builds an SQL command from user input without neutralizing it."},
        "CWE-476": {"name": "NULL Pointer Dereference", "desc": "The product dereferences a pointer that is NULL."}}
EX = [{"description": "script injected into the page through the name parameter", "cwe": "CWE-79"},
      {"description": "the id parameter reaches an SQL query unescaped", "cwe": "CWE-89"}]


def test_bundled_definitions_load():
    s = CweShortlist(EX)
    assert len(s.defs) > 900 and "CWE-79" in s.defs


def test_ranks_by_definition_and_examples():
    s = CweShortlist(EX, DEFS)
    assert s.top("a NULL pointer is dereferenced in the parser", 1) == ["CWE-476"]
    assert s.top("the id parameter is placed into an SQL query", 1) == ["CWE-89"]


def test_prompt_lists_candidates_with_definitions():
    s = CweShortlist(EX, DEFS)
    p = s.prompt("a NULL pointer is dereferenced", k=2)
    assert "CVE description: a NULL pointer is dereferenced" in p and "CWE-476 NULL Pointer Dereference: The product dereferences" in p
    assert p.rstrip().endswith("contains only the CWE ID.")


def test_adapter_uses_prompt_only_with_shortlist():
    ctx = Context(user_text="a NULL pointer is dereferenced")
    plain = SecurityWeakness().format(None, ctx)
    assert plain == [{"role": "user", "content": "a NULL pointer is dereferenced"}]
    withdef = SecurityWeakness(CweShortlist(EX, DEFS)).format(None, ctx)
    assert "Candidate CWEs" in withdef[0]["content"]
    assert SecurityWeakness().parse("It is CWE-476") ["answer"] == "CWE-476"


def test_config_wiring(tmp_path):
    (tmp_path / "ex.jsonl").write_text("".join(json.dumps(r) + "\n" for r in EX))
    cfg = {"backends": {"b": {"type": "ollama"}},
           "nodes": {"sec": {"backend": "b", "model": "foundation-sec", "adapter": "security_cwe", "cwe_examples": "ex.jsonl"}}}
    mesh = build_mesh(cfg, tmp_path)
    assert mesh.nodes["sec"].adapter.shortlist is not None
    cfg["nodes"]["sec"]["adapter"] = "answer"
    with pytest.raises(ValueError, match="cwe_examples"):
        build_mesh(cfg, tmp_path)
