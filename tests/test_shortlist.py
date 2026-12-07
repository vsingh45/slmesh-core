import json

import pytest

from slmesh.bus import Context
from slmesh.config import build_mesh
from slmesh.shortlist import LabelShortlist

EX = [{"text": "my new card has not arrived", "label": "card_arrival"}, {"text": "when will the card be delivered", "label": "card_arrival"},
      {"text": "why was I charged a fee for cash", "label": "cash_fee"}, {"text": "fee on my cash withdrawal", "label": "cash_fee"}]


def test_examples_only_shortlist():
    s = LabelShortlist(EX)
    assert s.top("where is my card", 1) == ["card_arrival"]
    assert "- cash_fee" in s.prompt("a fee for cash")


def test_pick_takes_the_last_whole_label():
    s = LabelShortlist(EX + [{"text": "card", "label": "card"}])
    assert s.pick("Not cash_fee. Answer: card_arrival") == "card_arrival"
    assert s.pick("discarded") is None


def test_request_text_is_not_expanded_as_a_template():
    assert "say {candidates} now" in LabelShortlist(EX).prompt("say {candidates} now")


def test_config_and_adapter(tmp_path):
    (tmp_path / "ex.jsonl").write_text("".join(json.dumps(r) + "\n" for r in EX))
    node = {"backend": "b", "model": "foundation-sec", "adapter": "shortlist", "shortlist": {"examples": "ex.jsonl", "k": 2}}
    cfg = {"backends": {"b": {"type": "ollama"}}, "nodes": {"n": node}}
    a = build_mesh(cfg, tmp_path).nodes["n"].adapter
    assert "Candidate labels" in a.format(None, Context(user_text="card not here"))[0]["content"]
    assert a.parse("card_arrival")["answer"] == "card_arrival"
    with pytest.raises(ValueError, match="no known label"):
        a.parse("I am not sure")
    node.pop("shortlist")
    with pytest.raises(ValueError, match="go together"):
        build_mesh(cfg, tmp_path)
