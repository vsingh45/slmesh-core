import json

import pytest

from slmesh.config import build_mesh

ROWS = [{"text": t, "label": lab} for lab, words in (("card", "card arrive delivery post"), ("fee", "fee charge cost cash"),
                                                       ("loan", "loan interest rate borrow"))
        for t in (f"{a} {b}" for a in words.split() for b in words.split() if a != b)]


def mesh(tmp_path, threshold):
    pytest.importorskip("sklearn")
    from slmesh.backends.tfidf_multi import train
    (tmp_path / "m.json").write_text(json.dumps(train(ROWS)))
    cfg = {"backends": {"lr": {"type": "tfidf-multi", "path": "m.json"}},
           "nodes": {"cheap": {"backend": "lr", "model": "tfidf", "adapter": "label", "card": "tfidf-lr"},
                     "strong": {"backend": "lr", "model": "tfidf", "adapter": "label", "card": "tfidf-lr"}},
           "planner": {"type": "cascade", "nodes": ["cheap", "strong"], "threshold": threshold}, "post": []}
    return build_mesh(cfg, tmp_path)


def test_confident_answer_stops_at_the_cheap_node(tmp_path):
    trace, _ = mesh(tmp_path, 0.5).run("loan interest rate")
    assert [s.node for s in trace.steps] == ["cheap"] and trace.answer == "loan" and trace.shape == "cascade"


def test_unsure_answer_goes_on(tmp_path):
    trace, _ = mesh(tmp_path, 1.01).run("card fee")
    assert [s.node for s in trace.steps] == ["cheap", "strong"] and trace.answer in ("card", "fee")


def test_bad_cascade_is_refused(tmp_path):
    from slmesh.planner import make_planner
    with pytest.raises(ValueError, match="at least two"):
        make_planner({"type": "cascade", "nodes": ["only"]})
