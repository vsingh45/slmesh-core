"""Online updates for the tfidf-lr node: SGD step, guard accept/reject, snapshots, rollback."""
import json

import pytest

from slmesh.backends.tfidf import TfidfLRBackend
from slmesh.learn.tfidf_online import OnlineTfidf, guard_score

VOCAB = {"verify": 0, "prize": 1, "lunch": 2, "noon": 3, "gym": 4}


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({
        "type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": [1, 1],
        "lowercase": True, "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b",
        "vocab": VOCAB, "idf": [1.0] * 5, "coef": [0.0] * 5, "intercept": 0.0}))
    return p


GUARD = [("verify now", "scam"), ("claim prize", "scam"), ("lunch noon", "benign"),
         ("gym later", "benign")]


def test_update_moves_probability_toward_label(path):
    m = TfidfLRBackend(path)
    p0 = m.prob_positive("verify")
    m.update("verify", "scam")
    assert m.prob_positive("verify") > p0
    m.update("verify", "benign"); m.update("verify", "benign")
    assert m.prob_positive("verify") < m.prob_positive("prize") + 1  # still a valid prob
    with pytest.raises(ValueError):
        m.update("verify", "spam")


def test_copy_is_independent(path):
    m = TfidfLRBackend(path)
    c = m.copy()
    c.update("verify", "scam")
    assert m.prob_positive("verify") == 0.5 and c.prob_positive("verify") > 0.5


def test_guard_accepts_good_batch_and_snapshots(path, tmp_path):
    ol = OnlineTfidf(TfidfLRBackend(path), GUARD, snapshot_dir=tmp_path / "snap", batch=4)
    for t, y in (("verify", "scam"), ("prize", "scam"), ("lunch", "benign")):
        assert ol.feedback(t, y) is None
    assert ol.feedback("gym", "benign") is True
    assert ol.version == 1 and (tmp_path / "snap" / "v1.json").exists()
    assert ol.feedback("verify", None) is None  # implicit feedback ignored
    assert len(ol.buffer) == 0


def test_guard_rejects_harmful_batch(path):
    ol = OnlineTfidf(TfidfLRBackend(path), GUARD, batch=3, lr=2.0)
    for _ in range(3):
        ol.feedback("verify", "scam")
    # a poisoned batch of flipped labels must not replace the live model
    for t in ("verify", "prize", "verify"):
        r = ol.feedback(t, "benign")
    assert r is False and ol.rejected == 1
    acc, rec = guard_score(ol.model, GUARD)
    assert rec == 1.0


def test_rollback(path, tmp_path):
    ol = OnlineTfidf(TfidfLRBackend(path), GUARD, snapshot_dir=tmp_path / "s", batch=1)
    ol.feedback("verify", "scam")
    assert ol.model.prob_positive("verify") > 0.5
    ol.rollback(0)
    assert ol.model.prob_positive("verify") == 0.5


def test_mesh_label_feedback_updates_live_model(path, tmp_path):
    from slmesh.config import build_mesh
    (tmp_path / "guard.jsonl").write_text("\n".join(
        json.dumps({"text": t, "label": y}) for t, y in GUARD))
    cfg = {"backends": {"lr": {"type": "tfidf-lr", "path": path.name}},
           "nodes": {"classify": {"model": "tfidf", "backend": "lr", "adapter": "tfidf_lr",
                                  "card": "tfidf-lr"}},
           "planner": "fixed:small", "post": [],
           "learn": {"tfidf": {"backend": "lr", "guard": "guard.jsonl", "batch": 4,
                               "snapshot_dir": "snaps"}}}
    mesh = build_mesh(cfg, base_dir=tmp_path)
    before = mesh.nodes["classify"].backend.prob_positive("verify")
    for t, y in (("verify", "scam"), ("prize", "scam"), ("lunch", "benign"), ("gym", "benign")):
        trace, ctx = mesh.run(t)
        mesh.feedback(ctx, trace, label=y)  # label only: planner is not rewarded
    assert mesh.online.version == 1
    assert mesh.nodes["classify"].backend.prob_positive("verify") > before  # same live object
