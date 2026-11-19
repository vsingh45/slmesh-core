"""Task-agnostic tuning pipeline, tested with a fake trainer (no ML dependencies)."""
import json

import pytest
import yaml

from slmesh.config import build_mesh, make_lock
from slmesh.learn.guard import Guard
from slmesh.learn.tune import LabelStore, Tuner, export_sft, lock_entry

CFG = {"backends": {"lr": {"type": "tfidf-lr", "path": "m.json"}},
       "nodes": {"classify": {"model": "tfidf", "backend": "lr", "adapter": "tfidf_lr", "card": "tfidf-lr"},
                 "security": {"model": "foundation-sec-test", "backend": "lr", "adapter": "security",
                              "card": "tfidf-lr"},
                 "act": {"model": "tfidf", "backend": "lr", "adapter": "function_call", "card": "tfidf-lr"}},
       "planner": "fixed:small", "post": []}

GUARD_ITEMS = ([(f"verify prize {i}", "scam") for i in range(40)]
               + [(f"lunch noon {i}", "benign") for i in range(60)])
GUARD = Guard(GUARD_ITEMS)
GOOD = [0.9 if y == "scam" else 0.1 for _, y in GUARD_ITEMS]
OK = [0.6 if y == "scam" else 0.4 for _, y in GUARD_ITEMS]
MISSES = [0.1] * 40 + [0.1] * 60  # every scam missed


@pytest.fixture
def mesh(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({
        "type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": [1, 1], "lowercase": True,
        "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b", "vocab": {"verify": 0},
        "idf": [1.0], "coef": [0.0], "intercept": 0.0}))
    return build_mesh(CFG, base_dir=tmp_path)


class FakeTrainer:
    name = "fake"

    def train(self, examples, out_dir):
        out_dir.mkdir(parents=True)
        (out_dir / "adapter.bin").write_text(f"n={len(examples)}")
        return out_dir


def test_label_store_roundtrip_and_validation(tmp_path):
    s = LabelStore(tmp_path / "labels.jsonl")
    assert s.rows() == []
    s.add("hello", "benign")
    assert s.rows()[0]["text"] == "hello" and s.rows()[0]["source"] == "explicit"
    with pytest.raises(ValueError):
        s.add("x", "maybe")


def test_export_is_explicit_only_deduped_and_holdout_filtered(mesh):
    rows = [{"text": "alpha beta gamma", "label": "scam"},
            {"text": "alpha beta gamma", "label": "benign"},            # latest label wins
            {"text": "implicit only", "label": "scam", "source": "implicit"},
            {"text": "Verify prize 12!", "label": "scam"},           # near-dup of a guard text
            {"text": "secret test message words here", "label": "scam"},  # equals a test text
            {"text": "fresh unrelated sentence", "label": "benign"}]
    ex = export_sft(mesh.nodes["security"], rows,
                    holdout=list(GUARD.texts) + ["secret test message words here"])
    comp = {json.loads(e["completion"])["label"] for e in ex}
    texts = [e["messages"][-1]["content"] for e in ex]
    assert len(ex) == 2 and comp == {"benign"}
    assert any("alpha beta gamma" in t for t in texts) and any("fresh unrelated" in t for t in texts)
    assert not any("implicit only" in t or "secret test" in t or "verify prize" in t for t in texts)
    with pytest.raises(NotImplementedError):
        export_sft(mesh.nodes["act"], rows)


def make_tuner(mesh, tmp_path, scorer, **kw):
    store = LabelStore(tmp_path / "labels.jsonl")
    for i in range(6):
        store.add(f"fresh message number{i} text", "scam" if i % 2 else "benign")
    return Tuner(mesh.nodes["security"], FakeTrainer(), store, scorer, GUARD, tmp_path / "tune",
                 min_new=5, **kw), store


def test_accept_registers_version_and_pins_hashes(mesh, tmp_path):
    t, _ = make_tuner(mesh, tmp_path, lambda art: OK if art is None else GOOD)
    assert t.due()
    e = t.tune()
    assert e["accepted"] and t.active == 1 and e["n_examples"] == 6
    assert not t.due()
    lk = lock_entry(tmp_path / "tune")
    assert lk["active"] == 1 and lk["base_model"] == "foundation-sec-test" and lk["adapter"] == "security"
    assert lk["guard_sha"] == GUARD.sha
    assert all(lk[k] for k in ("adapters_sha", "train_data_sha", "artifact_sha"))


def test_reject_keeps_old_version(mesh, tmp_path):
    t, _ = make_tuner(mesh, tmp_path, lambda art: GOOD if art is None else MISSES)
    e = t.tune()
    assert not e["accepted"] and t.active == 0
    assert lock_entry(tmp_path / "tune") == {"active": 0}
    with pytest.raises(ValueError):
        t.rollback(1)  # a rejected version can never be activated


def test_rollback_to_accepted_version(mesh, tmp_path):
    t, store = make_tuner(mesh, tmp_path, lambda art: GOOD)
    t.tune()
    for i in range(6, 12):
        store.add(f"fresh message number{i} text", "scam")
    assert t.due() and t.tune()["accepted"] and t.active == 2
    t.rollback(1)
    assert t.active == 1
    t.rollback(0)
    assert t.active == 0


def test_mesh_feedback_logs_explicit_labels_and_lock_includes_tuned(mesh, tmp_path):
    cfg = dict(CFG, learn={"labels": "labels.jsonl", "tune": {"node": "security", "dir": "tune"}})
    (tmp_path / "mesh.yaml").write_text(yaml.safe_dump(cfg))
    m = build_mesh(cfg, base_dir=tmp_path)
    trace, ctx = m.run("verify now")
    m.feedback(ctx, trace, reward=1.0)  # reward only: nothing logged as a label
    assert m.labels.rows() == []
    m.feedback(ctx, trace, label="scam")
    assert m.labels.rows()[0]["label"] == "scam"
    t = Tuner(m.nodes["security"], FakeTrainer(), m.labels, lambda a: GOOD, GUARD, tmp_path / "tune", min_new=1)
    t.tune()
    assert make_lock(tmp_path / "mesh.yaml")["tuned"]["security"]["active"] == 1
