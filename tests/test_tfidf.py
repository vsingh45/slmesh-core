"""TF-IDF + logistic regression node: numpy inference must match scikit-learn exactly."""
import json

import pytest

from slmesh.bus import Context
from slmesh.config import build_mesh
from slmesh.backends.tfidf import TfidfLRBackend
from slmesh.nodes.adapters import TfidfClassifier
from slmesh.types import Step

TEXTS = ["urgent verify your bank account now http://x.co", "claim your free prize today",
         "lunch at noon tomorrow?", "see you at the gym later", "your parcel fee is due pay now",
         "can you send me the notes from class"]
LABELS = [1, 1, 0, 0, 1, 0]


def export(vec, lr):
    return {"type": "tfidf-lr", "version": 1, "classes": ["benign", "scam"],
            "ngram_range": list(vec.ngram_range), "lowercase": True, "sublinear_tf": True,
            "token_pattern": vec.token_pattern, "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
            "idf": vec.idf_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


@pytest.fixture
def model_path(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    lr = LogisticRegression(C=10, max_iter=1000).fit(vec.fit_transform(TEXTS), LABELS)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(export(vec, lr)))
    return p, vec, lr


def test_numpy_inference_matches_sklearn(model_path):
    path, vec, lr = model_path
    be = TfidfLRBackend(path)
    for t in TEXTS + ["verify prize now", "totally unseen words zzz qqq", ""]:
        want = float(lr.predict_proba(vec.transform([t]))[0, 1])
        assert be.prob_positive(t) == pytest.approx(want, abs=1e-9)


def test_backend_replies_in_classifier_json_and_adapter_parses(model_path):
    be = TfidfLRBackend(model_path[0])
    ad = TfidfClassifier()
    msgs = ad.format(Step("classify", "x"), Context("urgent verify your bank account now"))
    out = ad.parse(be.chat("m", msgs).text)
    assert out["label"] == "scam" and 0.5 <= out["confidence"] <= 1.0
    out = ad.parse(be.chat("m", ad.format(Step("classify", "x"), Context("lunch at noon tomorrow?"))).text)
    assert out["label"] == "benign"


def test_tfidf_node_loads_from_mesh_config(model_path):
    model_path = model_path[0]
    cfg = {"backends": {"lr": {"type": "tfidf-lr", "path": model_path.name}},
           "nodes": {"classify": {"model": "tfidf-lr", "backend": "lr", "adapter": "tfidf_lr", "card": "tfidf-lr"}},
           "post": []}
    mesh = build_mesh(cfg, model_path.parent, planner_override="fixed:small")
    trace, _ = mesh.run("claim your free prize today")
    assert trace.verdict == "scam" and trace.cost == pytest.approx(0.05)


def test_tfidf_adapter_rejects_garbage():
    with pytest.raises(ValueError):
        TfidfClassifier().parse("hello")
