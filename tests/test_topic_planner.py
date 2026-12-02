"""slmesh/planner/topic.py: the topic planner chooses the route by topic, before any model is called."""
import json
from pathlib import Path

import pytest

from slmesh.bus import Context
from slmesh.config import load_mesh
from slmesh.planner import TopicPlanner, make_planner

ROOT = Path(__file__).resolve().parent.parent


def tiny_model(path: Path) -> Path:
    path.write_text(json.dumps({"type": "tfidf-lr", "version": 1, "classes": ["benign", "scam"], "ngram_range": [1, 1],
                                "lowercase": True, "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b",
                                "vocab": {"phishing": 0, "lasagna": 1}, "idf": [1.0, 1.0], "coef": [8.0, -8.0], "intercept": -1.0}))
    return path


def test_routes_by_topic_and_records_the_probability(tmp_path):
    p = TopicPlanner(tiny_model(tmp_path / "m.json"))
    hit, miss = Context(user_text="is this phishing?"), Context(user_text="a lasagna recipe please")
    assert p.choose(hit) == "sec" and p.choose(miss) == "small"
    assert hit.meta["topic_p"] > 0.5 > miss.meta["topic_p"]
    assert p.choose(Context(user_text="nothing known here")) == "small"       # no known word: intercept only, p < 0.5


def test_threshold_and_routes_are_validated(tmp_path):
    m = tiny_model(tmp_path / "m.json")
    assert TopicPlanner(m, threshold=0.99, hit="big").choose(Context(user_text="phishing")) == "big"     # p is 0.9991
    assert TopicPlanner(m, threshold=0.9999, hit="big").choose(Context(user_text="phishing")) == "small"  # above p
    with pytest.raises(ValueError):
        TopicPlanner(m, hit="nowhere")
    with pytest.raises(ValueError):
        TopicPlanner(m, threshold=1.0)


def test_factory_builds_it_from_a_spec(tmp_path):
    p = make_planner({"type": "topic", "model": str(tiny_model(tmp_path / "m.json")), "threshold": 0.6, "miss": "cascade"})
    assert p.name == "topic" and p.threshold == 0.6 and p.choose(Context(user_text="lasagna")) == "cascade"


def test_the_shipped_topic_mesh_loads_with_its_model_relative_to_the_mesh_file():
    mesh = load_mesh(ROOT / "examples" / "security-routing" / "mesh.topic.yaml")
    assert mesh.planner.name == "topic"
    ctx = Context(user_text="Is this email a phishing attempt?")
    assert mesh.planner.choose(ctx) in ("sec", "small") and "topic_p" in ctx.meta


def test_the_second_shipped_topic_mesh_loads_its_own_model():
    mesh = load_mesh(ROOT / "examples" / "security-routing" / "mesh.topic2.yaml")
    ctx = Context(user_text="Someone keeps sending me MFA push requests")
    assert mesh.planner.name == "topic" and mesh.planner.choose(ctx) in ("sec", "small")
