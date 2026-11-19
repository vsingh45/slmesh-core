"""Label-token logprob confidence: real Ollama responses (fixture), backend plumbing, node override."""
import json
from pathlib import Path

import pytest

from slmesh.backends import http
from slmesh.backends.base import Completion
from slmesh.config import build_mesh
from slmesh.nodes.logprobs import label_probability

FIX = [json.loads(l) for l in open(Path(__file__).parent / "fixtures" / "ollama_logprobs.jsonl")]


@pytest.mark.parametrize("row", FIX)
def test_label_probability_matches_mlx_on_real_responses(row):
    # mlx_p_scam was computed independently from the model's logits by the MLX scorer
    assert label_probability(row["logprobs"]) == pytest.approx(row["mlx_p_scam"], abs=0.05)


def test_label_probability_edge_cases():
    assert label_probability(None) is None and label_probability([]) is None
    no_label = [{"token": "hello", "logprob": -0.1, "top_logprobs": []}]
    assert label_probability(no_label) is None
    split = [{"token": '{"label": "', "logprob": 0, "top_logprobs": []},
             {"token": "ben", "logprob": -0.1, "top_logprobs": [
                 {"token": "ben", "logprob": -0.1}, {"token": "scam", "logprob": -2.4}]}]
    p = label_probability(split)  # 'ben' is a prefix of 'benign'
    assert p == pytest.approx(0.0907 / (0.0907 + 0.9048), abs=1e-3)


def test_ollama_backend_requests_and_returns_logprobs(monkeypatch):
    seen = {}

    def fake_post(url, body, headers=None, timeout=120):
        seen.update(body)
        out = {"message": {"content": "x"}}
        if body.get("logprobs"):  # like the real server: only returned when asked for
            out["logprobs"] = FIX[0]["logprobs"]
        return out
    monkeypatch.setattr(http, "_post", fake_post)
    c = http.OllamaBackend().chat("m", [{"role": "user", "content": "hi"}], logprobs=5)
    assert seen["logprobs"] is True and seen["top_logprobs"] == 5 and c.logprobs == FIX[0]["logprobs"]
    seen.clear()
    assert http.OllamaBackend().chat("m", [{"role": "user", "content": "hi"}]).logprobs is None
    assert "logprobs" not in seen


def test_openai_backend_unwraps_logprobs(monkeypatch):
    def fake_post(url, body, headers=None, timeout=120):
        assert body["logprobs"] is True and body["top_logprobs"] == 3
        return {"choices": [{"message": {"content": "x"}, "logprobs": {"content": FIX[0]["logprobs"]}}]}
    monkeypatch.setattr(http, "_post", fake_post)
    c = http.OpenAICompatBackend().chat("m", [{"role": "user", "content": "hi"}], logprobs=3)
    assert c.logprobs == FIX[0]["logprobs"]


class StubBackend:
    def __init__(self, row, with_logprobs=True):
        self.row, self.with_logprobs, self.kw = row, with_logprobs, None

    def chat(self, model, messages, **kw):
        self.kw = kw
        return Completion(text=self.row["content"], latency_ms=1.0,
                          logprobs=self.row["logprobs"] if kw.get("logprobs") and self.with_logprobs else None)


def node_with(backend, confidence="logprobs"):
    cfg = {"backends": {"b": {"type": "tfidf-lr", "path": "m.json"}},
           "nodes": {"classify": {"model": "x", "backend": "b", "adapter": "classifier", "card": "qwen3-0.6b-sms-lora",
                                  "confidence": confidence}},
           "planner": "fixed:small", "post": []}
    return cfg, backend


@pytest.fixture
def mesh_factory(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({
        "type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": [1, 1], "lowercase": True,
        "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b", "vocab": {"a": 0}, "idf": [1.0],
        "coef": [0.0], "intercept": 0.0}))

    def make(row, confidence="logprobs", with_logprobs=True):
        cfg, _ = node_with(None, confidence)
        m = build_mesh(cfg, base_dir=tmp_path)
        stub = StubBackend(row, with_logprobs)
        m.nodes["classify"].backend = stub
        return m, stub
    return make


def test_node_replaces_stated_confidence_with_label_probability(mesh_factory):
    row = FIX[2]  # the least-confident real message: the model said 1.0, the logits say otherwise
    m, stub = mesh_factory(row)
    trace, _ = m.run(row["text"])
    out = trace.steps[0].output
    assert stub.kw["logprobs"] == 5 and out["confidence_source"] == "logprobs"
    assert out["stated_confidence"] == 1.0 and out["confidence"] < 0.7
    assert out["p_scam"] == pytest.approx(row["mlx_p_scam"], abs=0.05)
    assert out["label"] == ("scam" if out["p_scam"] >= 0.5 else "benign")


def test_node_default_is_unchanged_and_falls_back_without_logprobs(mesh_factory):
    m, stub = mesh_factory(FIX[0], confidence="stated")
    out = m.run(FIX[0]["text"])[0].steps[0].output
    assert "logprobs" not in stub.kw and out["confidence"] == 1.0 and "confidence_source" not in out
    m, _ = mesh_factory(FIX[0], with_logprobs=False)
    out = m.run(FIX[0]["text"])[0].steps[0].output
    assert out["confidence_source"] == "stated" and out["confidence"] == 1.0


def test_config_rejects_bad_confidence_settings(tmp_path, mesh_factory):
    mesh_factory(FIX[0])  # writes the model file the config points at
    cfg, _ = node_with(None, "vibes")
    with pytest.raises(ValueError, match="confidence"):
        build_mesh(cfg, base_dir=tmp_path)
    cfg, _ = node_with(None, "logprobs")
    cfg["nodes"]["classify"]["samples"] = 3
    with pytest.raises(ValueError, match="samples"):
        build_mesh(cfg, base_dir=tmp_path)
