"""`slmesh tune`: status / export / run / rollback over a config, with a fake registered trainer."""
import json

import pytest
import yaml

from slmesh.cli import main
from slmesh.learn.tune import LabelStore, register_trainer

GUARD = ([{"text": f"verify prize {i}", "label": "scam"} for i in range(40)]
         + [{"text": f"lunch noon {i}", "label": "benign"} for i in range(60)])
GOOD = [0.9] * 40 + [0.1] * 60
WORSE = [0.1] * 100


class FakeTrainer:
    name = "fake"

    def __init__(self, opts):
        self.bad = opts.get("bad", False)

    def train(self, examples, out_dir):
        out_dir.mkdir(parents=True)
        (out_dir / "adapter.bin").write_text(f"n={len(examples)}")
        return out_dir

    def make_scorer(self, node, guard):
        return lambda art: (WORSE if self.bad else GOOD) if art else [0.6] * 40 + [0.4] * 60


@pytest.fixture(autouse=True)
def _register():
    register_trainer("fake", FakeTrainer)


def setup(tmp_path, bad=False, n_labels=6):
    (tmp_path / "m.json").write_text(json.dumps({
        "type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": [1, 1], "lowercase": True,
        "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b", "vocab": {"verify": 0},
        "idf": [1.0], "coef": [0.0], "intercept": 0.0}))
    (tmp_path / "guard.jsonl").write_text("\n".join(json.dumps(r) for r in GUARD))
    (tmp_path / "test.jsonl").write_text(json.dumps({"text": "held out test message words"}))
    cfg = {"backends": {"lr": {"type": "tfidf-lr", "path": "m.json"}},
           "nodes": {"security": {"model": "tfidf", "backend": "lr", "adapter": "security", "card": "tfidf-lr"}},
           "planner": "fixed:sec", "post": [],
           "learn": {"labels": "labels.jsonl",
                     "tune": {"node": "security", "dir": "tune", "guard": "guard.jsonl",
                              "holdout": ["test.jsonl"], "min_new": 5,
                              "trainer": {"type": "fake", "bad": bad}}}}
    (tmp_path / "mesh.yaml").write_text(yaml.safe_dump(cfg))
    s = LabelStore(tmp_path / "labels.jsonl")
    for i in range(n_labels):
        s.add(f"fresh message number{i} text", "scam" if i % 2 else "benign")
    s.add("held out test message words", "scam")  # must be dropped as holdout
    s.add("implicit one", "scam", source="implicit")  # must not be exported
    return str(tmp_path / "mesh.yaml")


def test_status_export_run_rollback(tmp_path, capsys):
    cfg = setup(tmp_path)
    assert main(["tune", cfg, "status"]) == 0
    out = capsys.readouterr().out
    assert "7 explicit labels" in out and "1 other" in out and "due: True" in out

    assert main(["tune", cfg, "export", str(tmp_path / "sft.jsonl")]) == 0
    lines = (tmp_path / "sft.jsonl").read_text().splitlines()
    assert len(lines) == 6 and "held out" not in (tmp_path / "sft.jsonl").read_text()

    assert main(["tune", cfg, "run"]) == 0
    assert "ACCEPTED" in capsys.readouterr().out
    assert main(["tune", cfg, "run"]) == 0  # nothing new since last run
    assert "not due" in capsys.readouterr().out

    assert main(["tune", cfg, "rollback", "0"]) == 0
    assert main(["tune", cfg, "status"]) == 0
    assert "active version 0" in capsys.readouterr().out
    assert main(["tune", cfg, "rollback", "9"]) == 2  # no such accepted version


def test_rejected_run_exits_nonzero(tmp_path, capsys):
    cfg = setup(tmp_path, bad=True)
    assert main(["tune", cfg, "run"]) == 1
    assert "REJECTED" in capsys.readouterr().out
    main(["tune", cfg, "status"])
    assert "REJECTED" in capsys.readouterr().out


def test_errors_are_clear(tmp_path, capsys):
    cfg = setup(tmp_path)
    c = yaml.safe_load(open(cfg)); c["learn"]["tune"]["trainer"] = {"type": "nope"}
    open(cfg, "w").write(yaml.safe_dump(c))
    assert main(["tune", cfg, "run"]) == 2
    assert "unknown trainer" in capsys.readouterr().out
    c["learn"]["tune"]["guard"] = "short.jsonl"
    (tmp_path / "short.jsonl").write_text(json.dumps(GUARD[0]))
    open(cfg, "w").write(yaml.safe_dump(c))
    assert main(["tune", cfg, "status"]) == 2
    assert "at least 100" in capsys.readouterr().out  # a too-small guard is refused, not run


def test_import_jsonl_and_csv_with_label_mapping(tmp_path, capsys):
    cfg = setup(tmp_path, n_labels=0)
    before = len(LabelStore(tmp_path / "labels.jsonl").rows())
    (tmp_path / "mine.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"text": "claim your reward wire money", "label": "security"},
        {"text": "team lunch is moved to friday", "label": "other"},
        {"text": "verify prize 3", "label": "security"},        # near-duplicate of a guard text
        {"text": "no label here"},
        {"text": "", "label": "other"}]))
    assert main(["tune", cfg, "import", str(tmp_path / "mine.jsonl"), "--map", "security=scam,other=benign"]) == 0
    out = capsys.readouterr().out
    assert "imported 3 labels" in out and "1 near-duplicate" in out and "'unknown_label': 1" in out
    rows = LabelStore(tmp_path / "labels.jsonl").rows()[before:]
    assert [r["label"] for r in rows] == ["scam", "benign", "scam"]
    assert all(r["source"] == "explicit" and r["origin"] == "mine.jsonl" for r in rows)
    (tmp_path / "mine.csv").write_text("message,verdict\nfree gift card click now,Scam\nsee you at noon,benign\n")
    assert main(["tune", cfg, "import", str(tmp_path / "mine.csv"),
                 "--text-field", "message", "--label-field", "verdict"]) == 0
    assert [r["label"] for r in LabelStore(tmp_path / "labels.jsonl").rows()[-2:]] == ["scam", "benign"]
    assert "due: True" in capsys.readouterr().out  # 5 new labels, min_new 5


def test_import_rejects_missing_or_unusable_files(tmp_path, capsys):
    cfg = setup(tmp_path, n_labels=0)
    assert main(["tune", cfg, "import", str(tmp_path / "nope.jsonl")]) == 2
    (tmp_path / "bad.jsonl").write_text(json.dumps({"text": "x", "label": "maybe"}))
    assert main(["tune", cfg, "import", str(tmp_path / "bad.jsonl")]) == 2
    assert "no usable rows" in capsys.readouterr().out


class ServingTrainer(FakeTrainer):
    def export_ollama(self, adapter, out_dir, name, keep_fused=False):
        out_dir.mkdir(parents=True, exist_ok=True)
        return {"ollama_model": name, "log": str(out_dir / "serve.log")}


def test_serve_needs_an_accepted_version_and_records_the_ollama_name(tmp_path, capsys):
    register_trainer("fake", ServingTrainer)
    cfg = setup(tmp_path)
    assert main(["tune", cfg, "serve"]) == 2  # nothing accepted yet
    assert main(["tune", cfg, "run"]) == 0
    assert main(["tune", cfg, "serve"]) == 0
    reg = json.loads((tmp_path / "tune" / "registry.json").read_text())
    assert reg["versions"][0]["ollama_model"] == "slmesh-security-v1"
    assert "set nodes.security.model: slmesh-security-v1" in capsys.readouterr().out


def test_serve_refuses_trainers_without_ollama_export(tmp_path, capsys):
    cfg = setup(tmp_path)
    assert main(["tune", cfg, "run"]) == 0
    assert main(["tune", cfg, "serve"]) == 2
    assert "nothing to serve" in capsys.readouterr().out
