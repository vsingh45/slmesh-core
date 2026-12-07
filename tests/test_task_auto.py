import json

import pytest
import yaml

from slmesh import cli
from slmesh.autorun import task

WORDS = {"card": "card arrive delivery post plastic envelope", "fee": "fee charge cost cash withdrawal extra",
         "loan": "loan interest rate borrow repay credit"}


def setup(tmp_path):
    pytest.importorskip("sklearn")
    rows = []
    for lab, words in WORDS.items():
        w = words.split()
        rows += [{"text": f"{a} {b} {c}", "label": lab} for a in w for b in w for c in w if len({a, b, c}) == 3]
    (tmp_path / "ex.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from slmesh.backends.tfidf_multi import train
    (tmp_path / "start.json").write_text(json.dumps(train(rows[::7])))
    cfg = {"backends": {"cheap": {"type": "tfidf-multi", "path": "start.json"}, "other": {"type": "tfidf-multi", "path": "start.json"}},
           "nodes": {"cheap": {"backend": "cheap", "model": "tfidf", "adapter": "label", "card": "tfidf-lr"},
                     "strong": {"backend": "other", "model": "tfidf", "adapter": "label", "card": "tfidf-lr"}},
           "auto": {"mode": "task", "cheap": "cheap", "strong": "strong", "dev": 40, "guard": 40}}
    p = tmp_path / "mesh.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p, tmp_path / "ex.jsonl"


def test_auto_trains_deploys_and_serves(tmp_path, capsys):
    p, data = setup(tmp_path)
    assert cli.main(["auto", str(p), "--data", str(data), "--no-serve"]) == 0
    assert "deployed version 1" in capsys.readouterr().out
    assert cli.main(["run", str(p), "loan interest rate"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["answer"] == "loan" and got["shape"] == "cascade"
    assert json.loads((tmp_path / "slmesh.lock").read_text())["auto"]["version"] == 1


def test_deployed_model_is_pinned_and_rollback_works(tmp_path, capsys):
    p, data = setup(tmp_path)
    assert cli.main(["auto", str(p), "--data", str(data), "--no-serve"]) == 0
    assert cli.main(["auto", str(p), "--data", str(data), "--no-serve"]) == 0
    assert cli.main(["rollback", str(p), "1"]) == 0
    (tmp_path / ".slmesh/task/v1/cheap.json").write_text("{}")
    capsys.readouterr()
    assert cli.main(["run", str(p), "loan"]) == 1
    assert "nothing is served" in capsys.readouterr().out


def test_reward_counts_cost(tmp_path):
    from slmesh.types import StepResult
    r = lambda ans, conf: StepResult(node="n", output={"answer": ans, "confidence": conf}, cost=1.0)
    answers = [{"label": "a", "cheap": r("b", 0.2), "strong": r("a", 0.0)}]
    assert task.score(answers, 0.0, 0.3)["reward"] == pytest.approx(-0.15)
    assert task.score(answers, 0.5, 0.3)["reward"] == pytest.approx(0.7)


def test_nothing_deployed_and_too_few_examples(tmp_path):
    p, data = setup(tmp_path)
    with pytest.raises(ValueError, match="nothing is deployed"):
        task.load(p)
    data.write_text(json.dumps({"text": "x", "label": "card"}) + "\n")
    with pytest.raises(ValueError, match="too few"):
        task.run(p, data)
