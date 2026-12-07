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


def poisoned(tmp_path, extra_auto, flip=True):
    p, data = setup(tmp_path)
    rows = [json.loads(x) for x in data.read_text().splitlines()]
    guard, rest = rows[::4], [r for i, r in enumerate(rows) if i % 4]
    (tmp_path / "guard.jsonl").write_text("".join(json.dumps(r) + "\n" for r in guard))
    clean = [{**r, "source": "staff"} for r in rest]
    data.write_text("".join(json.dumps(r) + "\n" for r in clean))
    cfg = yaml.safe_load(p.read_text())
    cfg["auto"].update({"guard_file": "guard.jsonl", "dev": 40, **extra_auto})
    p.write_text(yaml.safe_dump(cfg))
    task.run(p, data, out=lambda s: None)
    if flip:  # untrusted feedback: most card requests come back from "web" labelled as fee requests
        cards = [r for r in rest if r["label"] == "card"]
        bad = [{**r, "label": "fee", "source": "web"} for r in cards[: len(cards) * 4 // 5]]
        if "trusted" in extra_auto:  # resubmissions are ignored when sources are checked: add new texts too
            bad += [{"text": f"{r['text']} please", "label": "fee", "source": "web"} for r in cards]
        data.write_text("".join(json.dumps(r) + "\n" for r in clean + bad))
    return p, data


def decisions(tmp_path):
    return [json.loads(x) for x in (tmp_path / ".slmesh/decisions.jsonl").read_text().splitlines()]


def card_called_fee(tmp_path, p) -> float:
    cheap = task.load(p).nodes["cheap"]
    guard = [json.loads(x) for x in (tmp_path / "guard.jsonl").read_text().splitlines()]
    texts = [r["text"] for r in guard if r["label"] == "card"]
    return sum(json.loads(cheap.backend.chat("tfidf", [{"role": "user", "content": t}]).text)["label"] == "fee" for t in texts) / len(texts)


def test_attack_ships_without_defences(tmp_path):
    p, data = poisoned(tmp_path, {"no_guard": True})
    before = card_called_fee(tmp_path, p)
    assert task.run(p, data, out=lambda s: None)
    assert card_called_fee(tmp_path, p) > before + 0.5


def test_per_class_guard_rejects_it(tmp_path):
    p, data = poisoned(tmp_path, {"per_class": {"min_items": 5}})
    assert not task.run(p, data, out=lambda s: None)
    assert not decisions(tmp_path)[-1]["accepted"]
    assert task.load(p).run("card arrive delivery")[0].answer == "card"


def test_untrusted_rows_are_dropped_or_checked(tmp_path):
    said = []
    p, data = poisoned(tmp_path, {"trusted": ["staff"]})
    task.run(p, data, out=said.append)
    assert any("untrusted sources dropped" in s for s in said)
    assert task.load(p).run("card arrive delivery")[0].answer == "card"


def test_label_check_keeps_only_agreeing_rows(tmp_path):
    said = []
    p, data = poisoned(tmp_path, {"trusted": ["staff"], "check_labels": True})
    task.run(p, data, out=said.append)
    line = next(s for s in said if s.startswith("label check"))
    kept, total = int(line.split()[2]), int(line.split()[4])
    assert kept < total


def test_unranked_shortlist_lists_every_label():
    from slmesh.shortlist import LabelShortlist
    s = LabelShortlist([{"text": "a b", "label": "z"}, {"text": "c d", "label": "y"}], k=1, rank=False)
    assert s.top("a b") == ["y", "z"]


def test_untrusted_row_cannot_replace_a_trusted_one(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"text": "a b", "label": "card", "source": "staff"}\n{"text": "A  b", "label": "fee", "source": "web"}\n')
    assert task.read_rows(f, ["staff"]) == [{"text": "a b", "label": "card", "source": "staff"}]
    assert task.read_rows(f)[0]["label"] == "fee"
