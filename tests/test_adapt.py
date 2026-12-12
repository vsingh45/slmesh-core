import json

import pytest

from slmesh import adapt, cli


WORDS = "amber basil cedar delta ember fjord grove harbor ivory jasper kelp lotus mango nectar olive pearl quartz ridge sable tulip umber violet willow xenon yarrow zephyr".split()


def pairs(n=60):
    return [(f"what is stored in the {WORDS[i % 26]} cabinet near the {WORDS[(i * 7 + 3) % 26]} door on level {i}", f"cabinet {i} holds {i * 3} widgets")
            for i in range(n)]


def test_reads_csv_and_jsonl_with_any_of_the_column_names(tmp_path):
    (tmp_path / "a.csv").write_text('question,answer\n"hi, there",hello\n')
    (tmp_path / "b.jsonl").write_text('{"prompt": "x", "completion": "y"}\n{"text": "u", "label": "v"}\n')
    assert adapt.read_pairs(tmp_path / "a.csv") == [("hi, there", "hello")]
    assert adapt.read_pairs(tmp_path / "b.jsonl") == [("x", "y"), ("u", "v")]
    (tmp_path / "bad.csv").write_text("question,answer\nonly a question,\n")
    with pytest.raises(ValueError, match="row 1"):
        adapt.read_pairs(tmp_path / "bad.csv")


def test_split_is_stable_has_no_repeats_and_no_near_copies():
    data = pairs() + [pairs()[0]] + [(pairs()[1][0] + "!", "x")]
    train, test = adapt.split(data)
    assert adapt.split(data) == (train, test)
    assert not {q for q, _ in train} & {q for q, _ in test}
    assert len({q for q, _ in train + test}) == len(train + test)
    assert 4 <= len(test) < 25


def test_f1():
    assert adapt.f1("box 3 holds 9", "box 3 holds 9") == 1.0
    assert adapt.f1("something else", "box 3 holds 9") == 0.0
    assert 0 < adapt.f1("box 3 holds", "box 3 holds 9") < 1


def fake_run(good):
    calls = []

    def run(cmd, stdin=None, log=None, env=None):
        calls.append(cmd)
        if log:
            (log.parent / "adapter").mkdir(exist_ok=True)
            (log.parent / "adapter" / "adapters.safetensors").write_text("x")
            return ""
        spec = json.loads(stdin)
        table = {q: a for q, a in pairs()}
        right = bool(spec["adapter"]) == good
        return json.dumps([table[q] if right else "I do not know" for q in spec["prompts"]])
    run.calls = calls
    return run


def test_run_trains_scores_and_writes_a_page_but_does_not_activate(tmp_path):
    store = adapt.Adapters(tmp_path, "security")
    run = fake_run(good=True)
    n = adapt.train_version({"model": "some/model", "system": "Be brief."}, pairs(), store, run=run, say=lambda s: None)
    assert n == 1 and store.active() is None
    rep = store.report(1)
    assert rep["f1_after"] == 1.0 and rep["f1_before"] < 0.2 and rep["held_out"] >= 4
    assert "tuned:" in (store.dir / "v1" / "compare.md").read_text()
    train_cmd = run.calls[0]
    assert train_cmd[train_cmd.index("--model") + 1] == "some/model" and "--mask-prompt" in train_cmd
    assert "Be brief." in (store.dir / "v1" / "data" / "train.jsonl").read_text()


def test_accept_rollback_and_a_worse_version_is_refused(tmp_path):
    store = adapt.Adapters(tmp_path, "n")
    adapt.train_version({"model": "m"}, pairs(), store, run=fake_run(True), say=lambda s: None)
    adapt.train_version({"model": "m"}, pairs(), store, run=fake_run(False), say=lambda s: None)
    assert store.versions() == [1, 2]
    with pytest.raises(ValueError, match="lower than the untuned"):
        store.accept(2)
    store.accept(1)
    assert store.active() == 1 and store.adapter_path() == store.dir / "v1" / "adapter"
    store.accept(2, force=True)
    store.rollback(1)
    assert store.active() == 1
    assert "untuned" in store.rollback() and store.active() is None and store.adapter_path() is None
    with pytest.raises(ValueError, match="no version 9"):
        store.accept(9)


def test_too_few_examples_and_missing_settings(tmp_path):
    with pytest.raises(ValueError, match="too few"):
        adapt.train_version({"model": "m"}, pairs(5), adapt.Adapters(tmp_path, "n"), run=fake_run(True), say=lambda s: None)
    (tmp_path / "mesh.yaml").write_text("name: x\n")
    with pytest.raises(ValueError, match="adapt: sec"):
        adapt.settings_for(tmp_path / "mesh.yaml", "sec")


def test_serve_command_adds_the_active_adapter(tmp_path):
    cmd = adapt.serve_command({"model": "m", "python": "py"}, tmp_path / "v1" / "adapter")
    assert cmd[:4] == ["py", "-m", "mlx_lm.server", "--model"] and cmd[-2:] == ["--adapter-path", str(tmp_path / "v1" / "adapter")]
    assert "--adapter-path" not in adapt.serve_command({"model": "m"}, None)


def test_cli_status_and_missing_data(tmp_path, capsys):
    (tmp_path / "mesh.yaml").write_text("adapt:\n  n: {model: m}\n")
    assert cli.main(["adapt", str(tmp_path / "mesh.yaml"), "n", "status"]) == 0
    assert "active version None" in capsys.readouterr().out
    assert cli.main(["adapt", str(tmp_path / "mesh.yaml"), "n", "run"]) == 2
    assert cli.main(["adapt", str(tmp_path / "mesh.yaml"), "n", "accept", "3"]) == 1
