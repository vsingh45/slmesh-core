"""slmesh.preflight and the doctor / pull / up / tune-run behaviour built on it. Fake servers and fake sizes: nothing is downloaded."""
import shutil
import sys

import pytest

from slmesh import cli, preflight
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
from slmesh.learn.trainers.peft_lora import PeftLoraTrainer

GB = 1024 ** 3


def Get(routes):
    def get(url, timeout=2.0, headers=None):
        for k, v in routes.items():
            if url.startswith(k):
                if isinstance(v, Exception):
                    raise v
                return v
        raise OSError(f"no server for {url}")
    return get


def cfg_with(nodes, backends, tune=None):
    c = {"backends": backends, "nodes": nodes}
    if tune:
        c["learn"] = {"tune": tune}
    return c


def statuses(rep):
    return {f.what.split(" -> ")[0] if f.what.startswith("node") else f.what: f.status for f in rep.findings}


FREE = lambda p: 50 * GB  # noqa: E731


def test_ollama_nodes_ok_missing_and_down():
    be = {"o": {"type": "ollama", "base_url": "http://ol:11434"}}
    nodes = {"a": {"model": "qwen3:0.6b", "backend": "o"}, "b": {"model": "llama3:70b", "backend": "o"}, "c": {"model": "gemma", "backend": "o"}}
    up = Get({"http://ol:11434/api/tags": {"models": [{"name": "qwen3:0.6b"}, {"name": "gemma:latest"}]}})
    s = statuses(preflight.check(cfg_with(nodes, be), ".", get=up, free_fn=FREE))
    assert s["node a"] == "ok" and s["node b"] == "missing" and s["node c"] == "ok"      # 'gemma' matches 'gemma:latest'
    rep = preflight.check(cfg_with(nodes, be), ".", get=Get({}), free_fn=FREE)
    assert {f.status for f in rep.findings if f.what.startswith("node")} == {"unreachable"} and not rep.ok
    miss = [f for f in preflight.check(cfg_with(nodes, be), ".", get=up, free_fn=FREE).findings if f.status == "missing"][0]
    assert miss.fix == "slmesh models pull ollama:llama3:70b"


def test_openai_compatible_server_cases():
    be = {"s": {"type": "openai", "base_url": "http://srv:8080/v1"}}
    node = lambda m: {"x": {"model": m, "backend": "s"}}  # noqa: E731
    one = Get({"http://srv:8080/v1/models": {"data": [{"id": "file.gguf"}]}})
    assert statuses(preflight.check(cfg_with(node("other.gguf"), be), ".", get=one, free_fn=FREE))["node x"] == "ok"
    many = Get({"http://srv:8080/v1/models": {"data": [{"id": "a"}, {"id": "b"}]}})
    assert statuses(preflight.check(cfg_with(node("c"), be), ".", get=many, free_fn=FREE))["node x"] == "warn"
    assert statuses(preflight.check(cfg_with(node("a"), be), ".", get=many, free_fn=FREE))["node x"] == "ok"
    assert statuses(preflight.check(cfg_with(node("a"), be), ".", get=Get({}), free_fn=FREE))["node x"] == "unreachable"


def test_in_process_models_need_their_files(tmp_path):
    be = {"lr": {"type": "tfidf-lr", "path": "model.json"}, "sim": {"type": "simulated", "oracle": "o.jsonl"}}
    nodes = {"a": {"model": "t", "backend": "lr"}, "b": {"model": "s", "backend": "sim"}}
    s = statuses(preflight.check(cfg_with(nodes, be), tmp_path, get=Get({}), free_fn=FREE))
    assert s["node a"] == "missing" and s["node b"] == "missing"
    (tmp_path / "model.json").write_text("{}"); (tmp_path / "o.jsonl").write_text("")
    s = statuses(preflight.check(cfg_with(nodes, be), tmp_path, get=Get({}), free_fn=FREE))
    assert s["node a"] == "ok" and s["node b"] == "ok"


def test_the_same_server_and_model_is_checked_once():
    be = {"o": {"type": "ollama", "base_url": "http://ol:11434"}}
    nodes = {"a": {"model": "m", "backend": "o"}, "b": {"model": "m", "backend": "o"}}
    rep = preflight.check(cfg_with(nodes, be), ".", get=Get({"http://ol:11434": {"models": []}}), free_fn=FREE)
    assert sum(f.what.startswith("node") for f in rep.findings) == 1


def test_trainer_base_model_python_and_size(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    tune = {"trainer": {"type": "mlx-lora", "model": "org/big-model", "python": sys.executable}}
    rep = preflight.check(cfg_with({}, {}, tune), ".", get=Get({}), size_fn=lambda m: 5 * GB, free_fn=FREE)
    f = next(f for f in rep.findings if f.what.startswith("trainer mlx-lora base"))
    assert f.status == "missing" and "5.0 GB" in f.detail and "large download" in f.detail and f.fix == "slmesh models pull hf:org/big-model"
    tune["trainer"]["model"] = str(tmp_path)                       # a local folder is present
    assert preflight.check(cfg_with({}, {}, tune), ".", get=Get({}), free_fn=FREE).ok
    tune["trainer"]["python"] = "/no/such/python"
    rep = preflight.check(cfg_with({}, {}, tune), ".", get=Get({}), free_fn=FREE)
    assert not rep.ok and any("interpreter" in f.what for f in rep.problems)


def test_peft_trainer_defaults_to_qwen3_and_deep_check_runs_an_import(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    tune = {"trainer": {"type": "peft-lora", "python": sys.executable}}
    rep = preflight.check(cfg_with({}, {}, tune), ".", get=Get({}), size_fn=lambda m: None, free_fn=FREE)
    assert any("Qwen/Qwen3-0.6B" in f.what and f.status == "missing" for f in rep.findings)
    deep = preflight.check(cfg_with({}, {}, tune), ".", deep=True, get=Get({}), size_fn=lambda m: None, free_fn=FREE)
    assert any("libraries" in f.what for f in deep.findings)      # ran `python -c "import torch, transformers, peft"`


def test_low_disk_warns_but_does_not_fail_and_ollama_command_is_info(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: None)
    tune = {"trainer": {"type": "mlx-lora", "model": "/tmp", "python": sys.executable}}
    rep = preflight.check(cfg_with({}, {}, tune), ".", get=Get({}), free_fn=lambda p: 1 * GB)
    assert rep.ok and any(f.status == "warn" and "disk" in f.what for f in rep.findings)
    assert any(f.status == "info" and "ollama" in f.what for f in rep.findings)


def test_render_shows_fixes_and_can_hide_the_healthy_lines():
    be = {"o": {"type": "ollama", "base_url": "http://ol:11434"}}
    rep = preflight.check(cfg_with({"a": {"model": "m", "backend": "o"}}, be), ".", get=Get({}), free_fn=FREE)
    text = rep.render(only_problems=True)
    assert "DOWN" in text and "fix: start Ollama" in text and "disk for models" not in text
    assert "disk for models" in rep.render()


def test_trainer_blocker_stops_a_silent_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    mk = lambda **t: {"learn": {"tune": {"trainer": {"type": "peft-lora", "model": "org/m", **t}}}}  # noqa: E731
    msg = preflight.trainer_blocker(mk(), size_fn=lambda m: 3 * GB)
    assert "org/m" in msg and "3.0 GB" in msg and "slmesh models pull hf:org/m" in msg and "allow_download" in msg
    assert preflight.trainer_blocker(mk(allow_download=True)) is None
    assert preflight.trainer_blocker(mk(model=str(tmp_path))) is None            # present locally
    assert preflight.trainer_blocker({"learn": {"tune": {"trainer": {"type": "tfidf-lr"}}}}) is None
    assert preflight.trainer_blocker({}) is None


def test_trainers_run_offline_unless_downloads_are_allowed(monkeypatch):
    assert MlxLoraTrainer({"model": "m"})._env()["HF_HUB_OFFLINE"] == "1"
    assert PeftLoraTrainer({})._env()["HF_HUB_OFFLINE"] == "1"
    assert MlxLoraTrainer({"model": "m", "allow_download": True})._env() is None
    import json, subprocess
    seen = {}

    def fake_run(cmd, input=None, capture_output=None, text=None, env=None):
        seen["env"] = env
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"probs": {"scam": [0.9], "benign": [0.1]}, "p_scam": [0.9]}), "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    MlxLoraTrainer({"model": "m"}).score_messages([[{"role": "user", "content": "x"}]], None)
    assert seen["env"]["HF_HUB_OFFLINE"] == "1"
    MlxLoraTrainer({"model": "m", "allow_download": True}).score_messages([[{"role": "user", "content": "x"}]], None)
    assert seen["env"] is None


def _write(tmp_path, tfidf_present):
    (tmp_path / "mesh.yaml").write_text("name: t\nbackends:\n  lr: {type: tfidf-lr, path: model.json}\n"
                                        "nodes:\n  classify: {model: tfidf, backend: lr, adapter: tfidf_lr, card: tfidf-lr}\n"
                                        "planner: fixed:small\npost: []\n")
    if tfidf_present:
        (tmp_path / "model.json").write_text("{}")
    return str(tmp_path / "mesh.yaml")


def test_cli_doctor_exit_codes_and_messages(tmp_path, capsys):
    config = _write(tmp_path, True)
    assert cli.main(["doctor", config]) == 0
    assert "everything needed is here" in capsys.readouterr().out
    (tmp_path / "model.json").unlink()
    assert cli.main(["doctor", config]) == 1
    out = capsys.readouterr().out
    assert "MISSING" in out and "1 problem found" in out


def test_cli_models_pull_rejects_a_bad_target(capsys):
    assert cli.main(["models", "pull", "not-a-target"]) == 2
    assert "hf:<repo id> or ollama:<name>" in capsys.readouterr().out


def test_up_check_reports_problems_but_never_stops_the_server(tmp_path, capsys):
    cli._preflight_note(_write(tmp_path, False))
    out = capsys.readouterr().out
    assert "pre-flight found problems" in out and "MISSING" in out
    cli._preflight_note(str(tmp_path / "does-not-exist.yaml"))          # an unreadable config must not raise
    assert "pre-flight check skipped" in capsys.readouterr().out
