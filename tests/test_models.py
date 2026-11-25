"""slmesh.models: where a model is, how big it is, and a download that only starts when the user agrees. No network, no downloads."""
import os
import subprocess

import pytest

from slmesh import models as M

GB = 1024 ** 3


def test_hf_cached_checks_the_cache_and_local_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert not M.hf_cached("org/name")
    snap = tmp_path / "models--org--name" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    assert not M.hf_cached("org/name")                    # a snapshot folder with no config.json is not a model
    (snap / "config.json").write_text("{}")
    assert M.hf_cached("org/name")
    assert M.hf_cached(str(tmp_path))                     # an existing local folder counts


def test_sizes_are_parsed_and_failures_become_unknown():
    info = {"siblings": [{"rfilename": "a", "size": 100}, {"rfilename": "b", "size": None}, {"rfilename": "c", "size": 50}]}
    assert M.hf_size("o/m", get=lambda url, **kw: info) == 150
    assert M.hf_size("o/m", get=lambda url, **kw: (_ for _ in ()).throw(OSError("offline"))) is None
    manifest = {"config": {"size": 10}, "layers": [{"size": 1000}, {"size": 200}]}
    assert M.ollama_size("qwen2.5:7b", get=lambda url, **kw: manifest) == 1210
    assert M._ollama_ref("qwen2.5:7b-instruct") == ("library", "qwen2.5", "7b-instruct")
    assert M._ollama_ref("someone/model") == ("someone", "model", "latest")


def test_disk_check_needs_room_for_the_download_plus_margin():
    assert M.disk_ok(1 * GB, 10 * GB)[0]
    ok, why = M.disk_ok(1 * GB, int(1.5 * GB))
    assert not ok and "needs about" in why                # 1 GB x 1.25 + 1 GB margin = 2.25 GB
    assert M.disk_ok(None, 10 * GB)[0] and not M.disk_ok(None, 1 * GB)[0]


def test_fmt_bytes():
    assert M.fmt_bytes(None) == "unknown size" and M.fmt_bytes(5 * GB) == "5.0 GB" and M.fmt_bytes(52 * 1024 ** 2) == "52 MB"


class Runner:
    def __init__(self, code=0):
        self.calls, self.code = [], code

    def __call__(self, cmd, env=None):
        self.calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, self.code)


def test_pull_does_nothing_when_the_model_is_already_here(tmp_path):
    run, out = Runner(), []
    assert M.pull(f"hf:{tmp_path}", runner=run, out=out.append) == 0 and run.calls == []
    assert "already on this machine" in out[0]


def test_pull_refuses_without_confirmation_and_never_starts_a_download(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/nonexistent-cache-for-test")
    run, out = Runner(), []
    kw = dict(runner=run, size_fn=lambda n: 3 * GB, free_fn=lambda p: 100 * GB, out=out.append)
    assert M.pull("hf:org/big", interactive=False, **kw) == 1 and run.calls == []     # no terminal, no --yes
    assert any("large download" in m for m in out)
    assert M.pull("hf:org/big", interactive=True, ask=lambda q: "n", **kw) == 1 and run.calls == []
    assert M.pull("hf:org/big", interactive=True, ask=lambda q: "", **kw) == 1 and run.calls == []   # default is no


def test_pull_downloads_online_after_yes_and_does_not_inherit_offline_mode(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/nonexistent-cache-for-test")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    run = Runner()
    kw = dict(runner=run, size_fn=lambda n: 1 * GB, free_fn=lambda p: 100 * GB, out=lambda m: None, python="py")
    assert M.pull("hf:org/small", interactive=True, ask=lambda q: "y", **kw) == 0
    cmd, env = run.calls[0]
    assert cmd[0] == "py" and cmd[-1] == "org/small" and "HF_HUB_OFFLINE" not in env
    assert M.pull("hf:org/small", yes=True, **kw) == 0 and len(run.calls) == 2         # --yes needs no terminal


def test_pull_refuses_when_the_disk_is_too_full_even_with_yes(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/nonexistent-cache-for-test")
    run, out = Runner(), []
    code = M.pull("hf:org/m", yes=True, runner=run, size_fn=lambda n: 4 * GB, free_fn=lambda p: 3 * GB, out=out.append)
    assert code == 1 and run.calls == [] and any("refusing" in m and "free" in m for m in out)


def test_pull_reports_a_failed_download_and_bad_targets(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/nonexistent-cache-for-test")
    out = []
    assert M.pull("hf:org/m", yes=True, runner=Runner(code=3), size_fn=lambda n: GB, free_fn=lambda p: 99 * GB, out=out.append) == 1
    assert any("failed" in m for m in out)
    assert M.pull("whatever", out=out.append) == 2 and M.pull("hf:", out=out.append) == 2


def test_pull_ollama_uses_ollama_and_needs_the_server(monkeypatch):
    run, out = Runner(), []
    monkeypatch.setattr(M, "ollama_installed", lambda url, get=None: None)
    assert M.pull("ollama:qwen2.5:7b-instruct", yes=True, runner=run, out=out.append) == 1 and run.calls == []
    monkeypatch.setattr(M, "ollama_installed", lambda url, get=None: {"other:latest"})
    kw = dict(yes=True, runner=run, size_fn=lambda n: 5 * GB, free_fn=lambda p: 100 * GB, out=out.append)
    assert M.pull("ollama:qwen2.5:7b-instruct", **kw) == 0 and run.calls[0][0] == ["ollama", "pull", "qwen2.5:7b-instruct"]
    monkeypatch.setattr(M, "ollama_installed", lambda url, get=None: {"qwen3:latest"})
    assert M.cached("ollama:qwen3") is True and M.cached("ollama:qwen3:0.6b") is False


def test_hf_download_command_is_a_real_snapshot_download(monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", "/nonexistent-cache-for-test")
    run = Runner()
    M.pull("hf:org/xyz", yes=True, runner=run, size_fn=lambda n: GB, free_fn=lambda p: 99 * GB, out=lambda m: None, python="py")
    assert "snapshot_download" in run.calls[0][0][2] and run.calls[0][0][0] == "py"
