"""Inference engine registry, hardware detection and the backend shorthands. No GPU needed: detection runs on injected fakes."""
import subprocess

import pytest
import yaml

from slmesh import cli, engines, preflight
from slmesh.backends import OpenAICompatBackend
from slmesh.config import build_mesh


def detect(system, machine, tools=(), nvidia_out="GPU 0: NVIDIA A100 (UUID: x)", nvidia_code=0):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, nvidia_code, nvidia_out, "")
    return engines.detect_hardware(run=run, which=lambda n: f"/usr/bin/{n}" if n in tools else None,
                                   system=lambda: system, machine=lambda: machine)


def test_detects_apple_silicon_nvidia_amd_and_cpu_only():
    mac = detect("Darwin", "arm64")
    assert mac.apple_silicon and not mac.nvidia and "Apple silicon" in mac.describe()
    assert not detect("Darwin", "x86_64").apple_silicon                       # an Intel Mac has no Apple GPU
    nv = detect("Linux", "x86_64", tools=("nvidia-smi",))
    assert nv.nvidia and not nv.apple_silicon and "NVIDIA" in nv.describe()
    assert not detect("Linux", "x86_64", tools=("nvidia-smi",), nvidia_code=9).nvidia                # tool present but fails
    assert not detect("Linux", "x86_64", tools=("nvidia-smi",), nvidia_out="No devices found").nvidia  # tool present, no GPU listed
    amd = detect("Linux", "x86_64", tools=("rocm-smi",))
    assert amd.amd and not amd.nvidia
    cpu = detect("Linux", "x86_64")
    assert not (cpu.nvidia or cpu.amd or cpu.apple_silicon) and "CPU only" in cpu.describe()


def names(hw):
    return [e.name for e, _ in engines.recommend(hw)]


def test_recommendations_match_the_hardware():
    assert names(detect("Darwin", "arm64")) == ["ollama", "mlx", "llama-cpp"]
    linux_gpu = names(detect("Linux", "x86_64", tools=("nvidia-smi",)))
    assert linux_gpu[:2] == ["vllm", "sglang"] and "mlx" not in linux_gpu
    win_gpu = names(detect("Windows", "amd64", tools=("nvidia-smi",)))
    assert "vllm" not in win_gpu and "sglang" not in win_gpu and "llama-cpp" in win_gpu      # no vllm/sglang claim on Windows
    assert names(detect("Linux", "x86_64")) == ["llama-cpp", "ollama"]
    assert "mlx" not in names(detect("Linux", "x86_64", tools=("rocm-smi",)))                # mlx is Apple-only


def test_unverified_engines_never_claim_to_be_verified():
    """Only engines actually run here may say 'yes'. Update `tested` when a GPU machine verifies vllm or sglang, not before."""
    for name in ("vllm", "sglang"):
        assert engines.ENGINES[name].tested.startswith("no")
    for name in ("ollama", "llama-cpp", "mlx"):
        assert engines.ENGINES[name].tested.startswith("yes")
    assert set(engines.OPENAI_ENGINES) == {"llama-cpp", "mlx", "vllm", "sglang"} and "ollama" not in engines.OPENAI_ENGINES


def mesh_for(backend_type, **extra):
    cfg = {"backends": {"b": {"type": backend_type, **extra}},
           "nodes": {"classify": {"model": "m", "backend": "b", "adapter": "classifier", "card": "qwen3-0.6b"}},
           "planner": "fixed:small", "post": []}
    return build_mesh(cfg, ".")


@pytest.mark.parametrize("kind,port", [("vllm", 8000), ("sglang", 30000), ("mlx", 8080), ("llama-cpp", 8080)])
def test_engine_shorthand_types_are_openai_backends_with_the_engines_port(kind, port):
    be = mesh_for(kind).nodes["classify"].backend
    assert isinstance(be, OpenAICompatBackend) and be.base_url == f"http://localhost:{port}/v1"
    assert mesh_for(kind, base_url="http://gpu-host:9/v1").nodes["classify"].backend.base_url == "http://gpu-host:9/v1"
    assert mesh_for("openai").nodes["classify"].backend.base_url == "http://localhost:8080/v1"         # unchanged default


def test_unknown_backend_type_is_still_an_error():
    with pytest.raises(ValueError, match="unknown backend type"):
        mesh_for("tensorrt")


def fake_get(routes):
    def get(url, timeout=2.0, headers=None):
        for k, v in routes.items():
            if url.startswith(k):
                return v
        raise OSError("down")
    return get


def test_preflight_checks_shorthand_engines_on_their_default_port_and_names_the_launch_command():
    cfg = {"backends": {"g": {"type": "vllm"}}, "nodes": {"a": {"model": "org/m", "backend": "g"}}}
    up = preflight.check(cfg, ".", get=fake_get({"http://localhost:8000/v1/models": {"data": [{"id": "org/m"}]}}),
                         free_fn=lambda p: 50 * 1024 ** 3, hardware=detect("Linux", "x86_64"))
    assert [f.status for f in up.findings if f.what.startswith("node")] == ["ok"]
    down = preflight.check(cfg, ".", get=fake_get({}), free_fn=lambda p: 50 * 1024 ** 3, hardware=detect("Linux", "x86_64"))
    f = next(f for f in down.problems)
    assert f.status == "unreachable" and "vllm serve" in f.fix


def test_doctor_reports_the_machine_and_suggested_engines():
    rep = preflight.check({"backends": {}, "nodes": {}}, ".", get=fake_get({}), free_fn=lambda p: 50 * 1024 ** 3,
                          hardware=detect("Darwin", "arm64"))
    me = next(f for f in rep.findings if f.what == "this machine")
    assert me.status == "info" and "Apple silicon" in me.detail and "ollama, mlx, llama-cpp" in me.detail and rep.ok


def test_cli_engines_lists_every_engine_and_says_what_was_verified(capsys):
    assert cli.main(["engines"]) == 0
    out = capsys.readouterr().out
    assert "This machine:" in out and "Suggested here" in out
    for name in engines.ENGINES:
        assert name in out
    assert "verified: no: no GPU was available" in out
