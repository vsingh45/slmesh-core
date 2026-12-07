import pytest
import yaml

from slmesh import cli
from slmesh.config import make_lock
from slmesh.integrity import TamperError, verify


def mesh(tmp_path, **extra):
    (tmp_path / "w.gguf").write_bytes(b"weights-1")
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "a.safetensors").write_bytes(b"adapter-1")
    cfg = {"backends": {"b": {"type": "ollama"}},
           "nodes": {"n": {"backend": "b", "model": "foundation-sec", "adapter": "answer", "weights": ["w.gguf", "adapter"]}}, **extra}
    p = tmp_path / "mesh.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def lock(p):
    import json
    (p.parent / "slmesh.lock").write_text(json.dumps(make_lock(p)))


@pytest.mark.parametrize("change", [lambda d: (d / "w.gguf").write_bytes(b"weights-2"),
                                    lambda d: (d / "adapter" / "a.safetensors").write_bytes(b"evil"),
                                    lambda d: (d / "adapter" / "extra.bin").write_bytes(b"x"),
                                    lambda d: (d / "w.gguf").unlink()])
def test_changes_are_refused_before_serving(tmp_path, change, capsys):
    p = mesh(tmp_path)
    lock(p)
    assert verify(p) is True
    change(tmp_path)
    with pytest.raises(TamperError):
        verify(p)
    assert cli.main(["run", str(p), "hello"]) == 1
    assert "nothing is served" in capsys.readouterr().out


def test_no_lock_is_allowed_unless_required(tmp_path):
    assert verify(mesh(tmp_path)) is False
    with pytest.raises(TamperError, match="require_lock"):
        p = tmp_path / "mesh.yaml"
        p.write_text(yaml.safe_dump({**yaml.safe_load(p.read_text()), "require_lock": True}))
        verify(p)
