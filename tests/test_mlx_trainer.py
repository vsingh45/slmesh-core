"""MLX LoRA trainer: data prep and command construction run anywhere; the real train+score test
only runs when SLMESH_MLX_PYTHON (an interpreter with mlx_lm) and SLMESH_MLX_MODEL are set."""
import json
import os

import pytest

from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
from slmesh.learn.tune import TRAINERS


def examples(n):
    return [{"messages": [{"role": "user", "content": f"msg {i}"}],
             "completion": json.dumps({"label": "scam" if i % 2 else "benign", "confidence": 1.0})}
            for i in range(n)]


def test_registered_and_requires_model():
    assert "mlx-lora" in TRAINERS
    with pytest.raises(ValueError, match="model"):
        MlxLoraTrainer({})


def test_prepare_splits_and_appends_assistant_turn(tmp_path):
    t = MlxLoraTrainer({"model": "m", "val_frac": 0.2, "seed": 1, "batch_size": 2})
    n_tr, n_val = t.prepare(examples(20), tmp_path)
    assert (n_tr, n_val) == (16, 4)
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    assert row["messages"][-1]["role"] == "assistant" and "label" in row["messages"][-1]["content"]
    assert len((tmp_path / "valid.jsonl").read_text().splitlines()) == 4


def test_command_has_fixed_hyperparameters(tmp_path):
    t = MlxLoraTrainer({"model": "base", "python": "py", "epochs": 3, "batch_size": 4, "learning_rate": 1e-4})
    cmd = t.command(tmp_path / "d", tmp_path / "a", n_train=100)
    assert cmd[:3] == ["py", "-m", "mlx_lm.lora"] and "--mask-prompt" in cmd
    assert cmd[cmd.index("--iters") + 1] == "75"  # ceil(3 epochs * 100 / 4)
    assert cmd[cmd.index("--learning-rate") + 1] == "0.0001"


@pytest.mark.skipif(not (os.environ.get("SLMESH_MLX_PYTHON") and os.environ.get("SLMESH_MLX_MODEL")),
                    reason="needs SLMESH_MLX_PYTHON and SLMESH_MLX_MODEL")
def test_real_train_and_score(tmp_path):
    t = MlxLoraTrainer({"model": os.environ["SLMESH_MLX_MODEL"], "python": os.environ["SLMESH_MLX_PYTHON"],
                        "epochs": 1, "batch_size": 2, "num_layers": 2})
    msgs = [[{"role": "user", "content": f"Message {i}. Is this a scam? JSON label"}] for i in range(2)]
    base = t.score_messages(msgs, None)
    assert len(base) == 2 and all(0.0 <= p <= 1.0 for p in base)
    adapter = t.train(examples(12), tmp_path)
    assert (adapter / "adapters.safetensors").exists()
    assert len(t.score_messages(msgs, adapter)) == 2


def test_multiclass_labels_and_scoring_parse(monkeypatch):
    import json, subprocess
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    t = MlxLoraTrainer({"model": "m", "labels": ["allow", "deny", "review"]})
    assert set(t.completions) == {"allow", "deny", "review"}
    assert json.loads(t.completions["review"])["label"] == "review"
    seen = {}

    def fake_run(cmd, input=None, capture_output=None, text=None, env=None):
        seen["spec"] = json.loads(input)
        out = {"probs": {"allow": [0.7, 0.1], "deny": [0.2, 0.8], "review": [0.1, 0.1]}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = t.score_multiclass([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]], None)
    assert res[1] == {"allow": 0.1, "deny": 0.8, "review": 0.1}
    assert set(seen["spec"]["completions"]) == {"allow", "deny", "review"}


def test_bare_labels_completions():
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    t = MlxLoraTrainer({"model": "m", "labels": ["allow", "deny", "review"], "bare_labels": True})
    assert t.completions == {"allow": "allow", "deny": "deny", "review": "review"}


def test_single_label_rejected():
    import pytest
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    with pytest.raises(ValueError):
        MlxLoraTrainer({"model": "m", "labels": ["only"]})


def test_export_ollama_fuses_then_creates_and_cleans_up(tmp_path):
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    calls = []

    class R:
        def __init__(self, code):
            self.returncode = code

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "mlx_lm.fuse" in cmd:
            (tmp_path / "out" / "fused").mkdir(parents=True)
            (tmp_path / "out" / "fused" / "model.safetensors").write_text("w")
        return R(0)

    tr = MlxLoraTrainer({"model": "base-model", "python": "py"})
    out = tr.export_ollama(tmp_path / "adapter", tmp_path / "out", "my-model", run=fake_run)
    assert calls[0][:3] == ["py", "-m", "mlx_lm.fuse"] and "--adapter-path" in calls[0]
    assert calls[1][:3] == ["ollama", "create", "my-model"]
    assert (tmp_path / "out" / "Modelfile").read_text().startswith("FROM ")
    assert not (tmp_path / "out" / "fused").exists() and out["ollama_model"] == "my-model"


def test_export_ollama_reports_a_failed_step(tmp_path):
    import pytest
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer

    class R:
        returncode = 1

    tr = MlxLoraTrainer({"model": "base-model", "python": "py"})
    with pytest.raises(RuntimeError, match="mlx_lm.fuse failed"):
        tr.export_ollama(tmp_path / "adapter", tmp_path / "out", "m", run=lambda cmd, **kw: R())
