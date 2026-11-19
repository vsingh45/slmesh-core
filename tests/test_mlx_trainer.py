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
