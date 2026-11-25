"""peft-lora trainer. Config, command construction and export plumbing run anywhere; the real train, score and merge
tests need torch, transformers, tokenizers and peft (extra `peft`) and use a tiny random Qwen3 built on the fly on CPU
(no download)."""
import json
import re
import subprocess
import sys

import pytest

from slmesh.learn.trainers.peft_lora import PeftLoraTrainer
from slmesh.learn.tune import TRAINERS


def examples(n):
    return [{"messages": [{"role": "user", "content": ("AAAA" if i % 2 else "BBBB") + f" msg {i}"}],
             "completion": json.dumps({"label": "scam" if i % 2 else "benign", "confidence": 1.0})}
            for i in range(n)]


def test_registered_with_mlx_defaults():
    assert "peft-lora" in TRAINERS
    t = PeftLoraTrainer({})
    assert t.model == "Qwen/Qwen3-0.6B" and (t.epochs, t.batch_size, t.num_layers, t.lr) == (3, 4, 8, 1e-4)
    assert (t.rank, t.scale, t.device, t.dtype) == (8, 20.0, "auto", "auto")
    assert t.completions == {lab: json.dumps({"label": lab, "confidence": 1.0}) for lab in ("scam", "benign")}


def test_command_has_the_fixed_hyperparameters(tmp_path):
    t = PeftLoraTrainer({"python": "py", "model": "base", "learning_rate": 1e-4, "device": "cpu"})
    cmd = t.command(tmp_path / "d", tmp_path / "a", n_train=100)
    assert cmd[0] == "py" and cmd[1].endswith("_peft_train.py")
    assert cmd[cmd.index("--iters") + 1] == "75"  # ceil(3 epochs * 100 / 4), as for mlx-lora
    assert cmd[cmd.index("--num-layers") + 1] == "8" and cmd[cmd.index("--device") + 1] == "cpu"
    assert t.scorer_options() == {"device": "cpu", "dtype": "auto"}


def test_prepare_is_shared_with_mlx_lora(tmp_path):
    n_tr, n_val = PeftLoraTrainer({"val_frac": 0.2, "seed": 1, "batch_size": 2}).prepare(examples(20), tmp_path)
    assert (n_tr, n_val) == (16, 4)


def test_export_ollama_merges_then_creates(tmp_path):
    calls = []

    class R:
        returncode = 0

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "py":
            (tmp_path / "out" / "fused").mkdir(parents=True)
        return R()

    t = PeftLoraTrainer({"model": "base", "python": "py"})
    out = t.export_ollama(tmp_path / "adapter", tmp_path / "out", "my-model", run=fake_run)
    assert calls[0][1].endswith("_peft_merge.py") and calls[0][calls[0].index("--dtype") + 1] == "bfloat16"
    assert calls[1][:3] == ["ollama", "create", "my-model"] and out["ollama_model"] == "my-model"
    assert not (tmp_path / "out" / "fused").exists()


def test_failed_merge_is_reported(tmp_path):
    class R:
        returncode = 1

    with pytest.raises(RuntimeError, match="peft merge failed"):
        PeftLoraTrainer({"python": "py"}).export_ollama(tmp_path / "a", tmp_path / "out", "m", run=lambda c, **k: R())


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk)
    tok.add_special_tokens({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
                            "additional_special_tokens": ["<|im_start|>"]})
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    cfg = transformers.Qwen3Config(vocab_size=272, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=512)
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny")
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def _trainer(tiny_model, **kw):
    return PeftLoraTrainer({"model": tiny_model, "python": sys.executable, "device": "cpu", "epochs": 8,
                            "batch_size": 2, "num_layers": 1, "learning_rate": 5e-3, "val_frac": 0.25, **kw})


def test_real_train_score_and_merge_on_cpu(tiny_model, tmp_path):
    t = _trainer(tiny_model)
    msgs = [[{"role": "user", "content": "AAAA msg"}], [{"role": "user", "content": "BBBB msg"}]]
    base = t.score_messages(msgs, None)
    assert len(base) == 2 and all(0.0 <= p <= 1.0 for p in base)
    adapter = t.train(examples(16), tmp_path)
    assert (adapter / "adapter_model.safetensors").exists() and (adapter / "adapter_config.json").exists()
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 160 and cfg["layers_to_transform"] == [1]
    assert set(cfg["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    losses = [float(x) for x in re.findall(r"Train loss ([0-9.]+)", (tmp_path / "train.log").read_text())]
    assert losses[-1] < losses[0]
    tuned = t.score_messages(msgs, adapter)
    assert tuned != base and tuned[0] > tuned[1]  # AAAA texts were the scams in training
    multi = t.score_multiclass(msgs, adapter)
    assert abs(sum(multi[0].values()) - 1.0) < 1e-9 and abs(multi[0]["scam"] - tuned[0]) < 1e-9
    # export: the merged model, scored with no adapter, must give the adapter's probabilities
    t32 = _trainer(tiny_model, dtype="float32")

    def run(cmd, **kw):
        return subprocess.run(cmd, **kw) if cmd[0] != "ollama" else subprocess.CompletedProcess(cmd, 0)

    out = t32.export_ollama(adapter, tmp_path / "out", "m", run=run, keep_fused=True)
    assert (tmp_path / "out" / "fused" / "model.safetensors").exists() and out["kept_fused"]
    merged = PeftLoraTrainer({"model": str(tmp_path / "out" / "fused"), "python": sys.executable, "device": "cpu",
                              "dtype": "float32"}).score_messages(msgs, None)
    assert all(abs(a - b) < 2e-3 for a, b in zip(merged, t32.score_messages(msgs, adapter)))
