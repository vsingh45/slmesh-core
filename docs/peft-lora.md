# The `peft-lora` trainer (LoRA on Linux, Windows, NVIDIA, AMD, Apple or CPU)

`mlx-lora` only runs on Apple silicon. `peft-lora` does the same job with Hugging Face `transformers` + `peft`, so it
runs wherever PyTorch runs. It is a drop-in sibling: same options, same defaults, same training data, and the same
scoring (each label's probability is read from the model's own logits), so a guard can compare candidates from either one.

What is tested, so you know what to trust:

| Platform | Status |
|---|---|
| macOS, Apple silicon (MPS) | Trained and scored for real (research block L12). The unit tests also run on CPU. |
| CPU (any OS) | Unit tests pass on a tiny random Qwen3 (training, scoring, adapter merge). Not timed on the real model. |
| NVIDIA (CUDA), AMD (ROCm), Windows | **Not tested.** The code picks `cuda` when PyTorch reports it, which is also how ROCm builds report themselves. Expect to debug a first run. |

## Install

Use a separate environment so PyTorch stays out of the tool's own (the tool needs only `pyyaml` and `numpy`).

```bash
python -m venv ~/slmesh-peft && source ~/slmesh-peft/bin/activate     # Windows: ~/slmesh-peft/Scripts/activate
pip install 'slmesh[peft]'    # torch, transformers, peft, accelerate
```

Install the PyTorch build for your hardware first if the default is wrong for it (selector at
https://pytorch.org/get-started/locally/):

- **NVIDIA:** a CUDA build. Check with `python -c "import torch; print(torch.cuda.is_available())"`.
- **AMD:** a ROCm build, on Linux. PyTorch reports it as `cuda`. On Windows, use WSL2 with a Linux ROCm build, or the CPU.
- **Apple silicon:** the default build supports MPS.
- **CPU only:** the default build works. It is slow for a 0.6B model; budget hours, not minutes (not measured).

The base model (`Qwen/Qwen3-0.6B`, about 1.2 GB) is **not** downloaded automatically: training and scoring run offline from the Hugging Face
hub unless the trainer sets `allow_download: true`. Fetch it once, on purpose, with `slmesh models pull hf:Qwen/Qwen3-0.6B` (it shows the size,
checks the disk and asks first), or point `model:` at a local folder. `slmesh doctor mesh.yaml` tells you whether it is already there. Set
`HF_TOKEN` for higher download rate limits.

## Configure

```yaml
learn:
  tune:
    node: classify
    guard: guard.jsonl
    trainer:
      type: peft-lora
      model: Qwen/Qwen3-0.6B            # HF id or a local folder
      python: /home/me/slmesh-peft/bin/python   # the interpreter that has torch, transformers and peft
      device: auto                      # auto = cuda, then mps, then cpu; or force cuda / mps / cpu
      dtype: auto                       # auto = bfloat16 on cuda and mps, float32 on cpu
      epochs: 3
      batch_size: 4
      num_layers: 8                     # LoRA on every linear layer of the last 8 blocks
      learning_rate: 1.0e-4
      rank: 8
      scale: 20
```

Then the usual commands work unchanged: `slmesh tune mesh.yaml import FILE`, `run`, `status`, `rollback`.

## Serving an accepted version

```bash
slmesh tune mesh.yaml serve
```

merges the adapter into the base model, saves ordinary Hugging Face safetensors and imports them into Ollama
(`ollama create`), then deletes the merged copy (`--keep-fused` keeps it). The merge is bfloat16 by default. Point the
node's `model` at the printed Ollama name. This needs Ollama installed.

## How closely it matches `mlx-lora` (measured, with limits)

Research blocks L12 and L13 compared the two on the 100-message smishing guard set. With the untrained base model the two scorers
agree on 97 of 100 decisions (median logit difference 0.21). After training, the mlx-lora and peft-lora adapters agreed on
87 of 100 decisions and scored 0.97 and 0.84 on the guard. Two mlx-lora runs that differ only in seed agree on 93 of 100, and a second
peft-lora seed scored 0.90. Running in float32 instead of bfloat16 changed nothing. So the numerics are not the cause,
but with two or three runs per trainer on 100 items the data cannot say whether peft-lora is as good as mlx-lora. Treat the
two as similar, not interchangeable: if you switch trainers, let the guard judge the new version before it goes live.

## How it differs from `mlx-lora`

- The two use different numerics (PyTorch vs MLX) and different batch order, so adapters trained from the same seed are
  not identical. Research block L12 measures how often their decisions agree.
- The training loss, prompt masking, LoRA layers, rank, scale, optimiser (Adam, constant learning rate) and data split follow
  the `mlx-lm` defaults the existing trainer uses.
- Training runs in a subprocess of `python`, so a crash in PyTorch cannot take the server down.
- No quantised (QLoRA) or multi-GPU training. A model that does not fit on one device needs a smaller base or a bigger card.
