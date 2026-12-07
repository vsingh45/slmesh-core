"""The tuned Qwen3-0.6B baseline of each domain (fixed recipe, research/PHASE3_PREREG.md). Dev: 300 rows drawn from the training pool (seed
13/14/15) and removed from training; no test item is read. LoRA with mlx-lm on mlx-community/Qwen3-0.6B-bf16: the request as the only user turn,
the label as the answer, thinking off; 8 layers, batch 8, lr 1e-4, iterations min(1500, 3 epochs), seed 0.
Memory change (2026-12-07, before registration and before any test): security and SAM texts are long and batch 8 crashed the GPU, so they use batch 2 with 4 accumulated steps, four times as
many iterations (same effective batch and number of updates) and gradient checkpointing. Finance was trained with plain batch 8. No other change; no recipe was tuned.

  python tune_small.py all     (writes under ~/slmesh-work/phase3/qwen; dev row numbers to research/phase3/items/*_dev.txt)"""
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import build_templates as B  # noqa: E402

BASE = "mlx-community/Qwen3-0.6B-bf16"
OUT = Path.home() / "slmesh-work/phase3/qwen"
DOMAINS = {"finance": (B.finance, 13), "security": (B.security, 14), "sam": (B.sam, 15)}


def split(domain: str):
    load, seed = DOMAINS[domain]
    rows = load()[0]
    dev = set(random.Random(seed).sample(range(len(rows)), 300))
    return [r for i, r in enumerate(rows) if i not in dev], [rows[i] for i in sorted(dev)], sorted(dev)


def main(domain: str):
    from mlx_lm import generate, load
    train, dev, dev_numbers = split(domain)
    work = OUT / domain
    (work / "data").mkdir(parents=True, exist_ok=True)
    (HERE / "items" / f"{domain}_dev.txt").write_text("\n".join(map(str, dev_numbers)) + "\n")
    _, tok = load(BASE)
    prompt = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
    for name, rows in (("train", train), ("valid", dev[:50])):
        (work / "data" / f"{name}.jsonl").write_text("".join(json.dumps({"text": prompt(r["text"]) + r["label"] + "<|im_end|>"}) + "\n" for r in rows))
    iters = min(1500, 3 * len(train) // 8)
    long = domain != "finance"
    batch, accumulate = (2, 4) if long else (8, 1)
    print(domain, "train", len(train), "dev", len(dev), "iterations", iters, flush=True)
    subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "--model", BASE, "--train", "--data", str(work / "data"), "--adapter-path", str(work / "adapters"),
                    "--iters", str(iters * accumulate), "--batch-size", str(batch),
                    "--grad-accumulation-steps", str(accumulate), *(["--grad-checkpoint"] if long else []), "--num-layers", "8", "--learning-rate", "1e-4", "--seed", "0",
                    "--steps-per-report", "100", "--steps-per-eval", "500", "--save-every", str(iters * accumulate)], check=True)
    model, tok = load(BASE, adapter_path=str(work / "adapters"))
    hits = sum(generate(model, tok, prompt=prompt(r["text"]), max_tokens=16, verbose=False).strip().lower() == r["label"].lower() for r in dev)
    record = {"domain": domain, "train_rows": len(train), "iterations": iters, "dev_accuracy": hits / len(dev),
              "adapter_sha256": hashlib.sha256((work / "adapters" / "adapters.safetensors").read_bytes()).hexdigest()}
    (work / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    for d in (DOMAINS if sys.argv[1] == "all" else sys.argv[1:]):
        main(d)
