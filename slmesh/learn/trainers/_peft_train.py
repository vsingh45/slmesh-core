"""LoRA training with transformers + peft; runs in the peft interpreter (a subprocess of the tool).

Mirrors `mlx_lm.lora` as `MlxLoraTrainer.command` calls it: LoRA (rank 8, scale 20, no dropout) on every linear
layer of the LAST --num-layers transformer blocks, Adam at a constant learning rate, batches of --batch-size,
--iters optimizer steps, loss only on the assistant turn (prompt masked), a validation loss printed every
--steps-per-eval steps. Data: <data>/train.jsonl and valid.jsonl, each row {"messages": [..., assistant]}.
"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from _peft_common import LORA_TARGETS, load_base, pick_device, pick_dtype


def encode(tok, msgs, max_len):
    """(token ids, index where the assistant turn starts), rendered like mlx-lm: the prompt is everything before the
    assistant turn rendered with add_generation_prompt, so Qwen3's empty think block is part of the trained turn."""
    full = tok.encode(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)
    start = len(tok.encode(tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True),
                           add_special_tokens=False))
    return full[:max_len], start


def collate(rows, pad_id, device):
    width = max(len(ids) for ids, _ in rows)
    x = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    tgt = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, (ids, start) in enumerate(rows):
        x[i, :len(ids)] = torch.tensor(ids)
        mask[i, :len(ids)] = 1
        tgt[i, start:len(ids)] = torch.tensor(ids[start:])
    return x.to(device), mask.to(device), tgt.to(device)


def loss_fn(model, batch):
    x, mask, tgt = batch
    logits = model(input_ids=x, attention_mask=mask).logits.float()
    n = (tgt[:, 1:] != -100).sum().clamp(min=1)
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                                           ignore_index=-100, reduction="sum")
    return ce / n


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--adapter-path", required=True)
    a.add_argument("--iters", type=int, required=True)
    a.add_argument("--batch-size", type=int, default=4)
    a.add_argument("--num-layers", type=int, default=8)
    a.add_argument("--learning-rate", type=float, default=1e-4)
    a.add_argument("--max-seq-length", type=int, default=1024)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps-per-eval", type=int, default=50)
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--scale", type=float, default=20.0)
    a.add_argument("--device", default="auto")
    a.add_argument("--dtype", default="auto")
    args = a.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    rd = lambda n: [json.loads(line) for line in open(Path(args.data) / f"{n}.jsonl")]  # noqa: E731
    train = [encode(tok, r["messages"], args.max_seq_length) for r in rd("train")]
    valid = [encode(tok, r["messages"], args.max_seq_length) for r in rd("valid")]

    model = load_base(args.model, dtype, device)
    n_layers = model.config.num_hidden_layers
    n = n_layers if args.num_layers <= 0 else min(args.num_layers, n_layers)  # like mlx-lm, <= 0 means all layers
    cfg = LoraConfig(r=args.rank, lora_alpha=args.scale * args.rank, lora_dropout=0.0, target_modules=LORA_TARGETS,
                     layers_to_transform=list(range(n_layers - n, n_layers)), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    print(f"device={device} dtype={dtype} train={len(train)} valid={len(valid)} iters={args.iters} "
          f"lora_layers={n}/{n_layers}", flush=True)

    def val_loss():
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(valid), args.batch_size):
                chunk = valid[i:i + args.batch_size]
                tot += float(loss_fn(model, collate(chunk, pad_id, device))) * len(chunk)
                cnt += len(chunk)
        model.train()
        return tot / max(cnt, 1)

    model.train()
    order, pos, last = [], 0, float("nan")
    rng = random.Random(args.seed)
    for it in range(1, args.iters + 1):
        if pos + args.batch_size > len(order):  # next epoch: reshuffle (a short tail batch is wrapped, not dropped)
            order = order[pos:] + rng.sample(range(len(train)), len(train))
            pos = 0
        idx = order[pos:pos + args.batch_size]
        pos += args.batch_size
        loss = loss_fn(model, collate([train[i] for i in idx], pad_id, device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
        if it == 1 or it % max(1, args.steps_per_eval // 4) == 0:
            print(f"Iter {it}: Train loss {last:.3f}", flush=True)
        if it % args.steps_per_eval == 0 or it == args.iters:
            print(f"Iter {it}: Val loss {val_loss():.3f}", flush=True)
    if not math.isfinite(last):
        raise SystemExit("training loss is not finite")
    Path(args.adapter_path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter_path)
    print(f"saved adapter to {args.adapter_path}", flush=True)


if __name__ == "__main__":
    main()
