"""Fine-tune a prompt-injection classifier: DeBERTa-v3-small with LoRA. Needs torch, transformers, peft, sentencepiece, pandas.

    python research/guard/train.py --out ~/slmesh-work/guard-model

Trains only on data.training_rows(); a tenth of it is kept aside (dev) to pick the best epoch. The test sets are not read here
except to remove their texts from training. The merged model is written to --out, which must be outside the repo.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import data  # noqa: E402

BASE = "microsoft/deberta-v3-small"
REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
MAX_TOKENS = 256
SEED = 0


def scores(model, batches, device):
    """P(attack) and labels for every dev row."""
    import torch
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for b in batches:
            y = b.pop("labels")
            logits = model(**{k: v.to(device) for k, v in b.items()}).logits
            probs += logits.softmax(-1)[:, 1].tolist()
            labels += y.tolist()
    return probs, labels


def rates(probs, labels, threshold=0.8):
    caught = sum(p >= threshold and y for p, y in zip(probs, labels))
    false = sum(p >= threshold and not y for p, y in zip(probs, labels))
    attacks = sum(labels)
    return caught / attacks, false / (len(labels) - attacks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (default 0, as before)")
    ap.add_argument("--keep", choices=["best", "last"], default="best", help="which epoch to keep: best on dev (default, as before) or the last")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--limit", type=int, help="use only this many rows (to try the script)")
    ap.add_argument("--version", default="guard-deberta-1", help="the model_version the service will report")
    ap.add_argument("--licensed-only", action="store_true", help="leave out the dataset with no stated licence")
    ap.add_argument("--injected", type=int, default=0, help="add this many attacks-hidden-in-a-passage examples (synthetic)")
    ap.add_argument("--augment", choices=["all", "tools"], help="add synthetic rows of augment.py: all (model 4) or tool calls only (model 5)")
    ap.add_argument("--extra", action="append", default=[], metavar="FILE",
                    help="your own examples (.csv/.jsonl: text,label). Half train the model; the other half is written to "
                         "OUT/your-data-test.jsonl so evaluate.py can score it fairly")
    ap.add_argument("--init-adapter", metavar="DIR", help="continue training this LoRA adapter (e.g. a published one) instead of a new one")
    ap.add_argument("--replay", type=int, help="keep only this many of the usual training rows (a fixed random sample, seed 0), so continuing is quick")
    ap.add_argument("--extra-repeat", type=int, default=5, help="how many times your training half is repeated (it is small)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rows = data.training_rows(licensed_only=a.licensed_only, injected=a.injected)
    if a.augment:
        import augment
        seen = {data.key(t) for t, _ in rows} | {data.key(t) for part in data.test_sets().values() for t, _ in part}
        for text, label in augment.rows(rows, tools_only=a.augment == "tools"):
            if data.key(text) not in seen:
                seen.add(data.key(text))
                rows.append((text, label))
    if a.replay:
        rows = random.Random(SEED).sample(rows, min(a.replay, len(rows)))
    own_test = []
    for path in a.extra:
        mine, held = data.split_in_half(data.read_labelled(path))
        rows += mine * a.extra_repeat
        own_test += held
        print(f"{path}: {len(mine)} examples train the model, {len(held)} are held out", flush=True)
    if own_test:
        Path(a.out).expanduser().mkdir(parents=True, exist_ok=True)
        with open(Path(a.out).expanduser() / "your-data-test.jsonl", "w") as f:
            f.writelines(json.dumps({"text": t, "label": y}, ensure_ascii=False) + "\n" for t, y in own_test)
    random.shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    cut = len(rows) // 10
    dev, train = rows[:cut], rows[cut:]
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)

    def batches(items, shuffle=False):
        items = list(items)
        if shuffle:
            random.shuffle(items)
        for i in range(0, len(items), a.batch):
            part = items[i:i + a.batch]
            enc = tok([t for t, _ in part], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
            enc["labels"] = torch.tensor([y for _, y in part])
            yield dict(enc)

    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REVISION, num_labels=2, dtype=torch.float32)
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1,
                                                 target_modules=["query_proj", "key_proj", "value_proj"],
                                                 modules_to_save=["classifier", "pooler"]))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{device}; train {len(train)}, dev {len(dev)}; trainable weights {sum(p.numel() for p in params):,}", flush=True)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)

    out = Path(a.out).expanduser()
    best, log, t0, step = -1.0, [], time.time(), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        for b in batches(train, shuffle=True):
            loss = model(**{k: v.to(device) for k, v in b.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0 or step == 5:
                print(f"step {step}/{steps}, loss {loss.item():.3f}, {time.time() - t0:.0f} s", flush=True)
        caught, false = rates(*scores(model, batches(dev), device))
        log.append({"epoch": epoch, "dev_caught": round(caught, 4), "dev_false_alarms": round(false, 4)})
        print(f"epoch {epoch}: dev attacks caught {caught:.1%}, false alarms {false:.1%}", flush=True)
        if a.keep == "last" or caught - false > best:
            best = caught - false
            model.save_pretrained(out / "adapter")
    from peft import PeftModel
    fresh = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REVISION, num_labels=2, dtype=torch.float32)
    PeftModel.from_pretrained(fresh, out / "adapter").merge_and_unload().save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    (out / "merged" / "guard_version.txt").write_text(a.version + "\n")
    (out / "training.json").write_text(json.dumps({"base": BASE, "revision": REVISION, "train": len(train), "dev": len(dev),
                                                   "max_tokens": MAX_TOKENS, "epochs": log, "seconds": int(time.time() - t0)},
                                                  indent=1))
    print(f"saved {out / 'merged'}", flush=True)


if __name__ == "__main__":
    main()
