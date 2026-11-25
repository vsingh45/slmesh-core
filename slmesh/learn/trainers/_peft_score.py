"""Scores completions with transformers (+ an optional peft adapter); runs in the peft interpreter (a subprocess).

Same stdin/stdout contract as _mlx_score.py: stdin {"model", "adapter", "items": [{"messages": [...]}],
"completions": {label: text}, "device"?, "dtype"?}; stdout {"logps", "probs", "p_scam"?}. Each label's completion is the
assistant turn rendered by the same chat template as in training, and its log-prob is the sum of the token log-probs
read from the model's logits, so the guard compares like with like across trainers.
"""
import json
import math
import sys

import torch
from transformers import AutoTokenizer

from _peft_common import clear_cache, load_base, pick_device, pick_dtype


def main():
    spec = json.load(sys.stdin)
    device = pick_device(spec.get("device", "auto"))
    dtype = pick_dtype(spec.get("dtype", "auto"), device)
    tok = AutoTokenizer.from_pretrained(spec["model"])
    model = load_base(spec["model"], dtype, device)
    if spec.get("adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, spec["adapter"])
    model.eval()
    labels = list(spec["completions"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = lambda msgs, gen: tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen),  # noqa: E731
                                       add_special_tokens=False)
    logps = {k: [] for k in labels}
    with torch.no_grad():
        for it in spec["items"]:
            clear_cache(device)
            msgs = it["messages"]
            prompt = ids(msgs, True)
            fulls = []
            for lab in labels:
                full = ids(msgs + [{"role": "assistant", "content": spec["completions"][lab]}], False)
                if full[:len(prompt)] != prompt:
                    raise SystemExit("chat template: prompt is not a prefix of the full rendering")
                fulls.append(full)
            for i in range(0, len(labels), 16):
                part = fulls[i:i + 16]
                width = max(len(f) for f in part) - 1
                x = torch.full((len(part), width), pad_id, dtype=torch.long)
                tgt = torch.zeros((len(part), width), dtype=torch.long)
                att = torch.zeros((len(part), width), dtype=torch.long)
                msk = torch.zeros((len(part), width))
                for j, f in enumerate(part):
                    n = len(f) - 1
                    x[j, :n] = torch.tensor(f[:-1])
                    tgt[j, :n] = torch.tensor(f[1:])
                    att[j, :n] = 1
                    msk[j, len(prompt) - 1:n] = 1.0
                logits = model(input_ids=x.to(device), attention_mask=att.to(device)).logits.float()
                lp = torch.log_softmax(logits, dim=-1)
                tok_lp = lp.gather(2, tgt.to(device)[:, :, None])[:, :, 0].cpu()
                for lab, v in zip(labels[i:i + 16], (tok_lp * msk).sum(dim=1).tolist()):
                    logps[lab].append(float(v))
    probs = {k: [] for k in labels}
    for i in range(len(spec["items"])):
        m = max(logps[k][i] for k in labels)
        z = sum(math.exp(logps[k][i] - m) for k in labels)
        for k in labels:
            probs[k].append(math.exp(logps[k][i] - m) / z)
    res = {"logps": logps, "probs": probs}
    if "scam" in logps and "benign" in logps:
        res["p_scam"] = [1.0 / (1.0 + math.exp(-max(min(s - b, 50.0), -50.0)))
                         for s, b in zip(logps["scam"], logps["benign"])]
    json.dump(res, sys.stdout)


if __name__ == "__main__":
    main()
