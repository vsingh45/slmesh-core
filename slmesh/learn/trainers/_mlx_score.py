"""Runs in the MLX interpreter (a subprocess; the tool itself never imports mlx).

stdin : {"model": path-or-hf-id, "adapter": dir or null, "items": [{"messages": [...]}],
         "completions": {"scam": "...", "benign": "..."}}
stdout: {"logps": {label: [...]}, "probs": {label: [...]}, "p_scam": [...] (only if scam+benign given)}
        probs = softmax over the supplied completions' sequence log-probs (any number of labels);
        p_scam = sigmoid(logp(scam completion) - logp(benign completion)) = the 2-label special case

The two completions are scored in the same chat-template rendering used for training, so the
shared template tokens (Qwen3's empty think block) cancel and only the label tokens differ. This
gives a probability read from the model's own logits instead of a self-reported confidence.
"""
import json
import math
import sys

import mlx.core as mx
from mlx_lm import load


def main() -> None:
    spec = json.load(sys.stdin)
    model, tok = load(spec["model"], adapter_path=spec.get("adapter"))

    def ids(msgs, gen):
        return tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=gen, tokenize=False))

    def logp(prompt_ids, full_ids):
        logits = model(mx.array([full_ids[:-1]]))
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = mx.array(full_ids[1:])
        tok_lp = mx.take_along_axis(lp[0], tgt[:, None], axis=1)[:, 0]
        return float(tok_lp[len(prompt_ids) - 1:].sum().item())

    def batched(msgs, prompt, chunk=16):
        """Same log-probs as logp(), but many completions per forward pass (for large label sets).
        Right padding is harmless under causal attention; only real target positions are summed."""
        labels = list(spec["completions"])
        fulls = []
        for lab in labels:
            full = ids(msgs + [{"role": "assistant", "content": spec["completions"][lab]}], False)
            if full[:len(prompt)] != prompt:
                raise SystemExit("chat template: prompt is not a prefix of the full rendering")
            fulls.append(full)
        score = {}
        for i in range(0, len(labels), chunk):
            part = fulls[i:i + chunk]
            width = max(len(f) for f in part) - 1
            x = mx.array([f[:-1] + [0] * (width - (len(f) - 1)) for f in part])
            tgt = mx.array([f[1:] + [0] * (width - (len(f) - 1)) for f in part])
            logits = model(x).astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            tok_lp = mx.take_along_axis(lp, tgt[:, :, None], axis=2)[:, :, 0]
            mask = mx.array([[1.0 if len(prompt) - 1 <= t < len(f) - 1 else 0.0 for t in range(width)] for f in part])
            tot = (tok_lp * mask).sum(axis=1)
            for lab, v in zip(labels[i:i + chunk], tot.tolist()):
                score[lab] = float(v)
        return score

    logps: dict[str, list[float]] = {k: [] for k in spec["completions"]}
    out = []
    # Free MLX's buffer cache after every item. Items are scored independently, so this changes no number; without it
    # the cache grows with each item (24 GB after about 150 items x 77 labels) until the machine runs out of swap.
    clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", lambda: None)
    for it in spec["items"]:
        clear()
        msgs = it["messages"]
        prompt = ids(msgs, True)
        score = {}
        if len(spec["completions"]) > 8 or spec.get("batched"):
            for k, v in batched(msgs, prompt).items():
                logps[k].append(v)
            continue
        for label, comp in spec["completions"].items():
            full = ids(msgs + [{"role": "assistant", "content": comp}], False)
            if full[:len(prompt)] != prompt:
                raise SystemExit("chat template: prompt is not a prefix of the full rendering")
            score[label] = logp(prompt, full)
        for k, v in score.items():
            logps[k].append(v)
        if "scam" in score and "benign" in score:
            d = score["scam"] - score["benign"]
            out.append(1.0 / (1.0 + math.exp(-max(min(d, 50.0), -50.0))))
    probs: dict[str, list[float]] = {k: [] for k in logps}
    for i in range(len(spec["items"])):
        m = max(logps[k][i] for k in logps)
        z = sum(math.exp(logps[k][i] - m) for k in logps)
        for k in logps:
            probs[k].append(math.exp(logps[k][i] - m) / z)
    res = {"logps": logps, "probs": probs}
    if out:
        res["p_scam"] = out
    json.dump(res, sys.stdout)


if __name__ == "__main__":
    main()
