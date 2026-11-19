"""Runs in the MLX interpreter (a subprocess; the tool itself never imports mlx).

stdin : {"model": path-or-hf-id, "adapter": dir or null, "items": [{"messages": [...]}],
         "completions": {"scam": "...", "benign": "..."}}
stdout: {"p_scam": [...]}   p = sigmoid(logp(scam completion) - logp(benign completion))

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

    out = []
    for it in spec["items"]:
        msgs = it["messages"]
        prompt = ids(msgs, True)
        score = {}
        for label, comp in spec["completions"].items():
            full = ids(msgs + [{"role": "assistant", "content": comp}], False)
            if full[:len(prompt)] != prompt:
                raise SystemExit("chat template: prompt is not a prefix of the full rendering")
            score[label] = logp(prompt, full)
        d = score["scam"] - score["benign"]
        out.append(1.0 / (1.0 + math.exp(-max(min(d, 50.0), -50.0))))
    json.dump({"p_scam": out}, sys.stdout)


if __name__ == "__main__":
    main()
