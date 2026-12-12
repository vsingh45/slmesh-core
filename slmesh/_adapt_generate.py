"""Run by `slmesh adapt` in the training environment (needs mlx_lm): reads {model, adapter, prompts, max_tokens, system} from stdin,
prints the model's answers as a JSON list. Temperature 0."""
import json
import sys

from mlx_lm import generate, load

spec = json.load(sys.stdin)
model, tok = load(spec["model"], adapter_path=spec.get("adapter"))
out = []
for p in spec["prompts"]:
    msgs = ([{"role": "system", "content": spec["system"]}] if spec.get("system") else []) + [{"role": "user", "content": p}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    out.append(generate(model, tok, prompt=prompt, max_tokens=spec.get("max_tokens", 200), verbose=False).strip())
print(json.dumps(out))
