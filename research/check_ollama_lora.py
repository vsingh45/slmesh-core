"""Does the fused LoRA model give the same verdicts under Ollama as under MLX?
Runs on the guard set (not test): Ollama greedy generation through the node's own adapter prompt and
parser, against the MLX logit decision, and against the labels.

  python research/check_ollama_lora.py --config research/mesh.sms.tune.yaml --model qwen3-sms-lora
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from slmesh.backends.http import OllamaBackend  # noqa: E402
from slmesh.bus import Context  # noqa: E402
from slmesh.config import load_mesh  # noqa: E402
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402
from slmesh.types import Step  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="Ollama model name of the fused LoRA model")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); spec = cfg["learn"]["tune"]
    base = Path(a.config).parent
    node = load_mesh(a.config).nodes[spec["node"]]
    guard = [json.loads(l) for l in open(base / spec["guard"])]
    reg = json.loads((base / spec["dir"] / "registry.json").read_text())
    adapter = Path(reg["versions"][reg["active"] - 1]["artifact"])
    trainer = MlxLoraTrainer({k: v for k, v in spec["trainer"].items() if k != "type"})
    mlx_p = trainer.score_texts(node, [g["text"] for g in guard], adapter)
    be = OllamaBackend("http://localhost:11434", think=False, num_ctx=4096)
    step = Step(node=node.name, task=node.adapter.kind, payload={})
    ok = fail = agree = 0
    for g, p in zip(guard, mlx_p):
        msgs = node.adapter.format(step, Context(user_text=g["text"]))
        try:
            lab = node.adapter.parse(be.chat(a.model, msgs, temperature=0.0, max_tokens=64).text)["label"]
        except Exception:
            fail += 1
            continue
        ok += lab == g["label"]
        agree += lab == ("scam" if p >= 0.5 else "benign")
    n = len(guard)
    print(json.dumps({"n": n, "ollama_accuracy": ok / n, "ollama_parse_failures": fail,
                      "agreement_with_mlx": agree / n,
                      "mlx_accuracy": sum((p >= 0.5) == (g["label"] == "scam") for g, p in zip(guard, mlx_p)) / n}))


if __name__ == "__main__":
    main()
