"""Can Ollama's logprobs replace the MLX scorer as the LoRA model's confidence?
Reads p(scam) from the label token's top_logprobs on the guard set (not test) and compares it with
the MLX logit probability.

  python research/check_ollama_logprobs.py --config research/mesh.sms.tune.yaml --model qwen3-sms-lora
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from measure_skills import auroc, ece  # noqa: E402
from slmesh.bus import Context  # noqa: E402
from slmesh.config import load_mesh  # noqa: E402
from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer  # noqa: E402
from slmesh.types import Step  # noqa: E402


def p_scam_from_logprobs(lps: list[dict]) -> float | None:
    """Find the token right after `"label": "` and turn its top_logprobs into p(scam)."""
    text = ""
    for t in lps:
        if text.rstrip().endswith('"label": "') or text.endswith('"label":"'):
            ms = mb = 0.0
            for c in t["top_logprobs"]:
                tok = c["token"].strip().lower()
                if tok and "scam".startswith(tok):
                    ms += math.exp(c["logprob"])
                elif tok and "benign".startswith(tok):
                    mb += math.exp(c["logprob"])
            return ms / (ms + mb) if ms + mb > 0 else None
        text += t["token"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); spec = cfg["learn"]["tune"]
    base = Path(a.config).parent
    node = load_mesh(a.config).nodes[spec["node"]]
    guard = [json.loads(l) for l in open(base / spec["guard"])]
    reg = json.loads((base / spec["dir"] / "registry.json").read_text())
    trainer = MlxLoraTrainer({k: v for k, v in spec["trainer"].items() if k != "type"})
    mlx = trainer.score_texts(node, [g["text"] for g in guard], Path(reg["versions"][reg["active"] - 1]["artifact"]))
    step = Step(node=node.name, task=node.adapter.kind, payload={})
    ol = []
    for g in guard:
        body = {"model": a.model, "messages": node.adapter.format(step, Context(user_text=g["text"])),
                "stream": False, "think": False, "logprobs": True, "top_logprobs": 5,
                "options": {"temperature": 0, "num_predict": 40}}
        req = urllib.request.Request(a.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=120).read())
        ol.append(p_scam_from_logprobs(r["logprobs"]) if "logprobs" in r else None)
    ok = [(p, q) for p, q in zip(ol, mlx) if p is not None]
    pairs = [(max(p, 1 - p), (p >= 0.5) == (g["label"] == "scam")) for p, g in zip(ol, guard) if p is not None]
    cs = sorted(c for c, _ in pairs)
    print(json.dumps({"with_distribution": len(ok), "n": len(guard),
                      "mean_abs_diff_vs_mlx": round(sum(abs(p - q) for p, q in ok) / len(ok), 4),
                      "max_abs_diff_vs_mlx": round(max(abs(p - q) for p, q in ok), 4),
                      "decision_agreement": sum((p >= .5) == (q >= .5) for p, q in ok) / len(ok),
                      "accuracy": sum(c for _, c in pairs) / len(pairs), "conf_ece": round(ece(pairs), 3),
                      "conf_auroc": round(auroc(pairs), 3), "min_conf": round(cs[0], 3),
                      "n_conf_below_0.9": sum(c < 0.9 for c in cs)}))


if __name__ == "__main__":
    main()
