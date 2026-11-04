"""Capture raw model outputs from a live mesh into tests/fixtures/<node>.jsonl.

  python research/capture_fixtures.py examples/link-checker/mesh.yaml --n 20

Stratified: half scam, half benign, mixed difficulty. Each row stores the
messages sent, the raw text returned and the current parse result, so parse
tests can replay real output shapes without a model.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from slmesh.bus import Context
from slmesh.config import load_mesh
from slmesh.types import Step

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data", default=str(ROOT / "research/data/linkcheck_v0.jsonl"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "tests/fixtures"))
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    rng = random.Random(0)
    scam = [r for r in rows if r["label"] == "scam"]
    ben = [r for r in rows if r["label"] == "benign"]
    rng.shuffle(scam), rng.shuffle(ben)
    items = (scam[: a.n // 2] + ben[: a.n - a.n // 2])
    mesh = load_mesh(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, node in mesh.nodes.items():
        sel = [r for r in items if r["label"] == "scam"] if name == "act" else items
        with open(out / f"{name}.jsonl", "w") as f:
            for r in sel:
                ctx = Context(user_text=r["text"])
                if name == "security":
                    pass
                step = Step(node=name, task=node.adapter.kind,
                            payload={"verdict": r["label"]} if name in ("act", "explain") else {})
                msgs = node.adapter.format(step, ctx)
                comp = node.backend.chat(node.model, msgs, temperature=0.0,
                                         max_tokens=node.max_tokens, stop=node.adapter.stop)
                try:
                    parsed = node.adapter.parse(comp.text)
                except Exception as e:  # noqa: BLE001
                    parsed = {"_error": str(e)}
                f.write(json.dumps({"id": r["id"], "label": r["label"], "input": r["text"],
                                    "messages": msgs, "raw": comp.text, "parsed": parsed}) + "\n")
        print(f"{name}: {len(sel)} rows")


if __name__ == "__main__":
    main()
