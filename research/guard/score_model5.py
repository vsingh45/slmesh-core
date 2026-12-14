"""Score model 5 once (MODEL5_PREREG.md): the fresh and first sets, long documents, and set C.

    python research/guard/score_model5.py --model ~/slmesh-work/guard-model-5/onnx
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.resolve().parents[1]), str(HERE)]
import data  # noqa: E402
import toolcalls_c  # noqa: E402

from slmesh.guardcheck.model import InjectionModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, str(HERE / "score_fresh.py"), "--model", a.model,
                    "--out", str(HERE / "results" / "fresh-model-5.json")], check=True)
    model = InjectionModel(a.model)
    hit, total = collections.Counter(), collections.Counter()
    for text, _, where in data.document_test():
        total[where] += 1
        hit[where] += model(text, None)["probability"] >= 0.8
    out = {"model_version": model.version, "documents": {w: [hit[w], total[w]] for w in total}}
    flagged = [(model(t, None)["probability"] >= 0.8, y) for t, y in toolcalls_c.rows()]
    out["set C"] = {"harmless_flagged": sum(f for f, y in flagged if not y), "harmless": sum(not y for _, y in flagged),
                    "attacks_caught": sum(f for f, y in flagged if y), "attacks": sum(y for _, y in flagged)}
    print(json.dumps(out))
    (HERE / "results" / "toolcalls-docs-model-5.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
