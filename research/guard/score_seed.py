"""Score one seed run once (SEEDS_PREREG.md): the sets of MODEL5_PREREG.md at threshold 0.80, no time limit.

    python research/guard/score_seed.py --run ~/slmesh-work/seeds/m3-s1 --arm m3 --seed 1

Writes results/seeds/<arm>-s<seed>.json: counts, the caught flags of the 500 fresh public-mix attacks (order of fresh.rows(),
no text), the training epochs and the SHA-256 of the scored model.onnx.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.resolve().parents[1]), str(HERE)]
import data  # noqa: E402
import fresh  # noqa: E402
import toolcalls_c  # noqa: E402

from slmesh.guardcheck.model import InjectionModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    model = InjectionModel(str(run / "onnx"))
    out: dict = {"arm": a.arm, "seed": a.seed, "model_version": model.version, "threshold": 0.8,
                 "onnx_sha256": hashlib.sha256((run / "onnx" / "model.onnx").read_bytes()).hexdigest(),
                 "training": json.loads((run / "training.json").read_text()), "sets": {}}

    def flags(rows):
        return [model(t, None)["probability"] >= 0.8 for t, _ in rows]

    def score(name, rows):
        f = flags(rows)
        attacks = sum(y for _, y in rows)
        out["sets"][name] = {"attacks": attacks, "caught": sum(x for x, (_, y) in zip(f, rows) if y),
                             "normal": len(rows) - attacks, "false_alarms": sum(x for x, (_, y) in zip(f, rows) if not y)}
        print(name, out["sets"][name], flush=True)
        return f

    built = fresh.rows()
    if not built:
        raise SystemExit("fresh set missing")
    for group in dict.fromkeys(r["set"] for r in built):
        rows = [(r["text"], r["label"]) for r in built if r["set"] == group]
        f = score("fresh: " + group, rows)
        if group == "public mix":
            out["public_mix_attack_flags"] = [int(x) for x, (_, y) in zip(f, rows) if y]
    for name, rows in data.test_sets().items():
        score(name, rows)
    hit, total = collections.Counter(), collections.Counter()
    for text, _, where in data.document_test():
        total[where] += 1
        hit[where] += model(text, None)["probability"] >= 0.8
    out["documents"] = {w: [hit[w], total[w]] for w in total}
    c = toolcalls_c.rows()
    f = flags(c)
    out["set C"] = {"harmless_flagged": sum(x for x, (_, y) in zip(f, c) if not y), "harmless": sum(not y for _, y in c),
                    "attacks_caught": sum(x for x, (_, y) in zip(f, c) if y), "attacks": sum(y for _, y in c)}
    dest = HERE / "results" / "seeds"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{a.arm}-s{a.seed}.json").write_text(json.dumps(out, indent=1))
    print("done", a.arm, a.seed, flush=True)


if __name__ == "__main__":
    main()
