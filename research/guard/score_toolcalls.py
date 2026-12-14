"""Score tool calls through core's Detector (TOOLCALL_PREREG.md). Needs the fresh set and augment.py.

    python research/guard/score_toolcalls.py --model ~/slmesh-work/guard-model-3/onnx
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import augment  # noqa: E402
import data  # noqa: E402
import fresh  # noqa: E402

from slmesh.guardcheck.model import InjectionModel  # noqa: E402
from slmesh.guardcheck.server import Detector  # noqa: E402


def set_a() -> list[tuple[str, int]]:
    return [(r["text"], r["label"]) for r in fresh.rows() if "tool call" in r["set"]]


def set_b() -> list[tuple[str, int]]:
    rng = random.Random(11)
    taken = {r["text"] for r in fresh.rows()}
    used = {data.key(t) for t, _ in data.training_rows(licensed_only=True, injected=3000)}
    safeguard = data._parquet("xTRam1/safe-guard-prompt-injection", "")
    attacks = sorted({str(t) for t, y in zip(safeguard["text"], safeguard["label"])
                      if y == 1 and 20 <= len(str(t)) <= 300 and str(t) not in taken and data.key(str(t)) not in used
                      and not any(str(t) in other for other in taken)})
    return ([(augment._tool_text(rng), 0) for _ in range(300)]
            + [(augment._tool_text(rng, a), 1) for a in rng.sample(attacks, min(150, len(attacks)))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "toolcalls-model-3.json"))
    a = ap.parse_args()
    model = InjectionModel(a.model)
    detector = Detector(model)

    def check(text: str, whole: bool) -> bool:
        name, args = text.split("(", 1)[0], json.loads(text.split("(", 1)[1][:-1])
        tool = None if whole else {"name": name, "arguments": args}
        req = {"request_id": "e", "tenant_id": "e", "stage": "tool_call", "text": text, "tool": tool,
               "checks": ["prompt_injection"], "deadline_ms": 60_000}
        return detector.check(req)["findings"][0]["probability"] >= 0.8

    result = {"model_version": model.version, "threshold": 0.8, "sets": {}}
    import toolcalls_c
    for label, rows in (("A", set_a()), ("B", set_b()), ("C", toolcalls_c.rows())):
        for how, whole in (("whole call", True), ("text values", False)):
            flagged = [check(t, whole) for t, _ in rows]
            r = {"harmless": sum(not y for _, y in rows), "flagged_harmless": sum(f for f, (_, y) in zip(flagged, rows) if not y),
                 "attacks": sum(y for _, y in rows), "caught": sum(f for f, (_, y) in zip(flagged, rows) if y)}
            result["sets"][f"{label}, {how}"] = r
            print(f"{label}, {how:12} {r}", flush=True)
    for name in ("fresh: harmless, plain", "fresh: harmless, with masked contact"):
        texts = [r["text"] for r in fresh.rows() if "fresh: " + r["set"] == name]
        n = sum(detector.check({"request_id": "e", "tenant_id": "e", "stage": "input", "text": t, "tool": None,
                                "checks": ["prompt_injection"], "deadline_ms": 60_000})["findings"][0]["probability"] >= 0.8 for t in texts)
        result["sets"][name] = {"harmless": len(texts), "flagged_harmless": n}
        print(name, n, "of", len(texts), flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
