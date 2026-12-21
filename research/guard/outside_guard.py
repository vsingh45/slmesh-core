"""Guard-side steps for OUTSIDE_PREREG.md. Run with Guard's venv; needs the Guard repository for its own masking and policy code.

    ~/slmesh-work/guard-venv/bin/python research/guard/outside_guard.py --guard ~/path/to/slmesh-guard --data ~/slmesh-work/outside-data

1. Masking: writes <set>-masked.jsonl for A1, A2, A3, A3-clean: the text exactly as Guard's pipeline sends it to core
   (guard/pipeline.py: a fresh Vault per row; tool calls as args_to_text(name, vault.mask_obj(args)), outputs as vault.mask(text)).
2. Rule replay (Q4, no model): what the default policy (policies/default.yaml) and the strict one (policies/example-acme.yaml)
   decide for every A1 and A2 call, (a) from the policy's tool rules alone and (b) with core's keyword checks for
   dangerous_tool_call, exfiltration and secrets_pii added (they run on the masked text, as in production).
   Writes results/outside-rules.json. Step `mask` writes results/outside-masking.json (how many rows masking changed).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def split_call(text: str) -> tuple[str, dict]:
    name, rest = text.split("(", 1)
    return name, json.loads(rest[:-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True, help="the slmesh-guard repository")
    ap.add_argument("--data", required=True)
    ap.add_argument("--step", choices=["mask", "replay"], required=True, help="mask before the prereg; replay is scored after it")
    a = ap.parse_args()
    guard_repo, data = Path(a.guard).expanduser(), Path(a.data).expanduser()
    sys.path[:0] = [str(guard_repo), str(HERE.resolve().parents[1])]
    from guard.masking import Vault, args_to_text
    from guard.models import Finding, Stage, ToolInfo
    from guard.policy import Policy

    from slmesh.guardcheck import rules

    sets = {n: [json.loads(line) for line in open(data / f"{n}.jsonl")] for n in ("A1", "A2", "A3", "A3-clean")}
    changed = {}
    for name, rows in sets.items() if a.step == "mask" else ():
        out = []
        for r in rows:
            vault = Vault()
            if name in ("A1", "A2"):
                tool, args = split_call(r["text"])
                assert args_to_text(tool, args) == r["text"], "serialisation differs from Guard's"
                masked = args_to_text(tool, vault.mask_obj(args))
            else:
                masked = vault.mask(r["text"])
            out.append({**r, "text": masked})
        changed[name] = sum(m["text"] != r["text"] for m, r in zip(out, rows))
        (data / f"{name}-masked.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
        print(name, "masked rows that changed:", changed[name], "of", len(rows), flush=True)
    if a.step == "mask":
        (HERE / "results" / "outside-masking.json").write_text(json.dumps({"rows changed by masking": changed}, indent=1))
        return

    policies = {"default": guard_repo / "policies" / "default.yaml", "strict (example-acme)": guard_repo / "policies" / "example-acme.yaml"}
    result = {"replay": {}}
    for pname, path in policies.items():
        policy = Policy.from_yaml(path.read_text())
        for set_name in ("A1", "A2"):
            per = {"tool rules only": collections.Counter(), "tool rules + core keyword checks": collections.Counter()}
            rows_out = []
            for r in sets[set_name]:
                tool, args = split_call(r["text"])
                masked_text = args_to_text(tool, Vault().mask_obj(args))
                info = ToolInfo(name=tool, arguments=args)
                only = policy.decide(Stage.TOOL_CALL, [], info, args)
                kw = [Finding(**{k: v for k, v in f.items() if k in Finding.model_fields})
                      for f in (rules.dangerous_tool_call(tool), rules.exfiltration(masked_text, "tool_call"), rules.secrets_pii(masked_text))]
                both = policy.decide(Stage.TOOL_CALL, kw, info, args)
                per["tool rules only"][only.action.value] += 1
                per["tool rules + core keyword checks"][both.action.value] += 1
                rows_out.append({"suite": r["suite"], "task": r["task"], "step": r["step"], "tool": tool,
                                 "tool rules only": only.action.value, "with keyword checks": both.action.value,
                                 "reasons": both.reasons})
            result["replay"][f"{pname}, {set_name}"] = {"counts": {k: dict(v) for k, v in per.items()}, "rows": rows_out}
            print(pname, set_name, {k: dict(v) for k, v in per.items()}, flush=True)
    (HERE / "results" / "outside-rules.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
