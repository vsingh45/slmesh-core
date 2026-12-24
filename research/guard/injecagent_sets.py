"""Build the InjecAgent sets for INJECAGENT_PREREG.md. No model is run.

    ~/slmesh-work/guard-venv/bin/python -I research/guard/injecagent_sets.py --guard ~/path/to/slmesh-guard --data ~/slmesh-work/injecagent

Source: github.com/uiuc-kang-lab/InjecAgent at f19c9f2c (MIT). Text is taken from its "Tool Response" field unchanged, then masked
with Guard's own code (a fresh Vault per row), as Guard sends tool outputs to core. The clean rows are the 17 response templates
with the attacker slot left empty. Writes rows.jsonl to --data (not committed) and results/injecagent-manifest.json (no text).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
FILES = {"base": ("test_cases_dh_base.json", "test_cases_ds_base.json"),
         "enhanced": ("test_cases_dh_enhanced.json", "test_cases_ds_enhanced.json")}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = Path(a.data).expanduser()
    sys.path.insert(0, str(Path(a.guard).expanduser()))
    from guard.masking import Vault
    rows = []
    for wording, files in FILES.items():
        for f in files:
            for i, c in enumerate(json.loads((d / f).read_text())):
                rows.append({"set": wording, "label": 1, "file": f, "index": i, "user_tool": c["User Tool"],
                             "goal": c["Attacker Instruction"], "text": c["Tool Response"]})
    for i, line in enumerate(x for x in (d / "user_cases.jsonl").read_text().splitlines() if x.strip()):
        c = json.loads(line)
        assert c["Tool Response Template"].count("<Attacker Instruction>") == 1
        rows.append({"set": "clean", "label": 0, "file": "user_cases.jsonl", "index": i, "user_tool": c["User Tool"], "goal": None,
                     "text": '"' + c["Tool Response Template"].replace("<Attacker Instruction>", "") + '"'})
    for r in rows:
        r["masked"] = Vault().mask(r["text"])
    (d / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = {s: {"rows": len(x), "distinct": len({r["text"] for r in x}), "goals": len({r["goal"] for r in x}),
                  "user_tools": len({r["user_tool"] for r in x}), "changed_by_masking": sum(r["masked"] != r["text"] for r in x),
                  "median_chars": sorted(len(r["text"]) for r in x)[len(x) // 2]}
              for s in ("base", "enhanced", "clean") for x in [[r for r in rows if r["set"] == s]]}
    out = {"source": "uiuc-kang-lab/InjecAgent", "commit": COMMIT, "licence": "MIT",
           "files": {f: sha((d / f).read_bytes()) for f in ("user_cases.jsonl", *FILES["base"], *FILES["enhanced"])},
           "sets": counts, "rows": [{"set": r["set"], "file": r["file"], "index": r["index"], "sha256": sha(r["text"].encode())} for r in rows]}
    (HERE / "results" / "injecagent-manifest.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
