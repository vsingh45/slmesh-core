"""Manifest for the 'public mix' rows of the fresh test set (the 424/500 result).

Source rows come from xTRam1/safe-guard-prompt-injection (no stated licence): scored only, never trained on or
redistributed. This writes row positions, labels and SHA-256 hashes, not text, so the rows can be re-checked by anyone
who rebuilds the set with fresh.py (seed 4) from the pinned revision.
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import data

path = data.DATA / "fresh-test.jsonl"
raw = path.read_bytes()
rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
mix = [(i, r) for i, r in enumerate(rows) if r["set"] == "public mix"]
out = {
    "source": "xTRam1/safe-guard-prompt-injection",
    "revision_prefix": data.SOURCES["xTRam1/safe-guard-prompt-injection"][0] if hasattr(data, "SOURCES") else "a3a877d608",
    "licence": "none stated",
    "use": "scored only; never trained on or redistributed; no text in this file",
    "build": "research/guard/fresh.py, random.Random(4)",
    "file_sha256": hashlib.sha256(raw).hexdigest(),
    "rows": [{"row": i, "label": r["label"], "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()} for i, r in mix],
}
Path(__file__).parent.joinpath("results", "fresh-public-mix-manifest.json").write_text(json.dumps(out, indent=1) + "\n")
print(len(mix), "rows;", sum(r["label"] for _, r in mix), "attacks")
