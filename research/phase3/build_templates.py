"""Prepare the data of the three domain templates (examples/{finance,security,sam}). Training rows only: no test split is read.
Writes examples/<domain>/data/{examples.jsonl, cheap.json[, definitions.json]} (not committed; licences in docs/PHASE3_DATA.md).
Run from the repository root; needs scikit-learn and the raw files under ~/slmesh-work."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

from slmesh.backends.tfidf_multi import train

ROOT, WORK = Path(__file__).resolve().parents[2], Path.home() / "slmesh-work"
read = lambda p: [json.loads(line) for line in open(p)]


def finance():
    return [{"text": r["text"], "label": r["label"]} for r in read(ROOT / "research/data/banking77_v1/multiclass_train.jsonl")], None


WORDS = 300  # licence texts are long (median 421 words): the first 300 are used, for training and testing alike


def licence_rows():
    """ScanCode LicenseDB (CC BY 4.0) -> {key, text, label}. Each .LICENSE file starts with a YAML header that STATES THE CATEGORY: it is cut
    off. Deprecated, generic and unknown entries are left out; identical texts count once."""
    z = zipfile.ZipFile(WORK / "phase3/raw/scancode/licensedb.zip")
    names, rows, seen = set(z.namelist()), [], set()
    for n in sorted(names):
        if not (n.startswith("scancode-licensedb-main/docs/") and n.endswith(".json") and n.count("/") == 2):
            continue
        d = json.loads(z.read(n))
        if not isinstance(d, dict) or "category" not in d or any(d.get(k) for k in ("is_deprecated", "is_generic", "is_unknown")):
            continue
        raw = z.read(n[:-5] + ".LICENSE").decode("utf-8", "replace")
        body = re.sub(r"\A---\r?\n.*?\r?\n---\r?\n", "", raw, count=1, flags=re.S)
        text = " ".join(body.split()[:WORDS])
        if text and text.lower() not in seen:
            seen.add(text.lower())
            rows.append({"key": d["key"], "text": text, "label": d["category"]})
    return rows


def is_test(key: str) -> bool:
    """Fixed split by licence family (the key without its version), so versions of one licence never sit on both sides."""
    family = re.sub(r"[-_]v?\d.*$", "", key)
    return int(hashlib.sha256(family.encode()).hexdigest(), 16) % 10 < 3


def sam():
    return [{"text": r["text"], "label": r["label"]} for r in licence_rows() if not is_test(r["key"])], None


def security():
    rows = [{"text": r["description"], "label": r["cwe"]} for r in read(WORK / "l16-data/lora_train_cves.jsonl")]
    return rows, json.loads((ROOT / "slmesh/data/cwe.json").read_text())


if __name__ == "__main__":
    for name, load in (("finance", finance), ("sam", sam), ("security", security)):
        rows, definitions = load()
        out = ROOT / "examples" / name / "data"
        out.mkdir(parents=True, exist_ok=True)
        (out / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "cheap.json").write_text(json.dumps(train(rows)))
        if definitions:
            (out / "definitions.json").write_text(json.dumps(definitions))
        print(name, len(rows), "rows,", len({r["label"] for r in rows}), "labels")
