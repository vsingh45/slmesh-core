"""Draw and freeze the Phase 3 test items: writes ids only to research/phase3/items/ (run once, before registration; refuses to overwrite).
Needs the files of earlier blocks under ~/slmesh-work. No model is asked anything here."""
import glob
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, WORK, OUT = HERE.parents[1], Path.home() / "slmesh-work", HERE / "items"
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
import build_templates as B  # noqa: E402
import l16_data as D  # noqa: E402

read = lambda p: [json.loads(line) for line in open(p)]
norm = lambda t: " ".join(t.lower().split())


def finance():
    """Banking77 test rows whose text no saved language-model run of earlier blocks contains."""
    seen = set()
    for p in glob.glob(str(WORK / "l18/**/*.jsonl"), recursive=True) + glob.glob(str(WORK / "l17/data/*.jsonl")) + glob.glob(str(WORK / "phase2/items/*.jsonl")):
        for line in open(p):
            for m in re.findall(r'"(?:text|bare|input|prompt|question)":\s*"((?:[^"\\]|\\.)*)"', line):
                seen.add(norm(json.loads(f'"{m}"')))
    blob = "\n".join(seen)
    rows = [r for r in read(ROOT / "research/data/banking77_v1/multiclass_test.jsonl") if norm(r["text"]) not in blob]
    return random.Random(13).sample(sorted(r["id"] for r in rows), 2000), len(rows)


def cves():
    used = set()
    for p in ["l16-data/fresh_cves.jsonl", "l16-data/lora_train_cves.jsonl", "l17/data/cve_dev.jsonl", "l17/data/cve_test.jsonl",
              "phase2/final/items.jsonl", "phase2/final2/items.jsonl"]:
        used |= {r["id"].replace("cwe:", "") for r in read(WORK / p)}
    for p in glob.glob(str(WORK / "l18/**/*.jsonl"), recursive=True):
        used |= set(re.findall(r"CVE-\d{4}-\d+", Path(p).read_text()))
    used |= D.ctibench_ids()
    seen = {norm(r["description"]) for p in ["l16-data/fresh_cves.jsonl", "l16-data/lora_train_cves.jsonl"] for r in read(WORK / p)}
    pool = []
    for f in sorted(glob.glob(str(WORK / "l16-data/nvd/fresh_cves/*.json"))) + sorted(glob.glob(str(WORK / "phase3/nvd/*.json"))):
        pool += json.load(open(f))
    out, ids = [], set()
    for r in sorted(pool, key=lambda r: r["id"]):
        d = norm(r["description"])
        if r["id"] not in used and r["id"] not in ids and d not in seen and re.fullmatch(r"CWE-\d+", str(r.get("cwe", ""))):
            seen.add(d)
            ids.add(r["id"])
            out.append(r)
    return out


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit("the item lists exist; they are drawn once")
    OUT.mkdir()
    fin, fin_pool = finance()
    pool = cves()
    first_half = [r for r in pool if "2026-01-01" <= r["published"][:10] <= "2026-06-30"]
    replay = sorted((r for r in pool if r["published"][:10] >= "2026-07-01"), key=lambda r: (r["published"], r["id"]))
    y2025 = [r for r in pool if "2025-05-01" <= r["published"][:10] <= "2025-12-31"]
    lists = {"finance_p31": fin,
             "security_p31": random.Random(14).sample([r["id"] for r in first_half], 800),
             "security_p31b": random.Random(14).sample([r["id"] for r in y2025], 1200),
             "security_replay": [r["id"] for r in replay],
             "sam_p31": sorted(r["key"] for r in B.licence_rows() if B.is_test(r["key"]))}
    for name, ids in lists.items():
        (OUT / f"{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, len(ids))
    spare = [r for r in y2025 if r["id"] not in set(lists["security_p31b"])]
    print("pools: finance", fin_pool, "| CVEs 2026 H1", len(first_half), "| 2025 May-Dec", len(y2025), "| 2025 spare", len(spare),
          "of which CWE-89", sum(r["cwe"] == "CWE-89" for r in spare))
