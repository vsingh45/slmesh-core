"""Block L16 data builder (PLAN.md, registered): CTIBench items, fresh and training CVEs from NVD, MMLU look-alikes.
  /opt/homebrew/bin/python3.11 research/l16_data.py ctibench | fresh | train | mmlu | all
Everything is written to ~/slmesh-work/l16-data (never into the repo: CTIBench is CC BY-NC-SA 4.0, MMLU is MIT, NVD data is public).
Fixed before any run: the CTIBench prompts are the dataset's own `Prompt` column, verbatim; the fresh CVEs are published 2026-01-01 to
2026-11-30, 500 of them, drawn uniformly over weeks (seed 0); the LoRA training CVEs are published 2022 to 2024, 3,000, minus every CVE id
in CTIBench or the fresh set; the MMLU look-alikes are 1,500 questions of every subject except computer_security (seed 0), the first 1,000
for router training and the last 500 held out.
"""
import csv
import datetime as dt
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path.home() / "slmesh-work" / "l16-data"
HF = "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/{}.tsv"
MMLU_URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"
NVD = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_PAUSE = 6.5   # seconds between requests without an API key (limit: 5 per 30 s)
FRESH_RANGE, FRESH_N = (dt.date(2026, 1, 1), dt.date(2026, 11, 30)), 500
TRAIN_RANGE, TRAIN_N = (dt.date(2022, 1, 1), dt.date(2024, 12, 31)), 3000
MMLU_N, MMLU_TRAIN = 1500, 1000
TSVS = ("cti-mcq", "cti-rcm", "cti-rcm-2021", "cti-vsp")

MCQ_HEAD = ("You are given a multiple-choice question (MCQ) from a Cyber Threat Intelligence (CTI) knowledge benchmark dataset. "
            "Your task is to choose the best option among the four provided. Return your answer as a single uppercase letter: A, B, C, or D.  ")
MCQ_TAIL = ("  **Important:** The last line of your answer should contain only the single letter corresponding to the best option, "
            "with no additional text. ")


def mcq_prompt(question: str, options: list[str]) -> str:
    """The CTI-MCQ prompt layout (verified against the dataset's own Prompt column in the tests), for any question and four options."""
    opts = " ".join(f"{letter}) {o}" for letter, o in zip("ABCD", options))
    return f"{MCQ_HEAD}**Question:** {question}  **Options:** {opts}{MCQ_TAIL}"


def cve_prompt(template_prompt: str, description: str) -> str:
    """A CTI-RCM or CTI-VSP prompt for another CVE: everything before 'CVE Description:' in a dataset prompt, then the new description."""
    return template_prompt.split("CVE Description:")[0] + "CVE Description: " + description + " "


def load_tsv(name: str) -> list[dict]:
    csv.field_size_limit(10 ** 7)
    path = DATA / f"{name}.tsv"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HF.format(name), path)
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))


def ctibench_ids() -> set[str]:
    out = set()
    for name in TSVS:
        for r in load_tsv(name):
            out |= set(re.findall(r"CVE-\d{4}-\d+", r.get("URL", "")))
    return out


def keep_cve(vuln: dict) -> dict | None:
    """One NVD record -> {id, description, cwe, vector, published} or None. Rule fixed in the plan: an English description (not a rejected
    record), exactly one distinct specific CWE among the Primary weaknesses (NVD-CWE-Other and NVD-CWE-noinfo are not CWE ids here), and a
    CVSS v3.1 vector (the Primary metric if there is one)."""
    c = vuln["cve"]
    desc = next((d["value"] for d in c.get("descriptions", []) if d.get("lang") == "en"), None)
    if not desc or desc.startswith("** REJECT"):
        return None
    cwes = {w["value"] for x in c.get("weaknesses", []) if x.get("type") == "Primary" for w in x.get("description", [])
            if re.fullmatch(r"CWE-\d+", w.get("value", ""))}
    if len(cwes) != 1:
        return None
    metrics = [m for m in c.get("metrics", {}).get("cvssMetricV31", []) if m.get("cvssData", {}).get("vectorString", "").startswith("CVSS:3.1/")]
    if not metrics:
        return None
    metrics.sort(key=lambda m: m.get("type") != "Primary")
    return {"id": c["id"], "description": " ".join(desc.split()), "cwe": next(iter(cwes)),
            "vector": metrics[0]["cvssData"]["vectorString"], "published": c.get("published", "")[:10]}


def weeks(start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Consecutive 7-day windows from start; the last is cut at end (both inclusive)."""
    out, d = [], start
    while d <= end:
        out.append((d, min(d + dt.timedelta(days=6), end)))
        d += dt.timedelta(days=7)
    return out


def sample_weekly(kept_by_week: dict[str, list[dict]], total: int, seed: int = 0) -> list[dict]:
    """Uniform over weeks: ceil(total / weeks) per week (fewer if a week has fewer), then shuffled and cut to `total`."""
    per_week = -(-total // max(1, len(kept_by_week)))
    picked = []
    for week in sorted(kept_by_week):
        rows = sorted(kept_by_week[week], key=lambda r: r["id"])
        picked += random.Random(f"{seed}-{week}").sample(rows, min(per_week, len(rows)))
    random.Random(seed).shuffle(picked)
    return picked[:total]


def nvd_week(start: dt.date, end: dt.date, cache: Path) -> list[dict]:
    """All kept CVEs published in the window, cached on disk (a crash resumes)."""
    f = cache / f"{start}.json"
    if f.exists():
        return json.loads(f.read_text())
    kept, index = [], 0
    while True:
        q = urllib.parse.urlencode({"pubStartDate": f"{start}T00:00:00.000", "pubEndDate": f"{end}T23:59:59.999",
                                    "resultsPerPage": 2000, "startIndex": index})
        for attempt in range(6):
            try:
                time.sleep(NVD_PAUSE)
                d = json.loads(urllib.request.urlopen(f"{NVD}?{q}", timeout=120).read())
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(30 * (attempt + 1))
        kept += [k for k in (keep_cve(v) for v in d["vulnerabilities"]) if k]
        index += d["resultsPerPage"]
        if index >= d["totalResults"]:
            break
    cache.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(kept))
    return kept


def build_cves(date_range, total: int, out: Path, exclude: set[str]) -> dict:
    cache = DATA / "nvd" / out.stem
    by_week = {}
    for s, e in weeks(*date_range):
        by_week[str(s)] = [r for r in nvd_week(s, e, cache) if r["id"] not in exclude]
    rows = sample_weekly(by_week, total)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"file": out.name, "kept_per_week_min": min(map(len, by_week.values())), "candidates": sum(map(len, by_week.values())),
            "written": len(rows), "target": total}


def build_mmlu() -> dict:
    import pandas as pd
    path = DATA / "mmlu_test.parquet"
    if not path.exists():
        urllib.request.urlretrieve(MMLU_URL, path)
    df = pd.read_parquet(path)
    df = df[df["subject"] != "computer_security"].reset_index(drop=True)
    idx = random.Random(0).sample(range(len(df)), MMLU_N)
    rows = []
    for k, i in enumerate(idx):
        r = df.iloc[i]
        rows.append({"id": f"mmlu:{i}", "subject": r["subject"], "question": r["question"], "options": [str(c) for c in r["choices"]],
                     "answer": "ABCD"[int(r["answer"])], "split": "router_train" if k < MMLU_TRAIN else "heldout"})
    (DATA / "mmlu_1500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"written": len(rows), "heldout": MMLU_N - MMLU_TRAIN}


def main(what: str):
    DATA.mkdir(parents=True, exist_ok=True)
    report = {}
    if what in ("ctibench", "all"):
        report["ctibench"] = {n: len(load_tsv(n)) for n in TSVS}
    if what in ("mmlu", "all"):
        report["mmlu"] = build_mmlu()
    if what in ("fresh", "all"):
        report["fresh"] = build_cves(FRESH_RANGE, FRESH_N, DATA / "fresh_cves.jsonl", ctibench_ids())
    if what in ("train", "all"):
        fresh = {json.loads(line)["id"] for line in open(DATA / "fresh_cves.jsonl")} if (DATA / "fresh_cves.jsonl").exists() else set()
        report["train"] = build_cves(TRAIN_RANGE, TRAIN_N, DATA / "lora_train_cves.jsonl", ctibench_ids() | fresh)
    (DATA / f"build_report_{what}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
