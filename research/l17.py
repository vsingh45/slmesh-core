"""Block L17 (PLAN.md, registered): Cisco for CVE-to-CWE mapping only, behind a router built for that task.
  ~/slmesh-work/venv-peft/bin/python research/l17.py data       # new CVEs, questions and router rows (no model is run)
  ~/slmesh-work/venv-peft/bin/python research/l17.py route      # train the router, fix the threshold on dev, R1 and R2; once
  /opt/homebrew/bin/python3.11 research/l17.py answers cisco|qwen   # only if R1 and R2 held; one model at a time; resumable
  ~/slmesh-work/venv-peft/bin/python research/l17.py analyse    # criterion A and the verdict
Data and the router stay in ~/slmesh-work/l17; results go to research/results/block_l17_*.json.
"""
import csv
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "scripts")]
import l16_analyse as AN  # noqa: E402
import l16_answers as A  # noqa: E402
import l16_data as D  # noqa: E402
import l16_stage2 as S  # noqa: E402

WORK = Path.home() / "slmesh-work" / "l17"
ROUTE_RESULT = HERE / "results" / "block_l17_routing.json"
RESULT = HERE / "results" / "block_l17_models.json"
SEED, MAX_TOKENS = 1, 512
CVE_DRAW, CVE_N, CVE_TEST = 2800, 2500, 2000                     # the rest (500) are dev
MMLU_SPLIT = (("train", 2000), ("dev", 500), ("test", 1000))
OTHER_SPLIT = {"banking77": (1500, 200, 500), "dolly": (1500, 200, 500), "ham": (600, 200, 500)}   # train, dev, test
PLAIN = "Which CWE does this vulnerability belong to? Answer with the CWE ID on the last line.\nDescription: "
R1_MIN, R2_MAX, R2_SOURCE_MAX, DEV_FALSE_MAX = 0.95, 0.02, 0.05, 0.01
GRID = [round(0.01 * i, 2) for i in range(1, 100)]


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def ask_form(form: str, description: str, template: str) -> str:
    return D.cve_prompt(template, description) if form == "rcm" else PLAIN + description


def two_forms(rows: list[dict], template: str) -> list[dict]:
    """First half asked in the CTI-RCM prompt, second half as a plain question."""
    half = len(rows) // 2
    return [{"id": f"cwe:{r['id']}", "form": f, "prompt": ask_form(f, r["description"], template), "bare": r["description"], "gt": r["cwe"]}
            for i, r in enumerate(rows) for f in ["rcm" if i < half else "plain"]]


def split_rows(texts: list, sizes: tuple, seed: int = SEED) -> list[list]:
    """Disjoint random slices of the given sizes."""
    if len(texts) < sum(sizes):
        raise ValueError(f"{len(texts)} rows, {sum(sizes)} needed")
    pick = random.Random(seed).sample(texts, sum(sizes))
    out, at = [], 0
    for n in sizes:
        out.append(pick[at:at + n])
        at += n
    return out


def unused(texts: list[str], used: set[str]) -> list[str]:
    """Texts not in `used` (normalised), each once, in their first order."""
    seen, out = set(used), []
    for t in texts:
        if norm(t) not in seen:
            seen.add(norm(t))
            out.append(t)
    return out


def choose_threshold(negative_p: list[float], max_false: float = DEV_FALSE_MAX) -> float | None:
    """The lowest threshold on the grid at which at most max_false of the dev negatives reach the specialist; None if there is none."""
    for t in GRID:
        if sum(p >= t for p in negative_p) <= max_false * len(negative_p):
            return t
    return None


def routing_verdict(r1_by_form: dict[str, float], r2_by_source: dict[str, tuple[int, int]]) -> dict:
    """r2_by_source: source -> (sent to the specialist, items)."""
    sent, n = sum(s for s, _ in r2_by_source.values()), sum(n for _, n in r2_by_source.values())
    r1 = all(v >= R1_MIN for v in r1_by_form.values())
    r2 = sent / n <= R2_MAX and all(s / k <= R2_SOURCE_MAX for s, k in r2_by_source.values())
    return {"R1": {"by_form": r1_by_form, "needed_each": R1_MIN, "met": bool(r1)},
            "R2": {"share": sent / n, "items": n, "allowed": R2_MAX, "allowed_each_source": R2_SOURCE_MAX,
                   "by_source": {k: {"share": s / m, "items": m} for k, (s, m) in r2_by_source.items()}, "met": bool(r2)},
            "met": bool(r1 and r2)}


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in open(WORK / "data" / name)]


def write(name: str, rows: list[dict]):
    (WORK / "data" / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def data():
    import pandas as pd
    if (WORK / "data" / "cve_test.jsonl").exists():
        raise SystemExit("L17 data exists; it is built once")
    (WORK / "data").mkdir(parents=True, exist_ok=True)
    template = D.load_tsv("cti-rcm")[0]["Prompt"]
    old = {name: [json.loads(line) for line in open(D.DATA / name)] for name in ("fresh_cves.jsonl", "lora_train_cves.jsonl")}
    used_ids = {r["id"] for rows in old.values() for r in rows} | D.ctibench_ids()
    ctibench = norm(" ".join(r["Prompt"] for name in D.TSVS for r in D.load_tsv(name)))
    seen = {norm(r["description"]) for rows in old.values() for r in rows}
    weeks = {}
    for f in sorted(glob.glob(str(D.DATA / "nvd" / "fresh_cves" / "*.json"))):
        keep = []
        for r in sorted(json.load(open(f)), key=lambda r: r["id"]):
            d = norm(r["description"])
            if r["id"] not in used_ids and d not in seen and d not in ctibench:
                seen.add(d)
                keep.append(r)
        weeks[Path(f).stem] = keep
    cves = D.sample_weekly(weeks, CVE_DRAW, seed=SEED)[:CVE_N]
    if len(cves) < CVE_N:
        raise SystemExit(f"only {len(cves)} new CVEs")
    write("cve_test.jsonl", two_forms(cves[:CVE_TEST], template))
    write("cve_dev.jsonl", two_forms(cves[CVE_TEST:], template))
    train = [r for r in old["lora_train_cves.jsonl"] if norm(r["description"]) not in ctibench]
    pos = two_forms(random.Random(SEED).sample(train, len(train)), template)
    security, other, synth, mmlu16 = S.gather()          # exactly the rows L16 sampled for its router
    l16_used = {norm(t) for rows in other.values() for t in rows}
    root = ROOT / "research" / "data"
    sms = list(csv.DictReader(open(root / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv", encoding="latin-1")))
    from train_topic_router import SECURITY_WORDS
    pools = {"banking77": [json.loads(line)["text"] for line in open(root / "banking77_v1" / "multiclass_train.jsonl")],
             "dolly": [d for d in (json.loads(line)["instruction"] for line in open(S.ROUTE_DATA / "dolly.jsonl"))
                       if not SECURITY_WORDS.search(d)],
             "ham": [r["TEXT"] for r in sms if r["LABEL"] == "ham"]}
    neg = {"train": [], "dev": [], "test": []}
    for source, sizes in OTHER_SPLIT.items():
        for name, rows in zip(neg, split_rows(unused(pools[source], l16_used), sizes)):
            neg[name] += [{"source": source, "prompt": t} for t in rows]
    df = pd.read_parquet(D.DATA / "mmlu_test.parquet")
    df = df[df["subject"] != "computer_security"].reset_index(drop=True)
    old_idx = {int(r["id"].split(":")[1]) for r in mmlu16}
    free = [i for i in range(len(df)) if i not in old_idx]
    for (name, _), idx in zip(MMLU_SPLIT, split_rows(free, tuple(n for _, n in MMLU_SPLIT))):
        neg[name] += [{"source": "mmlu", "prompt": D.mcq_prompt(df.iloc[i]["question"], [str(c) for c in df.iloc[i]["choices"]])}
                      for i in idx]
    mcq = A.items_for("mcq")
    mcq_text = norm(" ".join(it["prompt"] for it in mcq))
    cm = [text for text, question in security["cybermetric"] if norm(question) not in mcq_text]
    neg["train"] += [{"source": "cybermetric", "prompt": t} for t in cm]
    neg["test"] += [{"source": "cti_mcq", "prompt": it["prompt"]} for it in mcq]
    write("router_train.jsonl", [{"prompt": r["prompt"], "label": 1, "source": f"cve_{r['form']}"} for r in pos]
          + [{**r, "label": 0} for r in neg["train"]])
    write("negatives_dev.jsonl", neg["dev"])
    write("negatives_test.jsonl", neg["test"])
    report = {f: len(read(f)) for f in ("cve_test.jsonl", "cve_dev.jsonl", "router_train.jsonl", "negatives_dev.jsonl", "negatives_test.jsonl")}
    (WORK / "data" / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def route():
    from slmesh.backends.tfidf import TfidfLRBackend
    from slmesh.learn.trainers.tfidf_full import TfidfFullTrainer
    if ROUTE_RESULT.exists():
        raise SystemExit(f"{ROUTE_RESULT.name} exists: routing is run once")
    rows = read("router_train.jsonl")
    ex = [{"messages": [{"role": "user", "content": r["prompt"]}], "completion": json.dumps({"label": "scam" if r["label"] else "benign"})}
          for r in rows]
    art = TfidfFullTrainer({"seed": 0}).train(ex, WORK / "router")
    model = TfidfLRBackend(art)
    p = lambda rs, key="prompt": [model.prob_positive(r[key]) for r in rs]  # noqa: E731
    dev_neg, dev_pos = read("negatives_dev.jsonl"), read("cve_dev.jsonl")
    threshold = choose_threshold(p(dev_neg))
    if threshold is None:
        raise SystemExit("no threshold on the grid keeps dev false routing at or under the limit")
    share = lambda flags: sum(flags) / len(flags)  # noqa: E731
    pos, neg = read("cve_test.jsonl"), read("negatives_test.jsonl")
    pos_to = [x >= threshold for x in p(pos)]
    neg_to = [x >= threshold for x in p(neg)]
    r1 = {f: share([to for r, to in zip(pos, pos_to) if r["form"] == f]) for f in ("rcm", "plain")}
    r2 = {s: (sum(to for r, to in zip(neg, neg_to) if r["source"] == s), sum(r["source"] == s for r in neg))
          for s in sorted({r["source"] for r in neg})}
    out = {"REAL_DATA": True, "block": "L17", "threshold": threshold,
           "router": {"sha256": hashlib.sha256(art.read_bytes()).hexdigest(), "train": len(rows),
                      "train_by_source": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})}},
           "dev": {"recall": share([x >= threshold for x in p(dev_pos)]), "false_share": share([x >= threshold for x in p(dev_neg)])},
           **routing_verdict(r1, r2),
           "reported": {"bare_descriptions_to_specialist": share([x >= threshold for x in p(pos, "bare")]),
                        "test_messages_to_specialist": share([model.prob_positive(m["text"]) >= threshold for m in S.test_messages()])},
           "routed_ids": [r["id"] for r, to in zip(pos, pos_to) if to]}
    ROUTE_RESULT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "routed_ids"}, indent=1))


def routing() -> dict:
    if not ROUTE_RESULT.exists():
        raise SystemExit("run the routing step first")
    return json.loads(ROUTE_RESULT.read_text())


def answers(model: str):
    if model not in ("cisco", "qwen"):
        raise SystemExit(__doc__)
    if not routing()["met"]:
        raise SystemExit("R1 or R2 failed: the registered plan stops here and no model is run")
    items = read("cve_test.jsonl")
    out = WORK / "answers"
    out.mkdir(parents=True, exist_ok=True)
    proc = None
    try:
        if model == "cisco":
            proc = A.start_server(open(out / "llama-server.log", "a"))
        ask = A.ask_cisco if model == "cisco" else A.ask_ollama(A.OLLAMA_MODEL[model])
        A.run_task(items, out / f"{model}.jsonl", ask, MAX_TOKENS)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=60)
    (out / f"meta_{model}.json").write_text(json.dumps(A.model_meta(model), indent=1))
    print("done:", model)


def score_models(items: list[dict], cisco: dict, qwen: dict, routed: set[str]) -> dict:
    """cisco, qwen: id -> raw reply. A = Cisco minus Qwen on all items; the mesh answers with Cisco where routed."""
    import numpy as np
    hit = {m: {it["id"]: AN.score_item("rcm", got[it["id"]], it["gt"]) for it in items} for m, got in (("cisco", cisco), ("qwen", qwen))}
    diffs = lambda its: np.array([hit["cisco"][i["id"]] - hit["qwen"][i["id"]] for i in its])  # noqa: E731
    mean = lambda xs: float(sum(xs) / len(xs))  # noqa: E731
    acc = {m: mean([hit[m][i["id"]] for i in items]) for m in hit}
    acc["routed_mesh"] = mean([hit["cisco" if i["id"] in routed else "qwen"][i["id"]] for i in items])
    return {"accuracy": acc, "A": AN.task_verdict(diffs(items)),
            "by_form": {f: AN.bootstrap(diffs([i for i in items if i["form"] == f])) for f in ("rcm", "plain")}}


def analyse():
    r = routing()
    items = read("cve_test.jsonl")
    got = {m: {x["id"]: x for x in map(json.loads, open(WORK / "answers" / f"{m}.jsonl"))} for m in ("cisco", "qwen")}
    scores = score_models(items, *({i: x["raw"] for i, x in got[m].items()} for m in ("cisco", "qwen")), set(r["routed_ids"]))
    ok = bool(r["met"] and scores["A"]["passed"])
    out = {"REAL_DATA": True, "block": "L17", **scores, "R1": r["R1"]["met"], "R2": r["R2"]["met"],
           "truncated_share": {m: sum(x["truncated"] for x in got[m].values()) / len(got[m]) for m in got},
           "verdict": "shown: route CWE mapping to the specialist" if ok else "not shown: the Cisco line stops (registered)"}
    RESULT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    what, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    steps = {"data": data, "route": route, "analyse": analyse, "answers": answers}
    if what not in steps:
        raise SystemExit(__doc__)
    steps[what](*rest)
