"""Block L18 (PLAN.md, registered): `slmesh auto` end to end on fresh items, then its trained router against four baselines.
  ~/slmesh-work/venv-peft/bin/python research/l18.py data    # build the examples and test files (no model is run); once
  ~/slmesh-work/venv-peft/bin/python research/l18.py run     # slmesh auto on the examples, then the test bake-off and the score; once
Needs Ollama with qwen3:0.6b and qwen2.5:7b-instruct, and llama-server (started here) for the Cisco model.
`run` resumes after an infrastructure failure: node answers are cached and never asked twice. It refuses once the result file exists.
"""
import csv
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "scripts")]

WORK = Path.home() / "slmesh-work" / "l18"
RESULT = HERE / "results" / "block_l18.json"
SEED = 2
CVE_EXAMPLES, CVE_TEST = 800, 600
GRADED = {"mmlu": (400, 300), "banking77": (400, 300)}      # examples, test
UNGRADED = {"dolly": 300, "ham": 300}                       # test only: no right answer, they count for misrouting
RECALL_MIN, MISROUTE_MAX, GAIN_MIN, BOOT = 0.95, 0.02, 0.02, 10_000
MESH = """# Block L18 mesh (written by research/l18.py)
backends:
  ollama: { type: ollama, base_url: "http://localhost:11434", think: false, num_ctx: 4096 }
  sec:    { type: openai, base_url: "http://localhost:8081/v1" }
nodes:
  small: { model: "qwen3:0.6b", backend: ollama, adapter: answer, card: qwen3-0.6b, max_tokens: 512 }
  sec:   { model: "foundation-sec-1.1-8b-instruct-q4_k_m.gguf", backend: sec, adapter: answer, card: foundation-sec-8b-instruct, max_tokens: 512 }
  big:   { model: "qwen2.5:7b-instruct", backend: ollama, adapter: answer, card: qwen2.5-7b-instruct, max_tokens: 512 }
post: []
router: { model: mlx-community/Qwen3-0.6B-bf16 }
auto: { specialists: { sec: security }, latency_ms: 1500 }
"""


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def mmlu_prompt(question: str, options: list) -> str:
    return "Answer with only the letter A, B, C or D.\nQuestion: " + question + "\n" + "\n".join(
        f"{k}) {o}" for k, o in zip("ABCD", options))


def banking_prompt(text: str, labels: list) -> str:
    return f"Customer message: {text}\nWhich intent is it? Reply with exactly one of these labels and nothing else: " + ", ".join(labels)


def read(path: Path) -> list:
    return [json.loads(line) for line in open(path)]


def write(path: Path, rows: list):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def weekly_quota(by_week: dict, need: int) -> int:
    """The smallest number of items per week (a week gives all it has if it has fewer) that yields at least `need` in all."""
    most = max(map(len, by_week.values()), default=0)
    return next((q for q in range(1, most + 1) if sum(min(q, len(v)) for v in by_week.values()) >= need), most)


def data():
    import pandas as pd
    import l16_data as D
    import l16_stage2 as S
    import l17 as L17
    from train_topic_router import SECURITY_WORDS
    if (WORK / "test.jsonl").exists():
        raise SystemExit("L18 data exists; it is built once")
    (WORK / "mesh").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    # new CVEs: not in L16 (fresh, LoRA training), CTIBench or L17
    template = D.load_tsv("cti-rcm")[0]["Prompt"]
    old = [r for n in ("fresh_cves.jsonl", "lora_train_cves.jsonl") for r in read(D.DATA / n)]
    l17 = [r for n in ("cve_test.jsonl", "cve_dev.jsonl") for r in read(L17.WORK / "data" / n)]
    used_ids = {r["id"] for r in old} | D.ctibench_ids() | {r["id"].split(":", 1)[1] for r in l17}
    seen = {norm(r["description"]) for r in old} | {norm(r["bare"]) for r in l17}
    ctibench = norm(" ".join(r["Prompt"] for n in D.TSVS for r in D.load_tsv(n)))
    weeks = {}
    for f in sorted((D.DATA / "nvd" / "fresh_cves").glob("*.json")):
        keep = []
        for r in sorted(json.load(open(f)), key=lambda r: r["id"]):
            d = norm(r["description"])
            if r["id"] not in used_ids and d not in seen and d not in ctibench:
                seen.add(d)
                keep.append(r)
        weeks[f.stem] = keep
    n = CVE_EXAMPLES + CVE_TEST
    cves = D.sample_weekly(weeks, weekly_quota(weeks, n) * len(weeks), seed=SEED)[:n]
    if len(cves) < n:
        raise SystemExit(f"only {len(cves)} new CVEs")
    cve_rows = lambda rs: [{"text": r["prompt"], "answer": r["gt"], "metric": "cwe", "domain": "security", "source": f"cve_{r['form']}"}
                           for r in L17.two_forms(rs, template)]  # noqa: E731
    examples, test = cve_rows(cves[:CVE_EXAMPLES]), cve_rows(cves[CVE_EXAMPLES:])
    # MMLU questions in neither L16 nor L17 (computer security excluded, as before)
    df = pd.read_parquet(D.DATA / "mmlu_test.parquet")
    df = df[df["subject"] != "computer_security"].reset_index(drop=True)
    l16_q = {norm(r["question"]) for r in read(D.DATA / "mmlu_1500.jsonl")}
    l17_neg = [r for n_ in ("router_train.jsonl", "negatives_dev.jsonl", "negatives_test.jsonl") for r in read(L17.WORK / "data" / n_)]
    l17_text = {norm(r["prompt"]) for r in l17_neg}
    free = [i for i in range(len(df)) if norm(df.iloc[i]["question"]) not in l16_q
            and norm(D.mcq_prompt(df.iloc[i]["question"], [str(c) for c in df.iloc[i]["choices"]])) not in l17_text]
    a, b = GRADED["mmlu"]
    mm = [{"text": mmlu_prompt(df.iloc[i]["question"], [str(c) for c in df.iloc[i]["choices"]]), "answer": "ABCD"[int(df.iloc[i]["answer"])],
           "metric": "letter", "domain": "general", "source": "mmlu"} for i in rng.sample(free, a + b)]
    # Banking77 test split
    b77 = read(ROOT / "research" / "data" / "banking77_v1" / "multiclass_test.jsonl")
    labels = sorted({r["label"] for r in b77})
    a2, b2 = GRADED["banking77"]
    bk = [{"text": banking_prompt(r["text"], labels), "answer": r["label"], "metric": "label", "domain": "general", "source": "banking77"}
          for r in rng.sample(b77, a2 + b2)]
    examples += mm[:a] + bk[:a2]
    test += mm[a:] + bk[a2:]
    # open-ended non-security requests: never used by L16 or L17
    _, other16, _, _ = S.gather()
    used = {norm(t) for rows in other16.values() for t in rows} | l17_text
    sms = list(csv.DictReader(open(ROOT / "research" / "data" / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv", encoding="latin-1")))
    pools = {"dolly": [d for d in (json.loads(x)["instruction"] for x in open(S.ROUTE_DATA / "dolly.jsonl")) if not SECURITY_WORDS.search(d)],
             "ham": [r["TEXT"] for r in sms if r["LABEL"] == "ham"]}
    for source, k in UNGRADED.items():
        test += [{"text": t, "domain": "general", "source": source} for t in rng.sample(L17.unused(pools[source], used), k)]
    rng.shuffle(examples)
    write(WORK / "mesh" / "examples.jsonl", examples)
    write(WORK / "test.jsonl", test)
    (WORK / "mesh" / "mesh.yaml").write_text(MESH)
    report = {"examples": dict(Counter(r["source"] for r in examples)), "test": dict(Counter(r["source"] for r in test))}
    (WORK / "build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ---- scoring (pure, tested) ------------------------------------------------------------------------------------------------------- #
def bootstrap(diff: list, n: int = BOOT, seed: int = 0) -> list:
    """95% percentile interval of the mean of paired differences."""
    import numpy as np
    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def score(items: list, choices: dict, rewards: list, specialist: str = "sec") -> dict:
    """items: test rows; choices: router name -> chosen node per item; rewards: per item {node: reward} or None if it has no right answer.
    `learned` is the trained router; the baselines are every other router in `choices`."""
    sec = [i for i, r in enumerate(items) if r["domain"] == "security"]
    non = [i for i, r in enumerate(items) if r["domain"] != "security"]
    graded = [i for i, r in enumerate(rewards) if r is not None]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    per = {k: [rewards[i][c[i]] for i in graded] for k, c in choices.items()}
    per["oracle"] = [max(rewards[i].values()) for i in graded]
    out = {"items": len(items), "graded": len(graded), "routers": {}}
    for k in per:
        c = choices.get(k)
        out["routers"][k] = {"reward": mean(per[k])}
        if c:
            sources = sorted({items[i]["source"] for i in non})
            out["routers"][k].update({
                "security_to_specialist": mean([c[i] == specialist for i in sec]),
                "non_security_to_specialist": mean([c[i] == specialist for i in non]),
                "non_security_by_source": {s: mean([c[i] == specialist for i in non if items[i]["source"] == s]) for s in sources},
                "chosen": dict(Counter(c))})
    if "learned" not in choices:
        out["verdict"] = "not shown: no trained router"
        return out
    base = max((k for k in choices if k != "learned"), key=lambda k: mean(per[k]))
    diff = [a - b for a, b in zip(per["learned"], per[base])]
    ci, me = bootstrap(diff), out["routers"]["learned"]
    c1 = me["security_to_specialist"] >= RECALL_MIN
    c2 = me["non_security_to_specialist"] <= MISROUTE_MAX
    c3 = mean(diff) >= GAIN_MIN and ci[0] > 0
    out.update({"best_baseline": base, "gain": mean(diff), "gain_ci95": ci,
                "criteria": {"security_recall": bool(c1), "misroute": bool(c2), "gain": bool(c3)},
                "verdict": "shown" if c1 and c2 and c3 else "not shown"})
    return out


# ---- the run ---------------------------------------------------------------------------------------------------------------------- #
def run():
    import l16_answers as A
    from slmesh.autorun import trainers as T
    from slmesh.autorun.bakeoff import answering_nodes, reward, run_bakeoff
    from slmesh.autorun.pipeline import Deps, apply_nodes, prepare, router_from_state, run_auto, summary
    from slmesh.autorun.router import decide
    from slmesh.autorun.data import normalise_row, item_id
    if RESULT.exists():
        raise SystemExit(f"{RESULT.name} exists: L18 is run once")

    def lora(*a, **k):
        subprocess.run(["ollama", "stop", "qwen2.5:7b-instruct"], capture_output=True)  # never train beside the loaded 7B
        return T.lora(*a, **k)

    def keep_router(cmd, **k):  # the trained router is judged here even if the guard rejects it, so its weights are not removed
        if cmd[:2] == ["ollama", "rm"] and "-router-" in cmd[2]:
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.run(cmd, **k)

    deps = Deps(lora=lora, run=keep_router, out=lambda s: print(s, flush=True), interactive=False)
    config, examples = WORK / "mesh" / "mesh.yaml", WORK / "mesh" / "examples.jsonl"
    server = A.start_server(open(WORK / "llama-server.log", "a"))
    try:
        saved = WORK / "auto_report.json"
        if saved.exists():
            s, report = prepare(config, deps), json.loads(saved.read_text())
        else:
            s, report = run_auto(config, examples, deps)
            saved.write_text(json.dumps(report, indent=1))
        print(summary(report, None), flush=True)
        run_dir = max(s.work.glob("run*/candidates.json"), key=lambda p: p.stat().st_mtime).parent
        cand = json.loads((run_dir / "candidates.json").read_text())
        apply_nodes(s.mesh, cand["nodes"], deps)
        test = read(WORK / "test.jsonl")
        graded = [normalise_row(r) for r in test if "answer" in r]
        names = answering_nodes(s.mesh)
        table = run_bakeoff(s.mesh, graded, s.work / "bakeoff.jsonl", names, log=deps.out)
        split = json.loads((s.work / "split.json").read_text())
        seen_rows = split["train"] + split["dev"]
        seen = run_bakeoff(s.mesh, seen_rows, s.work / "bakeoff.jsonl", names)
        single = max(names, key=lambda n: sum(reward(seen[r["id"]][n]) for r in seen_rows))
        state = {"routers": cand["routers"], "nodes": cand["nodes"]}
        choices = {}
        for kind in cand["routers"]:
            router = router_from_state(state, kind, deps)
            choices[kind] = [decide(router, r["text"], cand["first_node"], None, cand["keep_conf"]) for r in test]
            if kind == "learned":
                unparsed = router.unparsed
        choices["best_single"] = [single] * len(test)
        rewards = [({n: reward(table[item_id(r["text"])][n]) for n in names} if "answer" in r else None) for r in test]
        out = {"REAL_DATA": True, "REAL_MODELS": True, "SIMULATED": False, "SYNTHETIC": False, "block": "L18",
               "auto": report, "best_single": single, "learned_unparsed": unparsed if "learned" in choices else None,
               "test_accuracy": {n: {src: sum(table[item_id(r['text'])][n]['correct'] for r in test if r.get('source') == src) /
                                     max(1, sum(r.get('source') == src for r in test))
                                     for src in sorted({r['source'] for r in test if 'answer' in r})} for n in names},
               **score(test, choices, rewards)}
        RESULT.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "auto"}, indent=1))
    finally:
        server.terminate()
        server.wait(timeout=60)


if __name__ == "__main__":
    if sys.argv[1:] == ["data"]:
        data()
    elif sys.argv[1:] == ["run"]:
        run()
    else:
        raise SystemExit(__doc__)
