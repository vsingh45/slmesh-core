"""Block L16 stage 2 (PLAN.md section 5 and "stage 2: details fixed before running"). It cannot change the stage-1 verdict.
  /opt/homebrew/bin/python3.11 research/l16_stage2.py check          # 50 items per task through the mesh against the cached answers
  ~/slmesh-work/venv-peft/bin/python research/l16_stage2.py route    # retrain the topic router once, then R1, R2 and E (no model is run)
`check` starts Cisco's llama-server itself; never run it while another model is running. `route` refuses to run a second time.
Writes research/results/block_l16_mesh_check.json and block_l16_mesh.json. The router goes to ~/slmesh-work/l16/router.
"""
import csv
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

CHECK_N = 50
CHECKS = (("mcq", "security_mcq"), ("rcm", "security_cwe"), ("vsp", "security_cvss"))
ROUTER = Path.home() / "slmesh-work" / "l16" / "router"
ROUTE_DATA = Path.home() / "slmesh-work" / "route-data"
EXAMPLES = ROOT / "examples" / "security-routing"
THRESHOLD, R1_MIN, R2_MAX, EXTRA_WEIGHT = 0.5, 0.95, 0.02, 5
SIZES = {"banking77": 1500, "dolly": 1500, "ham": 600}
CTIBENCH = ("mcq", "rcm", "rcm2021", "vsp")
E_TASKS = ("mcq", "rcm", "rcm2021", "fresh_rcm")


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def check_items(task: str) -> list[dict]:
    items = A.items_for(task)
    return random.Random(0).sample(items, CHECK_N)


def mesh_for(adapter: str, max_tokens: int):
    from slmesh.config import build_mesh
    return build_mesh({"backends": {"sec": {"type": "openai", "base_url": f"http://127.0.0.1:{A.PORT}/v1"}},
                       "nodes": {"security": {"model": A.GGUF.name, "backend": "sec", "adapter": adapter, "max_tokens": max_tokens,
                                              "card": "foundation-sec-8b-instruct"}},
                       "planner": "rules", "post": []})


def check():
    out = {"REAL_DATA": True, "block": "L16", "stage": 2, "what": "mesh answers against the cached stage-1 answers", "tasks": {}}
    A.WORK.mkdir(parents=True, exist_ok=True)
    proc = A.start_server(open(A.WORK / "llama-server.log", "a"))
    try:
        for task, adapter in CHECKS:
            mesh, cached = mesh_for(adapter, A.MAX_TOKENS[task]), AN.load("cisco", task)
            different, failed = [], 0
            for n, it in enumerate(check_items(task), 1):
                trace, _ = mesh.run(it["prompt"])
                step = trace.steps[-1]
                if step.raw != cached[it["id"]]["raw"]:
                    different.append({"id": it["id"], "error": step.error})
                failed += not step.ok
                if n % 10 == 0:
                    print(f"{task}: {n}/{CHECK_N}, {len(different)} different", flush=True)
            out["tasks"][task] = {"items": CHECK_N, "equal": CHECK_N - len(different), "unparsed_by_the_node": failed,
                                  "different": different}
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    (HERE / "results" / "block_l16_mesh_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({t: {k: v for k, v in d.items() if k != "different"} for t, d in out["tasks"].items()}, indent=1))


def test_messages() -> list[dict]:
    """The 44 hand-written and 58 AI-written test messages: never trained on."""
    out = []
    for name in ("routing_test_questions.jsonl", "synthetic_fresh_test_58.jsonl"):
        out += [{**json.loads(line), "file": name} for line in open(EXAMPLES / name)]
    return out


def build_pool(security: dict[str, list[str]], other: dict[str, list[str]], synthetic: list[dict], excluded: set[str],
               held_prompts: str, seed: int = 0) -> tuple[list, list, dict]:
    """(train, held_out, notes); entries are (text, 1 = security, source). `security` and `other` map source -> texts.
    A text equal to an excluded one is removed everywhere; a security text found inside a held-out prompt is removed too.
    `security` entries may be (text, probe) pairs, where probe is what is looked for in the prompts."""
    removed = {"equal_to_a_test_message": 0, "found_in_a_ctibench_or_fresh_prompt": 0}
    pool = []
    for label, sources in ((1, security), (0, other)):
        for source, texts in sources.items():
            for item in texts:
                text, probe = item if isinstance(item, tuple) else (item, item)
                if norm(text) in excluded:
                    removed["equal_to_a_test_message"] += 1
                elif label and norm(probe) in held_prompts:
                    removed["found_in_a_ctibench_or_fresh_prompt"] += 1
                else:
                    pool.append((text, label, source))
    random.Random(seed).shuffle(pool)
    cut = int(len(pool) * 0.8)
    train, held = pool[:cut], pool[cut:]
    xs = [x for x in synthetic if norm(x["text"]) not in excluded]
    removed["equal_to_a_test_message"] += len(synthetic) - len(xs)
    random.Random(1).shuffle(xs)
    k = int(len(xs) * 0.8)
    entry = lambda x: (x["text"], int(x["label"] == "security"), "synthetic")  # noqa: E731
    train += [entry(x) for x in xs[:k] for _ in range(EXTRA_WEIGHT)]
    held += [entry(x) for x in xs[k:]]
    return train, held, removed


def mixed_accuracy(security: list[tuple[bool, float, float]], other: list[tuple[bool, float, float]]) -> dict:
    """rows: (routed to Cisco, Cisco score, Qwen score). The two groups get equal weight."""
    mean = lambda rows, f: sum(f(*r) for r in rows) / len(rows)  # noqa: E731
    out = {}
    for name, f in (("routed_mesh", lambda to, c, q: c if to else q), ("always_qwen", lambda to, c, q: q),
                    ("always_cisco", lambda to, c, q: c)):
        s, o = mean(security, f), mean(other, f)
        out[name] = {"security_items": s, "mmlu_heldout": o, "equal_weight": (s + o) / 2}
    return out


def gather():
    from train_topic_router import SECURITY_WORDS
    rng = random.Random(0)
    data = ROOT / "research" / "data"
    sms = list(csv.DictReader(open(data / "smishing_mishra_soni" / "raw" / "Dataset_5971.csv", encoding="latin-1")))
    b77 = [json.loads(line)["text"] for line in open(data / "banking77_v1" / "multiclass_train.jsonl")]
    dolly = [json.loads(line)["instruction"] for line in open(ROUTE_DATA / "dolly.jsonl")]
    dolly = [d for d in dolly if not SECURITY_WORDS.search(d)]
    cm = json.load(open(ROUTE_DATA / "cm" / "CyberMetric-2000-v1.json"))["questions"]
    cves = [json.loads(line)["description"] for line in open(D.DATA / "lora_train_cves.jsonl")]
    mmlu = [json.loads(line) for line in open(D.DATA / "mmlu_1500.jsonl")]
    synth = [json.loads(line) for line in open(EXAMPLES / "synthetic_train_400.jsonl")]
    security = {"cve_description": cves,
                "cybermetric": [(D.mcq_prompt(q["question"], [q["answers"][x] for x in "ABCD"]), q["question"]) for q in cm]}
    other = {"banking77": rng.sample(b77, SIZES["banking77"]), "dolly": rng.sample(dolly, SIZES["dolly"]),
             "ham": rng.sample([r["TEXT"] for r in sms if r["LABEL"] == "ham"], SIZES["ham"])}
    return security, other, synth, mmlu


def route():
    from slmesh.backends.tfidf import TfidfLRBackend
    from slmesh.learn.trainers.tfidf_full import TfidfFullTrainer
    result = HERE / "results" / "block_l16_mesh.json"
    if result.exists():
        raise SystemExit(f"{result.name} exists: stage 2 is run once")
    items = {t: A.items_for(t) for t in CTIBENCH + ("fresh_rcm", "fresh_vsp", "mmlu_heldout")}
    messages = test_messages()
    prompts = norm(" ".join(it["prompt"] for t in CTIBENCH + ("fresh_rcm", "fresh_vsp") for it in items[t]))
    security, other, synth, mmlu = gather()
    train, held, removed = build_pool(security, other, synth, {norm(m["text"]) for m in messages}, prompts)
    train += [(D.mcq_prompt(r["question"], r["options"]), 0, "mmlu") for r in mmlu if r["split"] == "router_train"]
    ex = [{"messages": [{"role": "user", "content": t}], "completion": json.dumps({"label": "scam" if y else "benign"})}
          for t, y, _ in train]
    art = TfidfFullTrainer({"seed": 0}).train(ex, ROUTER)
    model = TfidfLRBackend(art)
    to_sec = lambda text: model.prob_positive(text) >= THRESHOLD  # noqa: E731
    share = lambda flags: sum(flags) / len(flags)  # noqa: E731
    routed = {t: {it["id"]: to_sec(it["prompt"]) for it in items[t]} for t in items}
    r1_flags = [f for t in CTIBENCH for f in routed[t].values()]
    negatives = [("mmlu", f) for f in routed["mmlu_heldout"].values()] + [(s, to_sec(t)) for t, y, s in held if not y]
    r1, r2 = share(r1_flags), share([f for _, f in negatives])
    by_message = {}
    for m in messages:
        by_message.setdefault(m["file"], {}).setdefault(m["expect"] if "expect" in m else m["label"], []).append(to_sec(m["text"]))
    scored = {m: {t: {it["id"]: AN.score_item(t, AN.load(m, t)[it["id"]]["raw"], it["gt"]) for it in items[t]}
                  for t in E_TASKS + ("mmlu_heldout",)} for m in ("cisco", "qwen")}
    rows = lambda ts: [(routed[t][i], scored["cisco"][t][i], scored["qwen"][t][i]) for t in ts for i in routed[t]]  # noqa: E731
    held_sec = [to_sec(t) for t, y, _ in held if y]
    out = {"REAL_DATA": True, "block": "L16", "stage": 2, "threshold": THRESHOLD,
           "router": {"sha256": hashlib.sha256(art.read_bytes()).hexdigest(), "train": len(train), "removed": removed,
                      "train_by_source": {s: sum(x[2] == s for x in train) for s in sorted({x[2] for x in train})},
                      "held_out_security_recall": share(held_sec)},
           "R1": {"share_of_ctibench_items_to_cisco": r1, "items": len(r1_flags), "needed": R1_MIN, "met": r1 >= R1_MIN,
                  "by_set": {t: share(list(routed[t].values())) for t in CTIBENCH}},
           "R2": {"share_of_held_out_non_security_to_cisco": r2, "items": len(negatives), "allowed": R2_MAX, "met": r2 <= R2_MAX,
                  "by_source": {s: {"share": share([f for k, f in negatives if k == s]), "items": sum(k == s for k, _ in negatives)}
                                for s in sorted({k for k, _ in negatives})}},
           "reported": {"fresh_prompts_to_cisco": {t: share(list(routed[t].values())) for t in ("fresh_rcm", "fresh_vsp")},
                        "test_messages_to_cisco": {f: {k: {"sent": sum(v), "total": len(v)} for k, v in d.items()}
                                                   for f, d in by_message.items()}},
           "E": mixed_accuracy(rows(E_TASKS), rows(("mmlu_heldout",))),
           "overall": "stage 1 verdict (not shown) is unchanged"}
    result.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["route"]:
        route()
    else:
        raise SystemExit(__doc__)
