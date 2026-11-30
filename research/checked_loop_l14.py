"""Block L14 stage 1 (PLAN.md): retraining on only the labels a second node agrees with. Pre-registered; one run.
  /opt/homebrew/bin/python3.11 research/checked_loop_l14.py
Steps, one at a time (never two GPU jobs at once): (1) Cisco verdicts for the rest of the stream (cache shared with stage 0);
(2) the small checker S: Qwen3-0.6B LoRA trained once on the 500 cold-start messages, then its verdicts; (3) the TF-IDF loops:
4 arms x 2 noise levels x 20 stream orders. Every finished run is saved to ~/slmesh-work/l14/runs/, so a crash resumes
(not a re-run). REAL data (CC BY 4.0); the security grouping is ours; label noise is simulated.
Fixed before the run: the 618 familiar messages of stream B are train_test_split(unused, train_size=618, random_state=17,
stratify=label); each stream part is shuffled with random.Random(order), then flips are drawn from the same generator, so both
noise levels see the same order; near-duplicates of guard texts are dropped before counting; a candidate is built after every 300
stream items and once more for the last partial batch (as in L7); arm CL drops unparsed Cisco answers.
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cisco_gate_l14 as G  # noqa: E402
from router_headroom_m1 import verdict  # noqa: E402
from self_training_l7 import TO_TOOL, gm, train_model  # noqa: E402  (L7's training procedure and guard metrics)
from slmesh.learn.guard import Guard  # noqa: E402

DATA, WORK = G.DATA, G.WORK
ARMS, NOISES, ORDERS, EVERY, GUARD_TOL = ("N", "C", "CL", "S"), (0.0, 0.2), 20, 300, 0.01
DROP, T95_DF19 = 0.01, 2.093


def flip(label: str) -> str:
    return "benign" if label == "scam" else "scam"


def make_stream(part_a: list[dict], part_b: list[dict], order: int, noise: float) -> list[dict]:
    """Items are {key, text, truth, drift}; returns them in this order's sequence with the user's (possibly flipped) label."""
    rng = random.Random(order)
    a, b = part_a[:], part_b[:]
    rng.shuffle(a)
    rng.shuffle(b)
    return [{**it, "phase": phase, "user": flip(it["truth"]) if rng.random() < noise else it["truth"]}
            for phase, part in (("A", a), ("B", b)) for it in part]


def kept_label(arm: str, user: str, cisco: str | None, small: str | None) -> str | None:
    """The label this arm trains on for one message, or None to leave it out."""
    if arm == "N":
        return user
    if arm == "C":
        return user if cisco == user else None
    if arm == "S":
        return user if small == user else None
    if arm == "CL":
        return cisco
    raise ValueError(f"unknown arm {arm}")


def kept_stats(stream: list[dict], labels: list) -> dict:
    kept = [(it, lab) for it, lab in zip(stream, labels) if lab is not None]
    by = {c: [it for it, lab in kept if lab == c] for c in ("scam", "benign")}
    new_sec = [lab for it, lab in zip(stream, labels) if it["drift"] and it["truth"] == "scam" and it["user"] == "scam"]
    return {"share_kept": len(kept) / len(stream), "kept": len(kept),
            "security_share_of_kept": len(by["scam"]) / len(kept) if kept else 0.0,
            "wrong_share_security": sum(it["truth"] != "scam" for it in by["scam"]) / len(by["scam"]) if by["scam"] else 0.0,
            "wrong_share_other": sum(it["truth"] != "benign" for it in by["benign"]) / len(by["benign"]) if by["benign"] else 0.0,
            "correct_new_security_labels": len(new_sec),
            "correct_new_security_rejected_share": sum(lab != "scam" for lab in new_sec) / len(new_sec) if new_sec else 0.0}


def evaluate(model, rows: list[dict]) -> dict:
    """macro-F1, security recall and false-alarm rate of a model on rows with "text" and "truth"."""
    pred = ["scam" if model.prob_positive(r["text"]) >= 0.5 else "benign" for r in rows]
    c = {(t, p): 0 for t in ("scam", "benign") for p in ("scam", "benign")}
    for r, p in zip(rows, pred):
        c[(r["truth"], p)] += 1
    f1 = []
    for pos, neg in (("scam", "benign"), ("benign", "scam")):
        tp, fp, fn = c[(pos, pos)], c[(neg, pos)], c[(pos, neg)]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    sec, oth = c[("scam", "scam")] + c[("scam", "benign")], c[("benign", "scam")] + c[("benign", "benign")]
    return {"f1": round(sum(f1) / 2, 4), "security_recall": round(c[("scam", "scam")] / sec, 4) if sec else 0.0,
            "false_alarm": round(c[("benign", "scam")] / oth, 4) if oth else 0.0}


def run_loop(stream: list[dict], labels: list, cold_pairs: list, cold, guard, tests: dict, train, every: int = EVERY) -> dict:
    """tests: {"stable": rows, "drift": rows}. train(pairs) -> model. A candidate replaces the live model only if the guard accepts it."""
    live, live_m = cold, {k: evaluate(cold, v) for k, v in tests.items()}
    live_g = gm(cold, guard)
    accepted = rejected = 0
    drops = {k: [] for k in tests}
    curve = []
    for k in range(every, len(stream) + every, every):
        n = min(k, len(stream))
        pairs = cold_pairs + [(it["text"], lab) for it, lab in zip(stream[:n], labels[:n]) if lab is not None]
        cand = train(pairs)
        cand_g = gm(cand, guard)
        if guard.accepts(live_g, cand_g):
            new_m = {t: evaluate(cand, v) for t, v in tests.items()}
            for t in tests:
                if new_m[t]["f1"] < live_m[t]["f1"] - DROP:
                    drops[t].append({"step": n, "from": live_m[t]["f1"], "to": new_m[t]["f1"]})
            live, live_g, live_m, accepted = cand, cand_g, new_m, accepted + 1
        else:
            rejected += 1
        curve.append({"items": n, "phase": stream[n - 1]["phase"], **{t: live_m[t] for t in tests}})
    return {"final": live_m, "accepted": accepted, "rejected": rejected, "drops": drops, "curve": curve}


def judge(runs: dict, static: dict) -> dict:
    """runs[noise][arm] = list of per-order results, noise keys "0.0" and "0.2"; static = metrics of the cold-start model."""
    def finals(noise, arm, test):
        return [r["final"][test]["f1"] for r in runs[noise][arm]]

    def mean(noise, arm, test):
        return statistics.mean(finals(noise, arm, test))
    diff = [c - n for c, n in zip(finals("0.2", "C", "stable"), finals("0.2", "N", "stable"))]
    m, half = statistics.mean(diff), T95_DF19 * statistics.stdev(diff) / len(diff) ** 0.5
    s1 = m >= 0.02 and m - half > 0
    bad = [i for i, r in enumerate(runs["0.2"]["C"]) if r["drops"]["stable"]]
    clean_gain = mean("0.0", "N", "drift") - static["drift"]["f1"]
    c_gain = mean("0.2", "C", "drift") - static["drift"]["f1"]
    informative = clean_gain >= 0.05
    s3 = c_gain >= 0.5 * clean_gain if informative else None
    near = {a: all(mean("0.2", a, t) >= mean("0.2", "C", t) - 0.01 for t in ("stable", "drift")) for a in ("CL", "S")}
    return {"S1": {"mean_diff_C_minus_N": m, "ci95": [m - half, m + half], "met": s1},
            "S2": {"orders_with_harmful_acceptance_by_C": bad, "met": not bad},
            "S3": {"clean_N_drift_gain": clean_gain, "C_drift_gain": c_gain, "informative": informative, "met": s3},
            "all_met": bool(s1 and not bad and s3 is True),
            "user_labels_added_nothing_CL_within_0.01": near["CL"], "large_checker_added_nothing_S_within_0.01": near["S"],
            "price_of_checking_clean_C_minus_N": {t: mean("0.0", "C", t) - mean("0.0", "N", t) for t in ("stable", "drift")}}


def load_sets():
    from sklearn.model_selection import train_test_split
    train, held = G.rd(DATA / "security_train.jsonl"), G.rd(DATA / "security_test_heldout_intent.jsonl")
    s = G.split_sets(train, held)
    extra, _ = train_test_split(s["unused_train"], train_size=len(s["drift_stream"]), random_state=17,
                                stratify=[train[i]["label"] for i in s["unused_train"]])

    def items(rows, idx, prefix, drift):
        return [{"key": f"{prefix}:{i}", "text": rows[i]["text"], "truth": TO_TOOL[rows[i]["label"]], "drift": drift} for i in idx]
    return {"cold": items(train, s["cold_start"], "train", False), "a": items(train, s["stream_a"], "train", False),
            "b": items(held, s["drift_stream"], "held", True) + items(train, extra, "train", False),
            "drift_test": items(held, s["drift_test"], "held", True),
            "stable_test": [{"text": r["text"], "truth": TO_TOOL[r["label"]]} for r in G.rd(DATA / "security_test.jsonl")]}


def cisco_verdicts(items: list[dict]) -> dict:
    pairs = [(it["key"], it["text"]) for it in items]
    with open(WORK / "llama-server.log", "a") as log:
        proc = G.start_server(log)
        try:
            got = G.answers(pairs, WORK / "cisco.jsonl", G.ask_server)
        finally:
            proc.terminate()
            proc.wait(timeout=60)
    return {k: verdict(got[k]["raw"]) for k, _ in pairs}


def small_verdicts(cold: list[dict], items: list[dict]) -> dict:
    """S: L5's LoRA settings, trained on the cold start only, frozen; verdict scam iff p(security) >= 0.5."""
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    from train_banking77_lora import HYPER, SYSTEM
    tr = MlxLoraTrainer({"model": "mlx-community/Qwen3-0.6B-bf16", "python": "/opt/homebrew/bin/python3.11",
                         "labels": ["security", "other"], **HYPER})
    msgs = lambda t: [{"role": "system", "content": SYSTEM["security"]}, {"role": "user", "content": t}]  # noqa: E731
    out_dir = WORK / "s_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = out_dir / "adapter"
    if not (adapter / "adapters.safetensors").exists():
        name = {"scam": "security", "benign": "other"}
        adapter = tr.train([{"messages": msgs(it["text"]), "completion": tr.completions[name[it["truth"]]]} for it in cold], out_dir)
    cache = out_dir / "scores.jsonl"
    done = {}
    if cache.exists():
        for line in open(cache):
            rec = json.loads(line)
            done[rec["key"]] = rec["p_security"]
    todo = [it for it in items if it["key"] not in done]
    for i in range(0, len(todo), 300):
        chunk = todo[i:i + 300]
        probs = tr.score_multiclass([msgs(it["text"]) for it in chunk], adapter)
        with open(cache, "a") as f:
            for it, p in zip(chunk, probs):
                done[it["key"]] = p["security"]
                f.write(json.dumps({"key": it["key"], "p_security": p["security"]}) + "\n")
        print(f"small checker: {min(i + 300, len(todo))}/{len(todo)} scored", flush=True)
    return {it["key"]: "scam" if done[it["key"]] >= 0.5 else "benign" for it in items}


def checker_rates(items: list[dict], v: dict) -> dict:
    name = {"scam": "security", "benign": "other"}
    return {g: G.rates([name[it["truth"]] for it in items if it["drift"] == d], [v[it["key"]] for it in items if it["drift"] == d])
            for g, d in (("familiar", False), ("new_intents", True))}


def main():
    sets = load_sets()
    stream_items = sets["a"] + sets["b"]
    cisco = cisco_verdicts(stream_items)
    small = small_verdicts(sets["cold"], stream_items)
    guard = Guard([(r["text"], TO_TOOL[r["label"]]) for r in G.rd(DATA / "security_guard.jsonl")], tol=GUARD_TOL)
    usable_a = [it for it in sets["a"] if not guard.near(it["text"])]
    usable_b = [it for it in sets["b"] if not guard.near(it["text"])]
    cold_pairs = [(it["text"], it["truth"]) for it in sets["cold"]]
    train = lambda pairs: train_model([t for t, _ in pairs], [y for _, y in pairs])[0]  # noqa: E731
    cold = train(cold_pairs)
    tests = {"stable": sets["stable_test"], "drift": sets["drift_test"]}
    static = {k: evaluate(cold, v) for k, v in tests.items()}
    print("static", static, flush=True)
    runs_dir = WORK / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    runs = {str(n): {a: [] for a in ARMS} for n in NOISES}
    for order in range(ORDERS):
        for noise in NOISES:
            stream = make_stream(usable_a, usable_b, order, noise)
            for arm in ARMS:
                f = runs_dir / f"{arm}_{noise}_{order}.json"
                if f.exists():
                    res = json.loads(f.read_text())
                else:
                    start = time.time()
                    labels = [kept_label(arm, it["user"], cisco[it["key"]], small[it["key"]]) for it in stream]
                    if arm == "CL" and noise != NOISES[0]:  # CL ignores user labels: the same models as at the first noise level
                        loop = json.loads((runs_dir / f"CL_{NOISES[0]}_{order}.json").read_text())
                    else:
                        loop = run_loop(stream, labels, cold_pairs, cold, guard, tests, train)
                    res = {**loop, "order": order, "kept": kept_stats(stream, labels)}
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res))
                    tmp.replace(f)
                    print(f"order {order} noise {noise} {arm}: stable {res['final']['stable']['f1']} drift {res['final']['drift']['f1']} "
                          f"accepted {res['accepted']}/{res['accepted'] + res['rejected']} ({time.time() - start:.0f}s)", flush=True)
                runs[str(noise)][arm].append(res)

    def summary(noise, arm):
        r = runs[noise][arm]
        avg = lambda get: round(statistics.mean(get(x) for x in r), 4)  # noqa: E731
        return {**{f"{t}_{m}": avg(lambda x: x["final"][t][m]) for t in tests for m in ("f1", "security_recall", "false_alarm")},
                **{k: avg(lambda x: x["kept"][k]) for k in r[0]["kept"]},
                "accepted": avg(lambda x: x["accepted"]), "rejected": avg(lambda x: x["rejected"]),
                **{f"orders_with_harmful_{t}": sum(bool(x["drops"][t]) for x in r) for t in tests}}
    out = {"REAL_DATA": True, "block": "L14", "stage": 1, "config": {"orders": ORDERS, "every": EVERY, "noise": list(NOISES),
           "guard_tol": GUARD_TOL}, "sizes": {"cold": len(cold_pairs), "stream_a": len(usable_a), "stream_b": len(usable_b),
           "dropped_near_guard": len(stream_items) - len(usable_a) - len(usable_b), "stable_test": len(tests["stable"]),
           "drift_test": len(tests["drift"])}, "checkers": {"cisco": checker_rates(stream_items, cisco),
           "small": checker_rates(stream_items, small)}, "static": static,
           "summary": {n: {a: summary(n, a) for a in ARMS} for n in runs}, "verdict": judge(runs, static), "runs": runs}
    (HERE / "results" / "block_l14_loop.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
