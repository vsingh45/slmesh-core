"""Block L15 stage 2 (PLAN.md): retraining on only the labels the chosen Cisco prompt agrees with. Pre-registered; one run.
  /opt/homebrew/bin/python3.11 research/checked_loop_l15.py
Runs only if research/results/block_l15_gate.json says the gate passed. Uses L14's streams, orders, noise draws, guard, training and
test sets unchanged (checked_loop_l14), so it is paired with L14: arm N and L14's arms C and CL are read from L14's stored runs
(~/slmesh-work/l14/runs/); only C15 and CL15 are run, 80 runs, each saved to ~/slmesh-work/l15/runs/ so a crash resumes (not a
re-run). Before anything else it checks that the sets and the cold-start model equal L14's. REAL data (CC BY 4.0); the security
grouping is ours; label noise is simulated.
"""
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import checked_loop_l14 as L  # noqa: E402
import cisco_gate_l14 as G  # noqa: E402
import cisco_prompt_l15 as P  # noqa: E402
from router_headroom_m1 import verdict  # noqa: E402
from self_training_l7 import TO_TOOL, train_model  # noqa: E402
from slmesh.learn.guard import Guard  # noqa: E402

WORK14, WORK15, RESULT = G.WORK, P.WORK, HERE / "results" / "block_l15_loop.json"
NEW_ARMS, OLD_ARMS = ("C15", "CL15"), ("N", "C", "CL")
S1_MIN, S3_FRACTION, S3_MIN_CLEAN_GAIN, S4_MIN = 0.02, 0.5, 0.05, -0.02
NEAR, T95_DF19 = 0.01, L.T95_DF19


def finals(runs: dict, noise: str, arm: str, test: str) -> list[float]:
    return [r["final"][test]["f1"] for r in runs[noise][arm]]


def mean(runs: dict, noise: str, arm: str, test: str) -> float:
    return statistics.mean(finals(runs, noise, arm, test))


def paired(runs: dict, a: str, b: str, noise: str, test: str) -> dict:
    """Mean paired difference a - b of final macro-F1 over the stream orders, with a 95% t interval."""
    diff = [x - y for x, y in zip(finals(runs, noise, a, test), finals(runs, noise, b, test))]
    m, half = statistics.mean(diff), T95_DF19 * statistics.stdev(diff) / len(diff) ** 0.5
    return {"mean": m, "ci95": [m - half, m + half], "orders_worse": sum(d < 0 for d in diff)}


def judge(runs: dict, static: dict) -> dict:
    """runs[noise][arm]: per-order results, noise keys "0.0" and "0.2", arms N, C, CL (L14) and C15, CL15. Rules S1 to S4 as registered."""
    s1 = paired(runs, "C15", "N", "0.2", "stable")
    bad = [i for i, r in enumerate(runs["0.2"]["C15"]) if r["drops"]["stable"]]
    clean_gain = mean(runs, "0.0", "N", "drift") - static["drift"]["f1"]
    c_gain = mean(runs, "0.2", "C15", "drift") - static["drift"]["f1"]
    informative = clean_gain >= S3_MIN_CLEAN_GAIN
    s3 = c_gain >= S3_FRACTION * clean_gain if informative else None
    s4 = paired(runs, "C15", "N", "0.2", "drift")
    met = {"S1": s1["mean"] >= S1_MIN and s1["ci95"][0] > 0, "S2": not bad, "S3": s3, "S4": s4["mean"] >= S4_MIN}
    near = all(mean(runs, "0.2", "CL15", t) >= mean(runs, "0.2", "C15", t) - NEAR for t in ("stable", "drift"))
    return {"S1": {**s1, "met": met["S1"]},
            "S2": {"orders_with_harmful_acceptance_by_C15": bad, "orders_with_harmful_acceptance_by_N":
                   [i for i, r in enumerate(runs["0.2"]["N"]) if r["drops"]["stable"]], "met": met["S2"]},
            "S3": {"clean_N_drift_gain": clean_gain, "C15_drift_gain": c_gain, "informative": informative, "met": s3},
            "S4": {**s4, "met": met["S4"]},
            "all_met": bool(met["S1"] and met["S2"] and met["S3"] is True and met["S4"]),
            "C15_minus_L14_C": {t: paired(runs, "C15", "C", "0.2", t) for t in ("stable", "drift")},
            "user_labels_added_nothing_CL15_within_0.01": near,
            "price_of_checking_clean_C15_minus_N": {t: mean(runs, "0.0", "C15", t) - mean(runs, "0.0", "N", t)
                                                    for t in ("stable", "drift")}}


def same_as_l14(sizes: dict, static: dict) -> None:
    """Stage 2 is only paired with L14 if the sets and the cold-start model are identical."""
    old = json.loads((HERE / "results" / "block_l14_loop.json").read_text())
    for k, v in old["sizes"].items():
        if sizes.get(k) != v:
            raise SystemExit(f"set size {k} differs from L14 ({sizes.get(k)} vs {v}): stop")
    if static != old["static"]:
        raise SystemExit("static cold-start metrics differ from L14: stop")


def cisco_verdicts(items: list[dict], prompt: dict) -> dict:
    pairs = [(it["key"], it["text"]) for it in items]
    WORK15.mkdir(parents=True, exist_ok=True)
    with open(WORK15 / "llama-server.log", "a") as log:
        proc = G.start_server(log)
        try:
            got = G.answers(pairs, P.cache_of(prompt["id"]), P.make_ask(prompt))
        finally:
            proc.terminate()
            proc.wait(timeout=60)
    return {k: verdict(got[k]["raw"]) for k, _ in pairs}


def old_runs(arm: str, noise: float, order: int) -> dict:
    res = json.loads((WORK14 / "runs" / f"{arm}_{noise}_{order}.json").read_text())
    assert res["order"] == order
    return res


def main():
    chosen_id = P.load_chosen()
    train, held = G.rd(G.DATA / "security_train.jsonl"), G.rd(G.DATA / "security_test_heldout_intent.jsonl")
    prompt = next(p for p in P.build_prompts(train, G.split_sets(train, held)["cold_start"]) if p["id"] == chosen_id)
    sets = L.load_sets()
    stream_items = sets["a"] + sets["b"]
    guard = Guard([(r["text"], TO_TOOL[r["label"]]) for r in G.rd(G.DATA / "security_guard.jsonl")], tol=L.GUARD_TOL)
    usable_a = [it for it in sets["a"] if not guard.near(it["text"])]
    usable_b = [it for it in sets["b"] if not guard.near(it["text"])]
    cold_pairs = [(it["text"], it["truth"]) for it in sets["cold"]]
    train_fn = lambda pairs: train_model([t for t, _ in pairs], [y for _, y in pairs])[0]  # noqa: E731
    cold = train_fn(cold_pairs)
    tests = {"stable": sets["stable_test"], "drift": sets["drift_test"]}
    static = {k: L.evaluate(cold, v) for k, v in tests.items()}
    sizes = {"cold": len(cold_pairs), "stream_a": len(usable_a), "stream_b": len(usable_b),
             "dropped_near_guard": len(stream_items) - len(usable_a) - len(usable_b), "stable_test": len(tests["stable"]),
             "drift_test": len(tests["drift"])}
    same_as_l14(sizes, static)
    print("same sets and cold-start model as L14; static", static, flush=True)
    cisco = cisco_verdicts(stream_items, prompt)
    runs_dir = WORK15 / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    runs = {str(n): {a: [] for a in OLD_ARMS + NEW_ARMS} for n in L.NOISES}
    for order in range(L.ORDERS):
        for noise in L.NOISES:
            stream = L.make_stream(usable_a, usable_b, order, noise)
            for arm in OLD_ARMS:
                runs[str(noise)][arm].append(old_runs(arm, noise, order))
            for arm in NEW_ARMS:
                f = runs_dir / f"{arm}_{noise}_{order}.json"
                if f.exists():
                    res = json.loads(f.read_text())
                else:
                    start = time.time()
                    base = arm[:-2]  # "C" or "CL": the L14 label rule, now with the chosen prompt's verdicts
                    labels = [L.kept_label(base, it["user"], cisco[it["key"]], None) for it in stream]
                    if arm == "CL15" and noise != L.NOISES[0]:  # CL15 ignores user labels: same models as at the first noise level
                        loop = json.loads((runs_dir / f"CL15_{L.NOISES[0]}_{order}.json").read_text())
                    else:
                        loop = L.run_loop(stream, labels, cold_pairs, cold, guard, tests, train_fn)
                    res = {**loop, "order": order, "kept": L.kept_stats(stream, labels)}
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
    out = {"REAL_DATA": True, "block": "L15", "stage": 2, "chosen_prompt": chosen_id,
           "config": {"orders": L.ORDERS, "every": L.EVERY, "noise": list(L.NOISES), "guard_tol": L.GUARD_TOL},
           "sizes": sizes, "checker": L.checker_rates(stream_items, cisco), "static": static,
           "summary": {n: {a: summary(n, a) for a in OLD_ARMS + NEW_ARMS} for n in runs}, "verdict": judge(runs, static), "runs": runs}
    RESULT.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
