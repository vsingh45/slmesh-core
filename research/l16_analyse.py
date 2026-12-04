"""Block L16 stage 1 analysis (PLAN.md, registered): scores every cached answer exactly and applies the registered criteria V1, V2 and C.
  /opt/homebrew/bin/python3.11 research/l16_analyse.py
Reads ~/slmesh-work/l16/answers/ (l16_answers.py) and the datasets (l16_data.py); writes research/results/block_l16_models.json.
Rules, all fixed in the plan: paired bootstrap (10,000 resamples, seed 0, 95% percentile interval) over items both models answered;
a task PASSES when the interval for (Cisco minus other) is above 0 and the measured gain is at least +0.02; V1 = MCQ and pooled RCM (CTI-RCM
plus CTI-RCM-2021) pass against Llama-3.1-8B; V2 = the same against Qwen2.5-7B; C = on the fresh CVEs Cisco minus Llama (RCM accuracy) is positive and
at least half its gain on CTI-RCM. A failed task is INCONCLUSIVE when the power at the observed discordant share is below 0.8, otherwise
NO EDGE OF 3 POINTS. Addition 2: MCQ must also pass with the cut-off replies replaced by l16_cutoff.py's longer ones. CTI-VSP is reported (score error, field match), not judged. Parsing and scoring: ctibench_l16.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import ctibench_l16 as C  # noqa: E402
import l16_answers as A  # noqa: E402
import l16_data as D  # noqa: E402

PASS_MIN_GAIN, POWER_OK, BOOT_N = 0.02, 0.8, 10_000
RCM_POOL = ("rcm", "rcm2021")


def vector_of(gt: str) -> dict:
    return dict(p.split(":") for p in gt.split("/")[1:])


def score_item(task: str, raw: str, gt: str):
    """1.0 / 0.0 for letter and CWE tasks; (score error, share of fields matched, parsed) for severity tasks."""
    if task in ("mcq", "mmlu_heldout"):
        return float(C.parse_letter(raw) == gt)
    if task in ("rcm", "rcm2021", "fresh_rcm"):
        return float(C.parse_cwe(raw) == C.parse_cwe(gt))
    pred = C.parse_vector(raw)
    truth = vector_of(gt)
    return (C.score_error(pred, truth), C.field_match(pred, truth), pred is not None)


def bootstrap(diffs: np.ndarray, n: int = BOOT_N, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    means = np.fromiter((diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(n)), dtype=float, count=n)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diffs.mean()), "ci95": [float(lo), float(hi)]}


def task_verdict(diffs: np.ndarray) -> dict:
    """diffs: per-item score of Cisco minus the other model (each 0 or 1, so -1, 0 or 1)."""
    b = bootstrap(diffs)
    d = float((diffs != 0).mean())
    power = C.power(len(diffs), d) if d > 0 else 0.0
    passed = b["ci95"][0] > 0 and b["mean"] >= PASS_MIN_GAIN
    return {**b, "n": int(len(diffs)), "discordant_share": d, "power_at_observed_share": power, "passed": bool(passed),
            "label": "pass" if passed else ("inconclusive" if power < POWER_OK else "no edge of 3 points")}


def load(model: str, task: str) -> dict:
    return {json.loads(line)["id"]: json.loads(line) for line in open(A.WORK / f"{model}_{task}.jsonl")}


def scores(model: str, tasks: tuple, items_by_task: dict) -> dict:
    """{item id: score} over the given tasks for a model."""
    out = {}
    for t in tasks:
        got = load(model, t)
        for it in items_by_task[t]:
            out[it["id"]] = score_item(t, got[it["id"]]["raw"], it["gt"])
    return out


def paired_diffs(a: dict, b: dict) -> np.ndarray:
    ids = sorted(set(a) & set(b))
    return np.array([a[i] - b[i] for i in ids], dtype=float)


def with_cutoff_check(model: str, mcq_scores: dict, items: list) -> dict:
    """CTI-MCQ scores with every cut-off registered reply replaced by the second, longer one; refuses if any is missing."""
    first, second = load(model, "mcq"), load(model, "mcq_cut")
    out = dict(mcq_scores)
    for it in items:
        if first[it["id"]]["truncated"]:
            if it["id"] not in second:
                raise SystemExit(f"{model}: cut-off item {it['id']} has no second reply; run l16_cutoff.py {model}")
            out[it["id"]] = score_item("mcq", second[it["id"]]["raw"], it["gt"])
    return out


def mcq_ok(v: dict) -> bool:
    """MCQ passes only if it passes as registered and, where computed, in the cut-off check."""
    return bool(v["mcq"]["passed"] and v.get("mcq_cutoff_check", {"passed": True})["passed"])


def severity_report(a: dict, b: dict) -> dict:
    ids = sorted(set(a) & set(b))
    err = np.array([a[i][0] - b[i][0] for i in ids])     # negative: Cisco's score error is smaller
    mean = lambda s, k: float(np.mean([s[i][k] for i in ids]))  # noqa: E731
    return {"n": len(ids), "mean_abs_score_error": {"cisco": mean(a, 0), "other": mean(b, 0)},
            "field_match": {"cisco": mean(a, 1), "other": mean(b, 1)}, "parsed_share": {"cisco": mean(a, 2), "other": mean(b, 2)},
            "error_difference_cisco_minus_other": bootstrap(err)}


def decide(v1: dict, v2: dict | None, c: dict) -> dict:
    """The stage-1 reading of the registered verdict; R1, R2 and the mesh stage come later and only if V1 holds."""
    v1_ok = mcq_ok(v1) and v1["rcm_pooled"]["passed"]
    v2_ok = bool(v2 and mcq_ok(v2) and v2["rcm_pooled"]["passed"])
    return {"V1": v1_ok, "V2": v2_ok, "C": c["met"],
            "stage1_decision": ("V1 failed: the Cisco line stops here (registered); the mesh stage is not run" if not v1_ok else
                                "V1 holds: run the mesh stage (R1, R2, E)" + ("" if c["met"] else "; C failed, so the edge may be training overlap and is not accepted")),
            "verdict_so_far": "not shown" if not (v1_ok and v2_ok and c["met"]) else "models part passes; routing still to be tested"}


def main():
    tasks = ("mcq", "mmlu_heldout", "rcm", "rcm2021", "fresh_rcm", "vsp", "fresh_vsp")
    items = {t: A.items_for(t) for t in tasks}
    S = {m: scores(m, tuple(t for t in tasks if t in A.MATRIX[m] and t not in ("vsp", "fresh_vsp")), items) for m in A.MATRIX}
    sev = {m: scores(m, ("vsp", "fresh_vsp"), items) for m in ("cisco", "llama")}
    checked = {m: with_cutoff_check(m, {it["id"]: S[m][it["id"]] for it in items["mcq"]}, items["mcq"]) for m in A.MATRIX}
    comp = {}
    for other in ("llama", "qwen"):
        d = lambda ids: paired_diffs({i: S["cisco"][i] for i in ids}, {i: S[other][i] for i in ids})  # noqa: E731
        ids = lambda *ts: [it["id"] for t in ts for it in items[t]]  # noqa: E731
        comp[other] = {"mcq": task_verdict(d(ids("mcq"))), "rcm_ctibench": task_verdict(d(ids("rcm"))),
                       "rcm_2021": task_verdict(d(ids("rcm2021"))), "rcm_pooled": task_verdict(d(ids(*RCM_POOL))),
                       "fresh_rcm": task_verdict(d(ids("fresh_rcm"))), "mmlu_heldout": task_verdict(d(ids("mmlu_heldout"))),
                       "mcq_cutoff_check": task_verdict(paired_diffs(checked["cisco"], checked[other]))}
    rcm_gain, fresh_gain = comp["llama"]["rcm_ctibench"]["mean"], comp["llama"]["fresh_rcm"]["mean"]
    c = {"fresh_gain": fresh_gain, "ctibench_rcm_gain": rcm_gain, "met": bool(fresh_gain > 0 and fresh_gain >= 0.5 * rcm_gain)}
    unparsed = {m: {t: float(np.mean([C.parse_letter(r["raw"]) is None if t in ("mcq", "mmlu_heldout") else
                                       (C.parse_cwe(r["raw"]) is None if "rcm" in t else C.parse_vector(r["raw"]) is None)
                                       for r in load(m, t).values()]))
                    for t in tasks if t in A.MATRIX[m]} for m in A.MATRIX}
    truncated = {m: {t: float(np.mean([r["truncated"] for r in load(m, t).values()])) for t in tasks if t in A.MATRIX[m]} for m in A.MATRIX}
    out = {"REAL_DATA": True, "block": "L16", "stage": 1, "rule": {"pass_min_gain": PASS_MIN_GAIN, "power_ok": POWER_OK, "bootstrap": BOOT_N},
           "comparisons": comp, "contamination_C": c,
           "severity": {"ctibench_vsp": severity_report({i: sev["cisco"][i] for i in sev["cisco"] if i.startswith("vsp:")},
                                                        {i: sev["llama"][i] for i in sev["llama"] if i.startswith("vsp:")}),
                        "fresh_vsp": severity_report({i: sev["cisco"][i] for i in sev["cisco"] if i.startswith("fresh_vsp:")},
                                                     {i: sev["llama"][i] for i in sev["llama"] if i.startswith("fresh_vsp:")})},
           "accuracy": {m: {t: float(np.mean([S[m][it["id"]] for it in items[t]])) for t in tasks
                            if t in A.MATRIX[m] and t not in ("vsp", "fresh_vsp")} for m in A.MATRIX},
           "mcq_cutoff_check_accuracy": {m: float(np.mean(list(checked[m].values()))) for m in checked},
           "unparsed_share": unparsed, "truncated_share": truncated,
           "verdict": decide(comp["llama"], comp["qwen"], c)}
    (HERE / "results" / "block_l16_models.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "comparisons"}, indent=1))
    print(json.dumps({o: {t: (round(v["mean"], 4), [round(x, 4) for x in v["ci95"]], v["label"]) for t, v in comp[o].items()} for o in comp}, indent=1))


if __name__ == "__main__":
    main()
