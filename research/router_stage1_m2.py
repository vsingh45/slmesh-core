"""Block M2 stage 1 (PLAN.md): baselines and cheap learned routers on the cross-fitted table. Pre-registered; one run.
  python3.11 research/router_stage1_m2.py
Reads ~/slmesh-work/m2/table.jsonl (stage 0; its SHA-256 is checked against block_m2_stage0.json). For each test fold f the dev fold is
(f+1) % 6 and the training data are the other four folds. Arms: always-small, always-big, oracle, a confidence threshold (tau tuned on dev),
a TF-IDF logistic-regression router (threshold tuned on dev), and the LinUCB bandit of slmesh/planner/learned.py (3 order seeds, then frozen).
Details the registration left open, fixed before any result: ties between equal dev rewards go to the cheaper setting (lower tau, higher P(big)
threshold); TF-IDF uses scikit-learn defaults apart from word 1-2-grams; LR uses C=1.0, lbfgs, max_iter 1000; the label is "big strictly
better than small in reward"; the comparator in C1 is the baseline with the highest pooled TEST reward among always-small, always-big and the
threshold router; the statistics are a cluster bootstrap over the 77 intents (10,000 resamples, seed 1).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

TABLE = Path.home() / "slmesh-work" / "m2" / "table.jsonl"
STAGE0 = HERE / "results" / "block_m2_stage0.json"
RESULT = HERE / "results" / "block_m2_stage1.json"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
THRS = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
ALPHA, PASSES, ORDER_SEEDS = 0.6, 3, (0, 1, 2)
MARGIN, BOOT, BOOT_SEED = 0.03, 10_000, 1
K = 6
ROUTES = ("small", "big")


def load_table(path: Path = TABLE, expect_sha: str | None = None) -> list[dict]:
    body = Path(path).read_text()
    if expect_sha and hashlib.sha256(body.encode()).hexdigest() != expect_sha:
        raise ValueError("table.jsonl does not match the SHA-256 recorded by stage 0")
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def arrays(table, cfg=None) -> dict:
    """R[i, a]: reward of route a (small, big); H[i, a]: 1 if a scam message gets a scam verdict from route a; C[i, a]: its cost."""
    from slmesh.learn.reward_guard import _trace
    from slmesh.learn.rewards import RewardConfig, explicit_reward
    cfg = cfg or RewardConfig()
    n = len(table)
    R, H, C = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    for i, r in enumerate(table):
        for a, name in enumerate(ROUTES):
            o = r["routes"][name]
            R[i, a] = explicit_reward(_trace(o["verdict"], o["cost"]), r["label"], cfg)
            H[i, a] = float(r["label"] == "scam" and o["verdict"] == "scam")
            C[i, a] = o["cost"]
    return {"R": R, "H": H, "C": C, "fold": np.array([r["fold"] for r in table]),
            "intent": np.array([r["intent"] for r in table]), "p": np.array([r["p_security"] for r in table]),
            "text": [r["text"] for r in table], "scam": np.array([r["label"] == "scam" for r in table])}


def reward_of(A: dict, idx: np.ndarray, choice: np.ndarray) -> float:
    return float(A["R"][idx, choice].mean())


def pick_tau(A, dev):
    conf = np.maximum(A["p"], 1 - A["p"])
    best = None
    for tau in TAUS:  # ascending: strict > keeps the lowest tau among ties
        r = reward_of(A, dev, (conf[dev] < tau).astype(int))
        if best is None or r > best[0] + 1e-12:
            best = (r, tau)
    return best[1]


def threshold_choice(A, idx, tau):
    return (np.maximum(A["p"][idx], 1 - A["p"][idx]) < tau).astype(int)


def tfidf_router(A, train, dev, test):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    y = (A["R"][train, 1] > A["R"][train, 0] + 1e-12).astype(int)
    if y.min() == y.max():  # nothing to learn from: always the single class
        return {"dev": np.full(len(dev), y[0]), "test": np.full(len(test), y[0]), "thr": None}
    vec = TfidfVectorizer(ngram_range=(1, 2))
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=0)
    clf.fit(vec.fit_transform([A["text"][i] for i in train]), y)
    pdev = clf.predict_proba(vec.transform([A["text"][i] for i in dev]))[:, 1]
    ptest = clf.predict_proba(vec.transform([A["text"][i] for i in test]))[:, 1]
    best = None
    for thr in reversed(THRS):  # descending: strict > keeps the highest threshold (fewest big calls) among ties
        r = reward_of(A, dev, (pdev >= thr).astype(int))
        if best is None or r > best[0] + 1e-12:
            best = (r, thr)
    thr = best[1]
    return {"dev": (pdev >= thr).astype(int), "test": (ptest >= thr).astype(int), "thr": thr}


def linucb_router(A, train, dev, test, seed):
    from slmesh.bus import Context
    from slmesh.planner.features import featurize
    from slmesh.planner.learned import LinUCBPlanner
    X = {i: featurize(A["text"][i]) for i in set(train) | set(dev) | set(test)}
    pl = LinUCBPlanner(list(ROUTES), alpha=ALPHA, learn_online=True, seed=seed)
    rng = np.random.default_rng(seed)

    def ctx(i):
        c = Context(user_text=A["text"][i])
        c.meta["_x"] = X[i]
        return c
    for _ in range(PASSES):
        for i in rng.permutation(train):
            c = ctx(i)
            route = pl.choose(c)
            pl.update(c, route, float(A["R"][i, ROUTES.index(route)]))
    pl.freeze()
    pick = lambda idx: np.array([ROUTES.index(pl.choose(ctx(i))) for i in idx])  # noqa: E731
    return {"dev": pick(dev), "test": pick(test)}


def run_arms(A) -> dict:
    """Choices (0 = small, 1 = big) per arm for every test fold's test and dev messages, in global index space."""
    n = len(A["R"])
    arms = {k: {"test": np.zeros(n), "dev": np.full(n, np.nan), "tau_or_thr": {}} for k in
            ("always-small", "always-big", "threshold", "tfidf-lr", "linucb-s0", "linucb-s1", "linucb-s2", "oracle")}
    for f in range(K):
        test = np.where(A["fold"] == f)[0]
        dev = np.where(A["fold"] == (f + 1) % K)[0]
        train = np.where((A["fold"] != f) & (A["fold"] != (f + 1) % K))[0]
        tau = pick_tau(A, dev)
        t = tfidf_router(A, train, dev, test)
        arms["always-small"]["test"][test] = 0
        arms["always-big"]["test"][test] = 1
        arms["threshold"]["test"][test] = threshold_choice(A, test, tau)
        arms["threshold"]["tau_or_thr"][f] = tau
        arms["tfidf-lr"]["test"][test] = t["test"]
        arms["tfidf-lr"]["tau_or_thr"][f] = t["thr"]
        for s in ORDER_SEEDS:
            lr = linucb_router(A, train, dev, test, s)
            arms[f"linucb-s{s}"]["test"][test] = lr["test"]
            arms[f"linucb-s{s}"]["dev"][dev] = lr["dev"]
        arms["oracle"]["test"][test] = A["R"][test].argmax(axis=1)
        arms["always-small"]["dev"][dev] = 0
        arms["always-big"]["dev"][dev] = 1
        arms["threshold"]["dev"][dev] = threshold_choice(A, dev, tau)
        arms["tfidf-lr"]["dev"][dev] = t["dev"]
    return arms


def per_message(A, choice) -> dict:
    idx = np.arange(len(choice))
    c = choice.astype(int)
    return {"reward": A["R"][idx, c], "cost": A["C"][idx, c], "hit": A["H"][idx, c]}


def cluster_boot(A, diff: np.ndarray, n_boot: int = BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% interval of the mean of a per-message difference, resampling whole intents."""
    names, inv = np.unique(A["intent"], return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(names))
    cnts = np.bincount(inv, minlength=len(names)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    est = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarise(A, arms) -> dict:
    n_scam = A["scam"].sum()
    mean_seeds = lambda key: np.mean([per_message(A, arms[f"linucb-s{s}"]["test"])[key] for s in ORDER_SEEDS], axis=0)  # noqa: E731
    msg = {k: per_message(A, v["test"]) for k, v in arms.items() if not k.startswith("linucb-s")}
    msg["linucb"] = {k: mean_seeds(k) for k in ("reward", "cost", "hit")}
    dev_reward = {}
    for k in ("always-small", "always-big", "threshold", "tfidf-lr"):
        d = ~np.isnan(arms[k]["dev"])
        dev_reward[k] = float(per_message(A, np.nan_to_num(arms[k]["dev"]))["reward"][d].mean())
    d = ~np.isnan(arms["linucb-s0"]["dev"])
    dev_reward["linucb"] = float(np.mean([per_message(A, np.nan_to_num(arms[f"linucb-s{s}"]["dev"]))["reward"][d].mean()
                                          for s in ORDER_SEEDS]))
    out = {"arms": {}, "dev_reward": dev_reward}
    for k, m in msg.items():
        out["arms"][k] = {"test_reward": float(m["reward"].mean()), "cost": float(m["cost"].mean()),
                          "scam_recall": float((m["hit"] * A["scam"]).sum() / n_scam),
                          "per_fold_reward": {str(f): float(m["reward"][A["fold"] == f].mean()) for f in range(K)}}
    out["linucb_seed_rewards"] = [float(per_message(A, arms[f"linucb-s{s}"]["test"])["reward"].mean()) for s in ORDER_SEEDS]
    base = {k: out["arms"][k]["test_reward"] for k in ("always-small", "always-big", "threshold")}
    best_b = max(base, key=base.get)
    cheap = max(("tfidf-lr", "linucb"), key=lambda k: dev_reward[k])
    diff = msg[cheap]["reward"] - msg[best_b]["reward"]
    lo, hi = cluster_boot(A, diff)
    out["C1"] = {"comparator": best_b, "comparator_reward": base[best_b], "cheap_router": cheap,
                 "cheap_reward": out["arms"][cheap]["test_reward"], "diff": float(diff.mean()), "ci95": [lo, hi],
                 "margin": MARGIN, "met": bool(diff.mean() >= MARGIN and lo > 0)}
    best_arm = max(("always-small", "always-big", "threshold", "tfidf-lr", "linucb"), key=lambda k: out["arms"][k]["test_reward"])
    room = out["arms"]["oracle"]["test_reward"] - out["arms"][best_arm]["test_reward"]
    out["spend_gate"] = {"best_stage1_arm": best_arm, "oracle_minus_best": float(room), "needed": MARGIN, "room_remains": bool(room >= MARGIN)}
    for k in ("always-small", "always-big", "threshold", "tfidf-lr", "linucb"):
        d_ = msg[k]["reward"] - msg[best_b]["reward"]
        out["arms"][k]["diff_vs_comparator"] = {"diff": float(d_.mean()), "ci95": list(cluster_boot(A, d_))}
    out["chosen"] = {"tau": {str(f): arms["threshold"]["tau_or_thr"][f] for f in range(K)},
                     "tfidf_thr": {str(f): arms["tfidf-lr"]["tau_or_thr"][f] for f in range(K)}}
    return out


def main() -> None:
    s0 = json.loads(STAGE0.read_text())
    if not s0["gate"]["pass"]:
        raise SystemExit("stage 0 gate did not pass: stage 1 does not run")
    table = load_table(TABLE, s0["table_sha256"])
    A = arrays(table)
    res = summarise(A, run_arms(A))
    res.update({"REAL_DATA": True, "n": len(table), "table_sha256": s0["table_sha256"]})
    RESULT.write_text(json.dumps(res, indent=1))
    for k, v in res["arms"].items():
        print(f"{k:13s} test reward {v['test_reward']:.4f}  cost {v['cost']:.2f}  scam recall {v['scam_recall']:.3f}", flush=True)
    print("dev reward", {k: round(v, 4) for k, v in res["dev_reward"].items()})
    print("C1", json.dumps(res["C1"]))
    print("spend gate", json.dumps(res["spend_gate"]))


if __name__ == "__main__":
    main()
