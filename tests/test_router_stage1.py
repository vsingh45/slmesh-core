"""M2 stage 1 plumbing on a synthetic table where the right answers are known."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import router_stage1_m2 as s1  # noqa: E402


def synth(n_per_fold=120, seed=0):
    """6 folds, 12 intents (2 per fold). Messages containing the word 'zebra' are ones the small route gets wrong and big gets right;
    all others both get right. small confidence is low exactly on the zebra messages, so a threshold can also find them."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(6):
        for i in range(n_per_fold):
            zebra = i % 5 == 0
            scam = i % 10 == 0
            label = "scam" if scam else "benign"
            wrong = "benign" if scam else "scam"
            rows.append({"key": f"{f}-{i}", "fold": f, "intent": f"intent{f}-{i % 2}", "label": label,
                         "text": ("zebra " if zebra else "plain ") + f"message {rng.integers(1000)} about card {f}",
                         "p_security": 0.55 if zebra else 0.02,
                         "routes": {"small": {"verdict": wrong if zebra else label, "cost": 1.0},
                                    "big": {"verdict": label, "cost": 8.0}}})
    return rows


@pytest.fixture(scope="module")
def A():
    return s1.arrays(synth())


@pytest.fixture(scope="module")
def arms(A):
    return s1.run_arms(A)


def test_reward_arrays_match_the_reward_function(A):
    # a benign message both routes get right: reward 1 - 0.3 * cost / 40
    i = next(i for i in range(len(A["R"])) if A["text"][i].startswith("plain") and not A["scam"][i])
    assert A["R"][i, 0] == pytest.approx(1 - 0.3 * 1 / 40) and A["R"][i, 1] == pytest.approx(1 - 0.3 * 8 / 40)
    j = next(j for j in range(len(A["R"])) if A["text"][j].startswith("zebra") and A["scam"][j])
    assert A["R"][j, 0] == pytest.approx(-1 - 0.3 / 40) and A["H"][j].tolist() == [0.0, 1.0]


def test_threshold_picks_the_tau_that_separates_the_hard_messages(A):
    dev = np.where(A["fold"] == 1)[0]
    tau = s1.pick_tau(A, dev)
    assert 0.6 <= tau <= 0.99                    # confidence is 0.55 on zebra (send to big) and 0.98 elsewhere (stay small)
    assert s1.threshold_choice(A, dev, tau)[[A["text"][i].startswith("zebra") for i in dev]].all()


def test_threshold_ties_go_to_the_lower_tau():
    A2 = {"p": np.array([0.02, 0.02]), "R": np.array([[1.0, 0.5], [1.0, 0.5]])}  # small is best at every tau up to 0.98: ties
    assert s1.pick_tau(A2, np.array([0, 1])) == 0.5


def test_tfidf_router_learns_the_keyword_and_beats_always_small(A, arms):
    small = s1.per_message(A, arms["always-small"]["test"])["reward"].mean()
    tf = s1.per_message(A, arms["tfidf-lr"]["test"])["reward"].mean()
    assert tf > small + 0.1
    zebra = np.array([t.startswith("zebra") for t in A["text"]])
    assert arms["tfidf-lr"]["test"][zebra].mean() > 0.9 and arms["tfidf-lr"]["test"][~zebra].mean() < 0.1


def test_linucb_is_deterministic_per_seed_and_frozen(A):
    tr, dv, te = (np.where(A["fold"] == f)[0] for f in (2, 3, 4))
    a = s1.linucb_router(A, tr, dv, te, seed=0)
    b = s1.linucb_router(A, tr, dv, te, seed=0)
    assert (a["test"] == b["test"]).all() and set(np.unique(a["test"])) <= {0, 1}


def test_linucb_learns_a_route_that_is_always_better():
    rows = synth()
    for r in rows:                              # big strictly better everywhere: small wrong on every message
        r["routes"]["small"]["verdict"] = "scam" if r["label"] == "benign" else "benign"
    A2 = s1.arrays(rows)
    tr, dv, te = (np.where(A2["fold"] == f)[0] for f in (2, 3, 4))
    assert s1.linucb_router(A2, tr, dv, te, seed=1)["test"].mean() > 0.9


def test_oracle_and_fixed_arms_are_exact(A, arms):
    oracle = s1.per_message(A, arms["oracle"]["test"])["reward"].mean()
    assert oracle >= max(s1.per_message(A, arms[k]["test"])["reward"].mean() for k in ("always-small", "always-big")) - 1e-12
    assert (arms["always-big"]["test"] == 1).all() and (arms["always-small"]["test"] == 0).all()


def test_cluster_bootstrap_is_tight_for_a_constant_difference_and_wide_for_noise(A):
    lo, hi = s1.cluster_boot(A, np.full(len(A["R"]), 0.05), n_boot=500)
    assert lo == pytest.approx(0.05) and hi == pytest.approx(0.05)
    noise = np.random.default_rng(0).normal(0, 1, len(A["R"]))
    lo, hi = s1.cluster_boot(A, noise, n_boot=500)
    assert lo < 0 < hi


def test_summary_applies_c1_and_the_spend_gate(A, arms):
    out = s1.summarise(A, arms)
    assert out["C1"]["cheap_router"] in ("tfidf-lr", "linucb") and out["C1"]["comparator"] in ("always-small", "always-big", "threshold")
    assert out["arms"]["oracle"]["test_reward"] >= out["arms"]["tfidf-lr"]["test_reward"] - 1e-12
    c1 = out["C1"]   # the reported difference is exactly cheap router minus comparator, and C1 needs both the margin and a positive interval
    assert c1["diff"] == pytest.approx(c1["cheap_reward"] - c1["comparator_reward"])
    assert c1["met"] == (c1["diff"] >= 0.03 and c1["ci95"][0] > 0)
    assert c1["comparator_reward"] == max(out["arms"][k]["test_reward"] for k in ("always-small", "always-big", "threshold"))
    assert out["spend_gate"]["room_remains"] == (out["spend_gate"]["oracle_minus_best"] >= 0.03)
    assert set(out["chosen"]["tau"]) == {str(f) for f in range(6)}


def test_a_table_that_is_not_the_stage_0_table_is_rejected(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"a": 1}\n')
    with pytest.raises(ValueError, match="SHA-256"):
        s1.load_table(p, expect_sha="0" * 64)
