"""The shared guard: size/tolerance rules, metrics, accept rule, near-duplicate filter."""
import pytest

from slmesh.learn.guard import Guard, NearDup, jaccard, token_set


def items(n=100, scam=40):
    return [(f"verify prize {i}", "scam") for i in range(scam)] + \
           [(f"lunch noon {i}", "benign") for i in range(n - scam)]


def test_size_and_tolerance_rules():
    with pytest.raises(ValueError, match="at least 100"):
        Guard(items(99))
    with pytest.raises(ValueError, match="one item's worth"):
        Guard(items(100), tol=0.005)
    Guard(items(100), tol=0.01)  # exactly one item: allowed
    with pytest.raises(ValueError, match="both"):
        Guard([(f"w{i} x", "scam") for i in range(100)])


def test_metrics_and_accept_rule():
    g = Guard(items())
    good = g.metrics([0.9] * 40 + [0.1] * 60)
    assert good["scam_recall"] == 1.0 and good["benign_recall"] == 1.0
    bad_recall = g.metrics([0.9] * 38 + [0.1] * 2 + [0.1] * 60)  # 2 of 40 scams missed
    assert not g.accepts(good, bad_recall)
    assert g.accepts(bad_recall, good)
    worse_ll = g.metrics([0.55] * 40 + [0.45] * 60)  # same decisions, much worse log-loss
    assert not g.accepts(good, worse_ll)
    with pytest.raises(ValueError):
        g.metrics([0.5])


def test_sha_is_order_independent_and_content_sensitive():
    a = Guard(items())
    b = Guard(list(reversed(items())))
    c = Guard(items()[:-1] + [("lunch noon 999", "benign")])
    assert a.sha == b.sha and a.sha != c.sha


def test_near_duplicate_filter():
    assert jaccard(token_set("aa bb cc dd ee"), token_set("aa bb cc dd ee ff")) == pytest.approx(5 / 6)
    nd = NearDup(["claim your free prize now today"])
    assert nd("claim your free prize now today!") and nd("CLAIM your free prize now today")
    assert not nd("lunch at noon")
