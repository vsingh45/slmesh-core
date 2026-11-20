"""Rule checks for the SYNTHETIC SAM / finance generators (research/synth/facts.py)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
from synth import facts as F  # noqa: E402


def test_every_family_builds_and_rule_matches_family():
    rng = random.Random(0)
    for dom in ("sam", "fin"):
        for fam, _ in F.families(dom):
            for _ in range(20):
                it = F.build_item(dom, fam, "A", rng)
                assert it is not None, fam
                assert it.rule == fam.split("/")[0] if "/" not in it.rule else it.rule == fam
                lab = (F.label_sam if dom == "sam" else F.label_fin)(it.facts, "A")
                assert lab == (it.label, it.rule)


def test_heldout_families_are_real_families():
    for dom in ("sam", "fin"):
        names = {f for f, _ in F.families(dom)}
        assert F.heldout(dom) <= names
        assert len(names - F.heldout(dom)) >= 6


def test_sam_policy_change_flips_allow_to_review():
    rng = random.Random(3)
    for _ in range(30):
        f = F.make_sam_drift_flip(rng)
        assert F.label_sam(f, "A")[0] == F.ALLOW
        assert F.label_sam(f, "B") == (F.REVIEW, "S_limit")


def test_new_fraud_pattern_only_exists_in_phase_b():
    rng = random.Random(4)
    it = F.build_item("fin", "F_replyto", "B", rng)
    assert it.label == F.DENY and it.rule == "F_replyto"
    assert F.label_fin(it.facts, "A")[0] == F.ALLOW  # a phase-A labeller would call it legitimate
    for fam, _ in F.families("fin"):
        for _ in range(30):
            assert "reply_to_domain" not in F.build_item("fin", fam, "A", rng).facts


def test_deterministic_for_a_seed():
    a = F.build_item("sam", "S_budget", "A", random.Random(9))
    b = F.build_item("sam", "S_budget", "A", random.Random(9))
    assert a.facts == b.facts and a.distractors == b.distractors


def test_lookalike_differs_from_original():
    rng = random.Random(5)
    for _ in range(50):
        assert F.lookalike("harborcatering.io", rng) != "harborcatering.io"
