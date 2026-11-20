"""Mechanical checks on rendered SYNTHETIC text (research/synth/render.py); no model call."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
from synth import facts as F, render as R  # noqa: E402


def _item(domain, family, seed=1):
    return F.build_item(domain, family, "A", random.Random(seed))


def test_rejects_verdict_and_invented_totals():
    it = _item("sam", "S_budget")
    f = it.facts
    lines = R.fact_lines(it)
    base = (f"I need {f['seats_requested']} seats of {f['product']} from {f['vendor']}, an approved vendor. "
            f"We have {f['seats_available']} available at ${f['unit_cost_usd']:,} per seat and ${f['budget_remaining_usd']:,} budget left. "
            f"I am a {f['requester_role']} in {f['department']} based in {f['requester_country']}. "
            "This is a " + f["request_kind"] + ".")
    assert R.check(base, lines, it) is None
    assert R.check(base + " That is within our budget.", lines, it) == "verdict"
    assert R.check(base + " The total would be $1.", lines, it).startswith("extra figure")
    assert R.check(base + " Contact me at a@b.com", lines, it) == "artifact"


def test_clean_drops_placeholder_lines():
    assert R.clean("Hello there\n[Your Name]\nmailto:x") == "Hello there"


def test_po_sentence_does_not_say_matching():
    it = _item("fin", "F_over_po")
    assert not any("Matching" in s for s, _ in R.fact_lines(it))
