"""Block L16 helpers (research/ctibench_l16.py): parsing rules, the CVSS v3.1 formula and the power calculation."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import ctibench_l16 as C  # noqa: E402


def vec(s: str) -> dict:
    return dict(p.split(":") for p in s.split("/")[1:])


@pytest.mark.parametrize("vector,score", [
    ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
    ("CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H", 5.5),      # CVE-2024-23848, the first CTI-VSP row
    ("CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N", 6.1),      # the classic reflected XSS
    ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),
    ("CVSS:3.1/AV:P/AC:H/PR:H/UI:R/S:U/C:N/I:N/A:L", 1.6),
    ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", 0.0),
])
def test_base_score_matches_known_values(vector, score):
    assert C.cvss31_base_score(vec(vector)) == score


def test_vector_parsing_takes_the_last_complete_valid_vector():
    text = "first CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H then final CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    assert C.parse_vector(text)["AV"] == "N"
    assert C.parse_vector("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H") is None          # a field missing
    assert C.parse_vector("CVSS:3.1/AV:X/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H") is None       # an invalid value
    assert C.parse_vector("no vector here") is None


def test_score_error_and_field_match():
    t = vec("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    assert C.score_error(t, t) == 0.0 and C.score_error(None, t) == 10.0
    p = vec("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N")
    assert C.score_error(p, t) == pytest.approx(9.8 - 9.1) and C.field_match(p, t) == 7 / 8 and C.field_match(None, t) == 0.0


def test_answer_parsing_rules():
    assert C.parse_letter("B") == "B" and C.parse_letter("B.") == "B" and C.parse_letter("The answer is C") == "C"
    assert C.parse_letter("Because ...") is None and C.parse_letter("") is None
    assert C.parse_cwe("It could be CWE-79 or, more exactly,\nCWE-0416") == "CWE-416" and C.parse_cwe("none") is None
    assert C.parse_cwe("cwe-20") == "CWE-20"


def test_power_rises_with_items_and_falls_with_discordance():
    assert C.power(2500, 0.2) > C.power(1000, 0.2) > C.power(500, 0.2)
    assert C.power(1000, 0.1) > C.power(1000, 0.4)
    assert 0.80 < C.power(2500, 0.2) < 0.95          # the figure quoted in the plan for CTI-MCQ
    assert C.power(1000, 0.2) < 0.7                  # and the weaker one for CTI-RCM
    assert "2500" in C.power_table()
