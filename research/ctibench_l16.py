"""Block L16 helpers (PLAN.md, draft): answer parsing, CTIBench's metrics, the CVSS v3.1 base-score formula and the power table.
No model is run here; the rules are fixed and tested before any answer exists. Run `python research/ctibench_l16.py` to print the power
table that the plan quotes.
CTIBench (Alam, Bhusal, Nguyen, Rastogi; NeurIPS 2024), CC BY-NC-SA 4.0: metrics are accuracy for CTI-MCQ and CTI-RCM and mean absolute
deviation of the CVSS base score for CTI-VSP. The prompts are the ones in the dataset's own `Prompt` column, used verbatim.
"""
import math
import re

CVSS_FIELDS = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")
_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}
_AC = {"L": 0.77, "H": 0.44}
_UI = {"N": 0.85, "R": 0.62}
_CIA = {"H": 0.56, "L": 0.22, "N": 0.0}
_PR = {"U": {"N": 0.85, "L": 0.62, "H": 0.27}, "C": {"N": 0.85, "L": 0.68, "H": 0.5}}
MAX_SCORE_ERROR = 10.0   # an unparsable vector counts as the largest possible score error


def parse_letter(text: str) -> str | None:
    """CTI-MCQ: the answer is the first A-D standing alone (CTIBench asks for a single uppercase letter)."""
    t = text.strip()
    if t and t[0] in "ABCD" and (len(t) == 1 or not t[1].isalnum()):
        return t[0]
    m = re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None


def parse_cwe(text: str) -> str | None:
    """CTI-RCM: the last CWE-n in the answer (CTIBench asks for it on the last line)."""
    found = re.findall(r"CWE-(\d+)", text, flags=re.I)
    return f"CWE-{int(found[-1])}" if found else None


def parse_vector(text: str) -> dict | None:
    """CTI-VSP: the last complete CVSS v3.x vector in the answer, as {field: value}; None if there is none."""
    found = re.findall(r"CVSS:3\.[01]/((?:[A-Z]{1,2}:[A-Z]/?){8})", text)
    for raw in reversed(found):
        parts = dict(p.split(":") for p in raw.strip("/").split("/"))
        if set(parts) == set(CVSS_FIELDS) and _valid(parts):
            return parts
    return None


def _valid(p: dict) -> bool:
    return (p["AV"] in _AV and p["AC"] in _AC and p["UI"] in _UI and p["S"] in _PR and p["PR"] in _PR["U"]
            and all(p[k] in _CIA for k in "CIA"))


def _roundup(x: float) -> float:
    i = round(x * 100000)
    return i / 100000.0 if i % 10000 == 0 else (math.floor(i / 10000) + 1) / 10.0


def cvss31_base_score(v: dict) -> float:
    """CVSS v3.1 base score from the eight base metrics (FIRST specification, section 7.1)."""
    iss = 1 - (1 - _CIA[v["C"]]) * (1 - _CIA[v["I"]]) * (1 - _CIA[v["A"]])
    changed = v["S"] == "C"
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
    expl = 8.22 * _AV[v["AV"]] * _AC[v["AC"]] * _PR[v["S"]][v["PR"]] * _UI[v["UI"]]
    if impact <= 0:
        return 0.0
    return _roundup(min(1.08 * (impact + expl), 10)) if changed else _roundup(min(impact + expl, 10))


def score_error(predicted: dict | None, truth: dict) -> float:
    return MAX_SCORE_ERROR if predicted is None else abs(cvss31_base_score(predicted) - cvss31_base_score(truth))


def field_match(predicted: dict | None, truth: dict) -> float:
    """Share of the eight vector fields that equal the truth (reported next to the score error)."""
    return 0.0 if predicted is None else sum(predicted[k] == truth[k] for k in CVSS_FIELDS) / 8


def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def power(n: int, discordant: float, delta: float = 0.03, minimum: float = 0.02, z: float = 1.96) -> float:
    """Chance that a paired accuracy comparison passes when the true gain is delta.
    Pass rule: the 95% interval is above 0 and the measured gain is at least `minimum`. `discordant` is the share of items on which exactly one
    model is right. The per-item variance of the paired difference is discordant - delta^2; the interval is approximated by the normal one."""
    se = math.sqrt(max(discordant - delta ** 2, 1e-12) / n)
    return 1 - _phi((max(minimum, z * se) - delta) / se)


def power_table(sizes=(500, 1000, 1500, 2000, 2500), discordant=(0.1, 0.2, 0.3, 0.4)) -> str:
    rows = ["n \\ discordant share | " + " | ".join(f"{d:.1f}" for d in discordant)]
    for n in sizes:
        rows.append(f"{n:>5} | " + " | ".join(f"{power(n, d):.2f}" for d in discordant))
    return "\n".join(rows)


if __name__ == "__main__":
    print(power_table())
