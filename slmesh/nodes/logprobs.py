"""Turn a judge model's token logprobs into a probability for its label.

A judge answers `{"label": "scam", "confidence": 0.9}`. The stated number is the model's own claim
and was uninformative for small models; the probability it put on the label token itself is read
from the logits and is calibrated for a model fine-tuned on the task (see research/PLAN.md, block J).
Input is the normalised backend format: a list of {token, logprob, top_logprobs: [{token, logprob}]}.
"""
from __future__ import annotations

import math
import re

LABELS = ("scam", "benign")  # the judge label set; adapters.py re-exports it

_AT_LABEL = re.compile(r'"label"\s*:\s*"$')


def label_probability(tokens: list[dict] | None, labels: tuple[str, str] = LABELS) -> float | None:
    """p(labels[0]) from the token right after `"label": "`; None if it cannot be found.
    A label may span tokens (e.g. 'ben'+'ign'), so alternatives are matched by prefix."""
    if not tokens:
        return None
    text = ""
    for t in tokens:
        if _AT_LABEL.search(text):
            mass = [0.0, 0.0]
            for c in t.get("top_logprobs") or [t]:
                tok = c["token"].strip().lower()
                for i, lab in enumerate(labels):
                    if tok and lab.startswith(tok):
                        mass[i] += math.exp(c["logprob"])
            tot = mass[0] + mass[1]
            return mass[0] / tot if tot > 0 else None
        text += t["token"]
    return None
