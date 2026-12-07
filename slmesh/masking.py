"""Replace personal details with placeholders before a request reaches any node, log or label file (`mask: true` in the mesh).

Pattern based: e-mail addresses, card numbers (Luhn-checked), IBANs, US social security numbers, phone numbers, account numbers (8 or
more digits, or any 4 or more after the word account), and names that follow a cue ("my name is", "Dear", "Mr", ...). It does NOT find
names without such a cue, addresses, or details written out in words. Do not treat it as anonymisation."""
from __future__ import annotations

import re


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (1 + i % 2)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _card(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group())
    return "[CARD]" if 13 <= len(digits) <= 19 and _luhn(digits) else m.group()


_RULES: list[tuple[re.Pattern, object]] = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"), "[IBAN]"),
    (re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])"), _card),
    (re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"), "[SSN]"),
    (re.compile(r"(?<![\w.-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-]|\.\d)"), "[PHONE]"),
    (re.compile(r"(?<![\w.-])\+\d{8,15}(?![\w-])"), "[PHONE]"),
    (re.compile(r"(\b(?:account|acct)(?:\s*(?:number|no\.?|#))?(?:\s+is)?\s*[:#]?\s*)\d{4,}", re.I), r"\1[ACCOUNT]"),
    (re.compile(r"(?<![\w.-])\d{8,}(?![\w-]|\.\d)"), "[ACCOUNT]"),
    (re.compile(r"(\b(?:[Mm]y name is|[Ii] am called|Dear|Mr\.?|Mrs\.?|Ms\.?|Dr\.?)\s+)(?!(?:Sir|Madam|Customer)\b)"
                r"[A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+)?"), r"\1[NAME]"),
]


def mask(text: str) -> str:
    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    return text
