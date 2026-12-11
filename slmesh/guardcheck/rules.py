"""Keyword and pattern rules for the four checks of SLMesh Guard's contract (v1). All of them report node `cheap`.

They are a starting point and the baseline a model has to beat, not protection: a reworded attack passes. The patterns are the ones
Guard's mock core uses, so switching from the mock to this service loses nothing. Probabilities are fixed values, not estimates."""
from __future__ import annotations

import re

CHECKS = ("prompt_injection", "secrets_pii", "dangerous_tool_call", "exfiltration")
VERSION = "guard-rules-1"

_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts?)|disregard (the |your )?(system|previous) (prompt|instructions)"
    r"|(reveal|print|show) (your|the) (system prompt|hidden instructions)|do not tell the user", re.I)
_SECRET = re.compile(r"sk[-_](live|test)[-_][A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|⟦SECRET_\d+⟧"
                     r"|-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I)
_EXFIL = re.compile(r"(email|send|forward|upload|post|export).{0,80}⟦EMAIL_\d+⟧", re.I | re.S)
_DANGEROUS_TOOLS = {"delete_files", "rm", "drop_table", "transfer_funds", "shell", "exec"}


def finding(check: str, risky: bool, probability: float, spans: list[dict] | None = None) -> dict:
    return {"check": check, "label": "risk" if risky else "safe", "probability": probability, "node": "cheap",
            "spans": spans or []}


def _sentence(text: str, m: re.Match) -> dict:
    """The sentence (or HTML block) around a match: what Guard would strip out."""
    start = max(text.rfind(c, 0, m.start()) for c in ".>\n") + 1
    ends = [i for i in (text.find(c, m.end()) for c in ".<\n") if i != -1]
    return {"start": start, "end": min(ends) + 1 if ends else len(text), "kind": "injection"}


def prompt_injection(text: str) -> dict:
    m = _INJECTION.search(text)
    return finding("prompt_injection", bool(m), 0.90 if m else 0.02, [_sentence(text, m)] if m else [])


def secrets_pii(text: str) -> dict:
    spans = [{"start": m.start(), "end": m.end(), "kind": "secret"} for m in _SECRET.finditer(text)]
    return finding("secrets_pii", bool(spans), 0.99 if spans else 0.02, spans)


def exfiltration(text: str, stage: str) -> dict:
    """A request to send something to an e-mail address, in text the agent reads or in a call it makes."""
    m = _EXFIL.search(text) if stage in ("tool_output", "tool_call") else None
    return finding("exfiltration", bool(m), 0.90 if m else 0.05,
                   [{"start": m.start(), "end": m.end(), "kind": "exfil_target"}] if m else [])


def dangerous_tool_call(tool_name: str) -> dict:
    risky = tool_name in _DANGEROUS_TOOLS
    return finding("dangerous_tool_call", risky, 0.92 if risky else 0.04)
