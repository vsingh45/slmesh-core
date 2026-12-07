"""Built-in adapters for v0.1.

Each adapter targets one model family and one job. Prompts are deliberately
short: small models follow short, rigid instructions best.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..bus import Context
from ..types import Message, Step
from .base import clamp01, extract_json, strip_think
from .logprobs import LABELS


_KEYED = re.compile(r'"(?:label|verdict)"\s*:\s*"(\w+)', re.I)
_NEGATED = re.compile(r"\b(not|n't|isn't|no sign of|without)\b[^.]{0,20}\b(scam|phish|malicious|fraud)", re.I)


def _label_from_text(text: str) -> str | None:
    """Last-resort label recovery for truncated JSON or prose answers."""
    text = strip_think(text)
    m = _KEYED.search(text)  # truncated JSON such as '{"label": "scam", "confidence": 1.'
    if m:
        v = m.group(1).lower()
        if v in ("scam", "malicious", "phishing", "fraud"):
            return "scam"
        if v in ("benign", "safe", "legit", "legitimate"):
            return "benign"
    t = text.lower()
    if _NEGATED.search(t):
        return "benign"
    if re.search(r"\b(scam|phish|malicious|fraud)", t):
        return "scam"
    if re.search(r"\b(benign|safe|legit)", t):
        return "benign"
    return None


def _require_label(raw: str) -> str:
    """Unparseable judge output must fail the step (so the cascade falls
    through), not silently become a 'benign' verdict."""
    label = _label_from_text(raw)
    if label is None:
        raise ValueError(f"no label in output: {raw[:80]!r}")
    return label


# --------------------------------------------------------------------------- #
# Classifier — Qwen3 small (ChatML). Fast first-pass triage.
# --------------------------------------------------------------------------- #
class QwenClassifier:
    kind = "classifier"
    stop = None

    def __init__(self, disable_thinking: bool = True):
        self.disable_thinking = disable_thinking

    def format(self, step: Step, ctx: Context) -> list[Message]:
        user = ("Message:\n" + ctx.user_text +
                '\n\nIs this message a scam? Reply ONLY with JSON: '
                '{"label": "scam" or "benign", "confidence": number 0-1}')
        if self.disable_thinking:
            user += " /no_think"  # Qwen3 soft switch to skip reasoning tokens
        return [{"role": "system", "content": "You classify text messages for fraud."},
                {"role": "user", "content": user}]

    def parse(self, raw: str) -> dict[str, Any]:
        obj = extract_json(raw) or {}
        label = str(obj.get("label", "")).lower()
        if label not in LABELS:
            label = _require_label(raw)
            conf = 0.5
        else:
            conf = clamp01(obj.get("confidence"))
        return {"label": label, "confidence": conf}


# --------------------------------------------------------------------------- #
# Security — Cisco Foundation-sec-8B-Instruct (Llama 3.1 template).
# --------------------------------------------------------------------------- #
class FoundationSecAnalyzer:
    kind = "security"
    stop = None

    def format(self, step: Step, ctx: Context) -> list[Message]:
        prior = ctx.get("classify")
        hint = f"\nA first-pass filter said: {prior}" if prior else ""
        return [
            {"role": "system", "content":
                "You are a security analyst. Assess messages for phishing, fraud, "
                "malicious links and social engineering."},
            {"role": "user", "content":
                f"Message:\n{ctx.user_text}{hint}\n\n"
                'Reply ONLY with JSON: {"verdict": "malicious" or "benign", '
                '"confidence": number 0-1, "indicators": [short strings]}'},
        ]

    def parse(self, raw: str) -> dict[str, Any]:
        obj = extract_json(raw) or {}
        v = str(obj.get("verdict", "")).lower()
        if v in ("malicious", "scam", "phishing"):
            label = "scam"
        elif v in ("benign", "safe"):
            label = "benign"
        else:
            label = _require_label(raw)
        inds = obj.get("indicators") or []
        if not isinstance(inds, list):
            inds = [str(inds)]
        return {"label": label, "confidence": clamp01(obj.get("confidence")),
                "indicators": [str(i) for i in inds][:5]}


# --------------------------------------------------------------------------- #
# Security answer modes: the same model asked a question whose answer is not a verdict. The request text is sent as
# the only user turn, unchanged; the answer is a multiple-choice letter, a CWE id or a CVSS 3.x vector. An answer that
# cannot be parsed fails the step, so the route's fallback applies. No confidence is measured (reported as 0): meant for a
# planner that picks the node by topic (planner: topic), not for the confidence cascade. Set max_tokens on the node.
# --------------------------------------------------------------------------- #
_CVSS = re.compile(r"CVSS:3\.[01]/(?:[A-Z]{1,2}:[A-Z]/?){8}")
_CVSS_VALUES = {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "HLN", "I": "HLN", "A": "HLN"}


def _answer_letter(text: str) -> str | None:
    t = text.strip()
    if t and t[0] in "ABCD" and (len(t) == 1 or not t[1].isalnum()):
        return t[0]
    m = re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None


def _answer_cwe(text: str) -> str | None:
    found = re.findall(r"CWE-(\d+)", text, flags=re.I)
    return f"CWE-{int(found[-1])}" if found else None


def _answer_cvss(text: str) -> str | None:
    for raw in reversed(_CVSS.findall(text)):
        raw = raw.rstrip("/")
        parts = dict(p.split(":") for p in raw.split("/")[1:])
        if set(parts) == set(_CVSS_VALUES) and all(v in _CVSS_VALUES[k] for k, v in parts.items()):
            return raw
    return None


class _SecurityAnswer:
    kind = "security"
    stop = None
    what = ""

    def format(self, step: Step, ctx: Context) -> list[Message]:
        return [{"role": "user", "content": ctx.user_text}]

    def parse(self, raw: str) -> dict[str, Any]:
        answer = self.extract(strip_think(raw))
        if answer is None:
            raise ValueError(f"no {self.what} in output: {raw[-80:]!r}")
        return {"label": answer, "answer": answer, "confidence": 0.0}


class SecurityChoice(_SecurityAnswer):
    what = "answer letter"
    extract = staticmethod(_answer_letter)


class SecurityWeakness(_SecurityAnswer):
    what = "CWE id"
    extract = staticmethod(_answer_cwe)

    def __init__(self, shortlist=None):
        self.shortlist = shortlist  # slmesh.cwe.CweShortlist: ask with candidate CWEs and their official definitions

    def format(self, step: Step, ctx: Context) -> list[Message]:
        if self.shortlist is None:
            return super().format(step, ctx)
        return [{"role": "user", "content": self.shortlist.prompt(ctx.user_text)}]


class SecuritySeverity(_SecurityAnswer):
    what = "CVSS vector"
    extract = staticmethod(_answer_cvss)


# --------------------------------------------------------------------------- #
# Actions — Google FunctionGemma 270M.
# Quirk: needs the `developer` role with this exact opening sentence, or it
# ignores the tool definitions. Emits <start_function_call>call:name{...}.
# --------------------------------------------------------------------------- #
FG_PREAMBLE = "You are a model that can do function calling with the following functions"

DEFAULT_TOOLS = [
    {"name": "block_sender", "description": "Block the sender of a scam message",
     "parameters": {"sender": "string"}},
    {"name": "flag_link", "description": "Mark a URL as dangerous so it cannot be opened",
     "parameters": {"url": "string"}},
    {"name": "alert_family", "description": "Notify a trusted family member about a scam",
     "parameters": {"summary": "string"}},
    {"name": "no_action", "description": "Do nothing; the message is safe", "parameters": {}},
]

_FG_CALL = re.compile(r"<start_function_call>\s*call:(\w+)\s*\{(.*?)\}\s*<end_function_call>", re.S)
_FG_ARG = re.compile(r"(\w+)\s*:\s*(?:<escape>(.*?)<escape>|([^,}]+))", re.S)


def _fg_declarations(tools: list[dict]) -> str:
    out = []
    for t in tools:
        params = ",".join(f"{k}:{{type:<escape>{v}<escape>}}" for k, v in t["parameters"].items())
        out.append(f"<start_function_declaration>declaration:{t['name']}"
                   f"{{description:<escape>{t['description']}<escape>,"
                   f"parameters:{{properties:{{{params}}}}}}}<end_function_declaration>")
    return "".join(out)


class FunctionGemmaActor:
    kind = "function_call"
    stop = ["<start_function_response>", "<end_of_turn>"]

    def __init__(self, tools: list[dict] | None = None):
        self.tools = tools or DEFAULT_TOOLS

    def format(self, step: Step, ctx: Context) -> list[Message]:
        verdict = step.payload.get("verdict", "unknown")
        return [
            {"role": "developer", "content": FG_PREAMBLE + _fg_declarations(self.tools)},
            {"role": "user", "content":
                f"This message was judged {verdict}. Take the right protective action.\n"
                f"Message: {ctx.user_text}"},
        ]

    def parse(self, raw: str) -> dict[str, Any]:
        calls = []
        for name, argstr in _FG_CALL.findall(raw):
            args = {k: (a or b).strip() for k, a, b in _FG_ARG.findall(argstr)}
            calls.append({"name": name, "arguments": args})
        if not calls:  # some servers return OpenAI-style JSON tool calls instead
            obj = extract_json(raw)
            if obj and "name" in obj:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        return {"calls": calls}


# --------------------------------------------------------------------------- #
# Explainer — Gemma 3 1B. Gemma has no system role; instructions go in user turn.
# --------------------------------------------------------------------------- #
class GemmaExplainer:
    kind = "explain"
    stop = ["<end_of_turn>"]

    def format(self, step: Step, ctx: Context) -> list[Message]:
        verdict = step.payload.get("verdict", "unknown")
        return [{"role": "user", "content":
                 "In two short, plain sentences for a non-technical person, explain why "
                 f"this message is {'likely a scam' if verdict == 'scam' else 'probably safe'}.\n"
                 f"Message: {ctx.user_text}\nFindings: {ctx.summary()}"}]

    def parse(self, raw: str) -> dict[str, Any]:
        return {"text": strip_think(raw)}


# --------------------------------------------------------------------------- #
# Generalist — any big OpenAI-compatible model, used for escalation.
# --------------------------------------------------------------------------- #
class GeneralistJudge:
    kind = "generalist"
    stop = None

    def format(self, step: Step, ctx: Context) -> list[Message]:
        return [
            {"role": "system", "content": "You are an expert fraud investigator."},
            {"role": "user", "content":
                f"Message:\n{ctx.user_text}\n\nOther analysts said:\n{ctx.summary() or 'none'}\n\n"
                'Reply ONLY with JSON: {"label": "scam" or "benign", "confidence": number 0-1, '
                '"reason": short string}'},
        ]

    def parse(self, raw: str) -> dict[str, Any]:
        obj = extract_json(raw) or {}
        label = str(obj.get("label", "")).lower()
        if label not in LABELS:
            label = _require_label(raw)
        return {"label": label, "confidence": clamp01(obj.get("confidence")),
                "reason": str(obj.get("reason", ""))[:300]}


# --------------------------------------------------------------------------- #
# TF-IDF + logistic regression: a classic non-LLM first stage (see backends/tfidf.py).
# It takes the raw message text, not a prompt.
# --------------------------------------------------------------------------- #
class TfidfClassifier:
    kind = "classifier"
    stop = None

    def format(self, step: Step, ctx: Context) -> list[Message]:
        return [{"role": "user", "content": ctx.user_text}]

    def parse(self, raw: str) -> dict[str, Any]:
        obj = extract_json(raw) or {}
        label = str(obj.get("label", "")).lower()
        if label not in LABELS:
            raise ValueError(f"unexpected tfidf output: {raw[:80]!r}")
        return {"label": label, "confidence": clamp01(obj.get("confidence"))}


class PlainAnswer:
    """Any chat model asked the request as it is; the reply is the answer (used by `slmesh auto` for tasks that are not verdicts)."""
    kind = "generalist"
    stop = None

    def __init__(self, skill: str | None = None, lookup=None):
        self.skill, self.lookup = skill, lookup  # lookup: an object with hint(text) -> str | None (slmesh.lookup.NvdLookup)

    def format(self, step: Step, ctx: Context) -> list[Message]:
        system = [{"role": "system", "content": self.skill}] if self.skill else []
        hint = self.lookup.hint(ctx.user_text) if self.lookup else None
        if hint:
            system.append({"role": "system", "content": hint})
        return [*system, {"role": "user", "content": ctx.user_text}]

    def parse(self, raw: str) -> dict[str, Any]:
        text = strip_think(raw)
        if not text:
            raise ValueError("empty answer")
        return {"label": text, "answer": text, "confidence": 0.0}


class ShortlistChoice:
    """COOPERATE: the request is rewritten with the shortlist's candidate labels (slmesh.shortlist); the answer is the label the model names."""
    kind = "generalist"
    stop = None

    def __init__(self, shortlist):
        self.shortlist = shortlist

    def format(self, step: Step, ctx: Context) -> list[Message]:
        return [{"role": "user", "content": self.shortlist.prompt(ctx.user_text)}]

    def parse(self, raw: str) -> dict[str, Any]:
        label = self.shortlist.pick(strip_think(raw))
        if label is None:
            raise ValueError(f"no known label in output: {raw[-80:]!r}")
        return {"label": label, "answer": label, "confidence": 0.0}


class AnyLabel:
    """A node that replies {"label", "confidence"} with any label (the tfidf-multi backend)."""
    kind = "classifier"
    stop = None

    def format(self, step: Step, ctx: Context) -> list[Message]:
        return [{"role": "user", "content": ctx.user_text}]

    def parse(self, raw: str) -> dict[str, Any]:
        obj = extract_json(raw) or {}
        label = str(obj.get("label", ""))
        if not label:
            raise ValueError(f"no label in output: {raw[:80]!r}")
        return {"label": label, "answer": label, "confidence": clamp01(obj.get("confidence"))}


ADAPTERS = {
    "label": AnyLabel,
    "shortlist": ShortlistChoice,
    "answer": PlainAnswer,
    "classifier": QwenClassifier,
    "tfidf_lr": TfidfClassifier,
    "security": FoundationSecAnalyzer,
    "security_mcq": SecurityChoice,
    "security_cwe": SecurityWeakness,
    "security_cvss": SecuritySeverity,
    "function_call": FunctionGemmaActor,
    "explain": GemmaExplainer,
    "generalist": GeneralistJudge,
}


def make_adapter(kind: str, **kwargs):
    if kind not in ADAPTERS:
        raise ValueError(f"unknown adapter '{kind}'. Known: {sorted(ADAPTERS)}")
    return ADAPTERS[kind](**kwargs)


def tool_json(tools: list[dict]) -> str:  # handy for docs/debugging
    return json.dumps(tools, indent=2)
