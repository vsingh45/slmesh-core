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

LABELS = ("scam", "benign")


def _label_from_text(text: str) -> str | None:
    t = text.lower()
    if re.search(r"\b(scam|phish|malicious|fraud)", t):
        return "scam"
    if re.search(r"\b(benign|safe|legit)", t):
        return "benign"
    return None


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
            label = _label_from_text(raw) or "benign"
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
            label = _label_from_text(raw) or "benign"
        inds = obj.get("indicators") or []
        if not isinstance(inds, list):
            inds = [str(inds)]
        return {"label": label, "confidence": clamp01(obj.get("confidence")),
                "indicators": [str(i) for i in inds][:5]}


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
            label = _label_from_text(raw) or "benign"
        return {"label": label, "confidence": clamp01(obj.get("confidence")),
                "reason": str(obj.get("reason", ""))[:300]}


ADAPTERS = {
    "classifier": QwenClassifier,
    "security": FoundationSecAnalyzer,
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
