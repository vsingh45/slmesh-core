"""Simulated backend for testing pipelines and routers without GPUs.

IMPORTANT: results from this backend measure *router and pipeline behaviour
under assumed model skills*. They are NOT evidence about real model quality.
Use it to debug experiments, then re-run with real backends.

How it works: the backend is given an *oracle* (the labelled dataset). When a
message arrives, it finds which dataset item is being asked about, then answers
correctly with probability skill[difficulty or category]. It replies in the
model family's *native output format*, so adapters' parsers are exercised too.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..types import Message
from .base import BackendError, Completion


@dataclass
class SimProfile:
    kind: str                                    # adapter kind it imitates
    skill: dict[str, float] = field(default_factory=dict)  # by difficulty / category
    latency_ms: float = 100.0
    format_error_rate: float = 0.0               # chance of malformed output
    failure_rate: float = 0.0                    # chance the call fails outright
    conf_signal: float = 1.0                     # 1 = confidence separates right from wrong (assumed);
                                                 # 0 = confidence is uninformative (measured on real small models)

    def p_correct(self, item: dict[str, Any]) -> float:
        cat = item.get("category")
        if cat in self.skill:                   # category override (used for drift)
            return self.skill[cat]
        return self.skill.get(item.get("difficulty", "easy"), self.skill.get("easy", 0.9))


# Skills assumed before any real run (research/results/sim-v0). Kept so v0 can be reproduced.
ASSUMED_PROFILES: dict[str, SimProfile] = {
    "qwen3-0.6b": SimProfile("classifier", {"easy": 0.92, "hard": 0.62}, 80, 0.03),
    "foundation-sec-8b-instruct": SimProfile("security", {"easy": 0.96, "hard": 0.86}, 450, 0.02),
    "functiongemma-270m": SimProfile("function_call", {"easy": 0.95, "hard": 0.95}, 40, 0.04),
    "gemma-3-1b": SimProfile("explain", {"easy": 1.0, "hard": 1.0}, 200),
    "big-generalist": SimProfile("generalist", {"easy": 0.98, "hard": 0.94}, 1500),
}

# Defaults: classifier and security skills MEASURED on real models (research/results/real-e1/skills.md,
# 91-item synthetic set, temperature 0; hard-item CIs are wide). big-generalist is the measured local
# 7B escalation node; functiongemma and gemma are still ASSUMED. Limitation: errors here are symmetric, but the real security model
# false-alarms far more than it misses (scam recall 0.88, benign specificity 0.41).
DEFAULT_PROFILES: dict[str, SimProfile] = {
    **ASSUMED_PROFILES,
    "qwen3-0.6b": SimProfile("classifier", {"easy": 1.00, "hard": 0.46}, 80, 0.0, conf_signal=0.1),
    "foundation-sec-8b-instruct": SimProfile("security", {"easy": 1.00, "hard": 0.29}, 450, 0.0, conf_signal=0.0),
    # MEASURED for the local qwen2.5:7b-instruct escalation node (research/results/real-e1/skills.md):
    # easy 0.82, hard 0.44. It is NOT the accurate cloud model the old assumption described.
    "big-generalist": SimProfile("generalist", {"easy": 0.82, "hard": 0.44}, 1500, 0.0, conf_signal=0.1),
}


class SimulatedBackend:
    def __init__(self, oracle: list[dict[str, Any]], profiles: dict[str, SimProfile] | None = None,
                 seed: int = 0):
        self.oracle = {o["text"]: o for o in oracle}
        self.profiles = dict(DEFAULT_PROFILES if profiles is None else profiles)
        self.seed = seed
        self._calls: Counter[str] = Counter()

    # --- helpers ---------------------------------------------------------- #
    def _find_item(self, messages: list[Message]) -> dict[str, Any]:
        blob = "\n".join(m.get("content", "") for m in messages)
        for text, item in self.oracle.items():
            if text in blob:
                return item
        raise BackendError("simulated backend: message not in oracle")

    def _rng(self, model: str, item: dict[str, Any]) -> random.Random:
        key = f"{self.seed}|{model}|{item['id']}"
        self._calls[key] += 1
        return random.Random(f"{key}|{self._calls[key]}")

    # --- Backend API ------------------------------------------------------ #
    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None) -> Completion:
        prof = self.profiles.get(model)
        if prof is None:
            raise BackendError(f"no simulation profile for model '{model}'")
        item = self._find_item(messages)
        rng = self._rng(model, item)
        latency = max(1.0, rng.gauss(prof.latency_ms, prof.latency_ms * 0.15))
        if rng.random() < prof.failure_rate:
            raise BackendError("simulated backend failure")

        correct = rng.random() < prof.p_correct(item)
        truth = item["label"]
        label = truth if correct else ("benign" if truth == "scam" else "scam")
        # Correct answers tend to be more confident; overlap keeps thresholds meaningful.
        conf = (0.62 + 0.36 * rng.random() ** 0.6) if correct else (0.50 + 0.38 * rng.random())
        if prof.conf_signal < 1.0 and rng.random() >= prof.conf_signal:  # uninformative confidence
            conf = 0.62 + 0.36 * rng.random() ** 0.6
        malformed = rng.random() < prof.format_error_rate

        text = self._render(prof.kind, label, conf, item, messages, malformed)
        return Completion(text=text, latency_ms=latency)

    @staticmethod
    def _render(kind: str, label: str, conf: float, item: dict[str, Any],
                messages: list[Message], malformed: bool) -> str:
        c = round(conf, 2)
        if kind == "classifier":
            if malformed:
                return "<think>hmm</think> I think it might be fine?"
            return f'<think>\n\n</think>\n{{"label": "{label}", "confidence": {c}}}'
        if kind == "security":
            verdict = "malicious" if label == "scam" else "benign"
            inds = '["urgency", "credential request"]' if label == "scam" else "[]"
            if malformed:
                return f"Verdict: {verdict}."
            return f'```json\n{{"verdict": "{verdict}", "confidence": {c}, "indicators": {inds}}}\n```'
        if kind == "generalist":
            return f'{{"label": "{label}", "confidence": {c}, "reason": "simulated"}}'
        if kind == "function_call":
            asked_scam = any("judged scam" in m.get("content", "") for m in messages)
            if malformed:
                return "call block_sender sender unknown"
            if asked_scam:
                return ("<start_function_call>call:flag_link{url:<escape>link-in-message<escape>}"
                        "<end_function_call>")
            return "<start_function_call>call:no_action{}<end_function_call>"
        if kind == "explain":
            return ("This message shows common scam signs, like pressure to act fast."
                    if "likely a scam" in messages[-1]["content"]
                    else "This message looks like a normal message with no warning signs.")
        raise BackendError(f"unknown sim kind {kind}")
