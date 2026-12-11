"""Routers that name one node, and the planner `slmesh auto` serves.

Order of decision (AutoPlanner):
  1. keep: if the first-pass node (a tfidf-lr node, about 1 ms) is at least `keep_conf` sure, its answer stands and nothing else is
     called. `keep_conf` is picked on dev as the lowest confidence at which that node was right on at least 99% of the items it kept;
     if there is no such level, nothing is kept.
  2. the live router: learned (a small LLM), skill-table bandit, or the fallback (TF-IDF topic model + confidence threshold).
A learned router's reply must be exactly one node name; anything else goes to the fallback.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..backends.base import Backend, BackendError
from ..backends.tfidf import TfidfLRBackend
from ..bus import Context
from ..nodes.base import strip_think
from ..planner.base import NODE_ROUTE
from ..types import Step

T_GRID = [round(0.01 * i, 2) for i in range(1, 100)]
KEEP_TARGET = 0.99


def describe_nodes(mesh, names: Sequence[str]) -> str:
    return "\n".join(f"- {n}: {', '.join(mesh.nodes[n].card.capabilities) or 'general'}; cost {mesh.nodes[n].card.cost_units:g}" for n in names)


def system_prompt(nodes_text: str) -> str:
    return ("You route a request to one model. Pick the cheapest model likely to answer it correctly.\nModels:\n" + nodes_text +
            "\nReply with exactly one model name and nothing else.")


def user_prompt(text: str, first_conf: float | None) -> str:
    conf = "none" if first_conf is None else f"{first_conf:.2f}"
    if len(text) > 2000:  # keep the start and the end: long prompts often carry the actual item last
        text = text[:1500] + " ... " + text[-500:]
    return f"First-pass confidence: {conf}\nRequest:\n{text} /no_think"


def router_messages(system: str, text: str, first_conf: float | None) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user_prompt(text, first_conf)}]


def parse_node(reply: str | None, names: Sequence[str]) -> str | None:
    """Strict: after removing a thinking block and surrounding quotes or a final period, the reply must be one node name."""
    t = strip_think(reply or "").strip().strip("\"'`*. \n")
    return t if t in names else None


class FallbackRouter:
    """TF-IDF topic model + thresholds. p(topic) >= topic_t -> that specialist; otherwise the first-pass node if it is at least
    conf_t sure; otherwise `default`."""
    kind = "fallback"

    def __init__(self, topics: Mapping[str, str | Path], thresholds: Mapping[str, float], default: str, first: str | None = None,
                 conf_t: float | None = None):
        self.paths = {n: str(p) for n, p in topics.items()}           # specialist node -> tfidf-lr topic model
        self.models = {n: TfidfLRBackend(p) for n, p in self.paths.items()}
        self.thresholds, self.default, self.first, self.conf_t = dict(thresholds), default, first, conf_t

    def topic_hit(self, text: str) -> str | None:
        hits = {n: m.prob_positive(text) for n, m in self.models.items()}
        over = {n: p for n, p in hits.items() if p >= self.thresholds[n]}
        return max(over, key=over.get) if over else None

    def pick(self, text: str, first_conf: float | None) -> str:
        hit = self.topic_hit(text)
        if hit:
            return hit
        if self.first and self.conf_t is not None and first_conf is not None and first_conf >= self.conf_t:
            return self.first
        return self.default

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "topics": self.paths, "thresholds": self.thresholds, "default": self.default,
                "first": self.first, "conf_t": self.conf_t}


class SkillTableRouter:
    """A bandit over a small table: reward mean per (bucket, node), bucket = (topic hit, first-pass confidence band). A node that the
    fallback router would not use for a bucket still gets tried when its recorded mean is higher. Updated by every feedback."""
    kind = "bandit"

    def __init__(self, fallback: FallbackRouter, names: Sequence[str], table: dict | None = None, specialists: Mapping[str, str] | None = None,
                 min_n: int = 5):
        self.fallback, self.names, self.min_n = fallback, list(names), min_n
        self.specialists = dict(specialists or {})
        self.table: dict[str, dict[str, list[float]]] = table or {}

    def bucket(self, text: str, first_conf: float | None) -> str:
        band = "none" if first_conf is None else "high" if first_conf >= 0.9 else "mid" if first_conf >= 0.7 else "low"
        return f"{self.fallback.topic_hit(text) or 'other'}|{band}"

    def allowed(self, bucket: str) -> list[str]:
        """A specialist is only a choice for requests the topic model gave to it."""
        hit = bucket.split("|")[0]
        return [n for n in self.names if n not in self.specialists or n == hit]

    def pick(self, text: str, first_conf: float | None) -> str:
        b = self.bucket(text, first_conf)
        seen = {n: s for n, s in self.table.get(b, {}).items() if s[0] >= self.min_n and n in self.allowed(b)}
        if not seen:
            return self.fallback.pick(text, first_conf)
        return max(seen, key=lambda n: seen[n][1])

    def update(self, text: str, first_conf: float | None, node: str, reward: float) -> None:
        s = self.table.setdefault(self.bucket(text, first_conf), {}).setdefault(node, [0, 0.0])
        s[0] += 1
        s[1] += (reward - s[1]) / s[0]

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "table": self.table, "names": self.names, "specialists": self.specialists, "min_n": self.min_n}


class LearnedRouter:
    """A small LLM asked for one node name."""
    kind = "learned"

    def __init__(self, backend: Backend, model: str, system: str, names: Sequence[str], fallback: FallbackRouter, max_tokens: int = 24):
        self.backend, self.model, self.system, self.names, self.fallback = backend, model, system, list(names), fallback
        self.max_tokens, self.unparsed, self.calls = max_tokens, 0, 0

    def pick(self, text: str, first_conf: float | None) -> str:
        self.calls += 1
        try:
            reply = self.backend.chat(self.model, router_messages(self.system, text, first_conf), temperature=0.0,
                                      max_tokens=self.max_tokens).text
        except BackendError:
            reply = None
        node = parse_node(reply, self.names)
        if node is None:
            self.unparsed += 1
            return self.fallback.pick(text, first_conf)
        return node

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "model": self.model, "system": self.system, "names": self.names}


def keep_threshold(confs: Sequence[float | None], correct: Sequence[bool], target: float = KEEP_TARGET, min_kept: int = 20) -> float | None:
    """Lowest confidence level at which the kept items were right at least `target` of the time (None: keep nothing)."""
    for t in [x for x in T_GRID if x >= 0.5]:
        kept = [ok for c, ok in zip(confs, correct) if c is not None and c >= t]
        if len(kept) >= min_kept and sum(kept) / len(kept) >= target:
            return t
    return None


class SecondCheckRouter:
    """The topic models first. A request they give to a specialist goes there at once; every other one is shown to a small LLM,
    which may still name a specialist. A server error or any other reply keeps it on `default`."""
    kind = "second-check"

    def __init__(self, first: FallbackRouter, backend: Backend, model: str, about: Mapping[str, str], default_also: str = ""):
        self.first_router, self.backend, self.model = first, backend, model
        self.default, self.names = first.default, [*about, first.default]
        rest = f"anything else, including {default_also}" if default_also else "anything else"
        self.system = "\n".join(["You sort messages for a help desk. Reply with exactly one word.",
                                 *(f"{n} = about {a.strip().rstrip('.')}." for n, a in about.items()),
                                 f"{self.default} = {rest.rstrip('.')}."])

    def pick(self, text: str, first_conf: float | None) -> str:
        hit = self.first_router.topic_hit(text)
        if hit:
            return hit
        if len(text) > 2000:
            text = text[:1500] + " ... " + text[-500:]
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": f"Message: {text}\nOne word:"}]
        try:
            reply = self.backend.chat(self.model, messages, temperature=0.0, max_tokens=5).text
        except BackendError:
            return self.default
        return parse_node(reply.lower(), self.names) or self.default


def first_pass(mesh, name: str | None, text: str):
    if name is None:
        return None
    node = mesh.nodes[name]
    res = node.run(Step(node=name, task=node.adapter.kind, payload={}), Context(user_text=text))
    return res if res.ok else None


def decide(router, text: str, first_node: str | None, first_conf: float | None, keep_conf: float | None) -> str:
    if first_node and keep_conf is not None and first_conf is not None and first_conf >= keep_conf:
        return first_node
    return router.pick(text, first_conf)


def timed(router, items: Sequence[Mapping[str, Any]], first_node: str | None, keep_conf: float | None) -> tuple[list[str], list[float]]:
    """Choices and decision times (ms) on items that carry "text" and "first_conf"."""
    choices, ms = [], []
    for it in items:
        t0 = time.perf_counter()
        choices.append(decide(router, it["text"], first_node, it.get("first_conf"), keep_conf))
        ms.append((time.perf_counter() - t0) * 1000)
    return choices, ms


class AutoPlanner:
    """The planner a deployed mesh uses. `bandit` (None in routing mode) learns from every reward, whichever router is live."""
    name = "auto"

    def __init__(self, mesh, live, bandit: SkillTableRouter | None, fallback_node: str, first_node: str | None = None,
                 keep_conf: float | None = None):
        self.mesh, self.live, self.bandit = mesh, live, bandit
        self.fallback_node, self.first_node, self.keep_conf = fallback_node, first_node, keep_conf
        self.on_update = None

    def choose(self, ctx: Context) -> str:
        first = first_pass(self.mesh, self.first_node, ctx.user_text)
        conf = None
        if first is not None:
            ctx.meta["first"] = first
            conf = first.output.get("confidence")
        ctx.meta["first_conf"] = conf
        ctx.meta["fallback_node"] = self.fallback_node
        return NODE_ROUTE + decide(self.live, ctx.user_text, self.first_node, conf, self.keep_conf)

    def update(self, ctx: Context, route: str, reward: float) -> None:
        if self.bandit is not None and route.startswith(NODE_ROUTE):
            self.bandit.update(ctx.user_text, ctx.meta.get("first_conf"), route[len(NODE_ROUTE):], reward)
            if self.on_update:
                self.on_update()
