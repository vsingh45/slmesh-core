"""The mesh executor: plan → judge → act → explain, with a full trace."""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bus import Context
from .learn.rewards import implicit_reward
from .masking import mask
from .nodes.base import Node
from .planner.base import EXTRA_ROUTES, GATED_ROUTE, NODE_ROUTE, ROUTES, Planner
from .planner.cascade import CHAIN_ROUTE
from .planner.post import POST_ROUTE
from .types import Step, StepResult, Trace

JUDGE_CHAIN = ["classify", "security", "escalate"]  # weakest → strongest


@dataclass
class CascadeConfig:
    small_conf: float = 0.85   # accept classifier verdict at/above this confidence
    sec_conf: float = 0.75     # accept security verdict at/above this confidence
    esc_below: float = 0.8     # gated route: escalate only when security confidence is below this


@dataclass
class Mesh:
    nodes: dict[str, Node]
    planner: Planner
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    post: list[str] = field(default_factory=lambda: ["act", "explain"])
    log_path: Path | None = None
    labels: Any = None  # LabelStore: labelled feedback log, the input to fine-tuning (optional)
    online: Any = None  # OnlineTfidf: guarded online learner for a tfidf-lr node (optional)
    events: Any = None  # FeedbackLog: every feedback event and its reward, keyed by request id (optional)
    auto: Any = None    # AutoRetrainer: opt-in background retraining from labels (learn.tune.auto)
    autoloop: Any = None  # AutoLoop: continued learning of a mesh deployed by `slmesh auto`
    mask: bool = False  # replace personal details before any node, log or label file sees the request (slmesh/masking.py)
    lock: Any = field(default_factory=threading.RLock, repr=False)  # serialises requests and model swaps (re-entrant: feedback -> notify)

    # ------------------------------------------------------------------ #
    def run(self, text: str, request_id: str | None = None) -> tuple[Trace, Context]:
        if self.mask:
            text = mask(text)  # from here on only the masked text exists: nodes, trace, log, feedback labels
        ctx = Context(user_text=text)
        trace = Trace(request_id=request_id or uuid.uuid4().hex[:12], input=text)
        route = self.planner.choose(ctx)
        trace.route = route
        trace.propensity = ctx.meta.get("propensity")
        verdict = self._judge(route, ctx, trace)
        if verdict is not None:
            trace.verdict, trace.confidence = verdict.output["label"], verdict.output["confidence"]
        if verdict is not None and "answer" in verdict.output:  # an answer mode: no scam verdict to act on or explain
            trace.answer = verdict.output["answer"]
        else:
            self._post(ctx, trace)
        trace.shape = self._shape(route, trace)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(trace.to_dict()) + "\n")
        return trace, ctx

    def feedback(self, ctx: Context, trace: Trace, reward: float | None = None,
                 label: str | None = None, event: str | None = None) -> None:
        """Report a reward (explicit or implicit), an implicit event (accepted, dismissed, undone, reported) and/or the
        true label for a finished request. An event becomes its reward (minus the cost term) unless a reward is given.
        The reward trains the planner; a label also trains the tfidf-lr node, if one is learning. Everything is
        also appended to the feedback log when learn.events is set."""
        if event is not None:
            ev_reward = implicit_reward(trace, event)  # ValueError on an unknown event, before anything is recorded
            reward = ev_reward if reward is None else reward
        if self.events is not None:
            self.events.add(trace.request_id, event=event, reward=reward, label=label)
        if reward is not None:
            self.planner.update(ctx, trace.route, reward)
        if label is not None and self.labels is not None:
            self.labels.add(ctx.user_text, label)
            if self.auto is not None:
                self.auto.notify()
        if label is not None and self.online is not None:
            self.online.feedback(ctx.user_text, label)

    # ------------------------------------------------------------------ #
    def _call(self, node_name: str, ctx: Context, trace: Trace, **payload) -> StepResult | None:
        node = self.nodes.get(node_name)
        if node is None:
            return None
        res = node.run(Step(node=node_name, task=node.adapter.kind, payload=payload), ctx)
        trace.steps.append(res)
        ctx.put(res)
        return res if res.ok else None

    def _shape(self, route: str, trace: Trace) -> str:
        """How the request was served: route (one node picked), cascade (escalate when unsure) or cooperate (a shortlist, then a model)."""
        if any(getattr(self.nodes[s.node].adapter, "shortlist", None) is not None for s in trace.steps if s.node in self.nodes):
            return "cooperate"
        return "cascade" if route.startswith(CHAIN_ROUTE) or route in ("cascade", "small>sec", GATED_ROUTE, POST_ROUTE) else "route"

    def _first_ok(self, chain: list[str], ctx: Context, trace: Trace) -> StepResult | None:
        """Run nodes in order until one succeeds (failure fallback)."""
        for n in chain:
            r = self._call(n, ctx, trace)
            if r is not None and r.ok:
                return r
        return None

    def _judge_post(self, ctx: Context, trace: Trace) -> StepResult | None:
        """Classifier always runs; the planner then picks stop / security / escalate."""
        r = self._call("classify", ctx, trace)
        avail = ["stop"] if r else []  # no classifier verdict → nothing to stop on
        avail += [a for a, n in (("security", "security"), ("escalate", "escalate")) if n in self.nodes]
        if not avail:
            return None
        action = self.planner.decide(ctx, avail)
        if action == "stop":
            return r
        s = self._first_ok(["security"] if action == "security" else ["escalate", "security"], ctx, trace)
        return s if s is not None else r

    def _judge_gated(self, ctx: Context, trace: Trace) -> StepResult | None:
        """First stage -> security. Escalate only if security confidence < cascade.esc_below, and
        let the escalation model flip security's verdict only when its own confidence is higher.
        Unlike the plain cascade, a weak escalation model cannot override a confident verdict."""
        r = self._call("classify", ctx, trace)
        s = self._call("security", ctx, trace)
        if s is None:  # security failed: next-strongest node, then whatever the first stage said
            e = self._call("escalate", ctx, trace)
            return e if e is not None else r
        if s.output["confidence"] >= self.cascade.esc_below or "escalate" not in self.nodes:
            return s
        e = self._call("escalate", ctx, trace)
        if (e is not None and e.output["label"] != s.output["label"]
                and e.output["confidence"] > s.output["confidence"]):
            return e
        return s

    def _judge_node(self, name: str, ctx: Context, trace: Trace) -> StepResult | None:
        """A router that names one node. A first-pass result the planner already computed is reused, not recomputed; if the named
        node fails, the planner's fallback node (ctx.meta["fallback_node"]) and then the first-pass result are used."""
        if name not in self.nodes:
            raise ValueError(f"unknown node route {name}")
        first = ctx.meta.get("first")
        if first is not None:
            trace.steps.append(first)
            ctx.put(first)
            if first.node == name and first.ok:
                return first
        r = self._call(name, ctx, trace)
        if r is None and ctx.meta.get("fallback_node") not in (None, name):
            r = self._call(ctx.meta["fallback_node"], ctx, trace)
        return r if r is not None else (first if first is not None and first.ok else None)

    def _judge_chain(self, names: list[str], ctx: Context, trace: Trace) -> StepResult | None:
        unknown = [n for n in names if n not in self.nodes]
        if unknown:
            raise ValueError(f"cascade names unknown nodes {unknown}")
        best = None
        for i, name in enumerate(names):
            r = self._call(name, ctx, trace)
            if r is None:  # failed: try the next; if all later ones fail, the earlier answer stands
                continue
            best = r
            if i == len(names) - 1 or r.output.get("confidence", 0.0) >= ctx.meta["threshold"]:
                break
        return best

    def _judge(self, route: str, ctx: Context, trace: Trace) -> StepResult | None:
        if route.startswith(CHAIN_ROUTE):
            return self._judge_chain(route[len(CHAIN_ROUTE):].split(">"), ctx, trace)
        if route == POST_ROUTE:
            return self._judge_post(ctx, trace)
        if route == GATED_ROUTE:
            return self._judge_gated(ctx, trace)
        if route.startswith(NODE_ROUTE):
            return self._judge_node(route[len(NODE_ROUTE):], ctx, trace)
        if route not in ROUTES and route not in EXTRA_ROUTES:
            raise ValueError(f"unknown route {route}")
        if route == "small":
            return self._first_ok(JUDGE_CHAIN, ctx, trace)
        if route == "sec":
            return self._first_ok(JUDGE_CHAIN[1:], ctx, trace)
        if route == "big":
            return self._first_ok(["escalate", "security"], ctx, trace)
        if route == "small>sec":
            self._call("classify", ctx, trace)
            return self._first_ok(JUDGE_CHAIN[1:], ctx, trace)
        # cascade
        r = self._call("classify", ctx, trace)
        if r and r.ok and r.output["confidence"] >= self.cascade.small_conf:
            return r
        s = self._call("security", ctx, trace)
        if s and s.ok and s.output["confidence"] >= self.cascade.sec_conf:
            return s
        e = self._call("escalate", ctx, trace)
        return e if e and e.ok else (s if s and s.ok else r)

    def _post(self, ctx: Context, trace: Trace) -> None:
        if trace.verdict is None:
            trace.answer = "Could not analyze this message right now."
            return
        if "act" in self.post and trace.verdict == "scam" and "act" in self.nodes:
            for _ in range(2):  # tiny function-callers sometimes emit malformed calls: retry once
                a = self._call("act", ctx, trace, verdict=trace.verdict)
                if a and a.ok and a.output.get("calls"):
                    trace.actions = a.output["calls"]
                    break
            if not trace.actions:  # never leave a scam verdict without a protective action
                trace.actions = [{"name": "warn_user", "arguments": {}, "source": "fallback"}]
        if "explain" in self.post and "explain" in self.nodes:
            e = self._call("explain", ctx, trace, verdict=trace.verdict)
            if e and e.ok:
                trace.answer = e.output.get("text", "")
        if not trace.answer:
            trace.answer = ("Likely a scam — don't click or reply." if trace.verdict == "scam"
                            else "No scam signs found.")
