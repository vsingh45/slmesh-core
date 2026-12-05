"""The router as an Agent Lightning 1.0 agent: one rollout = one message, the policy LLM picks a route, the reward is posted once.

Agent Lightning's local runner imports `RouterAgent` (agentlightning.local.agent_class) and starts one process per rollout with these environment
variables: those named in ENV_MAPS, filled from the task row, plus AGL_OPENAI_BASE_URL (the proxy URL for THIS rollout, so the trainer sees every
request and response), AGL_EVENT_URL and AGL_KEY (where and how the reward is posted). The agent asks the model for one word, turns it into a route,
looks the reward up, and posts it with {"event_type": "reward", "data": {"value": r}} and a Bearer key, as Agent Lightning's calc_x example does.
`run()` returns nothing: the example documents that returning a reward as well as posting one risks the trainer counting it twice.

Reward modes (REWARD_MODE; default table when ROUTE_REWARDS is set, else ips):
  table: the task carries the reward of every route (full information, JSON in ROUTE_REWARDS), so any route the policy picks has a real reward.
  ips:   the task carries one logged route, its reward and the probability it was chosen; matching routes get reward / propensity, others 0.
         Agent Lightning's trainer fills a missing reward with 0.0, so an unknown reward must never be left unposted; there is no "matched" mode.
An unparsable reply gets INVALID_REWARD (default -1.0), posted like any other. If the model call itself fails, the error propagates and the rollout
fails; no reward is invented for an infrastructure error.
Status: Smoke-tested 2026-11-26 on a Mac (agentlightning 1.0.3, Python 3.14, `scripts/agl_smoke.py`): a real agl-server, agl-controller and proxy, a stub model, and this agent as a subprocess; the reward arrived and matched the task table. On a Kaggle T4 (2026-11-29) verl training steps ran on toy tasks; with thinking off the rewards were real and the gradient non-zero in two of three steps, with no measured improvement (docs/agent-lightning.md).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.request
from typing import Callable, Mapping

ROUTES = ("small", "big")
# environment variable -> "input.<field>" of the rollout input, which is the whole (flat) task row; used for agentlightning.local.env_map.
# One map per reward mode: the controller refuses to start the agent if ANY mapped field is missing from the row.
ENV_MAPS = {"table": {"TEXT": "input.text", "ROUTE_REWARDS": "input.route_rewards"},
            # slmesh auto: the router answers with a node name; its system prompt and the node names travel with each task
            "nodes": {"TEXT": "input.text", "ROUTE_REWARDS": "input.route_rewards", "ROUTER_SYSTEM": "input.router_system",
                      "ROUTES": "input.routes"},
            "ips": {"TEXT": "input.text", "LOGGED_ROUTE": "input.logged_route", "LOGGED_REWARD": "input.logged_reward",
                    "PROPENSITY": "input.propensity"}}
PROMPT = ("You decide how a bank's customer message is handled. 'small' sends it to a fast, cheap model. 'big' sends it to a slower, "
          "stronger, more expensive model. Choose 'big' only when the cheap model is likely to get it wrong. "
          "Reply with exactly one word: small or big.")


def build_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": f"Message: {text}"}]


def parse_route(reply: str | None, routes: tuple[str, ...] = ROUTES) -> str | None:
    """The last route word in the reply, ignoring a thinking block. None if there is none (including a reply cut off inside its thinking)."""
    if not reply:
        return None
    text = re.sub(r"<think>.*?</think>", " ", reply, flags=re.S | re.I)
    text = re.sub(r"<think>.*", " ", text, flags=re.S | re.I)                  # a thinking block that never closed
    found = re.findall(r"\b(" + "|".join(map(re.escape, routes)) + r")\b", text.lower())
    return found[-1] if found else None


def parse_node(reply: str | None, routes: tuple[str, ...]) -> str | None:
    t = re.sub(r"<think>.*?</think>", " ", reply or "", flags=re.S | re.I).strip().strip("\"'`*. \n")
    return t if t in routes else None


def reward_for(route: str | None, *, mode: str, route_rewards: Mapping[str, float] | None = None, logged_route: str | None = None,
               logged_reward: float | None = None, propensity: float | None = None, invalid: float = -1.0) -> float:
    if route is None:
        return float(invalid)
    if mode == "table":
        if not route_rewards or route not in route_rewards:
            raise ValueError(f"the task has no reward for route {route!r}")
        return float(route_rewards[route])
    if mode == "ips":
        if route != logged_route:
            return 0.0
        if not propensity or propensity <= 0 or logged_reward is None:
            raise ValueError("ips mode needs the logged reward and a positive propensity")
        return float(logged_reward) / float(propensity)
    raise ValueError(f"unknown REWARD_MODE {mode!r}; use 'table' or 'ips'")


def _post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:     # an HTTP error status raises
        raw = r.read()
    return json.loads(raw) if raw else {}


def post_reward(event_url: str, key: str, value: float, post: Callable = _post_json) -> None:
    post(event_url, {"event_type": "reward", "data": {"value": float(value)}}, {"Authorization": f"Bearer {key}"}, 10.0)


def chat(base_url: str, key: str, messages: list[dict], max_tokens: int = 256, post: Callable = _post_json, thinking: bool = False) -> str:
    body = {"model": "auto", "messages": messages, "max_tokens": max_tokens}
    if not thinking:  # the router wants one word; a thinking model (Qwen3) otherwise reasons first and can run out of tokens before naming a route
        body["chat_template_kwargs"] = {"enable_thinking": False}  # vLLM's field; templates without the switch ignore it
    out = post(f"{base_url.rstrip('/')}/chat/completions", body, {"Authorization": f"Bearer {key}"}, 300.0)
    m = out["choices"][0]["message"]
    return m.get("content") or ""


def read_task(env: Mapping[str, str]) -> dict:
    mode = env.get("REWARD_MODE") or ("table" if env.get("ROUTE_REWARDS") else "ips")
    mode = "table" if mode == "nodes" else mode
    num = lambda k: float(env[k]) if env.get(k) not in (None, "") else None  # noqa: E731
    return {"text": env["TEXT"], "mode": mode, "route_rewards": json.loads(env["ROUTE_REWARDS"]) if env.get("ROUTE_REWARDS") else None,
            "logged_route": env.get("LOGGED_ROUTE"), "logged_reward": num("LOGGED_REWARD"), "propensity": num("PROPENSITY"),
            "invalid": float(env.get("INVALID_REWARD", "-1.0")), "routes": tuple((env.get("ROUTES") or "small,big").split(",")),
            "max_tokens": int(env.get("MAX_TOKENS", "256")), "thinking": env.get("ENABLE_THINKING") == "1"}


class RouterAgent:
    def __init__(self, environ: Mapping[str, str] | None = None, chat_fn: Callable = chat, post_fn: Callable = post_reward):
        self.env, self.chat_fn, self.post_fn, self.last = environ if environ is not None else os.environ, chat_fn, post_fn, None

    def _run(self) -> None:
        t, e = read_task(self.env), self.env
        system = e.get("ROUTER_SYSTEM")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": t["text"]}] if system else build_messages(t["text"])
        reply = self.chat_fn(e["AGL_OPENAI_BASE_URL"], e["AGL_KEY"], messages, t["max_tokens"], thinking=t["thinking"])
        # a node router is served with strict parsing, so it is rewarded the same way
        route = parse_node(reply, t["routes"]) if system else parse_route(reply, t["routes"])
        r = reward_for(route, mode=t["mode"], route_rewards=t["route_rewards"], logged_route=t["logged_route"],
                       logged_reward=t["logged_reward"], propensity=t["propensity"], invalid=t["invalid"])
        self.post_fn(e["AGL_EVENT_URL"], e["AGL_KEY"], r)           # exactly once, after everything that can fail has succeeded
        self.last = {"route": route, "reward": r}

    async def run(self) -> None:
        await asyncio.to_thread(self._run)


if __name__ == "__main__":      # Kubernetes mode runs the agent as a plain script
    asyncio.run(RouterAgent().run())
