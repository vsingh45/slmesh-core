"""Check a running OpenAI-compatible inference server against what the mesh needs, and time it. Read-only: it only sends requests.

  slmesh engines verify --url http://localhost:8000/v1 --model <name> [-n 12] [-c 4] [--json out.json]

Required (exit code 1 if one fails): the server lists its models, answers a chat request, and returns token log-probabilities in the OpenAI format
the mesh's `confidence: logprobs` reads (choices[0].logprobs.content[i].top_logprobs[j].{token, logprob}).
Probed and reported, not required: whether it honours a JSON-schema `response_format` (constrained output), whether a request that shares a long prompt
prefix with earlier ones is answered faster than one that does not (prefix reuse), and whether concurrent requests finish faster than sequential ones.
The timings are one short run with small prompts and are noisy; compare engines only on the same machine and model. They are a first look, not a benchmark.
"""
from __future__ import annotations

import json
import random
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

LONG_PREFIX = "You are a careful assistant that answers briefly and exactly as instructed. " * 40   # about 3,000 characters
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["scam", "benign"]}}, "required": ["label"]}


def http_post(url: str, body: dict, timeout: float = 120.0) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, (time.perf_counter() - t0) * 1000


def http_get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
        return json.loads(r.read())


def _err(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code}"
    return f"{type(e).__name__}: {str(e)[:140]}"


def verify(url: str, model: str, *, n: int = 12, concurrency: int = 4, post: Callable = http_post, get: Callable = http_get) -> dict:
    url = url.rstrip("/")
    chat = f"{url}/chat/completions"
    res: dict = {"meta": {"url": url, "model": model, "n": n, "concurrency": concurrency,
                          "note": "one short run with small prompts; noisy; compare engines on the same machine and model only"}}

    def msg(system: str, user: str, **kw) -> dict:
        return {"model": model, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **kw}

    def step(name: str, fn: Callable[[], dict], required: bool) -> None:
        try:
            res[name] = {"ok": True, "required": required, **fn()}
        except Exception as e:  # a failing server must never crash the check
            res[name] = {"ok": False, "required": required, "detail": _err(e)}

    def models() -> dict:
        ids = [m.get("id", "") for m in get(f"{url}/models").get("data", [])]
        return {"detail": f"{len(ids)} model(s): {', '.join(ids[:3])}", "model_listed": model in ids}

    def basic() -> dict:
        out, ms = post(chat, msg("Answer in one word.", "Say yes.", max_tokens=8))
        m = out["choices"][0]["message"]
        text = m.get("content")
        if isinstance(text, str) and text.strip():
            return {"detail": f"replied {text.strip()[:30]!r}", "latency_ms": round(ms)}
        thought = m.get("reasoning") or m.get("reasoning_content")     # a thinking model can spend 8 tokens inside its thinking block
        if isinstance(thought, str) and thought.strip():
            return {"detail": "answered (reasoning only: the model used its 8 tokens thinking)", "latency_ms": round(ms)}
        raise ValueError("the reply has neither content nor reasoning text")

    def logprobs() -> dict:
        out, _ = post(chat, msg("Answer in one word.", "Say yes.", max_tokens=4, logprobs=True, top_logprobs=3))
        first = out["choices"][0]["logprobs"]["content"][0]
        tops = first["top_logprobs"]
        if not tops or not all(isinstance(t.get("logprob"), (int, float)) and "token" in t for t in tops):
            raise ValueError("top_logprobs entries lack token or logprob")
        return {"detail": f"{len(tops)} alternatives per token in the OpenAI format"}

    def structured() -> dict:
        out, _ = post(chat, msg("Classify the message.", "Win a free prize now!!!", max_tokens=120,
                                response_format={"type": "json_schema", "json_schema": {"name": "verdict", "schema": SCHEMA}}))
        content = out["choices"][0]["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("no content in the reply (a thinking model may have used its tokens before answering)")
        label = json.loads(content).get("label")
        if label not in ("scam", "benign"):
            raise ValueError(f"reply is not valid under the schema: label={label!r}")
        return {"detail": "JSON-schema output honoured"}

    def timed(system_fn: Callable[[int], str]) -> float:
        lat = []
        for i in range(n + 1):
            _, ms = post(chat, msg(system_fn(i), f"Q{i}: reply with one word.", max_tokens=1))
            if i:                                    # the first request only warms the cache
                lat.append(ms)
        return statistics.median(lat)

    def prefix() -> dict:
        rng = random.Random(1)
        shared = timed(lambda i: LONG_PREFIX)
        unique = timed(lambda i: f"{rng.getrandbits(48):x} {i} " + LONG_PREFIX)    # differs from the first character on
        ratio = unique / shared if shared else 0.0
        verdict = "suggests the shared prefix is reused" if ratio >= 1.3 else "no clear speed-up from a shared prefix"
        return {"detail": f"shared-prefix median {shared:.0f} ms, unique-prefix median {unique:.0f} ms, ratio {ratio:.2f}: {verdict}",
                "shared_ms": round(shared), "unique_ms": round(unique), "ratio": round(ratio, 2)}

    def concurrent() -> dict:
        one = lambda i: post(chat, msg("Answer in one word.", f"Say yes {i}.", max_tokens=8))   # noqa: E731
        t0 = time.perf_counter()
        for i in range(n):
            one(i)
        seq = time.perf_counter() - t0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(one, range(n)))
        con = time.perf_counter() - t0
        return {"detail": f"{n} requests: {seq:.2f} s one at a time, {con:.2f} s with {concurrency} at once "
                          f"({n / seq:.1f} -> {n / con:.1f} requests/s, {seq / con:.1f}x)",
                "sequential_s": round(seq, 3), "concurrent_s": round(con, 3), "speedup": round(seq / con, 2)}

    step("models", models, True)
    step("chat", basic, True)
    step("logprobs", logprobs, True)
    step("structured", structured, False)
    step("prefix", prefix, False)
    step("concurrency", concurrent, False)
    return res


def render(res: dict) -> str:
    m = res["meta"]
    lines = [f"server {m['url']}  model {m['model']}  (n={m['n']}, concurrency={m['concurrency']})"]
    labels = {"models": "lists models", "chat": "answers a chat request", "logprobs": "returns log-probabilities",
              "structured": "JSON-schema output", "prefix": "shared-prefix timing", "concurrency": "concurrent requests"}
    for k, label in labels.items():
        r = res[k]
        mark = "ok  " if r["ok"] else ("FAIL" if r["required"] else "no  ")
        lines.append(f"  [{mark}] {label}{'' if r['required'] else ' (not required)'}: {r['detail']}")
    if res["models"]["ok"] and not res["models"].get("model_listed"):
        lines.append(f"  note: the server does not list {m['model']!r}; many servers ignore the model field, but check the name")
    lines.append("  " + m["note"])
    return "\n".join(lines)
