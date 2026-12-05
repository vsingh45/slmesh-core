"""Real backends over HTTP, stdlib only (no extra dependencies).

- OllamaBackend: Ollama's native /api/chat.
- OpenAICompatBackend: any OpenAI-compatible server — llama.cpp `llama-server`,
  vLLM, LM Studio, a cloud model for escalation, or the Agent Lightning proxy.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from ..types import Message
from .base import BackendError, Completion


def _post(url: str, body: dict, headers: dict[str, str] | None = None, timeout: float = 120) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode(errors="replace")[:300]  # the server's own reason
        except OSError:
            detail = ""
        raise BackendError(f"POST {url} failed: {e} {detail}".rstrip()) from e
    except urllib.error.URLError as e:
        raise BackendError(f"POST {url} failed: {e}") from e


class OllamaBackend:
    def __init__(self, base_url: str = "http://localhost:11434", think: bool | None = None,
                 num_ctx: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx  # cap the context window; Ollama may otherwise allocate 32k and exhaust RAM
        self.think = think  # False stops thinking models (Qwen3) burning max_tokens on hidden reasoning

    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None, logprobs: int | None = None) -> Completion:
        t0 = time.perf_counter()
        options = {"temperature": temperature, "num_predict": max_tokens}
        if stop:
            options["stop"] = stop
        if seed is not None:
            options["seed"] = seed
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        body = {"model": model, "messages": messages, "stream": False, "options": options}
        if self.think is not None:
            body["think"] = self.think
        if logprobs:
            body["logprobs"], body["top_logprobs"] = True, int(logprobs)
        try:
            out = _post(f"{self.base_url}/api/chat", body)
        except BackendError as e:
            if "token repeat limit reached" not in str(e):
                raise
            # the model looped and Ollama cut it off: that is an empty reply from the model, not a server that is down
            return Completion(text="", latency_ms=(time.perf_counter() - t0) * 1000)
        return Completion(text=out.get("message", {}).get("content", ""),
                          latency_ms=(time.perf_counter() - t0) * 1000, logprobs=out.get("logprobs"))


class OpenAICompatBackend:
    def __init__(self, base_url: str = "http://localhost:8080/v1", api_key: str | None = None,
                 api_key_env: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or (os.environ.get(api_key_env) if api_key_env else None)

    def chat(self, model: str, messages: list[Message], *, temperature: float = 0.0,
             max_tokens: int = 256, stop: list[str] | None = None,
             seed: int | None = None, logprobs: int | None = None) -> Completion:
        t0 = time.perf_counter()
        body = {"model": model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens}
        if logprobs:
            body["logprobs"], body["top_logprobs"] = True, int(logprobs)
        if stop:
            body["stop"] = stop
        if seed is not None:
            body["seed"] = seed
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        out = _post(f"{self.base_url}/chat/completions", body, headers)
        try:
            text = out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise BackendError(f"unexpected response: {str(out)[:200]}") from e
        lp = ((out["choices"][0].get("logprobs") or {}).get("content")) if logprobs else None
        return Completion(text=text, latency_ms=(time.perf_counter() - t0) * 1000, logprobs=lp)
