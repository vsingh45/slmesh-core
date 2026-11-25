"""engines start (guards) and engines verify (against a stub OpenAI-style server whose behaviour is known). Proves our checks, not any real engine."""
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from slmesh import cli, engine_verify as V, engines
from slmesh.engines import Hardware


def hw(os="linux", arch="x86_64", apple=False, nvidia=False, amd=False):
    return Hardware(os, arch, apple, nvidia, amd)


MAC, LINUX_GPU, LINUX_CPU = hw("darwin", "arm64", apple=True), hw(nvidia=True), hw()


def test_launch_commands():
    assert engines.launch_command("vllm", "org/m") == ["vllm", "serve", "org/m", "--port", "8000"]
    assert engines.launch_command("sglang", "org/m", 31000, python="py") == ["py", "-m", "sglang.launch_server", "--model-path", "org/m", "--port", "31000"]
    assert engines.launch_command("mlx", "org/m", python="py")[:3] == ["py", "-m", "mlx_lm.server"]
    assert engines.launch_command("llama-cpp", "m.gguf") == ["llama-server", "-m", "m.gguf", "--port", "8080", "--jinja"]
    assert engines.launch_command("ollama", "") == ["ollama", "serve"]


def problems(name, model, h, **kw):
    kw.setdefault("hf_cached", lambda m: True)
    kw.setdefault("exists", lambda p: True)
    kw.setdefault("which", lambda b: f"/bin/{b}")
    return engines.start_problems(name, model, h, **kw)


def test_start_guards_refuse_unsuitable_hardware_unless_forced():
    assert problems("sglang", "org/m", LINUX_GPU) == []
    assert any("needs Linux with a GPU" in p for p in problems("sglang", "org/m", MAC))
    assert any("needs Linux with a GPU" in p for p in problems("vllm", "org/m", LINUX_CPU))
    assert problems("vllm", "org/m", MAC, force=True) == []
    assert any("Apple silicon" in p for p in problems("mlx", "org/m", LINUX_GPU))
    assert problems("mlx", "org/m", MAC) == []


def test_start_guards_stop_a_silent_download_and_a_missing_file_or_binary():
    miss = problems("sglang", "org/m", LINUX_GPU, hf_cached=lambda m: False)
    assert any("slmesh models pull hf:org/m" in p for p in miss)
    assert problems("sglang", "org/m", LINUX_GPU, hf_cached=lambda m: False, allow_download=True) == []
    assert any("GGUF" in p for p in problems("llama-cpp", "x.gguf", MAC, exists=lambda p: False))
    assert any("not installed" in p for p in problems("vllm", "org/m", LINUX_GPU, which=lambda b: None))
    assert any("unknown engine" in p for p in engines.start_problems("tensorrt", "m", MAC))


def test_cli_start_prints_the_command_runs_nothing_and_refuses_on_this_hardware(monkeypatch, capsys):
    monkeypatch.setattr(engines, "detect_hardware", lambda *a, **k: MAC)
    monkeypatch.setattr(engines, "start_problems", lambda *a, **k: [])
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: ran.append(a) or subprocess.CompletedProcess(a, 0))
    assert cli.main(["engines", "start", "mlx", "--model", "org/m", "--print"]) == 0 and ran == []
    assert "mlx_lm.server" in capsys.readouterr().out
    monkeypatch.undo()
    monkeypatch.setattr(engines, "detect_hardware", lambda *a, **k: MAC)
    assert cli.main(["engines", "start", "sglang", "--model", "org/m", "--print"]) == 1       # refused on a Mac
    assert "not starting" in capsys.readouterr().out
    assert cli.main(["engines", "start", "nonsense"]) == 2 and cli.main(["engines", "start", "vllm"]) == 2


def test_cli_start_runs_offline_unless_downloads_are_allowed(monkeypatch):
    monkeypatch.setattr(engines, "detect_hardware", lambda *a, **k: LINUX_GPU)
    monkeypatch.setattr(engines, "start_problems", lambda *a, **k: [])
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, env=None: seen.append(env) or subprocess.CompletedProcess(cmd, 0))
    assert cli.main(["engines", "start", "vllm", "--model", "org/m"]) == 0
    assert seen[-1]["HF_HUB_OFFLINE"] == "1"
    cli.main(["engines", "start", "vllm", "--model", "org/m", "--allow-download"])
    assert seen[-1] is None


class Stub(ThreadingHTTPServer):
    """An OpenAI-style server with switchable behaviour. `cache` makes a repeated long system prompt faster, like prefix reuse."""
    def __init__(self, logprobs=True, structured="ok", cache=False, delay=0.03, thinking=False):
        super().__init__(("127.0.0.1", 0), self.H)
        self.logprobs, self.structured, self.cache, self.delay, self.seen = logprobs, structured, cache, delay, set()
        self.thinking = thinking                      # reply with reasoning text and no content, like a thinking model out of tokens
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"data": [{"id": "stub-model"}]})

        def do_POST(self):
            s = self.server
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sysmsg = req["messages"][0]["content"]
            wait = s.delay
            if s.cache and len(sysmsg) > 1000:
                key = sysmsg[:200]
                wait = 0.005 if key in s.seen else s.delay * 4
                s.seen.add(key)
            time.sleep(wait)
            content = "yes"
            if "response_format" in req:
                if s.structured == "reject":
                    return self._send(400, {"error": "response_format not supported"})
                content = json.dumps({"label": "scam"}) if s.structured == "ok" else "not json"
            choice = {"message": {"reasoning": "Okay, the user wants"} if s.thinking else {"content": content}}
            if req.get("logprobs") and s.logprobs:
                choice["logprobs"] = {"content": [{"token": "yes", "logprob": -0.1, "top_logprobs": [{"token": "yes", "logprob": -0.1}, {"token": "no", "logprob": -2.5}]}]}
            self._send(200, {"choices": [choice]})


@pytest.fixture
def stub():
    servers = []

    def make(**kw):
        servers.append(Stub(**kw))
        return servers[-1]
    yield make
    for s in servers:
        s.shutdown()


def test_verify_passes_a_complete_server_and_detects_prefix_reuse_and_concurrency(stub):
    s = stub(cache=True)
    r = V.verify(s.url, "stub-model", n=6, concurrency=4)
    assert all(r[k]["ok"] for k in ("models", "chat", "logprobs", "structured", "prefix", "concurrency"))
    assert r["models"]["model_listed"] and r["prefix"]["ratio"] >= 1.3 and "reused" in r["prefix"]["detail"]
    assert r["concurrency"]["speedup"] >= 1.5
    text = V.render(r)
    assert "[ok  ] returns log-probabilities" in text and "suggests the shared prefix is reused" in text


def test_verify_does_not_claim_prefix_reuse_when_there_is_none(stub):
    r = V.verify(stub(cache=False).url, "stub-model", n=6, concurrency=2)
    assert r["prefix"]["ok"] and r["prefix"]["ratio"] < 1.3 and "no clear speed-up" in r["prefix"]["detail"]


def test_verify_reports_missing_logprobs_and_rejected_structured_output(stub):
    r = V.verify(stub(logprobs=False, structured="reject").url, "stub-model", n=3, concurrency=2)
    assert r["chat"]["ok"] and not r["logprobs"]["ok"] and r["logprobs"]["required"]
    assert not r["structured"]["ok"] and not r["structured"]["required"] and "HTTP 400" in r["structured"]["detail"]
    assert "[FAIL] returns log-probabilities" in V.render(r) and "[no  ] JSON-schema output (not required)" in V.render(r)
    assert not V.verify(stub(structured="ignore").url, "stub-model", n=2, concurrency=2)["structured"]["ok"]   # replies, but not valid JSON


def test_verify_notes_an_unlisted_model_and_survives_a_dead_server(stub):
    s = stub()
    assert "does not list" in V.render(V.verify(s.url, "another-name", n=2, concurrency=2))
    r = V.verify("http://127.0.0.1:9/v1", "m", n=2, concurrency=2)
    assert not any(r[k]["ok"] for k in ("models", "chat", "logprobs")) and "FAIL" in V.render(r)


def test_cli_verify_exit_codes_and_json(stub, tmp_path, capsys):
    out = tmp_path / "r.json"
    assert cli.main(["engines", "verify", "--url", stub().url, "--model", "stub-model", "-n", "3", "-c", "2", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["chat"]["ok"] is True
    assert cli.main(["engines", "verify", "--url", stub(logprobs=False).url, "--model", "stub-model", "-n", "2", "-c", "2"]) == 1
    assert cli.main(["engines", "verify", "--model", "x"]) == 2


def test_verify_accepts_a_thinking_model_that_answers_only_in_reasoning(stub):
    r = V.verify(stub(thinking=True).url, "stub-model", n=2, concurrency=2)
    assert r["chat"]["ok"] and "reasoning only" in r["chat"]["detail"]
    assert not r["structured"]["ok"] and "no content" in r["structured"]["detail"]       # explained, not a KeyError
    assert not V.verify(stub(thinking=True).url, "stub-model", n=2, concurrency=2)["structured"]["required"]
