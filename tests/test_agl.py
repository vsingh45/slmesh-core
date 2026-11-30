"""The Agent Lightning router integration, tested against a stub of its endpoints (proxy chat + event). It proves our code does what the
documentation and example say; it does not prove Agent Lightning accepts it, which needs a Linux NVIDIA machine."""
import ast
import asyncio
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from slmesh import engines
from slmesh.learn import agent_lightning as scaffold
from slmesh.learn import agl_data, agl_router as R
from slmesh.learn.replay import Rollout
from slmesh.learn.tune import TRAINERS
from slmesh.learn.trainers.agl_rl import AGENT_CLASS, AglRlTrainer

TABLE = {"small": -1.0075, "big": 0.94}


@pytest.mark.parametrize("reply,route", [("big", "big"), ("Small.", "small"), ("<think>maybe small</think> big", "big"),
                                         ("smaller bigger", None), ("<think>hmm small", None), ("", None), (None, None),
                                         ("I would say small, no, big", "big")])
def test_parse_route(reply, route):
    assert R.parse_route(reply) == route


def test_reward_modes_and_errors():
    assert R.reward_for("big", mode="table", route_rewards=TABLE) == 0.94
    assert R.reward_for(None, mode="table", route_rewards=TABLE, invalid=-2.0) == -2.0
    with pytest.raises(ValueError, match="no reward for route"):
        R.reward_for("mid", mode="table", route_rewards=TABLE)
    assert R.reward_for("small", mode="ips", logged_route="small", logged_reward=0.8, propensity=0.5) == pytest.approx(1.6)
    assert R.reward_for("big", mode="ips", logged_route="small", logged_reward=0.8, propensity=0.5) == 0.0      # explicit zero, not left unposted
    with pytest.raises(ValueError, match="propensity"):
        R.reward_for("small", mode="ips", logged_route="small", logged_reward=0.8, propensity=None)
    with pytest.raises(ValueError, match="unknown REWARD_MODE"):
        R.reward_for("small", mode="matched")


def _env_as_the_controller_builds_it(row, mode):
    """What agentlightning 1.0.3's local controller does: the rollout input is the whole task row; "input.a.b" walks into it, and ONE missing
    field fails the spawn (so no field may be skipped here)."""
    env = {}
    for name, path in R.ENV_MAPS[mode].items():
        head, *parts = path.split(".")
        assert head == "input"
        value = row
        for part in parts:
            assert part in value, f"local.env_map path not found: {path}"
            value = value[part]
        env[name] = value if isinstance(value, str) else json.dumps(value)
    return env


def test_task_env_names_match_what_the_agent_reads():
    row = agl_data.table_tasks([{"text": "stolen card", "label": "scam", "routes": {
        "small": {"verdict": "benign", "cost": 1.0}, "big": {"verdict": "scam", "cost": 8.0}}}])[0]
    env = _env_as_the_controller_builds_it(row, "table")
    t = R.read_task(env)
    assert t["text"] == "stolen card" and t["mode"] == "table" and t["route_rewards"]["big"] == pytest.approx(0.94)
    ips = agl_data.replay_tasks([Rollout("1", "hello", "small", 0.8, 1.0, 0.5)])[0]
    env = _env_as_the_controller_builds_it(ips, "ips")
    t = R.read_task(env)
    assert t["mode"] == "ips" and t["propensity"] == 0.5 and t["logged_route"] == "small" and t["logged_reward"] == 0.8


class Gateway(ThreadingHTTPServer):
    """Stub of Agent Lightning's proxy (chat) and event endpoint. Records every event it receives."""
    def __init__(self, reply="big", chat_status=200, event_status=200):
        super().__init__(("127.0.0.1", 0), self.H)
        self.reply, self.chat_status, self.event_status, self.events, self.chat_calls = reply, chat_status, event_status, [], []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def env(self, **task):
        port = self.server_address[1]
        return {"AGL_OPENAI_BASE_URL": f"http://127.0.0.1:{port}/openai/v1", "AGL_EVENT_URL": f"http://127.0.0.1:{port}/events",
                "AGL_KEY": "secret-key", "TEXT": "someone used my card", "ROUTE_REWARDS": json.dumps(TABLE), **task}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            s = self.server
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code = s.chat_status if self.path.endswith("/chat/completions") else s.event_status
            if code == 200 and self.path.endswith("/chat/completions"):
                s.chat_calls.append((self.path, self.headers.get("Authorization"), body))
                out = {"choices": [{"message": {"content": s.reply}}]}
            elif code == 200:
                s.events.append((self.path, self.headers.get("Authorization"), body))
                out = {}
            else:
                out = {"error": "boom"}
            data = json.dumps(out).encode()
            self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


@pytest.fixture
def gateway():
    made = []

    def make(**kw):
        made.append(Gateway(**kw))
        return made[-1]
    yield make
    for g in made:
        g.shutdown()


def run(gw, **task):
    agent = R.RouterAgent(environ=gw.env(**task))
    asyncio.run(agent.run())
    return agent


def test_agent_posts_the_chosen_routes_reward_exactly_once(gateway):
    gw = gateway(reply="big")
    agent = run(gw)
    assert agent.last == {"route": "big", "reward": 0.94}
    assert gw.events == [("/events", "Bearer secret-key", {"event_type": "reward", "data": {"value": 0.94}})]
    path, auth, body = gw.chat_calls[0]
    assert path == "/openai/v1/chat/completions" and auth == "Bearer secret-key"
    assert body["messages"][1]["content"] == "Message: someone used my card" and "small or big" in body["messages"][0]["content"]


def test_agent_scores_a_thinking_reply_by_its_final_answer(gateway):
    gw = gateway(reply="<think>The cheap model might miss this. small? no.</think>\nbig")
    run(gw)
    assert gw.events[0][2]["data"]["value"] == 0.94


def test_thinking_is_switched_off_unless_asked_for(gateway):
    gw = gateway()
    run(gw)
    assert gw.chat_calls[0][2]["chat_template_kwargs"] == {"enable_thinking": False}
    gw2 = gateway()
    run(gw2, ENABLE_THINKING="1")
    assert "chat_template_kwargs" not in gw2.chat_calls[0][2]


def test_unparsable_reply_gets_the_invalid_reward_and_is_still_posted(gateway):
    gw = gateway(reply="I am not sure")
    run(gw)
    assert [e[2]["data"]["value"] for e in gw.events] == [-1.0]
    gw2 = gateway(reply="")
    run(gw2, INVALID_REWARD="-0.5")
    assert gw2.events[0][2]["data"]["value"] == -0.5


def test_ips_mode_through_the_agent(gateway):
    gw = gateway(reply="small")
    run(gw, ROUTE_REWARDS="", REWARD_MODE="ips", LOGGED_ROUTE="small", LOGGED_REWARD="0.8", PROPENSITY="0.5")
    assert gw.events[0][2]["data"]["value"] == pytest.approx(1.6)
    gw2 = gateway(reply="big")
    run(gw2, ROUTE_REWARDS="", REWARD_MODE="ips", LOGGED_ROUTE="small", LOGGED_REWARD="0.8", PROPENSITY="0.5")
    assert gw2.events[0][2]["data"]["value"] == 0.0


def test_a_failing_model_call_posts_no_reward_and_fails_the_rollout(gateway):
    gw = gateway(chat_status=500)
    with pytest.raises(Exception):
        run(gw)
    assert gw.events == []                                    # no reward is invented for an infrastructure error


def test_a_failing_event_post_is_not_swallowed(gateway):
    with pytest.raises(Exception):
        run(gateway(event_status=500))


def test_run_returns_nothing_so_the_reward_cannot_be_counted_twice(gateway):
    assert asyncio.run(R.RouterAgent(environ=gateway().env()).run()) is None


def test_data_builders(tmp_path):
    rows = [{"text": "a", "label": "benign", "routes": {"small": {"verdict": "benign", "cost": 1.0}, "big": {"verdict": "benign", "cost": 8.0}}}]
    t = agl_data.table_tasks(rows)
    rr = json.loads(t[0]["route_rewards"])
    assert rr["small"] == pytest.approx(1 - 0.3 / 40) and rr["big"] == pytest.approx(1 - 0.3 * 8 / 40)
    with pytest.raises(ValueError, match="propensity"):
        agl_data.replay_tasks([Rollout("1", "t", "small", 0.8, 1.0)])
    p = agl_data.write_tasks(t * 3, tmp_path / "t.jsonl")
    assert [json.loads(l) for l in p.read_text().splitlines()] == t * 3


def test_trainer_is_registered_and_builds_the_documented_config():
    assert "agl-rl" in TRAINERS
    o = AglRlTrainer({"model": "org/m", "learning_rate": 2e-6, "group_size": 4, "epochs": 3}).overrides()
    assert o["agentlightning"]["local"] == {"agent_class": AGENT_CLASS, "env_map": R.ENV_MAPS["table"]}
    ips = AglRlTrainer({"reward_mode": "ips"}).overrides()["agentlightning"]["local"]["env_map"]
    assert ips == R.ENV_MAPS["ips"] and "ROUTE_REWARDS" not in ips
    assert o["algorithm"]["adv_estimator"] == "grpo" and o["actor_rollout_ref"]["actor"]["optim"]["lr"] == 2e-6
    assert o["actor_rollout_ref"]["rollout"]["n"] == 4 and o["trainer"]["total_epochs"] == 3 and o["actor_rollout_ref"]["model"]["path"] == "org/m"
    assert "lora_rank" not in o["actor_rollout_ref"]["model"]
    lo = AglRlTrainer({"lora_rank": 8}).overrides()["actor_rollout_ref"]["model"]
    assert lo["lora_rank"] == 8 and lo["target_modules"] == "all-linear"
    assert AGENT_CLASS == "slmesh.learn.agl_router.RouterAgent"


def test_training_rows_are_padded_to_our_lengths_not_agent_lightnings_defaults():
    """agentlightning 1.0.3 pads each row to trace_aggregator.trajectory_max_*_length (2048 + 8192), which ran a 16 GB GPU out of memory."""
    o = AglRlTrainer({"max_prompt_length": 256, "max_response_length": 32}).overrides()
    assert o["agentlightning"]["trace_aggregator"] == {"trajectory_max_prompt_length": "${data.max_prompt_length}",
                                                       "trajectory_max_response_length": "${data.max_response_length}"}
    assert o["data"]["max_prompt_length"] == 256 and o["data"]["max_response_length"] == 32


def test_padding_lengths_follow_a_command_line_override():
    omegaconf = pytest.importorskip("omegaconf")
    conf = omegaconf.OmegaConf
    base = conf.create({"agentlightning": {"trace_aggregator": {"level": "trajectory", "trajectory_max_prompt_length": 2048,
                                                                "trajectory_max_response_length": 8192}}})
    cfg = conf.merge(base, conf.create(AglRlTrainer({}).overrides()), conf.from_dotlist(["data.max_prompt_length=256"]))
    agg = cfg.agentlightning.trace_aggregator
    assert (agg.level, agg.trajectory_max_prompt_length, agg.trajectory_max_response_length) == ("trajectory", 256, 128)


def test_trainer_rejects_bad_options():
    with pytest.raises(ValueError, match="reward_mode"):
        AglRlTrainer({"reward_mode": "matched"})
    with pytest.raises(ValueError, match="key may contain"):
        AglRlTrainer({"key": "a; rm -rf /"})                  # the key is written into a shell script


def test_prepare_writes_a_consistent_launch_folder(tmp_path):
    t = AglRlTrainer({"model": "Qwen/Qwen3-0.6B", "port": 8200, "key": "k-1"})
    tasks = [{"text": f"m{i}", "route_rewards": json.dumps(TABLE)} for i in range(40)]
    f = t.prepare(tasks, tmp_path)
    train = [json.loads(l)["text"] for l in f["train"].read_text().splitlines()]
    val = [json.loads(l)["text"] for l in f["val"].read_text().splitlines()]
    assert len(train) + len(val) == 40 and not set(train) & set(val) and len(val) == 6                # 15% held out, no overlap
    ast.parse(f["script"].read_text())                                                                 # the generated script is valid Python
    assert json.loads(f["overrides"].read_text())["agentlightning"]["agl_base_url"] == "http://localhost:8200"
    sh = f["run"].read_text()
    assert subprocess.run(["bash", "-n", str(f["run"])]).returncode == 0                               # valid shell
    launch = ("ray start --head", "\nagl-server port=", "/healthz", "\nagl-controller runner_type=local", "\npython train_router.py")
    order = [sh.index(m) for m in launch]                                    # the launch lines, not the pkill lines in cleanup()
    assert order == sorted(order) and "--dashboard-host=127.0.0.1" in sh and "default_proxy.model_name=Qwen/Qwen3-0.6B" in sh
    assert "agentlightning.verl.entrypoint" in f["script"].read_text() and "run_ppo" in f["script"].read_text()


def test_train_refuses_off_a_linux_nvidia_machine_but_still_writes_the_files(tmp_path, monkeypatch):
    monkeypatch.setattr("slmesh.learn.trainers.agl_rl.detect_hardware", lambda: engines.Hardware("darwin", "arm64", True, False, False))
    with pytest.raises(RuntimeError, match="only on Linux with an NVIDIA GPU"):
        AglRlTrainer({}).train([{"text": "a"}] * 8, tmp_path)
    assert (tmp_path / "run_local.sh").exists() and (tmp_path / "train.jsonl").exists()


def test_train_runs_the_launcher_on_a_linux_nvidia_machine(tmp_path, monkeypatch):
    monkeypatch.setattr("slmesh.learn.trainers.agl_rl.detect_hardware", lambda: engines.Hardware("linux", "x86_64", False, True, False))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: calls.append((cmd, cwd)) or subprocess.CompletedProcess(cmd, 0))
    assert AglRlTrainer({}).train([{"text": "a"}] * 8, tmp_path) == tmp_path
    assert calls[0][0][0] == "bash" and calls[0][0][1].endswith("run_local.sh")
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: subprocess.CompletedProcess(cmd, 3))
    with pytest.raises(RuntimeError, match="exit 3"):
        AglRlTrainer({}).train([{"text": "a"}] * 8, tmp_path)
    with pytest.raises(NotImplementedError, match="RewardGuard"):
        AglRlTrainer({}).make_scorer(None, None)


def test_scaffold_report_reward_posts_only_inside_an_agent_process(monkeypatch):
    sent = []
    monkeypatch.setattr(R, "post_reward", lambda url, key, value, post=None: sent.append((url, key, value)))
    for k in ("AGL_OPENAI_BASE_URL", "AGL_EVENT_URL", "AGL_KEY"):
        monkeypatch.delenv(k, raising=False)
    scaffold.report_reward(None, 0.7)
    assert sent == []                                          # not under Agent Lightning: nothing is sent
    monkeypatch.setenv("AGL_OPENAI_BASE_URL", "http://x/openai/v1")
    monkeypatch.setenv("AGL_EVENT_URL", "http://x/events")
    monkeypatch.setenv("AGL_KEY", "k")
    scaffold.report_reward(None, 0.7)
    assert sent == [("http://x/events", "k", 0.7)]
