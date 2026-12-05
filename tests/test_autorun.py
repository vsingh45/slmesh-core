"""`slmesh auto`: every step and every hardware path, with stub models (nothing is downloaded, no model is run)."""
import json
import random

import pytest
import yaml

pytest.importorskip("sklearn")

from slmesh.autorun import trainers as T
from slmesh.autorun.bakeoff import best_route, reward, run_bakeoff, strongest, strongest_by_domain
from slmesh.autorun.data import extract_answer, is_correct, normalise_row, read_examples, split
from slmesh.autorun.hardware import interpreter, plan
from slmesh.autorun.loop import AutoLoop
from slmesh.autorun.pipeline import Deps, deployed_mesh, prepare, pull_models, run_auto, summary
from slmesh.autorun.router import FallbackRouter, LearnedRouter, SkillTableRouter, keep_threshold, parse_node
from slmesh.backends.base import Completion
from slmesh.backends.http import OllamaBackend
from slmesh.config import load_mesh
from slmesh.engines import Hardware
from slmesh.learn.reward_guard import RouteChoiceGuard

APPLE = Hardware("darwin", "arm64", True, False, False)
NVIDIA = Hardware("linux", "x86_64", False, True, False)
CPU = Hardware("linux", "x86_64", False, False, False)

WORDS = "alpha bravo carbon delta ember falcon garnet harbor iris jasper kettle lumen meadow nickel onyx pepper quartz raven".split()


def make_rows(n=800, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        w = " ".join(rng.sample(WORDS, 6))
        if i % 2:
            rows.append({"text": f"CVE overflow vulnerability exploit report {i} {w}", "answer": "CWE-79", "metric": "cwe",
                         "domain": "security"})
        else:
            rows.append({"text": f"kitchen recipe cooking question {i} {w}", "answer": "soup", "metric": "label", "domain": "general"})
    return rows


class World:
    """Stub models: `sec` is right on security requests only, `big` on general ones, `small` on nothing; a router names the node."""

    def __init__(self, router_good=True):
        self.router_good, self.calls = router_good, []

    def chat(self, backend, model, messages, **kw):
        self.calls.append(model)
        text = messages[-1]["content"]
        security = "CVE" in text
        if "router" in model:
            name = ("sec" if security else "big") if self.router_good else "I think sec, or big"
            return Completion(name, 5.0)
        if model == "sec-model":
            return Completion("CWE-79" if security else "no idea", 5.0)
        if model == "big-model":
            return Completion("not sure" if security else "soup", 5.0)
        if model.startswith("slmesh-"):  # a tuned small node
            return Completion("soup", 5.0)
        return Completion("nothing", 5.0)


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(OllamaBackend, "chat", lambda self, model, messages, **kw: w.chat(self, model, messages, **kw))
    return w


def project(tmp_path, n=800, **auto):
    cfg = {"backends": {"ollama": {"type": "ollama"}},
           "nodes": {"small": {"model": "qwen3:0.6b", "backend": "ollama", "adapter": "answer", "card": "qwen3-0.6b"},
                     "sec": {"model": "sec-model", "backend": "ollama", "adapter": "security_cwe", "card": "foundation-sec-8b-instruct"},
                     "big": {"model": "big-model", "backend": "ollama", "adapter": "answer", "card": "qwen2.5-7b-instruct"}},
           "post": [], "auto": {"min_new": 5, **auto}}
    (tmp_path / "mesh.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "ex.jsonl").write_text("\n".join(json.dumps(r) for r in make_rows(n)))
    return tmp_path / "mesh.yaml", tmp_path / "ex.jsonl"


def deps(hardware, log, **kw):
    def lora(kind, base, python, examples, out, name, opts=None):
        log.append(("lora", kind, base, "router" if "router" in name else "node", len(examples)))
        return {"adapter": str(out), "ollama_model": name}

    class Done:
        returncode, stdout = 0, ""

    d = dict(hardware=lambda: hardware, interpreter=lambda kind, configured=None: "py", lora=lora, cached=lambda *a, **k: True,
             free=lambda p: 50 * 1024 ** 3, run=lambda *a, **k: (log.append(("run", a[0][:2])), Done())[1], out=lambda s: None,
             interactive=False)
    d.update(kw)
    return Deps(**d)


# ---- data ------------------------------------------------------------------------------------------------------------------------ #
def test_rows_answers_and_split(tmp_path):
    with pytest.raises(ValueError):
        normalise_row({"text": "x"})
    assert extract_answer("<think>x</think> The weakness is CWE-089.", "cwe") == "CWE-89"
    row = normalise_row({"text": "t", "label": "scam"})
    assert is_correct({"label": "Scam."}, row) and not is_correct({"label": "benign"}, row)
    assert is_correct({"answer": '{"label": "scam"}'}, row)
    p = tmp_path / "e.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in make_rows(800) + make_rows(10)))
    rows = read_examples(p)
    assert len(rows) == 800
    sp = split(rows, 0)
    assert len(sp["guard"]) >= 100 and split(rows, 0) == sp
    ids = [set(r["id"] for r in sp[k]) for k in ("train", "dev", "guard", "test")]
    assert all(not a & b for i, a in enumerate(ids) for b in ids[i + 1:])
    with pytest.raises(ValueError, match="too few"):
        split(rows[:300], 0)


def test_best_route_and_reward():
    out = {"small": {"correct": False, "cost": 1.0}, "sec": {"correct": True, "cost": 8.0}, "big": {"correct": True, "cost": 9.0}}
    assert best_route(out, "big") == "sec"
    assert best_route({k: {**v, "correct": False} for k, v in out.items()}, "big") == "big"
    assert reward({"correct": True, "cost": 40.0}) == pytest.approx(0.7)


def test_bakeoff_runs_each_node_once_and_never_caches_a_server_failure(tmp_path, world, monkeypatch):
    cfg, data = project(tmp_path)
    mesh = load_mesh(cfg, auto=False)
    assert strongest(mesh, list(mesh.nodes)) == "big"
    rows = read_examples(data)[:10]
    t = run_bakeoff(mesh, rows, tmp_path / "c.jsonl")
    n = len(world.calls)
    assert n == 30 and run_bakeoff(mesh, rows, tmp_path / "c.jsonl") == t and len(world.calls) == n
    from slmesh.backends.base import BackendError

    def down(self, *a, **k):
        raise BackendError("connection refused")
    monkeypatch.setattr(OllamaBackend, "chat", down)
    with pytest.raises(RuntimeError, match="did not answer"):
        run_bakeoff(mesh, read_examples(data)[10:12], tmp_path / "c.jsonl")
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 30


# ---- routers and guard ------------------------------------------------------------------------------------------------------------- #
def test_router_replies_are_parsed_strictly():
    names = ["small", "sec", "big"]
    assert parse_node("<think>\n\n</think>\n sec.", names) == "sec"
    assert parse_node("`big`", names) == "big"
    for bad in ("use sec", "sec big", "", None, "secondary"):
        assert parse_node(bad, names) is None


def test_unparsed_learned_router_uses_the_fallback():
    fb = FallbackRouter({}, {}, "big")
    be = type("B", (), {"chat": lambda self, *a, **k: Completion("maybe sec", 1.0)})()
    r = LearnedRouter(be, "m", "sys", ["sec", "big"], fb)
    assert r.pick("x", None) == "big" and r.unparsed == 1


def test_keep_threshold():
    confs = [0.99] * 50 + [0.6] * 50
    right = [True] * 50 + [False] * 50
    assert keep_threshold(confs, right) == 0.61
    assert keep_threshold(confs, [False] * 100) is None


def test_bandit_learns_and_keeps_specialists_to_their_topic():
    b = SkillTableRouter(FallbackRouter({}, {}, "big"), ["small", "sec", "big"], specialists={"sec": "security"}, min_n=2)
    assert b.pick("hello", None) == "big"
    for _ in range(3):
        b.update("hello", None, "small", 0.9)
        b.update("hello", None, "sec", 1.0)
    assert b.pick("hello", None) == "small"  # sec is not allowed outside its topic


def test_router_guard_needs_better_reward_low_misroute_and_speed():
    items = [{"domain": "general" if i % 2 else "security", "routes": {"sec": {"correct": i % 2 == 0, "cost": 8},
              "big": {"correct": i % 2 == 1, "cost": 8}}} for i in range(100)]
    g = RouteChoiceGuard(items, {"sec": "security"})
    good = g.metrics(["big" if i % 2 else "sec" for i in range(100)])
    old = g.metrics(["big"] * 100)
    assert g.accepts(old, good)[0] and not g.accepts(good, good)[0]
    greedy = g.metrics(["sec"] * 100)
    assert greedy["misroute"] == 1.0 and "off-task" in g.accepts({**old, "reward": -1}, greedy)[1]
    slow = g.metrics(["big" if i % 2 else "sec" for i in range(100)], [5000.0] * 100)
    assert "budget" in g.accepts(old, slow)[1]


# ---- hardware ----------------------------------------------------------------------------------------------------------------------- #
def test_trainer_is_chosen_by_hardware():
    assert (plan(APPLE).node_trainer, plan(APPLE).router_trainer) == ("mlx-lora", "mlx-lora")
    assert (plan(NVIDIA).node_trainer, plan(NVIDIA).router_trainer) == ("peft-lora", "agl-rl")
    p = plan(CPU)
    assert p.node_trainer is None and p.router_trainer == "apo" and "skipped" in p.node_skip
    assert plan(CPU, "mlx-lora").router_trainer == "mlx-lora"
    with pytest.raises(ValueError):
        plan(APPLE, "magic")


def test_interpreter_search():
    class R:
        def __init__(self, c):
            self.returncode = c
    assert interpreter("mlx-lora", run=lambda cmd, **k: R(0 if cmd[0] == "b" else 1), candidates=["a", "b"]) == "b"
    assert interpreter("mlx-lora", run=lambda cmd, **k: R(1), candidates=["a"]) is None


def test_big_downloads_need_a_yes(tmp_path, world):
    cfg, _ = project(tmp_path)
    pulled = []
    base = dict(cached=lambda t, *a: not t.startswith("ollama:big"), pull=lambda t, **k: pulled.append(t) or 0,
                ollama_size=lambda n: 5 * 1024 ** 3)
    d = deps(APPLE, [], **base)
    with pytest.raises(RuntimeError, match="without a yes"):
        pull_models(prepare(cfg, d), d)
    assert not pulled
    d = deps(APPLE, [], **{**base, "interactive": True, "ask": lambda q: "y"})
    pull_models(prepare(cfg, d), d)
    assert pulled == ["ollama:big-model"]
    pulled.clear()
    d = deps(APPLE, [], **{**base, "ollama_size": lambda n: 1024 ** 3})  # under 2 GB: no question
    pull_models(prepare(cfg, d), d)
    assert pulled == ["ollama:big-model"]


# ---- the whole command --------------------------------------------------------------------------------------------------------------- #
def test_apple_path_end_to_end_deploy_serve_learn_rollback(tmp_path, world):
    cfg, data = project(tmp_path)
    log = []
    d = deps(APPLE, log)
    s, rep = run_auto(cfg, data, d)
    assert ("lora", "mlx-lora", "mlx-community/Qwen3-0.6B-bf16", "node") == log[0][:4]
    assert any(x[:4] == ("lora", "mlx-lora", "mlx-community/Qwen3-0.6B-bf16", "router") for x in log)
    assert rep["trainer_used"] == "mlx-lora" and rep["version"] == 1
    assert rep["router_guard"]["learned"]["accuracy"] > 0.99
    assert rep["live_router"] in ("learned", "bandit", "fallback")
    assert json.loads((tmp_path / "slmesh.lock").read_text())["auto"]["version"] == 1
    assert "tfidf-lr node skipped" in " ".join(rep["nodes"])
    text = summary(rep, "http://127.0.0.1:8700/v1")
    assert "hardware" in text and "endpoint" in text

    mesh = deployed_mesh(s, d)
    trace, ctx = mesh.run("CVE overflow vulnerability exploit report new")
    assert trace.route == "node:sec" and trace.answer == "CWE-79"
    loop = AutoLoop(s, mesh, d)
    assert loop.feedback(ctx, trace, answer="CWE-79") == pytest.approx(1 - 0.3 * 8 / 40)
    for i in range(5):
        t2, c2 = mesh.run(f"kitchen recipe cooking question fresh {i} {WORDS[i]}")
        loop.feedback(c2, t2, answer="soup")
    loop.join(300)
    assert loop.error is None and s.registry.load()["active"] == 2
    decisions = [json.loads(x) for x in s.registry.log_path.read_text().splitlines()]
    assert any(x["accepted"] for x in decisions) and any(not x["accepted"] for x in decisions)
    s.registry.rollback(1, cfg)
    assert s.registry.load()["active"] == 1
    assert json.loads((tmp_path / "slmesh.lock").read_text())["auto"]["version"] == 1


def test_bad_learned_router_is_not_deployed(tmp_path, world):
    world.router_good = False
    cfg, data = project(tmp_path)
    log = []
    s, rep = run_auto(cfg, data, deps(APPLE, log))
    assert rep["live_router"] != "learned"
    assert "learned" not in s.registry.active()["state"]["routers"]
    assert ("run", ["ollama", "rm"]) in log


def test_nvidia_path_uses_rl_and_falls_back_to_supervised_when_it_cannot_run(tmp_path, world):
    cfg, data = project(tmp_path)
    log, seen = [], []

    def agl(tasks, base, out):
        seen.append((base, tasks[0]))
        raise RuntimeError("no verl here")
    _, rep = run_auto(cfg, data, deps(NVIDIA, log, agl=agl))
    assert seen[0][0] == "Qwen/Qwen3-0.6B" and {"text", "router_system", "routes", "route_rewards"} <= set(seen[0][1])
    assert rep["trainer_used"] == "peft-lora" and "no verl here" in " ".join(rep["router_notes"])


def test_nvidia_path_with_a_merged_rl_model(tmp_path, world):
    cfg, data = project(tmp_path)

    def agl(tasks, base, out):
        (out / "merged").mkdir(parents=True)
        (out / "merged" / "config.json").write_text("{}")
        return out
    s, rep = run_auto(cfg, data, deps(NVIDIA, [], agl=agl))
    assert rep["trainer_used"] == "agl-rl"


def test_cpu_path_skips_lora_and_uses_apo(tmp_path, world):
    cfg, data = project(tmp_path)
    log, seen = [], []

    def apo(tasks, dev, prompt, python, url, router_model, optimizer, out):
        seen.append((router_model, optimizer, len(tasks)))
        return prompt + "\nBe careful."
    world_chat = world.chat

    def chat(backend, model, messages, **kw):
        if messages[0]["content"].endswith("Be careful."):
            return Completion("sec" if "CVE" in messages[-1]["content"] else "big", 5.0)
        return world_chat(backend, model, messages, **kw)
    world.chat = chat
    s, rep = run_auto(cfg, data, deps(CPU, log, apo=apo))
    assert not [x for x in log if x[0] == "lora"] and seen[0][:2] == ("qwen3:0.6b", "big-model")
    assert rep["trainer_used"] == "apo" and "LoRA skipped" in " ".join(rep["nodes"])
    assert ("run", ["ollama", "rm"]) not in log


def test_failed_training_keeps_the_fallback(tmp_path, world):
    cfg, data = project(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("out of memory")
    _, rep = run_auto(cfg, data, deps(APPLE, [], lora=boom))
    assert rep["trainer_used"] == "none" and rep["live_router"] in ("fallback", "bandit")


def test_binary_data_trains_a_tfidf_node_that_keeps_easy_requests(tmp_path, world):
    cfg, data = project(tmp_path)
    rows = [{"text": f"{'urgent verify prize' if i % 2 else 'lunch meeting notes'} {i} {WORDS[i % 18]}",
             "answer": "scam" if i % 2 else "benign"} for i in range(800)]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    s, rep = run_auto(cfg, data, deps(APPLE, []))
    state = s.registry.active()["state"]
    assert state["first_node"] == "tfidf" and state["keep_conf"] is not None
    mesh = deployed_mesh(s, deps(APPLE, []))
    trace, _ = mesh.run("urgent verify prize 12345")
    assert trace.route == "node:tfidf" and trace.verdict == "scam" and len(trace.steps) == 1


def test_cli_and_server_feedback(tmp_path, world, capsys):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from slmesh.cli import _auto, main
    from slmesh.server import make_handler
    cfg, data = project(tmp_path)
    ns = type("A", (), {"config": str(cfg), "data": str(data), "no_serve": False, "router_model": None, "trainer": None})
    box = {}
    d = deps(APPLE, [])
    assert _auto(ns, d, serve_fn=lambda mesh, h, p: box.update(mesh=mesh)) == 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(box["mesh"]))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "CVE overflow vulnerability exploit x"}]})
    assert r["choices"][0]["message"]["content"] == "CWE-79"
    assert post("/v1/feedback", {"request_id": r["slmesh"]["request_id"], "answer": "CWE-79"})["reward"] > 0.9
    srv.shutdown()
    assert main(["rollback", str(cfg), "9"]) == 2 and main(["rollback", str(cfg), "1"]) == 0


def test_up_serves_the_deployed_version_and_follows_rollback(tmp_path, world, monkeypatch):
    from slmesh import cli
    from slmesh.autorun.pipeline import load_deployment
    cfg, data = project(tmp_path)
    assert load_deployment(cfg, deps(APPLE, [])) is None and not (tmp_path / ".slmesh").exists()
    s, _ = run_auto(cfg, data, deps(APPLE, []))
    s.registry.add({**s.registry.active()["state"], "live": "fallback"}, cfg)  # a second version
    monkeypatch.setattr(cli, "_preflight_note", lambda c: None)
    monkeypatch.chdir(tmp_path)

    class A:
        config, host, port = "mesh.yaml", "127.0.0.1", 0
    for version in (2, 1):
        if version == 1:
            assert cli.main(["rollback", "mesh.yaml", "1"]) == 0
        got = {}
        assert cli._up(A, deps(APPLE, [], out=lambda t: got.setdefault("first", t)),
                       lambda mesh, h, p: got.update(mesh=mesh)) == 0
        assert got["first"] == f"serving version {version}, as deployed by slmesh auto"
        assert got["mesh"].planner.name == "auto" and got["mesh"].autoloop is None
        assert got["mesh"].run("CVE overflow vulnerability exploit report z")[0].route == "node:sec"
    (tmp_path / "other.yaml").write_text(cfg.read_text())  # another mesh file in the same folder keeps its own planner
    assert load_deployment(tmp_path / "other.yaml", deps(APPLE, [])) is None


def test_agent_lightning_router_in_node_mode():
    from slmesh.learn.agl_router import ENV_MAPS, RouterAgent
    from slmesh.learn.trainers.agl_rl import AglRlTrainer
    assert AglRlTrainer({"reward_mode": "nodes"}).overrides()["agentlightning"]["local"]["env_map"] == ENV_MAPS["nodes"]
    got = {}
    env = {"TEXT": "t", "ROUTER_SYSTEM": "sys", "ROUTES": "sec,big", "ROUTE_REWARDS": json.dumps({"sec": 0.9, "big": 0.1}),
           "AGL_OPENAI_BASE_URL": "u", "AGL_KEY": "k", "AGL_EVENT_URL": "e"}
    for reply, want in (("sec", 0.9), ("sec or big", -1.0)):
        a = RouterAgent(env, chat_fn=lambda *a, **k: reply, post_fn=lambda u, k, r: got.update(r=r))
        a._run()
        assert got["r"] == want


def test_router_labels_use_the_strongest_node_of_each_domain():
    rows = [{"id": str(i), "text": str(i), "domain": "security" if i % 2 else "general"} for i in range(40)]
    table = {r["id"]: {"sec": {"correct": r["domain"] == "security" and int(r["id"]) % 4 == 1, "cost": 8},
                       "big": {"correct": r["domain"] == "general" and int(r["id"]) % 4 == 0, "cost": 8}} for r in rows}
    by = strongest_by_domain(rows, table, "big")
    assert by == {"security": "sec", "general": "big"}
    labels = [e["completion"] for e in T.router_examples(rows, table, {}, "sys", by)]
    assert labels == ["sec" if r["domain"] == "security" else "big" for r in rows]
    assert best_route({"big": {"correct": True, "cost": 8}, "sec": {"correct": True, "cost": 8}}, "sec") == "sec"


def test_a_shared_prompt_template_is_not_a_duplicate():
    from slmesh.autorun.data import HeldOut
    template = "Which intent is it? Reply with exactly one label: " + " ".join(f"label{i}name" for i in range(80))
    texts = [f"Customer message: question{i} about thing{i} again\n{template}" for i in range(800)]
    rows = [normalise_row({"text": t, "answer": "x"}) for t in texts]
    sp = split(rows, 0)
    assert len(sp["train"]) + len(sp["dev"]) + len(sp["guard"]) + len(sp["test"]) == 800
    held = HeldOut(texts[:100], texts)
    assert held(texts[0]) and held(texts[0].upper() + " !") and not held(texts[500])
