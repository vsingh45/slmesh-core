"""`slmesh auto` routing mode, `slmesh up` on a deployment, and feedback: synthetic finance / health / general rows and stub models
(no server is called, nothing is downloaded). The TF-IDF routers are really trained."""
import csv
import json
import random
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import yaml

pytest.importorskip("sklearn")

from slmesh import cli
from slmesh.autorun.data import merge_feedback, read_route_examples, route_row, split
from slmesh.autorun.loop import RoutingLoop
from slmesh.autorun.pipeline import Deps, load_deployment
from slmesh.autorun.routing import mesh_text, parse_model, parse_specialists, run_routing, write_mesh
from slmesh.backends.base import BackendError, Completion
from slmesh.bus import Context
from slmesh.backends.http import OllamaBackend, OpenAICompatBackend
from slmesh.engines import Hardware
from slmesh.server import make_handler

TOPIC = {"finance": "invoice loan mortgage interest account payment tax budget credit dividend".split(),
         "health": "fever symptom doctor medicine headache vaccine allergy nurse therapy diagnosis".split(),
         "general": "holiday recipe movie garden football music travel painting weather puzzle".split(),
         "legal": "contract lawsuit tenant clause court attorney verdict statute appeal patent".split()}
FILLER = "alpha bravo carbon delta ember falcon garnet harbor iris jasper kettle lumen meadow nickel onyx pepper quartz raven".split()
MODELS = ["--general", "gen-model:7b", "--specialist", "finance=fin-model", "--specialist", "health=openai:med-model@http://localhost:9999"]


def rows_for(counts, seed=0, tag=""):
    rng = random.Random(seed)
    out = []
    for domain, n in counts.items():
        for i in range(n):
            words = rng.sample(TOPIC[domain], 3) + rng.sample(FILLER, 5)
            rng.shuffle(words)
            out.append({"text": f"please {' '.join(words)}, item {domain}{tag}{i}", "domain": domain})
    rng.shuffle(out)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["text", "domain"])
        w.writeheader()
        w.writerows(rows)
    return path


def examples(tmp_path, counts=None, name="examples.csv"):
    return write_csv(tmp_path / name, rows_for(counts or {"general": 160, "finance": 80, "health": 80}))


@pytest.fixture
def models(monkeypatch):
    """Every model answers with its own name."""
    def chat(self, model, messages, **kw):
        return Completion(f"from {model}", 1.0)
    monkeypatch.setattr(OllamaBackend, "chat", chat)
    monkeypatch.setattr(OpenAICompatBackend, "chat", chat)


def deps(log=None, **kw):
    log = [] if log is None else log
    d = dict(hardware=lambda: Hardware("darwin", "arm64", True, False, False), cached=lambda *a, **k: True,
             get=lambda url, **k: {"data": [{"id": "med-model"}]}, free=lambda p: 50 * 1024 ** 3, out=log.append, interactive=False,
             pull=lambda *a, **k: pytest.fail("nothing should be downloaded"))
    d.update(kw)
    return Deps(**d)


def command(argv, d, serve_fn=None):
    """Run `slmesh auto ...` through the real argument parser with stub dependencies."""
    seen = {}
    real = cli._auto
    try:
        cli._auto = lambda a: seen.setdefault("code", real(a, d, serve_fn or (lambda *x: None)))
        cli.main(["auto", *map(str, argv)])
    finally:
        cli._auto = real
    return seen["code"]


# ---- data and the mesh file --------------------------------------------------------------------------------------------------------- #
def test_csv_and_jsonl_are_read_and_bad_lines_are_all_named(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text('﻿Text,Domain,extra\n"a, quoted text",Finance,x\nplain,general,\nplain,health,\n', encoding="utf-8")
    rows, notes = read_route_examples(p)
    assert [(r["text"], r["domain"]) for r in rows] == [("a, quoted text", "finance"), ("plain", "health")]
    assert "two different domains" in " ".join(notes)
    p.write_text("text,domain\nunquoted, comma,finance\n,health\nx,\n")
    with pytest.raises(ValueError, match=r"3 bad line.*quotes.*no `text`.*no `domain`"):
        read_route_examples(p)
    p.write_text("question,label\na,b\n")
    with pytest.raises(ValueError, match="`text` and `domain`"):
        read_route_examples(p)
    j = tmp_path / "e.jsonl"
    j.write_text('{"text": "a", "domain": "general"}\nnot json\n[1]\n')
    with pytest.raises(ValueError, match="line 2: not valid JSON.*line 3"):
        read_route_examples(j)


def test_split_keeps_every_domain_in_every_part():
    rows = [{"id": r["text"], **r} for r in rows_for({"general": 300, "finance": 60, "health": 40})]
    sp = split(rows, 0, min_guard=30, stratify="domain")
    for part, share in (("guard", 0.15), ("test", 0.15), ("train", 0.6)):
        for domain, n in (("general", 300), ("finance", 60), ("health", 40)):
            assert abs(sum(r["domain"] == domain for r in sp[part]) - share * n) <= 2


def test_model_syntax():
    assert parse_model("qwen2.5:7b-instruct") == ("ollama", "qwen2.5:7b-instruct", None)
    assert parse_model("ollama:hf.co/a/b:Q4") == ("ollama", "hf.co/a/b:Q4", None)
    assert parse_model("openai:m@http://h:8081") == ("openai", "m", "http://h:8081/v1")
    assert parse_model("llama-cpp:m.gguf") == ("llama-cpp", "m.gguf", None)
    for bad in ("openai:m", "openai:@http://h/v1", "m@http://h/v1", "openai:m@h:80"):
        with pytest.raises(ValueError):
            parse_model(bad)
    for bad in (["finance"], ["general=m"], ["a b=m"], ["x=m", "X=n"]):
        with pytest.raises(ValueError):
            parse_specialists(bad)


def test_a_mesh_file_the_user_edited_is_never_overwritten(tmp_path):
    p = tmp_path / "mesh.yaml"
    a, b = mesh_text("g", {"finance": "f"}), mesh_text("g", {"finance": "other"})
    assert write_mesh(p, a) == "written" and write_mesh(p, a) == "unchanged"
    assert write_mesh(p, b) == "updated"
    p.write_text(p.read_text().replace("max_tokens: 1024", "max_tokens: 99"))
    mine = p.read_text()
    assert write_mesh(p, b) == "kept your edits"
    with pytest.raises(ValueError, match="was edited"):
        write_mesh(p, a)
    assert p.read_text() == mine
    p.write_text("nodes: {}\n")
    with pytest.raises(ValueError, match="not written by"):
        write_mesh(p, a)
    assert p.read_text() == "nodes: {}\n"


# ---- prerequisites ------------------------------------------------------------------------------------------------------------------ #
def test_everything_missing_is_reported_at_once_and_nothing_is_trained(tmp_path, capsys):
    data = examples(tmp_path, {"general": 120, "finance": 80, "health": 12, "legal": 5})

    def down(url, **k):
        raise OSError("refused")
    d = deps(cached=lambda *a: None, get=down, sklearn=lambda: False)
    assert command([data, *MODELS, "--no-serve"], d) == 1
    out = capsys.readouterr().out
    assert "5 example(s) have domain `legal`" in out and "Ollama does not answer" in out
    assert "scikit-learn is not installed" in out and "no answer from http://localhost:9999/v1" in out
    assert not list((tmp_path / ".slmesh").glob("run*")) and not (tmp_path / ".slmesh" / "split.json").exists()
    write_csv(data, rows_for({"general": 200, "finance": 80, "health": 12}))
    assert command([data, *MODELS, "--no-serve"], deps()) == 1
    assert "domain `health` has" in capsys.readouterr().out
    write_csv(data, rows_for({"general": 60, "finance": 50, "health": 50}))
    assert command([data, *MODELS, "--no-serve"], deps()) == 1
    assert "at least 200 are needed" in capsys.readouterr().out


def test_a_big_download_needs_a_yes(tmp_path, capsys):
    data = examples(tmp_path)
    pulled = []
    kw = dict(cached=lambda t, *a: t != "ollama:fin-model", ollama_size=lambda n: 5 * 1024 ** 3,
              pull=lambda t, **k: pulled.append(t) or 0)
    assert command([data, *MODELS, "--no-serve"], deps(**kw)) == 1
    assert "without a yes" in capsys.readouterr().out and not pulled
    assert command([data, *MODELS, "--no-serve"], deps(**kw, interactive=True, ask=lambda q: "y")) == 0
    assert pulled == ["ollama:fin-model"]


# ---- the whole command -------------------------------------------------------------------------------------------------------------- #
def test_one_command_end_to_end_then_up_and_rollback(tmp_path, models, monkeypatch, capsys):
    data = examples(tmp_path)
    log, box = [], {}
    d = deps(log)
    assert command([data, *MODELS], d, lambda mesh, h, p: box.update(mesh=mesh)) == 0
    text = "\n".join(log)
    assert "ACCEPTED" in text and "reached the right model" in text and "wrongly sent to a specialist" in text
    assert "confusions between specialists" in text and "about 100 or more" in text and "routing only" in text
    cfg = tmp_path / "mesh.yaml"
    made = yaml.safe_load(cfg.read_text())
    assert made["auto"]["mode"] == "routing" and made["backends"]["server-health"]["base_url"] == "http://localhost:9999/v1"
    assert json.loads((tmp_path / "slmesh.lock").read_text())["auto"]["version"] == 1
    report = json.loads((tmp_path / ".slmesh" / "run1" / "report.json").read_text())
    assert report["split"]["guard"] >= 30 and report["guard_new"]["misroute"] <= 0.02
    assert report["test"]["right"] / report["test"]["n"] > 0.9

    asks = {"my loan interest and mortgage payment": ("node:finance", "from fin-model"),
            "fever and headache, should I see a doctor about medicine": ("node:health", "from med-model"),
            "a movie and a recipe for the holiday": ("node:general", "from gen-model:7b")}
    for q, want in asks.items():
        trace, _ = box["mesh"].run(q)
        assert (trace.route, trace.answer) == want

    # `slmesh up` from another folder loads the deployed version
    monkeypatch.chdir(tmp_path.parent)
    up = {}

    class A:
        config, host, port = str(cfg), "127.0.0.1", 0
    monkeypatch.setattr(cli, "_preflight_note", lambda c: None)
    assert cli._up(A, deps(), lambda mesh, h, p: up.update(mesh=mesh)) == 0
    assert up["mesh"].planner.name == "auto" and up["mesh"].autoloop.routing
    assert up["mesh"].run("my loan interest and mortgage payment")[0].route == "node:finance"

    # a second version with a third specialist, then rollback: `up` follows the active version
    write_csv(data, rows_for({"general": 160, "finance": 80, "health": 80, "legal": 80}))
    assert command([data, *MODELS, "--specialist", "legal=law-model", "--no-serve"], deps()) == 0
    q = "the court verdict on my tenant contract lawsuit"
    assert load_deployment(cfg, deps())[1].run(q)[0].route == "node:legal"
    assert cli.main(["rollback", str(cfg), "1"]) == 0
    s, mesh = load_deployment(cfg, deps())
    assert s.registry.active()["v"] == 1 and mesh.run(q)[0].route == "node:general"
    assert cli.main(["rollback", str(cfg), "9"]) == 2


def test_run_command_uses_the_deployment(tmp_path, models, capsys, monkeypatch):
    data = examples(tmp_path)
    assert command([data, *MODELS, "--no-serve"], deps()) == 0
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    assert cli.main(["run", "mesh.yaml", "my loan interest and mortgage payment"]) == 0
    assert json.loads(capsys.readouterr().out)["route"] == "node:finance"


def test_up_before_any_deployment_says_so(tmp_path, capsys):
    p = tmp_path / "mesh.yaml"
    write_mesh(p, mesh_text("g", {"finance": "f"}))
    assert cli.main(["run", str(p), "hi"]) == 1
    assert "nothing is deployed" in capsys.readouterr().out and not (tmp_path / ".slmesh").exists()


def test_a_router_that_fails_the_guard_is_not_deployed(tmp_path, models):
    # the "specialist" rows are the same kind of text as the general ones: nothing can tell them apart
    rows = rows_for({"general": 300})
    for r in rows[:100]:
        r["domain"] = "finance"
    data = write_csv(tmp_path / "examples.csv", rows)
    log = []
    assert command([data, "--general", "g", "--specialist", "finance=f"], deps(log), lambda *a: pytest.fail("served")) == 1
    assert "REJECTED" in "\n".join(log) and "nothing is deployed" in "\n".join(log)
    assert not (tmp_path / ".slmesh" / "registry.json").exists()
    decisions = [json.loads(x) for x in (tmp_path / ".slmesh" / "decisions.jsonl").read_text().splitlines()]
    assert decisions[-1]["accepted"] is False
    # nothing was deployed, so corrected data gets a new split and can go live
    examples(tmp_path)
    assert command([data, "--general", "g", "--specialist", "finance=f", "--specialist", "health=h", "--no-serve"], deps()) == 0
    kept = json.loads((tmp_path / ".slmesh" / "split.json").read_text())
    assert not any("item general" in r["text"] and r["domain"] == "finance" for r in kept["guard"])


def test_a_router_that_takes_too_much_general_traffic_is_rejected(tmp_path, models, monkeypatch):
    from slmesh.autorun import routing

    data = examples(tmp_path)
    assert command([data, *MODELS, "--no-serve"], deps()) == 0
    real = routing.T.topic_models

    def greedy(*a, **k):  # the trained models, with a threshold that takes every request
        topics, thresholds, notes = real(*a, **k)
        return topics, {n: 0.0 for n in thresholds}, notes
    monkeypatch.setattr(routing.T, "topic_models", greedy)
    log = []
    assert command([tmp_path / "mesh.yaml", "--data", data, "--no-serve"], deps(log)) == 0
    assert "REJECTED" in "\n".join(log) and "off-task" in "\n".join(log) and "still version 1" in "\n".join(log)
    reg = json.loads((tmp_path / ".slmesh" / "registry.json").read_text())
    assert reg["active"] == 1 and len(reg["versions"]) == 1


def test_a_new_run_keeps_the_guard_and_a_removed_specialist_falls_to_general(tmp_path, models):
    data = examples(tmp_path)
    assert command([data, *MODELS, "--no-serve"], deps()) == 0
    split_path = tmp_path / ".slmesh" / "split.json"
    old = json.loads(split_path.read_text())
    write_csv(data, rows_for({"general": 160, "finance": 80, "health": 80}) + rows_for({"finance": 40}, seed=9, tag="more"))
    command([data, *MODELS, "--no-serve"], deps())
    new = json.loads(split_path.read_text())
    assert new["guard"] == old["guard"] and new["test"] == old["test"] and len(new["train"]) > len(old["train"])
    write_csv(data, rows_for({"general": 160, "finance": 80}))
    log = []
    command([data, "--general", "gen-model:7b", "--specialist", "finance=fin-model", "--no-serve"], deps(log))
    assert "dropped from the saved split: health" in "\n".join(log)
    s, mesh = load_deployment(tmp_path / "mesh.yaml", deps(log))
    assert mesh.run("fever symptom doctor medicine")[0].route == "node:general"


# ---- feedback ----------------------------------------------------------------------------------------------------------------------- #
def test_feedback_with_a_domain_retrains_in_batches_and_is_guarded(tmp_path, models):
    data = examples(tmp_path)
    assert command([data, *MODELS, "--no-serve"], deps()) == 0
    cfg = tmp_path / "mesh.yaml"
    text = cfg.read_text().replace("min_new: 50", "min_new: 30")
    cfg.write_text(text)
    # spoil version 1 (its finance model is blinded), so that a retrained router can beat it
    s, mesh = load_deployment(cfg, deps())
    path = s.registry.active()["state"]["routers"]["fallback"]["topics"]["finance"]
    model = json.loads(open(path).read())
    model["coef"], model["intercept"] = [0.0] * len(model["coef"]), -10.0
    open(path, "w").write(json.dumps(model))
    s, mesh = load_deployment(cfg, deps())
    log = []
    loop = RoutingLoop(s, mesh, deps(log))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mesh))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(route, body):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}{route}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as e:
            return {"status": e.code, **json.loads(e.read())}
    try:
        first = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "loan mortgage invoice question"}]})
        assert first["slmesh"]["route"] == "node:general"
        rid = first["slmesh"]["request_id"]
        assert post("/v1/feedback", {"request_id": rid, "domain": "cooking"})["status"] == 400
        assert post("/v1/feedback", {"request_id": rid, "reward": 1.0})["status"] == 400
        assert post("/v1/feedback", {"request_id": rid, "domain": "Finance"}) == {"ok": True, "domain": "finance"}
        assert post("/v1/feedback", {"request_id": rid, "domain": "finance"})["status"] == 400  # once per request
        assert not loop.running and loop.last is None
        for r in rows_for({"finance": 29}, seed=5, tag="new"):
            got = post("/v1/chat/completions", {"messages": [{"role": "user", "content": r["text"]}]})
            post("/v1/feedback", {"request_id": got["slmesh"]["request_id"], "domain": "finance"})
        loop.join(300)
        assert loop.error is None and loop.last["accepted"] and loop.last["version"] == 2
        assert loop.last["split"]["train"] > json.loads((s.work / "run1" / "report.json").read_text())["split"]["train"]
        again = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "loan mortgage invoice question"}]})
        assert again["slmesh"]["route"] == "node:finance"
    finally:
        srv.shutdown()
        srv.server_close()
    # a restart remembers what has been used, and a round that does not beat the live router changes nothing
    s, mesh = load_deployment(cfg, deps())
    loop = RoutingLoop(s, mesh, deps(log))
    assert loop.used == 30 and not loop.notify()
    loop.retrain()
    assert loop.last["accepted"] is False and s.registry.load()["active"] == 2 and "REJECTED" in log[-1]


def test_part_of_the_feedback_judges_routers_and_never_trains_them(tmp_path):
    base = split([route_row(r["text"], r["domain"]) for r in rows_for({"general": 200, "finance": 100})], 0, min_guard=30, stratify="domain")
    path = tmp_path / "feedback.jsonl"
    rows = [route_row(r["text"], "finance") for r in rows_for({"legal": 100}, seed=3, tag="fb")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:50]))
    first = merge_feedback(base, path, 0.3)
    judged = {r["id"] for r in first["guard"] if r.get("feedback")}
    assert 5 <= len(judged) <= 25
    assert not judged & {r["id"] for r in first["train"] + first["dev"] + first["test"]}
    assert [r for r in first["guard"] if not r.get("feedback")] == base["guard"] and first["test"] == base["test"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:10]))  # more feedback, some of it repeated
    later = merge_feedback(base, path, 0.3)
    now = [r["id"] for r in later["guard"] if r.get("feedback")]
    assert judged <= set(now) and len(now) == len(set(now))
    assert not set(now) & {r["id"] for r in later["train"] + later["dev"]}
    assert merge_feedback(base, path)["guard"] == base["guard"]  # without a share (advanced mode) all of it trains
    # a training example that feedback repeats and keeps for the guard leaves training
    again = [r for r in base["train"] if int(r["id"], 16) % 1000 < 300][:1]
    path.write_text(json.dumps(route_row(again[0]["text"], again[0]["domain"])) + "\n")
    moved = merge_feedback(base, path, 0.3)
    assert again[0]["id"] not in {r["id"] for r in moved["train"]} and moved["guard"][-1]["id"] == again[0]["id"]


def test_feedback_about_a_new_kind_of_request_can_beat_a_router_that_was_perfect_on_its_guard(tmp_path, models):
    data = examples(tmp_path)
    log = []
    assert command([data, *MODELS, "--no-serve"], deps(log)) == 0
    first = json.loads((tmp_path / ".slmesh" / "run1" / "report.json").read_text())
    assert first["guard_new"]["right"] == first["guard_new"]["n"] and first["guard_from_feedback"] == 0
    new = [route_row(r["text"], "finance") for r in rows_for({"legal": 120}, seed=7, tag="kind")]
    (tmp_path / ".slmesh" / "feedback.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    s, mesh = load_deployment(tmp_path / "mesh.yaml", deps(log))
    loop = RoutingLoop(s, mesh, deps(log))
    loop.retrain()
    assert loop.error is None and loop.last["accepted"] and loop.last["version"] == 2
    assert loop.last["guard_from_feedback"] > 0 and loop.last["guard_new"]["right"] > loop.last["guard_live"]["right"]


def test_a_skill_file_is_sent_to_its_model_only_on_any_server(tmp_path, monkeypatch, capsys):
    seen = {}

    def chat(self, model, messages, **kw):
        seen[model] = messages
        return Completion(text="ok", latency_ms=1.0)
    monkeypatch.setattr(OllamaBackend, "chat", chat)
    monkeypatch.setattr(OpenAICompatBackend, "chat", chat)
    data = examples(tmp_path)
    (tmp_path / "skills").mkdir()
    health = tmp_path / "skills" / "health.md"
    health.write_text("---\nname: Health\ndescription: x\n---\nAlways name the source.\n")
    assert command([data, *MODELS, "--skill", f"health={health}", "--no-serve"], deps()) == 0
    cfg = yaml.safe_load((tmp_path / "mesh.yaml").read_text())
    assert cfg["nodes"]["health"]["skill"] == "skills/health.md" and "skill" not in cfg["nodes"]["finance"]
    s, mesh = load_deployment(tmp_path / "mesh.yaml", deps())
    mesh.run("fever symptom doctor medicine headache")  # health: the OpenAI-compatible server
    assert seen["med-model"] == [{"role": "system", "content": "Always name the source."},
                                 {"role": "user", "content": "fever symptom doctor medicine headache"}]
    mesh.run("invoice loan mortgage interest account")
    assert [m["role"] for m in seen["fin-model"]] == ["user"]
    locked = json.loads((tmp_path / "slmesh.lock").read_text())["nodes"]
    assert locked["health"]["skill_sha"] and "skill_sha" not in locked["finance"]
    capsys.readouterr()
    for bad in ([data, *MODELS, "--skill", "legal=" + str(health)], [data, *MODELS, "--skill", "health=" + str(tmp_path / "no.md")]):
        assert command([*bad, "--no-serve"], deps()) == 1
    out = capsys.readouterr().out
    assert "no model for `legal`" in out and "no such file" in out



def test_second_check_asks_only_about_requests_the_topic_models_leave(tmp_path, monkeypatch):
    asked = []

    def chat(self, model, messages, **kw):
        if messages[0]["content"].startswith("You sort messages"):
            asked.append(messages[-1]["content"])
            text = messages[-1]["content"]
            if "broken" in text:
                raise BackendError("server is down")
            return Completion("Finance." if "salary" in text else "I am not sure", 1.0)
        return Completion(f"from {model}", 1.0)
    monkeypatch.setattr(OllamaBackend, "chat", chat)
    monkeypatch.setattr(OpenAICompatBackend, "chat", chat)
    config = tmp_path / "mesh.yaml"
    write_mesh(config, mesh_text("gen-model:7b", parse_specialists(MODELS[3::2])))
    run_routing(config, examples(tmp_path), deps())
    cfg = yaml.safe_load(config.read_text())
    cfg["auto"]["second_check"] = {"node": "general", "about": {"finance": "money", "general": "hobbies"}}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    _, mesh = load_deployment(config, deps())

    def route(text):
        return mesh.planner.choose(Context(user_text=text)).split(":", 1)[1]

    assert route("loan mortgage interest account payment") == "finance" and not asked   # sure already: not asked
    assert route("my salary") == "finance" and len(asked) == 1                          # asked, and it named a specialist
    assert route("holiday recipe movie garden") == "general"                            # any other reply: general
    assert route("broken") == "general"                                                 # server error: general
    assert "finance = about money." in mesh.planner.live.system
    assert "general = anything else, including hobbies." in mesh.planner.live.system

    cfg["auto"]["second_check"]["about"] = {"astrology": "stars"}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ValueError, match="astrology"):
        load_deployment(config, deps())
