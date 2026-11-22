"""Opt-in automatic retraining (learn.tune.auto) with the full-retrain tfidf-lr trainer."""
import json

import pytest

from slmesh.config import build_mesh
from slmesh.learn.tune import LabelStore

SCAM = "urgent verify account prize claim link now {i}"
BENIGN = "lunch meeting tomorrow with team agenda {i}"
GUARD = ([{"text": f"winner reward bank verify claim wire {i}", "label": "scam"} for i in range(40)]
         + [{"text": f"see you dinner tonight family movie {i}", "label": "benign"} for i in range(60)])


def cfg(auto=True, trainer=None, online=False, min_new=20):
    c = {"backends": {"lr": {"type": "tfidf-lr", "path": "m.json"}},
         "nodes": {"classify": {"model": "tfidf", "backend": "lr", "adapter": "tfidf_lr", "card": "tfidf-lr"}},
         "planner": "fixed:small", "post": [],
         "learn": {"labels": "labels.jsonl",
                   "tune": {"node": "classify", "dir": "tune", "guard": "guard.jsonl", "min_new": min_new,
                            "trainer": trainer or {"type": "tfidf-lr"}, "auto": auto}}}
    if online:
        c["learn"]["tfidf"] = {"backend": "lr", "guard": "guard.jsonl"}
    return c


@pytest.fixture
def base(tmp_path):
    # Untuned model: knows one word and says p(scam) = 0.5 for everything.
    (tmp_path / "m.json").write_text(json.dumps({
        "type": "tfidf-lr", "classes": ["benign", "scam"], "ngram_range": [1, 1], "lowercase": True,
        "sublinear_tf": True, "token_pattern": r"(?u)\b\w\w+\b", "vocab": {"verify": 0},
        "idf": [1.0], "coef": [0.0], "intercept": 0.0}))
    (tmp_path / "guard.jsonl").write_text("".join(json.dumps(r) + "\n" for r in GUARD))
    return tmp_path


def feed(mesh, n=20, flip=False):
    for i in range(n):
        scam = i % 2 == 0
        trace, ctx = mesh.run((SCAM if scam else BENIGN).format(i=i))
        mesh.feedback(ctx, trace, label=("benign" if scam else "scam") if flip else ("scam" if scam else "benign"))


def test_auto_retrains_in_background_and_serves_accepted_version(base):
    pytest.importorskip("sklearn")
    mesh = build_mesh(cfg(), base_dir=base)
    node = mesh.nodes["classify"]
    untuned = node.backend
    feed(mesh, 19)
    assert not mesh.auto.running and mesh.auto.last is None  # not due yet
    feed(mesh, 1)
    mesh.auto.join(timeout=60)
    e = mesh.auto.last
    assert e is not None and e["accepted"] and mesh.auto.tuner.active == 1
    assert node.backend is not untuned
    assert node.backend.prob_positive("dinner tonight with family") < 0.5
    assert node.backend.prob_positive("verify your prize claim") > 0.5
    # a restart serves the active version straight away
    again = build_mesh(cfg(), base_dir=base)
    assert again.nodes["classify"].backend.prob_positive("dinner tonight with family") < 0.5


def test_rejected_candidate_leaves_live_model_unchanged(base):
    pytest.importorskip("sklearn")
    mesh = build_mesh(cfg(), base_dir=base)
    untuned = mesh.nodes["classify"].backend
    feed(mesh, 20, flip=True)  # every label wrong: the guard must refuse
    mesh.auto.join(timeout=60)
    assert mesh.auto.last is not None and not mesh.auto.last["accepted"]
    assert mesh.auto.tuner.active == 0 and mesh.nodes["classify"].backend is untuned


def test_off_by_default_but_accepted_version_is_still_served(base):
    pytest.importorskip("sklearn")
    on = build_mesh(cfg(), base_dir=base)
    feed(on, 20)
    on.auto.join(timeout=60)
    assert on.auto.tuner.active == 1
    off = build_mesh(cfg(auto=False), base_dir=base)
    assert off.auto is None
    assert off.nodes["classify"].backend.prob_positive("dinner tonight with family") < 0.5
    feed(off, 20)  # labels are stored, nothing retrains
    assert len(LabelStore(base / "labels.jsonl").rows()) == 40


def test_failed_run_is_reported_not_raised(base):
    pytest.importorskip("sklearn")
    mesh = build_mesh(cfg(), base_dir=base)
    for i in range(20):  # only one class: training cannot run
        trace, ctx = mesh.run(SCAM.format(i=i))
        mesh.feedback(ctx, trace, label="scam")
    mesh.auto.join(timeout=60)
    assert mesh.auto.error and "each class" in mesh.auto.error and mesh.auto.tuner.active == 0
    trace, ctx = mesh.run(BENIGN.format(i=0))
    mesh.feedback(ctx, trace, label="benign")
    assert not mesh.auto.running  # no retry on every new label after a failure
    feed(mesh, 19)                # 20 new labels since the failure, both classes: it tries again
    mesh.auto.join(timeout=60)
    assert mesh.auto.error is None and mesh.auto.last is not None


def test_auto_refuses_trainers_that_cannot_serve_and_online_conflict(base):
    with pytest.raises(ValueError, match="cannot"):
        build_mesh(cfg(trainer={"type": "mlx-lora", "model": "x"}), base_dir=base)
    with pytest.raises(ValueError, match="pick one"):
        build_mesh(cfg(online=True), base_dir=base)


def test_label_store_tolerates_a_half_written_last_line(tmp_path):
    p = tmp_path / "labels.jsonl"
    p.write_text(json.dumps({"text": "a", "label": "scam"}) + "\n" + '{"text": "b", "lab')
    assert [r["text"] for r in LabelStore(p).rows()] == ["a"]
    p.write_text('{"broken\n' + json.dumps({"text": "a", "label": "scam"}) + "\n")
    with pytest.raises(json.JSONDecodeError):
        LabelStore(p).rows()


def test_train_once_from_a_users_file(base):
    """S3: import a labelled file, train once, and a restarted mesh serves the result."""
    pytest.importorskip("sklearn")
    import yaml
    from slmesh.cli import main
    (base / "mesh.yaml").write_text(yaml.safe_dump(cfg(auto=False)))
    (base / "mine.jsonl").write_text("\n".join(
        json.dumps({"text": (SCAM if i % 2 == 0 else BENIGN).format(i=i),
                    "label": "security" if i % 2 == 0 else "other"}) for i in range(30)))
    assert main(["tune", str(base / "mesh.yaml"), "import", str(base / "mine.jsonl"),
                 "--map", "security=scam,other=benign"]) == 0
    assert main(["tune", str(base / "mesh.yaml"), "run"]) == 0  # accepted
    served = build_mesh(cfg(auto=False), base_dir=base).nodes["classify"].backend
    assert served.prob_positive("dinner tonight with family") < 0.5


def test_suggest_threshold_picks_smallest_t_reaching_target():
    from slmesh.learn.trainers.tfidf_full import suggest_threshold
    # 8 confident right, 2 unsure wrong: accuracy reaches 1.0 once the unsure ones are excluded
    p = [0.95] * 4 + [0.05] * 4 + [0.55, 0.45]
    y = [1] * 4 + [0] * 4 + [0, 1]
    s = suggest_threshold(p, y, target_acc=0.995)
    assert s["small_conf"] == 0.56 and s["coverage"] == 0.8 and s["oof_acc"] == 1.0
    assert suggest_threshold([0.9, 0.1], [0, 1]) is None  # confidently wrong: no threshold works


def test_status_shows_suggested_cascade_threshold(base, capsys):
    pytest.importorskip("sklearn")
    import yaml
    from slmesh.cli import main
    mesh = build_mesh(cfg(), base_dir=base)
    feed(mesh, 20)
    mesh.auto.join(timeout=60)
    art = json.loads(open(mesh.auto.last["artifact"]).read())
    assert art["trained"]["suggested_cascade"]["small_conf"] >= 0.5
    (base / "mesh.yaml").write_text(yaml.safe_dump(cfg(auto=False)))
    assert main(["tune", str(base / "mesh.yaml"), "status"]) == 0
    assert "suggested cascade.small_conf for v1" in capsys.readouterr().out


# --- regressions from the S2 review (2026-11-22) ------------------------------------------------- #

def test_cli_rollback_is_served_and_not_undone_by_the_server(base):
    pytest.importorskip("sklearn")
    import yaml
    from slmesh.cli import main
    mesh = build_mesh(cfg(), base_dir=base)
    untuned = mesh.nodes["classify"].backend
    feed(mesh, 20)
    mesh.auto.join(timeout=60)
    assert mesh.auto.tuner.active == 1
    (base / "mesh.yaml").write_text(yaml.safe_dump(cfg()))
    assert main(["tune", str(base / "mesh.yaml"), "rollback", "0"]) == 0  # another process, same registry
    feed(mesh, 1)                                                        # next feedback notices it
    assert mesh.nodes["classify"].backend is untuned
    assert json.loads((base / "tune" / "registry.json").read_text())["active"] == 0
    feed(mesh, 19)                       # the next automatic run keeps v1's entry and its own
    mesh.auto.join(timeout=60)
    reg = json.loads((base / "tune" / "registry.json").read_text())
    assert [e["v"] for e in reg["versions"]] == [1, 2]


def test_only_one_tuning_run_per_tune_dir(base):
    mesh = build_mesh(cfg(auto=False), base_dir=base)
    from slmesh.learn.tune import build_tuner
    t1 = build_tuner(cfg(auto=False), base, mesh)
    t2 = build_tuner(cfg(auto=False), base, mesh)
    with t1._exclusive():
        with pytest.raises(RuntimeError, match="already using"):
            t2.tune()


def test_registry_save_is_atomic(base, monkeypatch):
    mesh = build_mesh(cfg(auto=False), base_dir=base)
    from slmesh.learn.tune import build_tuner
    import slmesh.learn.tune as tune_mod
    t = build_tuner(cfg(auto=False), base, mesh)
    t._save()
    good = (base / "tune" / "registry.json").read_text()

    def boom(src, dst):
        raise OSError("crash during save")
    monkeypatch.setattr(tune_mod.os, "replace", boom)
    t.registry["active"] = 99
    with pytest.raises(OSError):
        t._save()
    assert (base / "tune" / "registry.json").read_text() == good  # the old file is intact


def test_auto_with_a_non_serving_trainer_still_allows_cli_commands(base, capsys):
    import yaml
    from slmesh.cli import main
    bad = cfg(trainer={"type": "mlx-lora", "model": "x"})
    with pytest.raises(ValueError, match="cannot"):
        build_mesh(bad, base_dir=base)               # slmesh up refuses, with a clear message
    (base / "mesh.yaml").write_text(yaml.safe_dump(bad))
    assert main(["tune", str(base / "mesh.yaml"), "status"]) == 0   # but the CLI still works
    assert main(["run", str(base / "mesh.yaml"), "hello"]) == 0


def test_label_count_is_incremental_and_ignores_a_partial_line(tmp_path):
    p = tmp_path / "labels.jsonl"
    s = LabelStore(p)
    assert s.count() == 0
    s.add("a", "scam")
    s.add("b", "benign")
    assert s.count() == 2
    with open(p, "a") as f:
        f.write('{"text": "c", "lab')            # still being written
    assert s.count() == 2
    with open(p, "a") as f:
        f.write('el": "scam"}\n')
    assert s.count() == 3 == len(s.rows())


def test_repeated_feedback_for_one_request_gets_400_not_a_crash(base):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from slmesh.server import make_handler
    mesh = build_mesh(cfg(auto=False), base_dir=base)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mesh))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    def post(path, body):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code
    try:
        req = urllib.request.Request(url + "/chat/completions",
                                     json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     {"Content-Type": "application/json"})
        rid = json.loads(urllib.request.urlopen(req).read())["id"].split("-", 1)[1]
        assert post("/feedback", {"request_id": rid, "label": "benign"}) == 200
        assert post("/feedback", {"request_id": rid, "label": "benign"}) == 400
    finally:
        srv.shutdown()
