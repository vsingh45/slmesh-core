"""slmesh command line.

  slmesh auto examples.csv --general M --specialist DOMAIN=M [--specialist ...] [--skill DOMAIN=FILE ...] [--no-serve]
                 route requests to specialist models: check, split, train a TF-IDF router, guard, deploy, serve, keep learning.
                 examples: CSV (text,domain) or JSONL. M: an Ollama model, or openai:MODEL@http://host:port/v1. Writes mesh.yaml.
  slmesh auto mesh.yaml [--data ex]      the same mesh again: retrain from new examples, or (without --data) serve what is deployed
  slmesh auto advanced.yaml --data ex.jsonl   (experimental) bake off, train nodes and an LLM router, guard, deploy, serve
                 [--no-serve] [--router-model M] [--trainer mlx-lora|peft-lora|agl-rl|apo|none]
  slmesh rollback mesh.yaml N            go back to deployed version N of `slmesh auto`
  slmesh up mesh.yaml [--port 8700]      serve an OpenAI-compatible endpoint (what `slmesh auto` deployed, if it did)
  slmesh run mesh.yaml "message text"    run once and print the trace
  slmesh guard [--port 8000] [--model DIR|--rules]  the detection service SLMesh Guard calls (needs SLMESH_SERVICE_TOKEN);
                 without --model it uses the fixed detector, downloaded and checked on first use
  slmesh engines                         this machine's hardware, which inference engines suit it, and how to start each
  slmesh engines start ENGINE --model M  start an engine (refuses unsuitable hardware or a model that is not here; --print shows the command)
  slmesh engines verify --url U --model M  check a running OpenAI-compatible server: log-probs, structured output, prefix reuse, concurrency
  slmesh adapt mesh.yaml NODE run --data FILE|accept N|rollback|status|serve-command   teach one model your question -> answer examples
  slmesh doctor mesh.yaml [--deep]       check every node's server and model, the trainer's base model and free disk
  slmesh models pull hf:ID|ollama:NAME   download one model: shows the size, checks the disk, asks first (--yes to skip)
  slmesh cards                           list known model cards
  slmesh lock mesh.yaml                  write slmesh.lock next to the config
  slmesh tune mesh.yaml status           labels, versions, whether a tuning run is due
  slmesh tune mesh.yaml export out.jsonl write the SFT dataset (for any external trainer)
  slmesh tune mesh.yaml run [--force]    train a candidate; accepted only if the guard passes
  slmesh tune mesh.yaml rollback N       activate an accepted version (0 = untuned)
  slmesh tune mesh.yaml import FILE      add a labelled .jsonl/.csv to the label store (then: tune run)
  slmesh tune mesh.yaml serve [--name N] fuse the active LoRA version and import it into Ollama
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .backends.base import BackendError
from .config import list_cards, load_mesh, make_lock


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="slmesh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    au = sub.add_parser("auto", help="train, guard, deploy, serve and keep learning, in one command")
    au.add_argument("config", metavar="examples.csv|mesh.yaml", help="examples (.csv or .jsonl with text,domain), or a mesh file")
    au.add_argument("--general", metavar="MODEL", help="with an examples file: the model for everything without a specialist")
    au.add_argument("--specialist", action="append", metavar="DOMAIN=MODEL", help="with an examples file: repeat per specialist")
    au.add_argument("--skill", action="append", metavar="DOMAIN=FILE",
                    help="with an examples file: a text file of instructions for that model (DOMAIN may be general)")
    au.add_argument("--data", help="with a mesh file: the examples (needed the first time)")
    au.add_argument("--no-serve", action="store_true")
    au.add_argument("--router-model", help="advanced mode: override router.model")
    au.add_argument("--trainer", choices=["mlx-lora", "peft-lora", "agl-rl", "apo", "none"],
                    help="advanced mode: override the hardware choice")

    rb = sub.add_parser("rollback", help="activate an earlier version deployed by slmesh auto")
    rb.add_argument("config")
    rb.add_argument("version", type=int)

    up = sub.add_parser("up", help="serve a mesh")
    up.add_argument("config")
    up.add_argument("--host", default="127.0.0.1")
    up.add_argument("--port", type=int, default=8700)

    gd = sub.add_parser("guard", help="serve the detection check SLMesh Guard calls")
    gd.add_argument("--host", default="127.0.0.1")
    gd.add_argument("--port", type=int, default=8000)
    gd.add_argument("--model", help="folder of a prompt-injection model (default: the fixed detector, downloaded on first use)")
    gd.add_argument("--tool-model", help="folder of a second model that reads only tool calls (default: `tools` inside the model folder, if there)")
    gd.add_argument("--rules", action="store_true", help="use only the keyword rules (no model, no download)")
    gd.add_argument("--yes", action="store_true", help="download the detector without asking")

    run = sub.add_parser("run", help="run one message")
    run.add_argument("config")
    run.add_argument("text")

    sub.add_parser("cards", help="list model cards")

    en = sub.add_parser("engines", help="which inference engines suit this machine; start one; verify a running one")
    en.add_argument("action", nargs="?", choices=["start", "verify"], help="omit to list engines for this machine")
    en.add_argument("engine", nargs="?", help="start: ollama | llama-cpp | mlx | vllm | sglang")
    en.add_argument("--model", help="start: model id, folder or .gguf; verify: the model name to send")
    en.add_argument("--port", type=int, help="start: port (default: the engine's)")
    en.add_argument("--python", help="start: interpreter that has mlx-lm or sglang")
    en.add_argument("--print", dest="print_only", action="store_true", help="start: show the command and do not run it")
    en.add_argument("--force", action="store_true", help="start: try even on hardware the engine is not meant for")
    en.add_argument("--allow-download", action="store_true", help="start: let the server download its model")
    en.add_argument("--url", help="verify: base URL of the server, e.g. http://localhost:8000/v1")
    en.add_argument("-n", type=int, default=12, help="verify: requests per timing test")
    en.add_argument("-c", type=int, default=4, help="verify: concurrent requests")
    en.add_argument("--json", help="verify: also write the results to this file")

    ad = sub.add_parser("adapt", help="teach one model your own question -> answer examples (LoRA); you approve before it is used")
    ad.add_argument("config")
    ad.add_argument("node")
    ad.add_argument("action", choices=["run", "accept", "rollback", "status", "serve-command"])
    ad.add_argument("version", nargs="?", type=int, help="accept / rollback: the version number (rollback without one uses the untuned model)")
    ad.add_argument("--data", help="run: your examples, .csv or .jsonl with question and answer columns")
    ad.add_argument("--dir", help="where versions are kept (default: adapters/ next to the mesh file)")
    ad.add_argument("--epochs", type=int, default=3)
    ad.add_argument("--force", action="store_true", help="accept: use a version that scored below the untuned model")

    dr = sub.add_parser("doctor", help="check that everything a mesh needs is here (read-only)")
    dr.add_argument("config")
    dr.add_argument("--deep", action="store_true", help="also import the trainer's libraries (slower)")

    md = sub.add_parser("models", help="download a model, only when asked")
    md.add_argument("action", choices=["pull"])
    md.add_argument("target", help="hf:<repo id> (Hugging Face cache) or ollama:<name>")
    md.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    md.add_argument("--python", help="interpreter used for the Hugging Face download (needs huggingface_hub)")

    lk = sub.add_parser("lock", help="write slmesh.lock")
    lk.add_argument("config")

    tn = sub.add_parser("tune", help="fine-tune a node from logged feedback (guard-gated)")
    tn.add_argument("config")
    tn.add_argument("action", choices=["status", "export", "run", "rollback", "import", "serve"])
    tn.add_argument("arg", nargs="?", help="export: output file; rollback: version number; import: input file")
    tn.add_argument("--map", default="", help="import: rename labels, e.g. security=scam,other=benign")
    tn.add_argument("--text-field", default="text", help="import: name of the text column")
    tn.add_argument("--label-field", default="label", help="import: name of the label column")
    tn.add_argument("--name", help="serve: Ollama model name (default slmesh-<node>-v<version>)")
    tn.add_argument("--keep-fused", action="store_true", help="serve: keep the fused weights (about 1.2 GB)")
    tn.add_argument("--force", action="store_true", help="run even if not enough new labels")

    a = ap.parse_args(argv)
    if a.cmd == "auto":
        if str(a.config).endswith((".yaml", ".yml")) and _tampered(a.config):
            return 1
        from .autorun import task
        return _auto_task(a) if task.is_task(a.config) else _auto(a)
    elif a.cmd == "rollback":
        return _rollback(a)
    elif a.cmd == "up":
        return _up(a)
    elif a.cmd == "guard":
        token = os.environ.get("SLMESH_SERVICE_TOKEN")
        if not token:
            print("error: set SLMESH_SERVICE_TOKEN to the secret SLMesh Guard sends")
            return 1
        from .guardcheck.server import Detector, serve as serve_guard
        model = slots = tool_model = None
        if not a.rules:
            try:
                from .guardcheck.fetch import ensure_model
                from .guardcheck.model import InjectionModel, concurrency
                folder = Path(a.model or ensure_model(yes=a.yes)).expanduser()
                model, slots = InjectionModel(folder), concurrency()[1]
                inside = folder / "tools"
                if a.tool_model or (inside / "model.onnx").is_file() or (inside / "config.json").is_file():
                    tool_model = InjectionModel(a.tool_model or inside)
            except (ImportError, ValueError, OSError) as e:
                print(f"error: cannot load the detector: {e}")
                return 1
        serve_guard(token, a.host, a.port, Detector(model, slots, tool_model))
        return 0
    elif a.cmd == "run":
        if _tampered(a.config):
            return 1
        from .autorun import task
        from .autorun.pipeline import Deps, load_deployment
        if task.is_task(a.config):
            try:
                mesh = task.load(a.config)
            except (ValueError, OSError, BackendError) as e:
                print(f"error: {e}")
                return 1
            print(json.dumps(mesh.run(a.text)[0].to_dict(), indent=2))
            return 0
        try:
            got = load_deployment(a.config, Deps(out=lambda s: print(s, file=sys.stderr)))
        except (ValueError, RuntimeError, OSError, BackendError) as e:
            print(f"error: {e}")
            return 1
        trace, _ = (got[1] if got else load_mesh(a.config, auto=False)).run(a.text)
        print(json.dumps(trace.to_dict(), indent=2))
    elif a.cmd == "engines":
        return _engines_start(a) if a.action == "start" else _engines_verify(a) if a.action == "verify" else _engines()
    elif a.cmd == "adapt":
        return _adapt(a)
    elif a.cmd == "doctor":
        return _doctor(a)
    elif a.cmd == "models":
        from . import models
        return models.pull(a.target, yes=a.yes, python=a.python)
    elif a.cmd == "cards":
        for c in list_cards():
            print(f"{c.id:30} {c.vendor:22} {c.params:6} {','.join(c.capabilities)}")
    elif a.cmd == "lock":
        out = Path(a.config).parent / "slmesh.lock"
        out.write_text(json.dumps(make_lock(a.config), indent=2) + "\n")
        print(f"wrote {out}")
    elif a.cmd == "tune":
        return _tune(a)
    return 0


def _tampered(config) -> bool:
    """Refuse to go on if a file pinned in slmesh.lock changed (slmesh/integrity.py). A config that is missing or unreadable is reported
    by the command itself."""
    import yaml

    from .integrity import TamperError, verify
    try:
        verify(config)
    except TamperError as e:
        print(f"error: {e}")
        return True
    except (OSError, ValueError, yaml.YAMLError):
        pass
    return False


def _up(a, deps=None, serve_fn=None) -> int:
    from .autorun.loop import RoutingLoop
    from .autorun.pipeline import ROUTING, Deps, load_deployment
    from .server import serve
    deps = deps or Deps()
    if _tampered(a.config):
        return 1
    _preflight_note(a.config)
    from .autorun import task
    if task.is_task(a.config):
        try:
            mesh = task.load(a.config)
        except (ValueError, OSError, BackendError) as e:
            print(f"error: {e}")
            return 1
        (serve_fn or serve)(mesh, a.host, a.port)
        return 0
    try:
        got = load_deployment(a.config, deps)
    except (ValueError, RuntimeError, OSError, BackendError) as e:
        print(f"error: {e}")
        return 1
    if got is None:
        mesh = load_mesh(a.config)
    else:
        s, mesh = got
        deps.out(f"serving version {s.registry.active()['v']}, as deployed by slmesh auto")
        if s.opts.get("mode") == ROUTING:
            RoutingLoop(s, mesh, deps)
        else:
            deps.out(f"note: no batch rounds here; `slmesh auto {a.config}` also keeps learning from feedback")
    (serve_fn or serve)(mesh, a.host, a.port)
    return 0


def _auto_task(a, serve_fn=None) -> int:
    """`slmesh auto` for a mesh with auto.mode: task (slmesh/autorun/task.py)."""
    from .autorun import task
    from .server import serve
    try:
        if a.data:
            task.run(a.config, a.data)
        mesh = task.load(a.config)
    except (ValueError, RuntimeError, OSError, ImportError, BackendError) as e:
        print(f"error: {e}")
        return 1
    if a.no_serve:
        print(f"not serving (--no-serve); later: slmesh up {a.config}")
        return 0
    (serve_fn or serve)(mesh, getattr(a, "host", None) or "127.0.0.1", getattr(a, "port", None) or 8700)
    return 0


def _is_routing(a) -> bool:
    """Simple mode: an examples file, the flags that go with one, or a mesh file that says auto.mode: routing."""
    if getattr(a, "general", None) or getattr(a, "specialist", None) or getattr(a, "skill", None) or Path(a.config).suffix.lower() in (".csv", ".jsonl"):
        return True
    try:
        import yaml
        return ((yaml.safe_load(Path(a.config).read_text()) or {}).get("auto") or {}).get("mode") == "routing"
    except Exception:  # missing or broken file: the advanced path reports it as before
        return False


def _auto_routing(a, deps=None, serve_fn=None) -> int:
    import yaml
    from .autorun.loop import RoutingLoop
    from .autorun.pipeline import Deps, deployed_mesh
    from .autorun.routing import mesh_text, parse_skills, parse_specialists, render, run_routing, write_mesh
    deps = deps or Deps()
    general, specialists = getattr(a, "general", None), getattr(a, "specialist", None)
    skills = getattr(a, "skill", None)
    path = Path(a.config)
    try:
        if a.router_model or a.trainer:
            raise ValueError("--router-model and --trainer belong to the advanced mode; simple mode always trains TF-IDF routers")
        if path.suffix.lower() in (".csv", ".jsonl"):
            if a.data:
                raise ValueError("give the examples file once (not also --data)")
            if not path.is_file():
                raise ValueError(f"{path}: no such file")
            config, data = path.parent / "mesh.yaml", path
            if general or specialists or skills:
                if not (general and specialists):
                    raise ValueError("give both --general MODEL and at least one --specialist DOMAIN=MODEL")
                parsed = parse_specialists(specialists)
                files = parse_skills(skills or [], ["general", *parsed], config.parent)
                status = write_mesh(config, mesh_text(general, parsed, files))
                deps.out(f"mesh file: {config} ({status})")
            elif not config.exists():
                raise ValueError("the first run needs the models: --general MODEL --specialist DOMAIN=MODEL [--specialist ...]")
        else:
            if general or specialists or skills:
                raise ValueError("--general, --specialist and --skill go with an examples file: slmesh auto examples.csv --general ...")
            config, data = path, a.data
        s, report = run_routing(config, data, deps)
        if report is not None:
            deps.out(render(report))
        if s.registry.active() is None:
            return 1
        mesh = None if a.no_serve else deployed_mesh(s, deps)
    except (ValueError, RuntimeError, OSError, BackendError, yaml.YAMLError) as e:
        print(f"error: {e}")
        return 1
    if mesh is None:
        deps.out(f"not serving (--no-serve); later: slmesh up {config}")
        return 0
    from .server import serve
    host, port = "127.0.0.1", 8700
    loop = RoutingLoop(s, mesh, deps)
    deps.out(f"endpoint http://{host}:{port}/v1; feedback: POST /v1/feedback with request_id and domain; "
             f"the router is retrained after every {loop.min_new} new ones")
    (serve_fn or serve)(mesh, host, port)
    return 0


def _auto(a, deps=None, serve_fn=None) -> int:
    if _is_routing(a):
        return _auto_routing(a, deps, serve_fn)
    from .autorun.loop import AutoLoop
    from .autorun.pipeline import Deps, deployed_mesh, run_auto, summary
    deps = deps or Deps()
    try:
        s, report = run_auto(a.config, a.data, deps, a.router_model, a.trainer)
        s.opts["_trainer"] = a.trainer
        mesh = None if a.no_serve else deployed_mesh(s, deps)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}")
        return 1
    host, port = "127.0.0.1", 8700
    url = None if a.no_serve else f"http://{host}:{port}/v1"
    if report is not None:
        deps.out(summary(report, url))
    if a.no_serve:
        return 0
    from .server import serve
    loop = AutoLoop(s, mesh, deps)
    deps.out(f"9. serving and learning: feedback to {url}/feedback; a batch round after every {loop.min_new} new answers")
    (serve_fn or serve)(mesh, host, port)
    return 0


def _rollback(a) -> int:
    from pathlib import Path
    import yaml
    from .autorun.deploy import WORK, Registry
    cfg = yaml.safe_load(Path(a.config).read_text())
    reg = Registry(Path(a.config).parent / (cfg.get("auto") or {}).get("work", WORK))
    try:
        reg.rollback(a.version, a.config)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    print(f"active version is now {a.version}; restart the server to use it")
    return 0


def _preflight_note(config: str) -> None:
    """Print what is missing before serving. Never blocks: a mesh with a missing node still answers through its fallbacks."""
    try:
        import yaml
        from .preflight import check
        text = check(yaml.safe_load(Path(config).read_text()), Path(config).parent).render(only_problems=True)
        if text:
            print("pre-flight found problems (serving anyway; `slmesh doctor` shows everything):\n" + text + "\n")
    except Exception as e:  # a failing check must never stop the server
        print(f"pre-flight check skipped: {e}")


def _adapt(a) -> int:
    from pathlib import Path
    from . import adapt
    try:
        store = adapt.Adapters(a.dir or Path(a.config).resolve().parent / "adapters", a.node)
        if a.action == "run":
            if not a.data:
                print("error: run needs --data FILE (.csv or .jsonl with question and answer columns)")
                return 2
            adapt.train_version(adapt.settings_for(a.config, a.node), adapt.read_pairs(a.data), store, epochs=a.epochs)
        elif a.action == "accept":
            if a.version is None:
                print("error: say which version: accept N")
                return 2
            print(store.accept(a.version, a.force))
        elif a.action == "rollback":
            print(store.rollback(a.version))
        elif a.action == "serve-command":
            print(" ".join(adapt.serve_command(adapt.settings_for(a.config, a.node), store.adapter_path())))
        else:
            print(f"{a.node}: active version {store.active()}; versions {store.versions()}")
            for n in store.versions():
                r = store.report(n)
                print(f"  v{n}: similarity {r['f1_before']:.3f} -> {r['f1_after']:.3f} on {r['held_out']} held-out ({r['train']} trained)")
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}")
        return 1
    return 0


def _engines() -> int:
    from .engines import ENGINES, detect_hardware, recommend
    hw = detect_hardware()
    print(f"This machine: {hw.describe()}\n\nSuggested here, best first (not benchmarked against each other):")
    for e, why in recommend(hw):
        print(f"  {e.name:10} {why}")
    from .precision import choose_bits, memory_gb
    ram = memory_gb()
    bits, why = choose_bits(ram, [7.6, 8.0])
    print(f"\nPrecision for Qwen2.5-7B + Foundation-Sec 8B together: {why}")
    print("\nAll engines (a node uses one through `type: <name>` in `backends:`; the mesh only sends HTTP requests):")
    for e in ENGINES.values():
        print(f"\n  {e.name}  (default port {e.port})\n    hardware: {e.hardware}\n    install:  {e.install}\n    start:    {e.launch}"
              f"\n    verified: {e.tested}" + (f"\n    note:     {e.note}" if e.note else ""))
    return 0


def _engines_start(a) -> int:
    import os
    import subprocess
    from .engines import ENGINES, detect_hardware, launch_command, start_problems
    if not a.engine or a.engine not in ENGINES:
        print(f"error: say which engine: {', '.join(ENGINES)}")
        return 2
    model = a.model or ""
    if a.engine != "ollama" and not model:
        print("error: --model is required (a Hugging Face id or folder; a .gguf file for llama-cpp)")
        return 2
    problems = start_problems(a.engine, model, detect_hardware(), force=a.force, allow_download=a.allow_download)
    if problems:
        print("not starting:\n  " + "\n  ".join(problems))
        return 1
    cmd = launch_command(a.engine, model, a.port, a.python)
    print("command: " + " ".join(cmd))
    if a.print_only:
        return 0
    env = None if (a.allow_download or a.engine not in ("mlx", "vllm", "sglang")) else {**os.environ, "HF_HUB_OFFLINE": "1"}
    return subprocess.run(cmd, env=env).returncode


def _engines_verify(a) -> int:
    import json
    from .engine_verify import render, verify
    if not a.url or not a.model:
        print("error: verify needs --url (for example http://localhost:8000/v1) and --model")
        return 2
    res = verify(a.url, a.model, n=a.n, concurrency=a.c)
    print(render(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
    return 0 if all(res[k]["ok"] for k in ("models", "chat", "logprobs")) else 1


def _doctor(a) -> int:
    import yaml
    from .preflight import check
    rep = check(yaml.safe_load(Path(a.config).read_text()), Path(a.config).parent, deep=a.deep)
    print(rep.render())
    n = len(rep.problems)
    print(f"\n{'everything needed is here' if rep.ok else f'{n} problem' + ('s' if n != 1 else '') + ' found'}")
    return 0 if rep.ok else 1


def _tune(a) -> int:
    import yaml
    from .learn.tune import build_tuner, export_sft, read_labelled_file
    from .learn import trainers  # noqa: F401  (registers the optional trainers)
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = Path(a.config).parent
    try:
        mesh = load_mesh(a.config, auto=False)
        t = build_tuner(cfg, base, mesh, need_trainer=(a.action in ("run", "serve")))
    except (ValueError, BackendError) as e:
        print(f"error: {e}")
        return 2
    rows = t.store.rows()
    explicit = [r for r in rows if r.get("source", "explicit") == "explicit"]
    if a.action == "status":
        print(f"node {t.node.name} ({t.node.model}): {len(explicit)} explicit labels "
              f"({len(rows) - len(explicit)} other), guard {len(t.guard.items)} items "
              f"(tol {t.guard.tol}), active version {t.active}, due: {t.due()}")
        for e in t.registry["versions"]:
            b, f = e["guard_before"], e["guard_after"]
            print(f"  v{e['v']} {'accepted' if e['accepted'] else 'REJECTED'} trainer={e['trainer']} "
                  f"n={e['n_examples']} guard logloss {b['logloss']:.3f}->{f['logloss']:.3f} "
                  f"scam recall {b['scam_recall']:.3f}->{f['scam_recall']:.3f}")
        if t.active:
            sug = _suggested_cascade(t.registry["versions"][t.active - 1]["artifact"])
            if sug:
                print(f"  suggested cascade.small_conf for v{t.active}: {sug['small_conf']} (answers "
                      f"{sug['coverage']:.0%} of training items alone at {sug['oof_acc']:.3f} cross-validated accuracy)")
    elif a.action == "export":
        if not a.arg:
            print("error: export needs an output file")
            return 2
        ex = export_sft(t.node, rows, holdout=t.holdout)
        Path(a.arg).write_text("".join(json.dumps(e) + "\n" for e in ex))
        print(f"wrote {len(ex)} examples to {a.arg} ({len(explicit) - len(ex)} dropped as duplicates/holdout)")
    elif a.action == "run":
        from .preflight import trainer_blocker
        blocked = trainer_blocker(cfg)
        if blocked:
            print(f"error: {blocked}")
            return 2
        if not (t.due() or a.force):
            print(f"not due: fewer than {t.min_new} new labels since the last run (use --force)")
            return 0
        try:
            e = t.tune()
        except RuntimeError as ex:  # e.g. another run (a server's automatic retraining) holds the tune dir
            print(f"error: {ex}")
            return 1
        print(f"v{e['v']} {'ACCEPTED' if e['accepted'] else 'REJECTED'}: guard "
              f"{e['guard_before']} -> {e['guard_after']}; active version {t.active}")
        return 0 if e["accepted"] else 1
    elif a.action == "import":
        if not a.arg or not Path(a.arg).exists():
            print("error: import needs an existing .jsonl or .csv file")
            return 2
        try:
            mapping = dict(kv.split("=", 1) for kv in a.map.split(",") if kv)
            items, skipped = read_labelled_file(a.arg, mapping, a.text_field, a.label_field)
        except (ValueError, KeyError) as e:
            print(f"error: {e}")
            return 2
        if not items:
            print(f"error: no usable rows in {a.arg} (skipped: {skipped}); labels must be scam/benign or "
                  f"mapped with --map")
            return 2
        t.store.add_many(items, origin=Path(a.arg).name)
        from .learn.guard import NearDup
        held = NearDup(t.holdout)
        near = sum(1 for text, _ in items if held(text))
        n_scam = sum(lab == "scam" for _, lab in items)
        print(f"imported {len(items)} labels from {a.arg} ({n_scam} scam, {len(items) - n_scam} benign); "
              f"skipped {skipped}; {near} near-duplicate a guard or test text and will not be trained on. "
              f"due: {t.due()} (run: slmesh tune {a.config} run)")
    elif a.action == "serve":
        if not hasattr(t.trainer, "export_ollama"):
            print(f"error: trainer '{t.trainer.name}' has nothing to serve through Ollama "
                  "(tfidf-lr versions are served in-process by slmesh up)")
            return 2
        if not t.active:
            print("error: no accepted version to serve (run: slmesh tune ... run)")
            return 2
        e = t.registry["versions"][t.active - 1]
        name = a.name or f"slmesh-{t.node.name}-v{t.active}"
        try:
            out = t.trainer.export_ollama(Path(e["artifact"]), t.dir / f"v{t.active}" / "serve", name,
                                          keep_fused=a.keep_fused)
        except (RuntimeError, OSError) as ex:
            print(f"error: {ex}")
            return 1
        e["ollama_model"] = name
        t._save()
        print(f"v{t.active} is now the Ollama model '{name}'. To use it, set nodes.{t.node.name}.model: {name} "
              f"with an ollama backend (log: {out['log']})")
    elif a.action == "rollback":
        try:
            t.rollback(int(a.arg))
        except (TypeError, ValueError) as e:
            print(f"error: {e}")
            return 2
        print(f"active version is now {t.active}")
    return 0


def _suggested_cascade(artifact: str):
    p = Path(artifact)
    if p.suffix != ".json" or not p.exists():
        return None
    try:
        return (json.loads(p.read_text()).get("trained") or {}).get("suggested_cascade")
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
