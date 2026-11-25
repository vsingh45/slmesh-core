"""slmesh command line.

  slmesh up mesh.yaml [--port 8700]      serve an OpenAI-compatible endpoint
  slmesh run mesh.yaml "message text"    run once and print the trace
  slmesh engines                         this machine's hardware, which inference engines suit it, and how to start each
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
from pathlib import Path

from .config import list_cards, load_mesh, make_lock


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="slmesh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up", help="serve a mesh")
    up.add_argument("config")
    up.add_argument("--host", default="127.0.0.1")
    up.add_argument("--port", type=int, default=8700)

    run = sub.add_parser("run", help="run one message")
    run.add_argument("config")
    run.add_argument("text")

    sub.add_parser("cards", help="list model cards")

    sub.add_parser("engines", help="which inference engines suit this machine")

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
    if a.cmd == "up":
        from .server import serve
        _preflight_note(a.config)
        serve(load_mesh(a.config), a.host, a.port)
    elif a.cmd == "run":
        trace, _ = load_mesh(a.config, auto=False).run(a.text)
        print(json.dumps(trace.to_dict(), indent=2))
    elif a.cmd == "engines":
        return _engines()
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


def _engines() -> int:
    from .engines import ENGINES, detect_hardware, recommend
    hw = detect_hardware()
    print(f"This machine: {hw.describe()}\n\nSuggested here, best first (not benchmarked against each other):")
    for e, why in recommend(hw):
        print(f"  {e.name:10} {why}")
    print("\nAll engines (a node uses one through `type: <name>` in `backends:`; the mesh only sends HTTP requests):")
    for e in ENGINES.values():
        print(f"\n  {e.name}  (default port {e.port})\n    hardware: {e.hardware}\n    install:  {e.install}\n    start:    {e.launch}"
              f"\n    verified: {e.tested}" + (f"\n    note:     {e.note}" if e.note else ""))
    return 0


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
    from .backends.base import BackendError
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
