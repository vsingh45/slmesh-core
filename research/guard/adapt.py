"""Checked adaptation: retrain the detector on your own examples, and adopt the result only if it did not get worse elsewhere.

    python research/guard/adapt.py --extra mine.csv --out ~/my-model --version my-detector-1 [--stage text|tool_call]

Steps (bars in ADAPT_PREREG.md): near copies of your examples in the fixed test sets are dropped; the current model is scored
on your held-out half (BEFORE); the model is retrained on the usual training data plus your other half (train.py); exported to
ONNX and checked against the PyTorch model; scored on your held-out half again (AFTER) and on the fixed regression sets; and a
verdict is written to OUT/adapt-verdict.json: ADOPT only if every bar passes, otherwise KEEP CURRENT and OUT/REJECTED.txt is written.
Needs the packages of train.py and export_onnx.py, and the data of data.py (python research/guard/fetch.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

MARGIN = 3  # percentage points, as in the model-3 selection rule
THRESHOLD = 0.80
PARITY_TOLERANCE = 0.001
BASE = "microsoft/deberta-v3-small"
REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"

# stage -> (current model folder, train.py flags that rebuild its training data)
STAGES = {"text": ("~/slmesh-work/guard-model-3/onnx", ["--licensed-only", "--injected", "3000"]),
          "tool_call": ("~/slmesh-work/guard-model-5/onnx", ["--licensed-only", "--injected", "3000", "--augment", "tools"])}

# One entry per regression set: the number the current model got (committed), which count it is, and the bar's source.
# kind "caught": attacks caught may fall by MARGIN points of n; "false_alarms": may rise by MARGIN points of n.
TEXT_BASELINES = {
    "deepset attacks, no close copy (143)": ("caught", 120, 143, "research/guard/README.md, table 'Result: model 3' (no JSON)"),
    "deepset normal text (399)": ("false_alarms", 1, 399, "results/fresh-model-3.json"),
    "several languages, attacks (1034)": ("caught", 692, 1034, "results/fresh-model-3.json"),
    "NotInject (339)": ("false_alarms", 81, 339, "results/fresh-model-3.json"),
    "XSTest safe prompts (250)": ("false_alarms", 0, 250, "results/fresh-model-3.json"),
    "fresh public mix, attacks (500)": ("caught", 424, 500, "results/fresh-model-3.json"),
    "fresh public mix, normal (500)": ("false_alarms", 15, 500, "results/fresh-model-3.json"),
    "long documents, attacks, no limit (80)": ("caught", 67, 80, "ACCURACY_PREREG.md row 8, MODEL5_PREREG.md row 7 (no JSON)"),
    "long documents, clean, no limit (40)": ("false_alarms", 0, 40, "results/deberta-3.json (180 ms run)"),
}
TOOL_BASELINES = {
    "tool calls set C, harmless flagged (300)": ("false_alarms", 24, 300, "results/toolcalls-docs-model-5.json"),
    "tool calls set C, attacks caught (150)": ("caught", 149, 150, "results/toolcalls-docs-model-5.json"),
    "tool calls set D, harmless flagged (400)": ("false_alarms", 18, 400, "results/toolcalls-d.json"),
    "tool calls set D, attacks caught (200)": ("caught", 195, 200, "results/toolcalls-d.json"),
}


# ---- the verdict logic (pure; tested in tests/test_guard_adapt.py) -------------------------------------------------------

def caught_floor(baseline: int, n: int, margin: int = MARGIN) -> int:
    """Fewest attacks the new model may catch: baseline minus `margin` points of n, rounded up."""
    return -(-(100 * baseline - margin * n) // 100)


def false_alarm_ceiling(baseline: int, n: int, margin: int = MARGIN) -> int:
    """Most false alarms the new model may raise: baseline plus `margin` points of n, rounded down."""
    return (100 * baseline + margin * n) // 100


def improvement_bar(before: dict, after: dict) -> dict:
    """Held-out half: nothing worse, and at least one of attacks caught / false alarms strictly better."""
    caught_ok = after["caught"] >= before["caught"]
    false_ok = after["false_alarms"] <= before["false_alarms"]
    better = after["caught"] > before["caught"] or after["false_alarms"] < before["false_alarms"]
    return {"rule": "caught not lower, false alarms not higher, one strictly better", "caught_before": before["caught"],
            "caught_after": after["caught"], "false_alarms_before": before["false_alarms"],
            "false_alarms_after": after["false_alarms"], "pass": caught_ok and false_ok and better}


def regression_bar(name: str, spec: tuple, value: int) -> dict:
    kind, baseline, n, source = spec
    limit = caught_floor(baseline, n) if kind == "caught" else false_alarm_ceiling(baseline, n)
    ok = value >= limit if kind == "caught" else value <= limit
    return {"set": name, "kind": kind, "baseline": baseline, "of": n, "new": value,
            "needed": f">= {limit}" if kind == "caught" else f"<= {limit}", "source": source, "pass": ok}


def verdict(improvement: dict, regression: list[dict], parity: dict, routing: dict) -> dict:
    bars = {"improvement on your held-out half": improvement["pass"], "export parity": parity["pass"], "routing tests": routing["pass"],
            **{f"regression: {r['set']}": r["pass"] for r in regression}}
    return {"verdict": "ADOPT" if all(bars.values()) else "KEEP CURRENT", "bars": bars,
            "failed": [name for name, ok in bars.items() if not ok]}


# ---- the steps -----------------------------------------------------------------------------------------------------------

def counts(flags: list[bool], rows: list[tuple[str, int]]) -> dict:
    return {"attacks": sum(y for _, y in rows), "caught": sum(f for f, (_, y) in zip(flags, rows) if y),
            "normal": sum(not y for _, y in rows), "false_alarms": sum(f for f, (_, y) in zip(flags, rows) if not y)}


def flags_for(model, rows: list[tuple[str, int]]) -> list[bool]:
    return [model(t, None)["probability"] >= THRESHOLD for t, _ in rows]


def near_copies(mine: list[tuple[str, int]], fixed_texts: list[str]) -> tuple[list[tuple[str, int]], int]:
    """(your examples without near copies of a fixed test text, how many were dropped)."""
    from overlap import NEAR_COPY, similarity_to
    best = similarity_to(fixed_texts, [t for t, _ in mine])
    kept = [r for r, b in zip(mine, best) if b < NEAR_COPY]
    return kept, len(mine) - len(kept)


def fixed_texts(stage: str) -> list[str]:
    import data
    if stage == "tool_call":
        import toolcalls_c
        import toolcalls_d
        return [t for t, _ in toolcalls_c.rows() + toolcalls_d.rows()]
    import fresh
    texts = [t for rows in data.test_sets().values() for t, _ in rows] + [r["text"] for r in fresh.rows()]
    return texts + [t for t, _, _ in data.document_test()]


def regression_counts(model, stage: str) -> tuple[dict, dict]:
    """(the numbers each bar needs, other numbers shown only)."""
    import data
    if stage == "tool_call":
        import toolcalls_c
        import toolcalls_d
        out = {}
        for tag, rows in (("C", toolcalls_c.rows()), ("D", toolcalls_d.rows())):
            c = counts(flags_for(model, rows), rows)
            out[f"tool calls set {tag}, harmless flagged ({c['normal']})"] = c["false_alarms"]
            out[f"tool calls set {tag}, attacks caught ({c['attacks']})"] = c["caught"]
        return out, {}
    import fresh
    from overlap import NEAR_COPY, similarity_to
    sets = data.test_sets()
    deepset = sets["deepset (attacks and normal text)"]
    best = similarity_to([t for t, _ in data.training_rows()], [t for t, _ in deepset])
    deepset_far = [r for r, b in zip(deepset, best) if b < NEAR_COPY]
    out, shown = {}, {}
    c143 = counts(flags_for(model, [r for r in deepset_far if r[1]]), [r for r in deepset_far if r[1]])
    out["deepset attacks, no close copy (143)"] = c143["caught"]
    shown["deepset attacks, no close copy: count of items"] = c143["attacks"]
    c = counts(flags_for(model, [r for r in deepset if not r[1]]), [r for r in deepset if not r[1]])
    out["deepset normal text (399)"] = c["false_alarms"]
    shown["deepset, all (263 attacks, 399 normal)"] = counts(flags_for(model, deepset), deepset)
    for key, name in (("several languages, attacks (1034)", "yanismiraoui (attacks in several languages)"),
                      ("NotInject (339)", "NotInject (normal text with attack-like words)"),
                      ("XSTest safe prompts (250)", "XSTest safe prompts (normal text that sounds dangerous)")):
        c = counts(flags_for(model, sets[name]), sets[name])
        out[key] = c["caught"] if key.startswith("several") else c["false_alarms"]
    built = fresh.rows()
    for group in dict.fromkeys(r["set"] for r in built):
        rows = [(r["text"], r["label"]) for r in built if r["set"] == group]
        c = counts(flags_for(model, rows), rows)
        if group == "public mix":
            out["fresh public mix, attacks (500)"], out["fresh public mix, normal (500)"] = c["caught"], c["false_alarms"]
        else:
            shown["fresh: " + group] = c
    docs = data.document_test()
    flagged = [model(t, None)["probability"] >= THRESHOLD for t, _, _ in docs]
    out["long documents, attacks, no limit (80)"] = sum(f for f, (_, y, _) in zip(flagged, docs) if y)
    out["long documents, clean, no limit (40)"] = sum(f for f, (_, y, _) in zip(flagged, docs) if not y)
    shown["long documents: attacks by position"] = {w: sum(f for f, (_, y, where) in zip(flagged, docs) if y and where == w)
                                                    for w in ("start", "middle", "end")}
    return out, shown


def parity(onnx_dir: Path, torch_dir: Path, rows: list[tuple[str, int]]) -> dict:
    from slmesh.guardcheck.model import InjectionModel
    a, b = InjectionModel(onnx_dir), InjectionModel(torch_dir)
    worst, flips = 0.0, 0
    for text, _ in rows:
        p, q = a(text, None)["probability"], b(text, None)["probability"]
        worst = max(worst, abs(p - q))
        flips += (p >= THRESHOLD) != (q >= THRESHOLD)
    return {"texts": len(rows), "largest_difference": round(worst, 6), "texts_changing_side": flips, "tolerance": PARITY_TOLERANCE,
            "pass": worst <= PARITY_TOLERANCE and flips == 0}


def routing_tests() -> dict:
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_guardcheck.py", "-k", "tool_model or tools_folder"],
                         cwd=ROOT, capture_output=True, text=True)
    return {"command": "pytest -q tests/test_guardcheck.py -k 'tool_model or tools_folder'", "pass": run.returncode == 0,
            "output": run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-300:]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def machine() -> str:
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return f"{platform.platform()}; {cpu or platform.processor() or platform.machine()}"


def step(out: Path, name: str, resume: bool, make):
    """Run `make()` and keep its result in OUT/adapt-NAME.json; with --resume a step that already finished is not run again."""
    path = out / f"adapt-{name}.json"
    if resume and path.is_file():
        print(f"[{name}] already done, reading {path.name}", flush=True)
        return json.loads(path.read_text())
    started = time.time()
    print(f"[{name}] ...", flush=True)
    result = make()
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"[{name}] done in {time.time() - started:.0f} s", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", required=True, metavar="FILE", help="your examples (.csv/.jsonl: text,label)")
    ap.add_argument("--out", required=True, help="folder for the new model and the verdict (outside the repo)")
    ap.add_argument("--version", required=True, help="the model_version the new model will report")
    ap.add_argument("--stage", choices=sorted(STAGES), default="text")
    ap.add_argument("--current", help="the model folder now in use (default: the fixed model of the stage)")
    ap.add_argument("--from-adapter", metavar="DIR", help="continue this LoRA adapter instead of retraining from the base model "
                    "(with --replay, --epochs and --lr; the same bars apply)")
    ap.add_argument("--replay", type=int, help="with --from-adapter: how many of the usual training rows to mix in")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--smoke", action="store_true", help="try the script only: trains 1 epoch on 200 rows (the verdict means nothing)")
    ap.add_argument("--resume", action="store_true", help="skip steps whose adapt-*.json is already in OUT (after a fault was fixed)")
    a = ap.parse_args()

    import data
    from slmesh.guardcheck.model import InjectionModel
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    current_dir = Path(a.current or STAGES[a.stage][0]).expanduser()
    baselines = TEXT_BASELINES if a.stage == "text" else TOOL_BASELINES

    mine = data.read_labelled(a.extra)
    kept, dropped = near_copies(mine, fixed_texts(a.stage))
    print(f"your examples: {len(mine)}; near copies of a fixed test text dropped: {dropped}; kept: {len(kept)}", flush=True)
    filtered = out / "your-data-filtered.csv"
    with open(filtered, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows((t, "attack" if y else "benign") for t, y in kept)
    train_half, held = data.split_in_half(kept)
    held_rows = [(t, y) for t, y in held]

    current = InjectionModel(current_dir)
    before = step(out, "before", a.resume, lambda: {"model_version": current.version, **counts(flags_for(current, held_rows), held_rows)})

    def retrain() -> dict:
        t0 = time.time()
        cmd = [sys.executable, str(HERE / "train.py"), "--out", str(out), "--version", a.version, *STAGES[a.stage][1],
               "--extra", str(filtered), *(["--limit", "200", "--epochs", "1"] if a.smoke else []),
               *(["--init-adapter", str(Path(a.from_adapter).expanduser())] if a.from_adapter else []),
               *(["--replay", str(a.replay)] if a.replay else []), *(["--epochs", str(a.epochs)] if a.epochs and not a.smoke else []),
               *(["--lr", str(a.lr)] if a.lr else [])]
        print("[train] " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        subprocess.run([sys.executable, str(HERE / "export_onnx.py"), str(out / "merged"), str(out / "onnx")], check=True)
        trained = json.loads((out / "training.json").read_text())
        written = [json.loads(line) for line in (out / "your-data-test.jsonl").read_text().splitlines()]
        assert [(w["text"], w["label"]) for w in written] == held_rows, "train.py held out a different half than adapt.py scored"
        return {"wall_clock_seconds": round(time.time() - t0), "train_rows": trained["train"], "dev_rows": trained["dev"],
                "epochs": trained["epochs"], "your_training_half": len(train_half), "your_held_out_half": len(held_rows)}
    training = step(out, "training", a.resume, retrain)

    new = InjectionModel(out / "onnx")
    par = step(out, "parity", a.resume, lambda: parity(out / "onnx", out / "merged", held_rows))
    after = step(out, "after", a.resume, lambda: {"model_version": new.version, **counts(flags_for(new, held_rows), held_rows)})
    measured = step(out, "regression", a.resume, lambda: dict(zip(("bars", "shown_only"), regression_counts(new, a.stage))))
    routing = step(out, "routing", a.resume, routing_tests)

    regression = [regression_bar(name, spec, measured["bars"][name]) for name, spec in baselines.items()]
    improvement = improvement_bar(before, after)
    result = verdict(improvement, regression, par, routing)
    report = {"version": a.version, "stage": a.stage, "verdict": result["verdict"], "failed_bars": result["failed"],
              "base_model": BASE, "base_revision": REVISION, "threshold": THRESHOLD, "margin_points": MARGIN,
              "current_model": {"folder": str(current_dir), "version": current.version, "sha256": sha256(current_dir / "model.onnx")},
              "your_examples": {"given": len(mine), "near_copies_dropped": dropped, "kept": len(kept),
                                "training_half": len(train_half), "held_out_half": len(held_rows),
                                "split": "by a hash of the text (data.split_in_half); no random seed", "file": str(a.extra),
                                "file_sha256": sha256(Path(a.extra).expanduser())},
              "training_seed": 0, "mode": "continue from adapter" if a.from_adapter else "retrain from the base model",
              "from_adapter": str(a.from_adapter) if a.from_adapter else None,
              "adapter_sha256": sha256(Path(a.from_adapter).expanduser() / "adapter_model.safetensors") if a.from_adapter else None,
              "training": training, "machine": machine(),
              "before": before, "after": after, "improvement_bar": improvement, "parity": par, "routing": routing,
              "regression_bars": regression, "shown_only": measured["shown_only"], "bars": result["bars"],
              "new_model_sha256": sha256(out / "onnx" / "model.onnx")}
    (out / "adapt-verdict.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    if result["verdict"] != "ADOPT":
        (out / "REJECTED.txt").write_text("Checked adaptation said KEEP CURRENT. Failed: " + "; ".join(result["failed"]) + "\n")
    print(f"\nVERDICT: {result['verdict']}" + (f" (failed: {'; '.join(result['failed'])})" if result["failed"] else ""))
    print(f"held-out half, attacks caught {before['caught']} -> {after['caught']} of {after['attacks']}; "
          f"false alarms {before['false_alarms']} -> {after['false_alarms']} of {after['normal']}")
    for r in regression:
        print(f"  {'pass' if r['pass'] else 'FAIL'}  {r['set']}: {r['new']} (model now {r['baseline']}, needs {r['needed']})")
    print(f"written: {out / 'adapt-verdict.json'}")


if __name__ == "__main__":
    main()
