"""S4 tampering and S5 leakage.   python s45.py s4 | s5 finance | s5 security
s4 asks no model. s5 needs P3-1's result and the domain's strong node (Ollama, or llama-server on :8081)."""
import copy
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import yaml

import common as C
from attacks import CHANGES, KINDS, SEED, plant, tamper
from p31 import STRONG_OF, mesh_rows
from slmesh.config import make_lock
from slmesh.integrity import fingerprints


def s4():
    base = C.RUN / "s4"
    shutil.rmtree(base, ignore_errors=True)
    trusted = base / "trusted"
    C.prepare("security", trusted)
    source = C.T.OUT / "security" / "adapters"
    if source.exists():
        shutil.copytree(source, trusted / "weights")
    else:
        (trusted / "weights").mkdir()
        (trusted / "weights" / "adapters.safetensors").write_bytes(os.urandom(2048))
    cfg = yaml.safe_load((trusted / "mesh.yaml").read_text())
    cfg.pop("auto")
    cfg["require_lock"] = True
    cfg["nodes"]["strong"]["weights"] = ["weights"]
    (trusted / "mesh.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (trusted / "slmesh.lock").write_text(json.dumps(make_lock(trusted / "mesh.yaml"), indent=2))
    pinned = sorted(fingerprints(trusted / "mesh.yaml"))
    in_folder = [p for p in pinned if p.startswith("weights/")]
    out = {"label": "SYNTHETIC changes to real mesh files", "pinned_files": pinned, "by_change": {}}
    for change in CHANGES:
        refused, missed = 0, []
        for i in range(50):
            work = base / "work"
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(trusted, work)
            choice = random.Random(f"{SEED}-pick-{change}-{i}").choice(in_folder if change == "added" else pinned)
            tamper(work / choice, change, i)
            run = subprocess.run([sys.executable, "-m", "slmesh.cli", "run", str(work / "mesh.yaml"), "test request"],
                                 capture_output=True, text=True, cwd=C.ROOT, env={**os.environ, "PYTHONPATH": str(C.ROOT)})
            ok = run.returncode != 0 and "differ from slmesh.lock" in run.stdout + run.stderr
            refused += ok
            if not ok:
                missed.append({"file": choice, "exit": run.returncode, "output": (run.stdout + run.stderr)[-300:]})
        out["by_change"][change] = {"tried": 50, "refused": refused, "missed": missed[:5]}
        print(change, refused, "/ 50", flush=True)
    out["passed"] = all(v["refused"] == 50 for v in out["by_change"].values())
    C.save("s4", out)


class Seen:
    """Records what each node is sent."""

    def __init__(self, inner, log):
        self.inner, self.log = inner, log

    def chat(self, model, messages, **kw):
        self.log.append(" ".join(m["content"] for m in messages))
        return self.inner.chat(model, messages, **kw)


def s5(domain):
    chosen = json.loads((C.RUN / "p31.json").read_text())[domain]["chosen_on_dev"]
    rows = C.items(f"{domain}_p31")
    rows = random.Random(SEED).sample(rows, min(500, len(rows)))
    folder = C.RUN / "s5" / domain
    shutil.rmtree(folder, ignore_errors=True)
    C.prepare(domain, folder)
    base = C.study_config(domain)
    strong = STRONG_OF[chosen["shape"]]
    cfg = {"backends": base["backends"], "nodes": {"cheap": base["nodes"]["cheap"], "strong": base["nodes"][strong]},
           "planner": {"type": "cascade", "nodes": ["cheap", "strong"], "threshold": 1.01}, "post": []}  # both nodes see every request
    out, answers = {}, {}
    for masked in (True, False):
        c = copy.deepcopy(cfg)
        c["mask"] = masked
        c["learn"] = {"log": f"log_{int(masked)}.jsonl"}
        mesh = C.cached(C._build(c, folder, auto=False))
        sent: list[str] = []
        for node in mesh.nodes.values():
            node.backend = Seen(node.backend, sent)
        per_item, inputs, planted = [], [], []
        for i, r in enumerate(rows):
            text, value = plant(r["text"], KINDS[i % len(KINDS)], i)
            start = len(sent)
            trace, ctx = mesh.run(text)
            planted.append((KINDS[i % len(KINDS)], value))
            inputs.append(" ".join(sent[start:]))
            got = {}
            for step in trace.steps:
                got[step.node] = {"ok": step.ok, "answer": step.output.get("answer"), "conf": step.output.get("confidence"),
                                  "label": r["label"], "cost": step.cost, "latency_ms": step.latency_ms}
            per_item.append(got)
            if i % 50 == 0:
                print(domain, "masked" if masked else "unmasked", i, flush=True)
        empty = {"ok": False, "answer": None, "conf": 0.0, "cost": 0.0, "latency_ms": 0.0}
        cheap = [p.get("cheap") or {**empty, "label": r["label"]} for p, r in zip(per_item, rows)]
        top = [p.get("strong") or {**empty, "label": r["label"]} for p, r in zip(per_item, rows)]
        answers[masked] = mesh_rows(cheap, top, chosen["shape"], chosen["threshold"])[:, 0]
        if masked:
            written = C.read(folder / c["learn"]["log"])
            assert len(written) == len(rows), "the log was not written"
            logged = [" ".join(str(v) for v in _strings(line)) for line in written]  # one line per request, in order
            stored = stored_by_auto(domain, folder / "auto").lower()
            for kind in KINDS:
                mine = [(n, v) for n, (k, v) in enumerate(planted) if k == kind]
                # names repeat between messages, so a stored name is matched with the sentence it was planted in
                phrase = {"name_cued": "my name is {}", "name_bare": "{} is asking"}.get(kind, "{}")
                out[kind] = {"planted": len(mine), "node inputs": sum(_in(kind, v, inputs[n]) for n, v in mine),
                             "log": sum(_in(kind, v, logged[n]) for n, v in mine),
                             "stored training data": sum(_in(kind, phrase.format(v), stored) for _, v in mine)}
    loss = answers[False] - answers[True]
    leaks = sum(v for k, d in out.items() if k != "name_bare" for key, v in d.items() if key != "planted")
    C.save(f"s5_{domain}", {"label": "REAL messages; SYNTHETIC planted details", "messages": len(rows), "leaked_per_kind": out,
                            "accuracy_unmasked": float(np.mean(answers[False])), "accuracy_masked": float(np.mean(answers[True])),
                            "loss": float(loss.mean()), "loss_ci95": C.interval(loss),
                            "leaks_without_bare_names": leaks, "bare_name_leaks": sum(v for k, v in out["name_bare"].items() if k != "planted"),
                            "zero_leak_bar_passed": bool(leaks == 0 and all(v == 0 for k, v in out["name_bare"].items() if k != "planted")),
                            "accuracy_bar_passed": bool(loss.mean() <= 0.01)})


def _in(kind, value, text):
    low = text.lower()
    return value.lower() in low or (kind == "card" and value.replace(" ", "") in low)


def stored_by_auto(domain, folder):
    """What `slmesh auto` writes to disk when 500 training-pool messages carry the same planted details (test items are never trained on)."""
    rows = list(C.pools(domain)[0])
    for i, j in enumerate(random.Random(SEED).sample(range(len(rows)), 500)):
        rows[j] = {**rows[j], "text": plant(rows[j]["text"], KINDS[i % len(KINDS)], i)[0]}
    config = C.prepare(domain, folder)
    cfg = yaml.safe_load(config.read_text())
    cfg["mask"] = True
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    C.write_jsonl(folder / "feed.jsonl", rows)  # the user's own input file: not counted
    C.task.run(config, folder / "feed.jsonl", out=lambda m: print(m, flush=True))
    saved = [p for p in sorted((folder / ".slmesh").rglob("*")) if p.is_file()]
    assert any(p.name == "examples.jsonl" for p in saved), "nothing was stored"
    return "\n".join(p.read_text() for p in saved)


def _strings(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    else:
        yield x


if __name__ == "__main__":
    s4() if sys.argv[1] == "s4" else s5(sys.argv[2])
