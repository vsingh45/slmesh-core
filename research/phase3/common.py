"""Shared by the Phase 3 run scripts (research/PHASE3_PREREG.md; interpretations in RUN_NOTES.md). Items, the meshes under test, a disk cache
of model replies (temperature 0: one reply per exact request), the bootstrap. P3_DRY=1 replaces every language model by a stub and every test
item by a training-pool row, to check the scripts without producing any result."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]

import build_templates as B  # noqa: E402
import tune_small as T  # noqa: E402
from slmesh.autorun import task  # noqa: E402
from slmesh.backends.base import BackendError, Completion  # noqa: E402
from slmesh.backends.tfidf_multi import TfidfMultiBackend, train  # noqa: E402
from slmesh.config import build_mesh  # noqa: E402

DRY = os.environ.get("P3_DRY") == "1"
WORK = Path.home() / "slmesh-work"
RUN = WORK / "phase3" / ("dry" if DRY else "run")
DOMAINS = ("finance", "security", "sam")
WEIGHT = 0.3
read = lambda p: [json.loads(line) for line in open(p) if line.strip()]
norm = lambda t: " ".join(t.lower().split())


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def save(name: str, obj) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"saved {RUN / name}.json", flush=True)


# ---- items ------------------------------------------------------------------------------------------------------------------------- #
def pools(domain: str):
    """(training rows without the 300 dev rows, the dev rows with ids). The dev row numbers must equal the committed ones."""
    rows, dev, numbers = T.split(domain)
    committed = [int(x) for x in (HERE / "items" / f"{domain}_dev.txt").read_text().split()]
    assert numbers == committed, f"{domain}: dev rows differ from the committed list"
    return rows, [{"id": f"dev-{n}", **r} for n, r in zip(numbers, dev)]


def _cve_rows() -> dict:
    import glob
    out = {}
    for f in sorted(glob.glob(str(WORK / "l16-data/nvd/fresh_cves/*.json"))) + sorted(glob.glob(str(WORK / "phase3/nvd/*.json"))):
        for r in json.load(open(f)):
            out.setdefault(r["id"], {"id": r["id"], "text": r["description"], "label": r["cwe"], "published": r["published"][:10]})
    return out


def items(name: str) -> list[dict]:
    """A frozen list of research/phase3/items/ as {id, text, label[, published]}, in the file's order."""
    domain = name.split("_")[0]
    ids = (HERE / "items" / f"{name}.txt").read_text().split()
    if DRY:
        rows = pools(domain)[0]
        pick = random.Random(name).sample(rows, min(len(ids), 120))
        return [{"id": f"dry-{i}", "published": f"2026-{7 + i // 40:02d}-{1 + i % 28:02d}", **r} for i, r in enumerate(pick)]
    if domain == "finance":
        table = {r["id"]: r for r in read(ROOT / "research/data/banking77_v1/multiclass_test.jsonl")}
    elif domain == "security":
        table = _cve_rows()
    else:
        table = {r["key"]: {"id": r["key"], **r} for r in B.licence_rows()}
    out = [{k: table[i][k] for k in ("id", "text", "label", "published") if k in table[i]} for i in ids]
    assert len(out) == len(ids)
    return out


def spare_cwe89() -> list[dict]:
    """All CWE-89 CVEs of May-Dec 2025 that are unused and not in P3-1b (the registration says 694)."""
    if DRY:
        return [{"id": f"dry89-{i}", **r} for i, r in enumerate([r for r in pools("security")[0] if r["label"] == "CWE-89"][:40])]
    import test_items
    used = set((HERE / "items" / "security_p31b.txt").read_text().split())
    out = [{"id": r["id"], "text": r["description"], "label": r["cwe"]} for r in test_items.cves()
           if "2025-05-01" <= r["published"][:10] <= "2025-12-31" and r["id"] not in used and r["cwe"] == "CWE-89"]
    assert len(out) == 694, f"expected 694 spare CWE-89, got {len(out)}"
    return out


# ---- replies ------------------------------------------------------------------------------------------------------------------------ #
class Cached:
    """Any chat backend with a disk cache. A server error is retried; if it stays and is not about the prompt's length, the run stops (a
    server that is down must never be scored as a wrong answer)."""
    tables: dict = {}

    def __init__(self, inner, name: str):
        self.inner = inner
        self.path = RUN / "replies" / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path not in Cached.tables:
            table = {}
            if self.path.exists():
                for line in open(self.path):
                    try:
                        r = json.loads(line)
                        table[r["key"]] = r
                    except json.JSONDecodeError:  # a line cut off by a crash
                        pass
            Cached.tables[self.path] = table
        self.table = Cached.tables[self.path]

    def chat(self, model, messages, **kw):
        key = hashlib.sha256(json.dumps([model, messages, kw], sort_keys=True).encode()).hexdigest()
        r = self.table.get(key)
        if r is None:
            if DRY:
                line = random.Random(key).choice([x for x in messages[-1]["content"].splitlines() if x.startswith("- ")] or ["- x"])
                r = {"key": key, "text": line.split()[1].rstrip(":"), "latency_ms": 1.0}
            else:
                r = {"key": key, **self._ask(model, messages, kw)}
            self.table[key] = r
            with open(self.path, "a") as f:
                f.write(json.dumps(r) + "\n")
        if "error" in r:
            raise BackendError(r["error"])
        return Completion(text=r["text"], latency_ms=r["latency_ms"])

    def _ask(self, model, messages, kw) -> dict:
        for attempt in range(5):
            try:
                c = self.inner.chat(model, messages, **kw)
                return {"text": c.text, "latency_ms": c.latency_ms}
            except Exception as e:  # noqa: BLE001
                why = str(e)
                if "context" in why.lower() and "exceed" in why.lower():
                    return {"error": why[:300], "text": "", "latency_ms": 0.0}
                print(f"server error (try {attempt + 1}): {why[:200]}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise SystemExit(f"the model server does not answer: {why[:300]}")


def cached(mesh):
    """Put the cache around every language-model backend of a mesh."""
    for node in mesh.nodes.values():
        if not isinstance(node.backend, (TfidfMultiBackend, Cached)):
            node.backend = Cached(node.backend, node.model.replace(":", "_").replace("/", "_"))
    return mesh


_build = build_mesh
task.build_mesh = lambda *a, **kw: cached(_build(*a, **kw))  # `slmesh auto` task mode asks through the same cache


# ---- meshes ------------------------------------------------------------------------------------------------------------------------- #
def template(domain: str) -> dict:
    return yaml.safe_load((ROOT / "examples" / domain / "mesh.yaml").read_text())


def prepare(domain: str, folder: Path, rows: list[dict] | None = None) -> Path:
    """The template as a mesh folder whose cheap node and shortlist are built from `rows` (default: training pool without dev rows)."""
    rows = pools(domain)[0] if rows is None else rows
    (folder / "data").mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "data" / "examples.jsonl", rows)
    if not (folder / "data" / "cheap.json").exists():
        (folder / "data" / "cheap.json").write_text(json.dumps(train(rows)))
    if domain == "security":
        shutil.copy(ROOT / "slmesh/data/cwe.json", folder / "data" / "definitions.json")
        shutil.copy(ROOT / "examples/security/shortlist.txt", folder / "shortlist.txt")
    (folder / "mesh.yaml").write_text(yaml.safe_dump(template(domain), sort_keys=False))
    return folder / "mesh.yaml"


def study_config(domain: str) -> dict:
    """The template plus the extra nodes of P3-1: strong_all (no shortlist ranking) and, in security, Qwen2.5-7B on the same prompt."""
    cfg = template(domain)
    strong = cfg["nodes"]["strong"]
    cfg["nodes"]["strong_all"] = {**copy.deepcopy(strong), "shortlist": {**strong["shortlist"], "rank": False}}
    if domain == "security":
        cfg["backends"]["ollama"] = {"type": "ollama", "base_url": "http://localhost:11434", "think": False, "num_ctx": 4096}
        cfg["nodes"]["qwen"] = {**copy.deepcopy(strong), "backend": "ollama", "model": "qwen2.5:7b-instruct", "card": "qwen2.5-7b-instruct"}
    return cfg


def study_mesh(domain: str):
    folder = RUN / "mesh" / domain
    prepare(domain, folder)
    return cached(_build(study_config(domain), folder, auto=False))


def server_memory_mb() -> float:
    """Resident memory of the model servers (llama-server and Ollama's runner) right now."""
    out = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True).stdout
    return sum(int(l.split()[0]) for l in out.splitlines() if "llama-server" in l or "ollama runner" in l or "llama runner" in l) / 1024


def collect(mesh, node: str, rows: list[dict], domain: str, tag: str) -> list[dict]:
    """One answer per item, saved as it goes; a rerun continues where it stopped."""
    path = RUN / "answers" / f"{domain}__{node}__{tag}.jsonl"
    done = {r["id"]: r for r in read(path)} if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = 0.0
    with open(path, "a") as f:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            res = task._ask(mesh, node, row["text"])
            r = {"id": row["id"], "label": row["label"], "answer": res.output.get("answer"), "conf": res.output.get("confidence"),
                 "ok": res.ok, "error": res.error, "latency_ms": res.latency_ms, "cost": mesh.nodes[node].card.cost_units, "raw": res.raw[-300:]}
            done[row["id"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if node != "cheap" and (i % 20 == 0):
                peak = max(peak, server_memory_mb())
                print(f"{time.strftime('%H:%M')} {domain} {node} {tag} {i + 1}/{len(rows)}", flush=True)
    if peak:
        (path.with_suffix(".mem")).write_text(f"{peak:.0f}\n")
    return [done[r["id"]] for r in rows]


def answers(domain: str, node: str, tag: str, rows: list[dict]) -> list[dict]:
    table = {r["id"]: r for r in read(RUN / "answers" / f"{domain}__{node}__{tag}.jsonl")}
    return [table[r["id"]] for r in rows]


def right(r: dict) -> bool:
    return bool(r["ok"]) and str(r["answer"]).strip().lower() == r["label"].lower()


# ---- statistics --------------------------------------------------------------------------------------------------------------------- #
def interval(diff, resamples: int = 10000, seed: int = 0) -> list[float]:
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def mcnemar(a, b) -> float:
    """Exact two-sided test on the items where two systems differ."""
    from math import comb
    x, y = sum(i and not j for i, j in zip(a, b)), sum(j and not i for i, j in zip(a, b))
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
