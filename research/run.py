"""SLMesh routing experiments.

  python research/run.py --exp all                 # simulated models, all experiments
  python research/run.py --exp E1 --mesh examples/link-checker/mesh.yaml   # real models

E1  Static comparison: fixed routes vs rules cascade vs learned router.
E2  Cascade threshold sweep: the cost / miss-rate frontier of the rules planner.
E3  Feedback noise: how robust is the learned router to noisy implicit rewards?
E4  Drift: (a) a new scam style appears; (b) a node is swapped for a weaker version.
    Does a router trained before the change go stale?

Simulated runs test router behaviour under ASSUMED model skills (see
slmesh/backends/simulated.py). They are not evidence about real model quality.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from research.metrics import mean_std, summarize  # noqa: E402
from slmesh.backends.simulated import ASSUMED_PROFILES, DEFAULT_PROFILES, SimProfile  # noqa: E402
from slmesh.config import build_mesh, read_jsonl  # noqa: E402
from slmesh.learn.rewards import RewardConfig, explicit_reward  # noqa: E402
from slmesh.planner.learned import LinUCBPlanner  # noqa: E402
from slmesh.planner.post import PostClassPlanner  # noqa: E402

DATA = ROOT / "research" / "data" / "linkcheck_v0.jsonl"
SEEDS = [42, 7, 99]

# Skills for the "novel" scam style (category override in the simulator).
NOVEL_SKILL_ASSUMED = {"qwen3-0.6b": 0.35, "foundation-sec-8b-instruct": 0.62, "big-generalist": 0.90}
# Measured on real models (n=16 novel items, wide CIs); big-generalist = local qwen2.5:7b-instruct.
NOVEL_SKILL_MEASURED = {"qwen3-0.6b": 0.50, "foundation-sec-8b-instruct": 0.94, "big-generalist": 1.00}
PROFILE_SET = {"profiles": "measured"}  # set from --profiles


def sim_cfg(data_path: Path) -> dict:
    return {
        "backends": {"sim": {"type": "simulated", "oracle": str(data_path)}},
        "nodes": {
            "classify": {"model": "qwen3-0.6b", "backend": "sim", "adapter": "classifier"},
            "security": {"model": "foundation-sec-8b-instruct", "backend": "sim", "adapter": "security"},
            "escalate": {"model": "big-generalist", "backend": "sim", "adapter": "generalist"},
        },
        "post": [],  # experiments measure judging only
    }


def install_profiles(mesh) -> None:
    """Give the shared simulated backend profiles with novel-category skills."""
    be = mesh.nodes["classify"].backend
    if not hasattr(be, "profiles"):
        return
    assumed = PROFILE_SET["profiles"] == "assumed"
    profs = copy.deepcopy(ASSUMED_PROFILES if assumed else DEFAULT_PROFILES)
    for m, s in (NOVEL_SKILL_ASSUMED if assumed else NOVEL_SKILL_MEASURED).items():
        profs[m].skill["novel"] = s
    be.profiles = profs


class CachedBackend:
    """Research-only wrapper for REAL backends. Models run at temperature 0, so the
    same (model, messages) always gives the same answer; arms that share a node call
    reuse it instead of re-running the model. The first call's latency is kept."""

    def __init__(self, inner, store: dict, path: Path):
        self.inner, self.store, self.path = inner, store, path

    def chat(self, model, messages, **kw):
        from slmesh.backends.base import Completion
        parts = [model, messages, kw.get("stop"), kw.get("max_tokens")]
        if kw.get("logprobs"):  # logprob calls are cached apart from plain calls (keeps old keys unchanged)
            parts.append(["logprobs", kw["logprobs"]])
        if kw.get("temperature") or kw.get("seed") is not None:  # keeps greedy-run cache keys unchanged
            parts += [kw.get("temperature"), kw.get("seed")]
        key = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        if key not in self.store:
            c = self.inner.chat(model, messages, **kw)
            self.store[key] = {"text": c.text, "latency_ms": c.latency_ms}
            if c.logprobs is not None:
                self.store[key]["logprobs"] = c.logprobs
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": key, "model": model, **self.store[key]}) + "\n")
        v = self.store[key]
        return Completion(text=v["text"], latency_ms=v["latency_ms"], logprobs=v.get("logprobs"))


CACHE: dict = {}  # set in main() for real runs: {"store": {...}, "path": Path}


def load_cache(path: Path) -> dict:
    store = {}
    if path.exists():
        for l in path.read_text().splitlines():
            r = json.loads(l)
            store[r["key"]] = {k: r[k] for k in ("text", "latency_ms", "logprobs") if k in r}
    return store


def make(cfg_base: dict, base_dir: Path, seed: int, planner, cascade: dict | None = None):
    cfg = copy.deepcopy(cfg_base)
    if cascade:
        cfg["cascade"] = cascade
    mesh = build_mesh(cfg, base_dir, seed=seed, planner_override=planner)
    install_profiles(mesh)
    if CACHE:
        wrapped: dict = {}
        for node in mesh.nodes.values():
            if not getattr(node.backend, "cacheable", True):
                continue  # e.g. tfidf-lr: instant and deterministic
            wrapped.setdefault(id(node.backend), CachedBackend(node.backend, CACHE["store"], CACHE["path"]))
            node.backend = wrapped[id(node.backend)]
    return mesh


def stream(items: list[dict], epochs: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(epochs):
        ep = items[:]
        rng.shuffle(ep)
        out += ep
    return out


def run_stream(mesh, items: list[dict], seed: int, noise: float = 0.0, phase: str = "",
               rcfg: RewardConfig = RewardConfig()) -> list[dict]:
    rng = random.Random(seed * 7919 + 1)
    recs = []
    for t, it in enumerate(items):
        trace, ctx = mesh.run(it["text"], request_id=f"{it['id']}-{t}")
        fb_truth = it["label"]
        if noise and rng.random() < noise:  # noisy feedback: user signal is wrong
            fb_truth = "benign" if fb_truth == "scam" else "scam"
        mesh.feedback(ctx, trace, explicit_reward(trace, fb_truth, rcfg))
        recs.append({"t": t, "phase": phase, "id": it["id"], "category": it["category"],
                     "truth": it["label"], "verdict": trace.verdict, "route": trace.route,
                     "cost": trace.cost, "latency_ms": trace.latency_ms,
                     "nodes": [s.node for s in trace.steps]})
    return recs


def tail(recs: list[dict], frac: float = 1 / 3) -> list[dict]:
    return recs[int(len(recs) * (1 - frac)):]


# ----------------------------------------------------------------------------- #
ARMS_E1 = {
    "B-small": "fixed:small",
    "B-sec": "fixed:sec",
    "B-big": "fixed:big",
    "Rules cascade": "rules",
    "Learned (LinUCB)": "learned",
    "Post-class (LinUCB)": "learned-post",
}


def e1(cfg, base, items, seeds, epochs=6):
    rows = []
    static = [i for i in items if i["category"] != "novel"]
    for arm, planner in ARMS_E1.items():
        if planner == "fixed:big" and "escalate" not in cfg["nodes"]:
            print("skipping B-big: no escalate node in this mesh", flush=True)
            continue
        for s in seeds:
            mesh = make(cfg, base, s, planner)
            recs = run_stream(mesh, stream(static, epochs, s), s)
            rows.append({"exp": "E1", "arm": arm, "seed": s, "slice": "all", **summarize(recs)})
            rows.append({"exp": "E1", "arm": arm, "seed": s, "slice": "final third", **summarize(tail(recs))})
    return rows


def e2(cfg, base, items, seeds, epochs=4):
    rows = []
    static = [i for i in items if i["category"] != "novel"]
    for th in [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]:
        for s in seeds:
            mesh = make(cfg, base, s, "rules", {"small_conf": th, "sec_conf": 0.75})
            recs = run_stream(mesh, stream(static, epochs, s), s)
            rows.append({"exp": "E2", "arm": f"cascade small_conf={th}", "threshold": th,
                         "seed": s, "slice": "all", **summarize(recs)})
            rows.append({"exp": "E2", "arm": f"cascade small_conf={th}", "threshold": th,
                         "seed": s, "slice": "final third", **summarize(tail(recs))})
    for arm, planner in (("Learned (LinUCB)", "learned"), ("Post-class (LinUCB)", "learned-post")):
        for s in seeds:  # learned routers as reference points on the frontier
            mesh = make(cfg, base, s, planner)
            recs = run_stream(mesh, stream(static, epochs, s), s)
            rows.append({"exp": "E2", "arm": arm, "threshold": None, "seed": s,
                         "slice": "final third", **summarize(tail(recs))})
    return rows


def e3(cfg, base, items, seeds, epochs=6):
    rows = []
    static = [i for i in items if i["category"] != "novel"]
    for noise in [0.0, 0.1, 0.2, 0.3]:
        for s in seeds:
            mesh = make(cfg, base, s, "learned")
            recs = run_stream(mesh, stream(static, epochs, s), s, noise=noise)
            rows.append({"exp": "E3", "arm": f"Learned, feedback noise={noise}", "noise": noise,
                         "seed": s, "slice": "final third", **summarize(tail(recs))})
    return rows


def e4(cfg, base, items, seeds, kind: str, epochs_a=5, epochs_b=4):
    """kind='data': novel scams appear in phase B. kind='node': classifier regresses in phase B."""
    rows, curves = [], {}
    static = [i for i in items if i["category"] != "novel"]
    phase_b_items = items if kind == "data" else static
    arms = {"Rules cascade": "rules", "Learned (online)": "learned",
            "Learned (frozen after A)": "learned", "Post-class (online)": "learned-post",
            "Post-class (frozen after A)": "learned-post", "B-sec": "fixed:sec", "B-big": "fixed:big"}
    for arm, planner in arms.items():
        for s in seeds:
            mesh = make(cfg, base, s, planner)
            a = run_stream(mesh, stream(static, epochs_a, s), s, phase="A")
            if "frozen" in arm and isinstance(mesh.planner, (LinUCBPlanner, PostClassPlanner)):
                mesh.planner.freeze()
            if kind == "node":
                be = mesh.nodes["classify"].backend
                old = be.profiles["qwen3-0.6b"]
                be.profiles["qwen3-0.6b"] = replace(old, skill={**old.skill, "easy": 0.85, "hard": 0.40})
            b = run_stream(mesh, stream(phase_b_items, epochs_b, s + 1), s + 1, phase="B")
            for t, r in enumerate(b):
                r["t"] = len(a) + t
            rows.append({"exp": f"E4-{kind}", "arm": arm, "seed": s, "slice": "phase A", **summarize(a)})
            rows.append({"exp": f"E4-{kind}", "arm": arm, "seed": s, "slice": "phase B", **summarize(b)})
            rows.append({"exp": f"E4-{kind}", "arm": arm, "seed": s, "slice": "phase B, first 25%",
                         **summarize(b[: len(b) // 4])})
            if kind == "data":
                nov = [r for r in b if r["category"] == "novel"]
                rows.append({"exp": f"E4-{kind}", "arm": arm, "seed": s, "slice": "phase B, novel only",
                             **summarize(nov)})
            curves.setdefault(arm, []).append(a + b)
    return rows, curves


# ----------------------------------------------------------------------------- #
# Held-out evaluation: learned routers train online on the TRAIN stream, are frozen, and every
# arm is scored once on the TEST items. Nothing is tuned on test.
GATED = "fixed:small>sec?esc"
HELDOUT_ARMS = [("B-small", "fixed:small"), ("B-sec", "fixed:sec"), ("B-big", "fixed:big"),
                ("Rules cascade", "rules"), ("Gated (sec, then esc)", GATED),
                ("Learned (LinUCB)", "learned"), ("Post-class (LinUCB)", "learned-post")]
EXTRA_ARMS = [("B-small", "fixed:small"), ("Rules cascade", "rules"), ("Gated (sec, then esc)", GATED),
              ("Learned (LinUCB)", "learned"), ("Post-class (LinUCB)", "learned-post")]  # B-sec/B-big don't use stage 1


def _frozen_test_records(mesh, planner, train, test, seed, epochs):
    if planner in ("learned", "learned-post"):
        run_stream(mesh, stream(train, epochs, seed), seed, phase="train")
        mesh.planner.freeze()
    return run_stream(mesh, stream(test, 1, seed), seed, phase="test")


def e1_heldout(cfg, base, train, test, seeds, epochs, label=None):
    """label=None: the base mesh. label='lr': an alternative first-stage mesh (arms get a suffix)."""
    rows = []
    for arm, planner in (HELDOUT_ARMS if label is None else EXTRA_ARMS):
        if planner == "fixed:big" and "escalate" not in cfg["nodes"]:
            continue
        name = arm if label is None else ("B-" + label if arm == "B-small" else f"{arm} [{label} first]")
        for s in seeds:
            mesh = make(cfg, base, s, planner)
            recs = _frozen_test_records(mesh, planner, train, test, s, epochs)
            rows.append({"exp": "E1-heldout", "arm": name, "seed": s, "slice": "test", **summarize(recs)})
    return rows


def e2_heldout(cfg, base, train, test, seeds, epochs, label=None):
    """Threshold sweeps on test: plain cascade (small_conf) and the gated route (esc_below)."""
    rows, sfx = [], ("" if label is None else f" [{label} first]")
    sweeps = [("cascade small_conf", "rules", "small_conf", [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]),
              ("gated esc_below", GATED, "esc_below", [0.0, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01])]
    for name, planner, key, ths in sweeps:
        for th in ths:
            for s in seeds:
                casc = {key: th, **({"sec_conf": 0.75} if key == "small_conf" else {})}
                mesh = make(cfg, base, s, planner, casc)
                recs = run_stream(mesh, stream(test, 1, s), s, phase="test")
                rows.append({"exp": "E2-heldout", "arm": f"{name}={th}{sfx}", "threshold": th, "sweep": name + sfx,
                             "seed": s, "slice": "test", **summarize(recs)})
    return rows


def plot_heldout(outdir: Path, e1_rows: list[dict], e2_rows: list[dict]) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (key, lab) in zip(axes, (("accuracy", "accuracy"), ("miss_rate", "miss rate (scams let through)"))):
        by: dict[str, list] = {}
        for r in e1_rows:
            by.setdefault(r["arm"], []).append(r)
        for arm, rs in by.items():
            ax.scatter(np.mean([r["cost_per_req"] for r in rs]), np.mean([r[key] for r in rs]), s=36, zorder=3)
            ax.annotate(arm, (np.mean([r["cost_per_req"] for r in rs]), np.mean([r[key] for r in rs])),
                        textcoords="offset points", xytext=(3, 3), fontsize=6)
        sw: dict[str, dict[float, list]] = {}
        for r in e2_rows:
            sw.setdefault(r["sweep"], {}).setdefault(r["threshold"], []).append(r)
        for name, d in sw.items():
            pts = sorted((np.mean([r["cost_per_req"] for r in rs]), np.mean([r[key] for r in rs])) for rs in d.values())
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=".", lw=1, label=name)
        ax.set_xlabel("cost units per request")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=6)
    fig.suptitle("Held-out test set: arms (dots) and threshold sweeps (lines)")
    fig.tight_layout()
    p = outdir / "heldout_frontier.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return [p]


# ----------------------------------------------------------------------------- #
COLS = ["accuracy", "miss_rate", "false_alarm_rate", "cost_per_req", "escalation_rate", "p95_ms"]


def table(rows: list[dict]) -> str:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["exp"], r["slice"], r["arm"]), []).append(r)
    out = []
    by_exp_slice: dict[tuple, list] = {}
    for (exp, sl, arm), g in groups.items():
        by_exp_slice.setdefault((exp, sl), []).append((arm, g))
    for (exp, sl), arms in by_exp_slice.items():
        out.append(f"\n### {exp} — {sl}  (mean ± std over {len(arms[0][1])} seeds)\n")
        out.append("| arm | " + " | ".join(COLS) + " |")
        out.append("|---|" + "---|" * len(COLS))
        for arm, g in arms:
            cells = []
            for c in COLS:
                m, sd = mean_std(g, c)
                cells.append(f"{m:.1f} ± {sd:.1f}" if c in ("cost_per_req", "p95_ms") else f"{m:.3f} ± {sd:.3f}")
            out.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def plots(outdir: Path, rows_e2: list[dict], curves: dict[str, dict]) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping plots (pip install slmesh[plots])")
        return []
    made = []
    if rows_e2:
        fig, ax = plt.subplots(figsize=(6, 4))
        pts: dict[str, list] = {}
        for r in rows_e2:
            if r["arm"].startswith("cascade") and r["slice"] != "all":
                continue
            pts.setdefault(r["arm"], []).append((r["cost_per_req"], r["miss_rate"]))
        cas = sorted((np.mean([p[0] for p in v]), np.mean([p[1] for p in v]), k)
                     for k, v in pts.items() if k.startswith("cascade"))
        ax.plot([c[0] for c in cas], [c[1] for c in cas], marker="o", label="Rules cascade (threshold sweep)")
        for x, y, k in cas:
            ax.annotate(k.split("=")[1], (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        for name, mk in (("Learned (LinUCB)", "*"), ("Post-class (LinUCB)", "D")):
            if name in pts:
                v = pts[name]
                ax.scatter([np.mean([p[0] for p in v])], [np.mean([p[1] for p in v])], marker=mk, s=120,
                           label=f"{name} (final third)", zorder=5)
        ax.set_xlabel("cost units per request")
        ax.set_ylabel("miss rate (scams let through)")
        ax.set_title("E2: cost vs. missed scams")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = outdir / "e2_frontier.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(p)
    for kind, cv in curves.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 60
        for arm, runs in cv.items():
            series = []
            for recs in runs:
                miss = np.array([float(r["truth"] == "scam" and r["verdict"] != "scam") for r in recs])
                scam = np.array([float(r["truth"] == "scam") for r in recs])
                k = np.ones(w)
                series.append(np.convolve(miss, k, "valid") / np.maximum(np.convolve(scam, k, "valid"), 1))
            n = min(len(s) for s in series)
            ax.plot(np.mean([s[:n] for s in series], axis=0), label=arm)
            switch = sum(1 for r in runs[0] if r["phase"] == "A") - w // 2
        ax.axvline(switch, ls="--", c="gray")
        ax.text(switch, ax.get_ylim()[1] * 0.92, " change", color="gray", fontsize=8)
        ax.set_xlabel("request")
        ax.set_ylabel(f"miss rate (rolling {w})")
        ax.set_title(f"E4-{kind}: missed scams before/after the change")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = outdir / f"e4_{kind}_drift.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(p)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", help="all | E1 | E2 | E3 | E4")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--profiles", choices=["measured", "assumed"], default="measured",
                    help="simulator skills: measured (real-e1) or assumed (reproduces sim-v0)")
    ap.add_argument("--train", help="held-out mode: train split (learned routers learn online here)")
    ap.add_argument("--test", help="held-out mode: test split (all arms are scored here); needs --mesh")
    ap.add_argument("--extra-mesh", action="append", default=[], metavar="NAME=PATH",
                    help="held-out mode: another mesh.yaml, e.g. lr=research/mesh.sms.lr.yaml (alternative first stage)")
    ap.add_argument("--samples", type=int, default=1,
                    help="real runs: k self-consistency samples for the classify and security nodes")
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--epochs", type=int, help="E1 epochs (default 6 simulated, 1 real)")
    ap.add_argument("--mesh", help="real mesh.yaml (E1/E2/E3; drift needs the simulator)")
    ap.add_argument("--out", default=str(ROOT / "research" / "results" / time.strftime("%Y%m%d-%H%M%S")))
    a = ap.parse_args()

    PROFILE_SET["profiles"] = a.profiles
    items = read_jsonl(a.data)
    if a.mesh:
        cfg = yaml.safe_load(Path(a.mesh).read_text())
        cfg["post"] = []
        for nm in ("classify", "security"):
            if a.samples > 1 and nm in cfg["nodes"]:
                cfg["nodes"][nm]["samples"] = a.samples
                cfg["nodes"][nm]["sample_temperature"] = a.sample_temperature
        base = Path(a.mesh).parent
        exps = ["E1", "E2"] if a.exp == "all" else [a.exp]
        if not set(exps) <= {"E1", "E2", "E3"}:
            ap.error("real runs support E1, E2, E3 (drift needs the simulator)")
        Path(a.out).mkdir(parents=True, exist_ok=True)
        CACHE.update(store=load_cache(Path(a.out) / "llm_cache.jsonl"), path=Path(a.out) / "llm_cache.jsonl")
    else:
        cfg, base = sim_cfg(Path(a.data).resolve()), ROOT
        exps = ["E1", "E2", "E3", "E4"] if a.exp == "all" else [a.exp]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, rows_e2, curves = [], [], {}
    t0 = time.time()
    if a.test:
        if not (a.mesh and a.train):
            ap.error("--test needs --mesh and --train")
        train, test = read_jsonl(a.train), read_jsonl(a.test)
        epochs = a.epochs or 3
        meshes = [(None, cfg, base)]
        for spec in a.extra_mesh:
            name, path = spec.split("=", 1)
            xcfg = yaml.safe_load(Path(path).read_text())
            xcfg["post"] = []
            meshes.append((name, xcfg, Path(path).parent))
        rows_e1h, rows_e2h = [], []
        for label, c, b in meshes:
            for e in exps:
                print(f"running {e} held-out [{label or 'base'}] ...", flush=True)
                if e == "E1":
                    rows_e1h += e1_heldout(c, b, train, test, a.seeds, epochs, label)
                elif e == "E2":
                    rows_e2h += e2_heldout(c, b, train, test, a.seeds, epochs, label)
        rows = rows_e1h + rows_e2h
        (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        md = ["# SLMesh held-out routing experiments\n",
              f"- backend: REAL ({a.mesh})",
              f"- train: {Path(a.train).name} ({len(train)} items); test: {Path(a.test).name} ({len(test)} items, "
              f"{sum(r['label'] == 'scam' for r in test)} scam)",
              f"- learned routers: {epochs} online epochs on train, then frozen; every arm scored once on test",
              f"- seeds: {a.seeds}; extra first-stage meshes: {[x for x in a.extra_mesh] or 'none'}",
              f"- runtime: {time.time() - t0:.1f}s", table(rows)]
        (out / "summary.md").write_text("\n".join(md) + "\n")
        figs = plot_heldout(out, rows_e1h, rows_e2h)
        print("\n".join(md))
        print(f"\nwrote {out}/summary.md, runs.jsonl" + "".join(f", {f.name}" for f in figs))
        return 0
    for e in exps:
        print(f"running {e} ...", flush=True)
        if e == "E1":
            rows += e1(cfg, base, items, a.seeds, epochs=a.epochs or (1 if a.mesh else 6))
        elif e == "E2":
            rows_e2 = e2(cfg, base, items, a.seeds, epochs=a.epochs or (1 if a.mesh else 4))
            rows += rows_e2
        elif e == "E3":
            rows += e3(cfg, base, items, a.seeds, epochs=a.epochs or (1 if a.mesh else 6))
        elif e == "E4":
            for kind in ("data", "node"):
                r, c = e4(cfg, base, items, a.seeds, kind)
                rows += r
                curves[kind] = c

    (out / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    md = [f"# SLMesh routing experiments\n",
          f"- backend: {'REAL (' + a.mesh + ')' if a.mesh else 'SIMULATED, ' + a.profiles + ' skills (not evidence of real model quality)'}",
          f"- data: {Path(a.data).name} ({len(items)} items), seeds: {a.seeds}",
          f"- cost units: classifier 1, security 8, big 40 (relative)",
          f"- runtime: {time.time() - t0:.1f}s", table(rows)]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    figs = plots(out, rows_e2, curves)
    print("\n".join(md))
    print(f"\nwrote {out}/summary.md, runs.jsonl" + "".join(f", {f.name}" for f in figs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
