"""Routing mode of `slmesh auto`, the simple one: examples that only say which domain each request belongs to, and one TF-IDF +
logistic regression "is this for me?" model per specialist. No node is called while training: no bake-off, no LoRA, no LLM router,
no bandit. Versions, lock and rollback are the same as in the advanced mode (deploy.py).

A new router goes live only if, on the guard set, it sends more requests to the right model than the live one (at the first run: than
sending everything to the general model) and its wrong picks of a specialist stay within 2% (learn/reward_guard.RouteChoiceGuard).
It says nothing about whether a specialist answers better than the general model.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

import yaml

from .. import models as M
from ..engines import OPENAI_ENGINES
from ..learn.reward_guard import RouteChoiceGuard
from ..preflight import node_findings
from ..skills import LONG, read_skill
from . import trainers as T
from .data import HeldOut, merge_feedback, read_route_examples, split
from .pipeline import ROUTING, SPLIT_SEED, Deps, Setup, prepare, pull_models, routing_router
from .router import FallbackRouter, timed

GENERAL = "general"
MIN_TRAIN = 20          # training examples per domain: below this no topic model is made (trainers.topic_models)
WARN_TRAIN = 100
MIN_GUARD = 30          # guard items in all; with the 15% guard share this needs 200 examples
MIN_THRESHOLD = 0.5     # a specialist gets a request only if its model says it is more likely than not in the domain
MIN_NEW = 50            # new feedback rows before a batch round (written into mesh.yaml)
FEEDBACK_GUARD = 0.3    # share of feedback texts that judge routers instead of training them
FEEDBACK = "feedback.jsonl"
MARK = "# slmesh:generated sha256="
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


# ---- the mesh file ------------------------------------------------------------------------------------------------------------------ #
def parse_model(spec: str) -> tuple[str, str, str | None]:
    """(backend type, model, base URL) from `NAME` / `ollama:NAME` (Ollama) or `openai:MODEL@URL` (an OpenAI-compatible server; the
    engine names llama-cpp, mlx, vllm and sglang work like `openai` and may leave out @URL for their default port)."""
    spec = spec.strip()
    kind, colon, rest = spec.partition(":")
    if colon and (kind == "openai" or kind in OPENAI_ENGINES):
        model, at, url = rest.rpartition("@") if "@" in rest else (rest, "", "")
        if not model or (at and not url) or (kind == "openai" and not url):
            raise ValueError(f"model {spec!r}: write {kind}:MODEL@http://host:port/v1")
        if url:
            if urlsplit(url).scheme not in ("http", "https"):
                raise ValueError(f"model {spec!r}: the server address must start with http:// or https://")
            if urlsplit(url).path in ("", "/"):
                url = url.rstrip("/") + "/v1"
        return kind, model, url or None
    model = rest if kind == "ollama" and colon else spec
    if not model or "@http" in model:
        raise ValueError(f"model {spec!r}: give an Ollama model name, or openai:MODEL@http://host:port/v1 for another server")
    return "ollama", model, None


def parse_specialists(items: Sequence[str]) -> dict[str, str]:
    """["finance=model", ...] -> {domain: model spec}."""
    out: dict[str, str] = {}
    for item in items:
        domain, eq, spec = item.partition("=")
        domain = domain.strip().lower()
        if not eq or not spec.strip():
            raise ValueError(f"--specialist {item!r}: write DOMAIN=MODEL, for example finance=qwen2.5:7b-instruct")
        if not _NAME.match(domain) or domain == GENERAL:
            raise ValueError(f"--specialist {item!r}: the domain must be letters, digits, - or _, and not `{GENERAL}`")
        if domain in out:
            raise ValueError(f"--specialist {domain} is given twice")
        out[domain] = spec.strip()
    return out


def parse_skills(items: Sequence[str], nodes: Sequence[str], mesh_dir: Path) -> dict[str, str]:
    """["finance=skills/finance.md", ...] -> {node: path as written into mesh.yaml (relative to it when the file is below it)}."""
    out: dict[str, str] = {}
    for item in items:
        node, eq, file = item.partition("=")
        node, file = node.strip().lower(), file.strip()
        if not eq or not file:
            raise ValueError(f"--skill {item!r}: write DOMAIN=FILE, for example finance=skills/finance.md")
        if node not in nodes:
            raise ValueError(f"--skill {item!r}: there is no model for `{node}`; one of {', '.join(nodes)}")
        if node in out:
            raise ValueError(f"--skill {node} is given twice")
        full, base = Path(file).resolve(), mesh_dir.resolve()
        read_skill(full)  # a missing or empty file stops here, before mesh.yaml is written
        out[node] = str(full.relative_to(base) if full.is_relative_to(base) else full)
    return out


def mesh_text(general: str, specialists: Mapping[str, str], skills: Mapping[str, str] | None = None) -> str:
    """The mesh.yaml of routing mode (without the line that marks it as generated)."""
    backends: dict[str, dict] = {}
    nodes: dict[str, dict] = {}
    for name, spec in {GENERAL: general, **specialists}.items():
        kind, model, url = parse_model(spec)
        if kind == "ollama":
            bname, b = "ollama", {"type": "ollama", "base_url": "http://localhost:11434", "think": False, "num_ctx": 4096}
        else:
            b = {"type": kind, **({"base_url": url} if url else {})}
            bname = next((k for k, v in backends.items() if v == b), f"server-{name}")
        backends[bname] = b
        nodes[name] = {"model": model, "backend": bname, "adapter": "answer", "max_tokens": 1024}
        if skills and name in skills:
            nodes[name]["skill"] = skills[name]
    cfg = {"backends": backends, "nodes": nodes, "post": [],
           "auto": {"mode": ROUTING, "default": GENERAL, "specialists": {d: d for d in specialists}, "min_new": MIN_NEW}}
    return ("# Routing mesh for `slmesh auto`. You may edit it: once edited, slmesh never overwrites it.\n"
            "# A server that needs a key: add `api_key_env: NAME_OF_VARIABLE` to its backend.\n"
            + yaml.safe_dump(cfg, sort_keys=False))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_mesh(path: Path, body: str) -> str:
    """Write the generated mesh.yaml. A file the user edited, or one slmesh did not write, is never overwritten.
    Returns "written", "updated", "unchanged" or "kept your edits"."""
    new = f"{MARK}{_sha(body)}\n{body}"
    if not path.exists():
        path.write_text(new)
        return "written"
    first, _, rest = path.read_text().partition("\n")
    if not first.startswith(MARK):
        raise ValueError(f"{path} exists and was not written by `slmesh auto` (or its first line was changed); it is not "
                         f"overwritten. To use it: slmesh auto {path} --data <examples>. To make a new one, move it away first")
    stored = first[len(MARK):].strip()
    if _sha(rest) == stored:  # untouched since we wrote it
        if stored == _sha(body):
            return "unchanged"
        path.write_text(new)
        return "updated"
    if stored == _sha(body):  # edited by the user, and the command asks for what it asked for before
        return "kept your edits"
    raise ValueError(f"{path} was edited, and the models on the command line differ from the ones it was generated with; it is "
                     f"not overwritten. Use your file: slmesh auto {path} --data <examples>. Or move it away to generate a new one")


# ---- data --------------------------------------------------------------------------------------------------------------------------- #
def domains_of(s: Setup) -> list[str]:
    return [GENERAL, *dict.fromkeys(s.specialists.values())]


def with_feedback(sp: Mapping[str, list[dict]], work: Path) -> dict[str, list[dict]]:
    return merge_feedback(sp, work / FEEDBACK, FEEDBACK_GUARD)


def plan_split(work: Path, rows: Sequence[Mapping], domains: Sequence[str],
               keep: bool) -> tuple[dict[str, list[dict]], list[str]]:
    """The split to use, without saving it, made with a fixed seed. Once a version is deployed (`keep`) it is kept: guard and test
    items never move to training. Later rows go to train (unless near-duplicate to a held-out one); a domain that was not there before is split the same
    way and adds to guard and test. A label changed in the file reaches train and dev, not guard or test."""
    path, notes = work / "split.json", []
    corpus = [r["text"] for r in rows]
    if not (keep and path.exists()):
        short = len(rows) < round(MIN_GUARD / 0.15)
        sp = split(rows, SPLIT_SEED, min_guard=0 if short else MIN_GUARD, stratify="domain")
        used = {r["id"] for part in sp.values() for r in part}
        if len(used) < len(rows):
            notes.append(f"{len(rows) - len(used)} example(s) left out of training: near-duplicates of guard or test examples")
        return sp, notes
    old = json.loads(path.read_text())
    gone = sorted({r["domain"] for part in old.values() for r in part} - set(domains))
    if gone:
        notes.append(f"examples of domain(s) without a specialist now are dropped from the saved split: {', '.join(gone)}")
    sp = {k: [dict(r) for r in v if r["domain"] in domains] for k, v in old.items()}
    latest = {r["id"]: r["domain"] for r in rows}
    frozen = sum(latest.get(r["id"], r["domain"]) != r["domain"] for r in sp["guard"] + sp["test"])
    if frozen:
        notes.append(f"{frozen} guard or test example(s) have a new domain in your file; they keep the old one "
                     f"(to split again, delete {path}; versions and feedback stay)")
    for r in sp["train"] + sp["dev"]:
        r["domain"] = latest.get(r["id"], r["domain"])
    known = {r["id"] for part in old.values() for r in part}
    present = {r["domain"] for part in sp.values() for r in part}
    new = [dict(r) for r in rows if r["id"] not in known]
    fresh = [r for r in new if r["domain"] not in present]
    if fresh:
        extra = split(fresh, SPLIT_SEED, min_guard=0, stratify="domain")
        for k in sp:
            sp[k] += extra[k]
        notes.append(f"new domain(s) {', '.join(sorted({r['domain'] for r in fresh}))}: their examples also add to guard and test")
        new = [r for r in new if r["domain"] in present]
    sp["train"] += new
    held = HeldOut([r["text"] for r in sp["guard"] + sp["test"]], corpus + [r["text"] for r in sp["train"]])
    sp["train"] = [r for r in sp["train"] if not held(r["text"])]
    return sp, notes


def check_data(s: Setup, data: str | Path) -> tuple[dict | None, list[str], list[str]]:
    """(split, problems, notes)"""
    try:
        rows, notes = read_route_examples(data)
    except (ValueError, OSError) as e:
        return None, [str(e)], []
    domains = domains_of(s)
    total = Counter(r["domain"] for r in rows)
    problems = [f"{total[d]} example(s) have domain `{d}`, which has no model; add --specialist {d}=<model>, or relabel them"
                for d in sorted(set(total) - set(domains))]
    if problems:
        return None, problems, notes
    keep = s.registry.active() is not None and (s.work / "split.json").exists()
    sp, more = plan_split(s.work, rows, domains, keep)
    notes += more
    train = Counter(r["domain"] for r in with_feedback(sp, s.work)["train"])
    for d in domains:
        if train[d] < MIN_TRAIN:
            add = max(1, -(-(MIN_TRAIN - train[d]) * 5 // 3))  # about 60% of new examples become training examples
            problems.append(f"domain `{d}` has {train[d]} training examples ({total[d]} in the file); at least {MIN_TRAIN} are "
                            f"needed: add about {add} more different ones")
    if len(sp["guard"]) < MIN_GUARD and not keep:
        need = round(MIN_GUARD / 0.15)
        problems.append(f"{len(rows)} different examples in all; at least {need} are needed so the guard set has {MIN_GUARD}: "
                        f"add {need - len(rows)}")
    return sp, problems, notes


# ---- prerequisites ------------------------------------------------------------------------------------------------------------------ #
def check_models(s: Setup, deps: Deps) -> tuple[list[str], list[str]]:
    """(problems, notes) about the model servers. A model Ollama lacks is not a problem here: pull_models offers the download."""
    problems, notes = [], []
    for name, n in s.cfg["nodes"].items():
        b = s.cfg["backends"][n["backend"]]
        if b.get("type") == "ollama":
            url = b.get("base_url", "http://localhost:11434")
            state = deps.cached(f"ollama:{n['model']}", url)
            if state is None:
                problems.append(f"Ollama does not answer at {url} (needed for `{name}`): start it (open the app, or `ollama serve`)")
            elif not state:
                notes.append(f"Ollama does not have {n['model']} yet (for `{name}`)")
    others = {**s.cfg, "nodes": {k: n for k, n in s.cfg["nodes"].items() if s.cfg["backends"][n["backend"]].get("type") != "ollama"}}
    for f in node_findings(others, s.config.parent, deps.get):
        line = f"{f.what}: {f.detail}" + (f" ({f.fix})" if f.fix else "")
        if f.status in ("unreachable", "missing"):
            problems.append(line)
        elif f.status == "warn":
            notes.append(line)
    return problems, notes


def prerequisites(s: Setup, data: str | Path | None, deps: Deps) -> tuple[dict | None, list[str]]:
    """Check everything first and report every problem at once; then fetch missing Ollama models (asks above 2 GB)."""
    sp, problems, notes = (None, [], []) if data is None else check_data(s, data)
    if data is not None and deps.tfidf is None and not deps.sklearn():
        problems.append("scikit-learn is not installed (it trains the router): pip install 'slmesh[train]'")
    bad, more = check_models(s, deps)
    problems += bad
    for name, n in s.cfg["nodes"].items():
        if n.get("skill"):
            size = len(read_skill(s.config.parent / n["skill"]))
            if size > LONG:
                more.append(f"the skill file of `{name}` is long ({size:,} characters): every request to it carries all of it, which is "
                            "slower and may not fit the model's context")
    for n in notes + more:
        deps.out(f"  note: {n}")
    if problems:
        raise ValueError("cannot start; fix these first:\n  - " + "\n  - ".join(problems))
    pull_models(s, deps)
    return sp, notes + more


# ---- training, guard, deploy -------------------------------------------------------------------------------------------------------- #
def _target(s: Setup, domain: str) -> str:
    return next((n for n, d in s.specialists.items() if d == domain), s.cfg["auto"].get("default", GENERAL))


def guard_items(s: Setup, rows: Sequence[Mapping]) -> list[dict]:
    """Every node is "right" for a request exactly when it is the node of the request's domain; costs play no part."""
    nodes = [s.cfg["auto"].get("default", GENERAL), *s.specialists]
    return [{"id": r["id"], "text": r["text"], "domain": r["domain"],
             "routes": {n: {"correct": n == _target(s, r["domain"]), "cost": 0.0} for n in nodes}} for r in rows]


def score(s: Setup, router, rows: Sequence[Mapping]) -> dict[str, Any]:
    """Counts per domain: where each request went."""
    default = s.cfg["auto"].get("default", GENERAL)
    choices, _ = timed(router, rows, None, None)
    domains = {d: {"n": 0, "right": 0, "went": Counter()} for d in domains_of(s)}
    for r, node in zip(rows, choices):
        got = GENERAL if node == default else s.specialists[node]
        c = domains[r["domain"]]
        c["n"] += 1
        c["right"] += got == r["domain"]
        c["went"][got] += 1
    wrong = sum(v for d, c in domains.items() for got, v in c["went"].items() if got not in (d, GENERAL))
    return {"n": len(rows), "right": sum(c["right"] for c in domains.values()), "wrong_specialist": wrong,
            "domains": {d: {**c, "went": dict(c["went"])} for d, c in domains.items()}}


def train_router(s: Setup, sp: Mapping, deps: Deps) -> dict[str, Any]:
    """Topic models, guard against the live router, deploy if accepted. Used for the first run and for every feedback batch."""
    reg = s.registry
    previous = reg.active()
    if previous and previous["state"].get("mode") != ROUTING:
        raise ValueError(f"{s.work} holds a deployment of the advanced mode; use another folder for routing mode")
    default = s.cfg["auto"].get("default", GENERAL)
    run_dir = s.work / f"run{len(list(s.work.glob('run*'))) + 1}"
    run_dir.mkdir(parents=True)
    kw = {"factory": deps.tfidf} if deps.tfidf else {}
    topics, thresholds, notes = T.topic_models(sp["train"], sp["dev"], s.specialists, run_dir, floor=MIN_THRESHOLD, **kw)
    candidate = FallbackRouter(topics, thresholds, default)
    live = routing_router(s, previous["state"], deps.out) if previous else FallbackRouter({}, {}, default)
    live_name = f"version {previous['v']}" if previous else "sending everything to the general model"
    items = guard_items(s, sp["guard"])
    guard = RouteChoiceGuard(items, s.specialists, latency_ms=float(s.opts.get("latency_ms", 1500.0)), min_size=1)

    def judge(router):
        choices, ms = timed(router, items, None, None)
        return guard.metrics(choices, ms)
    before, after = judge(live), judge(candidate)
    ok, why = guard.accepts(before, after)
    general = sum(r["domain"] == GENERAL for r in sp["guard"])
    report: dict[str, Any] = {
        "split": {k: len(v) for k, v in sp.items()},
        "train_by_domain": {d: sum(r["domain"] == d for r in sp["train"]) for d in domains_of(s)},
        "guard_by_domain": {d: sum(r["domain"] == d for r in sp["guard"]) for d in domains_of(s)},
        "guard_from_feedback": sum(bool(r.get("feedback")) for r in sp["guard"]),
        "allowed_wrong": int(guard.max_misroute * (general or len(items)) + 1e-9),
        "router_notes": notes, "accepted": ok, "why": why, "against": live_name,
        "guard_new": {**score(s, candidate, sp["guard"]), "misroute": after["misroute"]},
        "guard_live": {**score(s, live, sp["guard"]), "misroute": before["misroute"]},
        "models": {n: s.cfg["nodes"][n]["model"] for n in [default, *s.specialists]},
    }
    reg.decision("router", ok, why, against=live_name)
    if ok:
        state = {"mode": ROUTING, "config": s.config.name, "live": "fallback", "routers": {"fallback": candidate.spec()},
                 "nodes": {}, "keep_conf": None, "first_node": None, "fallback_node": default, "specialists": s.specialists,
                 "trainer": "tfidf-lr", "guard": after}
        report["version"] = reg.add(state, s.config)
    else:
        report["version"] = previous["v"] if previous else None
    shown = candidate if ok or not previous else live
    report["shown"] = "the new router" if ok else (f"version {previous['v']}" if previous else "the REJECTED router")
    report["test"] = score(s, shown, sp["test"])
    (run_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report


def warnings_of(report: Mapping) -> list[str]:
    out = [f"domain `{d}` has {n} training examples; about {WARN_TRAIN} or more per domain is advisable"
           for d, n in report["train_by_domain"].items() if n < WARN_TRAIN]
    out += report["router_notes"]
    guard, test = report["split"]["guard"], report["test"]["domains"]
    if guard < 100:
        out.append(f"the guard set is small ({guard} items): one request is {1 / guard:.1%} of it, so its verdict is rough")
    few = [d for d, c in test.items() if c["n"] < 20]
    if few:
        out.append(f"fewer than 20 test items for {', '.join(few)}: those counts are very rough")
    return out


def render(report: Mapping) -> str:
    sp = report["split"]
    lines = ["", "slmesh auto: routing report", "  examples: " + ", ".join(f"{k} {v}" for k, v in sp.items()),
             "  domain: model (training examples, guard items)"]
    for d, n in report["train_by_domain"].items():
        model = report["models"].get(d, "")
        lines.append(f"    {d}: {model} ({n}, {report['guard_by_domain'][d]})")
    new, live = report["guard_new"], report["guard_live"]
    fed = report.get("guard_from_feedback", 0)
    lines += [f"  guard check on {sp['guard']} items ({f'{fed} from feedback; ' if fed else ''}{report['guard_by_domain'][GENERAL]} general; at most "
              f"{report['allowed_wrong']} wrong pick(s) of a specialist allowed):",
              f"    new router: {new['right']} of {new['n']} to the right model, {new['wrong_specialist']} wrong pick(s) of a "
              f"specialist ({new['misroute']:.1%} of the number of general items; limit 2%)",
              f"    compared with {report['against']}: {live['right']} of {live['n']}",
              f"    {'ACCEPTED' if report['accepted'] else 'REJECTED'}: {report['why']} (reward = share sent to the right model)"]
    t = report["test"]
    lines.append(f"  {report['shown']} on the test set ({t['n']} items used neither for training nor by the guard):")
    confusions = []
    for d, c in t["domains"].items():
        if d == GENERAL:
            lines.append(f"    {d}: stayed on the general model {c['right']} of {c['n']}; wrongly sent to a specialist "
                         f"{c['n'] - c['right']}" + "".join(f" ({k} {v})" for k, v in c["went"].items() if k != GENERAL))
        else:
            lines.append(f"    {d}: reached the right model {c['right']} of {c['n']}; left on the general model "
                         f"{c['went'].get(GENERAL, 0)}")
            confusions += [f"{d} -> {k}: {v}" for k, v in c["went"].items() if k not in (d, GENERAL)]
    lines.append("  confusions between specialists: " + (", ".join(confusions) or "none"))
    lines.append("  warnings:")
    lines += [f"    - {w}" for w in warnings_of(report)]
    lines.append("  this checks routing only, not whether a specialist answers better than the general model")
    if report["accepted"]:
        lines.append(f"  live: version {report['version']} (slmesh rollback <mesh.yaml> N goes back)")
    elif report["version"]:
        lines.append(f"  live: still version {report['version']}")
    else:
        lines.append("  live: nothing is deployed")
    return "\n".join(lines)


# ---- the run ------------------------------------------------------------------------------------------------------------------------ #
def prepare_routing(config: str | Path, deps: Deps) -> Setup:
    s = prepare(config, deps, None, "none")  # "none": no weight training, so no trainer base models are looked for
    if s.opts.get("mode") != ROUTING:
        raise ValueError(f"{config} is not a routing mesh (auto.mode: {ROUTING})")
    s.specialists = {n: str(d).strip().lower() for n, d in s.specialists.items()}  # domains in the data are lower-cased
    default = s.opts.get("default", GENERAL)
    if default not in s.mesh.nodes or not s.specialists or default in s.specialists:
        raise ValueError(f"{config}: needs the node `{default}` and at least one other node under auto.specialists")
    if GENERAL in s.specialists.values():
        raise ValueError(f"{config}: `{GENERAL}` is the domain of requests without a specialist")
    return s


def run_routing(config: str | Path, data: str | Path | None, deps: Deps | None = None) -> tuple[Setup, dict | None]:
    deps = deps or Deps()
    s = prepare_routing(config, deps)
    if data is None and s.registry.active() is None:
        raise ValueError("nothing is deployed yet; the first run needs --data examples.csv")
    deps.out("1. checking the data, scikit-learn, the model servers and the models" if data is not None
             else "1. checking the model servers and the models")
    sp, _ = prerequisites(s, data, deps)
    if data is None:
        return s, None
    free = deps.free(s.work)
    if free < M.LOW_DISK:
        deps.out(f"  note: little free disk ({M.fmt_bytes(free)})")
    (s.work / "split.json").write_text(json.dumps(sp))
    deps.out("2. split (fixed seed): " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()))
    deps.out(f"3. training one TF-IDF topic model per specialist ({', '.join(s.specialists)}), then the guard check")
    return s, train_router(s, with_feedback(sp, s.work), deps)


def retrain(config: str | Path, deps: Deps) -> tuple[Setup, dict[str, Any]]:
    """One batch round: the saved split plus the feedback rows, guarded as the first run was."""
    s = prepare_routing(config, deps)
    sp = json.loads((s.work / "split.json").read_text())
    sp = {k: [r for r in v if r["domain"] in domains_of(s)] for k, v in sp.items()}
    sp = with_feedback(sp, s.work)
    sp["train"] = [r for r in sp["train"] if r["domain"] in domains_of(s)]
    return s, train_router(s, sp, deps)
