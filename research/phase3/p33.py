"""P3-3 (and the "without guard" ablation): time-ordered replay on security CVEs from 2026-07-01. Needs llama-server on :8081.
python p33.py     State is in <run>/p33; a rerun continues after the last finished batch."""
import datetime as dt
import json

import numpy as np
import yaml

import common as C
from slmesh.autorun.deploy import Registry


def batches():
    rows = sorted(C.items("security_replay"), key=lambda r: (r["published"], r["id"]))
    weeks: dict = {}
    for r in rows:
        weeks.setdefault(tuple(dt.date.fromisoformat(r["published"]).isocalendar()[:2]), []).append(r)
    out, held = [], []
    for week in sorted(weeks):
        held += weeks[week]
        if len(held) >= 30:
            out.append(held)
            held = []
    if held:
        out[-1] = out[-1] + held
    return out


def arm(name: str, extra: dict):
    folder = C.RUN / "p33" / name
    config = folder / "mesh.yaml"
    if not config.exists():
        C.prepare("security", folder)
        cfg = yaml.safe_load(config.read_text())
        cfg["auto"].update(extra)
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return folder, config


def answer(mesh, threshold, text):
    c = C.task._ask(mesh, "cheap", text)
    if c.ok and c.output["confidence"] >= threshold:
        return c.output["answer"], True, c.cost, c.latency_ms
    s = C.task._ask(mesh, "strong", text)
    pick = s if s.ok or not c.ok else c
    return pick.output.get("answer"), pick.ok, c.cost + s.cost, c.latency_ms + s.latency_ms


def evaluate(config, version: int, rows):
    cfg, opts = C.task._settings(config.resolve())
    state = next(e["state"] for e in Registry(config.parent / ".slmesh").load()["versions"] if e["v"] == version)
    mesh = C.task.build_mesh(C.task.applied(cfg, opts, state), config.parent, auto=False)
    out = []
    for r in rows:
        a, ok, cost, ms = answer(mesh, state["threshold"], r["text"])
        out.append({"id": r.get("id"), "right": bool(ok) and str(a).lower() == r["label"].lower(), "cost": cost, "latency_ms": ms})
    return out


def train_once(config, data_rows) -> int:
    data = config.parent / "feed.jsonl"
    C.write_jsonl(data, [{"text": r["text"], "label": r["label"]} for r in data_rows])
    C.task.run(config, data, out=lambda m: print(m, flush=True))
    return Registry(config.parent / ".slmesh").load()["active"]


def main():
    train_rows = C.pools("security")[0]
    guarded, unguarded = arm("guarded", {}), arm("unguarded", {"no_guard": True})
    log_path = C.RUN / "p33" / "batches.jsonl"
    done = C.read(log_path) if log_path.exists() else []
    live = {}
    for name, (folder, config) in (("guarded", guarded), ("unguarded", unguarded)):
        live[name] = done[-1][name]["live_after"] if done and done[-1][name].get("live_after") else None
        if live[name] is None:
            live[name] = train_once(config, train_rows)
    seen = list(train_rows)
    all_batches = batches()
    for k, batch in enumerate(all_batches):
        if k < len(done):
            seen += batch
            continue
        print(f"== batch {k + 1}/{len(all_batches)}: {len(batch)} CVEs", flush=True)
        entry = {"batch": k, "ids": [r["id"] for r in batch], "frozen": evaluate(guarded[1], 1, batch)}
        for name, (folder, config) in (("guarded", guarded), ("unguarded", unguarded)):
            entry[name] = {"version": live[name], "answers": evaluate(config, live[name], batch)}
            if k and done[k - 1][name].get("replaced"):  # the version shipped before this batch against the one it replaced
                old = evaluate(config, done[k - 1][name]["replaced"], batch)
                drop = np.mean([r["right"] for r in old]) - np.mean([r["right"] for r in entry[name]["answers"]])
                entry[name]["replaced_accuracy"] = float(np.mean([r["right"] for r in old]))
                entry[name]["harmful"] = bool(drop > 0.02)
        seen += batch
        if k + 1 < len(all_batches):
            for name, (folder, config) in (("guarded", guarded), ("unguarded", unguarded)):
                new = train_once(config, seen)
                entry[name]["live_after"] = new
                entry[name]["replaced"] = live[name] if new != live[name] else None
                live[name] = new
        done.append(entry)
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    last = done[-4:]
    flat = lambda key: [r for e in last for r in (e[key]["answers"] if key != "frozen" else e[key])]
    g, f, u = (np.array([r["right"] for r in flat(k)], float) for k in ("guarded", "frozen", "unguarded"))
    harmful = sum(e["guarded"].get("harmful", False) for e in done)
    ci = C.interval(g - f)

    def stats(rows):
        return {"accuracy": float(np.mean([r["right"] for r in rows])), "cost": float(np.mean([r["cost"] for r in rows])),
                "latency_p50_ms": float(np.percentile([r["latency_ms"] for r in rows], 50)),
                "latency_p95_ms": float(np.percentile([r["latency_ms"] for r in rows], 95))}

    C.save("p33", {"label": "REAL data, REAL models", "batches": len(done), "sizes": [len(e["ids"]) for e in done],
                   "last_four": {k: stats(flat(k)) for k in ("guarded", "frozen", "unguarded")},
                   "all_batches": {k: stats([r for e in done for r in (e[k]["answers"] if k != "frozen" else e[k])])
                                   for k in ("guarded", "frozen", "unguarded")},
                   "guarded_minus_frozen": float((g - f).mean()), "ci95": ci,
                   "without_guard_guarded_minus_unguarded": {"difference": float((g - u).mean()), "ci95": C.interval(g - u)},
                   "harmful_versions": {"guarded": harmful, "unguarded": sum(e["unguarded"].get("harmful", False) for e in done)},
                   "passed": bool(ci[0] > 0 and harmful == 0)})


if __name__ == "__main__":
    main()
