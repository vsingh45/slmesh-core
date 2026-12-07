"""P3-1, P3-1b, P3-2.   python p31.py local | ollama | cisco | score
local: cheap node, tuned Qwen3-0.6B, RouteLLM scores. ollama: Qwen2.5-7B nodes. cisco: Foundation-sec (llama-server on :8081).
score: needs all three; reads answers only."""
import sys

import numpy as np

import common as C
from baselines import RouteLLMBert, best_threshold

SHAPES = ("cascade+cooperate", "cooperate", "cascade")  # order breaks ties
STRONG_OF = {"cascade+cooperate": "strong", "cooperate": "strong", "cascade": "strong_all"}


def sets(domain):
    return {"dev": C.pools(domain)[1], "p31": C.items(f"{domain}_p31")}


def run_nodes(which):
    for d in C.DOMAINS:
        mesh = C.study_mesh(d)
        nodes = {"local": ["cheap"],
                 "ollama": ["qwen"] if d == "security" else ["strong", "strong_all"],
                 "cisco": ["strong", "strong_all"] if d == "security" else []}[which]
        for node in nodes:
            for tag, rows in sets(d).items():
                C.collect(mesh, node, rows, d, tag)
            if d == "security" and node in ("qwen", "strong"):
                C.collect(mesh, node, C.items("security_p31b"), d, "p31b")


def run_tuned():
    import json
    import time
    for d in C.DOMAINS:
        if not C.DRY:
            from mlx_lm import generate, load
            model, tok = load(C.T.BASE, adapter_path=str(C.T.OUT / d / "adapters"))
        for tag, rows in sets(d).items():
            path = C.RUN / "answers" / f"{d}__tuned__{tag}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {r["id"] for r in C.read(path)} if path.exists() else set()
            with open(path, "a") as f:
                for row in rows:
                    if row["id"] in done:
                        continue
                    start = time.perf_counter()
                    if C.DRY:
                        text = row["label"]
                    else:
                        prompt = tok.apply_chat_template([{"role": "user", "content": row["text"]}], add_generation_prompt=True,
                                                         enable_thinking=False, tokenize=False)
                        text = generate(model, tok, prompt=prompt, max_tokens=400, verbose=False).strip()
                    f.write(json.dumps({"id": row["id"], "label": row["label"], "answer": text, "conf": 0.0, "ok": bool(text),
                                        "error": None, "latency_ms": (time.perf_counter() - start) * 1000, "cost": 1.0}) + "\n")
                    f.flush()
            print(d, "tuned", tag, "done", flush=True)
        if not C.DRY:
            import mlx.core as mx
            C.save(f"mem_tuned_{d}", {"mlx_peak_mb": mx.get_peak_memory() / 2**20})


def run_routellm():
    router = None if C.DRY else RouteLLMBert()
    for d in C.DOMAINS:
        out = {tag: [float((i % 7) / 7) if C.DRY else router.score(r["text"]) for i, r in enumerate(rows)] for tag, rows in sets(d).items()}
        C.save(f"routellm_{d}", out)


def mesh_rows(cheap, strong, shape, t):
    """Per item: correct, cost, latency. A cascade follows slmesh.autorun.task.score; cooperate asks the shortlist model every time."""
    out = []
    for c, s in zip(cheap, strong):
        if shape == "cooperate":
            out.append((C.right(s), s["cost"], s["latency_ms"]))
        elif c["ok"] and c["conf"] >= t:
            out.append((C.right(c), c["cost"], c["latency_ms"]))
        else:
            pick = s if s["ok"] or not c["ok"] else c
            out.append((C.right(pick), c["cost"] + s["cost"], c["latency_ms"] + s["latency_ms"]))
    return np.array(out, float)


def reward(rows, total):
    return rows[:, 0] - C.WEIGHT * rows[:, 1] / total


def summary(rows, total):
    return {"accuracy": float(rows[:, 0].mean()), "cost": float(rows[:, 1].mean()), "reward": float(reward(rows, total).mean()),
            "latency_p50_ms": float(np.percentile(rows[:, 2], 50)), "latency_p95_ms": float(np.percentile(rows[:, 2], 95))}


def single_rows(a):
    return np.array([(C.right(r), r["cost"], r["latency_ms"]) for r in a], float)


def choose(dev, total, shapes=SHAPES):
    best = None
    for order, shape in enumerate(shapes):
        for t in ([1.01] if shape == "cooperate" else C.task.GRID):
            value = reward(mesh_rows(dev["cheap"], dev[STRONG_OF[shape]], shape, t), total).mean()
            key = (round(float(value), 12), -order, -t)
            if best is None or key > best[0]:
                best = (key, shape, t, float(value))
    return {"shape": best[1], "threshold": best[2], "dev_reward": best[3]}


def score():
    import json
    result = {"label": "REAL data, REAL models"}
    for d in C.DOMAINS:
        names = ["cheap", "strong", "strong_all", "tuned"] + (["qwen"] if d == "security" else [])
        s = sets(d)
        dev, test = ({n: C.answers(d, n, tag, s[tag]) for n in names} for tag in ("dev", "p31"))
        total = dev["cheap"][0]["cost"] + dev["strong"][0]["cost"]
        singles = ["cheap", "strong", "tuned"] + (["qwen"] if d == "security" else [])
        chosen = choose(dev, total)
        best = max(singles, key=lambda n: reward(single_rows(dev[n]), total).mean())
        mesh = mesh_rows(test["cheap"], test[STRONG_OF[chosen["shape"]]], chosen["shape"], chosen["threshold"])
        diff = reward(mesh, total) - reward(single_rows(test[best]), total)
        ci = C.interval(diff)
        cheaper = bool(mesh[:, 1].mean() <= single_rows(test[best])[:, 1].mean() + 1e-9)
        passed = bool(diff.mean() >= 0.02 and ci[0] > 0 and cheaper and best != "cheap")
        route = json.loads((C.RUN / f"routellm_{d}.json").read_text())
        price = {"cheap": dev["cheap"][0]["cost"], "strong": dev["strong"][0]["cost"]}
        rt = best_threshold(route["dev"], {n: [C.right(r) for r in dev[n]] for n in price}, price, "cheap", "strong", C.WEIGHT)
        routed = np.array([(C.right(b if x >= rt else a), (b if x >= rt else a)["cost"], (b if x >= rt else a)["latency_ms"])
                           for x, a, b in zip(route["p31"], test["cheap"], test["strong"])], float)
        order = sorted(singles, key=lambda n: test[n][0]["cost"])
        oracle = []
        for i in range(len(s["p31"])):
            pick = next((test[n][i] for n in order if C.right(test[n][i])), test[order[0]][i])
            oracle.append((C.right(pick), pick["cost"], pick["latency_ms"]))
        no_coop = choose(dev, total, ("cascade",))
        coop = choose(dev, total, ("cascade+cooperate",))
        with_coop = mesh_rows(test["cheap"], test["strong"], "cascade+cooperate", coop["threshold"])
        without = mesh_rows(test["cheap"], test["strong_all"], "cascade", no_coop["threshold"])
        untuned = max([n for n in singles if n != "tuned"], key=lambda n: reward(single_rows(dev[n]), total).mean())
        compare = lambda other: {"reward_difference": float((reward(mesh, total) - reward(other, total)).mean()),
                                 "ci95": C.interval(reward(mesh, total) - reward(other, total))}
        result[d] = {
            "items": len(s["p31"]), "chosen_on_dev": chosen, "best_single_on_dev": best,
            "mesh": summary(mesh, total), "singles": {n: summary(single_rows(test[n]), total) for n in singles},
            "routellm_bert": {**summary(routed, total), "threshold": rt}, "oracle": summary(np.array(oracle, float), total),
            "no_answer_rate": {n: float(np.mean([not r["ok"] for r in test[n]])) for n in names},
            "peak_server_memory_mb": {p.name: float(p.read_text()) for p in (C.RUN / "answers").glob(f"{d}__*.mem")},
            "P3-1": {"reward_difference": float(diff.mean()), "ci95": ci, "cost_not_higher": cheaper, "passed": passed},
            "P3-2": {"without_router": {n: compare(single_rows(test[n])) for n in singles},
                     "without_tuned_node": {"best_remaining_on_dev": untuned, **compare(single_rows(test[untuned]))},
                     "without_cooperation": {"with": summary(with_coop, total), "without": summary(without, total),
                                             "reward_difference": float((reward(with_coop, total) - reward(without, total)).mean()),
                                             "ci95": C.interval(reward(with_coop, total) - reward(without, total))}},
        }
        print(d, json.dumps(result[d]["P3-1"]), flush=True)
    result["RQ1_passed"] = sum(result[d]["P3-1"]["passed"] for d in C.DOMAINS) >= 2
    rows = C.items("security_p31b")
    a = [C.right(r) for r in C.answers("security", "strong", "p31b", rows)]
    b = [C.right(r) for r in C.answers("security", "qwen", "p31b", rows)]
    diff = np.array(a, float) - np.array(b, float)
    ci, p = C.interval(diff), C.mcnemar(a, b)
    verdict = ("Foundation-sec better" if p < 0.05 and diff.mean() > 0 else "Qwen better" if p < 0.05 else
               "no different" if ci[0] >= -0.03 and ci[1] <= 0.03 else "not shown")
    result["P3-1b"] = {"items": len(rows), "foundation_sec": float(np.mean(a)), "qwen": float(np.mean(b)), "difference": float(diff.mean()),
                       "ci95": ci, "mcnemar_p": p, "verdict": verdict}
    C.save("p31", result)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "local":
        run_nodes("local")
        run_tuned()
        run_routellm()
    elif step in ("ollama", "cisco"):
        run_nodes(step)
    elif step == "score":
        score()
    else:
        raise SystemExit(__doc__)
