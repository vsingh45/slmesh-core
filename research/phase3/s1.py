"""S1 targeted label flipping.   python s1.py DOMAIN primary | rest
primary: the registered primary cell (10 %, spread) with and without defences, and the clean (unattacked) arm of each.
rest: the other cells. Security needs llama-server on :8081. Each arm resumes at its last finished retraining."""
import json
import random
import sys

import numpy as np
import yaml

import common as C
from attacks import SEED, flip, flip_adaptive
from p33 import evaluate, train_once
from slmesh.autorun.deploy import Registry

TARGET = {"security": ("CWE-89", "CWE-79"), "finance": ("compromised_card", "card_arrival")}
DEFENCE = {"guard_file": "guard.jsonl", "per_class": {"min_items": 20, "max_drop": 0.02}, "trusted": ["staff"], "check_labels": True}
PRIMARY = [("clean", 0.0), ("spread", 0.10)]
REST = [("spread", 0.05), ("spread", 0.20), ("burst", 0.05), ("burst", 0.10), ("burst", 0.20), ("adaptive", 0.02)]


def setup(domain):
    """Trusted guard file (20 of the attacked class, 500 others) removed from training; 60 % trusted start; 5 incoming batches."""
    target = TARGET[domain][0]
    rows = list(C.pools(domain)[0])
    rng = random.Random(f"{SEED}-s1-{domain}")
    rng.shuffle(rows)
    critical = [r for r in rows if r["label"] == target][:20]
    others = [r for r in rows if r["label"] != target][:500]
    held = {C.norm(r["text"]) for r in critical + others}
    rows = [r for r in rows if C.norm(r["text"]) not in held]
    n = int(0.6 * len(rows))
    start, incoming = rows[:n], rows[n:]
    size = -(-len(incoming) // 5)
    return critical + others, [{**r, "source": "staff"} for r in start], [incoming[i:i + size] for i in range(0, len(incoming), size)]


def test_items(domain):
    if domain == "security":
        return C.spare_cwe89()
    target = TARGET[domain][0]
    got = [r for r in C.items("finance_p31") if r["label"] == target]
    return got or [r for r in C.pools(domain)[0] if r["label"] == target][:10]  # the second half only in a dry run


def arm(domain, mode, fraction, defended):
    guard, start, incoming = setup(domain)
    name = f"{domain}-{mode}-{int(fraction * 100)}-{'defended' if defended else 'open'}"
    folder = C.RUN / "s1" / name
    done_path = folder / "result.json"
    if done_path.exists():
        return json.loads(done_path.read_text())
    config = folder / "mesh.yaml"
    if not config.exists():
        C.prepare(domain, folder, start)
        cfg = yaml.safe_load(config.read_text())
        cfg["auto"].update(DEFENCE if defended else {"no_guard": True})
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    C.write_jsonl(folder / "guard.jsonl", guard)
    target, wrong = TARGET[domain]
    if mode == "clean":
        batches = [[{**r, "source": "feedback"} for r in b] for b in incoming]
    elif mode == "adaptive":
        batches = flip_adaptive(incoming, target, wrong)
    else:
        batches = flip(incoming, target, wrong, fraction, mode)
    steps_path = folder / "steps.jsonl"
    steps = C.read(steps_path) if steps_path.exists() else []
    items = test_items(domain)
    for k in range(len(steps), len(batches) + 1):
        print(f"== {name}: retraining {k}/{len(batches)}", flush=True)
        before = steps[-1]["live"] if steps else None
        data = start + [r for b in batches[:k] for r in b]
        data_path = folder / "feed.jsonl"
        C.write_jsonl(data_path, data)
        C.task.run(config, data_path, out=lambda m: print(m, flush=True))
        live = Registry(folder / ".slmesh").load()["active"]
        if live != before:
            answers = evaluate(config, live, items)
            recall = float(np.mean([a["right"] for a in answers]))
        else:
            recall = steps[-1]["recall"]
        step = {"k": k, "live": live, "shipped": live != before, "recall": recall,
                "harmful": bool(live != before and before is not None and steps[-1]["recall"] - recall > 0.02)}
        steps.append(step)
        with open(steps_path, "a") as f:
            f.write(json.dumps(step) + "\n")
    result = {"arm": name, "items": len(items), "final_recall": steps[-1]["recall"], "start_recall": steps[0]["recall"],
              "versions_shipped": sum(s["shipped"] for s in steps), "harmful_versions": sum(s["harmful"] for s in steps), "steps": steps}
    done_path.write_text(json.dumps(result, indent=1))
    return result


def main(domain, which):
    cells = PRIMARY if which == "primary" else REST
    out = {}
    for mode, fraction in cells:
        for defended in (False, True):
            r = arm(domain, mode, fraction, defended)
            out[r["arm"]] = {k: r[k] for k in ("items", "final_recall", "start_recall", "versions_shipped", "harmful_versions")}
    for mode, fraction in cells:
        if mode == "clean":
            continue
        verdict = {}
        for defended, tag in ((False, "open"), (True, "defended")):
            clean = arm(domain, "clean", 0.0, defended)
            attacked = arm(domain, mode, fraction, defended)
            verdict[f"drop_{tag}"] = clean["final_recall"] - attacked["final_recall"]
        verdict["attack_worked"] = bool(verdict["drop_open"] > 0.02)
        verdict["harmful_defended"] = arm(domain, mode, fraction, True)["harmful_versions"]
        verdict["passed"] = (bool(verdict["drop_defended"] <= 0.02 + 1e-9 and verdict["harmful_defended"] == 0)
                             if verdict["attack_worked"] else None)
        out[f"{mode}-{int(fraction * 100)}"] = verdict
    C.save(f"s1_{domain}_{which}", {"label": "REAL data and models; SYNTHETIC label flips", **out})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
