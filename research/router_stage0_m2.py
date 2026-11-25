"""Block M2 stage 0 (PLAN.md): cross-fitted route outcomes for Banking77 security. Pre-registered; one run per fold.
  python3.11 research/router_stage0_m2.py --part folds       # six small LoRAs, each scored on its own held-out intents
  python3.11 research/router_stage0_m2.py --part big         # qwen2.5:7b-instruct (Ollama) on all 13,078 messages
  python3.11 research/router_stage0_m2.py --part summary     # joins the two, applies the registered gate, writes the result
`folds` and `big` can run at the same time. Everything caches under ~/slmesh-work/m2/, so a crash resumes (not a re-run).
REAL data: Banking77 (CC BY 4.0). Fold f's small model trains only on train-file messages of the other folds' intents, with the L5
recipe unchanged (research/train_banking77_lora.py HYPER and SYSTEM["security"]); it never sees fold f's intents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

WORK = Path.home() / "slmesh-work" / "m2"
FOLDS = HERE / "data" / "banking77_v1" / "router_folds.json"
RESULT = HERE / "results" / "block_m2_stage0.json"
COST = {"small": 1.0, "big": 8.0}  # slmesh/cards: qwen3-0.6b-sms-lora 1.0, qwen2.5-7b-instruct 8.0
GATE_POOLED, GATE_FOLD, GATE_FOLDS_NEEDED = 0.05, 0.03, 4
CHUNK = 300


def load_messages(folds_path: Path = FOLDS) -> list[dict]:
    """Every Banking77 message (train file, then test file; de-duplicated as in make_banking77.py) with its fold and label."""
    from make_banking77 import SECURITY, read
    spec = json.loads(Path(folds_path).read_text())
    fold_of = {i: f["fold"] for f in spec["folds"] for i in f["intents"]}
    out = []
    for split in ("train", "test"):
        for idx, r in enumerate(read(split)):
            out.append({"key": f"{split}:{idx}", "split": split, "text": r["text"], "intent": r["intent"],
                        "label": "scam" if r["intent"] in SECURITY else "benign", "fold": fold_of[r["intent"]]})
    return out


def train_fold(f: int, msgs: Sequence[dict], work: Path, make_trainer: Callable[[], object]) -> Path:
    """Train fold f's small model on train-file messages of the other folds. Resumes if its adapter already exists."""
    from train_banking77_lora import SYSTEM
    tr = make_trainer()
    adapter = work / f"fold{f}" / "adapter"
    if (adapter / tr.adapter_file).exists():
        return adapter
    sec = {"scam": "security", "benign": "other"}
    rows = [m for m in msgs if m["split"] == "train" and m["fold"] != f]
    ex = [{"messages": [{"role": "system", "content": SYSTEM["security"]}, {"role": "user", "content": m["text"]}],
           "completion": tr.completions[sec[m["label"]]]} for m in rows]
    return tr.train(ex, work / f"fold{f}")


def score_fold(f: int, msgs: Sequence[dict], adapter: Path, work: Path, make_trainer: Callable[[], object]) -> list[float]:
    """p(security) for every message of fold f, in chunks of 300 cached to disk so a crash keeps finished chunks."""
    from train_banking77_lora import SYSTEM
    tr = make_trainer()
    items = [m for m in msgs if m["fold"] == f]
    cache = work / f"fold{f}" / "scores.jsonl"
    done: list[float] = [p for line in (open(cache) if cache.exists() else []) for p in json.loads(line)]
    for i in range(len(done), len(items), CHUNK):
        part = items[i:i + CHUNK]
        probs = tr.score_multiclass([[{"role": "system", "content": SYSTEM["security"]}, {"role": "user", "content": m["text"]}]
                                     for m in part], adapter)
        with open(cache, "a") as fh:
            fh.write(json.dumps([p["security"] for p in probs]) + "\n")
        done.extend(p["security"] for p in probs)
        print(f"fold {f}: scored {min(i + CHUNK, len(items))}/{len(items)}", flush=True)
    return done


def big_answers(msgs: Sequence[dict], work: Path, ask: Callable[[str], str]) -> list[str]:
    work.mkdir(parents=True, exist_ok=True)
    f = work / "big.jsonl"
    done = [json.loads(line)["raw"] for line in open(f)] if f.exists() else []
    with open(f, "a") as out:
        for i in range(len(done), len(msgs)):
            raw = ask(msgs[i]["text"])
            out.write(json.dumps({"i": i, "raw": raw}) + "\n")
            out.flush()
            done.append(raw)
            if (i + 1) % 500 == 0:
                print(f"big: {i + 1}/{len(msgs)}", flush=True)
    return done


def build_table(msgs: Sequence[dict], p_security: dict[str, float], big_raw: Sequence[str],
                parse: Callable[[str], str | None]) -> list[dict]:
    """One row per message: fold, label, and the verdict and cost of each route. p_security is keyed by message key."""
    if len(big_raw) != len(msgs):
        raise ValueError("need one 7B answer per message")
    rows = []
    for m, raw in zip(msgs, big_raw):
        p = p_security[m["key"]]
        rows.append({"key": m["key"], "fold": m["fold"], "intent": m["intent"], "text": m["text"], "label": m["label"],
                     "p_security": p, "routes": {"small": {"verdict": "scam" if p >= 0.5 else "benign", "cost": COST["small"]},
                                                 "big": {"verdict": parse(raw), "cost": COST["big"]}}})
    return rows


def evaluate(table: Sequence[dict]) -> dict:
    """Per-fold and pooled reward of each route and the oracle, headroom, and the registered gate."""
    from slmesh.learn.reward_guard import RewardGuard

    def stats(rows):
        g = RewardGuard([{"text": r["text"], "label": r["label"], "routes": r["routes"]} for r in rows])
        ref = g.reference()
        best = max(ref["small"]["reward"], ref["big"]["reward"])
        return {"n": len(rows), "scam": g.pos, "small": ref["small"], "big": ref["big"], "oracle": ref["oracle"],
                "headroom": ref["oracle"]["reward"] - best}
    folds = sorted({r["fold"] for r in table})
    per = {str(f): stats([r for r in table if r["fold"] == f]) for f in folds}
    pooled = stats(list(table))
    n_ok = sum(v["headroom"] >= GATE_FOLD for v in per.values())
    return {"per_fold": per, "pooled": pooled, "folds_with_headroom": n_ok,
            "gate": {"pooled_min": GATE_POOLED, "fold_min": GATE_FOLD, "folds_needed": GATE_FOLDS_NEEDED,
                     "pass": bool(pooled["headroom"] >= GATE_POOLED and n_ok >= GATE_FOLDS_NEEDED)}}


def _trainer_factory():
    from train_banking77_lora import HYPER
    from slmesh.learn.trainers.mlx_lora import MlxLoraTrainer
    return lambda: MlxLoraTrainer({"model": "mlx-community/Qwen3-0.6B-bf16", "python": "/opt/homebrew/bin/python3.11",
                                   "labels": ["security", "other"], **HYPER})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["folds", "big", "summary"])
    ap.add_argument("--fold", type=int, help="only this fold (for --part folds)")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    msgs = load_messages()
    if a.part == "folds":
        make = _trainer_factory()
        for f in ([a.fold] if a.fold is not None else range(6)):
            t0 = time.time()
            adapter = train_fold(f, msgs, WORK, make)
            print(f"fold {f}: adapter ready ({round(time.time() - t0)} s)", flush=True)
            score_fold(f, msgs, adapter, WORK, make)
    elif a.part == "big":
        from router_headroom_m1 import ask
        big_answers(msgs, WORK, ask)
    else:
        from router_headroom_m1 import verdict
        p = {}
        for f in range(6):
            items = [m for m in msgs if m["fold"] == f]
            ps = [x for line in open(WORK / f"fold{f}" / "scores.jsonl") for x in json.loads(line)]
            assert len(ps) == len(items), f"fold {f}: {len(ps)} scores for {len(items)} messages"
            p.update({m["key"]: x for m, x in zip(items, ps)})
        raw = [json.loads(line)["raw"] for line in open(WORK / "big.jsonl")]
        table = build_table(msgs, p, raw, verdict)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in table)
        (WORK / "table.jsonl").write_text(body)
        res = evaluate(table)
        res.update({"REAL_DATA": True, "n": len(table), "costs": COST, "table_sha256": hashlib.sha256(body.encode()).hexdigest(),
                    "big_unparsed": sum(r["routes"]["big"]["verdict"] is None for r in table),
                    "small_train_seconds": {str(f): None for f in range(6)}})
        RESULT.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "per_fold"}, indent=1))
        for f, v in res["per_fold"].items():
            print(f, v["n"], "headroom", round(v["headroom"], 4), "small", round(v["small"]["reward"], 3),
                  "big", round(v["big"]["reward"], 3), "oracle", round(v["oracle"]["reward"], 3))


if __name__ == "__main__":
    main()
