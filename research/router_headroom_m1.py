"""Block M1 (PLAN.md): is there headroom for a router on Banking77 security, unseen intents? Pre-registered; one run.
  python3.11 research/router_headroom_m1.py
Routes: small = the Banking77 LoRA security view (cached scores of seeds 0-4, written by train_banking77_lora.py);
        big   = qwen2.5:7b-instruct through Ollama, temperature 0, same system prompt as the LoRA. REAL data (CC BY 4.0).
The 7B answers are cached in ~/slmesh-work/m1/big.jsonl, so a crash resumes (not a re-run). Needs Ollama running.
"""
import json
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slmesh.learn.reward_guard import RewardGuard  # noqa: E402
from slmesh.learn.rewards import RewardConfig  # noqa: E402

DATA = ROOT / "research" / "data" / "banking77_v1" / "security_test_heldout_intent.jsonl"
WORK = Path.home() / "slmesh-work"
M1 = WORK / "m1"
SEEDS = [0, 1, 2, 3, 4]
COST = {"small": 1.0, "big": 8.0}  # slmesh/cards: qwen3-0.6b-sms-lora 1.0, qwen2.5-7b-instruct 8.0
TO_TOOL = {"security": "scam", "other": "benign"}
GATE = 0.05
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b-instruct"
SYSTEM = ("You triage customer messages for a bank. Answer with exactly one word: security if the customer reports "
          "a payment or withdrawal they do not recognise, a compromised card, or a lost or stolen card or phone; "
          "otherwise other.")  # identical to the LoRA's prompt in train_banking77_lora.py


def rd(p):
    return [json.loads(line) for line in open(p)]


def ask(text: str) -> str:
    body = {"model": MODEL, "stream": False, "options": {"temperature": 0, "num_predict": 8, "num_ctx": 2048},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["message"]["content"]


def big_answers(rows):
    M1.mkdir(parents=True, exist_ok=True)
    f = M1 / "big.jsonl"
    done = [json.loads(line) for line in open(f)] if f.exists() else []
    with open(f, "a") as out:
        for i in range(len(done), len(rows)):
            rec = {"i": i, "raw": ask(rows[i]["text"])}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done.append(rec)
            if (i + 1) % 100 == 0:
                print(f"big: {i + 1}/{len(rows)}", flush=True)
    return [d["raw"] for d in done]


def verdict(raw: str):
    w = raw.strip().lower().split()[:1]
    return TO_TOOL.get(w[0].strip(".,:;!\"'`")) if w else None


def small_probs(seed):
    sub = "security" if seed == 0 else f"security_seed{seed}"
    chunks = [json.loads(line) for line in open(WORK / "banking77_lora" / sub / "scores_test_heldout_intent.jsonl")]
    return [p["security"] for c in chunks for p in c]


def main():
    rows = rd(DATA)
    raw = big_answers(rows)
    big_v = [verdict(r) for r in raw]
    unparsed = sum(v is None for v in big_v)
    cfg = RewardConfig()
    out = {"REAL_DATA": True, "n": len(rows), "model_big": MODEL, "costs": COST, "gate": GATE,
           "big_unparsed": unparsed, "big_unparsed_frac": unparsed / len(rows), "per_seed": {}}
    for s in SEEDS:
        p = small_probs(s)
        assert len(p) == len(rows)
        items = [{"text": r["text"], "label": TO_TOOL[r["label"]], "routes": {
            "small": {"verdict": "scam" if p[i] >= 0.5 else "benign", "cost": COST["small"]},
            "big": {"verdict": big_v[i], "cost": COST["big"]}}} for i, r in enumerate(rows)]
        g = RewardGuard(items, cfg)
        ref = g.reference()
        best_fixed = max(ref["small"]["reward"], ref["big"]["reward"])
        disagree = sum(it["routes"]["small"]["verdict"] != it["routes"]["big"]["verdict"] for it in items)
        curve = {}
        for tau in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99):  # descriptive only: small if p(security) or p(other) >= tau, else big
            routes = ["small" if max(p[i], 1 - p[i]) >= tau else "big" for i in range(len(rows))]
            m = g.metrics(routes)
            curve[str(tau)] = {"reward": m["reward"], "cost": m["cost"], "frac_big": routes.count("big") / len(rows)}
        out["per_seed"][str(s)] = {"small": ref["small"], "big": ref["big"], "oracle": ref["oracle"],
                                   "headroom": ref["oracle"]["reward"] - best_fixed, "best_fixed": best_fixed,
                                   "verdicts_differ": disagree, "confidence_cascade": curve}
    hs = [out["per_seed"][str(s)]["headroom"] for s in SEEDS]
    out["headroom_seed0"], out["headroom_median"] = hs[0], statistics.median(hs)
    out["gate_pass"] = bool(hs[0] >= GATE and statistics.median(hs) >= GATE)
    (ROOT / "research" / "results" / "block_m1_router_headroom.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))
    for s in SEEDS:
        print(s, {k: round(v, 4) if isinstance(v, float) else v for k, v in out["per_seed"][str(s)].items()
                  if k in ("headroom", "best_fixed", "verdicts_differ")})


if __name__ == "__main__":
    main()
