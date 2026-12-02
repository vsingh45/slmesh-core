"""Block L15 stages 0 and 1 (PLAN.md): choose a Cisco prompt on fresh development data, then the gate on fresh confirmation data.
Pre-registered; one run.
  /opt/homebrew/bin/python3.11 research/cisco_prompt_l15.py
Starts its own llama-server (same GGUF and settings as L14), asks three fixed prompts about DEV, applies the registered choice rule,
asks only the chosen prompt about CONFIRM and the drift test, then stops the server. Answers are cached per prompt in
~/slmesh-work/l15/, so a crash resumes (not a re-run). Writes research/results/block_l15_gate.json, which stage 2 reads.
REAL data (CC BY 4.0); the security grouping is ours.
"""
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cisco_gate_l14 as G  # noqa: E402  (L14's sets, rates, cache, server and registered formula)
from router_headroom_m1 import SYSTEM as P0_SYSTEM, rd, verdict  # noqa: E402

WORK = Path.home() / "slmesh-work" / "l15"
RESULT = HERE / "results" / "block_l15_gate.json"
DEV_SIZE, SEED_DEV, SEED_EXAMPLES, STREAM_B_SEED, STREAM_B_SIZE = 1000, 18, 18, 17, 618
DEV_MAX_FALSE_ALARM = 0.02
G1_MIN_PRECISION, G2_MIN_RECALL_FAMILIAR, G3_MIN_RECALL_DRIFT, G4_MAX_FALSE_ALARM = 0.60, 0.75, 0.70, 0.02

P1_SYSTEM = ("You triage customer messages for a bank. Answer with exactly one word. Answer security if the customer reports or "
             "asks about a card, account, payment or phone that may have been taken, used or accessed without their knowledge or "
             "permission: a card payment, direct debit, charge or cash withdrawal they do not recognise or did not make; a card or "
             "phone that is lost, stolen or missing; a card or account that may be compromised. Answer other for everything else, "
             "including questions about fees, limits, top-ups, transfers, exchange rates and card delivery.")


def fresh_sets(train: list[dict], heldout: list[dict]) -> dict[str, list[int]]:
    """DEV and CONFIRM from the 2,282 train rows that no L14 run used (not cold start, gate, stream A or stream B)."""
    from sklearn.model_selection import train_test_split
    s = G.split_sets(train, heldout)
    unused = s["unused_train"]
    _, rest = train_test_split(unused, train_size=STREAM_B_SIZE, random_state=STREAM_B_SEED,
                               stratify=[train[i]["label"] for i in unused])  # stream B's draw (checked_loop_l14.load_sets)
    dev, confirm = train_test_split(rest, train_size=DEV_SIZE, random_state=SEED_DEV, stratify=[train[i]["label"] for i in rest])
    return {"dev": dev, "confirm": confirm, "drift_test": s["drift_test"]}


def examples(train: list[dict], cold_idx: list[int], seed: int = SEED_EXAMPLES) -> list[tuple[str, str]]:
    """The 8 labelled examples of P2, from the cold start only: one per familiar security intent, plus 4 "other" at random."""
    rng = random.Random(seed)
    cold = sorted(cold_idx)
    pick = []
    for intent in sorted({train[i]["intent"] for i in cold if train[i]["label"] == "security"}):
        pick.append(rng.choice([i for i in cold if train[i]["intent"] == intent]))
    pick += rng.sample([i for i in cold if train[i]["label"] == "other"], 4)
    rng.shuffle(pick)
    return [(train[i]["text"], train[i]["label"]) for i in pick]


def build_prompts(train: list[dict], cold_idx: list[int]) -> list[dict]:
    return [{"id": "P0", "system": P0_SYSTEM, "examples": []},
            {"id": "P1", "system": P1_SYSTEM, "examples": []},
            {"id": "P2", "system": P1_SYSTEM, "examples": examples(train, cold_idx)}]


def messages(prompt: dict, text: str) -> list[dict]:
    turns = [m for t, lab in prompt["examples"] for m in ({"role": "user", "content": t}, {"role": "assistant", "content": lab})]
    return [{"role": "system", "content": prompt["system"]}, *turns, {"role": "user", "content": text}]


def length(prompt: dict) -> int:
    return len(prompt["system"]) + sum(len(t) + len(lab) for t, lab in prompt["examples"])


def make_ask(prompt: dict):
    def ask(text: str) -> str:
        body = {"messages": messages(prompt, text), "temperature": 0, "max_tokens": 8}
        req = urllib.request.Request(f"http://127.0.0.1:{G.PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"] or ""
    return ask


def choose(dev_rates: dict[str, dict], prompts: list[dict]) -> str | None:
    """Registered rule: among prompts with DEV false-alarm rate <= 0.02, the highest DEV security recall; a tie goes to the shorter."""
    ok = [p for p in prompts if dev_rates[p["id"]]["false_alarm"] <= DEV_MAX_FALSE_ALARM]
    if not ok:
        return None
    return max(ok, key=lambda p: (dev_rates[p["id"]]["recall"], -length(p)))["id"]


def judge(confirm: dict, drift: dict) -> dict:
    """The four registered gate criteria; all are needed."""
    prec = G.kept_precision(confirm["recall"], confirm["false_alarm"])
    g = {"G1": prec >= G1_MIN_PRECISION, "G2": confirm["recall"] >= G2_MIN_RECALL_FAMILIAR,
         "G3": drift["recall"] >= G3_MIN_RECALL_DRIFT,
         "G4": confirm["false_alarm"] <= G4_MAX_FALSE_ALARM and drift["false_alarm"] <= G4_MAX_FALSE_ALARM}
    return {"kept_security_label_precision": prec, **g, "gate_pass": all(g.values())}


def load_chosen(path: Path = RESULT) -> str:
    """Stage 2's entry check: the id of the chosen prompt, only if the registered gate passed."""
    if not path.exists():
        raise SystemExit(f"{path.name} not found: run cisco_prompt_l15.py first")
    res = json.loads(path.read_text())
    if not res.get("verdict", {}).get("gate_pass"):
        raise SystemExit("L15 gate not passed: stage 2 must not run (PLAN.md block L15)")
    return res["chosen"]


def cache_of(prompt_id: str) -> Path:
    return WORK / f"cisco_{prompt_id}.jsonl"


def main():
    train, held = rd(G.DATA / "security_train.jsonl"), rd(G.DATA / "security_test_heldout_intent.jsonl")
    sets = fresh_sets(train, held)
    cold = G.split_sets(train, held)["cold_start"]
    prompts = build_prompts(train, cold)
    pairs = lambda rows, idx, prefix: [(f"{prefix}:{i}", rows[i]["text"]) for i in idx]  # noqa: E731
    dev_pairs, conf_pairs = pairs(train, sets["dev"], "train"), pairs(train, sets["confirm"], "train")
    drift_pairs = pairs(held, sets["drift_test"], "held")
    verd = lambda got, ps: [verdict(got[k]["raw"]) for k, _ in ps]  # noqa: E731
    lab = lambda rows, idx: [rows[i]["label"] for i in idx]  # noqa: E731
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "llama-server.log", "a") as log:
        proc = G.start_server(log)
        try:
            dev_rates, secs = {}, []
            for p in prompts:
                got = G.answers(dev_pairs, cache_of(p["id"]), make_ask(p))
                dev_rates[p["id"]] = G.rates(lab(train, sets["dev"]), verd(got, dev_pairs))
                secs += [got[k]["seconds"] for k, _ in dev_pairs]
            chosen = choose(dev_rates, prompts)
            confirm = drift = None
            if chosen:
                p = next(x for x in prompts if x["id"] == chosen)
                got = G.answers(conf_pairs + drift_pairs, cache_of(chosen), make_ask(p))
                confirm = G.rates(lab(train, sets["confirm"]), verd(got, conf_pairs))
                drift = G.rates(lab(held, sets["drift_test"]), verd(got, drift_pairs))
        finally:
            proc.terminate()
            proc.wait(timeout=60)
    verdict_ = judge(confirm, drift) if chosen else {"gate_pass": False, "reason": "no prompt had a DEV false-alarm rate <= 0.02"}
    secs.sort()
    out = {"REAL_DATA": True, "block": "L15", "stage": "0+gate", "model": G.GGUF.name,
           "prompts": {p["id"]: {"system": p["system"], "examples": p["examples"]} for p in prompts},
           "thresholds": {"dev_max_false_alarm": DEV_MAX_FALSE_ALARM, "G1_min_precision": G1_MIN_PRECISION,
                          "G2_min_recall_familiar": G2_MIN_RECALL_FAMILIAR, "G3_min_recall_drift": G3_MIN_RECALL_DRIFT,
                          "G4_max_false_alarm": G4_MAX_FALSE_ALARM},
           "set_sizes": {k: len(v) for k, v in sets.items()},
           "set_security_counts": {"dev": sum(train[i]["label"] == "security" for i in sets["dev"]),
                                   "confirm": sum(train[i]["label"] == "security" for i in sets["confirm"]),
                                   "drift_test": sum(held[i]["label"] == "security" for i in sets["drift_test"])},
           "sets_sha256": hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest(),
           "dev": dev_rates, "chosen": chosen, "confirm": confirm, "drift_test": drift, "verdict": verdict_,
           "seconds_per_message_dev": {"mean": sum(secs) / len(secs), "median": secs[len(secs) // 2], "max": secs[-1]}}
    RESULT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
