"""Block L14 stage 0 (PLAN.md): is Cisco's Foundation-sec accurate enough on the Banking77 security view to check training labels?
Pre-registered; one run.
  /opt/homebrew/bin/python3.11 research/cisco_gate_l14.py
Starts its own llama-server (the GGUF below), asks it about the gate sample and the drift stream, then stops it. Answers are cached in
~/slmesh-work/l14/cisco.jsonl keyed by source file and row, so a crash resumes (not a re-run) and stage 1 can reuse them.
REAL data (CC BY 4.0); the security grouping is ours.
"""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from router_headroom_m1 import SYSTEM, rd, verdict  # noqa: E402  (the registered prompt and parsing rule)

DATA = HERE / "data" / "banking77_v1"
WORK = Path.home() / "slmesh-work" / "l14"
GGUF = Path.home() / "slmesh-models" / "foundation-sec-1.1-8b-instruct-q4_k_m.gguf"
PORT = 8081
PREVALENCE = 465 / 8400   # share of security messages in security_train
NOISE = 0.2
G1_MIN_PRECISION, G2_MIN_RECALL = 0.60, 0.50


def split_sets(train: list[dict], heldout: list[dict]) -> dict[str, list[int]]:
    """Row indices of every L14 set, exactly as registered."""
    from sklearn.model_selection import train_test_split

    def take(idx, n, seed):
        got, rest = train_test_split(idx, train_size=n, random_state=seed, stratify=[train[i]["label"] for i in idx])
        return got, rest

    cold, rest = take(list(range(len(train))), 500, 0)       # the same call as L7's cold start
    gate, rest = take(rest, 1000, 14)
    stream_a, unused = take(rest, 4000, 15)
    drift_stream, drift_test = train_test_split(list(range(len(heldout))), test_size=0.5, random_state=16,
                                                stratify=[r["intent"] for r in heldout])
    return {"cold_start": cold, "gate": gate, "stream_a": stream_a, "unused_train": unused,
            "drift_stream": drift_stream, "drift_test": drift_test}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def kept_precision(r: float, f: float, p: float = PREVALENCE, q: float = NOISE) -> float:
    """Share of kept "security" labels that are correct when a share q of labels is flipped (registered formula)."""
    good, bad = (1 - q) * p * r, q * (1 - p) * f
    return good / (good + bad) if good + bad > 0 else 0.0


def rates(labels: list[str], verdicts: list) -> dict:
    """labels: "security"/"other"; verdicts: "scam"/"benign"/None (M1's mapping). An unparsed answer counts in neither numerator."""
    sec = [v for lab, v in zip(labels, verdicts) if lab == "security"]
    oth = [v for lab, v in zip(labels, verdicts) if lab == "other"]
    hit, alarm = sum(v == "scam" for v in sec), sum(v == "scam" for v in oth)
    unparsed = sum(v is None for v in verdicts)
    return {"n": len(labels), "n_security": len(sec), "n_other": len(oth),
            "recall": hit / len(sec) if sec else 0.0, "recall_ci95": wilson(hit, len(sec)),
            "false_alarm": alarm / len(oth) if oth else 0.0, "false_alarm_ci95": wilson(alarm, len(oth)),
            "unparsed": unparsed, "unparsed_share": unparsed / len(labels) if labels else 0.0}


def judge(gate: dict, drift: dict) -> dict:
    prec = kept_precision(gate["recall"], gate["false_alarm"])
    g1, g2 = prec >= G1_MIN_PRECISION, drift["recall"] >= G2_MIN_RECALL
    return {"kept_security_label_precision": prec, "G1": g1, "drift_security_recall": drift["recall"], "G2": g2,
            "gate_pass": g1 and g2}


def answers(keys_texts: list[tuple[str, str]], cache: Path, ask, every: int = 100) -> dict[str, dict]:
    """Ask about every (key, text) not yet cached; one JSON line per answer, flushed at once."""
    done = {}
    if cache.exists():
        for line in open(cache):
            rec = json.loads(line)
            done[rec["key"]] = rec
    todo = [(k, t) for k, t in keys_texts if k not in done]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "a") as out:
        for i, (key, text) in enumerate(todo):
            start = time.time()
            rec = {"key": key, "raw": ask(text), "seconds": round(time.time() - start, 3)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[key] = rec
            if (i + 1) % every == 0 or i + 1 == len(todo):
                print(f"cisco: {i + 1}/{len(todo)} new answers", flush=True)
    return done


def ask_server(text: str) -> str:
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 8}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"] or ""


def start_server(log) -> subprocess.Popen:
    cmd = ["llama-server", "-m", str(GGUF), "--jinja", "--host", "127.0.0.1", "--port", str(PORT), "-c", "2048", "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited while starting; see its log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
            return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("llama-server did not become healthy in 10 minutes")


def main():
    train = rd(DATA / "security_train.jsonl")
    heldout = rd(DATA / "security_test_heldout_intent.jsonl")
    sets = split_sets(train, heldout)
    work = [(f"train:{i}", train[i]["text"]) for i in sets["gate"]] + [(f"held:{i}", heldout[i]["text"]) for i in sets["drift_stream"]]
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "llama-server.log", "a") as log:
        proc = start_server(log)
        try:
            got = answers(work, WORK / "cisco.jsonl", ask_server)
        finally:
            proc.terminate()
            proc.wait(timeout=60)
    gate = rates([train[i]["label"] for i in sets["gate"]], [verdict(got[f"train:{i}"]["raw"]) for i in sets["gate"]])
    drift = rates([heldout[i]["label"] for i in sets["drift_stream"]],
                  [verdict(got[f"held:{i}"]["raw"]) for i in sets["drift_stream"]])
    secs = sorted(got[k]["seconds"] for k, _ in work)
    out = {"REAL_DATA": True, "block": "L14", "stage": 0, "model": GGUF.name, "prevalence": PREVALENCE, "noise": NOISE,
           "thresholds": {"G1_min_precision": G1_MIN_PRECISION, "G2_min_recall": G2_MIN_RECALL},
           "set_sizes": {k: len(v) for k, v in sets.items()},
           "sets_sha256": hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest(),
           "gate_sample": gate, "drift_stream": drift, "verdict": judge(gate, drift),
           "seconds_per_message": {"mean": sum(secs) / len(secs), "median": secs[len(secs) // 2], "max": secs[-1]}}
    (HERE / "results" / "block_l14_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
