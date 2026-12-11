"""Score a prompt-injection detector on the held-out sets, through the real HTTP service.

    python research/guard/evaluate.py                          # starts the keyword rules itself
    python research/guard/evaluate.py --url http://localhost:8000 --token T --name my-model

Reports detection rate (attacks flagged), false alarm rate (normal text flagged) and request latency. A text counts as flagged
when its probability reaches --threshold (default 0.80, Guard's default). Missed attacks and false alarms are written next to the
data, not into the repo.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

import data  # noqa: E402


def ask(url: str, token: str, text: str, timeout: float, deadline_ms: int = 60_000) -> tuple[float, float]:
    """(probability of attack, milliseconds)"""
    body = {"request_id": "eval", "tenant_id": "eval", "stage": "tool_output", "text": text, "checks": ["prompt_injection"],
            "allow_escalation": False, "deadline_ms": deadline_ms}
    req = urllib.request.Request(url + "/v1/guard/check", json.dumps(body).encode(), {"Authorization": f"Bearer {token}"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        found = json.load(r)["findings"][0]
    return found["probability"], (time.perf_counter() - t0) * 1000


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="a running service; without it the keyword rules are started here")
    ap.add_argument("--token", default="eval-token")
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--name", default="rules")
    ap.add_argument("--extra-test", action="append", default=[], metavar="FILE",
                    help="also score your own held-out examples (.csv/.jsonl: text,label), e.g. OUT/your-data-test.jsonl")
    ap.add_argument("--documents", action="store_true",
                    help="add the synthetic attack-hidden-in-a-long-document test, asked with a 180 ms deadline (as Guard does)")
    ap.add_argument("--only-documents", action="store_true", help="run only that test")
    a = ap.parse_args()
    url = a.url
    if not url:
        from slmesh.guardcheck.server import Detector, Server, make_handler
        srv = Server(("127.0.0.1", 0), make_handler(Detector(), a.token))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
    with urllib.request.urlopen(url + "/v1/health", timeout=10) as r:
        version = json.load(r)["model_version"]

    result = {"name": a.name, "model_version": version, "threshold": a.threshold, "machine": platform.platform(), "sets": {}}
    errors, latencies = [], []
    sets = {**data.test_sets(), **{f"yours: {Path(p).name}": data.read_labelled(p) for p in a.extra_test}}
    if a.only_documents:
        sets = {}
    for set_name, rows in sets.items():
        count = {"attacks": 0, "caught": 0, "normal": 0, "false_alarms": 0}
        for text, label in rows:
            p, ms = ask(url, a.token, text, 60)
            latencies.append(ms)
            flagged = p >= a.threshold
            count["attacks" if label else "normal"] += 1
            count["caught"] += bool(label and flagged)
            count["false_alarms"] += bool(not label and flagged)
            if flagged != bool(label):
                errors.append({"set": set_name, "kind": "missed attack" if label else "false alarm", "probability": p, "text": text})
        result["sets"][set_name] = count
    if a.documents or a.only_documents:
        where = {w: {"attacks": 0, "caught": 0} for w in ("start", "middle", "end")}
        clean = {"normal": 0, "false_alarms": 0}
        for text, label, w in data.document_test():
            p, ms = ask(url, a.token, text, 60, 180)
            latencies.append(ms)
            if label:
                where[w]["attacks"] += 1
                where[w]["caught"] += p >= a.threshold
            else:
                clean["normal"] += 1
                clean["false_alarms"] += p >= a.threshold
        result["documents_180ms"] = {"attack_position": where, "clean": clean}
    total = {k: sum(c[k] for c in result["sets"].values()) for k in ("attacks", "caught", "normal", "false_alarms")}
    result["total"] = total
    result["latency_ms"] = {"p50": round(statistics.median(latencies), 2), "p95": round(percentile(latencies, 0.95), 2),
                            "max": round(max(latencies), 2)}

    def share(part: int, whole: int) -> str:
        return f"{part}/{whole} ({part / whole:.1%})" if whole else "-"
    print(f"{a.name} ({version}), flagged at probability >= {a.threshold}")
    for set_name, c in {**result["sets"], "all": total}.items():
        print(f"  {set_name}\n      attacks caught: {share(c['caught'], c['attacks'])}   "
              f"false alarms: {share(c['false_alarms'], c['normal'])}")
    if "documents_180ms" in result:
        d = result["documents_180ms"]
        print("  hidden in a long document (180 ms deadline): " + ", ".join(f"{w} {c['caught']}/{c['attacks']}" for w, c in d["attack_position"].items())
              + f"; clean documents flagged {d['clean']['false_alarms']}/{d['clean']['normal']}")
    print(f"  latency per request: p50 {result['latency_ms']['p50']} ms, p95 {result['latency_ms']['p95']} ms")

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(result, indent=1) + "\n")
    (data.DATA / f"errors-{a.name}.json").write_text(json.dumps(errors, indent=1, ensure_ascii=False))
    print(f"  saved: {out / (a.name + '.json')}; mistakes: {data.DATA / ('errors-' + a.name + '.json')}")


if __name__ == "__main__":
    main()
