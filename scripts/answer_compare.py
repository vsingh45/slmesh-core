"""Compare the Cisco node's free-text answers with a general 7B model's on the messages the topic router sent to Cisco.
  python scripts/answer_compare.py generate  RESULT.json [RESULT2.json ...] WORKDIR   # answers from both models, cached
  python scripts/answer_compare.py blind     WORKDIR                                   # writes judge_input.jsonl (A/B shuffled, seed 0)
  python scripts/answer_compare.py unblind   WORKDIR                                   # reads judge_output.jsonl, prints the tally
Messages: those with expect == "security" in the route_check results that reached the `security` node (correctly routed).
Both models get the same system prompt, temperature 0, at most 400 new tokens. Cisco: llama-server (GGUF below, started and stopped
here); the general model: Ollama qwen2.5:7b-instruct. Models run one after the other, never together. SYNTHETIC messages, an LLM judge
(a separate agent that sees only the message and two unlabelled answers): a demo of the tool, not evidence for a paper.
Decision rule written before the run: Cisco is "better" only if it wins at least 60% of the non-tied comparisons and the two-sided
sign-test p-value is below 0.05; otherwise "not shown better".
"""
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SYSTEM = "You are a helpful assistant. Answer in at most 150 words, with practical steps where they apply."
GGUF = Path.home() / "slmesh-models" / "foundation-sec-1.1-8b-instruct-q4_k_m.gguf"
PORT, OLLAMA, GENERAL = 8081, "http://localhost:11434/api/chat", "qwen2.5:7b-instruct"


def routed_security(results: list[dict]) -> list[dict]:
    """Messages expected to be security that reached the security node, in file order (ids made unique by file index)."""
    out = []
    for k, res in enumerate(results):
        for r in res["rows"]:
            if r["expect"] == "security" and "security" in r["reached"]:
                out.append({"id": f"f{k}-{r['id']}", "text": r["text"]})
    return out


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def tally(votes: list[str]) -> dict:
    """votes: "cisco", "general" or "tie" per message."""
    w, l, t = votes.count("cisco"), votes.count("general"), votes.count("tie")
    share = w / (w + l) if w + l else 0.0
    p = sign_test(w, l)
    return {"cisco_wins": w, "general_wins": l, "ties": t, "cisco_share_of_decided": share, "sign_test_p": p,
            "cisco_better": bool(w + l and share >= 0.6 and p < 0.05)}


def blind(items: list[dict], answers: dict, seed: int = 0) -> tuple[list[dict], dict]:
    """judge_input rows (message, A, B) and the key {id: "cisco" side}."""
    rng = random.Random(seed)
    rows, key = [], {}
    for it in items:
        cisco_is_a = rng.random() < 0.5
        a, b = (answers["cisco"][it["id"]], answers["general"][it["id"]])
        rows.append({"id": it["id"], "message": it["text"], "A": a if cisco_is_a else b, "B": b if cisco_is_a else a})
        key[it["id"]] = "A" if cisco_is_a else "B"
    return rows, key


def start_server(log):
    proc = subprocess.Popen(["llama-server", "-m", str(GGUF), "--jinja", "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096",
                             "-np", "1"], stdout=log, stderr=log)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited while starting")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
            return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("llama-server did not become healthy")


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def ask_cisco(text: str) -> str:
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], "temperature": 0, "max_tokens": 400}
    return post(f"http://127.0.0.1:{PORT}/v1/chat/completions", body)["choices"][0]["message"]["content"] or ""


def ask_general(text: str) -> str:
    body = {"model": GENERAL, "stream": False, "options": {"temperature": 0, "num_predict": 400, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    return post(OLLAMA, body)["message"]["content"]


def cached(path: Path, items: list[dict], ask) -> dict:
    done = {}
    if path.exists():
        done = {json.loads(line)["id"]: json.loads(line)["answer"] for line in open(path)}
    with open(path, "a") as f:
        for it in items:
            if it["id"] not in done:
                done[it["id"]] = ask(it["text"])
                f.write(json.dumps({"id": it["id"], "answer": done[it["id"]]}) + "\n")
                f.flush()
                print(len(done), "/", len(items), flush=True)
    return done


def main(argv: list[str]):
    cmd, work = argv[0], Path(argv[-1])
    work.mkdir(parents=True, exist_ok=True)
    if cmd == "generate":
        items = routed_security([json.load(open(p)) for p in argv[1:-1]])
        (work / "items.json").write_text(json.dumps(items))
        with open(work / "llama-server.log", "a") as log:
            proc = start_server(log)
            try:
                cisco = cached(work / "answers_cisco.jsonl", items, ask_cisco)
            finally:
                proc.terminate()
                proc.wait(timeout=60)
        general = cached(work / "answers_general.jsonl", items, ask_general)
        print("answers:", len(items), "each")
    elif cmd == "blind":
        items = json.loads((work / "items.json").read_text())
        ans = {m: {json.loads(line)["id"]: json.loads(line)["answer"] for line in open(work / f"answers_{m}.jsonl")}
               for m in ("cisco", "general")}
        rows, key = blind(items, ans)
        (work / "judge_input.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (work / "key.json").write_text(json.dumps(key))
        words = {m: sum(len(a.split()) for a in ans[m].values()) / len(ans[m]) for m in ans}
        print("judge_input.jsonl written;", len(rows), "items; mean words", words)
    elif cmd == "unblind":
        key = json.loads((work / "key.json").read_text())
        out = [json.loads(line) for line in open(work / "judge_output.jsonl")]
        votes = ["tie" if o["winner"] == "tie" else ("cisco" if o["winner"] == key[o["id"]] else "general") for o in out]
        res = {**tally(votes), "n": len(votes)}
        (work / "tally.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
