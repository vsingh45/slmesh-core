"""Block L16 stage 1 answers (PLAN.md, registered): one model answers the registered tasks, one model at a time, every answer cached.
  /opt/homebrew/bin/python3.11 research/l16_answers.py cisco|llama|qwen [task ...]
Models: cisco = Foundation-sec 1.1 8B Instruct Q4_K_M through its own llama-server; llama = Ollama llama3.1:8b; qwen = Ollama
qwen2.5:7b-instruct. Prompts are the datasets' own (see l16_data.py), sent as the single user turn; temperature 0; fixed token limits.
Cisco and Llama answer all seven tasks; Qwen answers mcq, rcm, rcm2021, fresh_rcm and mmlu_heldout (not the severity tasks).
A crash resumes from ~/slmesh-work/l16/answers/ (one JSON line per answer). Never run two models at once.
"""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import l16_data as D  # noqa: E402

WORK = Path.home() / "slmesh-work" / "l16" / "answers"
GGUF = Path.home() / "slmesh-models" / "foundation-sec-1.1-8b-instruct-q4_k_m.gguf"
PORT, OLLAMA = 8081, "http://localhost:11434"
OLLAMA_MODEL = {"llama": "llama3.1:8b", "qwen": "qwen2.5:7b-instruct"}
ALL_TASKS = ("mcq", "mmlu_heldout", "rcm", "rcm2021", "fresh_rcm", "vsp", "fresh_vsp")
QWEN_TASKS = ("mcq", "mmlu_heldout", "rcm", "rcm2021", "fresh_rcm")
MATRIX = {"cisco": ALL_TASKS, "llama": ALL_TASKS, "qwen": QWEN_TASKS}
MAX_TOKENS = {"mcq": 16, "mmlu_heldout": 16, "rcm": 512, "rcm2021": 512, "fresh_rcm": 512, "vsp": 640, "fresh_vsp": 640}


def items_for(task: str) -> list[dict]:
    """[{id, prompt, gt}] for a task; gt is a letter, a CWE id or a CVSS vector string."""
    if task == "mcq":
        return [{"id": f"mcq:{i}", "prompt": r["Prompt"], "gt": r["GT"].strip()} for i, r in enumerate(D.load_tsv("cti-mcq"))]
    if task in ("rcm", "rcm2021", "vsp"):
        name = {"rcm": "cti-rcm", "rcm2021": "cti-rcm-2021", "vsp": "cti-vsp"}[task]
        return [{"id": f"{task}:{i}", "prompt": r["Prompt"], "gt": r["GT"].strip()} for i, r in enumerate(D.load_tsv(name))]
    if task in ("fresh_rcm", "fresh_vsp"):
        template = D.load_tsv("cti-rcm" if task == "fresh_rcm" else "cti-vsp")[0]["Prompt"]
        rows = [json.loads(line) for line in open(D.DATA / "fresh_cves.jsonl")]
        key = "cwe" if task == "fresh_rcm" else "vector"
        return [{"id": f"{task}:{r['id']}", "prompt": D.cve_prompt(template, r["description"]), "gt": r[key]} for r in rows]
    if task == "mmlu_heldout":
        rows = [json.loads(line) for line in open(D.DATA / "mmlu_1500.jsonl")]
        return [{"id": r["id"], "prompt": D.mcq_prompt(r["question"], r["options"]), "gt": r["answer"]} for r in rows if r["split"] == "heldout"]
    raise ValueError(f"unknown task {task}")


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())


def ask_cisco(prompt: str, max_tokens: int) -> tuple[str, bool]:
    d = post(f"http://127.0.0.1:{PORT}/v1/chat/completions",
             {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens})
    ch = d["choices"][0]
    return ch["message"]["content"] or "", ch.get("finish_reason") == "length"


def ask_ollama(model: str):
    def ask(prompt: str, max_tokens: int) -> tuple[str, bool]:
        d = post(f"{OLLAMA}/api/chat", {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
                                        "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096}})
        return d["message"]["content"], d.get("done_reason") == "length"
    return ask


def run_task(items: list[dict], cache: Path, ask, max_tokens: int, every: int = 25) -> dict:
    """Ask about every item not yet cached; one JSON line per answer, flushed at once."""
    done = {}
    if cache.exists():
        done = {json.loads(line)["id"]: json.loads(line) for line in open(cache)}
    todo = [it for it in items if it["id"] not in done]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "a") as f:
        for n, it in enumerate(todo, 1):
            start = time.time()
            raw, truncated = ask(it["prompt"], max_tokens)
            rec = {"id": it["id"], "raw": raw, "truncated": truncated, "seconds": round(time.time() - start, 2)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[it["id"]] = rec
            if n % every == 0 or n == len(todo):
                print(f"{cache.stem}: {n}/{len(todo)} new answers", flush=True)
    return done


def start_server(log) -> subprocess.Popen:
    # --cache-ram 0: llama-server's host-memory prompt cache (8 GB by default) pushed a 32 GB Mac into swap during the L16 run.
    proc = subprocess.Popen(["llama-server", "-m", str(GGUF), "--jinja", "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", "-np", "1",
                             "--cache-ram", "0"], stdout=log, stderr=log)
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


def model_meta(model: str) -> dict:
    if model == "cisco":
        h = hashlib.sha256()
        with open(GGUF, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        return {"model": GGUF.name, "sha256": h.hexdigest(), "runtime": "llama-server (llama.cpp), chat template from the GGUF (--jinja)"}
    tags = json.loads(urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=30).read())["models"]
    t = next(m for m in tags if m["name"] == OLLAMA_MODEL[model])
    return {"model": t["name"], "digest": t["digest"], "details": t.get("details"), "runtime": "Ollama"}


def main(model: str, tasks: list[str]):
    if model not in MATRIX:
        raise SystemExit(__doc__)
    tasks = tasks or [t for t in ALL_TASKS if t in MATRIX[model]]
    bad = [t for t in tasks if t not in MATRIX[model]]
    if bad:
        raise SystemExit(f"{model} is not registered to answer {bad}")
    WORK.mkdir(parents=True, exist_ok=True)
    proc = None
    try:
        if model == "cisco":
            proc = start_server(open(WORK / "llama-server.log", "a"))
        ask = ask_cisco if model == "cisco" else ask_ollama(OLLAMA_MODEL[model])
        for task in tasks:
            run_task(items_for(task), WORK / f"{model}_{task}.jsonl", ask, MAX_TOKENS[task])
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=60)
    (WORK / f"meta_{model}.json").write_text(json.dumps(model_meta(model), indent=1))
    print("done:", model, tasks)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
