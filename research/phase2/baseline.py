"""Phase 2, step 1: a development baseline of every local base model, plain prompts. Development only: it guides what to try next and
supports no claim.
  ~/slmesh-work/venv-peft/bin/python research/phase2/baseline.py items            # build the item files (no model is run)
  ~/slmesh-work/venv-peft/bin/python research/phase2/baseline.py run [--smoke]    # one model at a time; every answer cached; resumable
  ~/slmesh-work/venv-peft/bin/python research/phase2/baseline.py report
Items come from development pools only. For MMLU and CyberMetric the half of the pool with an even text hash is used here and the odd
half is kept for a later final test; Banking77 uses its validation split (the test split is left alone); the CVEs are L17's
development CVEs (as in research/cwe_shortlist/dev.py), not the never-used ones.
"""
import csv
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH, ROOT = HERE.parent, HERE.parent.parent
sys.path[:0] = [str(RESEARCH), str(ROOT)]
import ctibench_l16 as C  # noqa: E402
import l16_answers as A  # noqa: E402
import l16_data as D  # noqa: E402

H = Path.home() / "slmesh-work"
WORK = H / "phase2"
N, SEED = 200, 7
MODELS = ["qwen3:0.6b", "llama3.2:1b", "gemma3:1b", "llama3.2:3b", "gemma2:latest", "llama3.1:8b", "qwen2.5:7b-instruct", "gemma4:e4b", "cisco"]
TASKS = {"cwe": 512, "security_mcq": 600, "general_mcq": 600, "intent": 24, "smishing": 8}      # task -> reply token limit
DEV_NOTE = "development only; no claim"


def read(p) -> list:
    return [json.loads(line) for line in open(p)]


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def dev_half(text: str) -> bool:
    return hashlib.sha256(norm(text).encode()).digest()[0] % 2 == 0


def draw(rows: list, n: int = N) -> list:
    return random.Random(SEED).sample(rows, n)


def build_items() -> dict:
    cve = read(H / "l17/data/cve_dev.jsonl")
    random.Random(5).shuffle(cve)
    out = {"cwe": [{"id": r["id"], "prompt": r["prompt"], "text": r["bare"], "gt": r["gt"]} for r in cve[:N]]}
    cm = json.load(open(H / "route-data/cm/CyberMetric-2000-v1.json"))["questions"]
    pool = [{"id": "cm:" + hashlib.sha256(q["question"].encode()).hexdigest()[:12],
             "prompt": D.mcq_prompt(q["question"], [q["answers"][k] for k in "ABCD"]), "gt": q["solution"].strip()}
            for q in cm if sorted(q["answers"]) == list("ABCD") and dev_half(q["question"])]
    out["security_mcq"] = draw(pool)
    import pandas as pd
    df = pd.read_parquet(D.DATA / "mmlu_test.parquet")
    df = df[df["subject"] != "computer_security"].reset_index(drop=True)
    used = {norm(r["question"]) for r in read(D.DATA / "mmlu_1500.jsonl")}
    asked = " ".join(norm(r.get("prompt", r.get("text", "")))
                     for p in [H / "l17/data/negatives_test.jsonl", H / "l18/test.jsonl"] for r in read(p))
    pool = []
    for i in draw(list(range(len(df))), len(df)):
        q = df.iloc[i]["question"]
        if len(pool) < N and dev_half(q) and norm(q) not in used and norm(q) not in asked:
            pool.append({"id": f"mmlu:{i}", "prompt": D.mcq_prompt(q, [str(c) for c in df.iloc[i]["choices"]]),
                         "gt": "ABCD"[int(df.iloc[i]["answer"])]})
    out["general_mcq"] = pool
    from l18 import banking_prompt
    labels = sorted({r["label"] for r in read(RESEARCH / "data/banking77_v1/multiclass_train.jsonl")})
    out["intent"] = [{"id": r["id"], "prompt": banking_prompt(r["text"], labels), "text": r["text"], "gt": r["label"]}
                     for r in draw(read(RESEARCH / "data/banking77_v1/multiclass_val.jsonl"))]
    out["smishing"] = [{"id": r["id"], "text": r["text"], "gt": r["label"],
                        "prompt": "Is this SMS message a scam (smishing) or benign? Reply with exactly one word: scam or benign.\nMessage: " + r["text"]}
                       for r in draw(read(RESEARCH / "data/smishing_dev_v1.jsonl"))]
    return out


def mcq_letter(raw: str) -> str | None:
    """A reply that starts with the letter; else the last "answer/option is X"; else the only letter named on its own line."""
    t = raw.strip().lstrip("*(# ")
    if t[:1] in tuple("ABCD") and (len(t) == 1 or t[1] in ").:*\n" or t[1:3] == " \n"):
        return t[0]
    said = re.findall(r"(?i:answer|option|choice)(?i:\s+is)?[\s:*(\[]*([ABCD])(?![A-Za-z])", raw)
    if said:
        return said[-1]
    alone = set(re.findall(r"(?m)^[\s*(]*([ABCD])[).:*]*\s*$", raw))
    return alone.pop() if len(alone) == 1 else None


def parse(task: str, raw: str, labels: list | None = None) -> str | None:
    if task in ("security_mcq", "general_mcq"):
        return mcq_letter(raw)
    if task == "cwe":
        return C.parse_cwe(raw)
    text = raw.strip().lower()
    if task == "smishing":
        found = re.findall(r"\b(scam|benign)\b", text)
        return found[0] if len(set(found)) == 1 else None
    clean = text.strip(" .\"'*`\n")
    exact = [x for x in labels if x.lower() == clean]
    if exact:
        return exact[0]
    inside = sorted((x for x in labels if x.lower() in text), key=len, reverse=True)
    return inside[0] if inside and all(x.lower() in inside[0].lower() for x in inside) else None


def gold(task: str, gt: str):
    return C.parse_cwe(gt) if task == "cwe" else gt


def ask_ollama(model: str):
    def ask(prompt: str, max_tokens: int):
        body = {"model": model, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096}}
        try:
            d = A.post(f"{A.OLLAMA}/api/chat", body)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            if "think" not in msg:
                raise RuntimeError(f"HTTP {e.code}: {msg[:200]}") from None
            body.pop("think")
            d = A.post(f"{A.OLLAMA}/api/chat", body)
        return d["message"]["content"], d.get("done_reason") == "length"
    return ask


def run_model(model: str, items: dict, cache_dir: Path, ask):
    failures = 0
    for task, limit in TASKS.items():
        cache = cache_dir / f"{model.replace(':', '_')}__{task}.jsonl"
        done = {r["id"] for r in read(cache)} if cache.exists() else set()
        with open(cache, "a") as f:
            for it in items[task]:
                if it["id"] in done:
                    continue
                rec, start = None, time.time()
                for attempt in (1, 2):
                    try:
                        raw, cut = ask(it["prompt"], limit)
                        rec = {"id": it["id"], "raw": raw, "truncated": cut}
                        break
                    except Exception as e:  # a model that errors on an item is recorded and counted wrong
                        error = str(e)[:300]
                        time.sleep(5 * attempt)
                if rec is None:
                    failures += 1
                    print(f"{model} {task} {it['id']}: failed: {error}", flush=True)
                    if failures >= 5:
                        raise RuntimeError(f"{model}: five items failed; model skipped")
                    rec = {"id": it["id"], "raw": "", "truncated": False, "error": error}
                else:
                    failures = 0
                rec["seconds"] = round(time.time() - start, 2)
                f.write(json.dumps(rec) + "\n")
                f.flush()
        print(f"{time.strftime('%H:%M')} {model} {task}: done", flush=True)


def run(smoke: bool):
    items = {t: read(WORK / "items" / f"{t}.jsonl") for t in TASKS}
    if smoke:
        items = {t: rows[:2] for t, rows in items.items()}
    cache_dir = WORK / ("smoke" if smoke else "answers")
    cache_dir.mkdir(parents=True, exist_ok=True)
    skipped = []
    for model in MODELS:
        server = None
        try:
            if model == "cisco":
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{A.PORT}/health", timeout=2).read()
                    if not smoke:
                        raise RuntimeError(f"port {A.PORT} is already in use")
                except urllib.error.URLError:
                    server = A.start_server(open(WORK / "llama-server.log", "a"))
                ask = A.ask_cisco
            else:
                ask = ask_ollama(model)
            run_model(model, items, cache_dir, ask)
        except Exception as e:
            skipped.append(model)
            print(f"{model}: SKIPPED: {e}", flush=True)
        finally:
            if server:
                server.terminate()
                server.wait(timeout=60)
            elif model != "cisco":
                try:
                    A.post(f"{A.OLLAMA}/api/generate", {"model": model, "keep_alive": 0})
                except Exception:
                    pass
    print("finished; skipped:", skipped or "none", flush=True)


def tfidf_reference(items: dict) -> dict:
    """A TF-IDF + logistic regression classifier on each task that has training text. The training sets differ in size from task to task."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from slmesh.autorun.data import HeldOut
    sets = {"cwe": [(r["description"], r["cwe"]) for r in read(H / "l16-data/lora_train_cves.jsonl")],
            "intent": [(r["text"], r["label"]) for r in read(RESEARCH / "data/banking77_v1/multiclass_train.jsonl")],
            "smishing": [(r["text"], r["label"]) for r in read(RESEARCH / "data/smishing_v0_train.jsonl")]
            if "label" in read(RESEARCH / "data/smishing_v0_train.jsonl")[0] else []}
    out = {}
    for task, train in sets.items():
        if not train:
            continue
        held = HeldOut([r["text"] for r in items[task]], [t for t, _ in train])
        train = [(t, y) for t, y in train if not held(t)]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        clf = LogisticRegression(C=10, max_iter=3000).fit(vec.fit_transform([t for t, _ in train]), [y for _, y in train])
        pred = clf.predict(vec.transform([r["text"] for r in items[task]]))
        out[task] = {"correct": sum(p == gold(task, r["gt"]) for p, r in zip(pred, items[task])), "n": len(items[task]), "train": len(train)}
    return out


def report():
    items = {t: read(WORK / "items" / f"{t}.jsonl") for t in TASKS}
    labels = sorted({r["label"] for r in read(RESEARCH / "data/banking77_v1/multiclass_train.jsonl")})
    out = {"note": DEV_NOTE, "models": {}, "tfidf": tfidf_reference(items)}
    for model in MODELS:
        for task in TASKS:
            cache = WORK / "answers" / f"{model.replace(':', '_')}__{task}.jsonl"
            if not cache.exists():
                continue
            got = {r["id"]: r for r in read(cache)}
            rows = [(it, got[it["id"]]) for it in items[task] if it["id"] in got]
            pred = [parse(task, a["raw"], labels) for _, a in rows]
            secs = sorted(a["seconds"] for _, a in rows)
            out["models"].setdefault(model, {})[task] = {
                "n": len(rows), "correct": sum(p == gold(task, it["gt"]) for p, (it, _) in zip(pred, rows)),
                "unparsed": sum(p is None for p in pred), "truncated": sum(a["truncated"] for _, a in rows),
                "errors": sum("error" in a for _, a in rows), "median_seconds": secs[len(secs) // 2] if secs else None}
    (WORK / "report.json").write_text(json.dumps(out, indent=1))
    print("| model | " + " | ".join(TASKS) + " |\n|---" * 1 + "|---" * len(TASKS) + "|")
    for model, by in out["models"].items():
        print(f"| {model} | " + " | ".join(f"{by[t]['correct']}/{by[t]['n']} ({by[t]['median_seconds']} s)" if t in by else "-" for t in TASKS) + " |")
    print("| TF-IDF | " + " | ".join(f"{out['tfidf'][t]['correct']}/{out['tfidf'][t]['n']}" if t in out["tfidf"] else "-" for t in TASKS) + " |")


def main(argv: list):
    if argv[:1] == ["items"]:
        (WORK / "items").mkdir(parents=True, exist_ok=True)
        if (WORK / "items" / "cwe.jsonl").exists():
            raise SystemExit("items exist; they are built once")
        for task, rows in build_items().items():
            (WORK / "items" / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(task, len(rows))
    elif argv[:1] == ["run"]:
        run("--smoke" in argv)
    elif argv[:1] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
