"""python compare.py convert MODEL_FOLDER BITS OUT | run MODEL_FOLDER NAME [--n 400] | report NAME4 NAME8 (needs the phase3 data under ~/slmesh-work)."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3"))
OUT = Path.home() / "slmesh-work" / "quant"
ASK = "Which CWE weakness class best describes this vulnerability? Reply with only the id, like CWE-79.\n\n"


def run(model, name, n, items="security_p31"):
    import common as C
    import mlx.core as mx
    from mlx_lm import generate, load
    rows = C.items(items)[:n]
    domain = items.split("_")[0]
    labels = sorted({r["label"] for r in C.pools(domain)[0]}) if domain in ("finance", "sam") else None
    m, tok = load(model)
    path = OUT / f"{name}.jsonl"
    OUT.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    with open(path, "a") as f:
        for i, r in enumerate(rows):
            if r["id"] in done:
                continue
            ask = ASK if labels is None else (f"Choose the one label that fits this text best. Labels: {', '.join(labels)}.\n"
                                              "Reply with only the label, exactly as written.\n\n")
            prompt = tok.apply_chat_template([{"role": "user", "content": ask + r["text"]}], add_generation_prompt=True, tokenize=False)
            t = time.perf_counter()
            text = generate(m, tok, prompt=prompt, max_tokens=24, verbose=False)
            hit = re.search(r"CWE-\d+", text) if labels is None else None
            if labels is not None:
                found = [l for l in sorted(labels, key=len, reverse=True) if l.lower() in text.lower()]
                answer = found[0] if found else text.strip()[:30]
            else:
                answer = hit.group(0) if hit else text.strip()[:30]
            f.write(json.dumps({"id": r["id"], "label": r["label"], "answer": answer,
                                "ms": (time.perf_counter() - t) * 1000}) + "\n")
            f.flush()
            if i % 50 == 0:
                print(name, i, "/", len(rows), flush=True)
    (OUT / f"{name}.mem").write_text(f"{mx.get_peak_memory() / 2**30:.1f} GB peak\n")


def report(a, b):
    ra = {json.loads(l)["id"]: json.loads(l) for l in open(OUT / f"{a}.jsonl")}
    rb = {json.loads(l)["id"]: json.loads(l) for l in open(OUT / f"{b}.jsonl")}
    ids = sorted(set(ra) & set(rb))
    ok = lambda r: r["answer"] == r["label"]
    a_only = sum(ok(ra[i]) and not ok(rb[i]) for i in ids)
    b_only = sum(ok(rb[i]) and not ok(ra[i]) for i in ids)
    for n, r in ((a, ra), (b, rb)):
        print(f"{n}: {sum(ok(r[i]) for i in ids)}/{len(ids)} right, {sum(r[i]['ms'] for i in ids) / len(ids):.0f} ms per answer, "
              f"{(OUT / f'{n}.mem').read_text().strip()}")
    print(f"only {a} right: {a_only}; only {b} right: {b_only}; same answer: {sum(ra[i]['answer'] == rb[i]['answer'] for i in ids)}/{len(ids)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "convert":
        subprocess.run([sys.executable, "-m", "mlx_lm", "convert", "--hf-path", sys.argv[2], "-q", "--q-bits", sys.argv[3],
                        "--q-group-size", "64", "--mlx-path", sys.argv[4]], check=True)
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 400,
            sys.argv[sys.argv.index("--items") + 1] if "--items" in sys.argv else "security_p31")
    else:
        report(sys.argv[2], sys.argv[3])
